"""The team's own auto-aim, playing in this simulator.

Its nodes run as the team builds them (classical/build.sh), in a process of
their own that keeps the simulator's time (classical/lockstep). Only what
surrounds them is replaced: here are the camera, the robot, and the detector,
whose network this runs with PyTorch where the robot uses TensorRT. It gets what
no calibration could improve on: the simulated camera's exact lens, and exactly
where the lidar, the camera and the barrel are. The ballistics node does not use
all of it, though (aiming.Classical's `centred`).
"""

import math
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch
from torch import nn

from .sim import CAMERA_CX, CAMERA_CY, CAMERA_FX, CAMERA_FY, CAMERA_SIZE

ROOT = Path(__file__).resolve().parents[2]
BUILT = ROOT / "build" / "classical"
TEAM = ROOT / "external" / "tr-autonomy" / "src"
WEIGHTS = TEAM / "tr-yolox-ros" / "weights" / "onnx" / "armor_sim_s.onnx"
# The nodes between the detector and the turret, as classical/build.sh installs them.
NODES = ("classical_cv/lib/libclassical_cv_component.so", "estimations_node/lib/libestimations_node_component.so",
         "ballistics_node/lib/libballistics_node_component.so", "state_machine/lib/libhero_state_machine_component.so")
CONFIDENCE, OVERLAP = .3, .45  # the detector's thresholds
RED, BLUE = 1, 2  # RefData's colours
STARTED = 10_000_000  # ns the nodes have run when a match begins

# lockstep.cpp's Tick, Detection and Command.
TICK, DETECTION, COMMAND = struct.Struct("<q7d4diiqi"), struct.Struct("<5d"), struct.Struct("<2i2d2i6d")


class Detector:
    """The team's YOLOX, from the ONNX file they export to TensorRT."""

    def __init__(self, path=WEIGHTS, device="cuda:0"):
        import onnx
        from onnx import helper, numpy_helper
        graph = onnx.load(path).graph
        self.device = device
        self.values = {each.name: torch.tensor(numpy_helper.to_array(each)).to(
            device if each.data_type == onnx.TensorProto.FLOAT else "cpu") for each in graph.initializer}
        self.nodes = [(node.op_type, list(node.input), node.output[0],
                       {each.name: helper.get_attribute_value(each) for each in node.attribute}) for node in graph.node]
        self.input, self.output = graph.input[0].name, graph.output[0].name
        self.height, self.width = (each.dim_value for each in graph.input[0].type.tensor_type.shape.dim[2:])
        grid = [torch.stack([torch.arange(self.width // s).repeat(self.height // s),
                             torch.arange(self.height // s).repeat_interleave(self.width // s),
                             torch.full((self.width // s * (self.height // s),), s)], 1) for s in (8, 16, 32)]
        self.grid = torch.cat(grid).float().to(device)

    def run(self, image):
        """The network, one operation of its file after another."""
        values = {**self.values, self.input: image}
        for kind, inputs, output, how in self.nodes:
            x, *rest = (values[name] if name else None for name in inputs)
            if kind == "Conv":
                y = nn.functional.conv2d(x, *rest, stride=how["strides"], padding=how["pads"][:2], groups=how["group"])
            elif kind == "Sigmoid":
                y = x.sigmoid()
            elif kind == "Mul":
                y = x * rest[0]
            elif kind == "Add":
                y = x + rest[0]
            elif kind == "Concat":
                y = torch.cat([x, *rest], how["axis"])
            elif kind == "MaxPool":
                y = nn.functional.max_pool2d(x, how["kernel_shape"], how["strides"], how["pads"][:2])
            elif kind == "Resize":  # always nearest, to twice the size
                y = nn.functional.interpolate(x, scale_factor=rest[1].tolist()[2:], mode="nearest")
            elif kind == "Reshape":
                y = x.reshape([x.shape[k] if size == 0 else size for k, size in enumerate(rest[0].tolist())])
            elif kind == "Transpose":
                y = x.permute(how["perm"])
            elif kind == "Slice":
                y = x
                for start, end, axis, step in zip(*(each.tolist() for each in rest)):
                    y = y[(slice(None),) * axis + (slice(start, end, step),)]
            else:
                raise NotImplementedError(f"the detector uses {kind}")
            values[output] = y
        return values[self.output]

    @torch.no_grad()
    def __call__(self, bgr):
        """Every plate in an image (height x width x BGR), as x, y, width, height and score, in its pixels."""
        ratio = min(self.width / bgr.shape[1], self.height / bgr.shape[0])
        small = cv2.resize(bgr, (int(ratio * bgr.shape[1]), int(ratio * bgr.shape[0])))
        padded = np.full((self.height, self.width, 3), 114, np.uint8)
        padded[:small.shape[0], :small.shape[1]] = small
        # RGB, unscaled: what the team's preprocessing gives it.
        image = torch.from_numpy(padded).to(self.device).flip(-1).permute(2, 0, 1)[None].float()
        found = self.run(image)[0]
        score = found[:, 4] * found[:, 5:].amax(1)
        likely = score > CONFIDENCE
        found, grid, score = found[likely], self.grid[likely], score[likely].cpu().numpy()
        centre = (found[:, :2] + grid[:, :2]) * grid[:, 2:] / ratio
        size = found[:, 2:4].exp() * grid[:, 2:] / ratio
        low, high = ((centre + side * size / 2).cpu().numpy() for side in (-1, 1))
        kept = np.array(cv2.dnn.NMSBoxes(np.hstack([low, high - low]).tolist(), score.tolist(), CONFIDENCE, OVERLAP),
                        dtype=int).ravel()
        edge = bgr.shape[1] - 1, bgr.shape[0] - 1
        low, high = np.clip(low[kept], 0, edge), np.clip(high[kept], 0, edge)
        return np.column_stack([(low + high) / 2, high - low, score[kept]]).astype(float)


@dataclass
class Command:
    """What the state machine last said, and what the nodes made of what they saw."""
    valid: bool = False  # whether it said anything since the tick before
    shoot: bool = False
    yaw: float = 0.
    pitch: float = 0.
    plates: int = 0  # read in the latest image
    tracked: bool = False  # whether the ballistics came from the tracker, not straight from a plate
    track: tuple = field(default=(0.,) * 6)  # the tracker's infantry: x, y, z, vx, vy, spin


class Stack:
    """The team's nodes, for robot 0 of a simulation. One match after another
    needs a new one: they never forget the last."""

    def __init__(self, sim, blue=True, **parameters):
        """parameters: ROS parameters by node, to go over those given here."""
        if not (BUILT / "library_path").exists():
            raise FileNotFoundError("the team's nodes are not built: run classical/build.sh")
        self.sim, self.robot, self.team = sim, sim.robots[0], BLUE if blue else RED
        self.folder = tempfile.TemporaryDirectory(prefix="lockstep-", dir="/dev/shm")
        folder = Path(self.folder.name)
        frame = folder / "frame"
        self.frame = np.memmap(frame, np.uint8, "w+", shape=(CAMERA_SIZE[1], CAMERA_SIZE[0], 3))
        given = self._parameters()
        for node, changes in parameters.items():
            given[node] = given.get(node, {}) | changes
        (folder / "parameters.yaml").write_text("".join(
            f"{node}:\n  ros__parameters:\n" + "".join(f"    {name}: {_yaml(value)}\n" for name, value in values.items())
            for node, values in given.items()))
        environment = os.environ | {
            "LD_LIBRARY_PATH": (BUILT / "library_path").read_text().strip(),
            "AMENT_PREFIX_PATH": (BUILT / "prefix_path").read_text().strip(),
            "ROS_LOG_DIR": str(folder / "log"), "ROS_VERSION": "2", "ROS_PYTHON_VERSION": "3", "ROS_DISTRO": "jazzy",
            # Nothing it says leaves the process, let alone this computer.
            "ROS_AUTOMATIC_DISCOVERY_RANGE": "OFF"}
        self.log = open(folder / "stderr", "w+")
        self.process = subprocess.Popen(
            [BUILT / "install/lockstep/lib/lockstep/lockstep", frame, *(BUILT / "install" / each for each in NODES),
             "--ros-args", "--log-level", "error", "--params-file", folder / "parameters.yaml"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=environment)

    def _parameters(self):
        lidar, camera, barrel = self._pose_of_lidar(), self._pose_of_camera(), self._pose_of_barrel()
        matrix = [CAMERA_FX, 0., CAMERA_CX, 0., CAMERA_FY, CAMERA_CY, 0., 0., 1.]
        return {
            "classical_node_cpp": {
                "debug": False, "readSharedMemory": False, "camera_matrix": matrix, "distortion": [0.] * 4,
                "template_dir": f"{TEAM / 'tr-classical-cv' / 'templates'}/"},
            "estimation_node": {"lidar_to_camera_transform": (np.linalg.inv(lidar) @ camera).ravel().tolist()},
            "ballistics_node_2": {
                "debug": False, "camera_fx": CAMERA_FX, "camera_fy": CAMERA_FY, "camera_cx": CAMERA_CX,
                "camera_cy": CAMERA_CY, "use_distortion": False, "dist_coeffs": [0.] * 5,
                "lidar_to_barrel_transform": (np.linalg.inv(lidar) @ barrel).ravel().tolist()}}

    def _pose_of_lidar(self):
        return _pose(self.sim.data.site_xmat[self.robot.lidar], self.sim.data.site_xpos[self.robot.lidar])

    def _pose_of_barrel(self):
        return _pose(self.sim.data.site_xmat[self.robot.muzzle], self.sim.data.site_xpos[self.robot.muzzle])

    def _pose_of_camera(self):
        """Forward, left and up; MuJoCo's cameras look back along z, with y up."""
        camera = self.sim.data.camera("front")
        right, up, back = camera.xmat.reshape(3, 3).T
        return _pose(np.column_stack([-back, -right, up]), camera.xpos)

    def step(self, seconds, turret=None, hp=400, image=None, seen_at=None, found=()):
        """Bring the nodes up to `seconds` into the match, show them the robot as
        it is now, and an image (BGR) with the plates the detector found in it, if
        there is a new one. turret: the yaw and pitch it reports, and is then
        commanded in; its joints', unless given. Returns a Command."""
        data, robot = self.sim.data, self.robot
        lidar = self._pose_of_lidar()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, lidar[:3, :3].ravel())
        yaw, pitch = data.qpos[robot.qpos[3:]] if turret is None else turret
        stamp = -1
        if image is not None:
            self.frame[:] = image
            stamp = round((seconds if seen_at is None else seen_at) * 1e9) + STARTED
        found = found if image is not None else ()
        self.process.stdin.write(
            TICK.pack(round(seconds * 1e9) + STARTED, *lidar[:3, 3], *quat, math.remainder(yaw, 2 * math.pi), pitch,
                      *data.qvel[robot.dofs[3:]], self.team, int(hp), stamp, len(found))
            + b"".join(DETECTION.pack(*each) for each in found))
        self.process.stdin.flush()
        answer = self.process.stdout.read(COMMAND.size)
        if len(answer) < COMMAND.size:
            self.log.seek(0)
            raise RuntimeError(f"the team's nodes stopped:\n{self.log.read()[-3000:]}")
        valid, shoot, yaw, pitch, plates, tracked, *track = COMMAND.unpack(answer)
        return Command(bool(valid), bool(shoot), yaw, pitch, plates, bool(tracked), tuple(track))

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.log.close()
        del self.frame
        self.folder.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _pose(rotation, position):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = np.reshape(rotation, (3, 3)), position
    return out


def _yaml(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(repr(float(each)) for each in value) + "]"
    return repr(float(value)) if isinstance(value, (int, float)) else f'"{value}"'
