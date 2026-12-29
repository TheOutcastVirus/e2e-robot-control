"""How well something aims, whoever drives: short engagements, the same for all.

Both robots are driven by a script that does not care who is aiming, so every
aimer meets the same opponents doing the same things. The opponent starts in
view, never fires and does not go down; what counts is how often it is hit.

    python -m e2e_control.aiming run NAME (--stack [--centred] | --player CHECKPOINT) [--each 32] [--delay 0]
    python -m e2e_control.aiming compare NAME NAME...

`run` writes runs/aiming/NAME.jsonl, one engagement per line. --stack is the
team's auto-aim (classical.py). --player is a camera model, or a teacher, which
is told what no camera could show.
"""

import argparse
import json
import math
import multiprocessing
from collections import deque
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from . import RUNS
from .duel import ACTION_HZ, ACTIONS, CONTROL_HZ, FIELD, MANNERS, SCALE, DuelEnv, foresee
from .sim import CAMERA_FX, CAMERA_FY, CAMERA_SIZE

SECONDS = 12  # the launcher's heat lets out 25 shots in this time, about what one robot's HP takes
START = 1.5, 5.  # how far off the opponent starts, m
GLANCE = math.radians(15)  # and how far off the barrel, at most
FOES, OWN = ("parked", "cruising", "spinning", "whirling"), ("parked", "whirling")
FRAME = CONTROL_HZ // ACTION_HZ  # control steps between images
SILENCE = CONTROL_HZ // 20  # control steps without a command until the stack is taken to have stopped firing
# The team's detector and light bar fits want what a real sensor gives, an
# average over each pixel; the simulator draws light bars without. So the frame
# is drawn this many times finer and averaged.
FINER = 2


@dataclass
class Engagement:
    seed: int
    foe: str  # their MANNERS
    own: str


@dataclass
class Result:
    seed: int
    foe: str
    own: str
    shots: int
    hits: int
    first: float | None  # when it first hit, s
    clear: float  # the share of the time in which it could have
    aim_error: float | None  # the median meanwhile, rad
    distance: float  # mean, m


class Model:
    """Aims with a camera model or a teacher."""

    def __init__(self, path, delay=0):
        from . import watch
        self.player, self.delay = watch.load(path), delay
        self.player.delay = 0  # what it decides is held back here instead
        self.sees = watch.sees(self.player)
        self.image_size = self._size() if self.sees else None

    def _size(self):
        from .student import SIZE
        return SIZE

    def begin(self, env):
        from .watch import acting
        self.act, self.due, self.action = acting(self.player), deque(), np.zeros(len(ACTIONS))

    def tick(self, env, k):
        if k % FRAME == 0:
            obs = env._observe()
            self.due.append((k + self.delay, self.act({**obs, "state": foresee(obs["state"], self._coming(k))})))
        while self.due and self.due[0][0] <= k:
            self.action = self.due.popleft()[1]
        env.tick(self.action)

    def _coming(self, k):
        """How far the commands it has given will turn the turret until its next takes effect, rad."""
        turn, given, due = np.zeros(2), self.action, list(self.due)
        for tick in range(k, k + self.delay):
            while due and due[0][0] <= tick:
                given = due.pop(0)[1]
            turn += given[3:5] * SCALE[3:] / CONTROL_HZ
        return turn

    def end(self):
        pass


# What the team's nodes are told of a lens like the real one, but centred.
CENTRED = {"classical_node_cpp": {"camera_matrix": [CAMERA_FX, 0., CAMERA_SIZE[0] / 2, 0., CAMERA_FY,
                                                    CAMERA_SIZE[1] / 2, 0., 0., 1.]},
           "ballistics_node_2": {"camera_cx": CAMERA_SIZE[0] / 2, "camera_cy": CAMERA_SIZE[1] / 2}}


class Classical:
    """Aims with the team's nodes, given the best conditions there are."""

    image_size = CAMERA_SIZE[0] * FINER, CAMERA_SIZE[1] * FINER

    def __init__(self, delay=0, joints=False, centred=False, **parameters):
        """joints: whether the yaw the robot reports and is told is its joint's,
        so that a spinning chassis takes the turret with it between images, as in
        the team's simulator. Otherwise it is the turret's heading in the world,
        held there, which suits the stack better. centred: give the camera a
        lens whose axis meets the middle of the image. The ballistics node takes
        it to, when it aims straight at a plate, but the real one's is 37 pixels
        above, so that it aims 2 degrees too high. parameters: the nodes'."""
        from .classical import Detector
        self.lens = {}
        if centred:
            self.lens = {"cv_cx": self.image_size[0] / 2, "cv_cy": self.image_size[1] / 2}
            parameters = CENTRED | parameters
        self.detector, self.delay, self.joints, self.parameters = Detector(), delay, joints, parameters

    def begin(self, env):
        from .classical import Stack
        self.stack, self.due = Stack(env.sim, env.cfg.blue, **self.parameters), deque()
        # Until the nodes first speak, the turret stays as it was.
        self.yaw, self.pitch = self._turret(env)
        self.heard, self.shoot = -math.inf, False

    def _turret(self, env):
        return env.sim.data.qpos[env.sim.robots[0].qpos[3:]] if self.joints else env._pointing(0)

    def tick(self, env, k):
        if k % FRAME == 0:
            frame = np.ascontiguousarray(env.renderers.capture("front")[..., ::-1])
            self.due.append((k, cv2.resize(frame, CAMERA_SIZE, interpolation=cv2.INTER_AREA)))
        image, seen_at, found = None, None, ()
        if self.due and self.due[0][0] + self.delay <= k:
            taken, image = self.due.popleft()
            seen_at, found = taken / CONTROL_HZ, self.detector(image)
        command = self.stack.step(k / CONTROL_HZ, self._turret(env), env.match.hp[0], image, seen_at, found)
        if command.valid:
            self.yaw, self.pitch, self.shoot, self.heard = command.yaw, command.pitch, command.shoot, k
        # Its last word on where to aim holds, and on firing for as long as it keeps talking.
        fire = self.shoot and k - self.heard < SILENCE
        if self.joints:
            yaw = env.sim.data.qpos[env.sim.robots[0].qpos[3]]
            env.point(yaw + math.remainder(self.yaw - yaw, 2 * math.pi), self.pitch, fire)
        else:
            env.point(*env.match.aim(0, self.yaw, self.pitch), fire)

    def end(self):
        self.stack.close()


def make(aimer):
    return DuelEnv("mover", image_size=aimer.image_size, privileged=True, driver="parked", seconds=SECONDS + 1,
                   robot_hp=60000, **getattr(aimer, "lens", {}))


def engage(env, aimer, engagement, watcher=None):
    """Play one engagement. watcher is called with the environment after every image's worth of it."""
    env.driver, env.manner = engagement.own, engagement.foe
    env.reset(seed=engagement.seed)
    face(env)
    match, full, loaded = env.match, env.match.hp[1], env.match.ammo[0]
    first, errors, distances = None, [], []
    aimer.begin(env)
    try:
        for k in range(SECONDS * CONTROL_HZ):
            aimer.tick(env, k)
            if first is None and match.hp[1] < full:
                first = (k + 1) / CONTROL_HZ
            if k % FRAME == FRAME - 1:
                here, there = (env.sim.data.xpos[robot.body][:2] for robot in env.sim.robots)
                distances.append(np.linalg.norm(there - here))
                if match.clear_shot(0, 1):
                    errors.append(match.aim_error(0, 1))
                if watcher:
                    watcher(env)
    finally:
        aimer.end()
    return Result(**asdict(engagement), shots=int(loaded - match.ammo[0]),
                  hits=int(full - match.hp[1]) // env.cfg.game_damage, first=first,
                  clear=len(errors) / (SECONDS * ACTION_HZ), aim_error=float(np.median(errors)) if errors else None, distance=float(np.mean(distances)))


def face(env):
    """Start again from somewhere the player has a clear shot, and roughly face the opponent."""
    import mujoco
    data, robot = env.sim.data, env.sim.robots[0]
    for _ in range(1000):
        env._spawn()
        to_go = env.match.line(0, 1)
        if START[0] < np.linalg.norm(to_go) < START[1] and env.match.clear_shot(0, 1):
            break
    else:
        raise RuntimeError(f"no clear shot anywhere within {FIELD}")
    glance = env.np_random.uniform(-GLANCE, GLANCE)
    data.qpos[robot.qpos[3]] = math.remainder(
        math.atan2(to_go[1], to_go[0]) + glance - data.qpos[robot.qpos[2]], 2 * math.pi)
    data.ctrl[robot.gimbal] = data.qpos[robot.qpos[3:]]
    mujoco.mj_forward(env.sim.model, data)
    env._aim = np.array([env._pointing(0), env._pointing(1)])


# --- many at once


def _start(how):
    global _aimer, _env
    kind, options = how
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    _aimer = {"stack": Classical, "model": Model}[kind](**options)
    _env = make(_aimer)


def _play(engagement):
    return engage(_env, _aimer, engagement)


def run(name, how, each, workers, foes=FOES, own=OWN):
    """Play `each` engagements of every kind, the same ones for every aimer."""
    todo = [Engagement(1000 * k + seed, foe, mine) for seed in range(each)
            for k, (foe, mine) in enumerate((foe, mine) for foe in foes for mine in own)]
    with multiprocessing.get_context("spawn").Pool(workers, _start, (how,)) as pool:
        results = list(pool.imap_unordered(_play, todo))
    results.sort(key=lambda result: (MANNERS.index(result.foe), MANNERS.index(result.own), result.seed))
    keep(name, results)
    return results


def keep(name, results):
    folder = RUNS / "aiming"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.jsonl", "w") as out:
        out.writelines(json.dumps(asdict(result)) + "\n" for result in results)


def load(name):
    with open(RUNS / "aiming" / f"{name}.jsonl") as lines:
        return [Result(**json.loads(line)) for line in lines]


def table(runs):
    """What each run's aimer did in every kind of engagement. runs: results by name."""
    kinds = list(dict.fromkeys((r.foe, r.own) for results in runs.values() for r in results))
    lines = [f"{'opponent':9} {'player':9}" + "".join(f" | {name:^38}" for name in runs),
             " " * 19 + " |  hits  shots  hit rate  first  aim off " * len(runs)]
    for kind in [*kinds, None]:
        line = f"{kind[0]:9} {kind[1]:9}" if kind else f"{'all':19}"
        for results in runs.values():
            some = [r for r in results if kind in (None, (r.foe, r.own))]
            hits, shots = (np.mean([getattr(r, key) for r in some]) for key in ("hits", "shots"))
            first = np.median([SECONDS if r.first is None else r.first for r in some])
            off = np.median([r.aim_error for r in some if r.aim_error is not None])
            line += f" | {hits:5.1f} {shots:6.1f} {hits / max(shots, 1e-9):8.0%} {first:6.1f} s {math.degrees(off):6.1f} deg"
        lines.append(line)
    return "\n".join(lines)


def paired(one, other, draws=10000):
    """How many more hits per engagement `one` makes than `other` in the same
    ones: the mean, and its 95% interval."""
    theirs = {(r.seed, r.foe, r.own): r.hits for r in other}
    more = np.array([r.hits - theirs[r.seed, r.foe, r.own] for r in one if (r.seed, r.foe, r.own) in theirs])
    means = np.random.default_rng(0).choice(more, (draws, len(more))).mean(1)
    return more.mean(), *np.percentile(means, (2.5, 97.5))


def main():
    parser = argparse.ArgumentParser(prog="python -m e2e_control.aiming")
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run")
    running.add_argument("name")
    who = running.add_mutually_exclusive_group(required=True)
    who.add_argument("--stack", action="store_true", help="the team's auto-aim")
    who.add_argument("--player", help="a checkpoint")
    running.add_argument("--each", type=int, default=32, help="engagements of each kind")
    running.add_argument("--joints", action="store_true", help="tell the stack its joint's yaw, not its heading")
    running.add_argument("--centred", action="store_true", help="give the stack the centred lens it assumes")
    running.add_argument("--delay", type=int, default=0, help=f"from image to command, in steps of 1/{CONTROL_HZ} s")
    running.add_argument("--workers", type=int, default=10)
    comparing = commands.add_parser("compare")
    comparing.add_argument("names", nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        how = ("stack", {"joints": args.joints, "centred": args.centred}) if args.stack else ("model", {"path": args.player})
        how[1]["delay"] = args.delay
        print(table({args.name: run(args.name, how, args.each, args.workers)}))
        return
    runs = {name: load(name) for name in args.names}
    print(table(runs))
    for name in args.names[1:]:
        more, low, high = paired(runs[name], runs[args.names[0]])
        print(f"{name} hits {more:+.1f} times more often per engagement than {args.names[0]} ({low:+.1f} to {high:+.1f})")


if __name__ == "__main__":
    main()
