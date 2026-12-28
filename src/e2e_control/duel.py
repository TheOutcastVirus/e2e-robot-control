"""A 1v1 between two IN26s, as a gymnasium environment.

The model sees the front camera and what the real robot's stack already
receives (STATE), and commands what it already accepts: chassis velocity,
turret motion and the trigger (ACTIONS). The score is HP: what it takes off the
opponent, less what it loses, and a bonus for winning.

Not modelled yet, and needed before the real robot: sensor and command
latency, sensor noise, lens distortion and varied lighting.
"""

import math

import gymnasium as gym
import mujoco
import numpy as np
from tr_simulation_mujoco.camera import Renderers
from tr_simulation_mujoco.game import Match
from tr_simulation_mujoco.physics import COMMAND_LIMITS, Simulation, turret_axes

from .sim import ARENA, match_config

CONTROL_HZ, ACTION_HZ = 150, 30  # the simulator's commands; the model's, one per camera frame

# Every action is in [-1, 1]. Velocities are in the turret's frame, as the
# robot takes them; the turret turns in the world while the chassis spins under
# it. It fires while `fire` is above 0, as fast as the barrel allows.
ACTIONS = ("forward", "left", "spin", "turret_yaw", "turret_pitch", "fire")
SCALE = np.array([*COMMAND_LIMITS[:3], 4.2, 2.0])  # m/s, m/s, rad/s; yaw as the sentry's scan, 240 deg/s

# What the model may use besides the image, each roughly within [-1, 1].
STATE = (
    "gimbal_yaw_sin", "gimbal_yaw_cos", "gimbal_pitch",  # serial: joint angles
    "gimbal_yaw_rate", "gimbal_pitch_rate", "forward_speed", "left_speed", "chassis_spin",  # serial
    "x", "y", "heading_sin", "heading_cos", "elevation",  # lidar odometry: the turret, in the map
    "yaw_to_go", "pitch_to_go",  # where the turret was told to point, less where it points
    "hp", "team", "time_left",  # referee data; blue is 1, red -1; time from the match's start
    *(f"last_{name}" for name in ACTIONS),
)
# The truth the real robot cannot know, for a critic, an expert or analysis.
# Positions and velocities of the opponent are in the turret's frame.
PRIVILEGED = (
    "enemy_forward", "enemy_left", "enemy_up", "enemy_forward_speed", "enemy_left_speed",
    "enemy_facing_sin", "enemy_facing_cos", "enemy_spin", "enemy_aim_error", "aim_error", "enemy_hp",
    "heat", "enemy_heat", "ammo", "enemy_ammo",
)

WIN_BONUS = 1.0
FIELD = 3.6, 5.6  # half extents within which robots spawn, m
SPAWN_GAP = 1.5  # least distance between them, m


class Duel(Match):
    """The match, with a choice of opponent: "bot", the arcade's, or "still"."""

    opponent = "bot"

    def _bot(self, i, positions, command):
        if self.opponent == "bot":
            super()._bot(i, positions, command)

    def plate(self, i, j):
        """The centre of robot j's armour plate that most faces robot i."""
        data, panels = self.sim.data, list(self.sim.robots[j].panels)
        centres, normals = data.site_xpos[panels], data.site_xmat[panels].reshape(-1, 3, 3)[:, :, 0]
        toward = self.muzzle(i)[0] - centres
        facing = np.einsum("ij,ij->i", normals, toward / np.linalg.norm(toward, axis=1)[:, None])
        return centres[np.argmax(facing)].copy()

    def aim_error(self, i, j):
        """The angle between robot i's barrel and the line that lands a ball
        on the centre of the plate of robot j's that faces it, drop included."""
        point = self.plate(i, j)
        point[2] += self.drop(i, point)
        position, axis = self.muzzle(i)
        to_go = point - position
        return math.acos(np.clip(axis @ to_go / np.linalg.norm(to_go), -1., 1.))


class DuelEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, opponent="bot", image_size=(480, 300), blue=True, seconds=60,
                 random_spawns=True, privileged=False, **config):
        """image_size: (width, height), or None to play without the camera,
        about 1.5 times as fast. privileged: also observe PRIVILEGED; never feed
        it to a model meant for the robot. config: simulator Config fields."""
        if opponent not in ("bot", "still"):
            raise ValueError("opponent must be bot or still")
        width, height = image_size or (480, 300)
        self.cfg = match_config(width, height, **{
            "player_controller": "ros", "game_roster": "in26/in26", "game_ball_physics": False,
            "blue": blue, "match_seconds": seconds, "control_freq": CONTROL_HZ,
            "enable_cv_cam": image_size is not None, **config})
        self.sim = Simulation(self.cfg, ARENA)
        self.match = Duel(self.sim, self.cfg)
        self.match.opponent = opponent
        self.random_spawns, self.privileged = random_spawns, privileged
        self.renderers = Renderers(self.sim, self.cfg) if image_size else None
        self._floor = self.sim.model.geom("floor").id
        self.action_space = gym.spaces.Box(-1, 1, (len(ACTIONS),), np.float32)
        spaces = {"state": gym.spaces.Box(-np.inf, np.inf, (len(STATE),), np.float32)}
        if privileged:
            spaces["privileged"] = gym.spaces.Box(-np.inf, np.inf, (len(PRIVILEGED),), np.float32)
        if image_size:
            spaces["image"] = gym.spaces.Box(0, 255, (height, width, 3), np.uint8)
        self.observation_space = gym.spaces.Dict(spaces)
        self._last = np.zeros(len(ACTIONS))
        self._aim = np.zeros(2)  # the turret's commanded heading in the world, and elevation from level

    # --- episodes

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        match = self.match
        match.reset()
        match.rng = self.np_random  # Match reseeds its own the same way every round
        match.spread = self.np_random.uniform(-.23, .23, len(match.teams))
        if self.random_spawns:
            self._spawn()
        self._last = np.zeros(len(ACTIONS))
        self._aim = np.array(self._pointing(0))
        return self._observe(), self._info()

    def _spawn(self):
        """Put both robots anywhere on the open floor, facing any way."""
        model, data, robots = self.sim.model, self.sim.data, self.sim.robots
        for _ in range(1000):
            places = self.np_random.uniform((-FIELD[0], -FIELD[1], -math.pi), (*FIELD, math.pi), (2, 3))
            if np.linalg.norm(places[0, :2] - places[1, :2]) < SPAWN_GAP:
                continue
            for robot, place in zip(robots, places):
                # Position joints measure from where the match spawned the robot.
                data.qpos[robot.qpos[:3]] = place - (*model.body_pos[robot.body][:2], 0)
                data.qpos[robot.qpos[3]] = self.np_random.uniform(-math.pi, math.pi)
                data.ctrl[robot.gimbal] = data.qpos[robot.qpos[3:]]
            mujoco.mj_forward(model, data)
            contact = data.contact
            if ((contact.geom1 == self._floor) | (contact.geom2 == self._floor)).all():
                return
        raise RuntimeError("no free place to spawn")

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        match, hp = self.match, list(self.match.hp)
        velocity = action[:5] * SCALE
        for _ in range(CONTROL_HZ // ACTION_HZ):
            self._aim += velocity[3:] / CONTROL_HZ
            self._aim[1] = np.clip(self._aim[1], *match.pitch_limits)
            if match.phase == 4 and action[5] > 0:
                match._fire(0)
            command = np.array([*velocity[:3], *match.aim(0, *self._aim)])
            self.sim.step(match.commands(command))
            match.update()
        self._last = action
        dealt, taken = hp[1] - match.hp[1], hp[0] - match.hp[0]
        reward = (dealt - taken) / self.cfg.robot_hp
        over = match.phase == 5
        if over and match.winner != "draw":
            reward += WIN_BONUS if match.winner == match.teams[0] else -WIN_BONUS
        return self._observe(), float(reward), over, False, self._info(dealt, taken)

    def close(self):
        if self.renderers:
            self.renderers.close()
            self.renderers = None

    # --- observations

    def _pointing(self, i):
        """Where robot i's barrel points: heading in the world, elevation from level."""
        _, bore = self.match.muzzle(i)
        return math.atan2(bore[1], bore[0]), math.asin(np.clip(bore[2], -1, 1))

    def _observe(self):
        out = {"state": self._state()}
        if self.privileged:
            out["privileged"] = self._privileged()
        if self.renderers:
            out["image"] = self.renderers.capture("front").copy()
        return out

    def _state(self):
        data, robot, match = self.sim.data, self.sim.robots[0], self.match
        yaw, pitch = data.qpos[robot.qpos[3:]]
        vx, vy, spin, yaw_rate, pitch_rate = data.qvel[robot.dofs]
        c, s = turret_axes(data, robot)
        heading, elevation = self._pointing(0)
        x, y = data.site_xpos[robot.lidar][:2]
        return np.array([
            math.sin(yaw), math.cos(yaw), pitch,
            yaw_rate / 5, pitch_rate / 5, c * vx + s * vy, c * vy - s * vx, spin / COMMAND_LIMITS[2],
            x / FIELD[0], y / FIELD[1], math.sin(heading), math.cos(heading), elevation,
            math.remainder(self._aim[0] - heading, 2 * math.pi), self._aim[1] - elevation,
            match.hp[0] / self.cfg.robot_hp, 1 if self.cfg.blue else -1,
            1 - match.time / self.cfg.match_seconds,
            *self._last,
        ], dtype=np.float32)

    def _privileged(self):
        data, match = self.sim.data, self.match
        me, enemy = self.sim.robots
        c, s = turret_axes(data, me)
        turn = np.array([[c, s], [-s, c]])
        offset = data.xpos[enemy.body] - data.xpos[me.body]
        moving = turn @ (data.qvel[enemy.dofs[:2]] - data.qvel[me.dofs[:2]])
        facing = self._pointing(1)[0] - math.atan2(s, c)
        return np.array([
            *(turn @ offset[:2] / 5), offset[2], *moving, math.sin(facing), math.cos(facing),
            data.qvel[enemy.dofs[2]] / COMMAND_LIMITS[2], match.aim_error(1, 0), match.aim_error(0, 1),
            match.hp[1] / self.cfg.robot_hp,
            *(heat / launcher.heat_limit for heat, launcher in zip(match.heat, match.launchers)),
            *(ammo / launcher.ammo for ammo, launcher in zip(match.ammo, match.launchers)),
        ], dtype=np.float32)

    def _info(self, dealt=0, taken=0):
        match = self.match
        return {"damage_dealt": dealt, "damage_taken": taken, "hp": match.hp[0], "enemy_hp": match.hp[1],
                "shots": match.launchers[0].ammo - match.ammo[0], "seconds": match.time,
                "won": match.winner == match.teams[0]}
