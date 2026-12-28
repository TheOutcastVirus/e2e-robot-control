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
from tr_simulation_mujoco.balls import ball_solids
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
    # The angles from the barrel to the line that hits the plate facing it, drop
    # included; whether nothing stands on the straight line between them (a ball
    # may still arc over something low); and the chassis under the opponent's
    # turret, which carries its plates.
    "plate_yaw", "plate_pitch", "clear_shot", "enemy_chassis_sin", "enemy_chassis_cos",
)

WIN_BONUS = 1.0
FIELD = 3.6, 5.6  # half extents within which robots spawn, m
SPAWN_GAP = 1.5  # least distance between them, m

# "still" does nothing. "mover" drives, strafes and spins at random with its
# turret on the player, and never fires. "bot" is the arcade's, which does.
# "rival" is another player, with the same view of the match and the same controls.
OPPONENTS = ("still", "mover", "bot", "rival")
# The mover heads for a random place at a share of full speed, spinning or
# not, and picks again after a while.
MOVER_SPEED, MOVER_SECONDS, MOVER_SPINS = (.3, 1.), (.4, 2.), .6
CLEAR = .04  # a ray that gets this close to a plate has reached it, m


class Duel(Match):
    """The match, with a choice of opponent from OPPONENTS."""

    opponent = "bot"
    motion = 0., 0., 0., 0.  # the mover's velocity in the world, its spin, and until when
    told = None  # the rival's command, as the player's

    def _bot(self, i, positions, command):
        if self.opponent == "bot":
            super()._bot(i, positions, command)
        elif self.opponent == "mover":
            self._mover(i, positions, command)
        elif self.opponent == "rival":
            command[:] = self.told

    def _mover(self, i, positions, command):
        rng = self.rng
        if self.time >= self.motion[3]:
            way = rng.uniform((-FIELD[0], -FIELD[1]), FIELD) - positions[i][:2]
            way *= rng.uniform(*MOVER_SPEED) * COMMAND_LIMITS[0] / max(np.linalg.norm(way), 1e-6)
            spin = rng.uniform(-1, 1) * COMMAND_LIMITS[2] if rng.random() < MOVER_SPINS else 0.
            self.motion = *way, spin, self.time + rng.uniform(*MOVER_SECONDS)
        vx, vy, spin, _ = self.motion
        c, s = turret_axes(self.sim.data, self.sim.robots[i])
        command[:3] = c * vx + s * vy, c * vy - s * vx, spin
        aim = self.panel_centre(0)
        aim[2] += self.drop(i, aim)
        self._aim(i, aim, command)

    def plate(self, i, j):
        """The centre of robot j's armour plate that most faces robot i."""
        data, panels = self.sim.data, list(self.sim.robots[j].panels)
        centres, normals = data.site_xpos[panels], data.site_xmat[panels].reshape(-1, 3, 3)[:, :, 0]
        toward = self.muzzle(i)[0] - centres
        facing = np.einsum("ij,ij->i", normals, toward / np.linalg.norm(toward, axis=1)[:, None])
        return centres[np.argmax(facing)].copy()

    def line(self, i, j):
        """From robot i's muzzle to where it has to point to land a ball on the
        centre of the plate of robot j's that faces it, drop included."""
        point = self.plate(i, j)
        point[2] += self.drop(i, point)
        return point - self.muzzle(i)[0]

    def aim_error(self, i, j):
        """The angle between robot i's barrel and that line."""
        to_go = self.line(i, j)
        return math.acos(np.clip(self.muzzle(i)[1] @ to_go / np.linalg.norm(to_go), -1., 1.))

    def clear_shot(self, i, j):
        """Whether nothing a ball would strike stands on the straight line from
        robot i's muzzle to the plate of robot j's that faces it."""
        model, position, hit = self.sim.model, self.muzzle(i)[0], np.array([-1], np.int32)
        to_go = self.plate(i, j) - position
        reach = np.linalg.norm(to_go)
        distance = mujoco.mj_ray(model, self.sim.data, position, to_go / reach, ball_solids(model)[1], 1, -1, hit)
        return hit[0] < 0 or distance > reach - CLEAR or (
            model.body_rootid[model.geom_bodyid[hit[0]]] == model.body_rootid[self.sim.robots[j].body])


class DuelEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, opponent="bot", image_size=(480, 300), blue=True, seconds=60,
                 random_spawns=True, privileged=False, **config):
        """opponent: one of OPPONENTS, where a rival is given as a function from
        its own observation, {"state", "privileged"}, to its action.
        image_size: (width, height), or None to play without the camera,
        about 1.5 times as fast. privileged: also observe PRIVILEGED; never feed
        it to a model meant for the robot. config: simulator Config fields."""
        self.rival = opponent if callable(opponent) else None
        if not self.rival and opponent not in OPPONENTS[:-1]:
            raise ValueError(f"opponent must be one of {', '.join(OPPONENTS[:-1])}, or a function")
        width, height = image_size or (480, 300)
        self.cfg = match_config(width, height, **{
            "player_controller": "ros", "game_roster": "in26/in26", "game_ball_physics": False,
            "blue": blue, "match_seconds": seconds, "control_freq": CONTROL_HZ,
            "enable_cv_cam": image_size is not None, **config})
        self.sim = Simulation(self.cfg, ARENA)
        self.match = Duel(self.sim, self.cfg)
        self.match.opponent = "rival" if self.rival else opponent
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
        # Of the player and the rival: the last action, and the turret's
        # commanded heading in the world and elevation from level.
        self._last = np.zeros((2, len(ACTIONS)))
        self._aim = np.zeros((2, 2))

    # --- episodes

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        match = self.match
        match.reset()
        match.rng = self.np_random  # Match reseeds its own the same way every round
        match.spread = self.np_random.uniform(-.23, .23, len(match.teams))
        match.motion = Duel.motion
        if self.random_spawns:
            self._spawn()
        self._last = np.zeros((2, len(ACTIONS)))
        self._aim = np.array([self._pointing(0), self._pointing(1)])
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
        actions = [action]
        if self.rival:
            actions.append(self.rival({"state": self._state(1), "privileged": self._privileged(1)}))
        actions = np.clip(np.array(actions, dtype=float), -1, 1)
        match, hp = self.match, list(self.match.hp)
        for _ in range(CONTROL_HZ // ACTION_HZ):
            commands = []
            for i, (*motion, fire) in enumerate(actions):
                velocity = motion * SCALE
                self._aim[i] += velocity[3:] / CONTROL_HZ
                self._aim[i, 1] = np.clip(self._aim[i, 1], *match.pitch_limits)
                if match.phase == 4 and fire > 0:
                    match._fire(i)
                commands.append(np.array([*velocity[:3], *match.aim(i, *self._aim[i])]))
            match.told = commands[-1]
            self.sim.step(match.commands(commands[0]))
            match.update()
        self._last[:len(actions)] = actions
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
        out = {"state": self._state(0)}
        if self.privileged:
            out["privileged"] = self._privileged(0)
        if self.renderers:
            out["image"] = self.renderers.capture("front").copy()
        return out

    def _state(self, i):
        """STATE, for the player (0) or the rival (1)."""
        data, robot, match = self.sim.data, self.sim.robots[i], self.match
        yaw, pitch = data.qpos[robot.qpos[3:]]
        vx, vy, spin, yaw_rate, pitch_rate = data.qvel[robot.dofs]
        c, s = turret_axes(data, robot)
        heading, elevation = self._pointing(i)
        x, y = data.site_xpos[robot.lidar][:2]
        return np.array([
            math.sin(yaw), math.cos(yaw), pitch,
            yaw_rate / 5, pitch_rate / 5, c * vx + s * vy, c * vy - s * vx, spin / COMMAND_LIMITS[2],
            x / FIELD[0], y / FIELD[1], math.sin(heading), math.cos(heading), elevation,
            math.remainder(self._aim[i, 0] - heading, 2 * math.pi), self._aim[i, 1] - elevation,
            match.hp[i] / self.cfg.robot_hp, 1 if self.cfg.blue == (i == 0) else -1,
            1 - match.time / self.cfg.match_seconds,
            *self._last[i],
        ], dtype=np.float32)

    def _privileged(self, i):
        """PRIVILEGED, for the player (0) or the rival (1)."""
        data, match, j = self.sim.data, self.match, 1 - i
        me, enemy = self.sim.robots[i], self.sim.robots[j]
        c, s = turret_axes(data, me)
        turn = np.array([[c, s], [-s, c]])
        offset = data.xpos[enemy.body] - data.xpos[me.body]
        moving = turn @ (data.qvel[enemy.dofs[:2]] - data.qvel[me.dofs[:2]])
        heading, elevation = self._pointing(i)
        facing = self._pointing(j)[0] - math.atan2(s, c)
        line = match.line(i, j)
        chassis = data.qpos[enemy.qpos[2]] - math.atan2(s, c)
        return np.array([
            *(turn @ offset[:2] / 5), offset[2], *moving, math.sin(facing), math.cos(facing),
            data.qvel[enemy.dofs[2]] / COMMAND_LIMITS[2], match.aim_error(j, i), match.aim_error(i, j),
            match.hp[j] / self.cfg.robot_hp,
            *(match.heat[k] / match.launchers[k].heat_limit for k in (i, j)),
            *(match.ammo[k] / match.launchers[k].ammo for k in (i, j)),
            math.remainder(math.atan2(line[1], line[0]) - heading, 2 * math.pi),
            math.atan2(line[2], math.hypot(line[0], line[1])) - elevation,
            match.clear_shot(i, j), math.sin(chassis), math.cos(chassis),
        ], dtype=np.float32)

    def _info(self, dealt=0, taken=0):
        match = self.match
        return {"damage_dealt": dealt, "damage_taken": taken, "hp": match.hp[0], "enemy_hp": match.hp[1],
                "shots": match.launchers[0].ammo - match.ammo[0], "seconds": match.time,
                "won": match.winner == match.teams[0]}
