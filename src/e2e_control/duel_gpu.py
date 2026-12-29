"""The 1v1 of duel.py, thousands of matches at a time on the GPU.

MuJoCo Warp runs the physics and draws the camera. Everything the simulator
does around them in Python is here as GPU kernels, line for line where it
matters: the wheel and gimbal control (physics.py, drivetrain.py), the balls
(balls.FastBalls), the rules and the bot (game.py) and the observations and
reward (duel.py). duel.DuelEnv stays the reference it is tested against.

A match that ends restarts at once: its reward, `done` and info are the old
match's, its observation the new one's.
"""

import math

import mujoco
import numpy as np
import torch
import warp as wp

wp.config.quiet = True  # before MuJoCo Warp starts it
import mujoco_warp as mjw
from tr_simulation_mujoco import balls as ball_model
from tr_simulation_mujoco.drivetrain import MOTOR_TORQUE_SLOPE, SPEED_INTEGRAL_TIME, TORQUE_MARGIN
from tr_simulation_mujoco.game import AIM_TOLERANCE, BALL_LIFETIME, HIT_SPEED
from tr_simulation_mujoco.physics import COMMAND_LIMITS, Simulation

from .duel import (ACTION_HZ, ACTIONS, CLEAR, CONTROL_HZ, CRUISES, FIELD, MANNERS, MOVER_SECONDS, MOVER_SPEED,
                   MOVER_SPINS, OPPONENTS, PRIVILEGED, SCALE, SPAWN_GAP, STATE, STEADY_SPIN, WHIRLS, WIN_BONUS, Duel)
from .sim import ARENA, match_config

BALLS = 32  # in play at once in a match; past that, the oldest leaves
SPAWNS = 4096  # places drawn in advance for robots to start at
# Contacts and constraint rows a match may need; `overflow` counts matches that ran out.
CONTACTS, ROWS = 64, 256
PLAYING, WON, LOST, DRAW = range(4)
STILL, MOVER, BOT, RIVAL = range(4)  # as in OPPONENTS
ITSELF = -1  # the manner of a player that nothing else drives
RESTLESS = MANNERS.index("restless")

_HZ = wp.constant(wp.float64(CONTROL_HZ))
_TICK = wp.constant(1.0 / CONTROL_HZ)
_LIFETIME = wp.constant(round(BALL_LIFETIME * CONTROL_HZ))  # control steps
_FIELD, _MOVER_SPEED, _MOVER_SECONDS, _STEADY_SPIN = (
    wp.constant(wp.vec2(*pair)) for pair in (FIELD, MOVER_SPEED, MOVER_SECONDS, STEADY_SPIN))
_CRUISES, _WHIRLS = (wp.constant(wp.types.vector(len(MANNERS), int)(*(int(name in kind) for name in MANNERS)))
                     for kind in (CRUISES, WHIRLS))
_PLANE, _BOX, _MESH = (int(getattr(mujoco.mjtGeom, f"mjGEOM_{kind}")) for kind in ("PLANE", "BOX", "MESH"))
_RIM = wp.constant(wp.types.matrix((7, 2), float)(*ball_model.RIM.ravel()))
_DEPTH = wp.constant(wp.types.vector(7, float)(*ball_model.DEPTH))


@wp.struct
class Robots:
    """Where each of the two robots' joints, motors, bodies and sites are, and their drive."""
    qpos: wp.array2d[int]  # x, y, heading, gimbal yaw, gimbal pitch
    dofs: wp.array2d[int]
    servos: wp.array2d[int]  # gimbal yaw, pitch
    wheel_dofs: wp.array2d[int]
    motors: wp.array2d[int]
    panels: wp.array2d[int]
    body: wp.array[int]
    tilt: wp.array[int]
    root: wp.array[int]
    muzzle: wp.array[int]
    lidar: wp.array[int]
    place: wp.array[wp.vec2]  # where their x and y joints are measured from
    wheels: wp.array2d[float]  # wheel speeds for a chassis velocity
    motor_gain: float
    motor_torque: float
    motor_free_speed: float
    servo_lag: wp.vec2  # damping over stiffness
    servo_reach: wp.vec2  # how far off a target may be before the torque limit
    pitch_low: float
    pitch_high: float


@wp.struct
class Rules:
    team: float  # the player's: 1 blue, -1 red, 0 either
    hp: int
    seconds: wp.float64
    damage: int
    ammo: int
    heat: float
    heat_limit: float
    cooling: float
    interval: wp.float64
    ball_speed: float
    ball_radius: float
    ball_drag: float  # per unit mass
    gravity: float
    timestep: float


@wp.struct
class Pose:
    """The simulator's state that the match reads."""
    qpos: wp.array2d[float]
    qvel: wp.array2d[float]
    xpos: wp.array2d[wp.vec3]
    geom_xpos: wp.array2d[wp.vec3]
    geom_xquat: wp.array2d[wp.quat]
    site_xpos: wp.array2d[wp.vec3]
    site_xquat: wp.array2d[wp.quat]
    cvel: wp.array2d[wp.spatial_vector]
    subtree_com: wp.array2d[wp.vec3]


@wp.struct
class Solids:
    """What balls strike, by geom id."""
    count: int
    geom: wp.array[int]
    kind: wp.array[int]
    size: wp.array[wp.vec3]
    reach: wp.array[float]  # bounding radius
    mesh: wp.array[wp.uint64]
    body: wp.array[int]
    root: wp.array[int]
    armour: wp.array[int]  # the robot whose plate it is, or -1


@wp.struct
class Fight:
    """The matches' own state."""
    rng: wp.array[wp.uint32]
    tick: wp.array[int]
    winner: wp.array[int]
    fresh: wp.array2d[int]  # just restarted: aim where the turret points
    aim: wp.array2d[wp.vec2]  # commanded turret heading in the world, and elevation
    last: wp.array3d[float]  # action
    command: wp.array3d[float]  # per robot: vx, vy, wz, gimbal yaw and pitch
    integral: wp.array3d[float]  # wheel speed loops
    hp: wp.array2d[int]
    before: wp.array2d[int]  # hp when the step began
    hits: wp.array2d[int]  # taken since the last update
    ammo: wp.array2d[int]
    heat: wp.array2d[float]
    ready: wp.array2d[wp.float64]
    spread: wp.array[float]  # of the bot's next shot
    opponent: wp.array[int]
    team: wp.array[float]  # the player's: 1 blue, -1 red
    # Of a driven player and the mover: its manner, the rate of its steady spin,
    # and its velocity in the world, spin, and until when.
    manner: wp.array2d[int]
    steady: wp.array2d[float]
    motion: wp.array2d[wp.vec4]
    ball: wp.array2d[wp.vec3]
    ball_velocity: wp.array2d[wp.vec3]
    ball_owner: wp.array2d[int]
    ball_fired: wp.array2d[int]


# --- aiming and firing


@wp.func
def _turn(q: wp.quat, v: wp.vec3) -> wp.vec3:
    """Rotate a vector by one of MuJoCo's quaternions, which put w first."""
    return wp.quat_rotate(wp.quat(q[1], q[2], q[3], q[0]), v)


@wp.func
def _unturn(q: wp.quat, v: wp.vec3) -> wp.vec3:
    return wp.quat_rotate_inv(wp.quat(q[1], q[2], q[3], q[0]), v)


@wp.func
def _wrap(angle: float) -> float:
    return angle - 2.0 * wp.pi * wp.round(angle / (2.0 * wp.pi))


@wp.func
def _bore(P: Pose, R: Robots, w: int, i: int) -> wp.vec3:
    return _turn(P.site_xquat[w, R.muzzle[i]], wp.vec3(1.0, 0.0, 0.0))


@wp.func
def _turret(P: Pose, R: Robots, w: int, i: int) -> wp.vec2:
    """cos and sin of the turret's heading, by its joints."""
    yaw = P.qpos[w, R.qpos[i, 2]] + P.qpos[w, R.qpos[i, 3]]
    return wp.vec2(wp.cos(yaw), wp.sin(yaw))


@wp.func
def _aim(P: Pose, R: Robots, w: int, i: int, heading: float, elevation: float) -> wp.vec2:
    """Match.aim: gimbal commands that hold a world heading and elevation."""
    joint = P.qpos[w, R.qpos[i, 3]]
    error = _wrap(heading - P.qpos[w, R.qpos[i, 2]] - joint)
    measured = wp.asin(wp.clamp(_bore(P, R, w, i)[2], -1.0, 1.0))
    return wp.vec2(joint + error - R.servo_lag[0] * P.qvel[w, R.dofs[i, 2]],
                   P.qpos[w, R.qpos[i, 4]] + elevation - measured)


@wp.func
def _drop(P: Pose, R: Robots, G: Rules, w: int, i: int, point: wp.vec3) -> float:
    """Match.drop: how far a ball falls on its way to `point`."""
    reach = wp.length(point - P.site_xpos[w, R.muzzle[i]])
    flight = (wp.exp(G.ball_drag * reach) - 1.0) / (G.ball_drag * G.ball_speed)
    return 0.5 * G.gravity * flight * flight


@wp.func
def _off(P: Pose, R: Robots, w: int, i: int, point: wp.vec3) -> float:
    """The angle between robot i's barrel and `point`."""
    to_go = wp.normalize(point - P.site_xpos[w, R.muzzle[i]])
    return wp.acos(wp.clamp(wp.dot(_bore(P, R, w, i), to_go), -1.0, 1.0))


@wp.func
def _plate(P: Pose, R: Robots, w: int, i: int, j: int) -> wp.vec3:
    """Duel.plate: the centre of the plate of robot j's that faces robot i."""
    muzzle = P.site_xpos[w, R.muzzle[i]]
    best = float(-2.0)
    point = wp.vec3()
    for k in range(4):
        site = R.panels[j, k]
        centre = P.site_xpos[w, site]
        facing = wp.dot(_turn(P.site_xquat[w, site], wp.vec3(1.0, 0.0, 0.0)), wp.normalize(muzzle - centre))
        if facing > best:
            best = facing
            point = centre
    return point


@wp.func
def _raised(P: Pose, R: Robots, G: Rules, w: int, i: int, point: wp.vec3) -> wp.vec3:
    """Where robot i has to point to land a ball on `point`."""
    return point + wp.vec3(0.0, 0.0, _drop(P, R, G, w, i, point))


@wp.func
def _fire(P: Pose, R: Robots, G: Rules, F: Fight, w: int, i: int, now: wp.float64) -> bool:
    """Match._fire: launch a ball if the heat, the feeder and the ammunition allow."""
    if now < F.ready[w, i] or F.heat[w, i] + G.heat > G.heat_limit or F.ammo[w, i] == 0:
        return False
    slot = int(0)
    for b in range(BALLS):
        if F.ball_owner[w, b] < 0:
            slot = b
            break
        if F.ball_fired[w, b] < F.ball_fired[w, slot]:
            slot = b
    bore = _bore(P, R, w, i)
    position = P.site_xpos[w, R.muzzle[i]] + (G.ball_radius + 0.001) * bore
    motion = P.cvel[w, R.tilt[i]]
    carried = wp.spatial_bottom(motion) + wp.cross(wp.spatial_top(motion), position - P.subtree_com[w, R.root[i]])
    F.ball[w, slot] = position
    F.ball_velocity[w, slot] = G.ball_speed * bore + carried
    F.ball_owner[w, slot] = i
    F.ball_fired[w, slot] = F.tick[w]
    F.ammo[w, i] = F.ammo[w, i] - 1
    F.heat[w, i] = F.heat[w, i] + G.heat
    F.ready[w, i] = now + G.interval
    return True


@wp.func
def _track(P: Pose, R: Robots, F: Fight, w: int, point: wp.vec3):
    """Match._aim, for robot 1: the barrel's line, not its pivot's, has to meet the point."""
    pivot = P.xpos[w, R.tilt[1]]
    up = _turn(P.site_xquat[w, R.muzzle[1]], wp.vec3(0.0, 0.0, 1.0))
    above = wp.dot(P.site_xpos[w, R.muzzle[1]] - pivot, up)
    to_go = point - pivot
    elevation = wp.atan2(to_go[2], wp.length(wp.vec2(to_go[0], to_go[1]))) - wp.asin(
        wp.min(1.0, above / wp.length(to_go)))
    gimbal = _aim(P, R, w, 1, wp.atan2(to_go[1], to_go[0]), elevation)
    F.command[w, 1, 3] = gimbal[0]
    F.command[w, 1, 4] = gimbal[1]


@wp.func
def _middle(P: Pose, R: Robots, w: int) -> wp.vec3:
    """Match.panel_centre, of robot 0."""
    height = float(0.0)
    for k in range(4):
        height += 0.25 * P.site_xpos[w, R.panels[0, k]][2]
    there = P.xpos[w, R.body[0]]
    return wp.vec3(there[0], there[1], height)


@wp.func
def _wander(P: Pose, R: Robots, F: Fight, w: int, i: int, now: float):
    """Duel.drive, into the robot's command."""
    top = wp.static(float(COMMAND_LIMITS[0]))
    if now >= F.motion[w, i][3]:
        rng = F.rng[w]
        here = P.xpos[w, R.body[i]]
        x = wp.randf(rng, -_FIELD[0], _FIELD[0]) - here[0]
        y = wp.randf(rng, -_FIELD[1], _FIELD[1]) - here[1]
        speed = wp.randf(rng, _MOVER_SPEED[0], _MOVER_SPEED[1]) * top / wp.max(wp.sqrt(x * x + y * y), 1.0e-6)
        spin = float(0.0)
        if wp.randf(rng) < MOVER_SPINS:
            spin = wp.randf(rng, -1.0, 1.0) * wp.static(float(COMMAND_LIMITS[2]))
        F.motion[w, i] = wp.vec4(speed * x, speed * y, spin, now + wp.randf(rng, _MOVER_SECONDS[0], _MOVER_SECONDS[1]))
        F.rng[w] = rng
    motion = F.motion[w, i]
    manner = F.manner[w, i]
    share = float(_CRUISES[manner])
    turret = _turret(P, R, w, i)
    F.command[w, i, 0] = share * (turret[0] * motion[0] + turret[1] * motion[1])
    F.command[w, i, 1] = share * (turret[0] * motion[1] - turret[1] * motion[0])
    F.command[w, i, 2] = wp.where(manner == RESTLESS, motion[2], float(_WHIRLS[manner]) * F.steady[w, i])


@wp.func
def _mover(P: Pose, R: Robots, G: Rules, F: Fight, w: int, now: float):
    """Duel._mover, for robot 1 against robot 0."""
    _wander(P, R, F, w, 1, now)
    _track(P, R, F, w, _raised(P, R, G, w, 1, _middle(P, R, w)))


@wp.func
def _bot(P: Pose, R: Robots, G: Rules, F: Fight, w: int, now: wp.float64):
    """Match._bot, for robot 1 against robot 0."""
    here = P.xpos[w, R.body[1]]
    there = P.xpos[w, R.body[0]]
    delta = there - here
    distance = wp.length(delta)
    if distance < 0.01:
        return
    t = float(now)
    vx = -0.8 + 0.45 * wp.sin(t * 1.4 + 1.0) - here[0]
    vy = delta[1] * (distance - 1.9) / distance
    turret = _turret(P, R, w, 1)
    F.command[w, 1, 0] = wp.clamp(turret[0] * vx + turret[1] * vy, -0.8, 0.8)
    F.command[w, 1, 1] = wp.clamp(turret[0] * vy - turret[1] * vx, -0.8, 0.8)
    if wp.mod(t + 1.7, 9.0) < 4.0:
        F.command[w, 1, 2] = 4.0
    point = _raised(P, R, G, w, 1, _middle(P, R, w) + wp.vec3(F.spread[w], 0.0, 0.0))
    _track(P, R, F, w, point)
    if _off(P, R, w, 1, point) < AIM_TOLERANCE and _fire(P, R, G, F, w, 1, now):
        rng = F.rng[w]
        F.ready[w, 1] = wp.max(F.ready[w, 1], now + wp.float64(wp.randf(rng, 0.8, 1.6)))
        F.spread[w] = wp.randf(rng, -0.23, 0.23)
        F.rng[w] = rng


# --- a control step


@wp.kernel
def _begin(action: wp.array3d[float], F: Fight):
    w, i = wp.tid()
    for k in range(6):
        F.last[w, i, k] = wp.clamp(action[w, i, k], -1.0, 1.0)
    F.before[w, i] = F.hp[w, i]


@wp.func
def _obey(scale: wp.array[float], P: Pose, R: Robots, F: Fight, w: int, i: int):
    """A player's action as its robot's command."""
    for k in range(3):
        F.command[w, i, k] = F.last[w, i, k] * scale[k]
    gimbal = _aim(P, R, w, i, F.aim[w, i][0], F.aim[w, i][1])
    F.command[w, i, 3] = gimbal[0]
    F.command[w, i, 4] = gimbal[1]


@wp.kernel
def _control(scale: wp.array[float], P: Pose, R: Robots, G: Rules, F: Fight):
    """What DuelEnv.step and Match.commands decide before each control step."""
    w = wp.tid()
    now = wp.float64(F.tick[w]) / _HZ
    # Everything holds still unless told otherwise below.
    for i in range(2):
        aim = F.aim[w, i] + _TICK * wp.vec2(F.last[w, i, 3] * scale[3], F.last[w, i, 4] * scale[4])
        F.aim[w, i] = wp.vec2(aim[0], wp.clamp(aim[1], R.pitch_low, R.pitch_high))
        for k in range(3):
            F.command[w, i, k] = 0.0
        for k in range(3, 5):
            F.command[w, i, k] = P.qpos[w, R.qpos[i, k]]
    if F.winner[w] != PLAYING:
        return
    if F.last[w, 0, 5] > 0.0:
        _fire(P, R, G, F, w, 0, now)
    if F.opponent[w] == RIVAL and F.last[w, 1, 5] > 0.0:
        _fire(P, R, G, F, w, 1, now)
    for i in range(2):
        F.heat[w, i] = wp.max(0.0, F.heat[w, i] - G.cooling * _TICK)
    if F.manner[w, 0] != ITSELF:
        _wander(P, R, F, w, 0, float(now))
        for k in range(3):
            F.last[w, 0, k] = F.command[w, 0, k] / scale[k]
    _obey(scale, P, R, F, w, 0)
    if F.opponent[w] == BOT:
        _bot(P, R, G, F, w, now)
    elif F.opponent[w] == MOVER:
        _mover(P, R, G, F, w, float(now))
    elif F.opponent[w] == RIVAL:
        _obey(scale, P, R, F, w, 1)


@wp.kernel
def _drive(P: Pose, R: Robots, G: Rules, F: Fight, ctrl: wp.array2d[float]):
    """WheelController.apply and Simulation._gimbals, before each physics step."""
    w, i = wp.tid()
    for k in range(2):
        rest = P.qpos[w, R.qpos[i, 3 + k]] + R.servo_lag[k] * P.qvel[w, R.dofs[i, 3 + k]]
        ctrl[w, R.servos[i, k]] = wp.clamp(F.command[w, i, 3 + k], rest - R.servo_reach[k], rest + R.servo_reach[k])
    pan = P.qpos[w, R.qpos[i, 3]]
    c, s = wp.cos(pan), wp.sin(pan)
    vx = F.command[w, i, 0]
    vy = F.command[w, i, 1]
    chassis = wp.vec3(c * vx - s * vy, s * vx + c * vy, F.command[w, i, 2])
    limit, gain = R.motor_torque, R.motor_gain
    for k in range(4):
        speed = P.qvel[w, R.wheel_dofs[i, k]]
        error = wp.dot(wp.vec3(R.wheels[k, 0], R.wheels[k, 1], R.wheels[k, 2]), chassis) - speed
        headroom = wp.clamp(MOTOR_TORQUE_SLOPE * (R.motor_free_speed - wp.abs(speed)), 0.0, limit)
        upper = wp.where(speed > 0.0, headroom, limit)
        lower = wp.where(speed < 0.0, -headroom, -limit)
        integral = float(F.integral[w, i, k])
        torque = gain * error + integral
        if not ((torque >= upper and error > 0.0) or (torque <= lower and error < 0.0)):
            integral += gain / SPEED_INTEGRAL_TIME * error * G.timestep
        integral = wp.clamp(integral, lower, upper)
        F.integral[w, i, k] = integral
        ctrl[w, R.motors[i, k]] = speed + wp.clamp(gain * error + integral, lower, upper) / gain


# --- balls


@wp.func
def _cast(P: Pose, S: Solids, w: int, near: wp.uint64, origin: wp.vec3, direction: wp.vec3, limit: float):
    """The nearest solid along a ray, out of `near` (one bit each): its distance and index, or -1."""
    first = float(limit)
    struck = int(-1)
    for k in range(S.count):
        if (near >> wp.uint64(k)) & wp.uint64(1) == wp.uint64(0):
            continue
        turn = P.geom_xquat[w, S.geom[k]]
        p = _unturn(turn, origin - P.geom_xpos[w, S.geom[k]])
        v = _unturn(turn, direction)
        t = float(-1.0)
        if S.kind[k] == _MESH:
            hit = wp.mesh_query_ray(S.mesh[k], p, v, first)
            if hit.result:
                t = hit.t
        elif S.kind[k] == _PLANE:
            if v[2] < 0.0:  # from above, within its edges if it has any
                t = -p[2] / v[2]
                for a in range(2):
                    if S.size[k][a] > 0.0 and wp.abs(p[a] + t * v[a]) > S.size[k][a]:
                        t = -1.0
        else:
            enter = float(-1.0e9)
            leave = float(1.0e9)
            for a in range(3):
                half = float(S.size[k][a])
                if wp.abs(v[a]) < 1.0e-9:
                    if wp.abs(p[a]) > half:
                        leave = -1.0
                    continue
                t1, t2 = (-half - p[a]) / v[a], (half - p[a]) / v[a]
                enter = wp.max(enter, wp.min(t1, t2))
                leave = wp.min(leave, wp.max(t1, t2))
            if leave >= wp.max(enter, 0.0):
                t = wp.where(enter >= 0.0, enter, leave)
        if t >= 0.0 and t < first:
            first = t
            struck = k
    return first, struck


@wp.func
def _around(P: Pose, S: Solids, w: int, centre: wp.vec3, margin: float) -> wp.uint64:
    """The solids within `margin` of a point, one bit each."""
    near = wp.uint64(0)
    for k in range(S.count):
        offset = centre - P.geom_xpos[w, S.geom[k]]
        gap = wp.length(offset) - S.reach[k]
        if S.kind[k] == _BOX and gap < margin:
            local = _unturn(P.geom_xquat[w, S.geom[k]], offset)
            gap = wp.length(local - wp.max(wp.min(local, S.size[k]), -S.size[k]))
        elif S.kind[k] == _PLANE:
            gap = _unturn(P.geom_xquat[w, S.geom[k]], offset)[2]
        if gap < margin:
            near = near | (wp.uint64(1) << wp.uint64(k))
    return near


@wp.func
def _bounce(P: Pose, S: Solids, F: Fight, G: Rules, w: int, b: int, k: int, point: wp.vec3, normal: wp.vec3,
            arriving: wp.vec3, velocity: wp.vec3) -> wp.vec3:
    """One contact of FastBalls._strike: count a hit on armour, and rebound."""
    motion = P.cvel[w, S.body[k]]
    surface = wp.spatial_bottom(motion) + wp.cross(wp.spatial_top(motion), point - P.subtree_com[w, S.root[k]])
    robot = S.armour[k]
    owner = F.ball_owner[w, b]
    if robot >= 0 and robot != owner and wp.dot(surface - arriving, normal) >= HIT_SPEED:
        wp.atomic_add(F.hits, w, robot, 1)
    relative = velocity - surface
    approach = -wp.dot(relative, normal)
    if approach <= 0.0:
        return velocity
    sliding = relative + approach * normal
    slip = wp.length(sliding)
    grip = wp.min(ball_model.FRICTION * (1.0 + ball_model.RESTITUTION) * approach, 2.0 / 7.0 * slip) / wp.max(
        slip, 1.0e-9)
    return surface + (1.0 - grip) * sliding + ball_model.RESTITUTION * approach * normal


@wp.kernel
def _fly(P: Pose, S: Solids, G: Rules, F: Fight):
    """FastBalls._fly, before each physics step."""
    w, b = wp.tid()
    if F.ball_owner[w, b] < 0:
        return
    dt, radius = G.timestep, G.ball_radius
    velocity = F.ball_velocity[w, b]
    velocity = velocity + dt * (wp.vec3(0.0, 0.0, -G.gravity) - G.ball_drag * wp.length(velocity) * velocity)
    F.ball_velocity[w, b] = velocity
    speed = wp.length(velocity)
    direction = velocity / wp.max(speed, 1.0e-9)
    centre = F.ball[w, b]
    reach = speed * dt
    near = _around(P, S, w, centre, reach + 2.0 * radius + 0.02)
    if near == wp.uint64(0):
        F.ball[w, b] = centre + reach * direction
        return
    # balls.rim_starts: rays from the centre and around the rim, along the way.
    side = wp.vec3(0.0, direction[2], -direction[1])
    if wp.abs(direction[2]) < 0.9:
        side = wp.vec3(direction[1], -direction[0], 0.0)
    side = wp.normalize(side)
    across = wp.cross(direction, side)
    clear = float(1.0e9)
    distance = float(0.0)
    first = int(-1)
    origin = centre
    for r in range(7):
        start = centre + radius * (_RIM[r, 0] * side + _RIM[r, 1] * across)
        depth = radius * _DEPTH[r]
        t, k = _cast(P, S, w, near, start, direction, reach + depth)
        if k >= 0 and t - depth < clear:
            clear = t - depth
            distance = t
            first = k
            origin = start
    if first < 0:
        F.ball[w, b] = centre + reach * direction
        return
    centre = centre + wp.max(clear, 0.0) * direction
    F.ball[w, b] = centre
    # FastBalls._strike: every plate touched, and what the sweep met.
    arriving = velocity
    met = bool(False)
    for k in range(S.count):
        if S.kind[k] != _BOX or (S.armour[k] < 0 and k != first):
            continue
        turn = P.geom_xquat[w, S.geom[k]]
        middle = P.geom_xpos[w, S.geom[k]]
        local = _unturn(turn, centre - middle)
        point = middle + _turn(turn, wp.max(wp.min(local, S.size[k]), -S.size[k]))
        gap = wp.length(centre - point)
        if gap > 1.0e-6 and (gap <= radius + ball_model.SKIN or k == first):
            velocity = _bounce(P, S, F, G, w, b, k, point, (centre - point) / gap, arriving, velocity)
            met = met or k == first
    if not met:
        point = origin + distance * direction
        normal = centre - point
        a, d = 0.1 * radius * side, 0.1 * radius * across
        t1, k1 = _cast(P, S, w, near, origin + a, direction, distance + 0.05)
        t2, k2 = _cast(P, S, w, near, origin + d, direction, distance + 0.05)
        if k1 == first and k2 == first:
            normal = wp.cross(a + (t1 - distance) * direction, d + (t2 - distance) * direction)
        normal = wp.normalize(normal)
        if wp.dot(normal, direction) > 0.0:
            normal = -normal
        velocity = _bounce(P, S, F, G, w, b, first, point, normal, arriving, velocity)
    F.ball_velocity[w, b] = velocity


@wp.kernel
def _update(G: Rules, F: Fight):
    """Match.update, after each control step."""
    w = wp.tid()
    F.tick[w] = F.tick[w] + 1
    now = wp.float64(F.tick[w]) / _HZ
    if F.winner[w] == PLAYING:
        for i in range(2):
            F.hp[w, i] = wp.max(0, F.hp[w, i] - G.damage * F.hits[w, i])
        mine = F.hp[w, 0]
        theirs = F.hp[w, 1]
        if wp.min(mine, theirs) == 0 or now >= G.seconds:
            F.winner[w] = wp.where(mine == theirs, DRAW, wp.where(mine > theirs, WON, LOST))
    F.hits[w, 0] = 0
    F.hits[w, 1] = 0
    # FastBalls.hold.
    for b in range(BALLS):
        if (wp.length(F.ball_velocity[w, b]) < HIT_SPEED or F.ball[w, b][2] < 0.0
                or F.tick[w] - F.ball_fired[w, b] > _LIFETIME):
            F.ball_owner[w, b] = -1


# --- episodes


@wp.kernel
def _finish(P: Pose, G: Rules, F: Fight, reward: wp.array[float], done: wp.array[bool], info: wp.array2d[float],
            overflow: wp.array[int]):
    w = wp.tid()
    # A match whose physics broke down ends without a result.
    broken = bool(False)
    for q in range(P.qpos.shape[1]):
        broken = broken or not wp.isfinite(P.qpos[w, q]) or wp.abs(P.qpos[w, q]) > 1.0e4
    dealt = F.before[w, 1] - F.hp[w, 1]
    taken = F.before[w, 0] - F.hp[w, 0]
    winner = F.winner[w]
    bonus = wp.where(winner == WON, WIN_BONUS, wp.where(winner == LOST, -WIN_BONUS, 0.0))
    reward[w] = wp.where(broken, 0.0, float(dealt - taken) / float(G.hp) + bonus)
    done[w] = winner != PLAYING or broken
    info[w, 0] = float(dealt)
    info[w, 1] = float(taken)
    info[w, 2] = float(F.hp[w, 0])
    info[w, 3] = float(F.hp[w, 1])
    info[w, 4] = float(G.ammo - F.ammo[w, 0])
    info[w, 5] = float(wp.float64(F.tick[w]) / _HZ)
    info[w, 6] = wp.where(winner == WON, 1.0, 0.0)
    info[w, 7] = wp.where(broken, 1.0, 0.0)
    info[w, 8] = wp.where(overflow[w] != 0, 1.0, 0.0)
    info[w, 9] = float(F.opponent[w])


@wp.kernel
def _restart(done: wp.array[bool], start: wp.array[float], spawns: wp.array2d[wp.vec4], R: Robots, G: Rules, F: Fight,
             qpos: wp.array2d[float], qvel: wp.array2d[float], warmstart: wp.array2d[float],
             ctrl: wp.array2d[float], overflow: wp.array[int], odds: wp.array[float], manners: wp.array2d[float]):
    w = wp.tid()
    if not done[w]:
        return
    rng = F.rng[w]
    for q in range(qpos.shape[1]):
        qpos[w, q] = start[q]
    for v in range(qvel.shape[1]):
        qvel[w, v] = 0.0
        warmstart[w, v] = 0.0
    a, b = wp.vec4(), wp.vec4()
    for _ in range(64):
        a = spawns[0, wp.randi(rng, 0, spawns.shape[1])]
        b = spawns[1, wp.randi(rng, 0, spawns.shape[1])]
        if wp.length(wp.vec2(a[0] - b[0], a[1] - b[1])) >= SPAWN_GAP:
            break
    for i in range(2):
        place = wp.where(i == 0, a, b)
        qpos[w, R.qpos[i, 0]] = place[0] - R.place[i][0]
        qpos[w, R.qpos[i, 1]] = place[1] - R.place[i][1]
        qpos[w, R.qpos[i, 2]] = place[2]
        qpos[w, R.qpos[i, 3]] = place[3]
        for k in range(2):
            ctrl[w, R.servos[i, k]] = qpos[w, R.qpos[i, 3 + k]]
        for k in range(4):
            F.integral[w, i, k] = 0.0
            ctrl[w, R.motors[i, k]] = 0.0
        F.hp[w, i] = G.hp
        F.before[w, i] = G.hp
        F.hits[w, i] = 0
        F.ammo[w, i] = G.ammo
        F.heat[w, i] = 0.0
        F.ready[w, i] = wp.float64(0.0)
        F.fresh[w, i] = 1
        for k in range(6):
            F.last[w, i, k] = 0.0
    for k in range(BALLS):
        F.ball_owner[w, k] = -1
    F.spread[w] = wp.randf(rng, -0.23, 0.23)
    for i in range(2):
        F.motion[w, i] = wp.vec4()
        rate = wp.randf(rng, _STEADY_SPIN[0], _STEADY_SPIN[1]) * wp.static(float(COMMAND_LIMITS[2]))
        F.steady[w, i] = wp.where(wp.randf(rng) < 0.5, rate, -rate)
        chance = wp.randf(rng)
        F.manner[w, i] = ITSELF
        for k in range(wp.static(len(MANNERS))):
            if chance < manners[i, k]:
                F.manner[w, i] = k
                break
    drawn = wp.randf(rng)
    F.opponent[w] = wp.where(drawn < odds[0], STILL, wp.where(drawn < odds[1], MOVER, wp.where(
        drawn < odds[2], BOT, RIVAL)))
    F.team[w] = G.team
    if G.team == 0.0:
        F.team[w] = wp.where(wp.randf(rng) < 0.5, 1.0, -1.0)
    F.tick[w] = 0
    F.winner[w] = PLAYING
    F.rng[w] = rng
    overflow[w] = 0


@wp.func
def _clear_shot(P: Pose, R: Robots, S: Solids, w: int, i: int, j: int, plate: wp.vec3) -> bool:
    """Duel.clear_shot: whether nothing solid stands between robot i's muzzle and robot j's plate."""
    muzzle = P.site_xpos[w, R.muzzle[i]]
    reach = wp.length(plate - muzzle)
    _, k = _cast(P, S, w, ~wp.uint64(0), muzzle, (plate - muzzle) / reach, reach - CLEAR)
    return k < 0 or S.root[k] == R.root[j]


@wp.kernel
def _observe(P: Pose, R: Robots, S: Solids, G: Rules, F: Fight, state: wp.array3d[float],
             privileged: wp.array3d[float]):
    """DuelEnv._state and DuelEnv._privileged, for robot i against robot j."""
    w, i = wp.tid()
    j = 1 - i
    bore = _bore(P, R, w, i)
    heading, elevation = wp.atan2(bore[1], bore[0]), wp.asin(wp.clamp(bore[2], -1.0, 1.0))
    if F.fresh[w, i] != 0:
        F.aim[w, i] = wp.vec2(heading, elevation)
        F.fresh[w, i] = 0
    yaw = P.qpos[w, R.qpos[i, 3]]
    turret = _turret(P, R, w, i)
    c, s = turret[0], turret[1]
    vx = P.qvel[w, R.dofs[i, 0]]
    vy = P.qvel[w, R.dofs[i, 1]]
    where = P.site_xpos[w, R.lidar[i]]
    spin = wp.static(float(COMMAND_LIMITS[2]))
    state[w, i, 0] = wp.sin(yaw)
    state[w, i, 1] = wp.cos(yaw)
    state[w, i, 2] = P.qpos[w, R.qpos[i, 4]]
    state[w, i, 3] = P.qvel[w, R.dofs[i, 3]] / 5.0
    state[w, i, 4] = P.qvel[w, R.dofs[i, 4]] / 5.0
    state[w, i, 5] = c * vx + s * vy
    state[w, i, 6] = c * vy - s * vx
    state[w, i, 7] = P.qvel[w, R.dofs[i, 2]] / spin
    state[w, i, 8] = where[0] / wp.static(FIELD[0])
    state[w, i, 9] = where[1] / wp.static(FIELD[1])
    state[w, i, 10] = wp.sin(heading)
    state[w, i, 11] = wp.cos(heading)
    state[w, i, 12] = elevation
    state[w, i, 13] = _wrap(F.aim[w, i][0] - heading)
    state[w, i, 14] = F.aim[w, i][1] - elevation
    state[w, i, 15] = float(F.hp[w, i]) / float(G.hp)
    state[w, i, 16] = wp.where(i == 0, F.team[w], -F.team[w])
    state[w, i, 17] = 1.0 - float(wp.float64(F.tick[w]) / _HZ / G.seconds)
    for k in range(6):
        state[w, i, 18 + k] = F.last[w, i, k]
    if privileged.shape[0] == 0:
        return
    offset = P.xpos[w, R.body[j]] - P.xpos[w, R.body[i]]
    mx, my = P.qvel[w, R.dofs[j, 0]] - vx, P.qvel[w, R.dofs[j, 1]] - vy
    enemy = _bore(P, R, w, j)
    facing = wp.atan2(enemy[1], enemy[0]) - wp.atan2(s, c)
    plate = _plate(P, R, w, i, j)
    point = _raised(P, R, G, w, i, plate)
    line = point - P.site_xpos[w, R.muzzle[i]]
    chassis = P.qpos[w, R.qpos[j, 2]] - wp.atan2(s, c)
    privileged[w, i, 0] = (c * offset[0] + s * offset[1]) / 5.0
    privileged[w, i, 1] = (c * offset[1] - s * offset[0]) / 5.0
    privileged[w, i, 2] = offset[2]
    privileged[w, i, 3] = c * mx + s * my
    privileged[w, i, 4] = c * my - s * mx
    privileged[w, i, 5] = wp.sin(facing)
    privileged[w, i, 6] = wp.cos(facing)
    privileged[w, i, 7] = P.qvel[w, R.dofs[j, 2]] / spin
    privileged[w, i, 8] = _off(P, R, w, j, _raised(P, R, G, w, j, _plate(P, R, w, j, i)))
    privileged[w, i, 9] = _off(P, R, w, i, point)
    privileged[w, i, 10] = float(F.hp[w, j]) / float(G.hp)
    privileged[w, i, 11] = F.heat[w, i] / G.heat_limit
    privileged[w, i, 12] = F.heat[w, j] / G.heat_limit
    privileged[w, i, 13] = float(F.ammo[w, i]) / float(G.ammo)
    privileged[w, i, 14] = float(F.ammo[w, j]) / float(G.ammo)
    privileged[w, i, 15] = _wrap(wp.atan2(line[1], line[0]) - heading)
    privileged[w, i, 16] = wp.atan2(line[2], wp.length(wp.vec2(line[0], line[1]))) - elevation
    privileged[w, i, 17] = wp.where(_clear_shot(P, R, S, w, i, j, plate), 1.0, 0.0)
    privileged[w, i, 18] = wp.sin(chassis)
    privileged[w, i, 19] = wp.cos(chassis)


@wp.kernel
def _recolour(F: Fight, painted: float, swapped: wp.array[bool]):
    """Which matches the camera shows in the colours the model was not built with."""
    w = wp.tid()
    swapped[w] = F.team[w] != painted


# `opponent` is the index in OPPONENTS of the one just played.
INFO = ("damage_dealt", "damage_taken", "hp", "enemy_hp", "shots", "seconds", "won", "broken", "overflow", "opponent")


def chances(what, names, choice):
    """One of `names`, or the odds of each, as what a number drawn from 0 to 1 is compared with."""
    odds = choice if isinstance(choice, dict) else {choice: 1}
    weights = np.array([odds.get(name, 0) for name in names], float)
    if set(odds) - set(names) or weights.min() < 0 or weights.sum() <= 0:
        raise ValueError(f"{what} must be one of {', '.join(names)}, or the odds of each")
    cumulative = np.cumsum(weights / weights.sum())
    cumulative[np.flatnonzero(weights)[-1]:] = 2  # rounding never draws one with no chance
    return cumulative.astype(np.float32)


class DuelBatch:
    """`worlds` matches at once. Everything in and out is a torch tensor on
    `device`, with one row per match, and safe to keep. The GPU's rounding
    varies from run to run, so the same seed starts the same matches but need
    not play them out the same."""

    def __init__(self, worlds, opponent="bot", image_size=None, blue=True, seconds=60, random_spawns=True,
                 privileged=False, rival=False, shadows=False, seed=0, device="cuda:0", manner="restless",
                 driver=None, **config):
        """As DuelEnv, but the camera is off unless image_size is given, and
        draws no shadows unless asked. blue: also None, for either colour,
        drawn for each match. opponent, manner, driver: also a mix, as the odds
        of each: {"still": 1, "mover": 1, "bot": 2}. rival: let step() play the
        opponents called "rival" too; obs["rival"] is then their observation."""
        width, height = image_size or (480, 300)
        self.cfg = match_config(width, height, **{
            "player_controller": "ros", "game_roster": "in26/in26", "game_ball_physics": False,
            "blue": blue is not False, "match_seconds": seconds, "control_freq": CONTROL_HZ,
            "enable_cv_cam": image_size is not None, **config})
        if self.cfg.countdown_seconds or self.cfg.game_roster != "in26/in26":
            raise ValueError("the GPU version plays IN26 1v1s without a countdown")
        self.worlds, self.device = worlds, device
        self.sim = Simulation(self.cfg, ARENA)
        self.match = Duel(self.sim, self.cfg)
        model = self.sim.model
        # Nothing here reads MuJoCo's own sensors.
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SENSOR
        with wp.ScopedDevice(device):
            self.model = mjw.put_model(model)
            self.data = mjw.put_data(model, self.sim.data, nworld=worlds, nconmax=CONTACTS, njmax=ROWS)
            self._robots, self._rules = self._describe_robots(), self._describe_rules(blue)
            self._solids = self._describe_solids()
            self._pose = Pose()
            for name in ("qpos", "qvel", "xpos", "geom_xpos", "geom_xquat", "site_xpos", "site_xquat", "cvel",
                         "subtree_com"):
                setattr(self._pose, name, getattr(self.data, name))
            self.fight = self._new_fight(seed)
            self._start = wp.array(self.sim.data.qpos, dtype=float)
            self._spawns = wp.array(self._draw_spawns(random_spawns, seed), dtype=wp.vec4)
            self._scale = wp.array(SCALE, dtype=float)
            self.sides = 2 if rival else 1
            self._odds = wp.zeros(len(OPPONENTS), dtype=float)
            self.set_opponent(opponent)
            self._manners = wp.array(np.array([np.zeros(len(MANNERS)) if driver is None else
                                               chances("driver", MANNERS, driver),
                                               chances("manner", MANNERS, manner)], np.float32), dtype=float)
            self._action = wp.zeros((worlds, 2, len(ACTIONS)), dtype=float)
            self._reward, self._done = wp.zeros(worlds, dtype=float), wp.zeros(worlds, dtype=bool)
            self._info = wp.zeros((worlds, len(INFO)), dtype=float)
            self._state = wp.zeros((worlds, self.sides, len(STATE)), dtype=float)
            self._privileged = wp.zeros((worlds if privileged else 0, self.sides, len(PRIVILEGED)), dtype=float)
            self.camera = None
            if image_size:
                from .camera_gpu import BatchCamera
                self.camera = BatchCamera(self.sim, self.cfg, self.model, self.data, shadows)
            self._begin_graph = self._capture(self._restart_and_look)
            self._step_graph = self._capture(self._advance)
        self.reset()

    # --- playing

    def set_opponent(self, opponent):
        """One of OPPONENTS, or the odds of each. For matches that start from now on."""
        cumulative = chances("opponent", OPPONENTS, opponent)
        if cumulative[BOT] < 1 and self.sides == 1:
            raise ValueError("a rival needs DuelBatch(rival=True)")
        self._odds.assign(cumulative)

    def stagger(self):
        """Make the matches just reset end at different times, as if each had
        already run a random part of its length."""
        ticks = round(self.cfg.match_seconds * CONTROL_HZ)
        wp.to_torch(self.fight.tick).random_(0, ticks)

    @property
    def opponent(self):
        """The index in OPPONENTS of each match's opponent."""
        return wp.to_torch(self.fight.opponent).long()

    def reset(self, seed=None):
        """Restart every match, from the same places and with the same luck for the same seed."""
        if seed is not None:
            self._seed(self.fight.rng, seed)
        self._done.fill_(True)
        self._launch(self._begin_graph)
        self._done.fill_(False)
        self._draw()
        return self._observation()

    def step(self, action, rival=None):
        """`action`, and `rival` for the rivals': worlds x 6 (ACTIONS). Returns
        observation, reward, done and info."""
        for side, wanted in enumerate((action, rival)[:self.sides]):
            wanted = torch.as_tensor(wanted, dtype=torch.float32, device=self.device)
            if wanted.shape != (self.worlds, len(ACTIONS)):
                raise ValueError(f"action must be {(self.worlds, len(ACTIONS))}, not {tuple(wanted.shape)}")
            wp.to_torch(self._action)[:, side] = torch.nan_to_num(wanted)
        self._launch(self._step_graph)
        self._draw()
        info = wp.to_torch(self._info).clone()
        return (self._observation(), wp.to_torch(self._reward).clone(), wp.to_torch(self._done).clone(),
                {name: info[:, k] for k, name in enumerate(INFO)})

    def _observation(self):
        both = {"state": wp.to_torch(self._state).clone()}
        if self._privileged.size:
            both["privileged"] = wp.to_torch(self._privileged).clone()
        out = {name: values[:, 0] for name, values in both.items()}
        if self.sides == 2:
            out["rival"] = {name: values[:, 1] for name, values in both.items()}
        if self.camera:
            out["image"] = wp.to_torch(self.camera.image).clone()
        return out

    def _capture(self, work):
        with wp.ScopedCapture() as capture:
            work()
        return capture.graph

    def _launch(self, graph):
        """Run a captured graph between torch's work before it and after it."""
        torch.cuda.synchronize(self.device)
        wp.capture_launch(graph)
        wp.synchronize_device(self.device)

    def _draw(self):
        if self.camera:
            with wp.ScopedDevice(self.device):
                wp.launch(_recolour, self.worlds, [self.fight, 1. if self.cfg.blue else -1., self.camera.swapped])
                self.camera.capture()
                wp.synchronize_device(self.device)

    def _refresh(self):
        """Where everything is and how it moves, which mj_step leaves one step behind."""
        mjw.kinematics(self.model, self.data)
        mjw.com_pos(self.model, self.data)
        mjw.com_vel(self.model, self.data)

    def _advance(self):
        n, P, R, G, F = self.worlds, self._pose, self._robots, self._rules, self.fight
        wp.launch(_begin, (n, 2), [self._action, F])
        for tick in range(CONTROL_HZ // ACTION_HZ):
            if tick:
                self._refresh()
            wp.launch(_control, n, [self._scale, P, R, G, F])
            for _ in range(self.sim.substeps):
                wp.launch(_drive, (n, 2), [P, R, G, F, self.data.ctrl])
                wp.launch(_fly, (n, BALLS), [P, self._solids, G, F])
                mjw.step(self.model, self.data)
            wp.launch(_update, n, [G, F])
        wp.launch(_finish, n, [P, G, F, self._reward, self._done, self._info, self.data.overflow])
        self._restart_and_look()

    def _restart_and_look(self):
        n, d = self.worlds, self.data
        wp.launch(_restart, n, [self._done, self._start, self._spawns, self._robots, self._rules, self.fight,
                                d.qpos, d.qvel, d.qacc_warmstart, d.ctrl, d.overflow, self._odds, self._manners])
        self._refresh()
        wp.launch(_observe, (n, self.sides), [self._pose, self._robots, self._solids, self._rules, self.fight,
                                              self._state, self._privileged])

    # --- setting up

    def _describe_robots(self):
        model, robots = self.sim.model, self.sim.robots
        out, drive = Robots(), robots[0].wheels.drive
        out.qpos = wp.array([r.qpos for r in robots], dtype=int)
        out.dofs = wp.array([r.dofs for r in robots], dtype=int)
        out.servos = wp.array([r.gimbal for r in robots], dtype=int)
        out.wheel_dofs = wp.array([r.wheels.dofs for r in robots], dtype=int)
        out.motors = wp.array([r.wheels.actuators for r in robots], dtype=int)
        out.panels = wp.array([r.panels for r in robots], dtype=int)
        for name in ("body", "tilt", "muzzle", "lidar"):
            setattr(out, name, wp.array([getattr(r, name) for r in robots], dtype=int))
        out.root = wp.array([model.body_rootid[r.tilt] for r in robots], dtype=int)
        out.place = wp.array([model.body_pos[r.body][:2] for r in robots], dtype=wp.vec2)
        out.wheels = wp.array(robots[0].wheels.jacobian, dtype=float)
        out.motor_gain, out.motor_free_speed = drive.speed_gain, drive.motor_free_speed
        out.motor_torque = TORQUE_MARGIN * drive.motor_torque
        out.servo_lag = wp.vec2(*self.sim._servo_lag[:2])
        out.servo_reach = wp.vec2(*self.sim._servo_reach[:2])
        out.pitch_low, out.pitch_high = map(float, self.match.pitch_limits)
        return out

    def _describe_rules(self, blue):
        out, launcher, cfg = Rules(), self.match.launchers[0], self.cfg
        out.team = {True: 1., False: -1., None: 0.}[blue]
        out.hp, out.seconds, out.damage = cfg.robot_hp, float(cfg.match_seconds), cfg.game_damage
        out.ammo, out.heat, out.heat_limit = launcher.ammo, launcher.heat, launcher.heat_limit
        out.cooling, out.interval = launcher.cooling, launcher.interval
        out.ball_speed, out.ball_radius = launcher.speed, launcher.radius
        out.ball_drag = ball_model.drag(launcher.radius) / launcher.mass
        out.gravity, out.timestep = -self.sim.model.opt.gravity[2], self.sim.model.opt.timestep
        return out

    def _describe_solids(self):
        model, armour = self.sim.model, self.match.armour
        solid, groups = ball_model.ball_solids(model)
        geoms = np.flatnonzero(solid & (groups[model.geom_group] > 0))
        kinds = model.geom_type[geoms]
        if len(geoms) > 64 or not np.isin(kinds, (_PLANE, _BOX, _MESH)).all():
            raise ValueError("balls can only strike up to 64 planes, boxes and meshes")
        self._meshes = {}
        for data in set(model.geom_dataid[geoms[kinds == _MESH]].tolist()):
            verts, faces = model.mesh_vertadr[data], model.mesh_faceadr[data]
            self._meshes[data] = wp.Mesh(
                wp.array(model.mesh_vert[verts:verts + model.mesh_vertnum[data]], dtype=wp.vec3),
                wp.array(model.mesh_face[faces:faces + model.mesh_facenum[data]].ravel(), dtype=int))
        bodies = model.geom_bodyid[geoms]
        out = Solids()
        out.count = len(geoms)
        out.geom, out.kind = wp.array(geoms, dtype=int), wp.array(kinds, dtype=int)
        out.size = wp.array(model.geom_size[geoms], dtype=wp.vec3)
        out.reach = wp.array(model.geom_rbound[geoms], dtype=float)
        out.mesh = wp.array([self._meshes[data].id if kind == _MESH else 0
                             for data, kind in zip(model.geom_dataid[geoms].tolist(), kinds)], dtype=wp.uint64)
        out.body, out.root = wp.array(bodies, dtype=int), wp.array(model.body_rootid[bodies], dtype=int)
        out.armour = wp.array([armour.get(geom, -1) for geom in geoms.tolist()], dtype=int)
        return out

    def _new_fight(self, seed):
        n, out = self.worlds, Fight()
        for name, shape, kind in (
                ("rng", n, wp.uint32), ("tick", n, int), ("winner", n, int), ("fresh", (n, 2), int),
                ("aim", (n, 2), wp.vec2), ("last", (n, 2, len(ACTIONS)), float), ("command", (n, 2, 5), float),
                ("integral", (n, 2, 4), float), ("hp", (n, 2), int), ("before", (n, 2), int), ("hits", (n, 2), int),
                ("ammo", (n, 2), int), ("heat", (n, 2), float), ("ready", (n, 2), wp.float64), ("spread", n, float),
                ("opponent", n, int), ("team", n, float), ("manner", (n, 2), int),
                ("steady", (n, 2), float), ("motion", (n, 2), wp.vec4),
                ("ball", (n, BALLS), wp.vec3), ("ball_velocity", (n, BALLS), wp.vec3),
                ("ball_owner", (n, BALLS), int), ("ball_fired", (n, BALLS), int)):
            setattr(out, name, wp.zeros(shape, dtype=kind))
        self._seed(out.rng, seed)
        return out

    def _seed(self, rng, seed):
        rng.assign(np.random.default_rng(seed).integers(0, 2 ** 32, self.worlds, dtype=np.uint32))

    def _draw_spawns(self, random_spawns, seed):
        """For each robot, places (x, y, heading, gimbal yaw) to start at: where
        the match puts it, or drawn as DuelEnv._spawn does, on open floor."""
        sim, robots = self.sim, self.sim.robots
        model, data = sim.model, mujoco.MjData(sim.model)
        offsets = np.array([[*model.body_pos[r.body][:2], 0, 0] for r in robots])
        if not random_spawns:
            return np.array([[sim.data.qpos[r.qpos[:4]]] for r in robots]) + offsets[:, None]
        rng, places = np.random.default_rng(seed), []
        root, floor = model.body_rootid[model.geom_bodyid], model.geom("floor").id
        data.qpos[:] = sim.data.qpos
        while len(places) < SPAWNS:
            drawn = rng.uniform((-FIELD[0], -FIELD[1], -math.pi, -math.pi), (*FIELD, math.pi, math.pi), (2, 4))
            if np.linalg.norm(drawn[0, :2] - drawn[1, :2]) < SPAWN_GAP:
                continue
            for robot, place, offset in zip(robots, drawn, offsets):
                data.qpos[robot.qpos[:4]] = place - offset
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_collision(model, data)
            pairs = np.column_stack((data.contact.geom1, data.contact.geom2))
            blocked = set(root[pairs[(pairs != floor).all(axis=1)]].ravel().tolist())
            places += [place for robot, place in zip(robots, drawn) if robot.body not in blocked]
        return np.array([places[:SPAWNS]] * 2)
