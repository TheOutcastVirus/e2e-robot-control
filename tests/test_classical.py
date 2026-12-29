"""The team's auto-aim in our simulator. Needs classical/build.sh and `uv sync --group classical`."""

import math

import numpy as np
import pytest

from e2e_control import aiming
from e2e_control.classical import BUILT, Detector, Stack
from e2e_control.duel import CONTROL_HZ, DuelEnv

pytest.importorskip("onnx")
if not (BUILT / "library_path").exists():
    pytest.skip("the team's nodes are not built", allow_module_level=True)
import mujoco

AWAY = 2.  # m


@pytest.fixture(scope="module")
def env():
    env = DuelEnv("still", image_size=(1920, 1200), random_spawns=False, driver="parked")
    env.reset(seed=1)
    model, data, (me, foe) = env.sim.model, env.sim.data, env.sim.robots
    data.qpos[me.qpos] = *(np.array([-2., 0.]) - model.body_pos[me.body][:2]), 0, .1, 0
    data.qpos[foe.qpos[:3]] = *(np.array([AWAY - 2, .1]) - model.body_pos[foe.body][:2]), math.pi
    mujoco.mj_forward(model, data)
    yield env
    env.close()


@pytest.fixture(scope="module")
def seen(env):
    """What the camera shows, and the plates found in it."""
    image = np.ascontiguousarray(env.renderers.capture("front")[..., ::-1])
    return image, Detector()(image)


def test_the_detector_finds_the_plate_where_it_is(env, seen):
    camera, cfg = env.sim.data.camera("front"), env.cfg
    x, y, z = camera.xmat.reshape(3, 3).T @ (env.match.plate(0, 1) - camera.xpos)
    expected = cfg.cv_cx - cfg.cv_fx * x / z, cfg.cv_cy + cfg.cv_fy * y / z
    found = seen[1][np.argmin(np.linalg.norm(seen[1][:, :2] - expected, axis=1))]
    np.testing.assert_allclose(found[:2], expected, atol=8)
    # As tall as the plate and as wide as its light bars are apart.
    np.testing.assert_allclose(found[2:4], .135 * cfg.cv_fx / -z, rtol=.3)


def test_the_stack_reads_the_plate_turns_to_it_and_does_so_the_same_every_time(env, seen):
    runs = []
    for _ in range(2):
        with Stack(env.sim) as stack:
            runs.append([stack.step(k / CONTROL_HZ, image=seen[0] if k % 5 == 0 else None, found=seen[1])
                         for k in range(CONTROL_HZ)])
    assert runs[0] == runs[1]
    last = [command for command in runs[0] if command.valid][-1]
    assert max(command.plates for command in runs[0]) >= 1
    to_go = env.match.plate(0, 1) - env.match.muzzle(0)[0]
    assert abs(last.yaw - math.atan2(to_go[1], to_go[0])) < math.radians(1.5)
    assert abs(last.pitch - math.atan2(to_go[2], math.hypot(*to_go[:2]))) < math.radians(6)
    # The tracker puts the robot about where it is, in the map: from one plate it has to guess at its size.
    np.testing.assert_allclose(last.track[:2], env.sim.data.xpos[env.sim.robots[1].body][:2], atol=.25)


def test_it_leaves_its_own_team_alone(env, seen):
    with Stack(env.sim, blue=False) as stack:
        commands = [stack.step(k / CONTROL_HZ, image=seen[0] if k % 5 == 0 else None, found=seen[1])
                    for k in range(60)]
    assert not any(command.plates or command.valid for command in commands)


def test_it_aims_two_degrees_high_unless_the_lens_is_centred(monkeypatch):
    # The ballistics node measures a plate's offset from the middle of the image, not from the lens's axis.
    monkeypatch.setattr(aiming, "SECONDS", 1)
    high = []
    for centred in (False, True):
        aimer = aiming.Classical(centred=centred)
        env = aiming.make(aimer)
        aiming.engage(env, aimer, aiming.Engagement(1, "parked", "parked"))
        to_go, barrel = env.match.plate(0, 1) - env.match.muzzle(0)[0], env.match.muzzle(0)[1]
        high.append(math.degrees(math.asin(barrel[2]) - math.atan2(to_go[2], math.hypot(*to_go[:2]))))
        env.close()
    assert high[0] - high[1] == pytest.approx(2, abs=.4)
