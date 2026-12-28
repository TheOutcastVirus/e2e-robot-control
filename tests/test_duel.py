import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from e2e_control.duel import ACTIONS, PRIVILEGED, SCALE, STATE, DuelEnv


@pytest.fixture
def still():
    """No camera, and an opponent that stands still."""
    env = DuelEnv("still", image_size=None, seconds=20, privileged=True)
    yield env
    env.close()


def action(**values):
    out = np.zeros(len(ACTIONS), np.float32)
    for name, value in values.items():
        out[ACTIONS.index(name)] = value
    return out


def state(obs, name):
    return obs["state"][STATE.index(name)]


def truth(obs, name):
    return obs["privileged"][PRIVILEGED.index(name)]


def aim_at_enemy(env):
    """Turn the turret onto the opponent's armour, from the simulator's own state."""
    match = env.match
    point = match.plate(0, 1)
    point[2] += match.drop(0, point)
    delta = point - match.sim.data.xpos[match.sim.robots[0].tilt]
    env._aim[:] = math.atan2(delta[1], delta[0]), math.atan2(delta[2], math.hypot(delta[0], delta[1]))


def test_it_is_a_valid_gymnasium_environment():
    env = DuelEnv(image_size=(96, 60), seconds=5, privileged=True)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_the_same_seed_plays_the_same_match(still):
    def play():
        obs, _ = still.reset(seed=7)
        out = [obs["state"]]
        for k in range(20):
            out.append(still.step(action(forward=.5, turret_yaw=math.sin(k), fire=1))[0]["state"])
        return np.array(out)

    first = play()
    np.testing.assert_array_equal(first, play())
    assert not np.allclose(first[0], still.reset(seed=8)[0]["state"])


def test_robots_spawn_apart_on_the_open_floor(still):
    data, robots = still.sim.data, still.sim.robots
    places = []
    for seed in range(40):
        still.reset(seed=seed)
        a, b = (data.xpos[r.body].copy() for r in robots)
        assert np.linalg.norm((a - b)[:2]) >= 1.5
        places += [a, b]
        still.step(action())
        # Level, on their wheels: neither was dropped onto or into anything.
        for robot, start in zip(robots, (a, b)):
            assert np.linalg.norm(data.xpos[robot.body] - start) < .03
            assert data.xmat[robot.body].reshape(3, 3)[2, 2] > .995
    # Inside the walls, and all over the field.
    x, y, _ = np.abs(places).T
    assert x.max() < 4 and y.max() < 6
    assert (np.ptp(np.array(places)[:, :2], axis=0) > (4, 8)).all()


def test_the_turret_turns_as_told_while_the_chassis_spins(still):
    obs, _ = still.reset(seed=1)
    heading = math.atan2(state(obs, "heading_sin"), state(obs, "heading_cos"))
    for _ in range(15):
        obs, *_ = still.step(action(spin=1, turret_yaw=.5))
    for _ in range(15):
        obs, *_ = still.step(action(spin=1))
    turned = math.atan2(state(obs, "heading_sin"), state(obs, "heading_cos")) - heading
    assert math.remainder(turned - .5 * SCALE[3] * .5, 2 * math.pi) == pytest.approx(0, abs=.05)
    assert state(obs, "chassis_spin") == pytest.approx(1, abs=.1)


def test_driving_is_in_the_turrets_frame():
    env = DuelEnv("still", image_size=None, random_spawns=False)
    env.reset(seed=0)
    for _ in range(30):  # long enough for the wheels' overshoot to settle
        obs, *_ = env.step(action(left=-.6))
    assert state(obs, "left_speed") == pytest.approx(-.6, abs=.03)
    assert state(obs, "forward_speed") == pytest.approx(0, abs=.03)


def test_hits_score_and_the_winner_gets_the_bonus():
    env = DuelEnv("still", image_size=None, random_spawns=False, privileged=True, robot_hp=60, seconds=20)
    env.reset(seed=0)  # facing each other down the open lane, 6 m apart
    total, over = 0, False
    for step in range(20 * 30):
        aim_at_enemy(env)
        obs, reward, over, _, info = env.step(action(fire=step > 30))
        total += reward
        if over:
            break
    assert over and info["won"] and info["enemy_hp"] == 0 and info["hp"] == 60
    assert total == pytest.approx(2)  # all of its HP, and the win
    assert truth(obs, "aim_error") < math.radians(.5)
    assert 4 <= info["shots"] <= 8


def test_being_behind_at_the_timeout_loses(still):
    still.reset(seed=0)
    still.match._impact(1, 0, 20., 15)  # the opponent's ball, 15 HP
    for _ in range(20 * 30 + 1):
        obs, reward, over, truncated, info = still.step(action())
        if over:
            break
    assert over and not truncated and not info["won"] and info["hp"] == 385
    assert reward == -1 and state(obs, "time_left") == pytest.approx(0, abs=.01)


def test_the_bot_fights_back_and_its_hits_cost():
    env = DuelEnv("bot", image_size=None, random_spawns=False, seconds=30)
    env.reset(seed=0)
    taken = total = 0
    for _ in range(20 * 30):
        _, reward, _, _, info = env.step(action())
        taken, total = taken + info["damage_taken"], total + reward
    assert env.match.ammo[1] < 180 and taken > 0
    assert total == pytest.approx(-taken / 400)


def test_the_camera_follows_the_turret():
    env = DuelEnv("still", image_size=(240, 150), random_spawns=False)
    try:
        before = env.reset(seed=0)[0]["image"]
        for _ in range(10):
            obs, *_ = env.step(action(turret_yaw=.5))
        assert obs["image"].shape == (150, 240, 3)
        assert np.abs(before.astype(int) - obs["image"]).mean() > .5
    finally:
        env.close()
