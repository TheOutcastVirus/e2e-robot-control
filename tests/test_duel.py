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
    env._aim[0] = math.atan2(delta[1], delta[0]), math.atan2(delta[2], math.hypot(delta[0], delta[1]))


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


def test_the_mover_drives_about_facing_the_player_and_never_fires():
    env = DuelEnv("mover", image_size=None, privileged=True, seconds=30)
    speeds, spins, off = [], [], []
    for seed in range(3):
        env.reset(seed=seed)
        for _ in range(8 * 30):
            obs, *_ = env.step(action())
            speeds.append(math.hypot(truth(obs, "enemy_forward_speed"), truth(obs, "enemy_left_speed")))
            spins.append(abs(truth(obs, "enemy_spin")))
        # It aims at the middle of the player, which its plates stand .3 m out from.
        off.append(truth(obs, "enemy_aim_error") * 5 * math.hypot(truth(obs, "enemy_forward"), truth(obs, "enemy_left")))
        x, y = env.sim.data.xpos[env.sim.robots[1].body][:2]
        assert abs(x) < 4 and abs(y) < 6
    assert env.match.ammo[1] == 180
    assert .4 < np.percentile(speeds, 90) < 1.2 and np.percentile(spins, 90) > .3 and np.median(spins) < .6
    assert max(off) < .4


def test_a_driven_player_goes_the_same_way_however_it_aims():
    paths = []
    for turn in (-1, 1):
        env = DuelEnv("mover", image_size=None, manner="cruising", driver="whirling")
        env.reset(seed=4)
        for step in range(60):
            env.step(action(forward=1, turret_yaw=turn))
        paths.append(env.sim.data.qpos[[robot.qpos[:3] for robot in env.sim.robots]].copy())
        assert env._last[0, 0] != 1 and .4 <= abs(env._last[0, 2]) <= 1
        # The turret can also be told where to put its joints, for one control step.
        for _ in range(225):
            env.point(.5, .1, False)
        np.testing.assert_allclose(env.sim.data.qpos[env.sim.robots[0].qpos[3:]], (.5, .1), atol=.05)
    assert (np.abs(paths[0] - paths[1]).max(axis=0) < (.05, .05, .2)).all()
    with pytest.raises(ValueError):
        DuelEnv("mover", image_size=None, driver="asleep")


def test_the_truth_about_the_plate_says_where_to_aim_and_whether_a_wall_is_in_the_way(still):
    clear, over = [], 0
    for seed in range(30):
        obs, _ = still.reset(seed=seed)
        # Turn and rise by what it says, again as the muzzle moves with the
        # turret, and the barrel is on the plate.
        for _ in range(3):
            still._aim[0] += truth(obs, "plate_yaw"), truth(obs, "plate_pitch")
            for _ in range(30):
                obs, *_ = still.step(action())
        assert truth(obs, "aim_error") < .02
        # A wall between them stops the ball, unless it is low enough to arc over.
        clear.append(truth(obs, "clear_shot"))
        dealt = 0
        for step in range(30):
            _, _, _, _, info = still.step(action(fire=step < 1))
            dealt += info["damage_dealt"]
        assert dealt > 0 or not clear[-1], seed
        over += dealt > 0 and not clear[-1]
    assert 5 < sum(clear) < 25 and over <= 1


def gunner(obs):
    """A player that weaves, turns onto the opponent's plate and holds the trigger."""
    s, p = (dict(zip(names, map(float, values))) for names, values in (
        (STATE, obs["state"]), (PRIVILEGED, obs["privileged"])))
    turn = np.array([p["plate_yaw"] - s["yaw_to_go"], p["plate_pitch"] - s["pitch_to_go"]]) * 30 / SCALE[3:]
    wave = 60 * s["time_left"]
    return np.array([math.sin(wave), math.cos(1.3 * wave), math.sin(.4 * wave), *turn, 1])


def test_a_rival_sees_and_plays_as_the_player_does():
    seen = []
    env = DuelEnv(lambda obs: seen.append(obs) or gunner(obs), image_size=None, privileged=True, random_spawns=False)
    mine, _ = env.reset(seed=0)
    env.step(action())
    # They start as mirror images, so each sees what the other does.
    for name in ("enemy_forward", "enemy_left", "enemy_up", "enemy_hp", "clear_shot", "plate_yaw"):
        assert truth(seen[0], name) == pytest.approx(truth(mine, name), abs=2e-3), name
    assert (state(mine, "team"), state(seen[0], "team")) == (1, -1)
    taken = 0
    for _ in range(8 * 30):
        obs, *_, info = env.step(action())
        taken += info["damage_taken"]
    # It hits a player that stands still, and knows both sides of the story.
    assert taken >= 60 and state(seen[-1], "hp") == 1
    assert truth(seen[-1], "enemy_hp") == pytest.approx(state(obs, "hp"), abs=.05)
    assert truth(obs, "enemy_ammo") < .95 and truth(obs, "enemy_aim_error") == pytest.approx(
        truth(seen[-1], "aim_error"), abs=.05)
    with pytest.raises(ValueError):
        DuelEnv("rival")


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
