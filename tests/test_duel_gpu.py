"""The GPU 1v1 against the CPU one it copies."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs an NVIDIA GPU", allow_module_level=True)

import mujoco
import warp as wp

from e2e_control.duel import ACTIONS, CRUISES, MANNERS, OPPONENTS, PRIVILEGED, SCALE, STATE, DuelEnv
from e2e_control.duel_gpu import BALLS, ITSELF, DuelBatch
from test_duel import gunner


def numpy(tensor):
    return tensor.cpu().numpy()


def snapshot(env):
    """Everything a CPU match's next step depends on, as DuelBatch.fight and data hold it."""
    match, data, balls = env.match, env.sim.data, env.match.balls
    tick, live = env.sim.step_index - match.begin, balls.live
    ball = {name: np.zeros((BALLS, 3)) for name in ("ball", "ball_velocity")}
    owner, fired = np.full(BALLS, -1), np.zeros(BALLS, int)
    ball["ball"][:len(live)], ball["ball_velocity"][:len(live)] = balls._position[live], balls._velocity[live]
    owner[:len(live)] = balls.owner[live]
    fired[:len(live)] = tick - np.round((data.time - balls.fired[live]) * 150)
    return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "qacc_warmstart": data.qacc_warmstart.copy(),
            "ctrl": data.ctrl.copy(), "integral": np.array([data.userdata[r.wheels.integrators]
                                                            for r in env.sim.robots]),
            "aim": env._aim.copy(), "hp": np.array(match.hp), "ammo": np.array(match.ammo), "heat": match.heat.copy(),
            "ready": match.ready.copy(), "tick": tick, "spread": match.spread[1], "motion": np.array(match.motion),
            "steady": np.array(match.steady),
            "manner": [MANNERS.index(match.manner[0]) if env.driver else ITSELF, MANNERS.index(match.manner[1])],
            **ball, "ball_owner": owner, "ball_fired": fired}


def load(batch, matches):
    """Put a list of snapshots into a batch, one per match."""
    data = ("qpos", "qvel", "qacc_warmstart", "ctrl")
    for name in matches[0]:
        target = getattr(batch.data if name in data else batch.fight, name)
        target.assign(np.array([m[name] for m in matches]).astype(target.numpy().dtype))
    for name in ("winner", "hits", "fresh"):
        getattr(batch.fight, name).zero_()
    batch._done.fill_(False)
    with wp.ScopedDevice(batch.device):
        batch._refresh()


@pytest.fixture(scope="module", params=["bot", "mover", "rival", "driven"])
def played(request):
    """What a match is made with, and single steps out of CPU matches between
    its opponent and a player that drives at random, or is driven, aims well and
    fires: (before, action, outcome, after)."""
    told, made = [], {"opponent": request.param}
    if request.param == "driven":
        made = {"opponent": "mover", "manner": "whirling", "driver": "restless"}
    of = made | {"opponent": lambda obs: told.append(gunner(obs)) or told[-1]} if request.param == "rival" else made
    env, rng, steps = DuelEnv(**of, image_size=None, privileged=True, seconds=8), np.random.default_rng(3), []
    for seed in (0, 200, 201, 202):
        env.reset(seed=seed)
        over = False
        while not over:
            if len(steps) % 12 == 0:
                drive = rng.uniform(-1, 1, 3)
            point = env.match.plate(0, 1)
            point[2] += env.match.drop(0, point)
            to_go = point - env.sim.data.xpos[env.sim.robots[0].tilt]
            turn = (math.remainder(math.atan2(to_go[1], to_go[0]) - env._aim[0, 0], 2 * math.pi),
                    math.atan2(to_go[2], math.hypot(*to_go[:2])) - env._aim[0, 1])
            action = np.array([*drive, *np.clip(np.array(turn) * 30 / SCALE[3:], -1, 1), 1], np.float32)
            before = snapshot(env)
            outcome = env.step(action)
            over = outcome[2]
            action = np.array([action, told[-1] if told else 0 * action], np.float32)
            after = snapshot(env)
            after["rival"] = {"state": env._state(1), "privileged": env._privileged(1)}
            # Each version draws where to drive next itself.
            if over or (before["motion"] == after["motion"]).all():
                steps.append((before, action, outcome, after))
    return made, steps


def test_every_step_goes_as_on_the_cpu(played):
    made, played = played
    batch = DuelBatch(len(played), **made, privileged=True, seconds=8, rival=True)
    load(batch, [before for before, *_ in played])
    obs, reward, done, info = batch.step(*np.array([action for _, action, *_ in played]).swapaxes(0, 1))
    outcomes, after = [outcome for *_, outcome, _ in played], [after for *_, after in played]
    # The score is the same to the last hit, and there was one to compare.
    np.testing.assert_allclose(numpy(reward), [o[1] for o in outcomes], atol=1e-6)
    np.testing.assert_array_equal(numpy(done), [o[2] for o in outcomes])
    for name in ("damage_dealt", "damage_taken", "hp", "enemy_hp", "shots", "won"):
        np.testing.assert_array_equal(numpy(info[name]), [o[4][name] for o in outcomes], err_msg=name)
    assert numpy(info["damage_dealt"]).any() and numpy(done).sum() == 4
    assert not numpy(info["broken"]).any() and not numpy(info["overflow"]).any()
    # So is what the model sees, except where a match restarted.
    on = ~numpy(done)
    for seen, expected in ((obs, [o[0] for o in outcomes]), (obs["rival"], [a["rival"] for a in after])):
        for key, names in (("state", STATE), ("privileged", PRIVILEGED)):
            error = np.abs(numpy(seen[key]) - [e[key] for e in expected])[on]
            assert np.median(error, axis=0).max() < 1e-4
            for name, worst in zip(names, np.percentile(error, 99, axis=0)):
                assert worst < .05, name
    # And the balls: as many, in the same places. Rounding decides where one
    # goes that strikes an edge or jams in a corner, so a few may differ.
    owner, place = batch.fight.ball_owner.numpy(), batch.fight.ball.numpy()
    errors, different = [], 0
    for w in np.flatnonzero(on):
        expected = after[w]["ball"][after[w]["ball_owner"] >= 0]
        found = place[w][owner[w] >= 0]
        if len(found) != len(expected):
            different += 1
            continue
        errors += [np.linalg.norm(found - ball, axis=1).min() for ball in expected]
    assert different < .01 * on.sum() and len(errors) > 500 and np.percentile(errors, 98) < .001


def test_matches_start_all_over_the_field_and_the_same_for_a_seed():
    batch = DuelBatch(256, "still", privileged=True, seconds=1)
    first = numpy(batch.reset(seed=5)["state"])
    np.testing.assert_array_equal(first, numpy(batch.reset(seed=5)["state"]))
    assert not np.allclose(first, numpy(batch.reset(seed=6)["state"]))
    for _ in range(2):
        places = batch.data.xpos.numpy()[:, batch.match.bodies, :2]
        assert np.linalg.norm(places[:, 0] - places[:, 1], axis=1).min() >= 1.49
        assert (np.abs(places) < (4, 6)).all() and (np.ptp(places[:, 0], axis=0) > (6, 9)).all()
        # A second on, every match has ended in a draw and started somewhere else.
        for step in range(30):
            obs, reward, done, info = batch.step(torch.zeros(256, len(ACTIONS)))
            assert bool(done.all()) == (step == 29) and not reward.any()
        assert (info["seconds"] == 1).all() and not info["won"].any()
        assert (obs["state"][:, STATE.index("time_left")] == 1).all()
        # The turret is told to stay where it points.
        assert obs["state"][:, STATE.index("yaw_to_go")].abs().max() < 1e-5
        moved = np.linalg.norm(batch.data.xpos.numpy()[:, batch.match.bodies, :2] - places, axis=-1)
        assert np.median(moved) > 1


def test_opponents_are_drawn_by_their_odds_and_do_what_they_should():
    batch = DuelBatch(900, {"still": 1, "mover": 1, "bot": 1}, seconds=6, random_spawns=False)
    kind, driven, fired = batch.opponent.clone(), torch.zeros(900, device=batch.device), None
    shares = torch.bincount(kind, minlength=3) / 900
    assert (shares - 1 / 3).abs().max() < .07
    places = wp.to_torch(batch.data.xpos)[:, batch.match.bodies[1], :2]
    here = places.clone()
    batch.set_opponent("mover")  # only for matches yet to start
    for step in range(180):
        fired = 180 - wp.to_torch(batch.fight.ammo)[:, 1]
        _, _, done, info = batch.step(torch.zeros(900, len(ACTIONS)))
        if step < 179:
            assert not done.any() and (batch.opponent == kind).all()
            driven, here = driven + (places - here).norm(dim=1), places.clone()
    assert done.all() and (info["opponent"] == kind).all()
    still, mover, bot = (kind == OPPONENTS.index(name) for name in ("still", "mover", "bot"))
    assert driven[still].max() < .1 and not fired[still].any()
    assert driven[mover].median() > 1.5 and not fired[mover].any()
    assert fired[bot].median() >= 2
    assert (batch.opponent == OPPONENTS.index("mover")).all()
    for wrong in ("tank", {"still": 0}, {"still": 1, "tank": 1}, {"still": 2, "bot": -1}, "rival"):
        with pytest.raises(ValueError):
            batch.set_opponent(wrong)


def test_robots_get_about_in_the_manner_drawn_for_them():
    batch = DuelBatch(1000, "mover", seconds=6, manner=dict.fromkeys(MANNERS, 1), driver=dict.fromkeys(MANNERS, 1))
    drawn = torch.as_tensor(batch.fight.manner.numpy())
    def where():
        return wp.to_torch(batch.data.xpos)[:, batch.match.bodies, :2].cpu()

    here, driven, spins = where(), torch.zeros(1000, 2), []
    turn = [int(robot.dofs[2]) for robot in batch.sim.robots]
    for step in range(170):
        obs, *_ = batch.step(torch.ones(1000, len(ACTIONS)))  # what a driven player asks for is ignored
        driven, here = driven + (where() - here).norm(dim=2), where()
        spins.append(wp.to_torch(batch.data.qvel)[:, turn].cpu())
    spins = torch.stack(spins)[30:]
    for robot in range(2):
        for k, name in enumerate(MANNERS):
            some = drawn[:, robot] == k
            assert 130 < some.sum() < 270
            assert (driven[some, robot].median() > 1.5) == (name in CRUISES), (robot, name)
            rate, change = spins[:, some, robot].mean(0).abs().median(), spins[:, some, robot].std(0).median()
            assert {"parked": rate < .1, "cruising": rate < .2, "spinning": rate > 2 and change < .2,
                    "whirling": rate > 2, "restless": change > .5}[name], (robot, name, rate, change)
    # The player knows how it was told to drive.
    told = obs["state"][:, [STATE.index(f"last_{name}") for name in ACTIONS[:3]]].cpu()
    assert (told[drawn[:, 0] == MANNERS.index("parked")] == 0).all()
    assert (told[drawn[:, 0] == MANNERS.index("spinning")][:, 2].abs() >= .4).all()
    for wrong in ({"manner": "asleep"}, {"driver": {"parked": 0}}):
        with pytest.raises(ValueError):
            DuelBatch(1, "mover", **wrong)


def test_matches_are_played_in_either_colour():
    team = STATE.index("team")
    for blue, expected in ((True, {1}), (False, {-1}), (None, {1, -1})):
        batch = DuelBatch(300, "still", seconds=1, blue=blue, rival=True, image_size=(48, 30))
        obs = batch._observation()
        assert set(obs["state"][:, team].tolist()) == expected
        assert (obs["rival"]["state"][:, team] == -obs["state"][:, team]).all()
        assert (wp.to_torch(batch.camera.swapped) == (obs["state"][:, team] != (-1 if blue is False else 1))).all()
    assert abs(obs["state"][:, team].mean()) < .25


def test_shooting_the_opponent_down_wins():
    # Facing each other down the open lane, 6 m apart: up to the plate, and fire.
    batch = DuelBatch(8, "still", random_spawns=False, robot_hp=60, seconds=20)
    match = batch.match  # the CPU's, still at the start
    point = match.plate(0, 1)
    point[2] += match.drop(0, point)
    to_go = point - match.sim.data.xpos[match.sim.robots[0].tilt]
    up = math.atan2(to_go[2], math.hypot(*to_go[:2])) - math.asin(match.muzzle(0)[1][2])
    total, ended = torch.zeros(8, device=batch.device), torch.zeros(8, dtype=bool, device=batch.device)
    for step in range(150):
        action = torch.zeros(8, len(ACTIONS))
        action[:, ACTIONS.index("turret_pitch")] = up * 30 / SCALE[4] if step == 0 else 0
        action[:, ACTIONS.index("fire")] = float(step > 30)
        _, reward, done, info = batch.step(action)
        total += reward * ~ended
        ended |= done
        if done.any():
            assert (info["won"][done] == 1).all() and (info["enemy_hp"][done] == 0).all()
    assert ended.all()
    assert total.tolist() == pytest.approx([2] * 8)  # all of its HP, and the win


def test_a_bad_action_is_refused_or_ignored():
    batch = DuelBatch(4, "still")
    with pytest.raises(ValueError):
        batch.step(torch.zeros(3, len(ACTIONS)))
    obs, _, _, info = batch.step(torch.full((4, len(ACTIONS)), float("nan")))
    assert obs["state"].isfinite().all() and not info["broken"].any()


def test_the_camera_sees_what_the_simulators_does():
    size, count = (240, 150), 24
    env = DuelEnv("bot", image_size=size)
    batch = DuelBatch(count, "bot", image_size=size, shadows=True)
    images, poses = [], []
    try:
        for seed in range(count):  # looking straight at the opponent
            env.reset(seed=seed)
            data, robot = env.sim.data, env.sim.robots[0]
            to_go = env.match.plate(0, 1) - data.xpos[robot.tilt]
            data.qpos[robot.qpos[3]] = math.atan2(to_go[1], to_go[0]) - data.qpos[robot.qpos[2]]
            data.qpos[robot.qpos[4]] = 0
            mujoco.mj_forward(env.sim.model, data)
            images.append(env.renderers.capture("front").copy())
            poses.append(data.qpos.copy())
    finally:
        env.close()
    batch.data.qpos.assign(np.array(poses, np.float32))
    with wp.ScopedDevice(batch.device):
        batch._refresh()
    batch._draw()
    expected, found = np.array(images).astype(int), batch.camera.image.numpy().astype(int)
    assert np.abs(found - expected).mean() < .5  # of 255
    # The light bars shine on the same pixels.
    lit, seen = expected.max(axis=-1) > 200, found.max(axis=-1) > 200
    assert lit.sum() > 40 and (lit & seen).sum() > .9 * max(lit.sum(), seen.sum())
    # Playing red changes the light bars' colours, and nothing else.
    red = DuelBatch(count, "bot", image_size=size, shadows=True, blue=False)
    poses = np.array(poses)
    for robot, there in zip(env.sim.robots, red.sim.robots):  # it starts from the other end, and measures from there
        poses[:, robot.qpos[:2]] += (env.sim.model.body_pos[robot.body] - red.sim.model.body_pos[there.body])[:2]
    red.data.qpos.assign(poses.astype(np.float32))
    batch.fight.team.fill_(-1)
    for each in (red, batch):
        with wp.ScopedDevice(each.device):
            each._refresh()
        each._draw()
    swapped = batch.camera.image.numpy().astype(int)
    assert np.abs(swapped - red.camera.image.numpy()).mean() < .001
    assert (swapped[lit & seen][:, 2] > swapped[lit & seen][:, 0]).mean() > .95
    assert (found[lit & seen][:, 0] > found[lit & seen][:, 2]).mean() > .95
    obs, *_ = batch.step(torch.zeros(count, len(ACTIONS)))
    assert obs["image"].shape == (count, 150, 240, 3) and obs["image"].dtype == torch.uint8
