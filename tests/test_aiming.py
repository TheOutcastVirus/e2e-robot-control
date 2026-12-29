import math

import numpy as np
import pytest

from e2e_control import aiming
from e2e_control.aiming import Engagement, Result, engage, make, paired, table
from e2e_control.duel import ACTIONS


class Dummy:
    """Turns one way throughout, or aims well, and fires."""
    image_size = None

    def __init__(self, turn=None):
        self.turn, self.paths = turn, []

    def begin(self, env):
        self.paths.append([])

    def tick(self, env, k):
        if self.turn is None:
            to_go = env.match.line(0, 1)
            env.point(*env.match.aim(0, math.atan2(to_go[1], to_go[0]), math.atan2(to_go[2], math.hypot(*to_go[:2]))),
                      True)
        else:
            action = np.zeros(len(ACTIONS))
            action[ACTIONS.index("turret_yaw")], action[-1] = self.turn, 1
            env.tick(action)
        self.paths[-1].append(env.sim.data.xpos[[robot.body for robot in env.sim.robots], :2].copy())

    def end(self):
        pass


@pytest.fixture(scope="module")
def played():
    out = {}
    for name, aimer in (("away", Dummy(1.)), ("good", Dummy())):
        env = make(aimer)
        out[name] = [engage(env, aimer, Engagement(seed, foe, own)) for seed in range(2)
                     for foe, own in (("parked", "parked"), ("whirling", "whirling"))], aimer.paths
    return out


def test_every_aimer_meets_the_same_opponents(played):
    away, good = (np.array(paths) for _, paths in played.values())
    assert np.linalg.norm(away - good, axis=-1).max() < .3
    # The parked stay, the others go about, and the opponent starts within reach.
    gone = np.linalg.norm(good[:, -1] - good[:, 0], axis=-1)
    assert gone[::2].max() < .05 and np.ptp(good[1::2], axis=1).max() > .5
    assert (np.linalg.norm(good[:, 0, 0] - good[:, 0, 1], axis=-1) > 1.4).all()


def test_aiming_well_is_what_counts(played):
    away, good = (results for results, _ in played.values())
    parked = [result for result in good if result.foe == "parked"]
    assert all(20 <= result.shots <= 27 and result.hits > .8 * result.shots and result.first < 1 for result in parked)
    assert sum(result.hits for result in away) < 5
    assert all(result.aim_error < .005 for result in parked) and all(result.clear > .5 for result in parked)
    more, low, high = paired(good, away)
    assert low > 0 and low < more < high and more == pytest.approx(np.mean([r.hits for r in good])
                                                                   - np.mean([r.hits for r in away]))
    assert len(table({"away": away, "good": good}).splitlines()) == 5


def test_results_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(aiming, "RUNS", tmp_path)
    results = [Result(3, "parked", "whirling", 5, 2, 1.5, .5, None, 2.)]
    aiming.keep("some", results)
    assert aiming.load("some") == results
