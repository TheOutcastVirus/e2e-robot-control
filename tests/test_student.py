import types

import pytest

torch = pytest.importorskip("torch")

from e2e_control import student as module, teacher as teaching
from e2e_control.duel import ACTIONS, OPPONENTS, PRIVILEGED, STATE
from e2e_control.student import Copier, Settings, Student, decide, load, playing, save
from e2e_control.teacher import Teacher

YAW, PITCH, CLEAR = (len(STATE) + PRIVILEGED.index(name) for name in ("plate_yaw", "plate_pitch", "clear_shot"))


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(module, "SIZE", (96, 60))
    torch.manual_seed(0)
    torch.set_num_threads(4)


class Lamp:
    """A stand-in for DuelBatch: a bar of light somewhere in the image, and matches of 8 steps."""

    worlds, device = 64, "cpu"
    cfg = types.SimpleNamespace(game_damage=15, robot_hp=400)
    opponent = torch.zeros(worlds, dtype=torch.long)

    def reset(self):
        self.tick, self.place = torch.arange(self.worlds) % 8, torch.zeros(self.worlds)
        return self._look(torch.ones(self.worlds, dtype=bool))

    def stagger(self):
        pass

    def _look(self, start):
        # plate_yaw is where the bar is, and plate_pitch where it was the step before, if in this match.
        before, self.place = self.place * ~start, torch.rand(self.worlds) * 2 - 1
        image = torch.zeros(self.worlds, 60, 96, 3, dtype=torch.uint8)
        columns = ((self.place + 1) / 2 * 88).long()
        for w, column in enumerate(columns):
            image[w, 20:40, column:column + 8] = 255
        truth = torch.zeros(self.worlds, len(PRIVILEGED))
        truth[:, YAW - len(STATE)], truth[:, PITCH - len(STATE)] = self.place, before
        obs = {"image": image, "state": torch.zeros(self.worlds, len(STATE)), "privileged": truth}
        return {**obs, "rival": {"state": obs["state"], "privileged": truth}}

    def step(self, action, rival):
        assert action.shape == rival.shape == (self.worlds, len(ACTIONS)) and action.abs().max() <= 1
        self.tick = (self.tick + 1) % 8
        done = self.tick == 0
        zeros = torch.zeros(self.worlds)
        info = dict.fromkeys(("damage_dealt", "damage_taken", "hp", "enemy_hp", "shots", "seconds", "won", "broken"),
                             zeros)
        return self._look(done), zeros, done, info


class Pointer(Teacher):
    """Turns to the bar, drives by where it was, and fires when it is on the left."""

    def forward(self, x):
        out = torch.zeros(len(x), len(ACTIONS))
        out[:, 3], out[:, 0], out[:, 5] = .5 * x[:, YAW], .5 * x[:, PITCH], x[:, YAW].sign()
        return out


def test_it_learns_to_copy_what_it_sees_and_remembers():
    env = Lamp()
    copier = Copier(env, Student(64), Pointer(), Settings(worlds=64, rollout=8, minibatches=4, led=0, epochs=2))
    copier.optimizer.param_groups[0]["lr"] = 2e-3
    for _ in range(60):
        copier.update(copier.collect())
    _, states, starts, told, did, _, _ = copier.collect()
    off = (did - told).abs().mean((0, 1))
    assert off[3] < .05 and off[0] < .08  # .25 and .22 if it did nothing
    assert (did[..., 5] == told[..., 5]).float().mean() > .9
    assert copier.steps == 61 * 8 * 64


def test_from_a_teacher_that_only_aims_it_learns_nothing_about_driving():
    env = Lamp()
    copier = Copier(env, Student(16), Pointer(aims=True), Settings(worlds=64, rollout=8, minibatches=2, led=0))
    before = copier.student.act.weight.detach().clone()
    news = copier.update(copier.collect())
    changed = (copier.student.act.weight.detach() != before).any(1)
    assert changed.tolist() == [False] * 3 + [True] * 3
    assert "driving" not in news["copy"] and "turret" in news["copy"]


def test_following_a_rollout_is_the_same_as_playing_it():
    student = Student(32)
    images = torch.randint(0, 255, (5, 3, 60, 96, 3), dtype=torch.uint8)
    states, memory = torch.randn(5, 3, len(STATE)), torch.randn(3, 32)
    starts = torch.zeros(5, 3, dtype=bool)
    starts[2, 1] = starts[0, 2] = True
    with torch.no_grad():
        outs, _ = student.follow(images, states, starts, memory)
        for image, state, start, out in zip(images, states, starts, outs):
            action, memory = student(image, state, memory * ~start[:, None])
            torch.testing.assert_close(action, decide(out))
        # A match that starts anew owes nothing to the one before.
        other, _ = student.follow(images[2:], states[2:], starts[2:], torch.zeros(3, 32))
    torch.testing.assert_close(other[:, 1], outs[2:, 1])
    assert not torch.allclose(other[0, 0], outs[2, 0])


def test_the_teacher_leads_at_first_and_then_lets_go():
    env, done = Lamp(), []
    step, env.step = env.step, lambda action, rival: done.append(action) or step(action, rival)
    copier = Copier(env, Student(16), Pointer(), Settings(worlds=64, rollout=8, led=1024))
    for led, counted in ((1, 0), (.5, 0), (0, 32), (0, 64)):
        done.clear()
        _, _, _, told, did, _, _ = copier.collect()
        ours, theirs = ((torch.stack(done) == each).all(-1).all(0) for each in (did, told))
        assert theirs.sum() == led * 64 and ours.sum() == (1 - led) * 64
        # Only matches it played from the start count: none of those the teacher led, or took over from.
        assert sum(each["matches"] for each in copier.report().values()) == counted


def test_it_plays_without_the_truth_and_remembers_as_it_goes():
    student, obs = Student(16), {"image": torch.randint(0, 255, (2, 60, 96, 3), dtype=torch.uint8),
                                 "state": torch.randn(2, len(STATE))}
    torch.nn.init.normal_(student.act.weight, std=.1)
    act = playing(student)
    first, second = act(obs), act(obs)
    assert first.shape == (2, len(ACTIONS)) and first.abs().max() <= 1 and not torch.allclose(first, second)
    torch.testing.assert_close(playing(student)(obs), first)
    # It is not shown its own last command, which it would learn to repeat.
    obs["state"][:, [STATE.index(f"last_{name}") for name in ACTIONS]] += 1
    torch.testing.assert_close(playing(student)(obs), first)
    obs["state"][:, STATE.index("elevation")] += 1
    assert not torch.allclose(playing(student)(obs), first)


def test_a_checkpoint_brings_back_the_same_student(tmp_path):
    student = module.new(Teacher())
    copier = Copier(Lamp(), student, Pointer(), Settings(worlds=64, rollout=2))
    copier.update(copier.collect())
    save(tmp_path / "a.pt", copier, "somewhere")
    kept_settings = load(tmp_path / "a.pt", "cpu")[1]
    assert kept_settings["steps"] == 128 and kept_settings["taught_by"] == "somewhere"
    obs = copier.obs
    torch.testing.assert_close(playing(load(tmp_path / "a.pt", "cpu")[0])(obs), playing(student)(obs), rtol=0, atol=0)
    torch.save({**kept_settings, "size": (1, 1)}, tmp_path / "b.pt")
    with pytest.raises(ValueError):
        load(tmp_path / "b.pt", "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_it_copies_and_is_scored_in_real_matches():
    from e2e_control.duel_gpu import DuelBatch
    teacher = Teacher().cuda()
    env = DuelBatch(16, dict.fromkeys(OPPONENTS, 1), (96, 60), blue=None, privileged=True, rival=True)
    copier = Copier(env, module.new(teacher), teacher, Settings(worlds=16, rollout=4, minibatches=2))
    news = copier.update(copier.collect())
    assert all(torch.tensor([news["motion"], news["trigger"], news["guess"]]).isfinite())
    assert {"driving", "turret", "trigger", "in_view"} == set(news["copy"])
    scores = teaching.evaluate(playing(copier.student), 4, rival=teaching.playing(teacher), image_size=(96, 60),
                               blue=None, seconds=1)
    assert [scores[name]["matches"] for name in OPPONENTS] == [4] * 4
