import types

import pytest

torch = pytest.importorskip("torch")

from e2e_control.duel import ACTIONS, OPPONENTS, PRIVILEGED, STATE
from e2e_control.teacher import (INPUTS, Settings, Teacher, Trainer, advantages, divergence, load, save, summary)


class Target:
    """A stand-in for DuelBatch that pays for copying one input with the turret, and firing when another is positive."""

    worlds, device = 256, "cpu"
    cfg = types.SimpleNamespace(game_damage=15, robot_hp=400)
    opponent = torch.zeros(worlds, dtype=torch.long)

    def set_opponent(self, odds):
        self.odds = odds

    def reset(self):
        self.x = torch.rand(self.worlds, INPUTS) * 2 - 1
        return self._obs()

    def stagger(self):
        pass

    def _obs(self):
        return {"state": self.x[:, :len(STATE)], "privileged": self.x[:, len(STATE):]}

    def step(self, action):
        assert action.shape == (self.worlds, len(ACTIONS)) and action.abs().max() <= 1
        reward = -(action[:, 3] - .4 * self.x[:, 5]) ** 2 + .3 * action[:, 5] * self.x[:, 7].sign()
        self.reset()
        zeros = torch.zeros(self.worlds)
        info = dict.fromkeys(("damage_dealt", "damage_taken", "hp", "enemy_hp", "shots", "seconds", "won", "broken"), zeros)
        return self._obs(), reward, torch.ones(self.worlds, dtype=bool), info


def test_it_learns_what_pays():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    env, teacher = Target(), Teacher()
    # Exploring widely, it would rightly aim past targets near the ends of the range.
    teacher.log_std.data.fill_(-1.5)
    trainer = Trainer(env, teacher, Settings(guide=0))
    teacher.learn_scale(trainer.collect()[0])
    for _ in range(40):
        trainer.update(trainer.collect())
    env.reset()
    action = teacher(env.x)
    assert (action[:, 3] - .4 * env.x[:, 5]).abs().mean() < .06  # .2 if it did nothing
    sure = env.x[:, 7].abs() > .2
    assert ((action[:, 5] > 0) == (env.x[:, 7] > 0))[sure].float().mean() > .95
    assert trainer.steps == 41 * 24 * 256


def test_advantages_stop_at_the_end_of_a_match():
    rewards, values = torch.tensor([[1.], [2.], [4.]]), torch.tensor([[.5], [.25], [3.], [8.]])
    out = advantages(rewards, values, torch.tensor([[False], [True], [False]]), .9, .5)
    last, middle = 4 + .9 * 8 - 3, 2 - .25
    assert out[:, 0].tolist() == pytest.approx([1 + .9 * .25 - .5 + .45 * middle, middle, last])


def test_the_probabilities_agree_with_torchs():
    teacher, x = Teacher(), torch.randn(64, INPUTS)
    action, log_prob, mean, fire = teacher.sample(x)
    normal, coin = torch.distributions.Normal(mean, teacher.log_std.exp()), torch.distributions.Bernoulli(logits=fire)
    expected = normal.log_prob(action[:, :-1]).sum(-1) + coin.log_prob((action[:, -1] > 0).float())
    torch.testing.assert_close(log_prob, expected)
    torch.testing.assert_close(teacher.entropy(fire), normal.entropy().sum(-1) + coin.entropy())
    other = torch.distributions.Normal(mean + .1, torch.full((5,), .4)), torch.distributions.Bernoulli(logits=fire - .5)
    kl = torch.distributions.kl_divergence
    torch.testing.assert_close(divergence(mean, teacher.log_std.exp(), fire, mean + .1, torch.full((5,), .4), fire - .5),
                               kl(normal, other[0]).sum(-1) + kl(coin, other[1]))


def test_the_inputs_scale_is_that_of_all_it_saw():
    teacher, x = Teacher(), torch.randn(3, 100, INPUTS) * 5 + 2
    for part in x:
        teacher.learn_scale(part)
    torch.testing.assert_close(teacher.mean, x.flatten(0, 1).mean(0))
    torch.testing.assert_close(teacher.var, x.flatten(0, 1).var(0, correction=0))


def test_a_checkpoint_brings_back_the_same_teacher(tmp_path):
    trainer = Trainer(Target(), Teacher(), Settings())
    trainer.update(trainer.collect())
    save(tmp_path / "a.pt", trainer)
    again, kept = load(tmp_path / "a.pt", "cpu")
    x = torch.randn(8, INPUTS)
    torch.testing.assert_close(again(x), trainer.teacher(x), rtol=0, atol=0)
    assert kept["steps"] == trainer.steps
    kept["inputs"] = kept["inputs"][:-1]
    torch.save(kept, tmp_path / "b.pt")
    with pytest.raises(ValueError):
        load(tmp_path / "b.pt", "cpu")


def test_results_are_averaged_by_opponent():
    tally = torch.zeros(3, 8)
    tally[2] = torch.tensor([4., 1, 2, 300, 600, 100, 200, 0])
    out = summary(tally, 15)
    assert list(out) == [OPPONENTS[2]]
    assert out["bot"] == {"matches": 4, "won": .25, "lost": .5, "dealt": 75, "taken": 150, "shots": 25, "seconds": 50,
                          "broken": 0, "hit_rate": .2}
