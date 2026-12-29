"""The teacher: a 1v1 player that is told where the opponent is.

It learns by playing (PPO), from the robot's own state and the PRIVILEGED
truth, with no camera. It cannot run on the robot; the camera model learns by
copying it. For that it must not act on what no camera could show, so a
limited one is told of the opponent only while it is in view (Sight).

    python -m e2e_control.teacher train NAME [--hours 2] [--start CHECKPOINT] [--rivals] [--limited] [--aims]
    python -m e2e_control.teacher evaluate CHECKPOINT [--against CHECKPOINT]
"""

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from . import RUNS
from .duel import ACTIONS, FIELD, MANNERS, OPPONENTS, PRIVILEGED, STATE

# Whether the opponent is in view, whether it has been in this match, and how
# long it has been gone, from 0 to 1 for FORGOTTEN seconds or more.
SIGHT = ("in_view", "known", "gone")
FORGOTTEN = 10
HALF_VIEW = math.radians(42.5)  # the camera sees this far to either side
TOLD = STATE + PRIVILEGED + SIGHT
INPUTS = len(TOLD)
_COLUMN = {name: k for k, name in enumerate(TOLD)}
_AIM, _CLEAR, _AHEAD, _LEFT = (_COLUMN[name] for name in ("aim_error", "clear_shot", "enemy_forward", "enemy_left"))
_TEAM = STATE.index("team")
_LAST = [STATE.index(f"last_{name}") for name in ACTIONS[:-1]]


# For a teacher that only aims: how the player, whom something else drives, and
# the opponent get about, as odds of MANNERS; and its Settings, where they differ.
DRIVERS, FOES = (dict(zip(MANNERS, odds)) for odds in ((.25, .15, .1, .25, .25), (.1, .2, .2, .25, .25)))
AIMS = {"first": (.6, .4, 0., 0.), "last": (.05, .95, 0., 0.), "crowd": 0., "shot": .05}


@dataclass
class Settings:
    worlds: int = 4096
    rollout: int = 24  # steps between updates
    epochs: int = 4
    minibatches: int = 4
    discount: float = .997  # a point 8 s away counts half
    trace: float = .95  # GAE's lambda
    clip: float = .2
    entropy: float = .003
    value: float = 1.  # weight of the critic's loss
    learning_rate: float = 5e-4  # to begin with; it follows the KL divergence
    divergence: float = .01  # KL each update aims for
    # Opponents drawn at first, and once it takes most of the HP off one that stands still.
    first: tuple = (.7, .2, .1, 0.)
    last: tuple = (.1, .3, .6, 0.)
    # With rivals: the mix, how many of them play at once, how many are kept,
    # and how many updates pass before others take their seats.
    rivals: tuple = (.05, .1, .2, .65)
    seats: int = 8
    keep: int = 24
    refresh: int = 100
    # Rewards on top of the environment's. `guide` pays a little for every step
    # with a good shot, and fades out as it learns: hits alone are too rare to
    # start from. The rest are costs that come in as the guide goes, so that they
    # cannot teach it to do nothing: `shot` for each ball, in hits; `crowd` for
    # each step close to the opponent, or it learns to ram it and shoot from
    # there; and `jerk` for changing its commands.
    guide: float = 1.
    shot: float = .1
    crowd: float = .004
    jerk: float = .001


def network(inputs, outputs, gain, hidden=(512, 256, 128)):
    layers = []
    for width in hidden:
        layers += [nn.Linear(inputs, width), nn.ELU()]
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    for layer in layers[::2]:
        nn.init.orthogonal_(layer.weight, gain if layer is layers[-1] else math.sqrt(2))
        nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class Teacher(nn.Module):
    """Gaussian driving and aiming, and a coin for the trigger. The critic is
    told the whole truth, and which opponent it is. limited: see Sight. aims:
    something else drives, and only its turret and trigger count."""

    def __init__(self, limited=False, aims=False):
        super().__init__()
        self.register_buffer("limited", torch.tensor(limited))
        self.register_buffer("aims", torch.tensor(aims))
        self.actor = network(INPUTS, len(ACTIONS), .01)
        self.critic = network(INPUTS + len(OPPONENTS), 1, 1.)
        self.log_std = nn.Parameter(torch.full((len(ACTIONS) - 1,), -.5))
        for name, value in (("mean", torch.zeros(INPUTS)), ("var", torch.ones(INPUTS)), ("count", torch.zeros(()))):
            self.register_buffer(name, value)

    def normal(self, x):
        # The floor keeps an input that hardly ever changes from drowning the rest when it does.
        return ((x - self.mean) / (self.var + 1e-6).clamp(min=1e-4).sqrt()).clamp(-10, 10)

    def learn_scale(self, x):
        """Count `x` into the running mean and variance of the inputs."""
        x = x.reshape(-1, INPUTS)
        total, off = self.count + len(x), x.mean(0) - self.mean
        self.var.copy_((self.var * self.count + x.var(0, correction=0) * len(x)
                        + off ** 2 * self.count * len(x) / total) / total)
        self.mean += off * len(x) / total
        self.count.copy_(total)

    def heads(self, x):
        """The mean of each motion, and the log-odds of firing."""
        out = self.actor(self.normal(x))
        return out[..., :-1], out[..., -1]

    def values(self, truth, opponent):
        return self.critic(torch.cat([self.normal(truth), nn.functional.one_hot(opponent, len(OPPONENTS))], -1))[..., 0]

    def forward(self, x):
        """What it does, without the exploring: actions as the environment takes them."""
        mean, fire = self.heads(x)
        return torch.cat([mean.clamp(-1, 1), torch.where(fire > 0, 1., -1.)[..., None]], -1)

    def sample(self, x):
        """An exploring action, how likely it was, and the heads it came from."""
        mean, fire = self.heads(x)
        motion = mean + self.log_std.exp() * torch.randn_like(mean)
        action = torch.cat([motion, torch.where(torch.rand_like(fire) < fire.sigmoid(), 1., -1.)[..., None]], -1)
        return action, self.log_prob(action, mean, fire), mean, fire

    def log_prob(self, action, mean, fire):
        z = (action[..., :-1] - mean) / self.log_std.exp()
        return self.add(-.5 * z ** 2 - self.log_std - .5 * math.log(2 * math.pi)) + nn.functional.logsigmoid(
            fire * action[..., -1])

    def entropy(self, fire):
        p = fire.sigmoid()
        return (self.add(self.log_std + .5 * math.log(2 * math.pi * math.e))
                + nn.functional.softplus(fire) - p * fire)


    def add(self, motions):
        """The sum over the motions that are its own to make."""
        return torch.where(self.aims, motions[..., 3:].sum(-1), motions.sum(-1))


def in_view(obs):
    """Whether a camera would show the opponent's near plate: ahead, with nothing in between."""
    of = obs["privileged"][..., PRIVILEGED.index("clear_shot")] > 0
    ahead, left = (obs["privileged"][..., PRIVILEGED.index(name)] for name in ("enemy_forward", "enemy_left"))
    return of & (torch.atan2(left, ahead).abs() < HALF_VIEW)


def inputs(obs):
    """All of the truth, as TOLD. A teacher plays either side the same, so its colour is left out."""
    seen = in_view(obs).float()
    x = torch.cat([obs["state"], obs["privileged"], torch.stack([seen, seen, 0 * seen], -1)], -1)
    x[..., _TEAM] = 1
    return x


class Sight:
    """What players of a batch of matches are told, step after step. All of
    the truth, or, if limited, of the opponent only what a camera could have
    shown: everything while it is in view, and then where it was last seen, as
    if it still stood there."""

    def __init__(self, limited, worlds, device):
        self.limited = bool(limited)
        self.place = torch.zeros(worlds, 2, device=device)  # in the arena, m
        self.last = torch.zeros(worlds, len(PRIVILEGED), device=device)
        self.angles = torch.zeros(worlds, 3, device=device)  # its turret's and chassis's heading, and up to its plate
        self.known = torch.zeros(worlds, dtype=bool, device=device)
        self.gone = torch.zeros(worlds, device=device)

    def __call__(self, obs, start=None):
        """TOLD for each match. start: those that have just begun."""
        x = inputs(obs)
        if not self.limited:
            return x
        if start is not None:
            self.known &= ~start
        seen, get = in_view(obs), lambda name: x[:, _COLUMN[name]]
        heading, here = torch.atan2(get("heading_sin"), get("heading_cos")), torch.stack([get("x"), get("y")], -1)
        here = here * here.new_tensor(FIELD)
        c, s = heading.cos(), heading.sin()
        ahead, left = 5 * get("enemy_forward"), 5 * get("enemy_left")
        place = here + torch.stack([c * ahead - s * left, s * ahead + c * left], -1)
        angles = torch.stack([heading + torch.atan2(get("enemy_facing_sin"), get("enemy_facing_cos")),
                              heading + torch.atan2(get("enemy_chassis_sin"), get("enemy_chassis_cos")),
                              get("elevation") + get("plate_pitch")], -1)
        self.place = torch.where(seen[:, None], place, self.place)
        self.last = torch.where(seen[:, None], obs["privileged"], self.last)
        self.angles = torch.where(seen[:, None], angles, self.angles)
        self.known = self.known | seen
        self.gone = torch.where(seen, 0, self.gone + 1 / 30 / FORGOTTEN).clamp(max=1)
        self.gone = torch.where(self.known, self.gone, 1)
        # Where that is from here, for those that cannot see it now.
        away = self.place - here
        ahead, left = c * away[:, 0] + s * away[:, 1], c * away[:, 1] - s * away[:, 0]
        turret, chassis = self.angles[:, 0] - heading, self.angles[:, 1] - heading
        yaw, pitch = torch.atan2(left, ahead), self.angles[:, 2] - get("elevation")
        nothing = torch.zeros_like(yaw)
        guess = {"enemy_forward": ahead / 5, "enemy_left": left / 5, "enemy_up": self._last("enemy_up"),
                 "enemy_forward_speed": -get("forward_speed"), "enemy_left_speed": -get("left_speed"),
                 "enemy_facing_sin": turret.sin(), "enemy_facing_cos": turret.cos(), "enemy_spin": nothing,
                 "enemy_aim_error": self._last("enemy_aim_error"), "aim_error": torch.hypot(yaw, pitch),
                 "enemy_heat": self._last("enemy_heat"), "enemy_ammo": self._last("enemy_ammo"),
                 "plate_yaw": yaw, "plate_pitch": pitch, "clear_shot": nothing,
                 "enemy_chassis_sin": chassis.sin(), "enemy_chassis_cos": chassis.cos()}
        # Before it has been seen at all, there is only the horizon to look along.
        level = {"plate_pitch": -get("elevation"), "aim_error": nothing + math.pi / 2}
        told = {name: torch.where(self.known, value, level.get(name, nothing)) for name, value in guess.items()}
        out = x.clone()
        for name, value in told.items():
            out[:, _COLUMN[name]] = torch.where(seen, get(name), value)
        out[:, _COLUMN["known"]], out[:, _COLUMN["gone"]] = self.known.float(), self.gone
        return out

    def _last(self, name):
        return self.last[:, PRIVILEGED.index(name)]


def playing(teacher):
    """A function from observations to actions, that remembers. For matches that start together, and once."""
    sight = None

    @torch.no_grad()
    def act(obs):
        nonlocal sight
        if sight is None:
            sight = Sight(teacher.limited, len(obs["state"]), obs["state"].device)
        return teacher(sight(obs))
    return act


def advantages(rewards, values, dones, discount, trace):
    """GAE. `values` has one more step than the others."""
    out, ahead = torch.zeros_like(rewards), 0
    for t in reversed(range(len(rewards))):
        on = 1. - dones[t].float()
        error = rewards[t] + discount * values[t + 1] * on - values[t]
        out[t] = ahead = error + discount * trace * on * ahead
    return out


def promise(x):
    """How good a shot it has: facing the opponent, in the clear, on the plate."""
    aim, clear = x[..., _AIM], x[..., _CLEAR]
    return .0005 * (1 - aim / math.pi) + .0003 * clear + .0007 * clear * torch.exp(-aim / .05)


def crowding(x):
    """0 with the robots' centres 1.5 m apart or more, 1 within 1 m. They are .6 m wide."""
    return ((1.5 - 5 * torch.hypot(x[..., _AHEAD], x[..., _LEFT])) / .5).clamp(0, 1)


class Rivals:
    """Copies of the teacher for it to fight. An equal share of the matches
    belongs to each seat. The teacher as it is now always sits in the first,
    and the one that training began with in the second, to measure progress by.
    Past copies take the others, those it beats least more often."""

    def __init__(self, teacher, worlds, seats, keep, members=()):
        if seats < 2 or worlds % seats:
            raise ValueError("matches must divide evenly between at least 2 seats")
        self.teacher, self.keep, self.members = teacher, keep, list(members)
        self.players = [copy.deepcopy(teacher).requires_grad_(False) for _ in range(seats - 1)]
        device = teacher.log_std.device
        self.seat = torch.arange(worlds, device=device) * seats // worlds
        self.seated = [0] * (seats - 1)
        self.whole = torch.zeros(worlds, dtype=bool, device=device)  # matches played by one rival from the start
        self.results = torch.zeros(seats, 3, device=device)  # matches, won and lost since they sat down
        self.begun = torch.zeros(3, device=device)  # the same of the second seat's, since the last report
        if not self.members:
            self.add(0)
        self.sit()

    def add(self, steps):
        """Keep a copy of the teacher as it is, in place of the easiest one if there are too many."""
        weights = {name: value.clone() for name, value in self.teacher.state_dict().items()
                   if not name.startswith("critic")}
        self.members.append({"weights": weights, "score": .5, "steps": steps})
        if len(self.members) > self.keep:
            easiest = max(range(1, self.keep), key=lambda k: self.members[k]["score"])
            del self.members[easiest]

    def sit(self):
        """Count what the seated scored, and seat others."""
        for k, (matches, won, lost) in zip(self.seated, self.results[1:].tolist()):
            member, trust = self.members[k], matches / (matches + 100)
            member["score"] += trust * ((won + .5 * (matches - won - lost)) / max(matches, 1) - member["score"])
        odds = torch.tensor([(1 - member["score"]) ** 2 + .02 for member in self.members])
        self.seated = [0] + torch.multinomial(odds, len(self.players) - 1, replacement=True).tolist()
        for player, k in zip(self.players, self.seated):
            player.load_state_dict(self.members[k]["weights"], strict=False)
        self.results.zero_()
        self.whole.zero_()

    def act(self, x):
        players = [self.teacher, *self.players]
        return torch.cat([player(part) for player, part in zip(players, x.chunk(len(players)))])

    def count(self, done, rival, info):
        """Matches that ended, by whether they were against a rival."""
        result = torch.stack([torch.ones_like(info["won"]), info["won"], (info["hp"] < info["enemy_hp"]).float()], -1)
        result = result * (done & rival & self.whole)[:, None]
        self.results.index_add_(0, self.seat, result)
        self.begun += result[self.seat == 1].sum(0)
        self.whole |= done

    def report(self):
        matches, won, lost = self.begun.tolist()
        self.begun.zero_()
        out = {"pool": len(self.members), "hardest": round(min(m["score"] for m in self.members), 3)}
        if matches:
            out.update(first_matches=int(matches), first_won=round(won / matches, 4),
                       first_lost=round(lost / matches, 4))
        return out


class Trainer:
    def __init__(self, env, teacher, settings, rivals=None):
        self.env, self.teacher, self.settings, self.rivals = env, teacher, settings, rivals
        self.updates = 0
        self.optimizer = torch.optim.Adam(teacher.parameters(), settings.learning_rate, eps=1e-5)
        self.steps, self.minutes = 0, 0.
        self.skill = 0.  # 0 to 1, for how far to the last mix of opponents
        self.start()
        self.shots, self.score = torch.zeros(env.worlds, device=self.x.device), Score(env)

    def start(self):
        self.mix()
        obs = self.env.reset()
        self.env.stagger()
        self.sight, self.their_sight = (
            Sight(self.teacher.limited, self.env.worlds, self.env.device) for _ in range(2))
        self._see(obs)

    def _see(self, obs, start=None):
        self.x, self.truth = self.sight(obs, start), inputs(obs)
        self.theirs = self.their_sight(obs["rival"], start) if self.rivals else None

    def mix(self):
        first, last = self.settings.first, self.settings.rivals if self.rivals else self.settings.last
        self.env.set_opponent({name: a + self.skill * (b - a) for name, a, b in zip(OPPONENTS, first, last)})

    @torch.no_grad()
    def collect(self):
        s, keep = self.settings, []
        for _ in range(s.rollout):
            x, truth, opponent = self.x, self.truth, self.env.opponent.clone()
            action, log_prob, mean, fire = self.teacher.sample(x)
            if self.rivals:
                obs, reward, done, info = self.env.step(action.clamp(-1, 1), self.rivals.act(self.theirs))
                self.rivals.count(done, opponent == OPPONENTS.index("rival"), info)
            else:
                obs, reward, done, info = self.env.step(action.clamp(-1, 1))
            self._see(obs, done)
            fired = info["shots"] - self.shots
            self.shots = info["shots"] * ~done
            self.score.count(done, info, opponent, True)
            hit = self.env.cfg.game_damage / self.env.cfg.robot_hp
            change = self.teacher.add((action[:, :-1].clamp(-1, 1) - x[:, _LAST]).square())
            cost = s.shot * hit * fired + s.crowd * crowding(self.truth) * ~done + s.jerk * change
            reward = reward - self.skill * cost + (1 - self.skill) * s.guide * promise(self.truth) * ~done
            keep.append((x, truth, opponent, action, log_prob, mean, fire, reward, done))
        self.steps += s.rollout * self.env.worlds
        return [torch.stack(each) for each in zip(*keep)]

    def update(self, rollout):
        s, teacher = self.settings, self.teacher
        x, truth, opponent, action, log_prob, mean, fire, reward, done = rollout
        with torch.no_grad():
            values = teacher.values(torch.cat([truth, self.truth[None]]),
                                    torch.cat([opponent, self.env.opponent[None]]))
            gain = advantages(reward, values, done, s.discount, s.trace)
            target, std = gain + values[:-1], teacher.log_std.exp().clone()
            gain = (gain - gain.mean()) / (gain.std() + 1e-8)
        flat = [each.flatten(0, 1) for each in (
            x, truth, opponent, action, log_prob, mean, fire, gain, target, values[:-1])]
        losses, count = torch.zeros(3, device=x.device), 0
        for _ in range(s.epochs):
            for batch in torch.randperm(len(flat[0]), device=x.device).chunk(s.minibatches):
                x_, truth_, opponent_, action_, old, mean_, fire_, gain_, target_, value_ = (
                    each[batch] for each in flat)
                now, trigger = teacher.heads(x_)
                with torch.no_grad():
                    apart = divergence(mean_, std, fire_, now, teacher.log_std.exp(), trigger,
                                       teacher.add).mean().item()
                    rate = self.optimizer.param_groups[0]
                    if apart > 2 * s.divergence:
                        rate["lr"] = max(rate["lr"] / 1.5, 1e-5)
                    elif apart < s.divergence / 2:
                        rate["lr"] = min(rate["lr"] * 1.5, 2e-3)
                ratio = (teacher.log_prob(action_, now, trigger) - old).exp()
                actor = -torch.min(gain_ * ratio, gain_ * ratio.clamp(1 - s.clip, 1 + s.clip)).mean()
                value = teacher.values(truth_, opponent_)
                near = value_ + (value - value_).clamp(-s.clip, s.clip)
                critic = torch.max((value - target_) ** 2, (near - target_) ** 2).mean()
                entropy = teacher.entropy(trigger).mean()
                # Past the ends of the range a command changes nothing, and its gradient dies.
                beyond = (now.abs() - 1).clamp(min=0).square().mean()
                loss = actor + s.value * critic - s.entropy * entropy + .1 * beyond
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(teacher.parameters(), 1.)
                self.optimizer.step()
                losses += torch.stack([actor, critic, entropy]).detach()
                count += 1
        teacher.learn_scale(x)
        self.updates += 1
        if self.rivals and self.updates % s.refresh == 0:
            self.rivals.add(self.steps)
            self.rivals.sit()
        clear = truth[..., _CLEAR]
        explained = 1 - (target - values[:-1]).var() / (target.var() + 1e-8)
        return dict(zip(("actor", "critic", "entropy"), (losses / count).tolist()), explained=explained.item(),
                    aim_error=((truth[..., _AIM] * clear).sum() / clear.sum().clamp(min=1)).item(),  # with a clear shot
                    clear=clear.mean().item(), crowding=crowding(truth).mean().item(),
                    in_view=truth[..., _COLUMN["in_view"]].mean().item(),
                    rate=self.optimizer.param_groups[0]["lr"], std=teacher.log_std.exp().tolist())

    def report(self):
        """How the matches that ended since the last report went, by opponent."""
        out = self.score.take()
        still = out.get("still")
        if still and still["matches"] >= 20:
            self.skill = min(1., max(self.skill, still["dealt"] / self.env.cfg.robot_hp / .8))
            self.mix()
        if self.rivals:
            out["rivals"] = self.rivals.report()
        return out


def divergence(mean, std, fire, mean2, std2, fire2, add=lambda motions: motions.sum(-1)):
    """KL from the old policy to the new."""
    p = fire.sigmoid()
    trigger = p * (fire - fire2) + nn.functional.softplus(fire2) - nn.functional.softplus(fire)
    return trigger + add(torch.log(std2 / std) + (std ** 2 + (mean - mean2) ** 2) / (2 * std2 ** 2) - .5)


TALLY = ("matches", "won", "lost", "dealt", "taken", "shots", "seconds", "broken")


class Score:
    """How matches went, by opponent."""

    def __init__(self, env):
        self.damage = env.cfg.game_damage
        self.played = torch.zeros(len(OPPONENTS), len(TALLY), device=env.device)
        self.sums = torch.zeros(env.worlds, 2, device=env.device)  # dealt and taken, this match

    def count(self, done, info, opponent, only):
        """A step of every match, which of them ended with it, and the only ones that count."""
        self.sums += torch.stack([info["damage_dealt"], info["damage_taken"]], -1)
        row = torch.stack([torch.ones_like(info["won"]), info["won"], (info["hp"] < info["enemy_hp"]).float(),
                           *self.sums.unbind(-1), info["shots"], info["seconds"], info["broken"]], -1)
        self.played.index_add_(0, opponent, row * (done & only)[:, None])
        self.sums *= ~done[:, None]

    def take(self):
        """The summary since the last."""
        out = summary(self.played, self.damage)
        self.played.zero_()
        return out


def summary(tally, damage):
    """Per opponent, from sums over matches in TALLY's order."""
    out = {}
    for name, row in zip(OPPONENTS, tally.tolist()):
        row = dict(zip(TALLY, row))
        n = row["matches"]
        if n:
            out[name] = {"matches": int(n), **{key: round(row[key] / n, 4) for key in TALLY[1:]},
                         "hit_rate": round(row["dealt"] / damage / max(row["shots"], 1), 4)}
    return out


def save(path, trainer):
    partial = path.with_suffix(".partial")
    torch.save({"teacher": trainer.teacher.state_dict(), "optimizer": trainer.optimizer.state_dict(),
                "steps": trainer.steps, "minutes": trainer.minutes, "skill": trainer.skill,
                "settings": asdict(trainer.settings), "rivals": trainer.rivals.members if trainer.rivals else [],
                "inputs": TOLD, "actions": ACTIONS}, partial)
    partial.replace(path)


def load(path, device="cuda:0"):
    """A trained teacher, and everything else in its checkpoint."""
    kept = torch.load(path, map_location=device, weights_only=True)
    if tuple(kept["actions"]) != ACTIONS or tuple(kept["inputs"]) not in (TOLD, STATE + PRIVILEGED):
        raise ValueError(f"{path} was trained on other observations or actions")
    if tuple(kept["inputs"]) != TOLD:
        _widen(kept)
    kept["teacher"].setdefault("aims", torch.tensor(False, device=device))  # before there were such
    teacher = Teacher().to(device)
    teacher.load_state_dict(kept["teacher"])
    return teacher, kept


def _widen(kept):
    """Make room in a checkpoint from before SIGHT, and in its critic for rivals if it is from before those.
    The new inputs count for nothing until it learns to use them."""
    new, told, kinds = len(SIGHT), INPUTS - len(SIGHT), len(OPPONENTS)

    def wider(value):
        if value.ndim == 2 and value.shape[1] == told:
            return nn.functional.pad(value, (0, new))
        if value.ndim == 2 and told < value.shape[1] <= told + kinds:
            blank = value.new_zeros(len(value), new)
            return nn.functional.pad(torch.cat([value[:, :told], blank, value[:, told:]], 1),
                                     (0, told + kinds - value.shape[1]))
        return value

    rivals = [member["weights"] for member in kept.get("rivals", [])]
    for values in (kept["teacher"], *kept["optimizer"]["state"].values(), *rivals):
        for name, value in values.items():
            # A flag is about as often 0 as 1.
            values[name] = nn.functional.pad(value, (0, new), value={"mean": .5, "var": .25}[name]) if name in (
                "mean", "var") else wider(value)
        if "mean" in values:
            values["limited"] = torch.tensor(False, device=values["mean"].device)


def train(name, hours, start=None, seed=0, rivals=False, limited=False, aims=False, **changes):
    """limited: tell it of the opponent only what a camera could show, if `start` was not already so.
    aims: have something else drive, so that it learns only to aim."""
    from .duel_gpu import DuelBatch
    folder = RUNS / name
    again = start is not None and Path(start).parent.resolve() == folder.resolve()
    folder.mkdir(parents=True, exist_ok=again)
    torch.manual_seed(seed)
    settings = Settings(**(AIMS if aims else {}) | changes)
    driving = {"driver": DRIVERS, "manner": FOES} if aims else {}
    env = DuelBatch(settings.worlds, "still", privileged=True, rival=rivals, seed=seed, **driving)
    teacher, kept = load(start) if start else (Teacher().to(env.device), None)
    if limited and not teacher.limited:
        teacher.limited.fill_(True)
        # It has to try things again, to find out how to look for the opponent.
        teacher.log_std.data.clamp_(min=math.log(.15))
    if aims and not teacher.aims:
        teacher.aims.fill_(True)
        teacher.log_std.data.clamp_(min=math.log(.15))
    pool = None
    if rivals:
        members = kept.get("rivals", []) if again else []
        pool = Rivals(teacher, settings.worlds, settings.seats, settings.keep, members)
    trainer = Trainer(env, teacher, settings, pool)
    if kept:
        trainer.optimizer.load_state_dict(kept["optimizer"])
        trainer.steps, trainer.minutes, trainer.skill = kept["steps"], kept["minutes"] if again else 0., kept["skill"]
        trainer.start()
    else:
        teacher.learn_scale(trainer.collect()[0])
    begun = saved = reported = time.time()
    steps, before = trainer.steps, trainer.minutes
    with open(folder / "log.jsonl", "a") as log:
        while time.time() - begun < hours * 3600:
            news = trainer.update(trainer.collect())
            now = time.time()
            trainer.minutes = before + (now - begun) / 60
            if now - reported > 20:
                news.update(trainer.report(), steps=trainer.steps, skill=round(trainer.skill, 3),
                            minutes=round(trainer.minutes, 2), planned=round(before + hours * 60, 2),
                            steps_per_second=round((trainer.steps - steps) / (now - reported)))
                reported, steps = now, trainer.steps
                log.write(json.dumps(news) + "\n")
                log.flush()
                print(describe(news), flush=True)
            if now - saved > 300:
                save(folder / "latest.pt", trainer)
                saved = now
    save(folder / "latest.pt", trainer)


def results(news):
    """A few words on how each opponent went."""
    return [f"{name} won {r['won']:.0%} lost {r['lost']:.0%} dealt {r['dealt']:.0f} taken {r['taken']:.0f} "
            f"hits {r['hit_rate']:.0%}" for name, r in news.items() if name in OPPONENTS]


def describe(news):
    parts = [f"{news['minutes']:6.1f} min {news['steps'] / 1e6:7.1f}M steps, skill {news['skill']:.2f}, "
             f"off by {math.degrees(news['aim_error']):.0f} deg, clear {news['clear']:.0%}", *results(news)]
    pool = news.get("rivals", {})
    if "first_won" in pool:
        parts.append(f"against its first version won {pool['first_won']:.0%} lost {pool['first_lost']:.0%}, "
                     f"hardest of {pool['pool']} {pool['hardest']:.0%}")
    return " | ".join(parts)


@torch.no_grad()
def evaluate(player, matches=256, seed=1, rival=None, device="cuda:0", **config):
    """Full matches against each opponent, from the same starts for the same
    seed. player, and rival to play one too: functions of the observations (see `playing`)."""
    from .duel_gpu import DuelBatch
    kinds = len(OPPONENTS) if rival else len(OPPONENTS) - 1
    worlds = matches * kinds
    env = DuelBatch(worlds, privileged=True, rival=rival is not None, seed=seed, device=device, **config)
    env.fight.opponent.assign(torch.arange(kinds).repeat_interleave(matches).int().numpy())
    obs, kind = env._observation(), env.opponent.clone()
    score, on = Score(env), torch.ones(worlds, dtype=bool, device=device)
    while on.any():
        obs, _, done, info = env.step(player(obs), rival(obs["rival"]) if rival else None)
        score.count(done, info, kind, on)
        on &= ~done
    return score.take()


def main():
    parser = argparse.ArgumentParser(prog="python -m e2e_control.teacher")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("name", help="the run's folder under runs/")
    training.add_argument("--hours", type=float, default=2.)
    training.add_argument("--start", help="a checkpoint to go on from")
    training.add_argument("--rivals", action="store_true", help="fight copies of itself too")
    training.add_argument("--limited", action="store_true",
                          help="tell it of the opponent only what a camera could show, for a camera model to copy")
    training.add_argument("--aims", action="store_true", help="only aim, while something else drives")
    training.add_argument("--seed", type=int, default=0)
    scoring = commands.add_parser("evaluate")
    scoring.add_argument("checkpoint")
    scoring.add_argument("--against", help="another checkpoint, to play as a fourth opponent")
    scoring.add_argument("--matches", type=int, default=256, help="against each opponent")
    args = parser.parse_args()
    if args.command == "train":
        train(args.name, args.hours, args.start, args.seed, args.rivals, args.limited, args.aims)
    else:
        rival = playing(load(args.against)[0]) if args.against else None
        for name, result in evaluate(playing(load(args.checkpoint)[0]), args.matches, rival=rival).items():
            print(f"{name:6}", "  ".join(f"{key} {value:g}" for key, value in result.items()))


if __name__ == "__main__":
    main()
