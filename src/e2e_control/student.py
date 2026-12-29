"""The camera model: plays the 1v1 from what the real robot has.

It sees the front camera and STATE, never PRIVILEGED, and remembers what it
saw. It learns by copying the teacher: it plays the matches itself, and at every
step is told what the teacher would have done there (DAgger), so it also learns
to recover from its own mistakes. From a teacher that only aims it learns only
that, while something else drives. With a delay, what it decides from an image
takes effect that many images later, as on a real robot, and it copies what the
teacher would do then.

    python -m e2e_control.student train NAME --teacher CHECKPOINT [--hours 2] [--start CHECKPOINT] [--delay 1]
    python -m e2e_control.student evaluate CHECKPOINT [--against TEACHER]
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from . import RUNS, teacher as teaching
from .duel import ACTIONS, OPPONENTS, PRIVILEGED, STATE, TURN, foresee
from .teacher import SIGHT, TOLD, Score, Sight, inputs

SIZE = 480, 300  # of the image; at half this, a light bar 4 m away is thinner than a pixel
_TEAM = STATE.index("team")
# Its own last command is left out: the teacher's next is nearly the same, so it
# would learn to repeat itself instead of looking.
_FELT = [k for k, name in enumerate(STATE) if not name.startswith("last_")]
_AIM, _CLEAR, _IN_VIEW = (TOLD.index(name) for name in ("aim_error", "clear_shot", "in_view"))


@dataclass
class Settings:
    worlds: int = 512
    rollout: int = 32  # steps between updates, and that it learns to remember over
    epochs: int = 2
    minibatches: int = 16
    learning_rate: float = 5e-4  # falls to a twentieth of this by the end
    led: float = 3e6  # steps over which the teacher, who plays them all at first, hands the matches over
    trigger: float = .2  # weight of firing when the teacher would
    delay: int = 0  # steps from an image to when what it decides from it takes effect
    guess: float = .1  # weight of guessing what the teacher is told, which teaches it to see and remember
    # Odds of each of OPPONENTS. The rival is the teacher.
    opponents: tuple = (.15, .25, .3, .3)


# Where they differ for one that only aims: nobody it meets shoots back.
AIMS = {"opponents": teaching.AIMS["last"]}


class Student(nn.Module):
    delay = 0  # that it learned to play with

    def __init__(self, memory=384):
        super().__init__()
        self.eye = nn.Sequential(
            nn.Conv2d(3, 32, 8, 4, 2), nn.ELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ELU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.ELU(), nn.Conv2d(96, 64, 3, 2, 1), nn.ELU(), nn.Flatten())
        with torch.no_grad():
            seen = self.eye(torch.zeros(1, 3, SIZE[1], SIZE[0])).shape[1]
        self.seen = nn.Sequential(nn.Linear(seen, 256), nn.LayerNorm(256), nn.ELU())
        self.body = nn.Sequential(nn.Linear(len(_FELT), 64), nn.ELU())
        self.memory = nn.GRUCell(256 + 64, memory)
        self.trunk = nn.Sequential(nn.Linear(memory + 256 + 64, 256), nn.ELU())
        self.act = nn.Linear(256, len(ACTIONS))
        self.guess = nn.Linear(256, len(PRIVILEGED) + len(SIGHT))
        nn.init.orthogonal_(self.act.weight, .01)
        nn.init.zeros_(self.act.bias)
        self.register_buffer("mean", torch.zeros(len(STATE)))
        self.register_buffer("std", torch.ones(len(STATE)))

    def begin(self, matches):
        """The memory a match starts with: nothing."""
        return self.mean.new_zeros(matches, self.memory.hidden_size)

    def look(self, image, state):
        """Per image (N x height x width x RGB, uint8) and state, before any memory."""
        # The short exposure leaves the arena very dark. Half precision, as whole takes gigabytes.
        light = (image.permute(0, 3, 1, 2).to(torch.half if image.is_cuda else torch.float) / 255).sqrt()
        with torch.autocast(light.device.type, torch.bfloat16, enabled=light.is_cuda):
            seen = self.eye(light.contiguous(memory_format=torch.channels_last))
        return torch.cat([self.seen(seen.float()), self.body(((state - self.mean) / self.std)[:, _FELT])], -1)

    def think(self, looked, memory):
        """The mean of each motion and the log-odds of firing, its guess at what
        the teacher is told, and its new memory."""
        memory = self.memory(looked, memory)
        trunk = self.trunk(torch.cat([memory, looked], -1))
        return self.act(trunk), self.guess(trunk), memory

    def forward(self, image, state, memory):
        """An action as the environment takes it, and the memory for the next step."""
        out, _, memory = self.think(self.look(image, state), memory)
        return decide(out), memory

    def follow(self, images, states, starts, memory):
        """`think` over steps x matches, forgetting where a match starts."""
        looked = self.look(images.flatten(0, 1), states.flatten(0, 1)).view(*starts.shape, -1)
        outs = []
        for each, start in zip(looked, starts):
            out, guess, memory = self.think(each, memory * ~start[:, None])
            outs.append((out, guess))
        return (torch.stack(each) for each in zip(*outs))


def decide(out):
    return torch.cat([out[..., :-1].clamp(-1, 1), torch.where(out[..., -1:] > 0, 1., -1.)], -1)


class Outbox:
    """The commands of a batch of matches that are still on their way."""

    def __init__(self, delay, matches, device):
        self.coming = torch.zeros(delay, matches, len(ACTIONS), device=device)
        self.turn = torch.as_tensor(TURN, dtype=torch.float32, device=device)

    def foresee(self, state, start=None):
        """STATE, allowing for them. start: matches that have just begun, where there are none."""
        if start is not None:
            self.coming = self.coming * ~start[:, None]
        return foresee(state, self.coming[..., 3:5].sum(0) * self.turn)

    def send(self, action):
        """Send another, and get the one that takes effect now."""
        due = torch.cat([self.coming, action[None]])
        self.coming = due[1:]
        return due[0]


def playing(student):
    """A function from observations to actions, that remembers. For matches that
    start together, and once. The actions come with the delay it learned with."""
    memory = outbox = None

    @torch.no_grad()
    def act(obs):
        nonlocal memory, outbox
        if memory is None:
            memory = student.begin(len(obs["state"]))
            outbox = Outbox(student.delay, len(memory), memory.device)
        action, memory = student(obs["image"], outbox.foresee(obs["state"]), memory)
        return outbox.send(action)
    return act


class Copier:
    def __init__(self, env, student, teacher, settings):
        self.env, self.student, self.teacher, self.settings = env, student, teacher, settings
        self.optimizer = torch.optim.Adam(student.parameters(), settings.learning_rate, eps=1e-5)
        self.steps, self.minutes, self.score = 0, 0., Score(env)
        self.obs = env.reset()
        env.stagger()
        self.sight, self.their_sight = (Sight(teacher.limited, env.worlds, env.device) for _ in range(2))
        self.motions = slice(3 if teacher.aims else 0, len(ACTIONS) - 1)  # that are its own to make
        self.start = torch.ones(env.worlds, dtype=bool, device=env.device)
        self.memory = student.begin(env.worlds)
        self.outbox = Outbox(settings.delay, env.worlds, env.device)
        # What it saw takes most of the GPU's memory, so the room for it is kept.
        self.images = self.obs["image"].new_empty((settings.rollout, *self.obs["image"].shape))
        self.own = torch.zeros(env.worlds, dtype=bool, device=env.device)  # matches it played from start to end

    @torch.no_grad()
    def collect(self):
        """Play on, and note what the teacher would have done."""
        before, keep = self.memory, []
        # Those the teacher leads change with every rollout, so it also takes over after mistakes.
        share = 1 - self.steps / max(self.settings.led, 1)
        led = torch.randperm(self.env.worlds, device=self.env.device) < share * self.env.worlds
        for t in range(self.settings.rollout):
            obs, opponent = self.obs, self.env.opponent.clone()
            x, theirs = self.sight(obs, self.start), self.their_sight(obs["rival"], self.start)
            told, state = self.teacher(x), self.outbox.foresee(obs["state"], self.start)
            action, self.memory = self.student(obs["image"], state, self.memory * ~self.start[:, None])
            self.images[t] = obs["image"]
            keep.append((state, self.start, told, action, inputs(obs), self.teacher.normal(x)))
            action = self.outbox.send(torch.where(led[:, None], told, action))
            self.obs, _, self.start, info = self.env.step(action, self.teacher(theirs))
            self.score.count(self.start, info, opponent, self.own)
            self.own = torch.where(self.start, ~led, self.own & ~led)
        self.steps += self.settings.rollout * self.env.worlds
        return before, *(torch.stack(each) for each in zip(*keep))

    def update(self, rollout):
        s, student = self.settings, self.student
        before, states, starts, told, did, truth, scaled = rollout
        # Each decision is held against what the teacher would do when it takes
        # effect, unless that is in another match, or not known yet.
        steps = len(starts) - s.delay
        told, truth, scaled = told[s.delay:], truth[s.delay:], scaled[s.delay:, :, len(STATE):].clamp(-5, 5)
        counts = torch.ones_like(starts[:steps])
        for later in range(1, s.delay + 1):
            counts &= ~starts[later:later + steps]
        losses, count = torch.zeros(3, device=before.device), 0
        for _ in range(s.epochs):
            for some in torch.randperm(self.env.worlds, device=before.device).chunk(s.minibatches):
                out, guess = student.follow(self.images[:, some], states[:, some], starts[:, some], before[some])
                these = counts[:, some]
                out, guess, wanted = out[:steps][these], guess[:steps][these], told[:, some][these]
                # Where the teacher knows more than can be seen, half its choices
                # are one way and half the other. This settles on the likelier,
                # where a squared error would stop in the middle.
                motion = nn.functional.smooth_l1_loss(
                    out[..., self.motions], wanted[..., self.motions], beta=.05)
                trigger = nn.functional.binary_cross_entropy_with_logits(
                    out[..., -1], (wanted[..., -1] > 0).float())
                guess = nn.functional.smooth_l1_loss(guess, scaled[:, some][these])
                self.optimizer.zero_grad()
                (motion + s.trigger * trigger + s.guess * guess).backward()
                nn.utils.clip_grad_norm_(student.parameters(), 1.)
                self.optimizer.step()
                losses += torch.stack([motion, trigger, guess]).detach()
                count += 1
        news = dict(zip(("motion", "trigger", "guess"), (losses / count).tolist()))
        news |= agreement(told[counts], did[:steps][counts], truth[counts])
        if self.teacher.aims:
            del news["copy"]["driving"]
        return news

    def report(self):
        return self.score.take()


def agreement(told, did, truth):
    """How close it came to the teacher, before learning from it."""
    clear, view = truth[..., _CLEAR], truth[..., _IN_VIEW]
    off = (did - told).abs()
    return {"copy": {"driving": off[..., :3].mean().item(), "turret": off[..., 3:5].mean().item(),
                     "trigger": (off[..., 5] < 1).float().mean().item(), "in_view": view.mean().item()},
            "aim_error": ((truth[..., _AIM] * clear).sum() / clear.sum().clamp(min=1)).item(),
            "clear": clear.mean().item()}


def new(teacher):
    """An untrained student that scales STATE as the teacher does, except its colour, which the teacher ignores."""
    student = Student().to(teacher.mean.device)
    student.mean.copy_(teacher.mean[:len(STATE)])
    student.std.copy_((teacher.var[:len(STATE)] + 1e-6).clamp(min=1e-4).sqrt())
    student.mean[_TEAM], student.std[_TEAM] = 0, 1
    return student


def save(path, copier, taught_by):
    partial = path.with_suffix(".partial")
    torch.save({"student": copier.student.state_dict(), "optimizer": copier.optimizer.state_dict(),
                "steps": copier.steps, "minutes": copier.minutes, "settings": asdict(copier.settings),
                "taught_by": str(taught_by), "inputs": STATE, "actions": ACTIONS, "size": SIZE}, partial)
    partial.replace(path)


def load(path, device="cuda:0"):
    """A trained student, and everything else in its checkpoint."""
    kept = torch.load(path, map_location=device, weights_only=True)
    if (tuple(kept.get("inputs", ())), tuple(kept["actions"]), tuple(kept.get("size", ()))) != (STATE, ACTIONS, SIZE):
        raise ValueError(f"{path} is not a camera model, or was trained on other observations or actions")
    student = Student().to(device)
    student.load_state_dict(kept["student"])
    student.delay = kept["settings"].get("delay", 0)
    return student, kept


def train(name, taught_by, hours, start=None, seed=0, **changes):
    from .duel_gpu import DuelBatch
    folder = RUNS / name
    again = start is not None and Path(start).parent.resolve() == folder.resolve()
    folder.mkdir(parents=True, exist_ok=again)
    # Images fill most of the GPU's memory; this keeps gaps from wasting the rest.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    teacher = teaching.load(taught_by)[0].requires_grad_(False)
    settings = Settings(**(AIMS if teacher.aims else {}) | changes)
    driving = {"driver": teaching.DRIVERS, "manner": teaching.FOES} if teacher.aims else {}
    student, kept = load(start) if start else (new(teacher), None)
    student.delay = settings.delay
    env = DuelBatch(settings.worlds, dict(zip(OPPONENTS, settings.opponents)), SIZE, blue=None, privileged=True,
                    rival=True, seed=seed, **driving)
    copier = Copier(env, student, teacher, settings)
    if kept:
        copier.optimizer.load_state_dict(kept["optimizer"])
        copier.steps, copier.minutes = kept["steps"], kept["minutes"] if again else 0.
    begun = saved = reported = time.time()
    steps, before = copier.steps, copier.minutes
    with open(folder / "log.jsonl", "a") as log:
        while (spent := (time.time() - begun) / 3600 / hours) < 1:
            rate = settings.learning_rate * (.525 + .475 * math.cos(math.pi * spent))
            copier.optimizer.param_groups[0]["lr"] = rate
            news = copier.update(copier.collect())
            now = time.time()
            copier.minutes = before + (now - begun) / 60
            if now - reported > 20:
                news.update(copier.report(), steps=copier.steps, rate=rate, minutes=round(copier.minutes, 2),
                            planned=round(before + hours * 60, 2),
                            steps_per_second=round((copier.steps - steps) / (now - reported)))
                reported, steps = now, copier.steps
                log.write(json.dumps(news) + "\n")
                log.flush()
                print(describe(news), flush=True)
            if now - saved > 300:
                save(folder / "latest.pt", copier, taught_by)
                saved = now
    save(folder / "latest.pt", copier, taught_by)


def describe(news):
    copy = news["copy"]
    driving = f"{copy['driving']:.3f} driving " if "driving" in copy else ""
    return " | ".join([
        f"{news['minutes']:6.1f} min {news['steps'] / 1e6:6.1f}M steps, off the teacher by "
        f"{driving}{copy['turret']:.3f} turret, trigger {copy['trigger']:.0%}, "
        f"in view {copy['in_view']:.0%}, "
        f"aim {math.degrees(news['aim_error']):.0f} deg", *teaching.results(news)])


def main():
    parser = argparse.ArgumentParser(prog="python -m e2e_control.student")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("name", help="the run's folder under runs/")
    training.add_argument("--teacher", required=True, help="the teacher's checkpoint")
    training.add_argument("--hours", type=float, default=2.)
    training.add_argument("--start", help="a camera model's checkpoint to go on from")
    training.add_argument("--delay", type=int, default=0,
                          help="from an image to when what it decides from it takes effect, in steps of 1/30 s")
    training.add_argument("--seed", type=int, default=0)
    scoring = commands.add_parser("evaluate")
    scoring.add_argument("checkpoint")
    scoring.add_argument("--against", help="a teacher's checkpoint, to play as a fourth opponent")
    scoring.add_argument("--matches", type=int, default=128, help="against each opponent")
    args = parser.parse_args()
    if args.command == "train":
        train(args.name, args.teacher, args.hours, args.start, args.seed, delay=args.delay)
    else:
        rival = teaching.playing(teaching.load(args.against)[0]) if args.against else None
        scores = teaching.evaluate(playing(load(args.checkpoint)[0]), args.matches, rival=rival, image_size=SIZE,
                                   blue=None)
        for name, result in scores.items():
            print(f"{name:6}", "  ".join(f"{key} {value:g}" for key, value in result.items()))


if __name__ == "__main__":
    main()
