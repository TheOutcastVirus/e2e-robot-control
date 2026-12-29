# E2E robot control

An end-to-end model that drives, aims and shoots the team's IN26 infantry, trained
in the MuJoCo simulator from
[tr-autonomy-comp-2026](https://github.com/Triton-Robotics/tr-autonomy-comp-2026).

## Setup

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), an EGL-capable GPU driver, and
SSH access to the team repo.

```bash
git submodule update --init
uv sync
uv run pytest
```

ROS is not needed, except to run the team's auto-aim (see [Aiming only](#aiming-only)).

## Layout

| Path | |
|---|---|
| `src/e2e_control/sim.py` | Sets up a match with the IN26 and the real 85 degree lens |
| `src/e2e_control/duel.py` | The 1v1 environment, one match at a time on the CPU. The reference |
| `src/e2e_control/duel_gpu.py` | The same 1v1, thousands of matches at once on the GPU. For training |
| `src/e2e_control/camera_gpu.py` | Its camera |
| `src/e2e_control/teacher.py` | The teacher: a player told where the opponent is, and its training |
| `src/e2e_control/student.py` | The camera model, which learns by copying the teacher |
| `src/e2e_control/aiming.py` | Scores how well something aims, the same way for a model and the team's auto-aim |
| `src/e2e_control/classical.py`, `classical/` | Runs the team's own auto-aim nodes in this simulator |
| `src/e2e_control/watch.py` | Films matches a player plays |
| `src/e2e_control/dashboard.py` | A live web page of training |
| `tests/` | Tests, including the GPU version against the CPU one |
| `external/tr-autonomy/` | The team repo, pinned to one commit |

`uv sync` puts the simulator (`tr_simulation_mujoco`) on the path straight from the
submodule, so there is no second copy to keep up to date.

## The 1v1 environment

```python
from e2e_control.duel import DuelEnv

env = DuelEnv(opponent="bot")  # or "still" or "mover", or a function to play it
obs, info = env.reset(seed=0)
obs, reward, over, truncated, info = env.step(env.action_space.sample())
```

Two IN26s start at random places and fight for up to 60 seconds. It is a
[gymnasium](https://gymnasium.farama.org) environment that runs at 30 steps per
simulated second.

- **Observations:** `image`, the front camera, and `state`, what the robot's serial
  link, lidar odometry and referee data already provide (`STATE` lists it).
  `privileged=True` adds the opponent's true state for training aids; never feed it to a
  model meant for the robot.
- **Actions**, each from -1 to 1: drive forward and left, spin the chassis, turn the
  turret in yaw and pitch, and fire (`ACTIONS`, `SCALE`).
- **Opponents:** `still` does nothing; `mover` drives, strafes and spins at random with
  its turret on the player but never fires; `bot` is the arcade's, which does. A
  `rival` is another player with the same view and controls: a function from its own
  observation to an action.
- **Reward:** the share of the opponent's HP taken, less the share lost, and 1 for
  winning or -1 for losing.

Not modelled yet: sensor noise, lens distortion and varied lighting. Commands take effect
at once; only the camera model's training and the aiming benchmark can delay them.

### On the GPU

```python
from e2e_control.duel_gpu import DuelBatch

env = DuelBatch(2048, opponent="bot", image_size=(240, 150))  # or None: no camera
obs, reward, over, info = env.step(actions)  # torch tensors on the GPU, a row per match
```

The physics is [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp); the wheel
control, balls, rules, bot, camera exposure and scoring are GPU copies of the simulator's
code. From the same state, a step scores exactly as on the CPU. A change to any of those
parts of the simulator has to be copied into `duel_gpu.py` or `camera_gpu.py`;
`tests/test_duel_gpu.py` fails until it is.

- `opponent` can also be a mix, as the odds of each: `{"still": 1, "bot": 2}`.
  `set_opponent` changes it for matches that start from then on.
- `blue=None` has each match played in either colour, drawn at random.
- With `rival=True`, `step(actions, rival_actions)` also plays the opponents drawn as
  `rival`, from what `obs["rival"]` shows them.
- A match that ends starts again by itself: its `reward`, `over` and `info` belong to the
  old match, its `obs` to the new one.
- Very rarely (about once in 3 million steps) the physics of a match breaks down. It
  then ends with no result and `info["broken"]` set.
- Shadows are off unless `shadows=True`.
- The first start compiles the GPU code, which takes a minute or two.

Steps a second on an RTX 4090:

| Camera | Matches | Steps/s |
| --- | --- | --- |
| None | 2,048 | 53,000 |
| None | 8,192 | 72,000 |
| 240 x 150 | 2,048 | 42,000 |
| 480 x 300 | 2,048 | 23,000 |

### On the CPU

Each environment uses one CPU core. On an i9-12900K, 16 in parallel give about 1,800
steps a second with the camera at 480 x 300, and 2,800 without it.

## The teacher

The teacher plays the 1v1 from `state` and `privileged`, without the camera. Learning to
fight is much faster that way. It cannot run on the robot; the camera model learns by
copying it.

```bash
uv run python -m e2e_control.teacher train NAME --hours 1.5
```

It learns by playing 4,096 matches at once (PPO). It starts mostly against opponents that
stand still, and moves on to the mover and the bot as its damage goes up. On top of the
environment's reward, it is paid a little for a good shot while it cannot hit yet, and
later charged for wasted balls, for crowding the opponent (it would ram it otherwise) and
for jerky commands. `Settings` has the numbers.

### Against itself

The bot is easy to beat, so a trained teacher goes on by fighting copies of itself:

```bash
uv run python -m e2e_control.teacher train NAME --start runs/FIRST/latest.pt --rivals
```

About two thirds of the matches are then against copies: itself as it is now, the
version it started from (a fixed measure of progress), and up to 24 past versions, of
which it meets the hardest most often. The rest are against the other opponents, so that
it does not forget them.

After 1.5 hours of this, starting from a teacher that had already trained 1.5 hours, it
won 256 of 256 matches against the one it started from.

### Limited to what a camera could show

A teacher that knows where the opponent is behind a wall, or behind its own back, does
things that nobody could copy by looking. So the last step is `--limited`: it is told of
the opponent only while it is in the camera's view, and after that where it was last seen
and how long ago. It then learns to look for it.

```bash
uv run python -m e2e_control.teacher train NAME --start runs/RIVALS/latest.pt --rivals --limited
```

After 45 minutes of this it won 79% of 256 matches against the teacher it started from,
which still knew where its opponent was all the time.

### Its results

`runs/NAME/` gets `log.jsonl` every 20 seconds and the checkpoint `latest.pt` every 5
minutes. `--start runs/NAME/latest.pt` goes on from one. To score a checkpoint against
each opponent, or film it (needs ffmpeg), with `--against CHECKPOINT` to fight another:

```bash
uv run python -m e2e_control.teacher evaluate runs/NAME/latest.pt
```

```bash
uv run python -m e2e_control.watch runs/NAME/latest.pt match.mp4 --opponent bot
```

## The camera model

This is the one meant for the robot. It plays from the camera at 480 x 300 and `STATE`,
30 times a second, and has a memory (a GRU) for what it can no longer see.

```bash
uv run python -m e2e_control.student train NAME --teacher runs/LIMITED/latest.pt --hours 2
```

It learns by copying a limited teacher. It plays 512 matches at once by itself, and at
every step is corrected to what the teacher would have done there (DAgger), so it also
sees how to recover from its own mistakes. At first the teacher takes turns with it. It
also has to guess what the teacher is told about the opponent, which helps it learn to
see; nothing uses that guess afterwards. Matches are played in either colour.

It is not shown its own last command: it would learn to repeat that instead of looking.

`runs/NAME/` is as for the teacher, and so are `evaluate` and films:

```bash
uv run python -m e2e_control.student evaluate runs/NAME/latest.pt --against runs/LIMITED/latest.pt
```

```bash
uv run python -m e2e_control.watch runs/NAME/latest.pt match.mp4 --opponent bot
```

After 2 hours (47 million steps) on an RTX 4090, over 512 new matches against each:

| Opponent | Won | Lost | HP taken | HP lost | Balls that hit |
| --- | --- | --- | --- | --- | --- |
| `still` | 99.4% | 0% | 394 | 0 | 88% |
| `mover` | 100% | 0% | 399 | 0 | 86% |
| `bot` | 100% | 0% | 400 | 22 | 87% |
| The teacher it copied | 33% | 66% | 363 | 381 | 89% |

An equal of the teacher would win half. It finds the opponent as fast as the teacher
does, and is furthest from what the teacher would do just after losing sight of it. It
was still gaining on the teacher at the end, but slowly: 29% of matches won after 80
minutes, 32% in the last 10.

These are matches in the simulator, without what it does not model yet (see above), and
with commands that take effect at once. This model was not trained with a delay, so expect
it to do much worse with one (see below).

## Aiming only

A smaller job, and one the team's auto-aim already does: something else drives, and the
model only turns the turret and fires. So the two can be compared.

```bash
uv run python -m e2e_control.teacher train AIMER --start runs/LIMITED/latest.pt --aims --hours 0.9
```

```bash
uv run python -m e2e_control.student train NAME --teacher runs/AIMER/latest.pt --start runs/CAMERA/latest.pt --hours 2
```

```bash
uv run python -m e2e_control.student train LATE --teacher runs/AIMER/latest.pt --start runs/NAME/latest.pt --delay 1 --hours 1
```

With `--delay 1`, what the model decides from an image takes effect one image (33 ms)
later. It copies what the teacher would do then, and is told how far its commands still on
their way will turn the turret, which the robot's software also knows.

### The benchmark

`aiming.py` plays 12-second engagements, the same ones for every aimer: the opponent
starts in view, 1.5 to 5 m away, and is parked, cruising, spinning, or both ("whirling"),
while the player is parked or whirling. The opponent never fires.

The team's auto-aim is its own compiled nodes and detector weights, run in step with the
simulator. Building them needs ROS 2 Jazzy:

```bash
classical/build.sh
```

```bash
uv run python -m e2e_control.aiming run TEAM --stack --centred --delay 5 --each 16 --workers 8
```

```bash
uv run python -m e2e_control.aiming run MODEL --player runs/LATE/latest.pt --delay 5 --each 16
```

```bash
uv run python -m e2e_control.aiming compare TEAM MODEL
```

`--delay` is from an image to its command, in steps of 1/150 s: 5 is 33 ms.

`--centred` removes an error in the team's ballistics node. When it aims straight at a
plate, it takes the lens's axis to meet the middle of the image; on the 85 degree lens it is
37 pixels above, so the node aims 2 degrees too high. The team repo's `main` has a fix since
commit `e041db2`, which the submodule here does not have yet.

### Results

Hits per engagement, over the same 128 engagements each. The heat limit allows about 25
shots.

| Aimer | No delay | 33 ms | 47 ms | 67 ms |
| --- | --- | --- | --- | --- |
| Team's auto-aim | 5.6 | | | |
| Team's auto-aim, `--centred` | 7.7 | 7.4 | | 7.1 |
| Camera model, trained without a delay | 15.3 | 5.0 | | |
| Camera model, trained with 33 ms | | **15.1** | 12.4 | 5.2 |
| The teacher it copied, which is told where the opponent is | 19.4 | | | |

At 33 ms, by what the robots do:

| Opponent | Player | Team's auto-aim, `--centred` | Camera model | Difference (95% interval) |
| --- | --- | --- | --- | --- |
| Parked | Parked | 21.8 | 20.8 | -1.1 (-4.7 to +1.2) |
| Parked | Whirling | 6.2 | 12.0 | +5.8 (+1.3 to +10.0) |
| Cruising | Parked | 6.5 | 17.0 | +10.5 (+7.7 to +13.3) |
| Cruising | Whirling | 5.2 | 16.3 | +11.1 (+8.1 to +14.1) |
| Spinning | Parked | 6.7 | 15.8 | +9.1 (+4.4 to +13.1) |
| Spinning | Whirling | 4.4 | 12.0 | +7.6 (+5.1 to +10.4) |
| Whirling | Parked | 4.6 | 13.9 | +9.2 (+5.8 to +12.6) |
| Whirling | Whirling | 3.5 | 13.1 | +9.6 (+6.8 to +12.6) |
| All | | 7.4 | 15.1 | +7.7 (+6.4 to +9.1) |

What to keep in mind:

- **The delay has to be the one it trained for.** At twice that, the model does worse than
  the team's auto-aim, which hardly minds. Measure the robot's delay before training for
  it. Commands that are ready early can be held back.
- **The model sometimes loses the opponent for good.** In 7 of the 128 engagements it fired
  fewer than 10 shots (the team's auto-aim: 1). In one it turned away from a parked opponent
  in plain sight, and then stood facing a wall.
- **The comparison favours the model.** It trained in this simulator, against opponents that
  move in these same ways, though not in these engagements. The team's auto-aim is given the
  simulated lens exactly and uses its detector weights for simulation, but nothing in it was
  tuned on this benchmark. Neither has met the noise, lens distortion and light of the real
  robot here.

## Watching training

To see training live, on this machine at <http://127.0.0.1:8797> and over the tailnet:

```bash
uv run python -m e2e_control.dashboard
```

```bash
tailscale serve --bg --https=8446 http://127.0.0.1:8797
```

The page is read only and serves nothing but the logs' numbers. `tailscale serve
--https=8446 off` stops sharing it.

## Changing the simulator

Simulator changes belong in the team repo, through a PR there. To use one here before
it merges, check out its branch inside `external/tr-autonomy`, push it, and commit the
new submodule pin in this repo. To move to the team's latest `main`:

```bash
git submodule update --remote external/tr-autonomy
```
