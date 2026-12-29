"""Films matches a player plays: the field from above, and what is in front of
its turret, in ordinary light rather than the camera's short exposure. A camera
model's also shows what it sees.

    python -m e2e_control.watch CHECKPOINT match.mp4 [--opponent bot | --against CHECKPOINT] [--matches 1]

Needs ffmpeg.
"""

import argparse
import subprocess

import cv2
import mujoco
import numpy as np
import torch

from . import student, teacher
from .duel import ACTION_HZ, OPPONENTS, DuelEnv
from .teacher import inputs

HEIGHT = 540
ABOVE, FRONT = (420, HEIGHT), (864, HEIGHT)
INSET = 288, 180
BALL = .03  # drawn larger than it is, m


class Film:
    def __init__(self, env, path):
        self.env, room = env, env.sim.model.vis.global_  # the simulator leaves only as much as its camera needs
        room.offwidth, room.offheight = max(room.offwidth, FRONT[0]), max(room.offheight, HEIGHT)
        self.above, self.front = (mujoco.Renderer(env.sim.model, h, w, max_geom=20000) for w, h in (ABOVE, FRONT))
        size = f"{ABOVE[0] + FRONT[0]}x{HEIGHT}"
        self.out = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r",
             str(ACTION_HZ), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "23", str(path)], stdin=subprocess.PIPE)

    def add(self, title, name, image=None):
        """title: which match. name: who plays it. image: what the player sees, if it does."""
        match = self.env.match
        above, front = (self._draw(self.above, "overhead"), self._draw(self.front, "front"))
        lines = [title, f"{match.time:4.1f} s", f"{name} {match.hp[0]} HP", f"{match.opponent} {match.hp[1]} HP"]
        for k, line in enumerate(lines):
            place = 12, 28 + 26 * k
            cv2.putText(front, line, place, cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(front, line, place, cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
        if image is not None:
            seen = cv2.copyMakeBorder(cv2.resize(image, INSET, interpolation=cv2.INTER_AREA), 2, 2, 2, 2,
                                      cv2.BORDER_CONSTANT, value=(255, 255, 255))
            front[-len(seen):, -seen.shape[1]:] = seen
        self.out.stdin.write(np.hstack([above, front]).tobytes())

    def _draw(self, renderer, camera):
        balls = self.env.match.balls
        renderer.update_scene(self.env.sim.data, camera=camera)
        scene = renderer.scene
        for ball in balls.live:
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, BALL),
                                balls._position[ball], np.eye(3).ravel(), np.array([.3, 1, .3, 1], np.float32))
            scene.ngeom += 1
        return renderer.render().copy()

    def close(self):
        self.out.stdin.close()
        if self.out.wait():
            raise RuntimeError("ffmpeg could not write the film")
        self.above.close()
        self.front.close()


def acting(player):
    """A player as a function from one observation, in numpy, to an action. For one match."""
    decide = student.playing(player) if sees(player) else lambda obs: player(inputs(obs))

    @torch.no_grad()
    def act(obs):
        return decide({name: torch.as_tensor(value)[None] for name, value in obs.items()})[0].numpy()
    return act


def sees(player):
    return isinstance(player, student.Student)


def load(path):
    """A teacher or a camera model, whichever the checkpoint holds."""
    kind = student if "student" in torch.load(path, map_location="cpu", weights_only=True) else teacher
    return kind.load(path, "cpu")[0]


def film(player, path, opponent="bot", matches=1, seed=0, seconds=60):
    """player: a teacher or a camera model. opponent: a teacher, or one of OPPONENTS."""
    if sees(opponent):
        raise ValueError("only the player has a camera, so a camera model cannot be the opponent")
    opponent = acting(opponent) if callable(opponent) else opponent
    env = DuelEnv(opponent, image_size=student.SIZE if sees(player) else None, privileged=True, seconds=seconds)
    out, results = Film(env, path), []
    for match in range(matches):
        obs, info = env.reset(seed=seed + match)
        act, over = acting(player), False
        while not over:
            obs, _, over, _, info = env.step(act(obs))
            out.add(f"match {match + 1} of {matches}", "camera model" if sees(player) else "teacher", obs.get("image"))
        results.append(info)
    out.close()
    env.close()
    return results


def main():
    parser = argparse.ArgumentParser(prog="python -m e2e_control.watch")
    parser.add_argument("checkpoint")
    parser.add_argument("film")
    parser.add_argument("--opponent", choices=OPPONENTS[:-1], default="bot")
    parser.add_argument("--against", help="a teacher's checkpoint, to play instead")
    parser.add_argument("--matches", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    opponent = load(args.against) if args.against else args.opponent
    for info in film(load(args.checkpoint), args.film, opponent, args.matches, args.seed):
        print("won" if info["won"] else "did not win",
              f"in {info['seconds']:.0f} s, HP {info['hp']} to {info['enemy_hp']}")


if __name__ == "__main__":
    main()
