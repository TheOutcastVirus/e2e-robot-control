"""Smoke test: a short IN26 match through the 85 degree camera."""

import math

import numpy as np
import pytest

from e2e_control.sim import make_match, match_config
from tr_simulation_mujoco.camera import Renderers

SECONDS = 6


@pytest.fixture(scope="module")
def played():
    cfg = match_config(cv_exposure=0.5)
    sim, match = make_match(cfg)
    start = sim.data.xpos[match.bodies].copy()
    renderers = Renderers(sim, cfg)
    frames = []
    try:
        for step in range(SECONDS * cfg.control_freq):
            sim.step(match.commands(None))
            match.update()
            if step % cfg.control_freq == 0:
                frames.append(renderers.capture("front").copy())
        yield cfg, sim, match, start, frames
    finally:
        renderers.close()


def test_the_camera_is_the_real_85_degree_lens(played):
    cfg, sim, *_ = played
    fov = 2 * math.degrees(math.atan(cfg.cv_resolution_x / 2 / sim.camera_matrix[0, 0]))
    assert fov == pytest.approx(85, abs=0.5)


def test_the_player_is_an_in26_that_drives_and_shoots(played):
    cfg, sim, match, start, _ = played
    assert cfg.game_models[0] == "in26" and match.kinds[0] == "infantry"
    assert match.phase == 4 and match.time == pytest.approx(SECONDS, abs=0.1)
    moved = np.linalg.norm(sim.data.xpos[match.bodies] - start, axis=1)
    assert moved[0] > 0.2
    assert match.ammo[0] < match.launchers[0].ammo


def test_the_camera_sees_the_match(played):
    cfg, *_, frames = played
    assert len(frames) == SECONDS
    assert all(f.shape == (cfg.cv_resolution_y, cfg.cv_resolution_x, 3) and f.std() > 5 for f in frames)
    assert np.abs(frames[0].astype(int) - frames[-1]).mean() > 1
