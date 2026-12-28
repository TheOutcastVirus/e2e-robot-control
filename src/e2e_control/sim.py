"""The team's MuJoCo match, set up for the IN26 and its 85 degree camera. No ROS."""

from pathlib import Path

import tr_simulation_mujoco
from tr_simulation_mujoco.config import Config
from tr_simulation_mujoco.game import Match
from tr_simulation_mujoco.physics import Simulation

ARENA = Path(tr_simulation_mujoco.__file__).parents[1] / "models" / "arena.xml"

# The real camera at full resolution, from the team repo's
# fix/sim-wide-angle-intrinsics branch (camera_hardware.yaml). The simulator
# renders a pinhole, so the real lens's distortion (k1 = -0.278) is not modelled.
CAMERA_SIZE = 1920, 1200
CAMERA_FX, CAMERA_FY = 1044.958858588863, 1044.3704185690744
CAMERA_CX, CAMERA_CY = 951.4304341399063, 563.1893925966895


def match_config(width=480, height=300, **overrides):
    """A headless match with the player on an IN26, seen through the real lens
    at any resolution. `overrides` are any of the simulator's Config fields."""
    sx, sy = width / CAMERA_SIZE[0], height / CAMERA_SIZE[1]
    return Config(**{
        "human_gui": False,
        "game_mode": True,
        "player_controller": "bot",
        "ego_model": "in26",
        "countdown_seconds": 0,
        "cv_resolution_x": width,
        "cv_resolution_y": height,
        "cv_fx": CAMERA_FX * sx,
        "cv_fy": CAMERA_FY * sy,
        "cv_cx": CAMERA_CX * sx,
        "cv_cy": CAMERA_CY * sy,
        **overrides,
    })


def make_match(cfg):
    """The simulation and the match played in it. Robot 0 is the player."""
    sim = Simulation(cfg, ARENA)
    return sim, Match(sim, cfg)
