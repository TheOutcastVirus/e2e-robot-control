import os
import sys
from pathlib import Path

RUNS = Path(__file__).parents[2] / "runs"  # training logs and checkpoints; not in git

# Training renders off screen. MuJoCo picks its renderer when it is first
# imported, so this has to come before anything imports it.
if "MUJOCO_GL" not in os.environ:
    if "mujoco" in sys.modules:
        raise ImportError("import e2e_control before mujoco, or set MUJOCO_GL=egl")
    os.environ["MUJOCO_GL"] = "egl"
