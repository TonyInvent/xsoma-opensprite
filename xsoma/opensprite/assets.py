"""Load the pinned OpenSprite asset and controls from an existing MacMimic checkout."""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("MACMIMIC_ROOT", "~/mac_mimic")).expanduser().resolve()
if not (ROOT / "src/supermimic_mlx/robots/opensprite.py").is_file():
    raise FileNotFoundError("Set MACMIMIC_ROOT to the MacMimic checkout with OpenSprite assets")
os.environ["MACMIMIC_ROBOT"] = "opensprite"
sys.path[:0] = [str(ROOT / p) for p in ("src", "runtime/src", "tools")]

from supermimic_mlx import scene
from supermimic_mlx.robots import opensprite as robot

if scene.robot is not robot:
    raise RuntimeError("Start a new process to select OpenSprite before importing MacMimic")

J = len(robot.JOINT_NAMES)
Q0 = robot.default_joint_pos()
DT = scene.CONTROL_DT
DEFAULT_Q = Q0
ACTION_SCALE = float(robot.action_scales()[0])
if (J != 31 or DT != .02 or robot.DECIMATION != 10 or ACTION_SCALE != .25
        or not np.all(robot.action_scales() == ACTION_SCALE)):
    raise ValueError("OpenSprite v5 requires 31 joints, 0.25 action scale and 500/50 Hz control")
CMD_LIMIT = (.9, .55, 1.5)
POSE_W = np.asarray([0.15, 1., 2., 0.12, 0.6, 1.] * 2 + [16.] * 2 + [12.] * 14 + [15.] * 3, np.float32)
FRAME = 3 * J + 6
HISTORY = 10
ACTOR_DIM = FRAME * HISTORY + 3
# The controller supplies joint offsets, joint rates, raw actions, gyro and gravity.
FRAME_SCALE = np.array([1.] * J + [.05] * J + [.4] * J + [.25] * 3 + [1.] * 3, np.float32)
CMD_SCALE = np.array([1., 1., .5], np.float32)
OBS_SCALE = np.r_[np.tile(FRAME_SCALE, HISTORY), CMD_SCALE]


def actor_input(history, command, scale, xp):
    """Flatten all frames oldest first, then append the current command."""
    frames = history.reshape(history.shape[0], HISTORY * FRAME)
    return xp.concatenate((frames, command), axis=-1) * scale
