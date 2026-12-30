"""Per-foot event detection on the 500 Hz normal-force trace."""

import numpy as np


def touchdowns(load):
    """Indices of loads above 2 N following at least 30 ms below threshold.

    Time is the last dimension. Do not count the initial reset contact.
    """
    rows = load.reshape(-1, load.shape[-1])
    foot, step = np.nonzero(rows > 2.)
    gap = np.diff(step, prepend=-1)
    first = np.diff(foot, prepend=-1) != 0
    gap[first] = step[first] + 1
    valid = gap > 15
    return (*np.unravel_index(foot[valid], load.shape[:-1]), step[valid])
