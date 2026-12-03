"""Where does a generated frame say Dino is?

The simulator knows the world, so we can answer exactly: slide the true world image
around the true position and find the offset that best matches the generated frame
(ignoring the centre, where Dino himself is drawn). If a model moved the world the
right way, the best match sits on the true position.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .sim import DINO_BOX, MAP, RES

_MASK = np.ones((RES, RES), np.float32)
_MASK[RES // 2 - DINO_BOX - 2:RES // 2 + DINO_BOX, RES // 2 - DINO_BOX:RES // 2 + DINO_BOX] = 0


def estimate_position(frame: np.ndarray, composite: np.ndarray, x0: int, y0: int, radius: int):
    """Return ((x, y), residual) of the best-matching view within `radius` px of (x0, y0)."""
    size = RES + 2 * radius
    ys = (np.arange(size) + y0 - RES // 2 - radius) % MAP
    xs = (np.arange(size) + x0 - RES // 2 - radius) % MAP
    region = composite[np.ix_(ys, xs)].astype(np.float32) / 255.0
    g = frame.astype(np.float32) / 255.0
    best, best_err = (0, 0), np.inf
    windows = sliding_window_view(region, (RES, RES), axis=(0, 1))   # (2r+1, 2r+1, 3, RES, RES)
    gm = np.moveaxis(g, -1, 0) * _MASK
    norm = _MASK.sum() * 3
    for i in range(2 * radius + 1):
        row = windows[i]                                               # (2r+1, 3, RES, RES)
        err = (((row - gm) * _MASK) ** 2).sum(axis=(1, 2, 3)) / norm
        j = int(err.argmin())
        if err[j] < best_err:
            best_err, best = float(err[j]), (j - radius, i - radius)
    return ((x0 + best[0]) % MAP, (y0 + best[1]) % MAP), best_err


def wrapped_distance(a, b) -> float:
    dx = (a[0] - b[0] + MAP // 2) % MAP - MAP // 2
    dy = (a[1] - b[1] + MAP // 2) % MAP - MAP // 2
    return float(np.hypot(dx, dy))
