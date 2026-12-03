"""DinoWorld: a tiny top-down simulator that serves as ground truth.

Every episode gets a fresh procedurally generated world, so models must learn how
worlds behave rather than memorise one map. The simulator exposes exact state
(position, facing, collected gems) so evaluation never has to trust a learned probe
for what *should* have happened.

World features chosen to stress the evaluation gates:
* water blocks movement (actions with no visible effect),
* tree canopies are drawn over Dino (occlusion),
* gems disappear when collected (persistent state change),
* the map wraps, so walking out and back revisits the same place.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

RES = 64          # view size in pixels
MAP = 256         # world size in pixels (toroidal)
STEP = 4          # pixels per move
ACTIONS = ("stay", "up", "down", "left", "right")
N_ACTIONS = len(ACTIONS)
MOVES = {0: (0, 0), 1: (0, -STEP), 2: (0, STEP), 3: (-STEP, 0), 4: (STEP, 0)}
OPPOSITE = {0: 0, 1: 2, 2: 1, 3: 4, 4: 3}

GRASS = np.array([88, 150, 60], np.uint8)
GRASS2 = np.array([70, 128, 48], np.uint8)
WATER = np.array([52, 120, 200], np.uint8)
SAND = np.array([214, 196, 140], np.uint8)
CANOPY = np.array([30, 80, 34], np.uint8)
CANOPY_HI = np.array([55, 105, 59], np.uint8)
GEM = np.array([250, 214, 40], np.uint8)
DINO = np.array([60, 190, 70], np.uint8)
BELLY = np.array([235, 225, 180], np.uint8)
DINO_BOX = 7      # half-size of the region around the view centre that Dino can occupy


def smooth_noise(rng: np.random.Generator, cells: int, size: int) -> np.ndarray:
    """Low-pass filtered noise in [0, 1] that tiles seamlessly."""
    f = np.fft.fftfreq(size)
    blur = np.exp(-(f[:, None] ** 2 + f[None, :] ** 2) * (size / cells) ** 2 * 8)
    n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * blur).real
    return (n - n.min()) / (n.max() - n.min())


def wrapped_dist2(xx, yy, cx, cy):
    dx = (xx - cx + MAP // 2) % MAP - MAP // 2
    dy = (yy - cy + MAP // 2) % MAP - MAP // 2
    return dx * dx + dy * dy


@dataclass
class State:
    x: int
    y: int
    facing: int


class DinoWorld:
    def __init__(self, seed: int, n_trees: int = 40, n_gems: int = 30):
        rng = np.random.default_rng(seed)
        self.seed = seed
        h = smooth_noise(rng, 8, MAP)
        t = smooth_noise(rng, 32, MAP)
        ground = np.where(t[..., None] > 0.5, GRASS, GRASS2).astype(np.uint8)
        self.water = h < np.quantile(h, 0.22)
        sand = (h < np.quantile(h, 0.28)) & ~self.water
        ground[sand] = SAND
        ground[self.water] = WATER
        self.ground = ground

        yy, xx = np.mgrid[0:MAP, 0:MAP]
        self.canopy = np.zeros((MAP, MAP), bool)
        canopy_hi = np.zeros((MAP, MAP), bool)
        for _ in range(n_trees):
            cx, cy = rng.integers(0, MAP, 2)
            if self.water[cy, cx] or sand[cy, cx]:
                continue
            r = int(rng.integers(5, 9))
            d = wrapped_dist2(xx, yy, cx, cy)
            self.canopy |= d < r * r
            canopy_hi |= (d < (r - 2) ** 2) & (((xx + yy) % 3) == 0)
        self.canopy_rgb = np.where(canopy_hi[..., None], CANOPY_HI, CANOPY)

        self.gems: list[tuple[int, int]] = []
        while len(self.gems) < n_gems:
            gx, gy = (int(v) for v in rng.integers(0, MAP, 2))
            if not self.water[gy, gx] and not self.canopy[gy, gx]:
                self.gems.append((gx, gy))
        self.collected = np.zeros(n_gems, bool)

        while True:
            x, y = (int(v) for v in rng.integers(0, MAP, 2))
            if not self.water[y, x]:
                break
        self.state = State(x, y, 2)
        self._collect()

    # --- dynamics -------------------------------------------------------
    def clone(self) -> "DinoWorld":
        twin = copy.copy(self)
        twin.state = State(self.state.x, self.state.y, self.state.facing)
        twin.collected = self.collected.copy()
        return twin

    def _collect(self) -> None:
        for i, (gx, gy) in enumerate(self.gems):
            if not self.collected[i] and wrapped_dist2(gx, gy, self.state.x, self.state.y) <= 9:
                self.collected[i] = True

    def step(self, action: int) -> np.ndarray:
        dx, dy = MOVES[int(action)]
        s = self.state
        if action:
            s.facing = int(action)
        nx, ny = (s.x + dx) % MAP, (s.y + dy) % MAP
        if not self.water[ny, nx]:
            s.x, s.y = nx, ny
        self._collect()
        return self.render()

    # --- rendering ------------------------------------------------------
    def composite(self) -> np.ndarray:
        """Full world image (ground, gems, canopy) without Dino, for the current gem state."""
        img = self.ground.copy()
        for i, (gx, gy) in enumerate(self.gems):
            if not self.collected[i]:
                ys = np.arange(gy - 1, gy + 2) % MAP
                xs = np.arange(gx - 1, gx + 2) % MAP
                img[np.ix_(ys, xs)] = GEM
        img[self.canopy] = self.canopy_rgb[self.canopy]
        return img

    def view(self, img: np.ndarray, x: int, y: int) -> np.ndarray:
        ys = (np.arange(RES) + y - RES // 2) % MAP
        xs = (np.arange(RES) + x - RES // 2) % MAP
        return img[np.ix_(ys, xs)]

    def render(self) -> np.ndarray:
        s = self.state
        ground = self.ground.copy()
        for i, (gx, gy) in enumerate(self.gems):
            if not self.collected[i]:
                ys = np.arange(gy - 1, gy + 2) % MAP
                xs = np.arange(gx - 1, gx + 2) % MAP
                ground[np.ix_(ys, xs)] = GEM
        frame = self.view(ground, s.x, s.y).copy()
        draw_dino(frame, s.facing)
        canopy = self.view(self.canopy, s.x, s.y)
        frame[canopy] = self.view(self.canopy_rgb, s.x, s.y)[canopy]   # occlusion
        return frame


def draw_dino(frame: np.ndarray, facing: int) -> np.ndarray:
    c = RES // 2
    frame[c - 4:c + 4, c - 3:c + 4] = DINO
    frame[c - 1:c + 3, c - 1:c + 2] = BELLY
    dx = {3: -1, 4: 1}.get(facing, 0)
    dy = {1: -1, 2: 1}.get(facing, 0)
    hx, hy = c + 3 * dx, c - 6 + 2 * dy
    frame[hy:hy + 4, hx - 2:hx + 3] = DINO
    frame[hy + 1, hx - 1] = 0
    frame[hy + 1, hx + 1] = 0
    return frame


class StickyPolicy:
    """Random player that keeps walking one way, and sometimes retraces its steps.

    Retracing puts revisits into the training data, so memory is learnable at all.
    """

    def __init__(self, rng: np.random.Generator, stick: float = 0.8, retrace: float = 0.03):
        self.rng, self.stick, self.retrace = rng, stick, retrace
        self.action = int(rng.integers(0, N_ACTIONS))
        self.history: list[int] = []
        self.queue: list[int] = []

    def __call__(self) -> int:
        if self.queue:
            a = self.queue.pop(0)
        elif self.history and self.rng.random() < self.retrace:
            k = int(self.rng.integers(4, 17))
            self.queue = [OPPOSITE[a] for a in reversed(self.history[-k:])]
            a = self.queue.pop(0)
        else:
            if self.rng.random() > self.stick:
                self.action = int(self.rng.integers(0, N_ACTIONS))
            a = self.action
        self.history.append(a)
        return a
