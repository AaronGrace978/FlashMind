"""Record DinoWorld episodes: frames, actions and exact state, split by world seed."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .sim import RES, DinoWorld, StickyPolicy

TRAIN_SEED0, VAL_SEED0, TEST_SEED0 = 0, 1_000_000, 2_000_000


def record(seeds, steps: int):
    seeds = list(seeds)
    n = len(seeds)
    frames = np.zeros((n, steps + 1, RES, RES, 3), np.uint8)
    actions = np.zeros((n, steps), np.int64)
    states = np.zeros((n, steps + 1, 3), np.int32)   # x, y, facing
    for e, seed in enumerate(seeds):
        world = DinoWorld(seed)
        policy = StickyPolicy(np.random.default_rng(seed + 7_777_777))
        frames[e, 0] = world.render()
        states[e, 0] = (world.state.x, world.state.y, world.state.facing)
        for t in range(steps):
            a = policy()
            actions[e, t] = a
            frames[e, t + 1] = world.step(a)
            states[e, t + 1] = (world.state.x, world.state.y, world.state.facing)
    return {"frames": frames, "actions": actions, "states": states, "seeds": np.array(seeds)}


def make_splits(out: Path, train: int, val: int, steps: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, seed0, n in (("train", TRAIN_SEED0, train), ("val", VAL_SEED0, val)):
        data = record(range(seed0, seed0 + n), steps)
        np.savez(out / f"{name}.npz", **data)
        print(f"{name}: {n} worlds x {steps} steps = {n * steps:,} transitions, {data['frames'].nbytes / 1e9:.2f} GB")


def load(path: Path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def to_tensor(frames: np.ndarray, device):
    """uint8 (..., H, W, 3) -> float (..., 3, H, W) in [-1, 1]."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(frames)).to(device)
    t = t.movedim(-1, -3).float()
    return t / 127.5 - 1


def to_uint8(x) -> np.ndarray:
    """float (..., 3, H, W) in [-1, 1] -> uint8 (..., H, W, 3)."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().movedim(-3, -1).cpu().numpy()
