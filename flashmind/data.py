"""Record episodes (frames, actions, exact state), split by world seed. Works for the 2D and 3D worlds."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import policies
from .sim import RES, DinoWorld

TRAIN_SEED0, VAL_SEED0, TEST_SEED0 = 0, 1_000_000, 2_000_000
WORLDS = ("2d", "3d")


def make_world(kind: str, seed: int, res: int = RES):
    if kind == "2d":
        if res != RES:
            raise ValueError("the 2D world renders at 64x64 only")
        return DinoWorld(seed)
    if kind == "3d":
        from .sim3d import World3D
        return World3D(seed, res=res)
    raise ValueError(f"unknown world {kind!r}, expected one of {WORLDS}")


def _pose(world):
    if hasattr(world, "pose"):
        return world.pose()
    return (world.state.x, world.state.y, world.state.facing)


def _episode(args):
    kind, seed, steps, res, policy_name = args
    world = make_world(kind, seed, res)
    policy = policies.make(policy_name, seed, kind)
    frames = np.zeros((steps + 1, res, res, 3), np.uint8)
    actions = np.zeros(steps, np.int64)
    states = np.zeros((steps + 1, 3), np.float32)       # x, y, facing (2d) or heading (3d)
    frames[0], states[0] = world.render(), _pose(world)
    for t in range(steps):
        a = policy()
        actions[t] = a
        frames[t + 1] = world.step(a)
        states[t + 1] = _pose(world)
        policy.observe(a, not np.array_equal(states[t + 1], states[t]))
    return frames, actions, states, policies.policy_id(policy.name)


def record(seeds, steps: int, world: str = "2d", res: int = RES, workers: int | None = None,
           policy: str = "sticky"):
    """Record one episode per seed. `policy` picks the player (see flashmind.policies)."""
    seeds = list(seeds)
    jobs = [(world, int(s), steps, res, policy) for s in seeds]
    workers = workers or min(len(seeds), os.cpu_count() or 1)
    if workers > 1 and len(seeds) >= 8:
        with ProcessPoolExecutor(workers) as pool:
            eps = list(pool.map(_episode, jobs, chunksize=max(1, len(jobs) // (workers * 8))))
    else:
        eps = [_episode(j) for j in jobs]
    return {
        "frames": np.stack([e[0] for e in eps]),
        "actions": np.stack([e[1] for e in eps]),
        "states": np.stack([e[2] for e in eps]),
        "seeds": np.array(seeds),
        "policy": np.array([e[3] for e in eps], np.int8),
    }


def make_splits(out: Path, train: int, val: int, steps: int, world: str = "2d", res: int = RES,
                policy: str = "sticky") -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, seed0, n in (("train", TRAIN_SEED0, train), ("val", VAL_SEED0, val)):
        data = record(range(seed0, seed0 + n), steps, world, res, policy=policy)
        np.savez(out / f"{name}.npz", **data)
        print(f"{name}: {n} {world} worlds x {steps} steps = {n * steps:,} transitions, "
              f"{data['frames'].nbytes / 1e9:.2f} GB", flush=True)


def load(path: Path) -> dict:
    """A split as one dict: `data/<world>/train.npz`, or a sharded dataset (flashmind.dataset)."""
    path = Path(path)
    if not path.exists() and (path.parent / "manifest.json").exists():
        from .dataset import load_split
        return load_split(path.parent, path.stem)
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def to_tensor(frames, device):
    """uint8 (..., H, W, 3) numpy array or tensor -> float (..., 3, H, W) in [-1, 1]."""
    import torch
    t = frames if isinstance(frames, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(frames))
    t = t.to(device, non_blocking=True)
    t = t.movedim(-1, -3).float()
    return t / 127.5 - 1


def to_uint8(x) -> np.ndarray:
    """float (..., 3, H, W) in [-1, 1] -> uint8 (..., H, W, 3)."""
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().movedim(-3, -1).cpu().numpy()
