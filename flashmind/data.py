"""Record episodes (frames, actions, exact state), split by world seed. Works for the 2D, 3D and Godot worlds."""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .sim import RES, DinoWorld, StickyPolicy

TRAIN_SEED0, VAL_SEED0, TEST_SEED0 = 0, 1_000_000, 2_000_000
WORLDS = ("2d", "3d", "webgl", "godot")   # webgl ids carry a look and biomes: webgl:<look>:<biomes>


def make_world(kind: str, seed: int, res: int = RES):
    if kind == "2d":
        if res != RES:
            raise ValueError("the 2D world renders at 64x64 only")
        return DinoWorld(seed)
    if kind == "3d":
        from .sim3d import World3D
        return World3D(seed, res=res)
    if kind.startswith("webgl"):
        from .webworld import WebWorld, parse
        look, biomes = parse(kind)
        return WebWorld(seed, res=res, look=look, biomes=biomes)
    if kind == "godot":
        from .godot_env import GodotWorld
        return GodotWorld(seed, res=res)
    raise ValueError(f"unknown world {kind!r}, expected one of {WORLDS}")


def _pose(world):
    if hasattr(world, "pose"):
        return world.pose()
    return (world.state.x, world.state.y, world.state.facing)


def _episode(args):
    kind, seed, steps, res = args
    world = make_world(kind, seed, res)
    policy = StickyPolicy(np.random.default_rng(seed + 7_777_777))
    frames = np.zeros((steps + 1, res, res, 3), np.uint8)
    actions = np.zeros(steps, np.int64)
    states = np.zeros((steps + 1, 3), np.float32)       # x, y, facing (2d) or heading (3d)
    if hasattr(world, "render_many"):            # web worlds: play the episode, then draw every frame in one batch
        snaps = [world.snapshot()]
        states[0] = _pose(world)
        for t in range(steps):
            actions[t] = a = policy()
            world.move(a)
            snaps.append(world.snapshot())
            states[t + 1] = _pose(world)
        frames[:] = world.render_many(snaps)
        return frames, actions, states
    frames[0], states[0] = world.render(), _pose(world)
    for t in range(steps):
        a = policy()
        actions[t] = a
        frames[t + 1] = world.step(a)
        states[t + 1] = _pose(world)
    return frames, actions, states


def record(seeds, steps: int, world: str = "2d", res: int = RES, workers: int | None = None, progress: bool = True):
    seeds = list(seeds)
    if world.startswith("webgl"):
        from .webworld import choose_backend
        choose_backend()                         # once, in this process: every worker then uses the same renderer
    jobs = [(world, int(s), steps, res) for s in seeds]
    cpus = os.cpu_count() or 1
    workers = workers or min(len(seeds), cpus)
    every = max(1, len(jobs) // 20)
    t0 = time.time()

    def tick(i):
        if progress and len(jobs) >= 40 and (i + 1) % every == 0:
            el = time.time() - t0
            print(f"  recorded {i + 1}/{len(jobs)} {world} episodes  ({el / 60:.1f} min, "
                  f"eta {el / (i + 1) * (len(jobs) - i - 1) / 60:.1f} min)", flush=True)
    eps = []
    if workers > 1 and len(seeds) >= 8:
        ctx = mp.get_context("spawn") if world.startswith("webgl") else None   # each worker starts its own browser
        with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
            for i, e in enumerate(pool.map(_episode, jobs, chunksize=max(1, min(4, len(jobs) // (workers * 8))))):
                eps.append(e)
                tick(i)
    else:
        for i, j in enumerate(jobs):
            eps.append(_episode(j))
            tick(i)
    return {
        "frames": np.stack([e[0] for e in eps]),
        "actions": np.stack([e[1] for e in eps]),
        "states": np.stack([e[2] for e in eps]),
        "seeds": np.array(seeds),
        "world": world,
    }


def make_splits(out: Path, train: int, val: int, steps: int, world: str = "2d", res: int = RES,
                chunk: int = 100, fresh: bool = False) -> None:
    """Record the splits in chunks of worlds, each saved as it finishes, so a run that stops
    (a Colab disconnect) picks up at the last saved chunk. val is written before train: the CLI
    treats train.npz as the sign that the data stage is done."""
    out.mkdir(parents=True, exist_ok=True)
    parts = out / "parts"
    for name, seed0, n in (("val", VAL_SEED0, val), ("train", TRAIN_SEED0, train)):
        if (out / f"{name}.npz").exists() and not fresh:
            print(f"{name}: {out / f'{name}.npz'} exists", flush=True)
            continue
        parts.mkdir(exist_ok=True)
        files, t0, done = [], time.time(), 0
        for start in range(seed0, seed0 + n, chunk):
            f = parts / f"{name}_{start:08d}_{min(chunk, seed0 + n - start)}_{steps}.npz"
            files.append(f)
            end = min(start + chunk, seed0 + n)
            if f.exists() and not fresh:
                print(f"  {name}: worlds {start - seed0}-{end - seed0} already saved", flush=True)
                continue
            data = record(range(start, end), steps, world, res, progress=False)
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, **data)
            tmp.replace(f)                               # a chunk is either whole or absent
            done += end - start
            el = time.time() - t0
            print(f"  {name}: {end - seed0}/{n} worlds saved  ({el / 60:.1f} min, "
                  f"eta {el / done * (seed0 + n - end) / 60:.1f} min)", flush=True)
        if len(files) == 1:
            files[0].replace(out / f"{name}.npz")
        else:
            got = [load(f) for f in files]
            data = {k: np.concatenate([g[k] for g in got]) for k in ("frames", "actions", "states", "seeds")}
            data["world"] = got[0]["world"]
            np.savez(out / f"{name}.tmp.npz", **data)
            (out / f"{name}.tmp.npz").replace(out / f"{name}.npz")
            for f in files:
                f.unlink()
        with np.load(out / f"{name}.npz") as d:
            gb = d["frames"].nbytes / 1e9
        print(f"{name}: {n} {world} worlds x {steps} steps = {n * steps:,} transitions, {gb:.2f} GB", flush=True)
    if parts.exists() and not any(parts.iterdir()):
        parts.rmdir()


def load(path: Path) -> dict:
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
