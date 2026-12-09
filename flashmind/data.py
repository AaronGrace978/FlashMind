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
    kind, seed, steps, res = args[:4]
    gbuffer = len(args) > 4 and args[4]
    world = make_world(kind, seed, res)
    if gbuffer and not hasattr(world, "render_gbuffer"):
        raise ValueError(f"the {kind} world has no G-buffer yet: 3D guidance needs --world 3d or webgl")
    policy = StickyPolicy(np.random.default_rng(seed + 7_777_777))
    frames = np.zeros((steps + 1, res, res, 3), np.uint8)
    actions = np.zeros(steps, np.int64)
    states = np.zeros((steps + 1, 3), np.float32)       # x, y, facing (2d) or heading (3d)
    gbuf = np.zeros((steps + 1, res, res, 7), np.uint8) if gbuffer else None   # 3D guidance, see guidance.py
    cams = np.zeros((steps + 1, 4), np.float32) if gbuffer else None
    if hasattr(world, "render_many"):            # web worlds: play the episode, then draw every frame in one batch
        snaps = [world.snapshot()]
        states[0] = _pose(world)
        for t in range(steps):
            actions[t] = a = policy()
            world.move(a)
            snaps.append(world.snapshot())
            states[t + 1] = _pose(world)
        frames[:] = world.render_many(snaps)
        if gbuffer:
            gbuf[:] = world.gbuffer_many(snaps)
            cams[:] = [world.camera(s[:3]) for s in snaps]
        return frames, actions, states, gbuf, cams
    frames[0], states[0] = world.render(), _pose(world)
    if gbuffer:
        gbuf[0], cams[0] = world.render_gbuffer(), world.camera()
    for t in range(steps):
        a = policy()
        actions[t] = a
        frames[t + 1] = world.step(a)
        states[t + 1] = _pose(world)
        if gbuffer:
            gbuf[t + 1], cams[t + 1] = world.render_gbuffer(), world.camera()
    return frames, actions, states, gbuf, cams


def intrinsics(world: str) -> np.ndarray:
    """The camera of a world kind, for reprojection: [f/res, cx/res, cy/res, pitch, step, map]."""
    if world == "3d":
        from .sim3d import World3D
        return World3D.intrinsics()
    if world.startswith("webgl"):
        from .webworld import WebWorld
        return WebWorld.intrinsics()
    raise ValueError(f"the {world} world has no G-buffer yet: 3D guidance needs --world 3d or webgl")


def record(seeds, steps: int, world: str = "2d", res: int = RES, workers: int | None = None, progress: bool = True,
           gbuffer: bool = False):
    """gbuffer=True also records the 3D guidance for every frame: gbuf (E, T+1, H, W, 7), cams (E, T+1, 4)."""
    seeds = list(seeds)
    if world.startswith("webgl"):
        from .webworld import choose_backend
        choose_backend()                         # once, in this process: every worker then uses the same renderer
    jobs = [(world, int(s), steps, res, gbuffer) for s in seeds]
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
    out = {
        "frames": np.stack([e[0] for e in eps]),
        "actions": np.stack([e[1] for e in eps]),
        "states": np.stack([e[2] for e in eps]),
        "seeds": np.array(seeds),
        "world": world,
    }
    if gbuffer:
        out["gbuf"] = np.stack([e[3] for e in eps])
        out["cams"] = np.stack([e[4] for e in eps])
        out["camera"] = intrinsics(world)
    return out


# ---- blank-frame guard -------------------------------------------------------------------------
# Renderer worlds (webgl, godot) are drawn by a GPU driver that can fail silently and hand back
# black or flat frames. Training on those wastes hours and scores every model the same, so every
# recorded batch is checked before it is saved or used.
BLANK_STD = 1.0        # a frame whose pixels vary less than this (0-255 scale) is blank
BLANK_LIMIT = 0.05     # more than this share of blank frames means the renderer failed


class BlankFramesError(RuntimeError):
    pass


def blank_share(frames: np.ndarray) -> float:
    f = np.asarray(frames).reshape(-1, *np.shape(frames)[-3:])
    if len(f) == 0:
        return 0.0
    step = max(1, len(f) // 4096)                      # a sample is enough, and keeps big splits fast
    std = f[::step].reshape(len(f[::step]), -1).astype(np.float32).std(axis=1)
    return float((std < BLANK_STD).mean())


def check_frames(frames: np.ndarray, where: str, fix: str = "") -> None:
    share = blank_share(frames)
    if share > BLANK_LIMIT:
        raise BlankFramesError(
            f"{where}: {share:.0%} of the frames are blank (black or one flat colour), so the renderer "
            f"failed and these frames are useless for training.{(' ' + fix) if fix else ''}")


def _renderer_world(world: str) -> bool:
    return world.startswith("webgl") or world == "godot"


def record_checked(seeds, steps: int, world: str = "2d", res: int = RES, where: str = "recording", **kw):
    """record(), then check the frames. A webgl world whose GPU drew blank frames is recorded
    again on the CPU (SwiftShader), which is slower but reliable; the rest of the run stays on the CPU."""
    data = record(seeds, steps, world, res, **kw)
    if not _renderer_world(world):
        return data
    try:
        check_frames(data["frames"], where)
        return data
    except BlankFramesError as e:
        if not world.startswith("webgl") or os.environ.get("FLASHMIND_GL_ROUTE") == "cpu":
            raise
        print(f"  WARNING: {e}\n  The GPU route ({os.environ.get('FLASHMIND_GL_ROUTE')}) is drawing blank frames: "
              "switching to the CPU for the rest of this run and redrawing.", flush=True)
        from . import webworld
        webworld._close()
        webworld._rules.cache_clear()
        os.environ["FLASHMIND_GL_ROUTE"] = "cpu"
        data = record(seeds, steps, world, res, **kw)
        check_frames(data["frames"], where, "Even the CPU renderer drew blank frames: check that "
                     "web/world.html loads (python -m flashmind.webworld).")
        return data


STALE = ("Delete this data folder (and the matching runs folder, whose models were trained on it) "
         "in Google Drive, then Run all again.")


def make_splits(out: Path, train: int, val: int, steps: int, world: str = "2d", res: int = RES,
                chunk: int = 100, fresh: bool = False, gbuffer: bool = False) -> None:
    """Record the splits in chunks of worlds, each saved as it finishes, so a run that stops
    (a Colab disconnect) picks up at the last saved chunk. val is written before train: the CLI
    treats train.npz as the sign that the data stage is done."""
    out.mkdir(parents=True, exist_ok=True)
    parts = out / "parts"
    for name, seed0, n in (("val", VAL_SEED0, val), ("train", TRAIN_SEED0, train)):
        if (out / f"{name}.npz").exists() and not fresh:
            if gbuffer:
                with np.load(out / f"{name}.npz") as d:
                    if "gbuf" not in d.files:
                        raise ValueError(f"{out / f'{name}.npz'} was recorded without G-buffers: use another --data "
                                         "folder for --guided runs, or --fresh to record it again")
            if _renderer_world(world):
                with np.load(out / f"{name}.npz") as d:
                    check_frames(d["frames"], f"existing {out / f'{name}.npz'}", STALE)
            print(f"{name}: {out / f'{name}.npz'} exists (checked: not blank)" if _renderer_world(world)
                  else f"{name}: {out / f'{name}.npz'} exists", flush=True)
            continue
        parts.mkdir(exist_ok=True)
        files, t0, done = [], time.time(), 0
        for start in range(seed0, seed0 + n, chunk):
            f = parts / f"{name}_{start:08d}_{min(chunk, seed0 + n - start)}_{steps}{'_g' if gbuffer else ''}.npz"
            files.append(f)
            end = min(start + chunk, seed0 + n)
            if f.exists() and not fresh:
                if _renderer_world(world):
                    check_frames(load(f)["frames"], f"saved chunk {f}", STALE)
                print(f"  {name}: worlds {start - seed0}-{end - seed0} already saved", flush=True)
                continue
            data = record_checked(range(start, end), steps, world, res, where=f"{name} worlds {start - seed0}-{end - seed0}",
                                  progress=False, gbuffer=gbuffer)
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
            keys = ("frames", "actions", "states", "seeds") + (("gbuf", "cams") if gbuffer else ())
            data = {k: np.concatenate([g[k] for g in got]) for k in keys}
            data["world"] = got[0]["world"]
            if gbuffer:
                data["camera"] = got[0]["camera"]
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
