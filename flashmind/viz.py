"""Pictures of what each model imagines: the real world vs every model's dream, same key presses."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .data import TEST_SEED0, make_world, to_tensor, to_uint8
from .gates import _start
from .sim import StickyPolicy

PLANS = {
    # right, down, left, up: a loop back to the start
    "2d": ([4] * 10 + [2] * 10 + [3] * 10 + [1] * 10, "right, down, left, up"),
    # walk ahead, turn round, walk back, turn round again: the start view must come back
    "3d": ([1] * 10 + [4] * 8 + [1] * 10 + [4] * 8 + [0] * 4, "forward, turn round, forward back, turn round"),
}
SCALE = 3
LABEL_W = 150


def _rollouts(models, seed, ctx, device, world_kind, res, PLAN):
    world = make_world(world_kind, seed, res)
    guided = any(getattr(m, "guided", False) for m in models)
    policy = StickyPolicy(np.random.default_rng(seed))
    frames, acts = [world.render()], []
    gbuf, cams = ([world.render_gbuffer()], [world.camera()]) if guided else (None, None)
    for _ in range(ctx - 1):
        acts.append(policy())
        frames.append(world.step(acts[-1]))
        if guided:
            gbuf.append(world.render_gbuffer())
            cams.append(world.camera())
    real = [world.step(a) for a in PLAN]
    ep = {"frames": np.stack(frames)[None], "actions": np.array([acts + list(PLAN)], np.int64),
          "seeds": np.array([seed]), "world": world_kind}
    if guided:
        from .data import intrinsics
        ep.update(gbuf=np.stack(gbuf)[None], cams=np.array([cams], np.float32), camera=intrinsics(world_kind))
    dreams = {}
    vae = next((m.vae for m in models if hasattr(m, "vae")), None)
    if vae is not None:                    # the sharpest any latent model can be: real frames through the VAE
        with torch.no_grad():
            x = to_tensor(np.stack(real), device)
            dreams["VAE reconstruction"] = list(to_uint8(vae.decode(vae.encode(x)[0]).clamp(-1, 1)))
    for m in models:
        _start(m, ep, ctx, device)
        dreams[m.name] = [to_uint8(m.step(torch.tensor([a], device=device)))[0] for a in PLAN]
    return real, dreams


def _error(real, frames) -> float:
    """Mean absolute pixel error against the real world over the whole plan, 0-255 scale."""
    return float(np.mean([np.abs(r.astype(np.float32) - f.astype(np.float32)).mean() for r, f in zip(real, frames)]))


def _row(label, frames, cols):
    scale = max(1, SCALE * 64 // frames[0].shape[0])
    tiles = [np.kron(frames[c], np.ones((scale, scale, 1), np.uint8)) for c in cols]
    gap = np.full((tiles[0].shape[0], 4, 3), 255, np.uint8)
    strip = np.concatenate(sum(([t, gap] for t in tiles), [])[:-1], 1)
    canvas = Image.new("RGB", (LABEL_W + strip.shape[1], strip.shape[0] + 4), "white")
    canvas.paste(Image.fromarray(strip), (LABEL_W, 0))
    ImageDraw.Draw(canvas).text((8, strip.shape[0] // 2 - 6), label, fill="black")
    return np.array(canvas)


def visualize(models, out_dir: Path, ctx: int, device, seeds=(TEST_SEED0, TEST_SEED0 + 1), world="2d", res=64):
    """Writes dreams.png (still grid) and dreams.gif (animation) to out_dir."""
    PLAN, plan_text = PLANS["2d" if world == "2d" else "3d"]
    models = [m for m in models if m.name != "copy-last"]
    cols = [0, 4, 9, 14, 19, 24, 29, 34, 39]
    blocks, gif_frames = [], []
    for seed in seeds:
        real, dreams = _rollouts(models, seed, ctx, device, world, res, PLAN)
        rows = [_row("real world", real, cols)] + [
            _row(f"{name}\nerror {_error(real, d):.1f}", d, cols) for name, d in dreams.items()]
        blocks.append(np.concatenate(rows, 0))
        if not gif_frames:
            for t in range(len(PLAN)):
                gs = max(1, SCALE * 2 * 64 // res)
                tiles = [np.kron(f[t], np.ones((gs, gs, 1), np.uint8)) for f in [real, *dreams.values()]]
                gap = np.full((tiles[0].shape[0], 6, 3), 255, np.uint8)
                frame = np.concatenate(sum(([x, gap] for x in tiles), [])[:-1], 1)
                header = Image.new("RGB", (frame.shape[1], 22), "white")
                d = ImageDraw.Draw(header)
                for i, name in enumerate(["real world", *dreams]):
                    d.text((i * (tiles[0].shape[1] + 6) + 4, 5), name, fill="black")
                gif_frames.append(Image.fromarray(np.concatenate([np.array(header), frame], 0)))
    title = Image.new("RGB", (blocks[0].shape[1], 30), "white")
    ImageDraw.Draw(title).text(
        (8, 9), f"Same key presses ({plan_text}): the real world vs what each model imagines. Columns = steps 1, 5, 10 ... 40. "
        "Error = mean absolute pixel difference from the real world over all 40 steps (lower is better).",
        fill="black")
    sep = np.full((12, blocks[0].shape[1], 3), 255, np.uint8)
    grid = np.concatenate([np.array(title)] + sum(([b, sep] for b in blocks), [])[:-1], 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_dir / "dreams.png")
    gif_frames[0].save(out_dir / "dreams.gif", save_all=True, append_images=gif_frames[1:], duration=120, loop=0)
    return out_dir / "dreams.png", out_dir / "dreams.gif"


def world_tour(out: Path, world: str = "3d", res: int = 128, seeds=None, steps: int = 90):
    """A walk through held-out worlds (no models involved): tour.gif and a still strip tour.png."""
    frames = []
    if seeds is None:   # web worlds: one walk per biome; the others: two walks
        seeds = range(TEST_SEED0, TEST_SEED0 + 8) if world.startswith("webgl") else (TEST_SEED0, TEST_SEED0 + 7)
        steps = 24 if world.startswith("webgl") else steps
    for seed in seeds:
        w = make_world(world, seed, res)
        policy = StickyPolicy(np.random.default_rng(seed), stick=0.9, retrace=0.0)
        frames.append(w.render())
        for _ in range(steps):
            frames.append(w.step(policy()))
    scale = max(1, 384 // res)
    big = [Image.fromarray(np.kron(f, np.ones((scale, scale, 1), np.uint8))) for f in frames]
    out.mkdir(parents=True, exist_ok=True)
    big[0].save(out / "tour.gif", save_all=True, append_images=big[1:], duration=90, loop=0)
    strip = np.concatenate([np.array(big[i]) for i in range(0, len(big), max(1, len(big) // 6))][:6], 1)
    Image.fromarray(strip).save(out / "tour.png")
    return out / "tour.gif", out / "tour.png"
