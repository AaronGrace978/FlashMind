"""Pictures of what each model imagines: the real world vs every model's dream, same key presses."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .data import TEST_SEED0, to_tensor, to_uint8
from .sim import DinoWorld, StickyPolicy

PLAN = [4] * 10 + [2] * 10 + [3] * 10 + [1] * 10     # right, down, left, up: a loop back to the start
SCALE = 3
LABEL_W = 150


def _rollouts(models, seed, ctx, device):
    world = DinoWorld(seed)
    policy = StickyPolicy(np.random.default_rng(seed))
    frames, acts = [world.render()], []
    for _ in range(ctx - 1):
        acts.append(policy())
        frames.append(world.step(acts[-1]))
    real = [world.step(a) for a in PLAN]
    ctx_frames = to_tensor(np.stack(frames)[None], device)
    ctx_actions = torch.tensor([acts], device=device)
    dreams = {}
    for m in models:
        m.start(ctx_frames, ctx_actions)
        dreams[m.name] = [to_uint8(m.step(torch.tensor([a], device=device)))[0] for a in PLAN]
    return real, dreams


def _row(label, frames, cols):
    tiles = [np.kron(frames[c], np.ones((SCALE, SCALE, 1), np.uint8)) for c in cols]
    gap = np.full((tiles[0].shape[0], 4, 3), 255, np.uint8)
    strip = np.concatenate(sum(([t, gap] for t in tiles), [])[:-1], 1)
    canvas = Image.new("RGB", (LABEL_W + strip.shape[1], strip.shape[0] + 4), "white")
    canvas.paste(Image.fromarray(strip), (LABEL_W, 0))
    ImageDraw.Draw(canvas).text((8, strip.shape[0] // 2 - 6), label, fill="black")
    return np.array(canvas)


def visualize(models, out_dir: Path, ctx: int, device, seeds=(TEST_SEED0, TEST_SEED0 + 1)):
    """Writes dreams.png (still grid) and dreams.gif (animation) to out_dir."""
    models = [m for m in models if m.name != "copy-last"]
    cols = [0, 4, 9, 14, 19, 24, 29, 34, 39]
    blocks, gif_frames = [], []
    for seed in seeds:
        real, dreams = _rollouts(models, seed, ctx, device)
        rows = [_row("real world", real, cols)] + [_row(name, d, cols) for name, d in dreams.items()]
        blocks.append(np.concatenate(rows, 0))
        if not gif_frames:
            for t in range(len(PLAN)):
                tiles = [np.kron(f[t], np.ones((SCALE * 2, SCALE * 2, 1), np.uint8)) for f in [real, *dreams.values()]]
                gap = np.full((tiles[0].shape[0], 6, 3), 255, np.uint8)
                frame = np.concatenate(sum(([x, gap] for x in tiles), [])[:-1], 1)
                header = Image.new("RGB", (frame.shape[1], 22), "white")
                d = ImageDraw.Draw(header)
                for i, name in enumerate(["real world", *dreams]):
                    d.text((i * (tiles[0].shape[1] + 6) + 4, 5), name, fill="black")
                gif_frames.append(Image.fromarray(np.concatenate([np.array(header), frame], 0)))
    title = Image.new("RGB", (blocks[0].shape[1], 30), "white")
    ImageDraw.Draw(title).text(
        (8, 9), "Same key presses (right, down, left, up): the real world vs what each model imagines. Columns = steps 1, 5, 10 ... 40.",
        fill="black")
    sep = np.full((12, blocks[0].shape[1], 3), 255, np.uint8)
    grid = np.concatenate([np.array(title)] + sum(([b, sep] for b in blocks), [])[:-1], 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_dir / "dreams.png")
    gif_frames[0].save(out_dir / "dreams.gif", save_all=True, append_images=gif_frames[1:], duration=120, loop=0)
    return out_dir / "dreams.png", out_dir / "dreams.gif"
