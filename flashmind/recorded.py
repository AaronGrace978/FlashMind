"""Scoring and pictures from recorded episodes alone: no simulator or engine needed.

For worlds that live outside Python (Godot), Colab cannot re-create the world, so the
probe-based gates (control, rollout position, memory) have to run where the engine
runs. What can be measured from recordings, on held-out worlds:

* frame error vs the real recording after 1, 4, 16 and 64 steps (MSE and PSNR),
* action use: the same rollouts with every episode's actions swapped for another
  episode's. A model that follows the controls gets clearly worse
  (`action_gap@16` > 0); one that ignores them does not,
* cost (milliseconds per frame, parameters),
* dreams_recorded.png / .gif: the real recording vs each model, same key presses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .data import to_tensor, to_uint8
from .gates import _start, cost_gate

_EPISODE_KEYS = ("frames", "actions", "seeds", "gbuf", "cams")


def _episodes(data, sl, actions=None):
    """The episodes in slice sl, with everything a model's start() may need (G-buffers for guided models)."""
    ep = {k: data[k][sl] for k in _EPISODE_KEYS if k in data}
    ep.update({k: data[k] for k in ("world", "camera") if k in data})
    if actions is not None:
        ep["actions"] = actions[sl]
    return ep


@torch.no_grad()
def _rollout(model, ep, ctx, horizon, device):
    _start(model, ep, ctx, device)
    actions = ep["actions"]
    out = []
    for k in range(horizon):
        out.append(to_uint8(model.step(torch.from_numpy(actions[:, ctx - 1 + k]).to(device))))
    return np.stack(out, 1)                                   # (E, horizon, H, W, 3)


def _mse(pred, real):
    return ((pred.astype(np.float32) - real.astype(np.float32)) / 255.0) ** 2


def evaluate_recorded(models, data, ctx, device, horizons=(1, 4, 16, 64), episodes=64, batch=16):
    frames, actions = data["frames"], data["actions"]
    e = min(episodes, len(frames))
    frames, actions = frames[:e], actions[:e]
    hmax = min(max(horizons), frames.shape[1] - ctx)
    horizons = [h for h in horizons if h <= hmax]
    wrong = np.roll(actions, 1, axis=0)                       # another episode's key presses
    results = {}
    for model in models:
        torch.manual_seed(0)
        err, err_wrong = [], []
        for i in range(0, e, batch):
            sl = slice(i, i + batch)
            real = frames[sl, ctx: ctx + hmax]
            err.append(_mse(_rollout(model, _episodes(data, sl), ctx, hmax, device), real).mean((2, 3, 4)))
            err_wrong.append(_mse(_rollout(model, _episodes(data, sl, wrong), ctx, hmax, device), real).mean((2, 3, 4)))
        err, err_wrong = np.concatenate(err), np.concatenate(err_wrong)      # (E, hmax)
        r = {}
        for h in horizons:
            m = float(err[:, h - 1].mean())
            r[f"mse@{h}"] = m
            r[f"psnr@{h}"] = float(10 * np.log10(1 / max(m, 1e-10)))
            r[f"action_gap@{h}"] = float(err_wrong[:, h - 1].mean() - m)
        r.update(cost_gate(model, _episodes(data, slice(0, 1)), ctx, device))
        results[model.name] = r
        print(model.name, json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    return results


def results_table(results: dict, meta: str) -> str:
    keys = sorted({k for r in results.values() for k in r}, key=lambda k: (k.split("@")[0], int(k.split("@")[1]) if "@" in k and k.split("@")[1].isdigit() else 0))
    cols = [("psnr@1", "PSNR @1 ↑", "{:.1f}"), ("psnr@16", "PSNR @16 ↑", "{:.1f}"), ("psnr@64", "PSNR @64 ↑", "{:.1f}"),
            ("mse@16", "MSE @16 ↓", "{:.4f}"), ("action_gap@16", "Action gap @16 ↑", "{:.4f}"),
            ("action_gap@64", "Action gap @64 ↑", "{:.4f}"), ("ms_per_frame_p50", "ms/frame p50", "{:.1f}"),
            ("params_M", "Params (M)", "{:.1f}")]
    cols = [c for c in cols if c[0] in keys]
    lines = [meta, "", "| Model | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(fmt.format(r[k]) if k in r else "–" for k, _, fmt in cols) + " |")
    return "\n".join(lines) + "\n"


def dreams_recorded(models, data, ctx, device, out_dir: Path, episodes=(0, 1), steps=40):
    """dreams_recorded.png (grid) and .gif: the recording vs each model's dream, same key presses."""
    models = [m for m in models if m.name != "copy-last"]
    frames, actions = data["frames"], data["actions"]
    steps = min(steps, frames.shape[1] - ctx)
    res = frames.shape[2]
    scale = max(1, 192 // res)
    cols = [c for c in (0, 4, 9, 14, 19, 24, 29, 34, 39) if c < steps]
    label_w = 150

    def row(label, seq):
        tiles = [np.kron(seq[c], np.ones((scale, scale, 1), np.uint8)) for c in cols]
        gap = np.full((tiles[0].shape[0], 4, 3), 255, np.uint8)
        strip = np.concatenate(sum(([t, gap] for t in tiles), [])[:-1], 1)
        canvas = Image.new("RGB", (label_w + strip.shape[1], strip.shape[0] + 4), "white")
        canvas.paste(Image.fromarray(strip), (label_w, 0))
        ImageDraw.Draw(canvas).text((8, strip.shape[0] // 2 - 6), label, fill="black")
        return np.array(canvas)

    blocks, gif = [], []
    for ep in episodes:
        real = frames[ep, ctx: ctx + steps]
        dreams = {m.name: _rollout(m, _episodes(data, slice(ep, ep + 1)), ctx, steps, device)[0] for m in models}
        blocks.append(np.concatenate([row("recording", real)] + [row(n, d) for n, d in dreams.items()], 0))
        if not gif:
            for t in range(steps):
                tiles = [np.kron(s[t], np.ones((scale, scale, 1), np.uint8)) for s in [real, *dreams.values()]]
                gap = np.full((tiles[0].shape[0], 6, 3), 255, np.uint8)
                body = np.concatenate(sum(([x, gap] for x in tiles), [])[:-1], 1)
                head = Image.new("RGB", (body.shape[1], 22), "white")
                d = ImageDraw.Draw(head)
                for i, name in enumerate(["recording", *dreams]):
                    d.text((i * (tiles[0].shape[1] + 6) + 4, 5), name, fill="black")
                gif.append(Image.fromarray(np.concatenate([np.array(head), body], 0)))
    sep = np.full((12, blocks[0].shape[1], 3), 255, np.uint8)
    grid = np.concatenate(sum(([b, sep] for b in blocks), [])[:-1], 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_dir / "dreams_recorded.png")
    gif[0].save(out_dir / "dreams_recorded.gif", save_all=True, append_images=gif[1:], duration=120, loop=0)
    return out_dir / "dreams_recorded.png", out_dir / "dreams_recorded.gif"
