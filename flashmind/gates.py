"""The four gates. A model only earns more complexity by passing these on held-out worlds.

* control  - change only the action: does the outcome change the way the real world's does?
* rollout  - feed a recorded action sequence: how far is Dino from where he should be at 1/4/16/64 steps?
* memory   - walk out N steps and back: was the turnaround right, and does the world come back?
* cost     - milliseconds per generated frame and GPU-seconds per generated second.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .data import to_tensor, to_uint8
from .probe import estimate_position, wrapped_distance
from .sim import N_ACTIONS, OPPOSITE, STEP, DinoWorld

HIT_PX = 2.0  # a position estimate within this many pixels counts as correct


def _context_worlds(seeds, actions, ctx):
    """Re-create each test world and replay the context actions, so the simulator sits where the model starts."""
    worlds = []
    for seed, acts in zip(seeds, actions):
        w = DinoWorld(int(seed))
        for a in acts[: ctx - 1]:
            w.step(int(a))
        worlds.append(w)
    return worlds


def _start(model, test, ctx, device, idx=None):
    idx = slice(None) if idx is None else idx
    frames = to_tensor(test["frames"][idx, :ctx], device)
    actions = torch.from_numpy(test["actions"][idx, : ctx - 1]).to(device)
    if getattr(model, "guided", False):                 # 3D-guided models also get the context G-buffers
        from .models.guided import guide_context
        model.start(frames, actions, guide_context(test, idx, ctx, device))
    else:
        model.start(frames, actions)


def control_gate(model, test, ctx, device, k=4):
    seeds = test["seeds"]
    rng = np.random.default_rng(0)
    rows = {"true": [], "wrong": [], "blocked": []}
    for a in range(N_ACTIONS):
        truth = []
        for w in _context_worlds(seeds, test["actions"], ctx):
            twin = w.clone()
            for _ in range(k):
                twin.step(a)
            moved = wrapped_distance((w.state.x, w.state.y), (twin.state.x, twin.state.y))
            truth.append((w, twin, moved < k * STEP * (a != 0) - 1e-6))
        for mode in ("true", "wrong"):
            fed = np.full(len(seeds), a) if mode == "true" else (a + rng.integers(1, N_ACTIONS, len(seeds))) % N_ACTIONS
            _start(model, test, ctx, device)
            act = torch.from_numpy(fed).to(device)
            for _ in range(k):
                frame = model.step(act)
            frames = to_uint8(frame)
            for f, (w, twin, blocked) in zip(frames, truth):
                est, _ = estimate_position(f, twin.composite(), w.state.x, w.state.y, k * STEP + 4)
                hit = wrapped_distance(est, (twin.state.x, twin.state.y)) <= HIT_PX
                rows[mode].append(hit)
                if mode == "true" and blocked:
                    rows["blocked"].append(hit)
    return {
        "control_acc": float(np.mean(rows["true"])),
        "control_acc_wrong_actions": float(np.mean(rows["wrong"])),
        "respects_walls": float(np.mean(rows["blocked"])) if rows["blocked"] else float("nan"),
        "blocked_cases": len(rows["blocked"]),
    }


def rollout_gate(model, test, ctx, device, horizons=(1, 4, 16, 64)):
    seeds, frames, actions, states = test["seeds"], test["frames"], test["actions"], test["states"]
    hmax = max(horizons)
    composites = {h: [] for h in horizons}
    for seed, acts in zip(seeds, actions):
        w = DinoWorld(int(seed))
        for t in range(ctx - 1 + hmax):
            w.step(int(acts[t]))
            k = t - (ctx - 2)
            if k in composites:
                composites[k].append(w.composite())
    _start(model, test, ctx, device)
    out = {}
    for k in range(1, hmax + 1):
        gen = model.step(torch.from_numpy(actions[:, ctx - 2 + k]).to(device))
        if k not in composites:
            continue
        g = to_uint8(gen)
        t = ctx - 1 + k
        errs = []
        for e in range(len(seeds)):
            prev = states[e, t - 1]
            est, _ = estimate_position(g[e], composites[k][e], int(prev[0]), int(prev[1]), 3 * STEP + 8)
            errs.append(wrapped_distance(est, states[e, t, :2]))
        out[f"pos_err@{k}"] = float(np.mean(errs))
        out[f"pos_hit@{k}"] = float(np.mean(np.array(errs) <= HIT_PX))
        out[f"mse@{k}"] = float(((g.astype(np.float32) - frames[:, t].astype(np.float32)) / 255.0).__pow__(2).mean())
    return out


def _free_direction(world, n):
    for a in (4, 3, 2, 1):
        twin = world.clone()
        ok = True
        for _ in range(n):
            before = (twin.state.x, twin.state.y)
            twin.step(a)
            if (twin.state.x, twin.state.y) == before:
                ok = False
                break
        if ok:
            return a
    return None


def memory_gate(model, test, ctx, device, distances=(4, 8, 16)):
    out = {}
    worlds = _context_worlds(test["seeds"], test["actions"], ctx)
    for n in distances:
        picks = [(i, _free_direction(w, n)) for i, w in enumerate(worlds)]
        picks = [(i, a) for i, a in picks if a is not None]
        if not picks:
            continue
        idx = np.array([i for i, _ in picks])
        dirs = np.array([a for _, a in picks])
        _start(model, test, ctx, device, idx)
        mids, ends = [], []
        for _ in range(n):
            frame = model.step(torch.from_numpy(dirs).to(device))
        mid_frames = to_uint8(frame)
        for _ in range(n):
            frame = model.step(torch.from_numpy(np.array([OPPOSITE[int(a)] for a in dirs])).to(device))
        end_frames = to_uint8(frame)
        turn_errs, return_mse, return_errs = [], [], []
        for j, (i, a) in enumerate(picks):
            w = worlds[i].clone()
            for _ in range(n):
                w.step(a)
            est, _ = estimate_position(mid_frames[j], w.composite(), worlds[i].state.x, worlds[i].state.y, n * STEP + 4)
            turn_errs.append(wrapped_distance(est, (w.state.x, w.state.y)))
            for _ in range(n):
                w.step(OPPOSITE[a])
            real = w.render()
            return_mse.append(float((((end_frames[j].astype(np.float32) - real) / 255.0) ** 2).mean()))
            est, _ = estimate_position(end_frames[j], w.composite(), w.state.x, w.state.y, n * STEP + 4)
            return_errs.append(wrapped_distance(est, (w.state.x, w.state.y)))
        turn_ok = np.array(turn_errs) <= HIT_PX
        back_ok = np.array(return_errs) <= HIT_PX
        out[f"turn_hit@{n}"] = float(turn_ok.mean())
        # A round trip only counts if the model really went out AND came back:
        # copy-last trivially "returns" because it never leaves.
        out[f"round_trip@{n}"] = float((turn_ok & back_ok).mean())
        out[f"return_hit@{n}"] = float(np.mean(np.array(return_errs) <= HIT_PX))
        out[f"return_mse@{n}"] = float(np.mean(return_mse))
    return out


def cost_gate(model, test, ctx, device, steps=40, fps=24):
    _start(model, test, ctx, device, np.array([0]))
    act = torch.zeros(1, dtype=torch.long, device=device)
    times = []
    for i in range(steps + 5):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.step(act)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= 5:
            times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    params = sum(p.numel() for p in model.parameters()) if isinstance(model, torch.nn.Module) else 0
    return {
        "ms_per_frame_p50": med * 1e3,
        "ms_per_frame_p95": float(np.percentile(times, 95)) * 1e3,
        "gpu_s_per_s@24fps": med * fps,
        "realtime@24fps": med < 1 / fps,
        "params_M": params / 1e6,
    }
