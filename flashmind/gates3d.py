"""The gates for World3D: control, rollout and memory, scored against exact poses.

The 3D probe asks one question of a generated frame: of the poses the camera could
plausibly be at (the true pose, every pose within two moves of it, and the obvious
wrong answers such as "never moved" or "took a different action"), which one renders
closest to this frame? A hit means the true pose wins. On real frames this is exact
(tests/test_sim3d.py); copy-last loses because "never moved" is always a candidate.

Memory has two tests in 3D:
* round_trip@N: walk N steps forward and N back (the scene stays roughly ahead),
* look_back@N: turn N steps right and N left; at N = 8 that is a full about-face, so the
  starting view has left the screen entirely and must be remembered.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import to_uint8
from .gates import _start, cost_gate  # noqa: F401  (cost is world-independent)
from .sim import N_ACTIONS, OPPOSITE
from .data import make_world
from .sim3d import STEP, World3D, pose_distance, same_pose


def _key(w):
    x, y, h = w.pose()
    return (round(x, 3), round(y, 3), h)


def neighbours(world: World3D, depth: int = 2):
    """Every distinct pose reachable within `depth` moves, as world clones (the start included)."""
    seen = {_key(world): world}
    frontier = [world]
    for _ in range(depth):
        nxt = []
        for w in frontier:
            for a in range(1, N_ACTIONS):
                t = w.clone()
                t.step(a)
                k = _key(t)
                if k not in seen:
                    seen[k] = t
                    nxt.append(t)
        frontier = nxt
    return list(seen.values())


_CACHE: dict = {}


def _render(w: World3D) -> np.ndarray:
    """Renders are cached: every model is scored against the same candidate poses."""
    k = (w.seed, w.res, _key(w), w.collected.tobytes())
    if k not in _CACHE:
        if len(_CACHE) > 40_000:
            _CACHE.clear()
        _CACHE[k] = w.render()
    return _CACHE[k]


def probe(frame: np.ndarray, truth: World3D, extras=()):
    """Return (hit, position error of the best match, heading error in steps of the best match)."""
    cands = {_key(w): w for w in neighbours(truth)}
    for w in extras:
        cands.setdefault(_key(w), w)
    worlds = list(cands.values())
    if hasattr(truth, "render_many"):                 # web worlds: draw the missing candidates in one batch
        keys = [(w.seed, w.res, _key(w), w.collected.tobytes()) for w in worlds]
        todo = [(k, w) for k, w in zip(keys, worlds) if k not in _CACHE]
        if todo:
            if len(_CACHE) > 40_000:
                _CACHE.clear()
            for (k, _), f in zip(todo, truth.render_many([w.snapshot() for _, w in todo])):
                _CACHE[k] = f
    renders = np.stack([_render(w) for w in worlds]).astype(np.float32)
    err = ((renders - frame.astype(np.float32)[None]) ** 2).mean(axis=(1, 2, 3))
    best = worlds[int(err.argmin())].pose()
    t = truth.pose()
    dh = (best[2] - t[2]) % 16
    return same_pose(best, t), pose_distance(best, t), min(dh, 16 - dh)


def _world(seed, test):
    return make_world(str(test.get("world", "3d")), int(seed), test["frames"].shape[2])


def _step(w) -> float:
    return getattr(w, "STEP", STEP)


def _context_worlds(seeds, actions, ctx, test):
    worlds = []
    for seed, acts in zip(seeds, actions):
        w = _world(seed, test)
        for a in acts[: ctx - 1]:
            w.step(int(a))
        worlds.append(w)
    return worlds


def control_gate(model, test, ctx, device, k=4):
    seeds = test["seeds"]
    rng = np.random.default_rng(0)
    rows = {"true": [], "wrong": [], "blocked": []}
    starts = _context_worlds(seeds, test["actions"], ctx, test)
    outcomes = []                                   # outcomes[e][a] = world after k x action a
    for w in starts:
        per = []
        for a in range(N_ACTIONS):
            t = w.clone()
            for _ in range(k):
                t.step(a)
            per.append(t)
        outcomes.append(per)
    for a in range(N_ACTIONS):
        for mode in ("true", "wrong"):
            fed = np.full(len(seeds), a) if mode == "true" else (a + rng.integers(1, N_ACTIONS, len(seeds))) % N_ACTIONS
            _start(model, test, ctx, device)
            act = torch.from_numpy(fed).to(device)
            for _ in range(k):
                frame = model.step(act)
            for e, f in enumerate(to_uint8(frame)):
                twin = outcomes[e][a]
                hit, _, _ = probe(f, twin, extras=[starts[e], *outcomes[e]])
                rows[mode].append(hit)
                moved = pose_distance(starts[e].pose(), twin.pose())
                if mode == "true" and a in (1, 2) and moved < k * _step(twin) - 1e-6:
                    rows["blocked"].append(hit)
    return {
        "control_acc": float(np.mean(rows["true"])),
        "control_acc_wrong_actions": float(np.mean(rows["wrong"])),
        "respects_walls": float(np.mean(rows["blocked"])) if rows["blocked"] else float("nan"),
        "blocked_cases": len(rows["blocked"]),
    }


def rollout_gate(model, test, ctx, device, horizons=(1, 4, 16, 64)):
    seeds, frames, actions = test["seeds"], test["frames"], test["actions"]
    hmax = max(horizons)
    truth = {h: [] for h in horizons}
    for seed, acts in zip(seeds, actions):
        w = _world(seed, test)
        prev = w.clone()
        for t in range(ctx - 1 + hmax):
            prev = w.clone()
            w.step(int(acts[t]))
            k = t - (ctx - 2)
            if k in truth:
                truth[k].append((w.clone(), prev))
    _start(model, test, ctx, device)
    out = {}
    for k in range(1, hmax + 1):
        gen = model.step(torch.from_numpy(actions[:, ctx - 2 + k]).to(device))
        if k not in truth:
            continue
        g = to_uint8(gen)
        hits, errs = [], []
        for e in range(len(seeds)):
            w, prev = truth[k][e]
            hit, dist, dh = probe(g[e], w, extras=[prev])
            hits.append(hit)
            errs.append(dist + _step(w) * dh)            # one heading step counts like one move
        t = ctx - 1 + k
        out[f"pos_err@{k}"] = float(np.mean(errs))
        out[f"pos_hit@{k}"] = float(np.mean(hits))
        out[f"mse@{k}"] = float((((g.astype(np.float32) - frames[:, t].astype(np.float32)) / 255.0) ** 2).mean())
    return out


def _walkable(world, a, n):
    t = world.clone()
    for _ in range(n):
        before = t.pose()
        t.step(a)
        if same_pose(before, t.pose()):
            return False
    for _ in range(n):
        before = t.pose()
        t.step(OPPOSITE[a])
        if same_pose(before, t.pose()):
            return False
    return same_pose(t.pose(), world.pose())


def _there_and_back(model, test, ctx, device, worlds, picks, n, prefix):
    idx = np.array([i for i, _ in picks])
    dirs = np.array([a for _, a in picks])
    _start(model, test, ctx, device, idx)
    for _ in range(n):
        frame = model.step(torch.from_numpy(dirs).to(device))
    mid_frames = to_uint8(frame)
    back = torch.from_numpy(np.array([OPPOSITE[int(a)] for a in dirs])).to(device)
    for _ in range(n):
        frame = model.step(back)
    end_frames = to_uint8(frame)
    mid_ok, end_ok, mse = [], [], []
    for j, (i, a) in enumerate(picks):
        start = worlds[i]
        mid = start.clone()
        for _ in range(n):
            mid.step(a)
        end = mid.clone()
        for _ in range(n):
            end.step(OPPOSITE[a])
        mid_ok.append(probe(mid_frames[j], mid, extras=[start])[0])
        end_ok.append(probe(end_frames[j], end, extras=[mid])[0])
        mse.append(float((((end_frames[j].astype(np.float32) - end.render()) / 255.0) ** 2).mean()))
    mid_ok, end_ok = np.array(mid_ok), np.array(end_ok)
    # Only counts if the model really went AND came back: copy-last "returns" because it never leaves.
    return {
        f"{prefix}@{n}": float((mid_ok & end_ok).mean()),
        f"{prefix}_out_hit@{n}": float(mid_ok.mean()),
        f"{prefix}_return_hit@{n}": float(end_ok.mean()),
        f"{prefix}_return_mse@{n}": float(np.mean(mse)),
    }


def memory_gate(model, test, ctx, device, distances=(4, 8, 16), turns=(4, 8)):
    out = {}
    worlds = _context_worlds(test["seeds"], test["actions"], ctx, test)
    for n in distances:
        picks = []
        for i, w in enumerate(worlds):
            a = 1 if _walkable(w, 1, n) else 2 if _walkable(w, 2, n) else None
            if a is not None:
                picks.append((i, a))
        if picks:
            r = _there_and_back(model, test, ctx, device, worlds, picks, n, "round_trip")
            r[f"return_mse@{n}"] = r.pop(f"round_trip_return_mse@{n}")
            out.update(r)
    for n in turns:
        picks = [(i, 4) for i in range(len(worlds))]
        out.update(_there_and_back(model, test, ctx, device, worlds, picks, n, "look_back"))
    return out
