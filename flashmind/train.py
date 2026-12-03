"""Training loops for the VAE, the latent GRU core and the diffusion baseline."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .data import to_tensor
from .models.diffusion import UNet, diffusion_loss
from .models.latent_gru import LatentGRUCore
from .models.vae import VAE


def _opt(params, lr, steps):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    return opt, sched


def _log(name, step, steps, losses, t0):
    if step % max(1, steps // 20) == 0 or step == steps:
        print(f"[{name}] step {step:>6}/{steps}  loss {np.mean(losses[-200:]):.5f}  {time.time() - t0:.0f}s", flush=True)


def train_vae(train, device, steps, batch, out: Path, lr=3e-4):
    frames = train["frames"].reshape(-1, *train["frames"].shape[2:])
    vae = VAE().to(device)
    opt, sched = _opt(vae.parameters(), lr, steps)
    t0, losses = time.time(), []
    for step in range(1, steps + 1):
        x = to_tensor(frames[np.random.randint(0, len(frames), batch)], device)
        loss, _ = vae.loss(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        _log("vae", step, steps, losses, t0)
    torch.save({"state": vae.state_dict()}, out)
    return vae


def _sequences(data, length, batch):
    e = np.random.randint(0, len(data["frames"]), batch)
    s = np.random.randint(0, data["frames"].shape[1] - length + 1, batch)
    idx = s[:, None] + np.arange(length)[None]
    frames = data["frames"][e[:, None], idx]
    actions = data["actions"][e[:, None], idx[:, :-1]]
    return frames, actions


def train_core(train, vae: VAE, device, steps, batch, out: Path, ctx=4, horizon=12, lr=3e-4):
    """Warm up on ctx real frames, then roll out on the model's own predictions (multi-step training)."""
    vae.eval().requires_grad_(False)
    core = LatentGRUCore().to(device)
    opt, sched = _opt(core.parameters(), lr, steps)
    t0, losses = time.time(), []
    for step in range(1, steps + 1):
        k = max(1, min(horizon, round(horizon * step / (0.3 * steps))))   # curriculum: 1 -> horizon free steps
        frames, actions = _sequences(train, ctx + k, batch)
        with torch.no_grad():
            z = vae.encode(to_tensor(frames, device).flatten(0, 1))[0].unflatten(0, (batch, ctx + k))
        a = torch.from_numpy(actions).to(device)
        h = core.init_hidden(z[:, 0])
        zt = z[:, 0]
        loss = 0.0
        for t in range(ctx + k - 1):
            inp = z[:, t] if t < ctx - 1 else zt          # teacher forcing only during warm-up
            zt, h = core(inp, h, a[:, t])
            loss = loss + torch.nn.functional.mse_loss(zt, z[:, t + 1])
        loss = loss / (ctx + k - 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        _log("core", step, steps, losses, t0)
    torch.save({"state": core.state_dict(), "ctx": ctx}, out)
    return core


def train_diffusion(train, device, steps, batch, out: Path, ctx=4, lr=2e-4):
    net = UNet(ctx).to(device)
    opt, sched = _opt(net.parameters(), lr, steps)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    t0, losses = time.time(), []
    for step in range(1, steps + 1):
        frames, actions = _sequences(train, ctx + 1, batch)
        x = to_tensor(frames, device)
        context, target = x[:, :ctx].flatten(1, 2), x[:, ctx]
        act = torch.from_numpy(actions[:, ctx - 1]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = diffusion_loss(net, target, context, act)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
        _log("diffusion", step, steps, losses, t0)
    torch.save({"state": net.state_dict(), "ctx": ctx}, out)
    return net
