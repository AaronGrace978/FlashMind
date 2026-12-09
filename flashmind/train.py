"""Training loops for the VAE, the latent GRU core, the diffusion baseline and the 3D-guided models.

Built for Colab: the dataset is moved onto the GPU when it fits, the A100 trains in bf16
(other GPUs in fp16 or fp32), and every loop saves a resumable checkpoint every few
minutes, so a disconnected runtime picks up where it stopped.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .data import to_tensor
from .models.diffusion import UNet, diffusion_loss
from .models.guided import SHADER_CH, NeuralShader, shader_batch
from .models.latent_gru import LatentGRUCore
from .models.vae import VAE

SAVE_EVERY_S = 300


def amp_dtype(device):
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def on_device(data: dict, device) -> dict:
    """Keep frames (and G-buffers) on the GPU (as uint8) when they take under a third of its memory."""
    data = dict(data)
    if device.type == "cuda":
        for key in ("frames", "gbuf"):
            if key not in data:
                continue
            free, _ = torch.cuda.mem_get_info()
            if data[key].nbytes < free / 3:
                data[key] = torch.from_numpy(data[key]).to(device)
                print(f"{key} on GPU: {data[key].numel() / 1e9:.2f} GB", flush=True)
    return data


def _opt(params, lr, steps):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    return opt, sched


class _Checkpoint:
    """Resumable training: <out>.partial holds model, optimiser, scheduler and step."""

    def __init__(self, out: Path, model, opt, sched, extra=None):
        self.out, self.partial = out, out.with_suffix(".partial")
        self.model, self.opt, self.sched, self.extra = model, opt, sched, extra or {}
        self.last = time.time()

    def resume(self) -> int:
        if not self.partial.exists():
            return 0
        ck = torch.load(self.partial, map_location=next(self.model.parameters()).device)
        self.model.load_state_dict(ck["state"])
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        print(f"resuming {self.out.name} from step {ck['step']}", flush=True)
        return ck["step"]

    def tick(self, step: int) -> None:
        if time.time() - self.last > SAVE_EVERY_S:
            torch.save({"state": self.model.state_dict(), "opt": self.opt.state_dict(),
                        "sched": self.sched.state_dict(), "step": step}, self.partial)
            self.last = time.time()

    def done(self) -> None:
        torch.save({"state": self.model.state_dict(), **self.extra}, self.out)
        self.partial.unlink(missing_ok=True)


def _log(name, step, steps, losses, t0, start):
    if step % max(1, steps // 20) == 0 or step == steps:
        rate = (step - start) / max(time.time() - t0, 1e-6)
        eta = (steps - step) / max(rate, 1e-6)
        print(f"[{name}] step {step:>6}/{steps}  loss {np.mean(losses[-200:]):.5f}  "
              f"{rate:.1f} it/s  eta {eta / 60:.0f} min", flush=True)


def _index(frames, *idx):
    if isinstance(frames, torch.Tensor):
        return frames[tuple(torch.as_tensor(i, device=frames.device) for i in idx)]
    return frames[idx]


def train_vae(train, device, steps, batch, out: Path, lr=3e-4, key="frames"):
    """key="gbuf" trains the G-VAE of the guided dream model on 7-channel G-buffers."""
    frames = train[key]
    n_ep, n_t = frames.shape[:2]
    in_ch = frames.shape[-1]
    vae = VAE(in_ch=in_ch).to(device)
    opt, sched = _opt(vae.parameters(), lr, steps)
    ck = _Checkpoint(out, vae, opt, sched, {"in_ch": in_ch})
    start = ck.resume()
    t0, losses = time.time(), []
    for step in range(start + 1, steps + 1):
        x = to_tensor(_index(frames, np.random.randint(0, n_ep, batch), np.random.randint(0, n_t, batch)), device)
        loss, _ = vae.loss(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        _log("vae" if key == "frames" else "g-vae", step, steps, losses, t0, start)
        ck.tick(step)
    ck.done()
    return vae


def _windows(data, length, batch, keys=("frames",)):
    """Random windows of `length` consecutive steps: {key: (B, length, ...)} plus actions (B, length - 1)."""
    n_ep, n_t = data[keys[0]].shape[:2]
    e = np.random.randint(0, n_ep, batch)
    s = np.random.randint(0, n_t - length + 1, batch)
    idx = s[:, None] + np.arange(length)[None]
    out = {k: _index(data[k], e[:, None], idx) for k in keys}
    out["actions"] = data["actions"][e[:, None], idx[:, :-1]]
    return out


def _sequences(data, length, batch, key="frames"):
    w = _windows(data, length, batch, (key,))
    return w[key], w["actions"]


def train_core(train, vae: VAE, device, steps, batch, out: Path, ctx=4, horizon=12, lr=3e-4,
               shuffle_actions=False, key="frames"):
    """Warm up on ctx real frames, then roll out on the model's own predictions (multi-step training).

    shuffle_actions=True is the control experiment: actions are swapped between sequences,
    so the model can only learn what happens on average. A real model must beat it on control.
    """
    vae.eval().requires_grad_(False)
    core = LatentGRUCore().to(device)
    opt, sched = _opt(core.parameters(), lr, steps)
    ck = _Checkpoint(out, core, opt, sched, {"ctx": ctx, "shuffled": shuffle_actions})
    start = ck.resume()
    name = ("core-shuffled" if shuffle_actions else "core") + ("" if key == "frames" else "-" + key)
    t0, losses = time.time(), []
    for step in range(start + 1, steps + 1):
        k = max(1, min(horizon, round(horizon * step / (0.3 * steps))))   # curriculum: 1 -> horizon free steps
        frames, actions = _sequences(train, ctx + k, batch, key)
        with torch.no_grad():
            z = vae.encode(to_tensor(frames, device).flatten(0, 1))[0].unflatten(0, (batch, ctx + k))
        a = torch.from_numpy(actions).to(device)
        if shuffle_actions:
            a = a[torch.randperm(batch, device=device)]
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
        _log(name, step, steps, losses, t0, start)
        ck.tick(step)
    ck.done()
    return core


def train_diffusion(train, device, steps, batch, out: Path, ctx=4, lr=2e-4):
    net = UNet(ctx).to(device)
    opt, sched = _opt(net.parameters(), lr, steps)
    ck = _Checkpoint(out, net, opt, sched, {"ctx": ctx})
    start = ck.resume()
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    t0, losses = time.time(), []
    for step in range(start + 1, steps + 1):
        frames, actions = _sequences(train, ctx + 1, batch)
        x = to_tensor(frames, device)
        context, target = x[:, :ctx].flatten(1, 2), x[:, ctx]
        act = torch.from_numpy(actions[:, ctx - 1]).to(device)
        with torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
            loss = diffusion_loss(net, target, context, act)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
        _log("diffusion", step, steps, losses, t0, start)
        ck.tick(step)
    ck.done()
    return net


def train_shader(train, device, steps, batch, out: Path, gvae: VAE | None = None, lr=3e-4, ch=SHADER_CH):
    """The 3D-guided neural shader: next frame from its G-buffer + the reprojected previous frame.
    With gvae, half the G-buffers go through it first, so the same weights can paint guided-dream's
    predicted geometry. Trains in bf16 / fp16 like the diffusion baseline; reprojection stays fp32."""
    if "gbuf" not in train:
        raise ValueError("the shader trains on G-buffers: record the data with --guided")
    camera = np.asarray(train["camera"], np.float32)
    shader = NeuralShader(ch).to(device)
    if gvae is not None:
        gvae.eval().requires_grad_(False)
    opt, sched = _opt(shader.parameters(), lr, steps)
    ck = _Checkpoint(out, shader, opt, sched, {"ch": list(ch)})
    start = ck.resume()
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    t0, losses = time.time(), []
    for step in range(start + 1, steps + 1):
        target, g, hist, valid = shader_batch(_windows(train, 2, batch, ("frames", "gbuf", "cams")), device, camera, gvae)
        with torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
            loss = shader.loss(target, g, hist, valid)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(shader.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
        _log("shader", step, steps, losses, t0, start)
        ck.tick(step)
    ck.done()
    return shader
