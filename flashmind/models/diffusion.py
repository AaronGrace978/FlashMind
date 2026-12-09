"""DIAMOND-style baseline: pixel-space diffusion of the next frame given recent frames + action.

EDM preconditioning (Karras et al. 2022) and noisy-context augmentation (Alonso et al. 2024).

Context noise is what stops a long rollout drifting: in training the past frames get noise
of a random level up to CTX_SIGMA_MAX, and the network is told that level (as GameNGen does),
so it learns to lean less on frames it cannot trust and to pull a degraded rollout back
towards real-looking frames. At play time the context is the model's own output, which is
clean in pixels but drifting in content, and the model is told a small level (ctx_sigma).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..sim import N_ACTIONS
from .common import FiLMBlock

SIGMA_DATA = 0.5
CTX_SIGMA_MAX = 0.7


def _fourier(v: torch.Tensor, max_freq: float) -> torch.Tensor:
    f = torch.exp(torch.linspace(0, math.log(max_freq), 32, device=v.device))
    a = v[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class UNet(nn.Module):
    """in_ch defaults to the frame plus ctx context frames; use_action=False drops the action embedding
    (the neural shader is conditioned on a G-buffer instead, see models/guided.py)."""

    def __init__(self, ctx: int, ch=(64, 128, 256), emb: int = 256, ctx_noise_cond: bool = True,
                 in_ch: int | None = None, use_action: bool = True):
        super().__init__()
        self.act = nn.Embedding(N_ACTIONS, emb) if use_action else None
        self.noise = nn.Sequential(nn.Linear(64, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.ctx_noise = nn.Sequential(nn.Linear(64, emb), nn.SiLU(), nn.Linear(emb, emb)) if ctx_noise_cond else None
        self.inp = nn.Conv2d(in_ch or 3 * (ctx + 1), ch[0], 3, padding=1)
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c = ch[0]
        for co in ch:
            self.down.append(nn.ModuleList([FiLMBlock(c, co, emb), FiLMBlock(co, co, emb)]))
            c = co
        self.mid = nn.ModuleList([FiLMBlock(c, c, emb), FiLMBlock(c, c, emb)])
        for co in reversed(ch):
            self.up.append(nn.ModuleList([FiLMBlock(c + co, co, emb), FiLMBlock(co, co, emb)]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x, ctx, action, c_noise, ctx_sigma=None):
        e = self.noise(_fourier(c_noise, 1000))
        if self.act is not None:
            e = e + self.act(action)
        if self.ctx_noise is not None:
            if ctx_sigma is None:
                ctx_sigma = torch.zeros_like(c_noise)
            e = e + self.ctx_noise(_fourier(ctx_sigma, 100))
        e = F.silu(e)
        h = self.inp(torch.cat([x, ctx], 1))
        skips = []
        for i, (b1, b2) in enumerate(self.down):
            h = b2(b1(h, e), e)
            skips.append(h)
            if i < len(self.down) - 1:
                h = F.avg_pool2d(h, 2)
        for b in self.mid:
            h = b(h, e)
        for i, (b1, b2) in enumerate(self.up):
            if i > 0:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = b2(b1(torch.cat([h, skips.pop()], 1), e), e)
        return self.out(h)


def denoise(net: UNet, xn, sigma, ctx, action, ctx_sigma=None):
    s = sigma[:, None, None, None]
    c_skip = SIGMA_DATA ** 2 / (s ** 2 + SIGMA_DATA ** 2)
    c_out = s * SIGMA_DATA / (s ** 2 + SIGMA_DATA ** 2).sqrt()
    c_in = 1 / (s ** 2 + SIGMA_DATA ** 2).sqrt()
    return c_skip * xn + c_out * net(c_in * xn, ctx, action, sigma.log() / 4, ctx_sigma)


def diffusion_loss(net: UNet, target, ctx, action, ctx_noise: bool = True):
    b = target.shape[0]
    if not ctx_noise:                                  # the neural shader: its conditioning is not a past frame
        ctx_sigma = None
    elif net.ctx_noise is not None:
        ctx_sigma = CTX_SIGMA_MAX * torch.rand(b, device=ctx.device)
    else:                                              # the older recipe, for models without the input
        ctx_sigma = 0.1 * torch.rand(b, device=ctx.device)
    if ctx_sigma is not None:
        ctx = ctx + ctx_sigma[:, None, None, None] * torch.randn_like(ctx)
    sigma = (torch.randn(b, device=target.device) * 1.2 - 0.4).exp()
    xn = target + sigma[:, None, None, None] * torch.randn_like(target)
    pred = denoise(net, xn, sigma, ctx, action, ctx_sigma)
    s = sigma[:, None, None, None]
    weight = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2
    return (weight * (pred.float() - target) ** 2).mean()


class DiffusionWorldModel(nn.Module):
    name = "diffusion"

    def __init__(self, net: UNet, ctx: int, steps: int = 4, ctx_sigma: float = 0.05):
        super().__init__()
        self.net, self.ctx_len, self.steps, self.ctx_sigma = net, ctx, steps, ctx_sigma

    @torch.no_grad()
    def start(self, ctx_frames: torch.Tensor, ctx_actions: torch.Tensor) -> None:
        self.ctx = ctx_frames[:, -self.ctx_len:].flatten(1, 2)

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> torch.Tensor:
        b = self.ctx.shape[0]
        level = self.ctx_sigma if self.net.ctx_noise is not None else 0.0   # older models: as trained
        cs = torch.full((b,), level, device=self.ctx.device)
        ctx = self.ctx + cs[:, None, None, None] * torch.randn_like(self.ctx)
        x = sample(self.net, ctx, actions, self.steps, cs)
        self.ctx = torch.cat([self.ctx[:, 3:], x], 1)
        return x


@torch.no_grad()
def sample(net: UNet, ctx, action, steps: int, ctx_sigma=None, sigma_max=5.0, sigma_min=0.002, rho=7) -> torch.Tensor:
    """Euler sampling on the EDM (Karras) schedule; steps=1 is a single denoiser call."""
    dev = ctx.device
    ramp = torch.linspace(0, 1, steps, device=dev)
    sigmas = (sigma_max ** (1 / rho) + ramp * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])
    b = ctx.shape[0]
    x = torch.randn(b, 3, *ctx.shape[-2:], device=dev) * sigmas[0]
    for i in range(steps):
        sig = sigmas[i].expand(b)
        d = (x - denoise(net, x, sig, ctx, action, ctx_sigma)) / sigmas[i]
        x = x + d * (sigmas[i + 1] - sigmas[i])
    return x.clamp(-1, 1)


def load_unet(path, device):
    """Returns (net, ctx); loads checkpoints from before the context-noise input too."""
    ck = torch.load(path, map_location=device)
    net = UNet(ck["ctx"], ctx_noise_cond=ck.get("ctx_noise_cond", False)).to(device)
    net.load_state_dict(ck["state"])
    return net, ck["ctx"]
