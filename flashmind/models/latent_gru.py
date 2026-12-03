"""The cheap dynamics core: a convolutional GRU over VAE latents, conditioned on the action.

One step = one small conv recurrence at 16x16 plus one VAE decode. It is deterministic,
so it will blur genuinely uncertain futures (terrain entering the view); that is exactly
the gap a selective diffusion refiner would target later.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..sim import N_ACTIONS
from .common import FiLMBlock
from .vae import VAE


class ConvGRUCell(nn.Module):
    def __init__(self, cin: int, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(cin + hidden, 2 * hidden, 3, padding=1)
        self.cand = nn.Conv2d(cin + hidden, hidden, 3, padding=1)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        r, u = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
        c = torch.tanh(self.cand(torch.cat([x, r * h], 1)))
        return (1 - u) * h + u * c


class LatentGRUCore(nn.Module):
    def __init__(self, z: int = 4, ch: int = 96, hidden: int = 96, emb: int = 128):
        super().__init__()
        self.hidden = hidden
        self.act = nn.Embedding(N_ACTIONS, emb)
        self.inp = nn.Conv2d(z, ch, 3, padding=1)
        self.pre = nn.ModuleList([FiLMBlock(ch, ch, emb), FiLMBlock(ch, ch, emb)])
        self.cell = ConvGRUCell(ch, hidden)
        self.post = nn.ModuleList([FiLMBlock(hidden, ch, emb), FiLMBlock(ch, ch, emb)])
        self.out = nn.Conv2d(ch, z, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def init_hidden(self, z: torch.Tensor) -> torch.Tensor:
        return z.new_zeros(z.shape[0], self.hidden, z.shape[2], z.shape[3])

    def forward(self, z: torch.Tensor, h: torch.Tensor, action: torch.Tensor):
        """(z_t, h, a_t) -> (z_{t+1}, h')."""
        e = self.act(action)
        x = self.inp(z)
        for b in self.pre:
            x = b(x, e)
        h = self.cell(x, h)
        y = h
        for b in self.post:
            y = b(y, e)
        return z + self.out(F.silu(y)), h


class LatentGRUWorldModel(nn.Module):
    name = "latent-gru"

    def __init__(self, vae: VAE, core: LatentGRUCore):
        super().__init__()
        self.vae, self.core = vae, core

    @torch.no_grad()
    def start(self, ctx_frames: torch.Tensor, ctx_actions: torch.Tensor) -> None:
        b, c = ctx_frames.shape[:2]
        zs = self.vae.encode(ctx_frames.flatten(0, 1))[0].unflatten(0, (b, c))
        h = self.core.init_hidden(zs[:, 0])
        for t in range(c - 1):                        # warm the hidden state up on real frames
            _, h = self.core(zs[:, t], h, ctx_actions[:, t])
        self.z, self.h = zs[:, -1], h

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> torch.Tensor:
        self.z, self.h = self.core(self.z, self.h, actions)
        return self.vae.decode(self.z).clamp(-1, 1)
