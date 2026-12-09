"""The cheap dynamics core: a convolutional GRU over VAE latents, conditioned on the action.

One step = one small conv recurrence at 16x16 plus one VAE decode. It is deterministic,
so it will blur genuinely uncertain futures (terrain entering the view); that is exactly
the gap a selective diffusion refiner would target later.

Camera motion is built in. A turn pans the whole picture sideways by many pixels, far more
than 3x3 convolutions on a 16x16 grid can carry in one step, so a plain conv GRU learns to
ignore the action and paint the average. Each action therefore owns a learned camera move
(zoom and shift, `ActionWarp`), fitted to the data before training starts, that moves the
latent and the hidden state; the GRU only fills in the edge that comes into view and fixes
what the move got wrong.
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


class ActionWarp(nn.Module):
    """Per action: log-zoom and shift (tx, ty) in grid_sample units (2 = the full frame width)."""

    def __init__(self):
        super().__init__()
        self.params = nn.Parameter(torch.zeros(N_ACTIONS, 3))

    def forward(self, x: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return warp(x, self.params[action])


def warp(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Zoom by exp(p[:, 0]) about the centre, then shift by (p[:, 1], p[:, 2]); edges repeat."""
    inv = torch.exp(-p[:, 0])
    zero = torch.zeros_like(inv)
    theta = torch.stack([torch.stack([inv, zero, p[:, 1]], 1),
                         torch.stack([zero, inv, p[:, 2]], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


@torch.no_grad()
def fit_warps(z: torch.Tensor, z_next: torch.Tensor, actions: torch.Tensor, rounds: int = 3) -> torch.Tensor:
    """Starting values for ActionWarp: per action, the zoom and shift that best map z to z_next.

    A coordinate search (shift x, shift y, zoom) on latent pairs. Kept only where it beats
    "no move", so actions that do not move the camera stay at the identity.
    """
    out = torch.zeros(N_ACTIONS, 3, device=z.device)
    cell = 2.0 / z.shape[-1]
    ranges = (torch.linspace(-0.25, 0.25, 21), torch.arange(-8, 8.5, 0.5) * cell, torch.arange(-8, 8.5, 0.5) * cell)
    for a in range(N_ACTIONS):
        sel = actions == a
        if sel.sum() < 4:
            continue
        za, zb = z[sel], z_next[sel]
        best = torch.zeros(3, device=z.device)
        err = lambda q: F.mse_loss(warp(za, q.expand(len(za), 3)), zb).item()   # noqa: E731
        base = best_err = err(best)
        for _ in range(rounds):
            for k in (1, 2, 0):
                for v in ranges[k]:
                    q = best.clone()
                    q[k] = v
                    e = err(q)
                    if e < best_err:
                        best, best_err = q, e
        if best_err < 0.98 * base:
            out[a] = best
    return out


class LatentGRUCore(nn.Module):
    def __init__(self, z: int = 4, ch: int = 96, hidden: int = 96, emb: int = 128, warp: bool = True):
        super().__init__()
        self.hidden = hidden
        self.warp = ActionWarp() if warp else None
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
        if self.warp is not None:                     # move the camera first, then correct
            zh = self.warp(torch.cat([z, h], 1), action)
            z, h = zh[:, :z.shape[1]], zh[:, z.shape[1]:]
        e = self.act(action)
        x = self.inp(z)
        for b in self.pre:
            x = b(x, e)
        h = self.cell(x, h)
        y = h
        for b in self.post:
            y = b(y, e)
        return z + self.out(F.silu(y)), h


def load_core(path, device) -> LatentGRUCore:
    """Loads checkpoints from before ActionWarp too."""
    state = torch.load(path, map_location=device)["state"]
    core = LatentGRUCore(warp="warp.params" in state).to(device)
    core.load_state_dict(state)
    return core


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
