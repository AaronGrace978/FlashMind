"""Small convolutional VAE: 64x64xC frames (or G-buffers) <-> 16x16xZ latents (4x spatial compression)."""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(8, c)


def _up(cin: int, cout: int, upsample: bool) -> nn.Module:
    # Nearest upsampling + conv cannot make the checkerboard that a strided transposed conv
    # leaves when latents drift off the training distribution during long rollouts.
    if upsample:
        return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(cin, cout, 3, padding=1))
    return nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1)


def _grad_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """L1 between image gradients: punishes the blur an MSE-only loss is happy with."""
    dx = lambda t: t[..., :, 1:] - t[..., :, :-1]   # noqa: E731
    dy = lambda t: t[..., 1:, :] - t[..., :-1, :]   # noqa: E731
    return F.l1_loss(dx(a), dx(b)) + F.l1_loss(dy(a), dy(b))


class VAE(nn.Module):
    def __init__(self, z: int = 4, ch: int = 64, upsample: bool = True, in_ch: int = 3):
        """in_ch=7 makes the G-VAE that squeezes a G-buffer (flashmind/guidance.py) to the same latents."""
        super().__init__()
        self.z, self.upsample = z, upsample
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1), _gn(ch), nn.SiLU(),
            nn.Conv2d(ch, ch * 2, 4, stride=2, padding=1), _gn(ch * 2), nn.SiLU(),
            nn.Conv2d(ch * 2, ch * 2, 4, stride=2, padding=1), _gn(ch * 2), nn.SiLU(),
            nn.Conv2d(ch * 2, ch * 2, 3, padding=1), _gn(ch * 2), nn.SiLU(),
            nn.Conv2d(ch * 2, 2 * z, 1),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(z, ch * 2, 3, padding=1), _gn(ch * 2), nn.SiLU(),
            nn.Conv2d(ch * 2, ch * 2, 3, padding=1), _gn(ch * 2), nn.SiLU(),
            _up(ch * 2, ch * 2, upsample), _gn(ch * 2), nn.SiLU(),
            _up(ch * 2, ch, upsample), _gn(ch), nn.SiLU(),
            nn.Conv2d(ch, in_ch, 3, padding=1),
        )

    def encode(self, x: torch.Tensor):
        mu, logvar = self.enc(x).chunk(2, 1)
        return mu, logvar.clamp(-10, 10)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def loss(self, x: torch.Tensor, beta: float = 1e-4, edge: float = 0.5):
        mu, logvar = self.encode(x)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        rec = self.decode(z)
        mse = F.mse_loss(rec, x)
        rec_loss = F.l1_loss(rec, x) + edge * _grad_l1(rec, x)
        kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).mean()
        return rec_loss + beta * kl, {"rec": mse.item(), "kl": kl.item()}


def load_vae(path: Path, device) -> VAE:
    """Loads checkpoints from before the upsampling decoder too (they used transposed convs)."""
    ck = torch.load(path, map_location=device)
    vae = VAE(upsample=ck.get("upsample", False), in_ch=ck.get("in_ch", 3)).to(device)
    vae.load_state_dict(ck["state"])
    return vae
