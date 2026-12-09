"""Small convolutional VAE: 64x64xC frames (or G-buffers) <-> 16x16xZ latents (4x spatial compression)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(8, c)


class VAE(nn.Module):
    def __init__(self, z: int = 4, ch: int = 64, in_ch: int = 3):
        """in_ch=7 makes the G-VAE that squeezes a G-buffer (flashmind/guidance.py) to the same latents."""
        super().__init__()
        self.z = z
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
            nn.ConvTranspose2d(ch * 2, ch * 2, 4, stride=2, padding=1), _gn(ch * 2), nn.SiLU(),
            nn.ConvTranspose2d(ch * 2, ch, 4, stride=2, padding=1), _gn(ch), nn.SiLU(),
            nn.Conv2d(ch, in_ch, 3, padding=1),
        )

    def encode(self, x: torch.Tensor):
        mu, logvar = self.enc(x).chunk(2, 1)
        return mu, logvar.clamp(-10, 10)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def loss(self, x: torch.Tensor, beta: float = 1e-4):
        mu, logvar = self.encode(x)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        rec = self.decode(z)
        rec_loss = F.mse_loss(rec, x)
        kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).mean()
        return rec_loss + beta * kl, {"rec": rec_loss.item(), "kl": kl.item()}
