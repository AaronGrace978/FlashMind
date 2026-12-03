"""World models share one rollout interface so every gate treats them identically.

    model.start(ctx_frames (B, CTX, 3, H, W) in [-1, 1], ctx_actions (B, CTX - 1))
    frame = model.step(actions (B,))  ->  (B, 3, H, W) in [-1, 1]
"""
from .baselines import CopyLast
from .diffusion import DiffusionWorldModel
from .latent_gru import LatentGRUWorldModel
from .vae import VAE

__all__ = ["CopyLast", "DiffusionWorldModel", "LatentGRUWorldModel", "VAE"]
