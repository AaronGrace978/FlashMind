"""World models share one rollout interface so every gate treats them identically.

    model.start(ctx_frames (B, CTX, 3, H, W) in [-1, 1], ctx_actions (B, CTX - 1))
    frame = model.step(actions (B,))  ->  (B, 3, H, W) in [-1, 1]

Guided models (models/guided.py) set `guided = True` and take a third argument to start():
the G-buffers and cameras of the context frames (models.guided.guide_context).
"""
from .baselines import CopyLast
from .diffusion import DiffusionWorldModel
from .guided import EngineCheap, EngineShaderModel, GuidedDreamModel, NeuralShader
from .latent_gru import LatentGRUWorldModel
from .vae import VAE

__all__ = ["CopyLast", "DiffusionWorldModel", "EngineCheap", "EngineShaderModel", "GuidedDreamModel",
           "LatentGRUWorldModel", "NeuralShader", "VAE"]
