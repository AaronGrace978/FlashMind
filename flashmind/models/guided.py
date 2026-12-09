"""3D-guided neural rendering: a 1-step diffusion "neural shader" that paints a frame from a cheap G-buffer.

DLSS-5-style split of the work. Something cheap says *where* things are (a G-buffer: low-cost colour,
view normals, depth; see flashmind/guidance.py). A small shader says what they *look like*. Its inputs:

    the G-buffer of the frame to draw (7 ch)
  + the shader's own previous frame, reprojected into this view with depth + camera motion (3 ch)
  + a mask of where that reprojection is valid (1 ch: 0 off-screen and where something was hidden)

and it is an EDM denoiser (the same U-Net as the diffusion baseline, no action input), sampled in 1 step.
The shader never sees an action, so the same weights serve two sources of G-buffers:

* EngineShaderModel ("engine+shader"): the real game engine moves and rasterises the cheap G-buffer,
  the shader upgrades it. Not a world model: the engine supplies the dynamics, so Control, Rollout and
  Memory measure whether the shader keeps what the engine got right, and frame MSE and Cost are the
  real comparison. This is the "WebGL2 / Godot upgraded live" mode of the desktop app.
* GuidedDreamModel ("guided-dream"): a world model. A G-VAE squeezes G-buffers to 16x16x4 latents, the
  same action-conditioned conv-GRU as latent-gru predicts the next *geometry* latent, and the shader paints
  it. After the context frames it sees nothing from the engine, so the gates apply exactly as to every
  other world model. Geometry carries far less entropy than an HD frame, which is the bet being tested.
* EngineCheap ("engine-cheap"): the cheap colour itself, unshaded by any network: the floor the shader
  has to beat.

Later stages hang off these interfaces: `NeuralShader.forward` is one tensor-in, tensor-out call (ONNX /
TensorRT), and `GuidedDreamModel.step` is where selective refinement goes (call the shader only where the
GRU is unsure, otherwise reproject the last frame).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..guidance import G_CH, advance, backward_warp, depth_from_g
from .diffusion import UNet, diffusion_loss, sample
from .latent_gru import LatentGRUCore
from .vae import VAE

SHADER_CH = (32, 64, 128)
COND_CH = G_CH + 3 + 1          # G-buffer + reprojected history + valid mask


class NeuralShader(nn.Module):
    def __init__(self, ch=SHADER_CH, emb: int = 128, steps: int = 1):
        super().__init__()
        self.ch, self.steps = tuple(ch), steps
        self.net = UNet(0, self.ch, emb, ctx_noise_cond=False, in_ch=3 + COND_CH, use_action=False)

    @staticmethod
    def cond(gbuf, hist, valid):
        return torch.cat([gbuf, hist, valid], 1)

    def loss(self, target, gbuf, hist, valid):
        return diffusion_loss(self.net, target, self.cond(gbuf, hist, valid), None, ctx_noise=False)

    @torch.no_grad()
    def forward(self, gbuf, hist, valid, steps: int | None = None):
        """(B, 7, H, W) G-buffer, (B, 3, H, W) reprojected history, (B, 1, H, W) mask -> frame in [-1, 1]."""
        return sample(self.net, self.cond(gbuf, hist, valid), None, steps or self.steps)


class _Guided(nn.Module):
    """Shared by the guided models: the gates call start(frames, actions, guide) when `guided` is set,
    where guide comes from guide_context(): context G-buffers, cameras, intrinsics and the test worlds."""

    guided = True

    def _begin(self, ctx_frames, guide):
        self.camera = guide["camera"]
        self.hist = ctx_frames[:, -1]
        self.cam = guide["cams"][:, -1]
        self.depth = depth_from_g(guide["gbuf"][:, -1])

    def _shade(self, shader, g, cam):
        d = depth_from_g(g)
        warped, valid = backward_warp(self.hist, d, cam, self.cam, self.camera, self.depth)
        frame = shader(g, warped, valid)
        self.hist, self.cam, self.depth = frame, cam, d
        return frame


class EngineShaderModel(_Guided):
    name = "engine+shader"

    def __init__(self, shader: NeuralShader | None):
        super().__init__()
        self.shader = shader

    @torch.no_grad()
    def start(self, ctx_frames, ctx_actions, guide) -> None:
        self._begin(ctx_frames, guide)
        self.worlds = guide["worlds"]()

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> torch.Tensor:
        from ..data import to_tensor
        for w, a in zip(self.worlds, actions.tolist()):
            w.move(int(a))
        dev = self.hist.device
        g = to_tensor(np.stack([w.render_gbuffer() for w in self.worlds]), dev)
        cam = torch.tensor([w.camera() for w in self.worlds], device=dev, dtype=torch.float32)
        if self.shader is None:                                      # engine-cheap: no network at all
            self.cam = cam
            return g[:, :3]
        return self._shade(self.shader, g, cam)


class EngineCheap(EngineShaderModel):
    name = "engine-cheap"

    def __init__(self):
        super().__init__(None)


class GuidedDreamModel(_Guided):
    name = "guided-dream"

    def __init__(self, gvae: VAE, core: LatentGRUCore, shader: NeuralShader):
        super().__init__()
        self.gvae, self.core, self.shader = gvae, core, shader

    @torch.no_grad()
    def start(self, ctx_frames, ctx_actions, guide) -> None:
        self._begin(ctx_frames, guide)
        g = guide["gbuf"]
        b, c = g.shape[:2]
        zs = self.gvae.encode(g.flatten(0, 1))[0].unflatten(0, (b, c))
        h = self.core.init_hidden(zs[:, 0])
        for t in range(c - 1):
            _, h = self.core(zs[:, t], h, ctx_actions[:, t])
        self.z, self.h = zs[:, -1], h

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> torch.Tensor:
        self.z, self.h = self.core(self.z, self.h, actions)
        g = self.gvae.decode(self.z).clamp(-1, 1)
        # the camera moves as the key says (walls ignored): only used to line up the shader's own history
        return self._shade(self.shader, g, advance(self.cam, actions, self.camera))


def load_shader(path, device) -> NeuralShader:
    ck = torch.load(path, map_location=device)
    shader = NeuralShader(ck["ch"]).to(device)
    shader.load_state_dict(ck["state"])
    return shader.eval()


def guide_context(test: dict, idx, ctx: int, device) -> dict:
    """What a guided model may know at the start of a rollout: the G-buffers and cameras of the real
    context frames, the intrinsics, and (for engine-in-the-loop models only) the worlds themselves."""
    from ..data import make_world, to_tensor
    if "gbuf" not in test:
        raise ValueError("guided models need test episodes recorded with G-buffers (record(..., gbuffer=True))")
    seeds = np.atleast_1d(np.asarray(test["seeds"])[idx])
    acts = np.asarray(test["actions"])[idx, : ctx - 1]
    res = test["frames"].shape[2]

    def worlds():
        out = []
        for s, seq in zip(seeds, acts):
            w = make_world(str(test["world"]), int(s), res)
            for a in seq:
                w.move(int(a))
            out.append(w)
        return out

    return {"gbuf": to_tensor(test["gbuf"][idx, :ctx], device),
            "cams": torch.from_numpy(np.asarray(test["cams"][idx, :ctx], np.float32)).to(device),
            "camera": np.asarray(test["camera"], np.float32), "worlds": worlds}


def shader_batch(w: dict, device, camera, gvae: VAE | None = None, p_gvae=0.5, p_nominal=0.3, p_drop=0.15):
    """One training batch for the shader from 2-frame windows, with the corruptions it meets at test time:
    G-buffers that went through the G-VAE (what guided-dream hands it), a blurred / noisy history (its own
    1-step output), nominal camera motion that ignores walls, and no history at all (first frame)."""
    from ..data import to_tensor
    x = to_tensor(w["frames"], device)                 # (B, 2, 3, H, W)
    g = to_tensor(w["gbuf"], device)                   # (B, 2, 7, H, W)
    cams = torch.from_numpy(np.asarray(w["cams"], np.float32)).to(device)
    b = x.shape[0]
    prev, target, g_prev, g_now = x[:, 0], x[:, 1], g[:, 0], g[:, 1]
    if gvae is not None:
        with torch.no_grad():
            pick = torch.rand(b, device=device) < p_gvae
            if pick.any():
                mu = gvae.encode(g_now[pick])[0]
                g_now = g_now.clone()
                g_now[pick] = gvae.decode(mu + 0.05 * torch.randn_like(mu)).clamp(-1, 1)
    blur = torch.rand(b, 1, 1, 1, device=device) < 0.5
    hist = torch.where(blur, F.avg_pool2d(prev, 3, 1, 1, count_include_pad=False), prev)
    hist = hist + 0.05 * torch.rand(b, 1, 1, 1, device=device) * torch.randn_like(hist)
    cam_new = cams[:, 1]
    nominal = torch.rand(b, device=device) < p_nominal
    if nominal.any():
        guess = advance(cams[:, 0], torch.from_numpy(np.asarray(w["actions"])[:, 0]).to(device), camera)
        cam_new = torch.where(nominal[:, None], guess, cam_new)
    warped, valid = backward_warp(hist, depth_from_g(g_now), cam_new, cams[:, 0], camera, depth_from_g(g_prev))
    keep = (torch.rand(b, 1, 1, 1, device=device) > p_drop).float()
    return target, g_now, warped * keep, valid * keep
