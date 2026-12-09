"""3D guidance: the cheap G-buffer a renderer hands the neural shader, and the camera maths around it.

A G-buffer frame is uint8 (H, W, 7), the same layout for every world:

    0:3  cheap colour   flat or Lambert-lit albedo with no shadows, fog or textures
                        (World3D: albedo x N.L; FlashMind Worlds: the low-poly look)
    3:6  view normal    camera space (x right, y up, z towards the camera), stored as n * 0.5 + 0.5
    6    depth          distance along the view axis, log-encoded in 0..254; 255 is sky (infinitely far)

Every recorded frame also has a camera pose `cams[t] = (gx, gy, height, yaw)` on the ground map
(gx, gy wrap at `map`, yaw in radians, forward = (cos yaw, sin yaw), right = (-sin yaw, cos yaw)),
and every world kind one set of intrinsics `camera = [f/res, cx/res, cy/res, pitch, step, map]`.
With depth + two poses, any pixel of the new frame can be found in the previous one: that is the
motion-vector / reprojection step of DLSS, done here by `backward_warp`.

Everything in this file is world-independent, runs on CPU or GPU, and uses only ops that export to
ONNX (grid_sample is opset 16), so the same code can sit in front of the shader in the desktop app.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

G_CH = 7
ZN, ZF = 0.5, 400.0            # depth code range in world units: 0 -> ZN, 254 -> ZF, 255 -> sky
SKY = 255
SKY_Z = 1e4                    # sky depth used for reprojection (translation then does nothing)
_LOG = math.log(ZF / ZN)


# ---- encoding (numpy, used by the renderers) ---------------------------------------------------
def encode_depth(z: np.ndarray) -> np.ndarray:
    """Metric view depth (inf = sky) -> uint8 code."""
    z = np.asarray(z, np.float64)
    code = np.round(np.clip(np.log(np.maximum(z, 1e-6) / ZN) / _LOG, 0, 1) * 254)
    return np.where(np.isfinite(z), code, SKY).astype(np.uint8)


def encode_normal(n: np.ndarray) -> np.ndarray:
    return np.round(np.clip(np.asarray(n, np.float32) * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)


def pack(cheap: np.ndarray, normal: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """cheap (H, W, 3) 0-255, normal (H, W, 3) unit, depth (H, W) metric -> uint8 (H, W, 7)."""
    return np.concatenate([np.clip(np.round(cheap), 0, 255).astype(np.uint8), encode_normal(normal),
                           encode_depth(depth)[..., None]], -1)


# ---- decoding (torch, used by the models) ------------------------------------------------------
def depth_from_g(g: torch.Tensor) -> torch.Tensor:
    """G-buffer tensor (B, 7, H, W) in [-1, 1] -> metric depth (B, 1, H, W), sky = SKY_Z."""
    code = (g[:, 6:7].float() + 1) * 127.5
    z = ZN * torch.exp(code.clamp(0, 254) / 254 * _LOG)
    return torch.where(code > 254.5, torch.full_like(z, SKY_Z), z)


def _basis(yaw: torch.Tensor, pitch: float):
    """Camera axes on the ground map (gx, gy, up) for each yaw: right, up, forward, each (B, 3)."""
    c, s, z = torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    right = torch.stack([-s, c, z], -1)
    fwd = torch.stack([cp * c, cp * s, z - sp], -1)            # pitched down by `pitch`
    up = torch.stack([sp * c, sp * s, z + cp], -1)
    return right, up, fwd


def backward_warp(prev: torch.Tensor, depth_new: torch.Tensor, cam_new: torch.Tensor, cam_prev: torch.Tensor,
                  camera, prev_depth: torch.Tensor | None = None, tol: float = 0.15):
    """Find every pixel of the new frame in the previous one and fetch its colour.

    prev (B, C, H, W), depth_new (B, 1, H, W) metric, cams (B, 4) = (gx, gy, height, yaw),
    camera = [f/res, cx/res, cy/res, pitch, step, map]. Returns (warped (B, C, H, W), valid (B, 1, H, W)):
    valid is 0 off-screen and, when prev_depth is given, where the point was hidden (disocclusion).
    """
    b, _, h, w = prev.shape
    f, cx, cy, pitch, _, size = (float(v) for v in camera)
    f, cx, cy = f * w, cx * w, cy * h
    dev = prev.device
    v, u = torch.meshgrid(torch.arange(h, device=dev) + 0.5, torch.arange(w, device=dev) + 0.5, indexing="ij")
    z = depth_new[:, 0].float()                                                  # (B, H, W)
    x, y = (u - cx) / f * z, -(v - cy) / f * z
    rn, un, fn = _basis(cam_new[:, 3].float(), pitch)
    rp, up, fp = _basis(cam_prev[:, 3].float(), pitch)
    d = (cam_new[:, :3] - cam_prev[:, :3]).float()
    d[:, :2] = (d[:, :2] + size / 2) % size - size / 2                             # the map wraps
    p = (x[..., None] * rn[:, None, None] + y[..., None] * un[:, None, None] + z[..., None] * fn[:, None, None]
         + d[:, None, None])                                                     # in the previous camera's frame
    xp, yp, zp = ((p * a[:, None, None]).sum(-1) for a in (rp, up, fp))
    zp_safe = zp.clamp_min(1e-3)
    gu, gv = cx + f * xp / zp_safe, cy - f * yp / zp_safe
    grid = torch.stack([gu / w * 2 - 1, gv / h * 2 - 1], -1)
    warped = F.grid_sample(prev.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    valid = (zp > 0.1) & (grid.abs() <= 1).all(-1)
    if prev_depth is not None:
        seen = F.grid_sample(prev_depth.float(), grid, mode="nearest", padding_mode="border", align_corners=False)[:, 0]
        a, c = zp.clamp(max=ZF), seen.clamp(max=ZF)
        valid &= (a - c).abs() <= tol * torch.maximum(a, c)
    valid = valid[:, None].to(prev.dtype)
    return warped.to(prev.dtype) * valid, valid


def advance(cams: torch.Tensor, actions: torch.Tensor, camera) -> torch.Tensor:
    """Nominal camera after each action (0 stay, 1 forward, 2 back, 3 left, 4 right; 16 headings).
    It ignores walls and terrain height: a dreaming model only uses it to line up its own history."""
    step, size = float(camera[4]), float(camera[5])
    out = cams.clone().float()
    yaw = out[:, 3]
    sign = (actions == 1).float() - (actions == 2).float()
    out[:, 0] = (out[:, 0] + sign * step * torch.cos(yaw)) % size
    out[:, 1] = (out[:, 1] + sign * step * torch.sin(yaw)) % size
    out[:, 3] = yaw + (2 * math.pi / 16) * ((actions == 4).float() - (actions == 3).float())
    return out
