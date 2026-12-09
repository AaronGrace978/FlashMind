"""3D guidance: G-buffers, reprojection, and the guided models running through the gates."""
import numpy as np
import torch

from flashmind import gates3d
from flashmind.data import TEST_SEED0, record, to_tensor
from flashmind.guidance import SKY, advance, backward_warp, depth_from_g
from flashmind.models import EngineCheap, EngineShaderModel, GuidedDreamModel, NeuralShader, VAE
from flashmind.models.guided import shader_batch
from flashmind.models.latent_gru import LatentGRUCore
from flashmind.sim3d import World3D


def test_gbuffer_layout():
    w = World3D(3)
    g = w.render_gbuffer()
    assert g.shape == (64, 64, 7) and g.dtype == np.uint8
    assert (g[0, :, 6] == SKY).mean() > 0.5                           # the top row is mostly sky: infinitely far
    assert (g[-1, :, 6] < SKY).all()                                  # bottom row is ground, close by
    n = g[-1, :, 3:6].astype(np.float32) / 127.5 - 1
    assert np.allclose(n.mean(0), [0, 1, 0], atol=0.05)              # flat ground faces up


def _mse(a, b, m):
    return float((((a - b) ** 2) * m).sum() / m.sum() / 3)


def test_reprojection_lines_up_the_previous_frame():
    w = World3D(3)
    K = World3D.intrinsics()
    for a in (1, 4, 3):
        f0, g0, c0 = w.render(), w.render_gbuffer(), w.camera()
        w.step(a)
        f1, g1, c1 = w.render(), w.render_gbuffer(), w.camera()
        assert torch.allclose(advance(torch.tensor([c0]), torch.tensor([a]), K), torch.tensor([c1]), atol=1e-4)
        g0t, g1t = to_tensor(g0[None], "cpu"), to_tensor(g1[None], "cpu")
        f0t, f1t = to_tensor(f0[None], "cpu"), to_tensor(f1[None], "cpu")
        warped, valid = backward_warp(f0t, depth_from_g(g1t), torch.tensor([c1]), torch.tensor([c0]), K, depth_from_g(g0t))
        assert valid.mean() > 0.5
        assert _mse(warped, f1t, valid) < 0.25 * _mse(f0t, f1t, valid)   # far better than not moving


def _tiny_models():
    torch.manual_seed(0)
    shader = NeuralShader(ch=(8, 16, 16), emb=16).eval()
    return [GuidedDreamModel(VAE(in_ch=7, ch=16), LatentGRUCore(ch=16, hidden=16, emb=16), shader).eval(),
            EngineShaderModel(shader).eval(), EngineCheap()]


def test_guided_models_run_through_the_gates():
    test = record(range(TEST_SEED0, TEST_SEED0 + 2), 3 + 4, "3d", 64, workers=1, gbuffer=True)
    assert test["gbuf"].shape == (2, 8, 64, 64, 7) and test["cams"].shape == (2, 8, 4)
    for m in _tiny_models():
        r = gates3d.rollout_gate(m, test, 4, "cpu", horizons=(1, 4))
        assert 0 <= r["pos_hit@4"] <= 1
    r = gates3d.rollout_gate(EngineCheap(), test, 4, "cpu", horizons=(1,))
    assert r["mse@1"] > 0                                            # the cheap colour is not the real frame


def test_shader_batch_and_loss():
    data = record(range(2), 3, "3d", 64, workers=1, gbuffer=True)
    w = {"frames": data["frames"][:, :2], "gbuf": data["gbuf"][:, :2], "cams": data["cams"][:, :2],
         "actions": data["actions"][:, :1]}
    target, g, hist, valid = shader_batch(w, "cpu", data["camera"], VAE(in_ch=7, ch=16))
    shader = NeuralShader(ch=(8, 16, 16), emb=16)
    loss = shader.loss(target, g, hist, valid)
    loss.backward()
    assert torch.isfinite(loss)
    assert shader(g, hist, valid).shape == target.shape
