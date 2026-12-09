import torch

from flashmind.models.diffusion import UNet, diffusion_loss, DiffusionWorldModel
from flashmind.models.latent_gru import LatentGRUCore, fit_warps, warp
from flashmind.models.vae import VAE


def test_fit_warps_recovers_a_pan_and_leaves_stay_alone():
    torch.manual_seed(0)
    z = torch.nn.functional.avg_pool2d(torch.randn(64, 4, 32, 32), 2)    # smooth 16x16 latents
    shift = 3 * 2.0 / 16                                                  # three latent cells to the side
    true = torch.tensor([[0.0, 0.0, 0.0], [0.0, shift, 0.0]])
    actions = torch.tensor([0, 4] * 32)                                   # stay, turn right
    p = torch.zeros(64, 3)
    p[actions == 4] = true[1]
    z_next = warp(z, p)
    w = fit_warps(z, z_next, actions)
    assert torch.allclose(w[0], torch.zeros(3))
    assert abs(w[4, 1].item() - shift) < 1e-4 and abs(w[4, 2].item()) < 1e-4


def test_new_models_run_one_step():
    vae, core = VAE(), LatentGRUCore()
    x = torch.rand(2, 3, 64, 64) * 2 - 1
    z = vae.encode(x)[0]
    out, h = core(z, core.init_hidden(z), torch.tensor([3, 4]))
    assert out.shape == z.shape and vae.decode(out).shape == x.shape
    net = UNet(ctx=2)
    loss = diffusion_loss(net, x, torch.cat([x, x], 1), torch.tensor([1, 2]))
    assert torch.isfinite(loss)
    m = DiffusionWorldModel(net, 2, steps=1)
    m.start(torch.stack([x, x], 1), torch.zeros(2, 1, dtype=torch.long))
    assert m.step(torch.tensor([0, 1])).shape == x.shape
