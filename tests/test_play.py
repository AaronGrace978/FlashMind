import torch

from flashmind.models import VAE
from flashmind.models.latent_gru import LatentGRUCore
from flashmind.play import Session


def test_play_session_on_untrained_models(tmp_path):
    torch.save({"state": VAE().state_dict()}, tmp_path / "vae.pt")
    torch.save({"state": LatentGRUCore().state_dict()}, tmp_path / "core.pt")
    s = Session(tmp_path, "3d", res=64, device=torch.device("cpu"))
    assert [m.name for m in s.models] == ["latent-gru"]
    for key in ("forward", "turn left", "turn right", "back", "stay"):
        s.press(key)
    assert s.steps == 5
    assert s.dreams["latent-gru"].shape == (64, 64, 3)
    assert s.picture().size[0] > 2 * 256
    s.next_world()
    assert s.steps == 0


def test_play_with_only_copy_last(tmp_path):
    s = Session(tmp_path, "3d", res=64, models=["copy-last"], device=torch.device("cpu"))
    start = s.dreams["copy-last"].copy()
    s.press("forward")
    assert (s.dreams["copy-last"] == start).all()          # copy-last never moves
