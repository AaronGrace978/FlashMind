"""The Godot client against the reference server (World3D behind the Godot wire protocol).

These check the client, the protocol and the plumbing (data recording, gates3d world
re-creation); the Godot project itself is checked by `godot --path godot -- --selftest`.
"""
import numpy as np
import pytest

from flashmind import godot_env
from flashmind.data import record
from flashmind.godot_env import GodotClient, GodotError, GodotWorld
from flashmind.sim import StickyPolicy
from flashmind.sim3d import World3D, same_pose


@pytest.fixture(scope="module")
def addr():
    srv = godot_env.serve_reference(port=0, background=True)
    a = f"127.0.0.1:{srv.server_address[1]}"
    import os
    old = os.environ.get("FLASHMIND_GODOT")
    os.environ["FLASHMIND_GODOT"] = a
    yield a
    srv.shutdown()
    if old is None:
        os.environ.pop("FLASHMIND_GODOT", None)
    else:
        os.environ["FLASHMIND_GODOT"] = old


def test_client_matches_world3d_step_for_step(addr):
    g, w = GodotWorld(4, res=32, client=GodotClient(addr)), World3D(4, res=32)
    assert same_pose(g.pose(), w.pose())
    assert np.array_equal(g.render(), w.render())
    p = StickyPolicy(np.random.default_rng(0))
    for _ in range(40):
        a = p()
        assert np.array_equal(g.step(a), w.step(a))
        assert same_pose(g.pose(), w.pose())
        assert np.array_equal(g.collected, w.collected)


def test_clone_is_independent_and_render_pose_does_not_move(addr):
    g = GodotWorld(2, res=32, client=GodotClient(addr))
    start = g.pose()
    t = g.clone()
    for _ in range(3):
        t.step(4)
    assert same_pose(g.pose(), start) and not same_pose(t.pose(), start)
    img = g.render(t.pose())
    assert np.array_equal(img, t.render())
    assert same_pose(g.pose(), start)


def test_record_and_gates3d_recreate_godot_worlds(addr):
    from flashmind import gates3d
    data = record([7, 8], steps=6, world="godot", res=32, workers=1)
    assert data["frames"].shape == (2, 7, 32, 32, 3) and str(data["world"]) == "godot"
    ref = record([7, 8], steps=6, world="3d", res=32, workers=1)
    assert np.array_equal(data["frames"], ref["frames"])
    w = gates3d._world(7, data)
    assert isinstance(w, GodotWorld)
    hit, err, dh = gates3d.probe(data["frames"][0, 0], w)
    assert hit and err == 0 and dh == 0


def test_server_errors_are_reported():
    srv = godot_env.serve_reference(port=0, background=True)
    c = GodotClient(f"127.0.0.1:{srv.server_address[1]}")
    with pytest.raises(GodotError):
        c.call("explode", seed=1, res=32)
    assert c.call("hello")[0]["ok"]                     # the connection survives an error
    srv.shutdown()


def test_missing_server_says_how_to_start_one():
    with pytest.raises(GodotError, match="--server"):
        GodotClient("127.0.0.1:1")


def test_recorded_evaluation_needs_no_engine(tmp_path):
    """Scores and pictures from recordings alone (what the Colab notebook runs for Godot data)."""
    import torch
    from flashmind.models import CopyLast
    from flashmind.recorded import dreams_recorded, evaluate_recorded, results_table
    data = record([2_000_000, 2_000_001], steps=12, world="3d", res=32, workers=1)
    r = evaluate_recorded([CopyLast()], data, ctx=4, device=torch.device("cpu"), horizons=(1, 4, 8))
    cl = r["copy-last"]
    assert cl["mse@8"] >= 0 and abs(cl["action_gap@8"]) < 1e-9      # copy-last ignores actions entirely
    assert "copy-last" in results_table(r, "meta")
    png, gif = dreams_recorded([CopyLast()], data, 4, torch.device("cpu"), tmp_path, steps=8)
    assert png.exists() and gif.exists()
