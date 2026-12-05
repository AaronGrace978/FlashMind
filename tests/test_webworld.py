"""The WebGL worlds as a training world. Skipped where Playwright or a browser is missing."""
import numpy as np
import pytest

pytest.importorskip("playwright")
from flashmind import webworld  # noqa: E402
from flashmind.webworld import WebWorld  # noqa: E402


@pytest.fixture(scope="module")
def world():
    try:
        return WebWorld(3, res=32, look="lowpoly")
    except Exception as e:  # no browser here
        pytest.skip(f"browser unavailable: {e}")


def test_parse():
    assert webworld.parse("webgl:paper:jungle,snow") == ("paper", ("jungle", "snow"))
    assert webworld.parse("webgl")[0] == "hd"
    with pytest.raises(ValueError):
        webworld.parse("webgl:oil:all")


def test_render_is_deterministic(world):
    a, b = world.render(), world.render()
    assert a.shape == (32, 32, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b) and a.std() > 5


def test_turns_undo_and_frames_change(world):
    w = world.clone()
    f0 = w.render()
    w.move(4)
    assert not np.array_equal(f0, w.render())
    w.move(3)
    assert np.array_equal(f0, w.render())


def test_probe_is_exact_on_real_frames(world):
    from flashmind.gates3d import probe
    w = world.clone()
    for a in (1, 1, 4, 1):
        w.move(a)
    hit, dist, dh = probe(w.render(), w)
    assert hit and dist == 0 and dh == 0
