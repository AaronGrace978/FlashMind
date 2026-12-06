import os

import numpy as np
import pytest

from flashmind import data


def _frames(n, blank):
    rng = np.random.default_rng(0)
    f = rng.integers(0, 256, (n, 8, 8, 3), dtype=np.uint8)
    f[:blank] = 0
    return f


def test_blank_share_counts_flat_frames():
    assert data.blank_share(_frames(100, 0)) == 0.0
    assert data.blank_share(_frames(100, 30)) == pytest.approx(0.3)
    flat = np.full((10, 8, 8, 3), 120, np.uint8)            # one flat colour is blank too
    assert data.blank_share(flat) == 1.0


def test_check_frames_raises_on_blank_data():
    data.check_frames(_frames(100, 2), "ok")                # a few dark frames are fine
    with pytest.raises(data.BlankFramesError, match="blank"):
        data.check_frames(_frames(100, 100), "chunk", data.STALE)


def test_record_checked_falls_back_to_cpu(monkeypatch):
    calls = []

    def fake_record(seeds, steps, world, res, **kw):
        calls.append(os.environ.get("FLASHMIND_GL_ROUTE"))
        blank = 4 if os.environ.get("FLASHMIND_GL_ROUTE") != "cpu" else 0
        return {"frames": _frames(4, blank)}

    monkeypatch.setattr(data, "record", fake_record)
    monkeypatch.setenv("FLASHMIND_GL_ROUTE", "gpu-vulkan")
    out = data.record_checked([1], 3, "webgl:hd:all", 8)
    assert calls == ["gpu-vulkan", "cpu"]
    assert data.blank_share(out["frames"]) == 0.0


def test_saved_blank_chunk_stops_the_run(tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    f = _frames(2, 2)[None].repeat(3, 0)                    # 3 episodes of blank frames
    np.savez(parts / "val_01000000_3_1.npz", frames=f, actions=np.zeros((3, 1)), states=np.zeros((3, 2, 3)),
             seeds=np.arange(3), world="webgl:hd:all")
    with pytest.raises(data.BlankFramesError, match="Delete this data folder"):
        data.make_splits(tmp_path, train=3, val=3, steps=1, world="webgl:hd:all", res=8, chunk=100)
