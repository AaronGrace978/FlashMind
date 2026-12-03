import numpy as np

from flashmind.probe import estimate_position, wrapped_distance
from flashmind.sim import MAP, STEP, DinoWorld, StickyPolicy


def test_worlds_are_deterministic_per_seed():
    a, b = DinoWorld(5), DinoWorld(5)
    assert np.array_equal(a.render(), b.render())
    assert not np.array_equal(a.render(), DinoWorld(6).render())


def test_water_blocks_and_clone_is_independent():
    w = DinoWorld(1)
    ys, xs = np.nonzero(w.water)
    # stand right next to water, facing it
    for y, x in zip(ys, xs):
        if not w.water[y, (x - STEP) % MAP]:
            w.state.x, w.state.y = (x - STEP) % MAP, y
            break
    twin = w.clone()
    before = (twin.state.x, twin.state.y)
    twin.step(4)
    assert (twin.state.x, twin.state.y) == before          # blocked by water
    twin.step(3)
    assert (w.state.x, w.state.y) == before                  # original untouched


def test_gems_stay_collected():
    w = DinoWorld(2)
    gx, gy = w.gems[0]
    w.state.x, w.state.y = gx, gy
    w.step(0)
    assert w.collected[0]
    w.step(1)
    w.step(2)
    assert w.collected[0]


def test_probe_finds_exact_position_on_real_frames():
    for seed in range(5):
        w = DinoWorld(seed)
        policy = StickyPolicy(np.random.default_rng(seed))
        for _ in range(20):
            start = (w.state.x, w.state.y)
            frame = w.step(policy())
            est, _ = estimate_position(frame, w.composite(), start[0], start[1], 3 * STEP + 8)
            assert wrapped_distance(est, (w.state.x, w.state.y)) == 0
