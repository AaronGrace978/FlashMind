import numpy as np
import torch

from flashmind import gates3d
from flashmind.data import TEST_SEED0, record
from flashmind.models import CopyLast
from flashmind.sim import OPPOSITE, StickyPolicy
from flashmind.sim3d import HEADINGS, World3D, same_pose


def test_worlds_are_deterministic_per_seed():
    a, b = World3D(5), World3D(5)
    assert np.array_equal(a.render(), b.render())
    assert not np.array_equal(a.render(), World3D(6).render())


def test_every_action_is_undone_by_its_opposite():
    w = World3D(3)
    start = w.pose()
    for a in (3, 4):
        w.step(a)
        w.step(OPPOSITE[a])
        assert same_pose(w.pose(), start)
    for _ in range(HEADINGS):
        w.step(4)
    assert same_pose(w.pose(), start)                       # a full turn comes back


def test_water_and_trees_block_and_clone_is_independent():
    w = World3D(1)
    blocked = 0
    for seed in range(40):
        p = StickyPolicy(np.random.default_rng(seed))
        t = w.clone()
        for _ in range(60):
            a = p()
            before = t.pose()
            t.step(a)
            if a in (1, 2) and same_pose(before, t.pose()):
                blocked += 1
    assert blocked > 0
    twin = w.clone()
    twin.step(1)
    twin.step(4)
    assert not same_pose(twin.pose(), w.pose())


def test_gems_stay_collected():
    w = World3D(2)
    gx, gy = w.gems[0]
    w.state.x, w.state.y = gx, gy
    w.step(0)
    assert w.collected[0]
    w.step(3)
    w.step(4)
    assert w.collected[0]


def test_probe_finds_exact_pose_on_real_frames():
    for seed in range(4):
        w = World3D(seed)
        policy = StickyPolicy(np.random.default_rng(seed))
        for _ in range(20):
            prev = w.clone()
            frame = w.step(policy())
            hit, dist, dh = gates3d.probe(frame, w, extras=[prev])
            assert hit and dist == 0 and dh == 0


def test_renders_at_128():
    assert World3D(0, res=128).render().shape == (128, 128, 3)


def test_copy_last_cannot_pass_control_or_look_back():
    dev = torch.device("cpu")
    test = record(range(TEST_SEED0, TEST_SEED0 + 3), 3 + 64, world="3d", workers=1)
    model = CopyLast()
    control = gates3d.control_gate(model, test, 4, dev)
    assert control["control_acc"] <= 0.5
    memory = gates3d.memory_gate(model, test, 4, dev, distances=(4,), turns=(4,))
    assert memory["look_back@4"] == 0.0
    assert memory.get("round_trip@4", 0.0) == 0.0
