"""Players that generate training data. What the player does decides what the model can learn.

* sticky    the original random player: keeps one action, sometimes retraces its steps
* explorer  covers ground: mostly forward, turns away when blocked, so walls and water
            show up as "pressed forward, nothing happened" as well as being avoided
* revisit   walks out and comes back the exact way (opposite actions, reverse order):
            the round-trip memory the gates test, shown on purpose
* look      turns on the spot: full sweeps and look-backs (turn k, turn back k), the
            3D memory test (look_back) as training data
* mixed     one of the above per episode, chosen from the seed (default weights below)

Every policy is deterministic given its rng and sees only what a player would: after
each step it is told whether the pose changed (`observe`). Works for every world; in
the 2D world "turns" are the left/right moves.
"""
from __future__ import annotations

import numpy as np

from .sim import N_ACTIONS, OPPOSITE, StickyPolicy

POLICIES = ("sticky", "explorer", "revisit", "look", "mixed")
MIX = {"sticky": 0.35, "explorer": 0.25, "revisit": 0.25, "look": 0.15}
FIRST_PERSON = ("3d", "godot")


class _Policy:
    name = "?"

    def observe(self, action: int, moved: bool) -> None:
        pass


class Sticky(_Policy):
    name = "sticky"

    def __init__(self, rng: np.random.Generator, world: str):
        self.p = StickyPolicy(rng)

    def __call__(self) -> int:
        return self.p()


class Explorer(_Policy):
    """Forward runs with occasional turns; after a blocked move, turn away for a few steps."""
    name = "explorer"

    def __init__(self, rng: np.random.Generator, world: str):
        self.rng, self.fp = rng, world in FIRST_PERSON
        self.queue: list[int] = []
        self.heading = int(rng.integers(1, N_ACTIONS))           # 2D: the direction being walked

    def _turn(self, lo: int, hi: int) -> list[int]:
        return [int(self.rng.choice([3, 4]))] * int(self.rng.integers(lo, hi))

    def __call__(self) -> int:
        if self.queue:
            return self.queue.pop(0)
        r = self.rng.random()
        if self.fp:
            if r < 0.07:
                self.queue = self._turn(1, 5)
                return self.queue.pop(0)
            if r < 0.09:
                return 0
            if r < 0.11:
                return 2
            return 1
        if r < 0.1:
            self.heading = int(self.rng.integers(1, N_ACTIONS))
        return 0 if r > 0.98 else self.heading

    def observe(self, action, moved):
        if action != 0 and not moved and action in ((1, 2) if self.fp else (1, 2, 3, 4)):
            if self.fp:
                self.queue = self._turn(3, 9)                     # look for a way round
            else:
                self.heading = int(self.rng.choice([a for a in range(1, N_ACTIONS) if a != action]))


class Revisit(_Policy):
    """Walk out 4-24 steps, pause, then undo every step in reverse. Repeat."""
    name = "revisit"

    def __init__(self, rng: np.random.Generator, world: str):
        self.rng, self.fp = rng, world in FIRST_PERSON
        self.queue: list[int] = []

    def _plan(self) -> list[int]:
        n = int(self.rng.integers(4, 25))
        out, a = [], int(self.rng.integers(1, N_ACTIONS))
        for _ in range(n):
            if self.rng.random() < (0.3 if self.fp else 0.2):
                a = int(self.rng.integers(1, N_ACTIONS))
            out.append(a)
        pause = [0] * int(self.rng.integers(0, 3))
        return out + pause + [OPPOSITE[a] for a in reversed(out)]

    def __call__(self) -> int:
        if not self.queue:
            self.queue = self._plan()
        return self.queue.pop(0)


class Look(_Policy):
    """Turn on the spot (full sweeps, look-backs of 2-8 turns), with short walks in between."""
    name = "look"

    def __init__(self, rng: np.random.Generator, world: str):
        self.rng, self.fp = rng, world in FIRST_PERSON
        self.queue: list[int] = []

    def _plan(self) -> list[int]:
        r = self.rng.random()
        turn = int(self.rng.choice([3, 4]))
        if r < 0.25:
            return [turn] * 16                                     # a full turn: back where it started
        if r < 0.75:
            k = int(self.rng.integers(2, 9))                       # look away and back (8 = about-face)
            return [turn] * k + [0] * int(self.rng.integers(0, 3)) + [OPPOSITE[turn]] * k
        walk = 1 if self.fp else int(self.rng.integers(1, N_ACTIONS))
        return [walk] * int(self.rng.integers(2, 8))

    def __call__(self) -> int:
        if not self.queue:
            self.queue = self._plan()
        return self.queue.pop(0)


_BY_NAME = {p.name: p for p in (Sticky, Explorer, Revisit, Look)}


def make(name: str, seed: int, world: str) -> _Policy:
    """The player for one episode. `sticky` reproduces the original recorder exactly."""
    if name == "mixed":
        pick = np.random.default_rng(seed + 9_999_991)
        names = list(MIX)
        name = names[int(pick.choice(len(names), p=np.array(list(MIX.values())) / sum(MIX.values())))]
    if name not in _BY_NAME:
        raise ValueError(f"unknown policy {name!r}, expected one of {POLICIES}")
    return _BY_NAME[name](np.random.default_rng(seed + 7_777_777), world)


def policy_id(name: str) -> int:
    return list(_BY_NAME).index(name)


def policy_name(i: int) -> str:
    return list(_BY_NAME)[int(i)]
