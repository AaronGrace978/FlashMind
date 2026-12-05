"""FlashMind Worlds (web/world.html) as a training world.

Python owns the state (position, heading, gems) and applies the same rules as the page:
water and obstacles block a move, gems are picked up within reach, the map wraps.
Headless Chrome only draws: given exact poses, the page returns the frames in the chosen look
(HD, low-poly, cel, paper or comic). Because the state lives here, the training data and the
gates always agree on where the camera is, and a frame can be re-rendered exactly for the probe.

World ids look like "webgl:<look>:<biomes>", e.g. "webgl:hd:all" or "webgl:paper:jungle,snow".
The biome of a world is biomes[seed % len(biomes)], so every split mixes all chosen biomes.
"""
from __future__ import annotations

import atexit
import base64
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

W = 256.0          # map size (wraps)
CELL, N = 2, 128   # height grid
WATER = 2.4
STEP = 1.6         # world units per forward/back move
HEADINGS = 16
GEM_R = 1.6
TIME = 12.0        # frozen animation time: wind, clouds and water hold still, so frames depend only on the pose
KINDS = ("jungle", "desert", "city", "snow", "volcano", "autumn", "alien", "island")
LOOKS = ("hd", "lowpoly", "cel", "paper", "comic")
HTML = Path(os.environ.get("FLASHMIND_WORLD_HTML", Path(__file__).resolve().parents[1] / "web" / "world.html"))
CHROME_ARGS = os.environ.get("FLASHMIND_CHROME_ARGS",
                             "--use-angle=swiftshader --enable-unsafe-swiftshader --ignore-gpu-blocklist").split()


def parse(world_id: str):
    parts = world_id.split(":")
    look = parts[1] if len(parts) > 1 and parts[1] else "hd"
    biomes = tuple(KINDS) if len(parts) < 3 or parts[2] in ("", "all") else tuple(parts[2].split(","))
    if look not in LOOKS:
        raise ValueError(f"unknown look {look!r}, expected one of {LOOKS}")
    for b in biomes:
        if b not in KINDS:
            raise ValueError(f"unknown biome {b!r}, expected some of {KINDS}")
    return look, biomes


def world_id(look: str = "hd", biomes: str = "all") -> str:
    return f"webgl:{look}:{biomes}"


# ---- one headless browser per process ----------------------------------------------------------
_BROWSER = None


def _page():
    global _BROWSER
    if _BROWSER is not None and _BROWSER[3] != os.getpid():   # inherited from a parent process: not ours to use
        _BROWSER = None
        _rules.cache_clear()
    if _BROWSER is None:
        from playwright.sync_api import sync_playwright
        if not HTML.exists():
            raise FileNotFoundError(f"world page not found: {HTML}")
        pw = sync_playwright().start()
        exe = os.environ.get("FLASHMIND_CHROME")             # optional: a Chromium binary to use instead of Playwright's
        browser = pw.chromium.launch(args=CHROME_ARGS, **({"executable_path": exe} if exe else {}))
        page = browser.new_page(viewport={"width": 256, "height": 256})
        page.goto(HTML.as_uri() + "?headless")
        page.wait_for_function("window.FM && window.FM.ready", timeout=120_000)
        _BROWSER = (pw, browser, page, os.getpid())
        atexit.register(_close)
    return _BROWSER[2]


def _close():
    global _BROWSER
    if _BROWSER is not None and _BROWSER[3] == os.getpid():
        try:
            _BROWSER[1].close()
            _BROWSER[0].stop()
        except Exception:
            pass
    _BROWSER = None


@lru_cache(maxsize=64)
def _rules(kind: str, seed: int) -> dict:
    d = _page().evaluate("([k, s]) => FM.load(k, s)", [kind, seed])
    circles = np.array(d["circles"], np.float64).reshape(-1, 3)
    boxes = np.array(d["boxes"], np.float64).reshape(-1, 4)
    return {"h": np.array(d["h"], np.float64).reshape(N, N), "circles": circles, "boxes": boxes,
            "gems": np.array(d["gems"], np.float64).reshape(-1, 2), "liquid": d["liquid"], "spawn": d["spawn"]}


def render_poses(kind: str, seed: int, look: str, res: int, poses, chunk: int = 128) -> np.ndarray:
    """poses: [(x, z, heading, collected_bool_array)] -> uint8 (n, res, res, 3)."""
    out = []
    page = _page()
    for i in range(0, len(poses), chunk):
        batch = [[float(x), float(z), int(h), ",".join(map(str, np.flatnonzero(c)))] for x, z, h, c in poses[i:i + chunk]]
        b64 = page.evaluate("([k, s, l, r, p, t]) => FM.render(k, s, l, r, p, t)", [kind, seed, look, res, batch, TIME])
        out.append(np.frombuffer(base64.b64decode(b64), np.uint8).reshape(len(batch), res, res, 3))
    return np.concatenate(out)


def _wrap(d):
    return ((d % W) + W * 1.5) % W - W / 2


class WebWorld:
    """Same interface as World3D: step, clone, pose, render, collected, seed, res."""

    STEP = STEP

    def __init__(self, seed: int, res: int = 64, look: str = "hd", biomes=KINDS):
        self.seed, self.res, self.look = int(seed), int(res), look
        self.kind = biomes[self.seed % len(biomes)]
        self.rules = _rules(self.kind, self.seed)
        x, z, h = self.rules["spawn"]
        self.x, self.z, self.heading = float(x), float(z), int(h)
        self.collected = np.zeros(len(self.rules["gems"]), bool)
        self._collect()

    # --- rules (a port of act/isBlocked/collect in web/world.html) ---
    def height_at(self, x, z):
        h = self.rules["h"]
        gx, gz = x / CELL, z / CELL
        ix, iz = math.floor(gx), math.floor(gz)
        fx, fz = gx - ix, gz - iz
        at = lambda i, k: h[k % N, i % N]
        return (at(ix, iz) * (1 - fx) + at(ix + 1, iz) * fx) * (1 - fz) + (at(ix, iz + 1) * (1 - fx) + at(ix + 1, iz + 1) * fx) * fz

    def blocked(self, x, z) -> bool:
        r = self.rules
        if r["liquid"] != "none" and self.height_at(x, z) < WATER + 0.15:
            return True
        c = r["circles"]
        if len(c) and np.any(np.hypot(_wrap(c[:, 0] - x), _wrap(c[:, 1] - z)) < c[:, 2]):
            return True
        b = r["boxes"]
        return bool(len(b) and np.any((np.abs(_wrap(x - b[:, 0])) < b[:, 2]) & (np.abs(_wrap(z - b[:, 1])) < b[:, 3])))

    def _collect(self):
        g = self.rules["gems"]
        if len(g):
            self.collected |= np.hypot(_wrap(g[:, 0] - self.x), _wrap(g[:, 1] - self.z)) < GEM_R

    def move(self, action: int) -> None:
        a = int(action)
        if a in (3, 4):
            self.heading = (self.heading + (1 if a == 4 else HEADINGS - 1)) % HEADINGS
        elif a in (1, 2):
            ang = self.heading / HEADINGS * 6.283
            d = STEP if a == 1 else -STEP
            nx, nz = round((self.x + d * math.cos(ang)) % W, 6), round((self.z + d * math.sin(ang)) % W, 6)
            if not self.blocked(nx, nz):
                self.x, self.z = nx, nz
        self._collect()

    # --- World3D-style interface ---
    def step(self, action: int) -> np.ndarray:
        self.move(action)
        return self.render()

    def pose(self):
        return (self.x, self.z, self.heading)

    def snapshot(self):
        return (self.x, self.z, self.heading, self.collected.copy())

    def clone(self) -> "WebWorld":
        twin = object.__new__(WebWorld)
        twin.__dict__.update(self.__dict__)
        twin.collected = self.collected.copy()
        return twin

    def render(self, pose=None) -> np.ndarray:
        x, z, h = self.pose() if pose is None else pose
        return render_poses(self.kind, self.seed, self.look, self.res, [(x, z, h, self.collected)])[0]

    def render_many(self, snaps) -> np.ndarray:
        return render_poses(self.kind, self.seed, self.look, self.res, snaps)
