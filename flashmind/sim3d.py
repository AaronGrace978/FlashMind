"""World3D: a first-person 3D world with exact ground truth, lit by a low sun.

You stand in a wrapping meadow and look through a pinhole camera:
* the ground is drawn in perspective with sun-tinted haze; lakes are impassable and
  reflect the sky (more at a distance) with glints where the sun hits them,
* trees cast ray-traced soft shadows: for every patch of ground a ray is traced towards
  the sun through each crown (an ellipsoid) and trunk (a cylinder); this is exact and
  baked once per world, because the sun never moves,
* crowns are shaded as lit spheres with leaf texture, trunks as lit cylinders,
  gems as faceted diamonds; they block movement / vanish when collected,
* a sky with sun, glow, clouds and two lit mountain ranges turns with you,
* frames are rendered at 2x and averaged down (anti-aliasing).

Actions keep the 2D layout, so the models need no change:
    0 stay, 1 forward, 2 back, 3 turn left, 4 turn right   (OPPOSITE undoes each one)

State is (x, y, heading) with 16 headings of 22.5 degrees. Rendering is pure numpy and
deterministic, so evaluation can render any candidate pose and compare (gates3d.probe).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .sim import MAP, smooth_noise, wrapped_dist2

STEP = 4.0              # world units per forward/back move
HEADINGS = 16           # one turn = 360 / 16 degrees
EYE = 5.0               # camera height
HORIZON_FRAC = 26 / 64  # horizon sits a little above the middle (camera looks slightly down)
FOG = 110.0             # distance at which the ground has faded into the haze
TRUNK_R = 2.5           # trees block movement within this radius of their centre
GEM_R = 3.0             # pick-up radius
SS = 2                  # supersampling factor

GRASS_A = np.array([92, 156, 62], np.float32)
GRASS_B = np.array([72, 132, 50], np.float32)
DRY = np.array([150, 160, 80], np.float32)
SAND = np.array([222, 204, 150], np.float32)
WATER_DEEP = np.array([30, 80, 140], np.float32)
WATER_SHALLOW = np.array([60, 130, 170], np.float32)
ZENITH = np.array([70, 125, 210], np.float32)
HAZE = np.array([205, 220, 235], np.float32)
SUN = np.array([255, 244, 214], np.float32)
MOUNTAIN = np.array([105, 115, 150], np.float32)
SNOW = np.array([240, 243, 250], np.float32)
TRUNK = np.array([115, 82, 52], np.float32)
LEAF = np.array([40, 110, 45], np.float32)
LEAF_LIT = np.array([120, 170, 70], np.float32)
GEM = np.array([255, 200, 30], np.float32)

_ANGLES = np.arange(HEADINGS) * 2 * np.pi / HEADINGS
_FWD = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)], 1)            # heading -> unit forward
_RIGHT = np.stack([-np.sin(_ANGLES), np.cos(_ANGLES)], 1)         # +90 degrees (y grows down the map)
PANO = 1024                                                          # skyline samples per full turn


@lru_cache(maxsize=None)
def _tables(n: int):
    """Per-resolution camera tables (n = internal, supersampled size)."""
    focal = n / 2
    hz = int(round(HORIZON_FRAC * n))
    ahead = EYE * focal / (np.arange(hz, n) + 0.5 - hz)            # (R,) distance ahead for each floor row
    u = (np.arange(n) + 0.5 - n / 2) / focal                         # (C,)
    return dict(
        focal=focal, hz=hz,
        ahead=np.repeat(ahead[:, None], n, 1),
        right=ahead[:, None] * u[None],
        col_angle=np.arctan(u),
        sky_el=np.arctan((hz - (np.arange(hz) + 0.5)) / focal),      # elevation of each sky row
        fog=np.repeat((np.clip(ahead / FOG, 0, 1) ** 1.3)[:, None, None], n, 1),
    )


def _blur(img: np.ndarray, k: int) -> np.ndarray:
    """Toroidal box blur, used as a cheap mip level for far-away ground."""
    out = np.zeros(img.shape, np.float32)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out += np.roll(img, (dy, dx), (0, 1))
    return out / (2 * k + 1) ** 2


def _bilinear(tex: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x0, y0 = np.floor(x - 0.5), np.floor(y - 0.5)
    fx, fy = (x - 0.5 - x0)[..., None], (y - 0.5 - y0)[..., None]
    x0, y0 = x0.astype(int) % MAP, y0.astype(int) % MAP
    x1, y1 = (x0 + 1) % MAP, (y0 + 1) % MAP
    return (tex[y0, x0] * (1 - fx) * (1 - fy) + tex[y0, x1] * fx * (1 - fy)
            + tex[y1, x0] * (1 - fx) * fy + tex[y1, x1] * fx * fy)


@dataclass
class Pose:
    x: float
    y: float
    heading: int


class World3D:
    def __init__(self, seed: int, res: int = 64, n_trees: int = 60, n_gems: int = 40):
        rng = np.random.default_rng(seed)
        self.seed, self.res = seed, res
        h = smooth_noise(rng, 8, MAP)
        t = smooth_noise(rng, 32, MAP)
        fine = smooth_noise(rng, 96, MAP)
        speck = rng.random((MAP, MAP)).astype(np.float32)
        self.water = h < np.quantile(h, 0.22)
        sand = (h < np.quantile(h, 0.28)) & ~self.water
        tt = np.clip((t - 0.35) / 0.3, 0, 1)[..., None]
        base = GRASS_A * (1 - tt) + GRASS_B * tt
        dry = np.clip((h - 0.75) / 0.2, 0, 0.5)[..., None]             # hilltops a little drier
        base = base * (1 - dry) + DRY * dry
        base *= (0.82 + 0.3 * fine + 0.1 * (speck - 0.5))[..., None]
        base[sand] = SAND * (0.95 + 0.1 * speck[sand])[:, None]
        depth = np.clip((np.quantile(h, 0.22) - h) / 0.08, 0, 1)[..., None]
        wcol = WATER_SHALLOW * (1 - depth) + WATER_DEEP * depth
        base = np.where(self.water[..., None], wcol, base)

        # the sun: low enough for long shadows, high enough to show in the sky sometimes
        self.sun_az = float(rng.uniform(0, 2 * np.pi))
        self.sun_el = float(rng.uniform(np.radians(22), np.radians(34)))
        ce = np.cos(self.sun_el)
        self.sun = np.array([ce * np.cos(self.sun_az), ce * np.sin(self.sun_az), np.sin(self.sun_el)], np.float32)

        self.trees: list[tuple[float, float, float]] = []             # (x, y, crown radius)
        self.tree_xy = np.zeros((0, 2), np.float32)
        while len(self.trees) < n_trees:
            cx, cy = (float(v) for v in rng.integers(0, MAP, 2))
            if not (self.water[int(cy), int(cx)] or sand[int(cy), int(cx)]):
                self.trees.append((cx, cy, float(rng.uniform(3.0, 5.5))))
        self.tree_xy = np.array([(x, y) for x, y, _ in self.trees], np.float32)
        self.leaf_tex = [smooth_noise(rng, 6, 32).astype(np.float32) for _ in self.trees]

        self.gems: list[tuple[float, float]] = []
        while len(self.gems) < n_gems:
            gx, gy = (float(v) for v in rng.integers(0, MAP, 2))
            if not self.water[int(gy), int(gx)] and not self._near_tree(gx, gy, TRUNK_R + 2):
                self.gems.append((gx, gy))
        self.collected = np.zeros(n_gems, bool)

        self._bake_light(base)
        self.glint = (speck > 0.8).astype(np.float32)

        # a skyline that belongs to this world: two ranges (in elevation angle), and clouds
        a = np.linspace(0, 2 * np.pi, PANO, endpoint=False)

        def ridge(n_waves, lo, hi):
            ph = rng.uniform(0, 2 * np.pi, n_waves)
            k = rng.integers(1, 9, n_waves)
            w = rng.uniform(0.3, 1.0, n_waves) / k ** 0.5
            r = sum(wi * np.sin(ki * a + p) for wi, ki, p in zip(w, k, ph))
            return lo + (hi - lo) * (r - r.min()) / (r.max() - r.min() + 1e-9)
        self.ridge_far = ridge(6, 0.05, 0.30)
        self.ridge_near = ridge(7, 0.02, 0.17)
        self.clouds = smooth_noise(rng, 20, PANO // 4).astype(np.float32)   # (az, el) cloud field

        while True:
            x, y = (float(v) for v in rng.integers(0, MAP, 2))
            if not self._blocked(x, y):
                break
        self.state = Pose(x, y, int(rng.integers(0, HEADINGS)))
        self._collect()

    # --- light ----------------------------------------------------------
    def crown(self, r: float):
        """Crown ellipsoid of a tree with horizontal radius r: (centre height, vertical semi-axis)."""
        return 5.2 + 1.1 * r, 1.1 * r + 0.8

    def _bake_light(self, base: np.ndarray) -> None:
        """Trace a ray from every ground texel towards the sun; soft shadows + contact occlusion."""
        sx, sy, sz = self.sun
        shadow = np.zeros((MAP, MAP), np.float32)
        ao = np.ones((MAP, MAP), np.float32)
        reach = 1 / np.tan(self.sun_el)
        for cx, cy, r in self.trees:
            ch, rz = self.crown(r)
            span = int(np.ceil((ch + rz) * reach + r + 3))
            off = np.arange(-span, span + 1)
            dy, dx = np.meshgrid(off, off, indexing="ij")
            dx, dy = dx.astype(np.float32), dy.astype(np.float32)
            ys = (int(cy) + off) % MAP
            xs = (int(cx) + off) % MAP
            # crown: ellipsoid -> sphere by scaling z; closest approach of the ray p + t*sun to the centre
            k = r / rz
            sv = np.array([sx, sy, sz * k])
            px, py, pz = dx, dy, np.full_like(dx, -ch * k)
            tq = -(px * sv[0] + py * sv[1] + pz * sv[2]) / (sv @ sv)
            qx, qy, qz = px + tq * sv[0], py + tq * sv[1], pz + tq * sv[2]
            d = np.sqrt(qx * qx + qy * qy + qz * qz)
            occ = np.clip((r + 0.8 - d) / 1.6, 0, 1) * (tq > 0)
            occ *= 0.75 + 0.25 * self.leaf_tex[len(ao) % len(self.leaf_tex)][(off[:, None] * 3) % 32, (off[None] * 3) % 32]
            # trunk: vertical cylinder of radius 0.9 up to the crown
            hl = np.hypot(sx, sy)
            ux, uy = sx / hl, sy / hl
            along = -(dx * ux + dy * uy)                       # ray parameter (horizontal) at closest approach
            perp = np.abs(dx * uy - dy * ux)
            z_at = along / hl * sz
            trunk = np.clip((1.3 - perp) / 0.8, 0, 1) * (along > 0) * (z_at < ch)
            region = np.ix_(ys, xs)
            shadow[region] = np.maximum(shadow[region], np.maximum(occ, trunk))
            ao[region] = np.minimum(ao[region], 1 - 0.45 * np.exp(-(dx * dx + dy * dy) / (1.3 * r) ** 2))
        light = (0.48 + 0.75 * np.sin(self.sun_el) * 1.6 * (1 - 0.8 * shadow)) * ao
        self.albedo = base.astype(np.float32)                   # unlit ground colour, for the cheap G-buffer
        self.shadow = shadow
        self.ground = np.clip(base * light[..., None], 0, 255).astype(np.float32)
        self.ground_far = _blur(self.ground, 2)

    # --- dynamics -------------------------------------------------------
    def _near_tree(self, x, y, r):
        if not len(self.tree_xy):
            return False
        return bool((wrapped_dist2(self.tree_xy[:, 0], self.tree_xy[:, 1], x, y) < r * r).any())

    def _blocked(self, x, y) -> bool:
        return bool(self.water[int(y) % MAP, int(x) % MAP]) or self._near_tree(x, y, TRUNK_R)

    def clone(self) -> "World3D":
        twin = copy.copy(self)
        twin.state = Pose(self.state.x, self.state.y, self.state.heading)
        twin.collected = self.collected.copy()
        return twin

    def _collect(self) -> None:
        for i, (gx, gy) in enumerate(self.gems):
            if not self.collected[i] and wrapped_dist2(gx, gy, self.state.x, self.state.y) <= GEM_R ** 2:
                self.collected[i] = True

    def step(self, action: int) -> np.ndarray:
        self.move(action)
        return self.render()

    def move(self, action: int) -> None:
        s = self.state
        a = int(action)
        if a in (3, 4):
            s.heading = (s.heading + (1 if a == 4 else -1)) % HEADINGS
        elif a in (1, 2):
            d = STEP if a == 1 else -STEP
            nx = round((s.x + d * _FWD[s.heading, 0]) % MAP, 6)
            ny = round((s.y + d * _FWD[s.heading, 1]) % MAP, 6)
            if not self._blocked(nx, ny):
                s.x, s.y = nx, ny
        self._collect()

    def pose(self) -> tuple[float, float, int]:
        return (self.state.x, self.state.y, self.state.heading)

    # --- rendering ------------------------------------------------------
    def render(self, pose=None) -> np.ndarray:
        x, y, hd = self.pose() if pose is None else pose
        n = self.res * SS
        T = _tables(n)
        hz, focal = T["hz"], T["focal"]
        f, r = _FWD[hd], _RIGHT[hd]
        img = np.empty((n, n, 3), np.float32)
        az = (_ANGLES[hd] + T["col_angle"]) % (2 * np.pi)              # world azimuth of each column
        dsun = (az - self.sun_az + np.pi) % (2 * np.pi) - np.pi
        haze = HAZE + (SUN - HAZE) * 0.35 * np.exp(-(dsun / 0.6) ** 2)[:, None]   # (C, 3) sun-tinted haze

        # --- sky: gradient, clouds, sun, mountains
        el = T["sky_el"][:, None]                                         # (H, 1)
        tz = np.clip(el / 0.75, 0, 1) ** 0.6
        sky = haze[None] * (1 - tz[..., None]) + ZENITH * tz[..., None]
        ci = (az / (2 * np.pi) * self.clouds.shape[1]).astype(int) % self.clouds.shape[1]
        cj = np.clip((el / 0.8 * self.clouds.shape[0]).astype(int), 0, self.clouds.shape[0] - 1)
        cl = np.clip((self.clouds[cj, ci] - 0.55) * 4, 0, 1) * np.clip(el / 0.15, 0, 1)
        cloud_col = HAZE * 0.92 + (SUN - HAZE) * 0.5 * np.exp(-(dsun / 0.8) ** 2)[None, :, None]
        sky = sky * (1 - cl[..., None] * 0.85) + cloud_col * cl[..., None] * 0.85
        dd = np.sqrt(dsun[None] ** 2 + (el - self.sun_el) ** 2)
        glow = 0.55 * np.exp(-(dd / 0.08) ** 2) + 0.25 * np.exp(-(dd / 0.35) ** 2)
        sky = sky + (SUN - sky) * np.clip(glow, 0, 1)[..., None]
        sky[dd < 0.045] = SUN
        pi = (az / (2 * np.pi) * PANO).astype(int) % PANO
        for ridge, near in ((self.ridge_far, False), (self.ridge_near, True)):
            top = ridge[pi]
            slope = np.gradient(ridge)[pi] * PANO
            lit = 1 + 0.35 * np.tanh(-slope * np.sin(az - self.sun_az) * 2)
            m = el < top[None]
            col = MOUNTAIN * lit[:, None]
            if not near:
                snowline = (el > top[None] - 0.04) & (top[None] > 0.2)
                col_far = np.where(snowline[..., None], SNOW * (0.85 + 0.15 * lit[None, :, None]), col[None])
                mix = 0.5
            else:
                col_far = np.broadcast_to(col[None] * 0.85, sky.shape)
                mix = 0.25
            shade = col_far * (1 - mix) + haze[None] * mix
            sky = np.where(m[..., None], shade, sky)
        img[:hz] = sky

        # --- ground in perspective
        ahead, right = T["ahead"], T["right"]
        wx = x + ahead * f[0] + right * r[0]
        wy = y + ahead * f[1] + right * r[1]
        near_px = ahead < 30
        g = np.where(near_px[..., None], _bilinear(self.ground, wx, wy),
                     self.ground_far[np.floor(wy).astype(int) % MAP, np.floor(wx).astype(int) % MAP])
        ix, iy = np.floor(wx).astype(int) % MAP, np.floor(wy).astype(int) % MAP
        wet = self.water[iy, ix]
        if wet.any():
            fres = np.clip(0.2 + ahead / 50, 0, 0.85)[..., None]
            refl = haze[None] * 0.7 + ZENITH * 0.3
            g = np.where(wet[..., None], g * (1 - fres) + refl * fres, g)
            spark = np.exp(-(dsun / 0.15) ** 2)[None] * self.glint[iy, ix] * (1 - self.shadow[iy, ix]) * wet
            g = g + (SUN - g) * np.clip(spark * fres[..., 0] * 1.5, 0, 1)[..., None]
        fog = T["fog"]
        img[hz:] = g * (1 - fog) + haze[None] * fog

        # --- sprites, far to near (painter's algorithm gives occlusion)
        f3 = np.array([f[0], f[1], 0.0])
        r3 = np.array([r[0], r[1], 0.0])
        z3 = np.array([0.0, 0.0, 1.0])
        sun_cam = np.array([self.sun @ r3, self.sun @ z3, -(self.sun @ f3)])   # sun in (right, up, towards-camera)
        visible = []
        for i, (tx, ty, cr) in enumerate(self.trees):
            visible.append(("tree", tx, ty, cr, i))
        for i, (gx, gy) in enumerate(self.gems):
            if not self.collected[i]:
                visible.append(("gem", gx, gy, 0.0, i))
        drawn = []
        for kind, sx, sy, size, i in visible:
            dx = (sx - x + MAP / 2) % MAP - MAP / 2
            dy = (sy - y + MAP / 2) % MAP - MAP / 2
            z = dx * f[0] + dy * f[1]
            if z < 0.8 or z > FOG:
                continue
            lat = dx * r[0] + dy * r[1]
            if abs(lat) > z + 8:
                continue
            drawn.append((z, lat, kind, size, i))
        drawn.sort(key=lambda v: -v[0])
        for z, lat, kind, size, i in drawn:
            fogk = min(1.0, z / FOG) ** 1.3
            col_haze = haze[int(np.clip(n / 2 + lat * focal / z, 0, n - 1))]
            self._sprite(img, n, hz, focal, z, lat, kind, size, i, sun_cam, fogk, col_haze)

        out = img.reshape(self.res, SS, self.res, SS, 3).mean((1, 3))
        return np.clip(out, 0, 255).round().astype(np.uint8)

    def _sprite(self, img, n, hz, focal, z, lat, kind, size, i, sun_cam, fogk, haze):
        s = focal / z
        cx = n / 2 + lat * s

        def row(h):
            return hz + (EYE - h) * s

        def box(x0, x1, y0, y1):
            c0, c1 = max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), n)
            r0, r1 = max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), n)
            if c0 >= c1 or r0 >= r1:
                return None
            yy, xx = np.mgrid[r0:r1, c0:c1].astype(np.float32) + 0.5
            u = (xx - (x0 + x1) / 2) / max((x1 - x0) / 2, 1e-3)
            v = ((y0 + y1) / 2 - yy) / max((y1 - y0) / 2, 1e-3)          # +1 at the top
            return (slice(r0, r1), slice(c0, c1)), u, v

        def paint(where, mask, col):
            region = img[where]
            region[mask] = (col * (1 - fogk) + haze * fogk)[mask]

        if kind == "tree":
            ch, rz = self.crown(size)
            b = box(cx - 0.9 * s, cx + 0.9 * s, row(ch), row(0.0))
            if b:
                where, u, v = b
                w = np.sqrt(np.clip(1 - u * u, 0, 1))
                lam = np.clip(u * sun_cam[0] + w * sun_cam[2], 0, 1)
                under = np.clip((v + 1) / 2, 0, 1)                         # darker up under the crown
                col = TRUNK * (0.4 + 0.75 * lam * (1 - 0.6 * under))[..., None]
                paint(where, np.ones_like(u, bool), col)
            b = box(cx - size * s, cx + size * s, row(ch + rz), row(ch - rz))
            if b:
                where, u, v = b
                q = u * u + v * v
                m = q <= 1
                w = np.sqrt(np.clip(1 - q, 0, 1))
                lam = np.clip(u * sun_cam[0] + v * sun_cam[1] + w * sun_cam[2], 0, 1)
                tex = self.leaf_tex[i][((u + 1) * 15.5).astype(int).clip(0, 31), ((v + 1) * 15.5).astype(int).clip(0, 31)]
                k = np.clip(0.4 + 0.85 * lam * (0.7 + 0.6 * tex) - 0.25 * (1 - w) ** 2, 0, 1.3)[..., None]
                col = LEAF * (1 - k * 0.6) * k + LEAF_LIT * k * k * 0.6
                paint(where, m, col)
        else:
            b = box(cx - 0.8 * s, cx + 0.8 * s, row(3.4), row(1.0))
            if b:
                where, u, v = b
                m = np.abs(u) + np.abs(v) <= 1
                nrm = np.stack([np.sign(u) * 0.55, np.sign(v) * 0.55, np.full_like(u, 0.63)], -1)
                lam = np.clip(nrm @ sun_cam, 0, 1)
                spec = (lam > 0.75).astype(np.float32)
                col = GEM * (0.55 + 0.6 * lam)[..., None] + (SUN - GEM) * spec[..., None] * 0.8
                paint(where, m, col)


    # --- 3D guidance: the cheap G-buffer (flashmind/guidance.py) ---------
    def camera(self, pose=None):
        """(gx, gy, height, yaw) of the camera at a pose."""
        x, y, hd = self.pose() if pose is None else pose
        return (float(x), float(y), EYE, float(_ANGLES[int(hd)]))

    @staticmethod
    def intrinsics():
        """[f/res, cx/res, cy/res, pitch, step, map]: a pinhole looking level, horizon at HORIZON_FRAC."""
        return np.array([0.5, 0.5, HORIZON_FRAC, 0.0, STEP, MAP], np.float32)

    def render_gbuffer(self, pose=None) -> np.ndarray:
        """uint8 (res, res, 7): what a cheap rasteriser knows. Cheap colour = albedo x (ambient + N.L):
        no shadows, ground texture, leaf texture, clouds, fog or water reflections; plus view
        normals and depth. Same camera and sprite geometry as render(), at 1x."""
        from .guidance import pack
        x, y, hd = self.pose() if pose is None else pose
        n = self.res
        T = _tables(n)
        hz, focal = T["hz"], T["focal"]
        f, r = _FWD[hd], _RIGHT[hd]
        cheap = np.empty((n, n, 3), np.float32)
        normal = np.zeros((n, n, 3), np.float32)
        depth = np.full((n, n), np.inf, np.float32)
        az = (_ANGLES[hd] + T["col_angle"]) % (2 * np.pi)
        f3, r3, z3 = np.array([f[0], f[1], 0.0]), np.array([r[0], r[1], 0.0]), np.array([0.0, 0.0, 1.0])
        sun_cam = np.array([self.sun @ r3, self.sun @ z3, -(self.sun @ f3)])

        el = T["sky_el"][:, None]                                                      # sky: gradient, sun, ranges
        tz = np.clip(el / 0.75, 0, 1) ** 0.6
        sky = np.broadcast_to(HAZE * (1 - tz[..., None]) + ZENITH * tz[..., None], (hz, n, 3)).copy()
        dsun = (az - self.sun_az + np.pi) % (2 * np.pi) - np.pi
        sky[np.sqrt(dsun[None] ** 2 + (el - self.sun_el) ** 2) < 0.06] = SUN
        pi = (az / (2 * np.pi) * PANO).astype(int) % PANO
        for ridge, k in ((self.ridge_far, 0.75), (self.ridge_near, 0.6)):
            sky = np.where((el < ridge[pi][None])[..., None], MOUNTAIN * k + HAZE * (1 - k), sky)
        cheap[:hz] = sky

        ahead, right = T["ahead"], T["right"]                                          # ground: one plane
        wx = x + ahead * f[0] + right * r[0]
        wy = y + ahead * f[1] + right * r[1]
        alb = self.albedo[np.floor(wy).astype(int) % MAP, np.floor(wx).astype(int) % MAP]
        cheap[hz:] = alb * (0.45 + 0.75 * max(sun_cam[1], 0.0))
        normal[hz:] = (0.0, 1.0, 0.0)
        depth[hz:] = ahead

        drawn = []
        for kind, items in (("tree", self.trees), ("gem", [(gx, gy, 0.0) for gx, gy in self.gems])):
            for i, (sx, sy, size) in enumerate(items):
                if kind == "gem" and self.collected[i]:
                    continue
                dx = (sx - x + MAP / 2) % MAP - MAP / 2
                dy = (sy - y + MAP / 2) % MAP - MAP / 2
                z = dx * f[0] + dy * f[1]
                lat = dx * r[0] + dy * r[1]
                if 0.8 <= z <= FOG and abs(lat) <= z + 8:
                    drawn.append((z, lat, kind, size))
        drawn.sort(key=lambda v: -v[0])
        for z, lat, kind, size in drawn:
            s = focal / z
            cx = n / 2 + lat * s
            row = lambda h: hz + (EYE - h) * s                                         # noqa: E731
            parts = []
            if kind == "tree":
                ch, rz = self.crown(size)
                parts = [("trunk", cx - 0.9 * s, cx + 0.9 * s, row(ch), row(0.0), TRUNK, 0.9),
                         ("crown", cx - size * s, cx + size * s, row(ch + rz), row(ch - rz), LEAF, size)]
            else:
                parts = [("gem", cx - 0.8 * s, cx + 0.8 * s, row(3.4), row(1.0), GEM, 0.8)]
            for part, x0, x1, y0, y1, col, rad in parts:
                c0, c1 = max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), n)
                r0, r1 = max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), n)
                if c0 >= c1 or r0 >= r1:
                    continue
                yy, xx = np.mgrid[r0:r1, c0:c1].astype(np.float32) + 0.5
                u = (xx - (x0 + x1) / 2) / max((x1 - x0) / 2, 1e-3)
                v = ((y0 + y1) / 2 - yy) / max((y1 - y0) / 2, 1e-3)
                if part == "trunk":
                    m = np.ones_like(u, bool)
                    nrm = np.stack([u, np.zeros_like(u), np.sqrt(np.clip(1 - u * u, 0, 1))], -1)
                elif part == "crown":
                    m = u * u + v * v <= 1
                    nrm = np.stack([u, v, np.sqrt(np.clip(1 - u * u - v * v, 0, 1))], -1)
                else:
                    m = np.abs(u) + np.abs(v) <= 1
                    nrm = np.stack([np.sign(u) * 0.55, np.sign(v) * 0.55, np.full_like(u, 0.63)], -1)
                nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-6
                lam = np.clip(nrm @ sun_cam, 0, 1)
                where = (slice(r0, r1), slice(c0, c1))
                cheap[where][m] = (col * (0.45 + 0.75 * lam)[..., None])[m]
                normal[where][m] = nrm[m]
                depth[where][m] = np.maximum(z - nrm[..., 2] * rad, 0.5)[m]
        return pack(cheap, normal, depth)


def pose_distance(a, b) -> float:
    dx = (a[0] - b[0] + MAP / 2) % MAP - MAP / 2
    dy = (a[1] - b[1] + MAP / 2) % MAP - MAP / 2
    return float(np.hypot(dx, dy))


def same_pose(a, b, tol: float = 1e-3) -> bool:
    return pose_distance(a, b) <= tol and int(a[2]) % HEADINGS == int(b[2]) % HEADINGS
