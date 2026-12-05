"""Draw godot/docs/layouts.png: top-down maps made by the Godot world generator's algorithm.

This is a numpy port of godot/scripts/world_data.gd (periodic plane-wave terrain, lakes
below the 22% height quantile, beaches to 28%, 60 pines, 40 crystals, a free start pose).
It uses numpy's random numbers, not Godot's, so seed N here is not Godot's seed N:
the maps show what the generator makes, not specific Godot worlds.

    python scripts/draw_godot_docs.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MAP, TRUNK_R, SCALE = 256, 2.5, 2
GRASS_A, GRASS_B = np.array([78, 160, 52]), np.array([46, 128, 44])
SAND, BED, SHALLOW = np.array([222, 204, 150]), np.array([30, 80, 140]), np.array([70, 150, 190])
CRYSTAL = [(90, 190, 255), (160, 90, 255), (120, 240, 255)]


def field(rng, waves, max_k):
    i = np.arange(MAP)
    out = np.zeros((MAP, MAP))
    for _ in range(waves):
        a = b = 0
        while a == 0 and b == 0:
            a, b = rng.integers(-max_k, max_k + 1, 2)
        amp, ph = rng.uniform(0.4, 1.0) / np.hypot(a, b), rng.uniform(0, 2 * np.pi)
        out += amp * np.sin(2 * np.pi * (a * i[None, :] + b * i[:, None]) / MAP + ph)
    return (out - out.min()) / (out.max() - out.min())


def world(seed):
    rng = np.random.default_rng(seed)
    h, t = field(rng, 9, 3), field(rng, 12, 8)
    wl, sl = np.quantile(h, 0.22), np.quantile(h, 0.28)
    water, sand = h < wl, (h < sl) & (h >= wl)
    trees, gems = [], []
    while len(trees) < 60:
        x, y = rng.integers(0, MAP, 2)
        if not (water[y, x] or sand[y, x]):
            trees.append((x, y, rng.uniform(3.0, 5.5)))

    def near(x, y, r):
        return any(((x - tx + 128) % 256 - 128) ** 2 + ((y - ty + 128) % 256 - 128) ** 2 < r * r for tx, ty, _ in trees)
    while len(gems) < 40:
        x, y = rng.integers(0, MAP, 2)
        if not water[y, x] and not near(x, y, TRUNK_R + 2):
            gems.append((x, y, int(rng.integers(0, 3))))
    while True:
        x, y = rng.integers(0, MAP, 2)
        if not water[y, x] and not near(x, y, TRUNK_R):
            start = (x, y, int(rng.integers(0, 16)))
            break
    return h, t, wl, water, sand, trees, gems, start


def draw(seed):
    h, t, wl, water, sand, trees, gems, (sx, sy, sh) = world(seed)
    k = np.clip((t - 0.35) / 0.3, 0, 1)[..., None]
    img = GRASS_A * (1 - k) + GRASS_B * k
    img *= (0.9 + 0.2 * h)[..., None]
    img[sand] = SAND
    depth = np.clip((wl - h) / 0.08, 0, 1)[..., None]
    img = np.where(water[..., None], SHALLOW * (1 - depth) + BED * depth, img)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((MAP * SCALE,) * 2, Image.NEAREST)
    d = ImageDraw.Draw(im)
    for x, y, r in trees:
        for ox in (-MAP, 0, MAP):
            for oy in (-MAP, 0, MAP):
                cx, cy = (x + ox) * SCALE, (y + oy) * SCALE
                d.ellipse([cx - r * SCALE + 2, cy - r * SCALE + 4, cx + r * SCALE + 2, cy + r * SCALE + 4], fill=(30, 60, 35))
                d.ellipse([cx - r * SCALE, cy - r * SCALE, cx + r * SCALE, cy + r * SCALE], fill=(28, 98, 52), outline=(18, 70, 38))
                d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(105, 74, 48))
    for x, y, c in gems:
        cx, cy = x * SCALE, y * SCALE
        d.polygon([(cx, cy - 6), (cx + 4, cy), (cx, cy + 6), (cx - 4, cy)], fill=CRYSTAL[c], outline=(255, 255, 255))
    a = sh * 2 * np.pi / 16
    cx, cy = sx * SCALE, sy * SCALE
    tip = (cx + 14 * np.cos(a), cy + 14 * np.sin(a))
    left = (cx + 7 * np.cos(a + 2.5), cy + 7 * np.sin(a + 2.5))
    right = (cx + 7 * np.cos(a - 2.5), cy + 7 * np.sin(a - 2.5))
    d.polygon([tip, left, right], fill=(255, 235, 80), outline=(40, 30, 0))
    return im


def main():
    seeds = (3, 11, 42, 97)
    tiles = [draw(s) for s in seeds]
    pad, head, foot = 14, 64, 34
    big, small = ImageFont.load_default(20), ImageFont.load_default(15)
    w = len(tiles) * tiles[0].width + (len(tiles) + 1) * pad
    out = Image.new("RGB", (w, tiles[0].height + head + foot + pad), (22, 26, 34))
    d = ImageDraw.Draw(out)
    d.text((pad, 12), "FlashMind Godot 4 worlds from above: lakes (blocked), beaches, pines (trunks block), "
                      "crystals (collected on contact), start pose and heading (yellow arrow)", fill=(225, 232, 240), font=big)
    d.text((pad, 38), "256 x 256 units, wrapping at every edge. Drawn by a numpy port of world_data.gd's generator.",
           fill=(150, 160, 175), font=small)
    for i, (s, tile) in enumerate(zip(seeds, tiles)):
        x = pad + i * (tile.width + pad)
        out.paste(tile, (x, head))
        d.text((x, head + tile.height + 8), f"layout {s}", fill=(200, 210, 220), font=small)
    path = Path(__file__).resolve().parents[1] / "godot" / "docs" / "layouts.png"
    out.save(path, optimize=True)
    print("wrote", path)


if __name__ == "__main__":
    main()
