"""Private texture helpers for the Forest and Rocky Highlands worlds (worlds-nature).

Extends the shared painterly generators in :mod:`textures` with nature materials that the
two worlds need: leaf litter (stamped stylised leaves + twigs), cushion moss, alpine gravel,
alpine turf, wind-packed snow, plus small UV strips for ferns and mushrooms.

Every 2D map tiles seamlessly (leaves are stamped with wrap-around indexing; all noise comes
from the periodic generators in :mod:`textures`). Colours are sRGB in [0, 1]. Everything here
is used to draw SIMULATED test environments.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np

from . import textures as T

VERSION = "14"          # bump when a generator's output changes (part of the world cache key)
Color = Tuple[float, float, float]
_h = T._hex

# extra palette entries (the shared PALETTES stay untouched)
FOREST = dict(T.PALETTES["forest"])
FOREST.update({
    "litter_base": [_h("3a281b"), _h("553a25"), _h("74522f"), _h("8c6a40")],
    "litter_leaves": [_h("8a4a22"), _h("a9622a"), _h("c47f35"), _h("d9a046"), _h("9b3f24"), _h("b88a3c"),
                      _h("6e6a2e"), _h("7f4b2a"), _h("caa35a")],
    "moss": [_h("233d22"), _h("37592b"), _h("587d3c"), _h("8ca356")],
    "fern": [_h("143a1f"), _h("24612c"), _h("4c9a3a"), _h("a3d266")],
    "bush": [_h("14301c"), _h("214d28"), _h("3c7535"), _h("7fa850")],
    "leaf": [_h("173a20"), _h("27612f"), _h("4f9a3b"), _h("b3d862")],
    "leaf_warm": [_h("2c3f1a"), _h("4f6a24"), _h("8ea33a"), _h("e0d36a")],
    "pine": [_h("173a2c"), _h("245a40"), _h("3b7d52"), _h("8ab86a")],
    "bark": [_h("2e231c"), _h("4b3a2e"), _h("6e5845"), _h("9a8068")],
    "pbark": [_h("33201a"), _h("5a3727"), _h("84553b"), _h("b07c5c")],
    "trail": [_h("4f3826"), _h("6e5034"), _h("8f6e4b"), _h("b0916a")],
    "rock": [_h("3d4249"), _h("5b636a"), _h("838b8c"), _h("b0b4a8")],
    "far_tree": [_h("1d3d35"), _h("2d5a4a"), _h("4d7d66"), _h("86ab8c")],
    "far_hill": [_h("26483f"), _h("3a6152"), _h("6a8f7d")],
    "mushroom": [_h("c8352a"), _h("e0a33a"), _h("efe6d2")],
})

ALPINE = dict(T.PALETTES["alpine"])
ALPINE.update({
    "gravel": [_h("4b4c50"), _h("6c6c6c"), _h("948f86"), _h("c2bbac")],
    "gravel_warm": [_h("5d5850"), _h("7c766c"), _h("a09a8e")],
    "turf": [_h("3b4a32"), _h("55683c"), _h("788a4c"), _h("a6ad6c")],
    "grit": [_h("5c5850"), _h("77726a"), _h("948e82")],
    "rock": [_h("3c414e"), _h("5d6573"), _h("8a909a"), _h("c3c5c4")],
    "lichen": _h("c8b65a"),
    "lichen2": _h("9aa86a"),
    "snow": [_h("aebfe2"), _h("cfdcf2"), _h("eef3fb"), _h("ffffff")],
    "pine": [_h("12302b"), _h("1e4a3e"), _h("2f6a53"), _h("78a674")],
    "blade": [_h("40552c"), _h("66843d"), _h("a3b860"), _h("dfe49a")],
    "flowers": [_h("f7f4ea"), _h("7fa8ff"), _h("ffd84d"), _h("c99cff"), _h("ff9db8")],
    "far_rock": [_h("1d2029"), _h("2c313c"), _h("434956"), _h("626875")],
    "boulder": [_h("45464c"), _h("616166"), _h("817e7a"), _h("a6a196")],
})


# =============================================================================
# stamping primitives (periodic)
# =============================================================================
def _stamp(dst: np.ndarray, cx: float, cy: float, r: int, fn) -> None:
    """Apply ``fn(dx, dy, view) -> new_view`` on a (2r+1)^2 window around (cx, cy) with wrap."""
    n = dst.shape[0]
    xs = np.arange(int(cx) - r, int(cx) + r + 1)
    ys = np.arange(int(cy) - r, int(cy) + r + 1)
    ix = np.ix_(ys % n, xs % n)
    dx = xs[None, :] + 0.5 - cx
    dy = ys[:, None] + 0.5 - cy
    dst[ix] = fn(dx, dy, dst[ix])


def _leaf_sprite(L: float, W: float, th: float, oak: bool, ph: float, vein: float):
    """Precomputed leaf sprite: (r, contact shadow, coverage, shade pattern, height profile)."""
    r = int(L * 0.55) + 3
    c, s = math.cos(th), math.sin(th)
    d = np.arange(-r, r + 1, dtype=np.float32) + 0.5
    dx, dy = d[None, :], d[:, None]
    us = ((dx - 2.0) * c + (dy - 2.0) * s) / (L * 0.5)
    vs = (-(dx - 2.0) * s + (dy - 2.0) * c) / (W * 0.5)
    sh = 1 - np.clip(1.3 - np.sqrt(us * us + vs * vs), 0, 1) * 0.45
    u = (dx * c + dy * s) / (L * 0.5)
    v = (-dx * s + dy * c) / (W * 0.5)
    prof = np.clip(1 - u * u, 0, 1) ** 0.75
    if oak:
        prof = prof * (1 + 0.22 * np.sin(u * math.pi * 3.5 + ph))
    aa = 1.6 / W
    cov = np.clip((prof - np.abs(v)) / (aa * 2 + 1e-3), 0, 1) * (np.abs(u) < 1.0)
    half = np.where(v > 0, 1.08, 0.9)                              # cel-shaded halves
    vn = np.exp(-(v / 0.09) ** 2) * (np.abs(u) < 0.92)
    tip = 1 - 0.18 * np.clip(np.abs(u) - 0.55, 0, 1)
    shade = half * tip * (1 - vein * vn)
    return (r, sh[..., None].astype(np.float32), cov[..., None].astype(np.float32),
            (shade * cov)[..., None].astype(np.float32), (cov * (1 - np.abs(v) * 0.3)).astype(np.float32))


def stamp_leaves(rgb: np.ndarray, height: np.ndarray, count: int, colors: Sequence[Color], seed: int = 0,
                 size_px=(14.0, 30.0), aspect=(0.38, 0.6), lobes: float = 0.5, vein: float = 0.18,
                 lift: float = 0.18) -> np.ndarray:
    """Scatter stylised fallen leaves (lens/oak shapes with a mid vein, cel-shaded halves and a
    soft contact shadow) over ``rgb``/``height`` in place, wrapping at the tile edges.
    Leaf sprites are quantised (24 angles x 6 sizes x 3 aspects x 2 shapes) and cached."""
    rng = np.random.default_rng(seed)
    n = rgb.shape[0]
    cols = np.asarray(colors, np.float32)
    cache = {}
    for k in range(count):
        cx, cy = rng.uniform(0, n, 2)
        fl = rng.random()
        fa = rng.random()
        ib = int(rng.integers(0, 24))
        oak = rng.random() < lobes
        base = cols[rng.integers(len(cols))] * rng.uniform(0.82, 1.12)
        base = np.clip(base + rng.normal(0, 0.025, 3), 0, 1).astype(np.float32)
        z = lift * (0.7 + 0.6 * rng.random()) + 0.02 * k / count     # later leaves lie on top
        key = (int(fl * 6), int(fa * 3), ib, oak)
        spr = cache.get(key)
        if spr is None:
            L = size_px[0] + (size_px[1] - size_px[0]) * (key[0] + 0.5) / 6
            W = L * (aspect[0] + (aspect[1] - aspect[0]) * (key[1] + 0.5) / 3)
            spr = cache[key] = _leaf_sprite(L, W, math.pi * ib / 24, oak, 1.3 * ib, vein)
        r, sh, a, shade, hp = spr
        x0, y0 = int(cx) - r, int(cy) - r
        x1, y1 = x0 + 2 * r + 1, y0 + 2 * r + 1
        if x0 >= 0 and y0 >= 0 and x1 <= n and y1 <= n:
            ix = (slice(y0, y1), slice(x0, x1))
        else:
            ix = np.ix_(np.arange(y0, y1) % n, np.arange(x0, x1) % n)
        rgb[ix] = rgb[ix] * sh * (1 - a) + base * shade
        height[ix] = np.maximum(height[ix], hp * z)
    return rgb


def stamp_twigs(rgb: np.ndarray, height: np.ndarray, count: int, color: Color, seed: int = 0,
                length_px=(30.0, 90.0), width_px=(1.5, 3.0)) -> None:
    """Thin dark twigs / pine needles (slightly bent strokes), periodic."""
    rng = np.random.default_rng(seed)
    col = np.asarray(color, np.float32)
    for _ in range(count):
        cx, cy = rng.uniform(0, rgb.shape[0], 2)
        L = rng.uniform(*length_px)
        w = rng.uniform(*width_px)
        th = rng.uniform(0, math.pi)
        bend = rng.uniform(-0.25, 0.25)
        c, s = math.cos(th), math.sin(th)
        tone = rng.uniform(0.75, 1.3)
        r = int(L * 0.55) + 2

        def paint(dx, dy, view):
            u = (dx * c + dy * s)
            v = (-dx * s + dy * c) - bend * (u * u) / L
            cov = np.clip((w * 0.5 - np.abs(v)) / 0.8 + 0.5, 0, 1) * np.clip((L * 0.5 - np.abs(u)) / 2, 0, 1)
            a = cov[..., None]
            lit = np.where(v < 0, 1.25, 0.85)[..., None]
            return view * (1 - a) + (col * tone * lit) * a

        def lift(dx, dy, view):
            u = (dx * c + dy * s)
            v = (-dx * s + dy * c) - bend * (u * u) / L
            cov = np.clip((w * 0.5 - np.abs(v)) / 0.8 + 0.5, 0, 1) * np.clip((L * 0.5 - np.abs(u)) / 2, 0, 1)
            return np.maximum(view, cov * 0.35)
        _stamp(rgb, cx, cy, r, paint)
        _stamp(height, cx, cy, r, lift)


# =============================================================================
# ground recipes
# =============================================================================
def leaf_litter(n: int = 2048, pal: dict = FOREST, seed: int = 0, leaves: int = 8000,
                moss: float = 0.22) -> Dict[str, np.ndarray]:
    """Forest floor: dark humus + mossy macro patches, thousands of stylised fallen leaves
    (oak lobes and lens shapes in autumn ochres / rusts) and twigs. Returns albedo/height/rough/ao."""
    base = T.paint_ground(n, pal["litter_base"], seed, macro_cells=3, stroke_scale=20.0, stroke_len=3.0,
                          fine_scale=120.0, bands=3, softness=0.55, hue=0.8, warm=(0.06, 0.03, -0.03))
    rgb = base["albedo"].copy()
    # soft mossy macro patches under the leaves (green tint in the humus)
    mm = T.norm01(T.spectral(n, 2.6, seed + 41, 9, 120))
    mz = np.clip((mm - (1 - moss)) / 0.12, 0, 1) * 0.8
    moss_col = T.ramp(T.norm01(T.spectral(n, 1.2, seed + 42, 40, 300)), pal["moss"][:3])
    rgb = rgb * (1 - mz[..., None] * 0.85) + moss_col * (mz[..., None] * 0.85)
    height = 0.25 * base["height"].astype(np.float32)
    # leaves: fewer on the moss
    stamp_twigs(rgb, height, int(n * 0.10), (0.20, 0.14, 0.10), seed=seed + 43)

    rgb = stamp_leaves(rgb, height, int(leaves * (n / 2048) ** 2), pal["litter_leaves"], seed=seed + 44,
                            size_px=(n / 2048 * 18, n / 2048 * 36))
    # re-paint a few moss cushions on top so moss also overlaps leaves
    mz2 = np.clip((mm - (1 - moss * 0.45)) / 0.06, 0, 1) * 0.9
    rgb = rgb * (1 - mz2[..., None]) + moss_col * mz2[..., None]
    # contact shadows between leaves (AO from the height field)
    hb = T.blur(height, 3.0)
    ao = np.clip(1 - 2.2 * np.clip(hb - height, 0, None) - 0.25 * (1 - T.norm01(height)), 0.45, 1)
    rgb = rgb * (0.78 + 0.22 * ao)[..., None]
    # warm/cool hue drift at the macro scale
    rgb = T.hue_drift(rgb, 0.6 * np.tanh(T.spectral(n, 2.4, seed + 45, 1, 8)), (0.05, 0.03, -0.03), (-0.03, 0.0, 0.03))
    rough = 0.82 + 0.12 * (1 - T.norm01(height))
    return {"albedo": np.clip(rgb, 0, 1), "height": T.norm01(height), "rough": rough, "ao": ao}


def forest_dirt(n: int = 1024, pal: dict = FOREST, seed: int = 0) -> Dict[str, np.ndarray]:
    """Packed forest-trail earth: warm brown, root-scuffed strokes, few pebbles, scattered leaves."""
    base = T.dirt_ground(n, pal["trail"], seed, pebbles=0.05, cells=40)
    rgb = base["albedo"].copy()
    height = 0.6 * base["height"].astype(np.float32)
    stamp_twigs(rgb, height, int(n * 0.03), (0.22, 0.15, 0.10), seed=seed + 3, length_px=(15, 45))
    rgb = stamp_leaves(rgb, height, int(500 * (n / 1024) ** 2), pal["litter_leaves"], seed=seed + 4,
                       size_px=(n / 1024 * 22, n / 1024 * 40))
    return {"albedo": np.clip(rgb, 0, 1), "height": T.norm01(height), "rough": base["rough"]}


def furrowed_bark(n: int = 512, stops: Sequence[Color] = FOREST["bark"], seed: int = 0,
                  moss: Sequence[Color] = None, moss_amount: float = 0.4) -> Dict[str, np.ndarray]:
    """Painterly bark (u around the trunk, v along it): long vertical plates split by dark furrows,
    cel-banded plate tops with a lit edge, optional moss streaks on one side."""
    a = T.spectral(n, 2.2, seed + 1, kmin=4, kmax=24, aniso=6.0, angle=0.0)
    a = T.warp(a, T.spectral(n, 2.0, seed + 6, 2, 10), T.spectral(n, 2.0, seed + 7, 2, 10), n / 160)
    furrow = (1 - np.abs(np.tanh(a * 0.9))) ** 3
    plates = T.norm01(T.spectral(n, 2.0, seed + 2, 3, 16, aniso=5.0, angle=0.0))
    fine = T.spectral(n, 1.0, seed + 3, 30, 140, aniso=4.0, angle=0.0)
    hgt = T.norm01(0.45 * plates + 0.10 * np.tanh(fine * 0.5) - 1.0 * furrow)
    lit = np.clip(0.5 + (np.roll(hgt, 2, 1) - np.roll(hgt, -2, 1)) * 4.0, 0, 1)     # side-lit plate edges
    v = T.norm01(0.75 * hgt + 0.25 * lit, 0.01, 0.99)
    tone = 0.7 * T.soft_bands(v, 3, 0.45) + 0.3 * v
    rgb = T.ramp(tone, stops)
    rgb = T.hue_drift(rgb, 0.7 * np.tanh(T.spectral(n, 2.0, seed + 4, 1, 6)), (0.06, 0.03, -0.03), (-0.02, 0.0, 0.03))
    if moss is not None:
        mm = T.norm01(T.spectral(n, 2.4, seed + 5, 1, 8, aniso=3.0, angle=0.0))
        u = np.linspace(0, 2 * math.pi, n, endpoint=False)[None, :]
        side = 0.5 + 0.5 * np.cos(u)                                   # mossier on one side
        m = np.clip((mm * (0.55 + 0.45 * side) - (1 - moss_amount)) / 0.12, 0, 1) * (1 - 0.5 * furrow)
        mcol = T.ramp(T.norm01(fine), list(moss)[:3])
        rgb = rgb * (1 - m[..., None] * 0.85) + mcol * (m[..., None] * 0.85)
    return {"albedo": np.clip(rgb, 0, 1), "height": hgt, "rough": 0.88 + 0.08 * furrow}


def moss_ground(n: int = 1024, stops: Sequence[Color] = FOREST["moss"], seed: int = 0) -> Dict[str, np.ndarray]:
    """Cushion moss: clumpy domes (Voronoi), cel-banded tops, fine fibrous speckle."""
    f1, f2, cid = T.voronoi(n, cells=int(n / 22), seed=seed + 1, jitter=1.0)
    rng = np.random.default_rng(seed + 2)
    size = rng.uniform(0.6, 1.1, cid.max() + 1).astype(np.float32)[cid]
    dome = np.clip(1 - f1 / size, 0, 1) ** 0.8 * rng.uniform(0.4, 1.0, cid.max() + 1).astype(np.float32)[cid]
    dome = T.warp(dome, T.spectral(n, 2.0, seed + 6, 4, 40), T.spectral(n, 2.0, seed + 7, 4, 40), 6.0)
    big = T.norm01(T.fbm(n, 4, 4, seed=seed + 3))
    fib = T.spectral(n, 0.8, seed + 4, n / 10, n / 2.2)
    v = T.norm01(0.35 * dome + 0.5 * big + 0.12 * np.tanh(fib * 0.6), 0.01, 0.99)
    tone = 0.7 * T.soft_bands(v, 3, 0.5) + 0.3 * v
    rgb = T.ramp(tone, stops)
    rgb = T.hue_drift(rgb, 0.9 * np.tanh(T.spectral(n, 2.2, seed + 5, 1, 10)), (0.08, 0.06, -0.04), (-0.05, 0.0, 0.05))
    # tiny bright sporophyte specks
    sp = (fib > 2.3)[..., None]
    rgb = np.where(sp, np.clip(rgb * 1.25 + 0.04, 0, 1), rgb)
    height = T.norm01(0.7 * dome + 0.3 * big)
    return {"albedo": rgb, "height": height, "rough": 0.95}


def gravel_ground(n: int = 2048, pal: dict = ALPINE, seed: int = 0, cells: int = 230,
                  turf: float = 0.18) -> Dict[str, np.ndarray]:
    """Alpine gravel / scree: densely packed angular stones with cel-shaded lit tops and dark
    gaps, two stone sizes, warm and cool stones, a little turf in the gaps."""
    stops, warm = pal["gravel"], pal["gravel_warm"]
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n, 3), np.float32)
    hgt = np.zeros((n, n), np.float32)
    light = np.array([-0.55, -0.45, 0.70], np.float32)
    light /= np.linalg.norm(light)
    for layer, (cl, w) in enumerate(((cells, 1.0), (int(cells * 0.45), 1.0))):
        f1, f2, cid = T.voronoi(n, cells=cl, seed=seed + 10 + layer, jitter=1.0)
        edge = np.clip((f2 - f1) / 0.16, 0, 1)                   # 0 at the crack between stones
        dome = np.clip(edge / 0.6, 0, 1) ** 0.7 * (1.0 - 0.35 * np.clip(f1, 0, 1))
        # fake lighting from the dome gradient (periodic gradient)
        gx = (np.roll(dome, -1, 1) - np.roll(dome, 1, 1)) * cl * 0.25
        gy = (np.roll(dome, -1, 0) - np.roll(dome, 1, 0)) * cl * 0.25
        nz = 1.0 / np.sqrt(1 + gx * gx + gy * gy)
        ndl = np.clip((-gx * light[0] + gy * light[1]) * nz + nz * light[2], 0, 1)
        k = cid.max() + 1
        tone = rng.random(k).astype(np.float32)[cid]
        is_warm = (rng.random(k) < 0.3)[cid]
        base = np.where(is_warm[..., None], T.ramp(0.2 + 0.6 * tone, warm), T.ramp(0.25 + 0.5 * tone, stops))
        shade = T.soft_bands(np.clip(0.2 + 0.8 * ndl, 0, 1), 3, 0.6)
        grain = np.tanh(T.spectral(n, 0.9, seed + 30 + layer, n / 16, n / 2.5) * 0.5)
        col = base * (0.82 + 0.24 * shade + 0.06 * grain)[..., None]
        gap = np.clip(edge / 0.22, 0, 1) ** 0.8
        grit = T.ramp(T.norm01(T.spectral(n, 0.8, seed + 40 + layer, n / 8, n / 2)), pal["grit"])
        col = col * gap[..., None] + grit * (0.55 + 0.2 * shade[..., None]) * (1 - gap[..., None])
        h = dome * (0.6 + 0.4 * tone)
        if layer == 0:
            out, hgt = col, h
        else:
            # big stones only where they win (sit on top of the small ones)
            keep = (rng.random(k) < 0.12)[cid] & (edge > 0.08)
            a = keep.astype(np.float32)[..., None] * np.clip(edge / 0.1, 0, 1)[..., None]
            out = out * (1 - a) + col * a
            hgt = np.where(a[..., 0] > 0.5, 0.4 + 0.6 * h, hgt)
    # turf tufts in the gaps
    tm = T.norm01(T.fbm(n, 4, 5, seed=seed + 20))
    blades = T.spectral(n, 1.0, seed + 21, n / 12, n / 3, aniso=5.0, angle=math.pi / 2)
    tz = np.clip((tm - (1 - turf)) / 0.1, 0, 1) * np.clip(0.6 - hgt, 0, 1) * 1.6
    tcol = T.ramp(T.norm01(blades), pal["turf"][:3])
    a = np.clip(tz, 0, 1)[..., None]
    out = out * (1 - a) + tcol * a
    out = T.hue_drift(out, 0.6 * np.tanh(T.spectral(n, 2.4, seed + 22, 1, 8)), (0.05, 0.03, -0.02), (-0.03, 0.0, 0.05))
    return {"albedo": np.clip(out, 0, 1), "height": T.norm01(hgt), "rough": 0.88 - 0.1 * hgt}


def alpine_turf(n: int = 1024, pal: dict = ALPINE, seed: int = 0) -> Dict[str, np.ndarray]:
    """Short alpine turf: olive-green painted grass with small stones and tiny flowers."""
    base = T.paint_ground(n, pal["turf"], seed, macro_cells=3, stroke_scale=26.0, stroke_len=5.0, fine_scale=110.0,
                          bands=4, softness=0.5, hue=1.0, warm=(0.09, 0.07, -0.04), cool=(-0.05, 0.0, 0.05),
                          speckle=0.02, speckle_colors=pal["flowers"])
    blades = T.spectral(n, 1.0, seed + 11, n / 14, n / 4, aniso=6.0, angle=math.pi / 2)
    b = np.tanh(blades * 0.6)[..., None]
    rgb = np.clip(base["albedo"] * (1 + 0.12 * b), 0, 1)
    # a few pebbles
    f1, f2, cid = T.voronoi(n, cells=48, seed=seed + 12, jitter=1.0)
    rng = np.random.default_rng(seed + 13)
    pick = (rng.random(cid.max() + 1) < 0.15)[cid]
    size = rng.uniform(0.15, 0.3, cid.max() + 1).astype(np.float32)[cid]
    peb = np.clip((size - f1) / 0.06, 0, 1) * pick
    pc = T.ramp(0.35 + 0.5 * rng.random(cid.max() + 1).astype(np.float32)[cid], pal["gravel"])
    top = np.clip(1 - f1 / np.maximum(size, 1e-3), 0, 1)[..., None]
    a = peb[..., None]
    rgb = rgb * (1 - a) + pc * (0.8 + 0.35 * top) * a
    height = T.norm01(0.5 * base["height"] + 0.3 * T.norm01(blades) + 0.6 * peb * top[..., 0])
    return {"albedo": rgb, "height": height, "rough": 0.9}


def mountain_rock(n: int = 1024, stops: Sequence[Color] = ALPINE["far_rock"], seed: int = 0) -> Dict[str, np.ndarray]:
    """Distant mountain faces (seen at 40-150 m, planar UV stretched down steep slopes, which turns
    the cracks into gullies): big soft cel-banded planes, dark fissures, cool/warm drift."""
    base = T.paint_ground(n, stops, seed, macro_cells=2, stroke_scale=7.0, stroke_len=5.0, fine_scale=40.0,
                          bands=3, softness=0.35, hue=0.6, warm=(0.05, 0.03, 0.0), cool=(-0.03, 0.0, 0.05))
    with np.errstate(over="ignore"):
        cr = T.spectral(n, 1.6, seed + 9, 6, 60, aniso=2.5, angle=0.6)
    crack = (1 - np.abs(np.tanh(cr * 1.6))) ** 6
    rgb = base["albedo"] * (1 - 0.45 * crack)[..., None]
    height = T.norm01(base["height"] - 0.8 * crack)
    return {"albedo": np.clip(rgb, 0, 1), "height": height, "rough": 0.9}


def snow_ground(n: int = 1024, stops: Sequence[Color] = ALPINE["snow"], seed: int = 0) -> Dict[str, np.ndarray]:
    """Wind-packed snow: soft sastrugi ridges, cool blue shadows, bright tops."""
    rid = T.spectral(n, 2.2, seed + 1, 2, 40, aniso=4.0, angle=0.3)
    big = T.norm01(T.fbm(n, 4, 3, seed=seed + 2))
    fine = T.spectral(n, 1.0, seed + 3, 60, 300)
    v = T.norm01(0.5 * np.tanh(rid * 0.6) + 0.4 * big + 0.06 * np.tanh(fine), 0.01, 0.99)
    tone = 0.65 * T.soft_bands(v, 3, 0.6) + 0.35 * v
    rgb = T.ramp(0.25 + 0.75 * tone, stops)
    return {"albedo": rgb, "height": T.norm01(0.7 * T.norm01(rid) + 0.3 * big), "rough": 0.55 + 0.2 * (1 - v)}


def mossy_rock(n: int = 1024, rock: Sequence[Color] = FOREST["rock"], moss: Sequence[Color] = FOREST["moss"],
               seed: int = 0, amount: float = 0.35) -> Dict[str, np.ndarray]:
    """Rock surface with big moss patches (for forest boulders; UVs are planar on the rock)."""
    r = T.rock_surface(n, rock, seed, lichen=moss[2], lichen_amount=0.12, strata=0.15)
    mm = T.norm01(T.fbm(n, 4, 3, seed=seed + 9))
    m = moss_ground(n, moss, seed + 10)
    a = np.clip((mm - (1 - amount)) / 0.15, 0, 1)[..., None]
    rgb = r["albedo"] * (1 - a) + (m["albedo"] * 0.8) * a
    height = T.norm01(r["height"] * (1 - a[..., 0]) + (0.6 + 0.4 * m["height"]) * a[..., 0])
    rough = np.asarray(r["rough"]) * (1 - a[..., 0]) + 0.95 * a[..., 0]
    return {"albedo": rgb, "height": height, "rough": rough}


# =============================================================================
# UV strips
# =============================================================================
def fern_strip(stops: Sequence[Color] = FOREST["fern"], variants: int = 8, seed: int = 0) -> np.ndarray:
    """Fern frond strip: u = variant column, v = 0 at the stem base -> 1 at the frond tip
    (darker base, bright yellow-green tips)."""
    return T.foliage_gradient(stops, variants, width=16, height=128, seed=seed, bands=3, softness=0.5, noise=0.12)


def mushroom_strip(pal: dict = FOREST) -> np.ndarray:
    """Mushroom strip (rows: v 0..0.45 stem cream, 0.45..0.55 gills, 0.55..1 cap with dots).
    Columns: red-cap, ochre-cap."""
    H, Wc = 64, 32
    cap_cols = [pal["mushroom"][0], pal["mushroom"][1]]
    stem = np.asarray(pal["mushroom"][2], np.float32)
    img = np.zeros((H, Wc * len(cap_cols), 3), np.float32)
    v = (np.arange(H) + 0.5) / H
    for k, cc in enumerate(cap_cols):
        sl = slice(k * Wc, (k + 1) * Wc)
        img[:, sl] = stem
        img[(v >= 0.45) & (v < 0.55), sl] = stem * 0.7
        cap = np.asarray(cc, np.float32)
        rows = v >= 0.55
        grad = (0.75 + 0.35 * (v[rows] - 0.55) / 0.45)[:, None, None]
        img[rows, sl] = cap[None, None, :] * grad
    return np.clip(img, 0, 1)
