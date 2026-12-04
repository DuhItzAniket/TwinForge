"""Tropical Beach: a golden-hour cove with palms, driftwood and a turquoise sea (simulated test world).

Walkable core: dry pale sand with gentle rolling undulations (<= 8 deg) and a flat spawn
clearing, sloping down towards the sea (-x) where it turns into a darker wet-sand band; palms,
driftwood logs and dark rocks are the IR obstacles, and a ring of driftwood and rocks marks the
play area. Beyond it: the shoreline with lacy foam, a sea that is a transparent low-roughness
surface over a depth-graded water body (turquoise shallows -> deep blue), sea stacks, distant
islands, and a palm-covered hinterland rising into jungle hills.
"""
from __future__ import annotations

import math

import numpy as np

from . import _coast_common as CC
from . import props as P
from . import terrain as TR
from . import textures as T
from .base import (WorldInfo, WorldSpec, custom_xml, decor_geom, lights_xml, material_xml, mesh_asset_xml,
                   obstacle_geom, sun_direction, texture_xml)

VERSION = "2"
INFO = WorldInfo(
    id="beach", title="Tropical Beach",
    tagline="Golden-hour cove with palms, driftwood and a turquoise sea",
    description=("A warm late-afternoon tropical cove: dry sand with gentle dunes (slopes <= 8 deg) "
                 "sloping to a wet-sand band and the sea, palms, driftwood and rocks as IR obstacles, "
                 "shells and starfish, sea stacks and jungle hills. Simulated test environment."),
    order=50, accent_rgb=(0.23, 0.70, 0.78))

BOUNDS = 12.0
SPAWN = (0.0, 0.0, 0.0)
RING_R = 12.9
SEA = -0.62                     # sea level (m)
PAL = dict(T.PALETTES["beach"])
PAL.update({
    "sand": [CC.H("d8b688"), CC.H("e7c99b"), CC.H("f1d9ae"), CC.H("faeaca")],
    "wet_sand": [CC.H("ad936f"), CC.H("bea47f"), CC.H("ccb38f"), CC.H("d9c2a0")],
    "drift": [CC.H("5e5249"), CC.H("7b6d60"), CC.H("998a78"), CC.H("b6a891")],
    "palm_bark": [CC.H("52412f"), CC.H("7a644c"), CC.H("a38a69"), CC.H("cbb491")],
    "frond": [CC.H("1d4231"), CC.H("2d5f3c"), CC.H("527f46"), CC.H("93ad5e")],
    "bushleaf": [CC.H("173f28"), CC.H("245f33"), CC.H("3f8040"), CC.H("86b257")],
    "jungle": [CC.H("1f4a2e"), CC.H("2f6a38"), CC.H("4f8f42"), CC.H("8cba5a")],
    "rock": [CC.H("3d3a40"), CC.H("5c5658"), CC.H("857b74"), CC.H("b4a796")],
    "barnacle": CC.H("d9d2bf"),
    "cliff": [CC.H("3b3438"), CC.H("5a4e4c"), CC.H("7e6d64"), CC.H("a8927c")],
    "water": [CC.H("a6e6d2"), CC.H("62d8c9"), CC.H("2fbfc6"), CC.H("1ba2c0"), CC.H("1a86b6"), CC.H("1d6ca8")],
    "shell_cols": [[CC.H("c9b49a"), CC.H("f4ead8")], [CC.H("c77d86"), CC.H("f6c2c4")],
                   [CC.H("c8653f"), CC.H("f7a77a")], [CC.H("8b7aa8"), CC.H("d8cbe8")],
                   [CC.H("d8d2c8"), CC.H("ffffff")], [CC.H("d0571f"), CC.H("ff9a4d")],
                   [CC.H("b08060"), CC.H("ecc9a4")], [CC.H("3e2c1e"), CC.H("7d5f3a")]],
    "foam": (0.96, 0.98, 0.98),
})
SKY = dict(T.SKY_STYLES["beach"])
SKY.update(sun_az=318.0, sun_el=17.0, glow=0.7, disk=1.5, haze_band=0.45, haze_width=3.0,
           horizon=CC.H("f7dcbc"), horizon_warm=CC.H("ffc993"), cumulus=9, puffs=0.4, cirrus=0.5, seed=21)
SUN_AZ, SUN_EL = SKY["sun_az"], SKY["sun_el"]
MASK_HALF = 48.0
MASK_N = 1024


# ---------------------------------------------------------------------------
# geography
# ---------------------------------------------------------------------------
def shore_s(x, y):
    """Signed distance-like shore coordinate: grows towards the sea (-x); the coast is s ~ 15."""
    return -np.asarray(x) - 0.003 * np.asarray(y) ** 2 + 0.7 * np.sin(np.asarray(y) / 7.0 + 0.4)


def _profile(s):
    ss = TR.smoothstep
    return -0.45 * ss(3, 13, s) - 1.2 * ss(12, 26, s) - 5.0 * ss(22, 70, s) - 8.0 * ss(60, 200, s)


def _terrain(seed: int) -> TR.Heightfield:
    hf = TR.Heightfield(120.0, 1025)
    S = shore_s(hf.X, hf.Y)
    noise = TR.rolling_core(hf, amp=0.26, wl=(4.0, 12.0), seed=seed + 5, extent=17.0)
    noise = noise * TR.clearing_weight(hf.R, 1.6, 4.0) * (1.0 - 0.85 * TR.smoothstep(5.0, 12.5, S))
    prof = _profile(S)
    core = noise + prof
    for _ in range(12):
        if hf.max_slope_deg(BOUNDS + 2.0, h=core) <= 7.5:
            break
        noise = noise * 0.92
        core = noise + prof
    land = TR.backdrop_hills(hf, r0=BOUNDS + 8.0, r1=100.0, amp=9.0, seed=seed, wl=(14.0, 60.0), power=1.4,
                             base_rise=0.5)
    land = land * TR.smoothstep(4.0, -14.0, S)
    hf.h = core + land
    return hf


def _masks(seed: int, hf: TR.Heightfield):
    """wet-sand and foam masks on the MASK grid (row 0 = -y)."""
    xs = np.linspace(-MASK_HALF, MASK_HALF, MASK_N)
    X, Y = np.meshgrid(xs, xs)
    h = hf.height_at(X, Y)
    nz = T.spectral(MASK_N, 2.6, seed + 301, 4, 40)
    nz2 = T.spectral(MASK_N, 2.0, seed + 302, 12, 120)
    gate = T.spectral(MASK_N, 2.4, seed + 303, 3, 30)
    d = h - SEA
    top = 0.24 + 0.05 * nz
    wet = np.clip(0.5 - (d - top) / 0.05, 0, 1) * np.clip(0.5 + (d + 0.42) / 0.05, 0, 1)
    # lacy foam: swash line at the shore + broken breaker lines offshore
    lace = 0.55 + 0.45 * np.tanh(nz2 * 0.9)
    f1 = np.clip(1 - np.abs(d + 0.015 + 0.012 * nz) / 0.045, 0, 1) * lace
    f2 = np.clip(1 - np.abs(d + 0.38 + 0.03 * nz) / 0.035, 0, 1) * np.clip(0.5 + 0.8 * np.tanh(gate * 1.6 + 0.6), 0, 1)
    f3 = np.clip(1 - np.abs(d + 0.80 + 0.05 * nz) / 0.03, 0, 1) * np.clip(0.3 + 0.8 * np.tanh(gate * 1.6 - 0.2), 0, 1)
    foam = np.clip(np.maximum(np.maximum(f1 * 1.4, f2 * 1.25), f3 * 1.15), 0, 1)
    R = np.hypot(X, Y)
    foam *= R < MASK_HALF - 1.0
    wet *= R < MASK_HALF - 1.0
    return wet.astype(np.float32), foam.astype(np.float32)


def _layout(seed: int, gh):
    """Obstacles inside the bounds + the driftwood/rock ring. Hand-placed anchors (composition)
    plus blue-noise rocks; gaps >= 1.2 m, nothing within 2.4 m of the spawn."""
    rng = np.random.default_rng(seed + 77)

    def pol(r, deg):
        return (r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)))
    palms = []
    for (r, a, h, lean) in ((5.6, 152, 6.4, 0.42), (8.6, 212, 5.6, 0.36), (6.2, 38, 6.8, 0.22),
                            (9.6, 96, 5.2, 0.30), (7.4, -68, 6.0, 0.26), (10.4, 166, 5.0, 0.48)):
        x, y = pol(r, a)
        lean_dir = math.radians(180 + rng.uniform(-35, 35))       # palms lean towards the sea
        palms.append((x, y, h, lean, lean_dir))
    logs = []
    for (r, a, L, yaw) in ((4.6, 200, 1.9, 75), (8.2, -125, 2.2, 20), (8.8, 62, 1.7, -30)):
        x, y = pol(r, a)
        logs.append((x, y, L, math.radians(yaw), rng.uniform(0.12, 0.15)))
    guides = TR.guide_points(SPAWN)            # rocks on the AUTO heading (IR avoidance within ~40 s)
    av = [(x, y, 2.2) for x, y, *_ in palms] + [(x, y, L / 2 + 1.4) for x, y, L, *_ in logs] + [(0, 0, 3.0)]
    av += TR.guide_avoid(guides)
    rocks = TR.scatter(8, 3.0, 11.0, 2.4, seed=seed + 2, avoid=av)
    rocks = guides + [(x, y, rng.uniform(0.45, 0.8)) for x, y in rocks]
    # ring: driftwood logs (tangential) with a rock in every gap
    ring_logs, ring_rocks = [], []
    n = int(round(2 * math.pi * RING_R / 2.75))
    a0 = rng.uniform(0, 2 * math.pi)
    unit = 2 * math.pi / n
    for k in range(n):
        a = a0 + k * unit
        gap = rng.uniform(0.72, 0.85)                    # metres of arc left for the rock
        L = unit * RING_R - gap + 0.1                    # log ends tuck slightly behind the rocks
        am = a + (L / RING_R) / 2
        rr = RING_R + rng.uniform(-0.12, 0.12)
        ring_logs.append((rr * math.cos(am), rr * math.sin(am), L, am + math.pi / 2 + rng.uniform(-0.05, 0.05),
                          rng.uniform(0.13, 0.17), a))
        ag = a + (L - 0.05 + gap / 2) / RING_R
        rr = RING_R + rng.uniform(0.05, 0.25)
        ring_rocks.append((rr * math.cos(ag), rr * math.sin(ag), rng.uniform(0.66, 0.82)))
    return palms, logs, rocks, ring_logs, ring_rocks


# ---------------------------------------------------------------------------
def build(cfg, seed: int = 0) -> WorldSpec:
    c = CC.CoastCache(INFO.id, VERSION, seed, module=__name__)
    hf = TR.Heightfield(120.0, 1025)
    hf.h = c.array("heights", lambda: _terrain(seed).h).astype(np.float64)
    gh = hf.sampler()
    hf_file = c.file("terrain.hf", hf.write)
    masks = c.array("masks", lambda: np.stack(_masks(seed, hf)))
    wet_m, foam_m = masks[0], masks[1]
    wet_at = TR.mask_sampler(wet_m, MASK_HALF)
    wet_field = TR.mask_field(wet_m, MASK_HALF)
    foam_field = TR.mask_field(foam_m, MASK_HALF)
    nrm = lambda x, y: TR.surface_normal(gh, x, y, 0.25)
    palms, logs, rocks, ring_logs, ring_rocks = _layout(seed, gh)
    stats = c.json("stats", lambda: {
        "max_slope_bounds_deg": hf.max_slope_deg(BOUNDS),
        "max_slope_ring_deg": hf.max_slope_deg(RING_R + 1.0),
        "clearing_max_abs_mm": float(np.abs(hf.h[hf.R <= 1.6]).max() * 1000),
        "min_height_bounds_m": float(hf.h[hf.R <= BOUNDS].min()),
        "sea_level_m": SEA,
    })

    # ---- textures ----
    shell_speck = [CC.H("f6efe2"), CC.H("f3c9c4"), CC.H("e9b48e"), CC.H("cfc6d8")]
    sand, wets, rockm, drift, cliff, bark, sky, jungle = c.parallel(
        lambda: T.save_material(c, "sand", lambda: CC.ripple_sand(2048, PAL["sand"], seed, k=(30, 11), amp_ripple=0.12,
                                                                   warp=1.6, shade=0.025, speckle=0.05,
                                                                   speckle_colors=shell_speck, macro_keep=0.25), normal_strength=0.55),
        lambda: T.save_material(c, "wetsand", lambda: CC.wet_sand(1024, PAL["wet_sand"], seed + 1), normal_strength=1.2),
        lambda: T.save_material(c, "rock", lambda: T.rock_surface(1024, PAL["rock"], seed + 3, lichen=PAL["barnacle"],
                                                                  lichen_amount=0.14, strata=0.2), normal_strength=3.0),
        lambda: T.save_material(c, "drift", lambda: CC.driftwood_tex(512, PAL["drift"], seed + 4), normal_strength=2.5),
        lambda: T.save_material(c, "cliff", lambda: CC.strata_rock(1024, PAL["cliff"], seed + 14, bands=9,
                                                                   streaks=0.8), normal_strength=3.0),
        lambda: T.save_material(c, "palmbark", lambda: CC.palm_bark(512, PAL["palm_bark"], seed + 5), normal_strength=3.0),
        lambda: T.save_sky(c, "sky", lambda: CC.sky_cube_ext(1024, SKY)),
        lambda: T.save_material(c, "jungle", lambda: T.grass_ground(1024, {"grass": PAL["jungle"]}, seed + 6, flowers=0.0),
                                normal_strength=1.5))
    frond_png = c.file("frond_strip.png", lambda p: T.save_png(p, T.foliage_gradient(PAL["frond"], 8, seed=seed + 8,
                                                                                         bands=3, softness=0.5)))
    blade_png = c.file("blade_strip.png", lambda p: T.save_png(p, T.foliage_gradient(
        PAL["blade"], 8, seed=seed + 9, bands=4, softness=0.6, noise=0.1)))
    bush_png = c.file("bush_strip.png", lambda p: T.save_png(p, T.foliage_gradient(PAL["bushleaf"], 8, seed=seed + 13)))
    flower_png = c.file("flower_strip.png", lambda p: T.save_png(p, P.flower_strip(PAL["flowers"])))
    shell_png = c.file("shell_strip.png", lambda p: T.save_png(p, CC.palette_strip(PAL["shell_cols"], seed=seed + 10)))
    water_png = c.file("water_strip.png", lambda p: T.save_png(p, CC.palette_strip([PAL["water"]], width=8,
                                                                                   height=128, noise=0.0)))
    hill_png = c.file("hill_strip.png", lambda p: T.save_png(p, T.foliage_gradient(
        [CC.H("2c5e4a"), CC.H("3f7a5c"), CC.H("6a9c74"), CC.H("a9c9a4")], 1, width=64, height=128,
        seed=seed + 11, noise=0.05)))
    isle_png = c.file("isle_strip.png", lambda p: T.save_png(p, T.foliage_gradient(
        [CC.H("5f8a8c"), CC.H("7ea3a4"), CC.H("a9c3c2")], 1, width=32, height=64, seed=seed + 12, noise=0.03)))

    # ---- meshes ----
    def _palms_near():
        rng = np.random.default_rng(seed + 40)
        trunks, crowns = [], []
        for k, (x, y, h, lean, ld) in enumerate(palms):
            tr, cr, rb, top = CC.palm(seed * 10 + k, h, lean, variant=k % 8, lean_dir=ld)
            z = gh(x, y) - 0.06
            trunks.append(P.transform(tr, None, (x, y, z)))
            crowns.append(P.transform(cr, None, (x, y, z)))
        # palm grove on the land side beyond the ring + a few along the shore
        S = lambda x, y: float(shore_s(x, y))
        bg = TR.scatter(46, RING_R + 1.6, 55.0, 3.2, seed=seed + 41, accept=lambda x, y: S(x, y) < 9.0)
        for k, (x, y) in enumerate(bg):
            h = rng.uniform(5.0, 9.5)
            ld = math.atan2(-y, -x) + rng.uniform(-0.8, 0.8) if S(x, y) > 0 else rng.uniform(0, 6.28)
            tr, cr, rb, top = CC.palm(seed * 20 + k, h, rng.uniform(0.12, 0.45), variant=k % 8, lean_dir=ld,
                                      fronds=int(rng.integers(10, 14)), coconuts=rng.random() < 0.6)
            z = gh(x, y) - 0.08
            trunks.append(P.transform(tr, None, (x, y, z)))
            crowns.append(P.transform(cr, None, (x, y, z)))
        return [P.merge(trunks), P.merge(crowns)]

    def _far_trees():
        rng = np.random.default_rng(seed + 50)
        out = []
        pts = TR.scatter(520, 50.0, 116.0, 3.6, seed=seed + 51, accept=lambda x, y: float(shore_s(x, y)) < -2.0,
                         max_tries=60000)
        for k, (x, y) in enumerate(pts):
            if rng.random() < 0.55:
                m = CC.lowpoly_palm(seed * 7 + k, rng.uniform(7, 12), variant=k % 8)
            else:
                m = P.lowpoly_tree(seed * 7 + k, rng.uniform(6, 11), "broadleaf", variant=k % 8)
            out.append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y) - 0.3)))
        return [P.merge(out)]

    def _bushes():
        rng = np.random.default_rng(seed + 60)
        out = []
        pts = TR.scatter(260, RING_R + 0.9, 60.0, 1.3, seed=seed + 61, accept=lambda x, y: float(shore_s(x, y)) < 7.0)
        buckets = {}
        for k, (x, y) in enumerate(pts):
            d = math.hypot(x, y)
            r = rng.uniform(0.35, 0.9) * (1 + min(d - 14, 30) / 30)
            if d < 24.0:
                m = P.bush(seed * 31 + k, r, variant=k % 8)
            else:                                   # low-poly far bushes (keeps compile time down)
                m = P.canopy(seed * 31 + k, r, clusters=5, height=r * 1.2, variant=k % 8, subdiv=1, puff=0.5)
                m.v[:, 2] -= m.v[:, 2].min() + r * 0.12
            key = (int(math.floor(x / 25.0)), int(math.floor(y / 25.0)))
            buckets.setdefault(key, []).append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y) - 0.05)))
        return [P.merge(v) for _, v in sorted(buckets.items())]

    def _grass_chunks():
        protos = [P.grass_tuft(seed * 100 + k, blades=12, height=0.16 + 0.04 * (k % 4), spread=0.08,
                               width=0.008, variant=k % 8, curl=0.9) for k in range(10)]
        av = [(x, y, 0.5) for x, y, *_ in palms] + [(x, y, r * 0.7) for x, y, r in rocks]
        S = lambda x, y: float(shore_s(x, y))
        # dune grass grows in clumps on the land side only (clump centres + gaussian spread)
        rng = np.random.default_rng(seed + 73)
        pts = []
        centres = TR.scatter(70, 4.0, 45.0, 2.2, seed=seed + 70, avoid=av,
                             accept=lambda x, y: S(x, y) < -2.0 + 0.04 * math.hypot(x, y))
        for (cx, cy) in centres:
            k = int(rng.integers(10, 40)) if math.hypot(cx, cy) > 13 else int(rng.integers(5, 16))
            for _ in range(k):
                x, y = cx + rng.normal(0, 0.55), cy + rng.normal(0, 0.55)
                if math.hypot(x, y) > 2.0 and S(x, y) < 2.0:
                    pts.append((x, y))
        far = TR.scatter(2600, 16.0, 48.0, 0.45, seed=seed + 71, max_tries=60000,
                         accept=lambda x, y: S(x, y) < -4.0)
        return P.scatter_batch(pts + far, lambda i, r: protos[i % len(protos)], gh, chunk=14.0, seed=seed + 72,
                               normal_fn=nrm, scale_range=(0.7, 1.4))

    def _flowers():
        protos = [P.flower(seed * 50 + k, color=k % len(PAL["flowers"]), colors=len(PAL["flowers"]),
                           height=0.10 + 0.02 * (k % 3), petals=5, petal_len=0.03) for k in range(9)]
        rng = np.random.default_rng(seed + 80)
        pts = []
        for (cx, cy) in TR.scatter(22, 6.0, 30.0, 3.0, seed=seed + 81, accept=lambda x, y: float(shore_s(x, y)) < -3):
            for _ in range(int(rng.integers(8, 20))):
                x, y = cx + rng.normal(0, 0.8), cy + rng.normal(0, 0.8)
                if math.hypot(x, y) > 2.0:
                    pts.append((x, y))
        return P.scatter_batch(pts, lambda i, r: protos[i % len(protos)], gh, chunk=14.0, seed=seed + 82,
                               normal_fn=nrm, scale_range=(0.8, 1.3))

    def _shells():
        ncol = len(PAL["shell_cols"])
        kinds = ["scallop", "conch", "cowrie"]
        cols = [0, 6, 1, 4, 0, 2, 3, 6, 4, 1, 0, 2]
        protos = [CC.shell(seed * 40 + k, kinds[k % 3], color=cols[k], colors=ncol, size=0.035 + 0.01 * (k % 3))
                  for k in range(12)]
        stars = [CC.starfish(seed * 41 + k, color=5 if k % 2 == 0 else 1, colors=ncol, size=0.06 + 0.015 * k)
                 for k in range(3)]
        pebbles = [P.rock(seed * 42 + k, (0.03 + 0.008 * (k % 4),) * 2 + (0.02,), subdiv=1, flat_bottom=0.3)
                   for k in range(8)]
        av = [(x, y, 0.4) for x, y, *_ in palms] + [(x, y, r * 0.8) for x, y, r in rocks]
        S = lambda x, y: float(shore_s(x, y))
        pts_sh = TR.scatter(700, 1.7, 30.0, 0.25, seed=seed + 90, avoid=av, max_tries=60000,
                            accept=lambda x, y: (S(x, y) > 4.0 or (S(x, y) > -2 and math.sin(x * 12.9 + y * 7.3) > 0.5))
                            and gh(x, y) > SEA + 0.02)
        pts_st = TR.scatter(14, 6.0, 30.0, 2.0, seed=seed + 91, avoid=av,
                            accept=lambda x, y: wet_at(x, y) > 0.5 and gh(x, y) > SEA + 0.03)
        pts_pb = TR.scatter(1600, 1.7, 30.0, 0.18, seed=seed + 92, avoid=av, max_tries=60000,
                            accept=lambda x, y: gh(x, y) > SEA + 0.01)
        shells = P.scatter_batch(pts_sh + pts_st, lambda i, r: protos[i % 12] if i < len(pts_sh) else stars[i % 3],
                                 gh, chunk=16.0, seed=seed + 93, normal_fn=nrm, align_to_slope=1.0,
                                 scale_range=(0.8, 1.3))
        peb = P.scatter_batch(pts_pb, lambda i, r: pebbles[i % 8], gh, chunk=16.0, seed=seed + 94, normal_fn=nrm,
                              align_to_slope=1.0, scale_range=(0.6, 1.6), sink=0.005)
        return [m for _, m in shells], [m for _, m in peb]

    def _ground_cover():
        """Beach morning-glory vine mats (flat leaves + pink trumpet flowers) and fallen coconuts."""
        rng = np.random.default_rng(seed + 140)
        S = lambda x, y: float(shore_s(x, y))
        av = [(x, y, 0.9) for x, y, *_ in palms] + [(x, y, r + 0.3) for x, y, r in rocks] +              [(x, y, L / 2 + 0.3) for x, y, L, *_ in logs]
        leaves, flowers, nuts = [], [], []
        centres = TR.scatter(40, 2.6, 30.0, 1.6, seed=seed + 141, avoid=av, accept=lambda x, y: S(x, y) < 1.0)
        leaf = [P.blob(0.06, 1, seed * 3 + k, amp=0.2, squash=0.25) for k in range(4)]
        for L_ in leaf:
            L_.uv = np.stack([np.full(len(L_.v), 0.5 / 8 + (rng.integers(0, 8)) / 8),
                              np.clip(0.45 + L_.v[:, 2] * 8, 0.3, 0.9)], 1).astype(np.float32)
        fl = [P.flower(seed * 7 + k, color=k % 3, colors=len(PAL["flowers"]), height=0.035, petals=5, petal_len=0.028)
              for k in range(3)]
        for (cx, cy) in centres:
            nleaf = int(rng.integers(50, 110))
            ang = rng.uniform(0, 6.28)
            for j in range(nleaf):               # runners: leaves along a few curved lines
                a = ang + (j % 3) * 2.1 + rng.normal(0, 0.25)
                r = rng.uniform(0.0, 0.7) ** 0.8
                x, y = cx + r * math.cos(a + r * 0.8), cy + r * math.sin(a + r * 0.8)
                z = gh(x, y) + 0.004
                leaves.append(P.transform(leaf[j % 4], P.rot_z(rng.uniform(0, 6.28)), (x, y, z), rng.uniform(0.7, 1.3)))
                if j % 7 == 3:
                    flowers.append(P.transform(fl[j % 3], P.rot_z(rng.uniform(0, 6.28)), (x + 0.03, y, z),
                                               rng.uniform(0.8, 1.2)))
        ncol = len(PAL["shell_cols"])
        for k, (x, y) in enumerate(TR.scatter(9, 3.0, 13.0, 1.0, seed=seed + 142, avoid=av,
                                              accept=lambda x, y: S(x, y) < 9.0)):
            nut = P.blob(0.11, 2, seed * 5 + k, amp=0.1, squash=0.85)
            nut.v[:, 0] *= 1.15
            nut = P.make_mesh(nut.v + np.array([0, 0, 0.08], np.float32), nut.f)
            nut.uv = np.stack([np.full(len(nut.v), (ncol - 0.5) / ncol),
                               np.clip(0.2 + nut.v[:, 2] * 3, 0.05, 0.95)], 1).astype(np.float32)
            nuts.append(P.transform(nut, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y) - 0.02)))
        return [P.merge(leaves), P.merge(flowers), P.merge(nuts)]

    def _drift_decor():
        """Extra small driftwood twigs + a seaweed-free tide line (decor)."""
        rng = np.random.default_rng(seed + 95)
        out = []
        S = lambda x, y: float(shore_s(x, y))
        pts = TR.scatter(30, 14.0, 40.0, 2.5, seed=seed + 96, accept=lambda x, y: 9.0 < S(x, y) < 14.5)
        for k, (x, y) in enumerate(pts):
            out.append(CC.driftwood(seed * 61 + k, rng.uniform(0.6, 1.6), rng.uniform(0.04, 0.08), gh, x, y,
                                    rng.uniform(0, 6.28), stub=rng.random() < 0.6))
        return [P.merge(out)]

    def _sea():
        """(depth-graded opaque water body at SEA-0.35, transparent surface at SEA)."""
        xs = np.concatenate([np.arange(-8, -50, -0.4), np.arange(-50, -160, -3.0), np.arange(-160, -700, -25.0)])
        ys = np.concatenate([-np.arange(700, 160, -25.0), np.arange(-160, -70, 3.0), np.arange(-70, 70, 0.4),
                             np.arange(70, 160, 3.0), np.arange(160, 701, 25.0)])
        X, Y = np.meshgrid(xs, ys)
        ny, nx = X.shape
        Sv = shore_s(X, Y)
        dist = np.hypot(X, Y)
        hz = hf.height_at(X, Y)
        inside = (np.abs(X) < 119.5) & (np.abs(Y) < 119.5)
        depth = np.where(inside, SEA - hz, 20.0)
        keep_v = (Sv > 7.0) | ~inside
        i = np.arange(ny - 1)[:, None]
        j = np.arange(nx - 1)[None, :]
        a = (i * nx + j).reshape(-1)
        quads = np.stack([a, a + 1, a + nx + 1, a + nx], 1)
        kv = keep_v.reshape(-1)
        qk = kv[quads].any(1)
        F = np.concatenate([quads[qk][:, [0, 2, 1]], quads[qk][:, [0, 3, 2]]])
        # opaque water body: draped 1.5 cm over the sea bed in the shallows (so the colour gradient
        # starts right at the waterline), never closer than 6 cm to the surface, sinking with distance
        # (keeps depth precision far away)
        zb = np.minimum(hz + 0.015, SEA - 0.06 - 0.006 * np.maximum(dist - 25.0, 0.0))
        zb = np.where(inside, zb, SEA - 0.06 - 0.006 * np.maximum(dist - 25.0, 0.0))
        vb = np.clip(depth / 14.0, 0, 1) ** 0.6 * 0.94 + 0.03
        Vb = np.stack([X, Y, zb], -1).reshape(-1, 3)
        body = P.make_mesh(Vb, F, np.stack([np.full(X.size, 0.5), vb.reshape(-1)], 1))
        if np.mean(body.n[:, 2]) < 0:
            body = P.make_mesh(Vb, F[:, ::-1], body.uv)
        return [body]

    def _foam():
        return [P.drape_patch(lambda x, y: max(gh(x, y), SEA), foam_field, 34.0, step=0.1, lift=0.012, uv_tile=3.0,
                              center=(-22.0, 0.0))]

    def _wet():
        return [P.drape_patch(gh, wet_field, 36.0, step=0.14, lift=0.018, uv_tile=3.0, center=(-20.0, 0.0))]

    def _stacks():
        """Sea stacks / headland rocks and distant islands."""
        rng = np.random.default_rng(seed + 110)
        rocks_out, isles = [], []
        for k, (r, a, s) in enumerate(((38, 128, 7.0), (46, 136, 11.0), (58, 121, 5.0), (41, -126, 8.5),
                                       (55, -136, 12.0), (70, -118, 6.0), (33, 140, 3.2), (36, -140, 2.6))):
            x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
            m = P.rock(seed * 300 + k, (s * 1.1, s * 0.9, s * rng.uniform(1.1, 1.7)), subdiv=4, roughness=0.32,
                       uv_scale=0.8 / max(s * 0.35, 1.0))
            m = CC.cylinder_uv(m, tile=3.0)
            rocks_out.append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y) - s * 0.25)))
        for k, (r, a, s, hgt) in enumerate(((210, 162, 55, 14), (260, 194, 85, 22), (240, 222, 40, 9),
                                            (200, 140, 30, 8))):
            x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
            m = P.blob(1.0, 2, seed * 17 + k, amp=0.3, freq=1.4, squash=1.0)
            v = m.v * np.array([s, s * 0.45, hgt], np.float32)
            v[:, 2] = np.maximum(v[:, 2], 0) + SEA - 1.0
            m = P.make_mesh(v, m.f)
            m.uv = np.stack([np.full(len(v), 0.5), np.clip(v[:, 2] / hgt, 0.02, 0.98)], 1).astype(np.float32)
            isles.append(P.transform(m, P.rot_z(math.radians(a + 90)), (x, y, 0)))
        return [P.merge(rocks_out), P.merge(isles)]

    def _hills():
        return [CC.hill_arc(116.0, 30.0, seed + 120, math.radians(-112), math.radians(112), segments=110, rows=6,
                            depth=50.0, taper=0.12, base_z=-3.0),
              CC.hill_arc(150.0, 52.0, seed + 121, math.radians(-100), math.radians(100), segments=90, rows=5,
                          depth=60.0, taper=0.14, base_z=-3.0)]

    def _jungle_skirt():
        """Green ground cover over the hinterland hills (land side, r 24..118)."""
        def lift(X, Y, R, A, t):
            S = shore_s(X, Y)
            land = TR.smoothstep(-2.0, -9.0, S)
            return (-0.6 + (0.75 + 0.012 * R) * land) * 1.0 + (land - 1.0) * 3.0
        return [CC.polar_skirt(hf.height_at, math.radians(-118), math.radians(118), 26.0, 118.0, 260, 70, lift, None,
                               u_tile=6.0, rpow=1.4)]

    palm_files = CC.mesh_set(c, "palms", _palms_near)
    far_files = CC.mesh_set(c, "fartrees", _far_trees)
    bush_files = CC.mesh_set(c, "bushes", _bushes)
    grass_files = CC.mesh_set(c, "grass", _grass_chunks)
    flower_files = CC.mesh_set(c, "flowers", _flowers)

    def _shell_all():
        a, b = _shells()
        return [P.merge(a), P.merge(b)]
    shell_files = CC.mesh_set(c, "shells", _shell_all)
    drift_files = CC.mesh_set(c, "driftdecor", _drift_decor)
    cover_files = CC.mesh_set(c, "cover", _ground_cover)
    sea_files = CC.mesh_set(c, "sea", _sea)
    foam_files = CC.mesh_set(c, "foam", _foam)
    wet_files = CC.mesh_set(c, "wet", _wet)
    stack_files = CC.mesh_set(c, "stacks", _stacks)
    hill_files = CC.mesh_set(c, "hills", _hills)
    skirt_files = CC.mesh_set(c, "skirt", _jungle_skirt)
    rock_files = []
    for k, (x, y, s) in enumerate(rocks):
        rock_files.append(c.file(f"rock_{k}.msh", lambda p, k=k, s=s: P.write_msh(
            p, P.rock(seed * 200 + k, (s * 1.35, s, s * 0.8), subdiv=3))))
    ring_rock_protos = []
    for k in range(8):
        ring_rock_protos.append(c.file(f"ringrock_{k}.msh", lambda p, k=k: P.write_msh(
            p, P.rock(seed * 210 + k, (1.0, 0.85, 0.62), subdiv=3))))
    log_files = []
    for k, (x, y, L, yaw, r) in enumerate(logs):
        log_files.append(c.file(f"log_{k}.msh", lambda p, k=k, x=x, y=y, L=L, yaw=yaw, r=r: P.write_msh(
            p, CC.driftwood(seed * 220 + k, L, r, gh, x, y, yaw))))
    ringlog_files = []
    for k, (x, y, L, yaw, r, _a) in enumerate(ring_logs):
        ringlog_files.append(c.file(f"ringlog_{k}.msh", lambda p, k=k, x=x, y=y, L=L, yaw=yaw, r=r: P.write_msh(
            p, CC.driftwood(seed * 230 + k, L, r, gh, x, y, yaw))))

    # ---- assets ----
    A = [T.sky_texture_xml("sky", sky)]
    for nm, files in (("w_sand", sand), ("w_wet", wets), ("w_rock", rockm), ("w_drift", drift), ("w_cliff", cliff), ("w_pbark", bark),
                      ("w_jungle", jungle)):
        A.append(T.pbr_texture_xml(nm, files))
    for nm, pth in (("w_frond_rgb", frond_png), ("w_bushleaf_rgb", bush_png), ("w_blade_rgb", blade_png), ("w_flower_rgb", flower_png),
                    ("w_shell_rgb", shell_png), ("w_waterbody_rgb", water_png), ("w_hill_rgb", hill_png),
                    ("w_isle_rgb", isle_png)):
        A.append(texture_xml(nm, pth, colorspace="sRGB"))
    A.append(hf.asset_xml("w_terrain", hf_file, base=2.0))
    A.append(material_xml("w_ground", rgb="w_sand_rgb", normal="w_sand_n", orm="w_sand_orm", roughness=1.0,
                          texrepeat=(60, 60)))
    A.append(material_xml("w_wet", rgb="w_wet_rgb", normal="w_wet_n", orm="w_wet_orm", roughness=1.0))
    A.append(material_xml("w_rock", rgb="w_rock_rgb", normal="w_rock_n", orm="w_rock_orm", roughness=1.0))
    A.append(material_xml("w_drift", rgb="w_drift_rgb", normal="w_drift_n", orm="w_drift_orm", roughness=1.0))
    A.append(material_xml("w_cliff", rgb="w_cliff_rgb", normal="w_cliff_n", orm="w_cliff_orm", roughness=1.0))
    A.append(material_xml("w_pbark", rgb="w_pbark_rgb", normal="w_pbark_n", orm="w_pbark_orm", roughness=1.0))
    A.append(material_xml("w_jungle", rgb="w_jungle_rgb", normal="w_jungle_n", orm="w_jungle_orm", roughness=1.0))
    A.append(material_xml("w_frond", rgb="w_frond_rgb", roughness=0.7))
    A.append(material_xml("w_blade", rgb="w_blade_rgb", roughness=0.75))
    A.append(material_xml("w_bushleaf", rgb="w_bushleaf_rgb", roughness=0.75))
    A.append(material_xml("w_flower", rgb="w_flower_rgb", roughness=0.6))
    A.append(material_xml("w_shell", rgb="w_shell_rgb", roughness=0.45))
    # note: emission multiplies the material rgba (white here), not the texture -> never use it on textured water
    A.append(material_xml("w_waterbody", rgb="w_waterbody_rgb", roughness=0.78))
    A.append(material_xml("w_foam", rgba=PAL["foam"] + (1.0,), roughness=0.55))
    A.append(material_xml("w_hill", rgb="w_hill_rgb", roughness=1.0))
    A.append(material_xml("w_isle", rgb="w_isle_rgb", roughness=1.0))
    meshes = []
    for nm, files in (("palms", palm_files), ("fartrees", far_files), ("bushes", bush_files), ("grass", grass_files),
                      ("flowers", flower_files), ("shells", shell_files), ("driftdecor", drift_files), ("cover", cover_files),
                      ("sea", sea_files), ("foam", foam_files), ("wet", wet_files), ("stacks", stack_files),
                      ("hills", hill_files), ("skirt", skirt_files)):
        for k, p in enumerate(files):
            A.append(mesh_asset_xml(f"w_{nm}_{k}", p))
            meshes.append((nm, k))
    for k, p in enumerate(rock_files):
        A.append(mesh_asset_xml(f"w_rock_{k}", p))
    for k, p in enumerate(ring_rock_protos):
        A.append(mesh_asset_xml(f"w_ringrock_{k}", p))
    for k, p in enumerate(log_files):
        A.append(mesh_asset_xml(f"w_log_{k}", p))
    for k, p in enumerate(ringlog_files):
        A.append(mesh_asset_xml(f"w_ringlog_{k}", p))

    # ---- worldbody ----
    sd = sun_direction(SUN_AZ, SUN_EL)
    W = [lights_xml(sun_dir=sd, sun_intensity=105000.0, sun_rgb=(1.0, 0.86, 0.66), ibl_texture="sky",
                    ibl_intensity=24000.0, bulbradius=0.05)]
    W.append(hf.geom_xml("floor", "w_terrain", "w_ground", cfg))
    mat = {"palms": ["w_pbark", "w_frond"], "fartrees": "w_bushleaf", "bushes": "w_bushleaf", "grass": "w_blade",
           "flowers": "w_flower", "shells": ["w_shell", "w_rock"], "driftdecor": "w_drift", "cover": ["w_bushleaf", "w_flower", "w_shell"],
           "sea": "w_waterbody", "foam": "w_foam", "wet": "w_wet", "stacks": ["w_cliff", "w_isle"],
           "hills": "w_hill", "skirt": "w_jungle"}
    noshadow = ("sea", "foam", "wet", "hills", "skirt", "shells")
    for nm, k in meshes:
        mt = mat[nm][k] if isinstance(mat[nm], list) else mat[nm]
        extra = 'castshadow="false"' if nm in noshadow or (nm == "stacks" and k == 1) else ""
        W.append(decor_geom(f"decor_{nm}_{k}", mesh=f"w_{nm}_{k}", material=mt, extra=extra))
    minimap = [("water", -40.0, 0.0, 25.0)]
    for k, (x, y, h, lean, ld) in enumerate(palms):
        z = gh(x, y)
        r0 = (0.10 + 0.010 * h) * 1.45 * 0.72
        W.append(obstacle_geom(f"obs_palm_{k}", cfg, gtype="cylinder", size=(r0, 0.45), pos=(x, y, z + 0.3),
                               material="w_pbark"))
        minimap.append(("tree", x, y, round(h * 0.3, 2)))
    for k, (x, y, s) in enumerate(rocks):
        W.append(obstacle_geom(f"obs_rock_{k}", cfg, gtype="mesh", mesh=f"w_rock_{k}", size=None,
                               pos=(x, y, gh(x, y) - s * 0.10), material="w_rock"))
        minimap.append(("rock", x, y, round(s * 0.6, 2)))
    for k, (x, y, L, yaw, r) in enumerate(logs):
        W.append(obstacle_geom(f"obs_log_{k}", cfg, gtype="mesh", mesh=f"w_log_{k}", size=None, pos=(0, 0, 0),
                               material="w_drift"))
        minimap.append(("wall", x, y, L / 2, r, yaw))
    for k, (x, y, L, yaw, r, _a) in enumerate(ring_logs):
        W.append(obstacle_geom(f"obs_ringlog_{k}", cfg, gtype="mesh", mesh=f"w_ringlog_{k}", size=None,
                               pos=(0, 0, 0), material="w_drift"))
        minimap.append(("wall", x, y, L / 2, r, yaw))
    rr = np.random.default_rng(seed + 130)
    for k, (x, y, s) in enumerate(ring_rocks):
        yaw = rr.uniform(0, 2 * math.pi)
        W.append(obstacle_geom(f"obs_ringrock_{k}", cfg, gtype="mesh", mesh=f"w_ringrock_{k % 8}", size=None,
                               pos=(x, y, gh(x, y) - 0.06 * s), material="w_rock",
                               quat=(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))))
        minimap.append(("rock", x, y, round(s * 0.5, 2)))

    def surface_at(x: float, y: float) -> str:
        if gh(x, y) < SEA:
            return "water"
        if wet_at(x, y) > 0.5:
            return "wet_sand"
        return "sand"

    def geom_surface(name: str) -> str:
        if name.startswith(("obs_palm", "obs_log", "obs_ringlog")):
            return "wood"
        return "rock"

    fog = (0.97, 0.86, 0.74)
    flags = T.grading_flags("golden_hour", fog_rgb=fog, fog_density=0.0018, fog_distance=30.0, fog_cut__off__distance=760.0,
                            cg_temperature=0.14, cg_vibrance=1.25, cg_saturation=1.06, bloom_strength=0.12,
                            vignette_midpoint=0.65)
    st = dict(stats)
    st.update(n_palms=len(palms), n_rocks=len(rocks), n_logs=len(logs), n_ring_logs=len(ring_logs),
              n_ring_rocks=len(ring_rocks))
    return WorldSpec(
        id=INFO.id, title=INFO.title,
        assets_xml="\n    ".join(A), worldbody_xml="\n    ".join(W), custom_xml=custom_xml(flags),
        visual_xml='<map znear="0.02" zfar="800"/><quality shadowsize="4096"/>',
        spawn=SPAWN, ground_height=gh, bounds_radius=BOUNDS, minimap=minimap,
        sky_rgb=tuple(SKY["zenith"]), fog_rgb=fog, clear_rgb=tuple(SKY["horizon"]),
        surface_at=surface_at, geom_surface=geom_surface, ambient="beach", default_surface="sand",
        ground_rgb=tuple(PAL["sand"][2]),
        hero_camera=dict(distance=1.45, azimuth=200.0, elevation=-7.0, lookat_z=0.22, wide_distance=11.0),
        stats=st,
    )
