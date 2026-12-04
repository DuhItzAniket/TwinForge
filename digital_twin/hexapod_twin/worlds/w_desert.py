"""Dune Desert: wind-rippled sand under a harsh high sun (simulated test world).

Walkable core: rippled sand with gentle rolling undulations (<= 8 deg), a flat spawn clearing
and a few flat sandstone slabs (walkable, "rock" footsteps). IR obstacles: saguaro-like cacti
(capsule colliders inside ribbed meshes), squat barrel cacti and sandstone boulders; a ring of
sandstone boulders keeps the autonomous robot inside. Decor: desert shrubs with yellow
blooms, dry grass, pebbles. Backdrop: big transverse dunes (asymmetric ridged profiles) that
grow with distance, scattered far cacti, and layered sandstone mesas on a warm hazy horizon.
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
    id="desert", title="Dune Desert",
    tagline="Wind-rippled dunes, saguaros and sandstone mesas",
    description=("A bright desert basin: wind-rippled sand with gentle rolling ground (slopes <= 8 deg), "
                 "saguaro and barrel cacti and sandstone boulders as IR obstacles, desert shrubs, big dunes "
                 "and layered mesas on a hazy horizon under a harsh high sun. Simulated test environment."),
    order=60, accent_rgb=(0.89, 0.62, 0.33))

BOUNDS = 12.0
SPAWN = (0.0, 0.0, 0.0)
RING_R = 12.9
WIND = math.radians(28.0)          # dune wind direction (ripples and dunes are perpendicular to it)
PAL = dict(T.PALETTES["desert"])
PAL.update({
    "sand": [CC.H("c98d55"), CC.H("dca66c"), CC.H("ebc18a"), CC.H("f6dcae")],
    "slab": [CC.H("6e4535"), CC.H("8e5a44"), CC.H("ad7656"), CC.H("c99572")],
    "sandstone": [CC.H("7a4636"), CC.H("9e604a"), CC.H("c48a67"), CC.H("e8c29c")],
    "mesa": [CC.H("8a4a35"), CC.H("ad6646"), CC.H("cc8a62"), CC.H("e8bb92")],
    "cactus": [CC.H("2d5238"), CC.H("3f6c45"), CC.H("62905a"), CC.H("9fbf7a")],
    "shrub": [CC.H("4a5040"), CC.H("646e55"), CC.H("879173"), CC.H("b4bb98")],
    "dry": [CC.H("8a7444"), CC.H("ae9558"), CC.H("cdb877"), CC.H("eadba6")],
    "flowers": [CC.H("ffd23f"), CC.H("ff9f3f"), CC.H("ff6f91"), CC.H("f7f1e3")],
    "far_dune": [CC.H("c7884f"), CC.H("dba56d"), CC.H("efc995")],
})
SKY = dict(T.SKY_STYLES["desert"])
SKY.update(sun_az=135.0, sun_el=56.0, zenith=CC.H("3d7cc9"), mid=CC.H("8ab5dd"), horizon=CC.H("f3e3c8"),
           horizon_warm=CC.H("f8dcb0"), glow=0.45, haze_band=0.5, haze_width=4.0, low_tint=0.35,
           low_rgb=CC.H("f1d6ae"), cumulus=4, cumulus_scale=0.75, puffs=0.15, cirrus=0.55, seed=23)
SUN_AZ, SUN_EL = SKY["sun_az"], SKY["sun_el"]
MASK_HALF = 24.0
MASK_N = 768


# ---------------------------------------------------------------------------
# geography
# ---------------------------------------------------------------------------
def _terrain(seed: int) -> TR.Heightfield:
    hf = TR.Heightfield(120.0, 1025)
    core = TR.rolling_core(hf, amp=0.27, wl=(4.0, 12.0), seed=seed + 3, extent=17.0)
    core = core * TR.clearing_weight(hf.R, 1.6, 4.0)
    core = TR.limit_slope(hf, core, max_deg=7.5, r_max=BOUNDS + 2.0)
    R = hf.R
    big = CC.dune_field(hf.X, hf.Y, 42.0, WIND, seed=seed + 11, warp=0.35, stoss=0.74, sharp=1.3)
    small = CC.dune_field(hf.X, hf.Y, 13.0, WIND + 0.25, seed=seed + 12, warp=0.5, stoss=0.7, sharp=1.2)
    dunes = 11.0 * TR.smootherstep(BOUNDS + 10.0, 95.0, R) * big + \
        1.6 * TR.smootherstep(BOUNDS + 6.0, 40.0, R) * small
    dunes = TR.lowpass(dunes, hf.dx, 2.5)
    bowl = 2.0 * TR.smootherstep(BOUNDS + 8.0, 110.0, R)
    hf.h = core + dunes * TR.smoothstep(BOUNDS + 5.0, BOUNDS + 12.0, R) + bowl
    return hf


def _slab_mask(seed: int, hf: TR.Heightfield) -> np.ndarray:
    """Flat sandstone slabs poking through the sand (walkable, 'rock' footsteps)."""
    rng = np.random.default_rng(seed + 400)
    xs = np.linspace(-MASK_HALF, MASK_HALF, MASK_N)
    X, Y = np.meshgrid(xs, xs)
    d = np.full(X.shape, 1e9)
    for _ in range(9):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(3.5, 16.0)
        cx, cy = r * math.cos(a), r * math.sin(a)
        rx, ry = rng.uniform(0.6, 1.4), rng.uniform(0.4, 0.9)
        th = rng.uniform(0, math.pi)
        u = (X - cx) * math.cos(th) + (Y - cy) * math.sin(th)
        v = -(X - cx) * math.sin(th) + (Y - cy) * math.cos(th)
        d = np.minimum(d, np.hypot(u / rx, v / ry) - 1.0)
    edge = T.spectral(MASK_N, 2.2, seed + 401, 6, 60) * 0.18
    m = np.clip(0.5 - (d + edge) / 0.15, 0, 1)
    m *= np.hypot(X, Y) > 2.2
    return m.astype(np.float32)


def _layout(seed: int, slab_at):
    rng = np.random.default_rng(seed + 77)

    def pol(r, deg):
        return (r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)))
    sag = []
    for (r, a, h, arms) in ((5.4, 160, 2.9, 2), (8.0, 40, 2.2, 1), (7.0, -95, 3.3, 3), (10.2, 115, 2.0, 0),
                            (9.6, -150, 2.6, 2), (4.8, -30, 1.7, 1)):
        x, y = pol(r, a)
        sag.append((x, y, h, arms, rng.uniform(0.16, 0.21)))
    guides = TR.guide_points(SPAWN)            # sandstone boulders on the AUTO heading (IR within ~40 s)
    av = [(x, y, 2.0) for x, y, *_ in sag] + [(0, 0, 2.8)] + TR.guide_avoid(guides)
    barrels = TR.scatter(5, 3.2, 11.0, 2.4, seed=seed + 3, avoid=av, accept=lambda x, y: slab_at(x, y) < 0.3)
    barrels = [(x, y, rng.uniform(0.26, 0.36)) for x, y in barrels]
    av += [(x, y, 1.6) for x, y, _ in barrels]
    rocks = TR.scatter(7, 3.0, 11.0, 2.4, seed=seed + 2, avoid=av)
    rocks = guides + [(x, y, rng.uniform(0.5, 0.85)) for x, y in rocks]
    # ring: sandstone boulders every ~0.95 m (gaps < robot width)
    ring = []
    n = int(round(2 * math.pi * RING_R / 0.95))
    a0 = rng.uniform(0, 2 * math.pi)
    for k in range(n):
        a = a0 + 2 * math.pi * k / n + rng.uniform(-0.01, 0.01)
        rr = RING_R + rng.uniform(-0.2, 0.25)
        # long axis (local x) along the ring: overlapping rocks leave no robot-sized gaps
        ring.append((rr * math.cos(a), rr * math.sin(a), rng.uniform(0.78, 1.0), a + math.pi / 2 + rng.uniform(-0.25, 0.25)))
    return sag, barrels, rocks, ring


# ---------------------------------------------------------------------------
def build(cfg, seed: int = 0) -> WorldSpec:
    c = CC.CoastCache(INFO.id, VERSION, seed, module=__name__)
    hf = TR.Heightfield(120.0, 1025)
    hf.h = c.array("heights", lambda: _terrain(seed).h).astype(np.float64)
    gh = hf.sampler()
    hf_file = c.file("terrain.hf", hf.write)
    slab_m = c.array("slab_mask", lambda: _slab_mask(seed, hf))
    slab_at = TR.mask_sampler(slab_m, MASK_HALF)
    slab_field = TR.mask_field(slab_m, MASK_HALF)
    nrm = lambda x, y: TR.surface_normal(gh, x, y, 0.25)
    sag, barrels, rocks, ring = _layout(seed, slab_at)
    stats = c.json("stats", lambda: {
        "max_slope_bounds_deg": hf.max_slope_deg(BOUNDS),
        "max_slope_ring_deg": hf.max_slope_deg(RING_R + 1.0),
        "clearing_max_abs_mm": float(np.abs(hf.h[hf.R <= 1.6]).max() * 1000),
        "max_dune_height_m": float(hf.h.max()),
    })

    # ---- textures ----
    kx = int(round(34 * math.cos(WIND)))
    ky = int(round(34 * math.sin(WIND)))
    sand, slab, sst, mesam, cact, sky = c.parallel(
        lambda: T.save_material(c, "sand", lambda: CC.ripple_sand(2048, PAL["sand"], seed, k=(kx, ky), amp_ripple=0.5,
                                                                   warp=1.8, shade=0.045, macro_keep=0.25,
                                                                   speckle=0.03, speckle_colors=[CC.H("b8764a"),
                                                                                                 CC.H("8a5a3c")]),
                                normal_strength=1.0),
        lambda: T.save_material(c, "slab", lambda: CC.strata_rock(1024, PAL["slab"], seed + 1, bands=6, streaks=0.3),
                                normal_strength=2.0),
        lambda: T.save_material(c, "sandstone", lambda: CC.strata_rock(1024, PAL["sandstone"], seed + 2, bands=8,
                                                                       streaks=0.5, facets=0.3), normal_strength=3.0),
        lambda: T.save_material(c, "mesa", lambda: CC.strata_rock(1024, PAL["mesa"], seed + 3, bands=11, streaks=0.9,
                                                                  accent=CC.H("f0d2b0")), normal_strength=2.5),
        lambda: T.save_material(c, "cactus", lambda: CC.ribbed_skin(512, PAL["cactus"], seed + 4, ribs=12, areoles=8),
                                normal_strength=3.0),
        lambda: T.save_sky(c, "sky", lambda: CC.sky_cube_ext(1024, SKY)))
    shrub_png = c.file("shrub_strip.png", lambda p: T.save_png(p, T.foliage_gradient(PAL["shrub"], 8, seed=seed + 8,
                                                                                         hue=0.6)))
    dry_png = c.file("dry_strip.png", lambda p: T.save_png(p, T.foliage_gradient(PAL["dry"], 8, seed=seed + 9, bands=4,
                                                                                     softness=0.6, noise=0.1)))
    flower_png = c.file("flower_strip.png", lambda p: T.save_png(p, P.flower_strip(PAL["flowers"],
                                                                                     stem=(0.42, 0.48, 0.28))))
    dune_png = c.file("dune_strip.png", lambda p: T.save_png(p, T.foliage_gradient(
        PAL["far_dune"], 1, width=64, height=128, seed=seed + 10, noise=0.04)))

    # ---- meshes ----
    def _cacti():
        """Obstacle saguaros (visual meshes; colliders are capsules) + barrel cacti + far saguaros."""
        rng = np.random.default_rng(seed + 40)
        parts = []
        for k, (x, y, h, arms, r) in enumerate(sag):
            m, _ = CC.saguaro(seed * 10 + k, h, r, arms=arms)
            parts.append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y))))
        for k, (x, y, r) in enumerate(barrels):
            m = CC.barrel_cactus(seed * 11 + k, height=r * 1.6, radius=r * 0.62, ribs=12)
            parts.append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y))))
        far = TR.scatter(90, RING_R + 2.5, 75.0, 3.5, seed=seed + 41)
        for k, (x, y) in enumerate(far):
            h = rng.uniform(1.8, 4.2)
            m, _ = CC.saguaro(seed * 12 + k, h, h * 0.075, arms=int(rng.integers(0, 4)), segments=16, ribs=8)
            parts.append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y) - 0.05)))
        return [P.merge(parts[:len(sag) + len(barrels)]), P.merge(parts[len(sag) + len(barrels):])]

    def _flowers_on_cacti():
        """Small blooms on barrel cacti tops and on some shrubs."""
        rng = np.random.default_rng(seed + 45)
        out = []
        fl = [P.flower(seed * 9 + k, color=k % 3, colors=len(PAL["flowers"]), height=0.02, petals=7, petal_len=0.025)
              for k in range(3)]
        for k, (x, y, r) in enumerate(barrels):
            top = gh(x, y) + r * 1.6 - 0.01
            for j in range(int(rng.integers(3, 6))):
                a = rng.uniform(0, 6.28)
                rr = r * 0.62 * rng.uniform(0.1, 0.45)
                out.append(P.transform(fl[(k + j) % 3], P.rot_z(a), (x + rr * math.cos(a), y + rr * math.sin(a), top)))
        return [P.merge(out)]

    def _shrubs():
        rng = np.random.default_rng(seed + 60)
        av = [(x, y, 0.5) for x, y, *_ in sag] + [(x, y, r) for x, y, r in rocks] + [(x, y, 0.4) for x, y, _ in barrels]
        near = TR.scatter(70, 2.2, RING_R + 1.0, 1.1, seed=seed + 61, avoid=av, accept=lambda x, y: slab_at(x, y) < 0.3)
        far = TR.scatter(380, RING_R + 1.0, 70.0, 2.0, seed=seed + 62)
        flowers = []
        fl = [P.flower(seed * 13 + k, color=k % 4, colors=len(PAL["flowers"]), height=0.09, petals=6, petal_len=0.02)
              for k in range(4)]
        buckets = {}
        for k, (x, y) in enumerate(near + far):
            near_k = k < len(near)
            r = rng.uniform(0.16, 0.34) if near_k else rng.uniform(0.25, 0.7)
            if near_k:
                m = P.bush(seed * 31 + k, r, variant=k % 8)
            else:                                   # low-poly far shrubs (keeps compile time down)
                m = P.canopy(seed * 31 + k, r, clusters=5, height=r * 1.2, variant=k % 8, subdiv=1, puff=0.4)
                m.v[:, 2] -= m.v[:, 2].min() + r * 0.12
            z = gh(x, y) - 0.03
            key = (int(math.floor(x / 25.0)), int(math.floor(y / 25.0)))
            buckets.setdefault(key, []).append(
                P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, z), (1.0, 1.0, rng.uniform(0.6, 0.85))))
            if near_k and rng.random() < 0.5:
                for j in range(int(rng.integers(3, 8))):
                    a = rng.uniform(0, 6.28)
                    rr = rng.uniform(0.1, 0.9) * r
                    flowers.append(P.transform(fl[(k + j) % 4], P.rot_z(a),
                                               (x + rr * math.cos(a), y + rr * math.sin(a), z + r * 0.55)))
        return [P.merge(v) for _, v in sorted(buckets.items())], P.merge(flowers)

    def _grass():
        protos = [P.grass_tuft(seed * 100 + k, blades=10, height=0.12 + 0.05 * (k % 4), spread=0.07,
                               width=0.006, variant=k % 8, curl=1.2) for k in range(10)]
        av = [(x, y, 0.45) for x, y, *_ in sag] + [(x, y, r * 0.8) for x, y, r in rocks]
        rng = np.random.default_rng(seed + 70)
        pts = []
        for (cx, cy) in TR.scatter(55, 2.5, 30.0, 1.8, seed=seed + 71, avoid=av,
                                   accept=lambda x, y: slab_at(x, y) < 0.3):
            for _ in range(int(rng.integers(3, 12))):
                x, y = cx + rng.normal(0, 0.35), cy + rng.normal(0, 0.35)
                if math.hypot(x, y) > 1.8:
                    pts.append((x, y))
        return P.scatter_batch(pts, lambda i, r: protos[i % len(protos)], gh, chunk=16.0, seed=seed + 72,
                               normal_fn=nrm, scale_range=(0.7, 1.5))

    def _pebbles():
        protos = [P.rock(seed * 42 + k, (0.04 + 0.012 * (k % 4), 0.035 + 0.01 * (k % 3), 0.025), subdiv=1,
                         flat_bottom=0.3) for k in range(8)]
        av = [(x, y, 0.3) for x, y, *_ in sag] + [(x, y, r * 0.7) for x, y, r in rocks]
        pts = TR.scatter(1300, 1.7, 26.0, 0.25, seed=seed + 80, avoid=av, max_tries=50000)
        b = P.scatter_batch(pts, lambda i, r: protos[i % 8], gh, chunk=26.0, seed=seed + 81, normal_fn=nrm,
                            align_to_slope=1.0, scale_range=(0.6, 1.8), sink=0.006)
        return [P.merge([m for _, m in b])]

    def _slabs():
        return [P.drape_patch(gh, slab_field, MASK_HALF - 0.5, step=0.1, lift=0.025, uv_tile=2.0)]

    def _outcrops():
        """Mid-distance sandstone outcrops and boulder piles (decor, cylindrical strata UVs)."""
        rng = np.random.default_rng(seed + 90)
        out = []
        for k, (x, y) in enumerate(TR.scatter(60, 20.0, 80.0, 9.0, seed=seed + 91)):
            if len(out) >= 26:
                break
            s = rng.uniform(1.5, 5.0)
            hz = s * rng.uniform(0.6, 1.1)
            lo, hi = CC.footprint_relief(gh, x, y, s * 0.75)
            if hi - lo > 0.45 * hz:                 # steep dune face: the outcrop would look stuck on
                continue
            m = P.rock(seed * 300 + k, (s * 1.4, s, hz), subdiv=3, roughness=0.25)
            m = CC.cylinder_uv(m, tile=max(1.5, s * 0.6))
            m = P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, 0.0))
            # base follows the dune (sunk by a skirt of 12 % of the size): no floating edges on slopes
            out.append(CC.seat_on_ground(m, gh, sink=0.12 * s, fade=0.55, v_tile=max(1.5, s * 0.6)))
        return [P.merge(out)]

    def _mesas():
        rng = np.random.default_rng(seed + 100)
        out = []
        spots = [(170, 150, 40, 70), (215, 178, 55, 95), (190, 205, 28, 60), (250, 230, 45, 80), (160, 255, 22, 48),
                 (230, 300, 60, 85), (200, 340, 30, 55), (260, 20, 50, 90), (180, 55, 26, 52), (240, 95, 35, 70),
                 (275, 125, 70, 100)]
        for k, (r, a, rad, hgt) in enumerate(spots):
            x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
            r, rad, hgt = r * 1.15, rad * 0.95, hgt * 0.85
            x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
            m = CC.mesa(seed * 50 + k, rad, hgt, n_ang=64, aspect=rng.uniform(1.1, 1.7), u_tile=22.0, v_tile=22.0)
            out.append(P.transform(m, None, (x, y, -6.0)))
        return [P.merge(out)]

    def _hills():
        return [P.hill_ring(118.0, 15.0, seed + 120, segments=128, rows=6, depth=60.0),
                P.hill_ring(185.0, 12.0, seed + 121, segments=96, rows=5, depth=50.0)]

    cact_files = CC.mesh_set(c, "cacti", _cacti)
    bloom_files = CC.mesh_set(c, "blooms", _flowers_on_cacti)
    shrub_files = CC.mesh_set(c, "shrubs", lambda: _shrubs()[0])
    shfl_files = CC.mesh_set(c, "shrubflowers", lambda: [_shrubs()[1]])
    grass_files = CC.mesh_set(c, "grass", _grass)
    pebble_files = CC.mesh_set(c, "pebbles", _pebbles)
    slab_files = CC.mesh_set(c, "slabs", _slabs)
    out_files = CC.mesh_set(c, "outcrops", _outcrops)
    mesa_files = CC.mesh_set(c, "mesas", _mesas)
    hill_files = CC.mesh_set(c, "hills", _hills)
    rock_files = []
    for k, (x, y, s) in enumerate(rocks):
        rock_files.append(c.file(f"rock_{k}.msh", lambda p, k=k, s=s: P.write_msh(
            p, CC.cylinder_uv(P.rock(seed * 200 + k, (s * 1.3, s, s * 0.8), subdiv=3), tile=0.9))))
    ring_protos = []
    for k in range(10):
        ring_protos.append(c.file(f"ringrock_{k}.msh", lambda p, k=k: P.write_msh(
            p, CC.cylinder_uv(P.rock(seed * 210 + k, (1.15, 0.95, 0.7), subdiv=3, roughness=0.3), tile=0.9))))

    # ---- assets ----
    A = [T.sky_texture_xml("sky", sky)]
    for nm, files in (("w_sand", sand), ("w_slab", slab), ("w_sst", sst), ("w_mesa", mesam), ("w_cactus", cact)):
        A.append(T.pbr_texture_xml(nm, files))
    for nm, pth in (("w_shrub_rgb", shrub_png), ("w_dry_rgb", dry_png), ("w_flower_rgb", flower_png),
                    ("w_dune_rgb", dune_png)):
        A.append(texture_xml(nm, pth, colorspace="sRGB"))
    A.append(hf.asset_xml("w_terrain", hf_file, base=2.0))
    A.append(material_xml("w_ground", rgb="w_sand_rgb", normal="w_sand_n", orm="w_sand_orm", roughness=1.0,
                          texrepeat=(60, 60)))
    A.append(material_xml("w_slab", rgb="w_slab_rgb", normal="w_slab_n", orm="w_slab_orm", roughness=1.0))
    A.append(material_xml("w_sst", rgb="w_sst_rgb", normal="w_sst_n", orm="w_sst_orm", roughness=1.0))
    A.append(material_xml("w_mesa", rgb="w_mesa_rgb", normal="w_mesa_n", orm="w_mesa_orm", roughness=1.0))
    A.append(material_xml("w_cactus", rgb="w_cactus_rgb", normal="w_cactus_n", orm="w_cactus_orm", roughness=1.0))
    A.append(material_xml("w_shrub", rgb="w_shrub_rgb", roughness=0.85))
    A.append(material_xml("w_dry", rgb="w_dry_rgb", roughness=0.85))
    A.append(material_xml("w_flower", rgb="w_flower_rgb", roughness=0.6))
    A.append(material_xml("w_dune", rgb="w_dune_rgb", roughness=1.0))
    meshes = []
    for nm, files in (("cacti", cact_files), ("blooms", bloom_files), ("shrubs", shrub_files), ("shrubflowers", shfl_files), ("grass", grass_files),
                      ("pebbles", pebble_files), ("slabs", slab_files), ("outcrops", out_files), ("mesas", mesa_files),
                      ("hills", hill_files)):
        for k, p in enumerate(files):
            A.append(mesh_asset_xml(f"w_{nm}_{k}", p))
            meshes.append((nm, k))
    for k, p in enumerate(rock_files):
        A.append(mesh_asset_xml(f"w_rock_{k}", p))
    for k, p in enumerate(ring_protos):
        A.append(mesh_asset_xml(f"w_ringrock_{k}", p))

    # ---- worldbody ----
    sd = sun_direction(SUN_AZ, SUN_EL)
    W = [lights_xml(sun_dir=sd, sun_intensity=118000.0, sun_rgb=(1.0, 0.95, 0.85), ibl_texture="sky",
                    ibl_intensity=24000.0, bulbradius=0.03)]
    W.append(hf.geom_xml("floor", "w_terrain", "w_ground", cfg))
    mat = {"cacti": "w_cactus", "blooms": "w_flower", "shrubs": "w_shrub", "shrubflowers": "w_flower", "grass": "w_dry",
           "pebbles": "w_sst", "slabs": "w_slab", "outcrops": "w_sst", "mesas": "w_mesa", "hills": "w_dune"}
    noshadow = ("slabs", "hills", "pebbles", "mesas")
    for nm, k in meshes:
        mt = mat[nm][k] if isinstance(mat[nm], list) else mat[nm]
        extra = 'castshadow="false"' if nm in noshadow else ""
        W.append(decor_geom(f"decor_{nm}_{k}", mesh=f"w_{nm}_{k}", material=mt, extra=extra))
    minimap = []
    for k, (x, y, h, arms, r) in enumerate(sag):
        z = gh(x, y)
        W.append(obstacle_geom(f"obs_cactus_{k}", cfg, gtype="capsule", size=(r * 0.9,), material="w_cactus",
                               fromto=(x, y, z + r * 0.9, x, y, z + 0.75)))
        minimap.append(("cactus", x, y, round(r * 1.6, 2)))
    for k, (x, y, r) in enumerate(barrels):
        z = gh(x, y)
        W.append(obstacle_geom(f"obs_barrel_{k}", cfg, gtype="cylinder", size=(r * 0.62 * 0.85, r * 0.62),
                               pos=(x, y, z + r * 0.62), material="w_cactus"))
        minimap.append(("cactus", x, y, round(r * 0.62, 2)))
    for k, (x, y, s) in enumerate(rocks):
        W.append(obstacle_geom(f"obs_rock_{k}", cfg, gtype="mesh", mesh=f"w_rock_{k}", size=None,
                               pos=(x, y, gh(x, y) - s * 0.08), material="w_sst"))
        minimap.append(("rock", x, y, round(s * 0.6, 2)))
    for k, (x, y, s, yaw) in enumerate(ring):
        W.append(obstacle_geom(f"obs_ringrock_{k}", cfg, gtype="mesh", mesh=f"w_ringrock_{k % 10}", size=None,
                               pos=(x, y, gh(x, y) - 0.08), material="w_sst",
                               quat=(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))))
        minimap.append(("rock", x, y, 0.5))

    def surface_at(x: float, y: float) -> str:
        return "rock" if slab_at(x, y) > 0.5 else "sand"

    def geom_surface(name: str) -> str:
        if name.startswith(("obs_cactus", "obs_barrel")):
            return "cactus"
        return "rock"

    fog = (0.96, 0.88, 0.76)
    flags = T.grading_flags("hazy_desert", fog_rgb=fog, fog_density=0.0011, fog_distance=30.0,
                            fog_cut__off__distance=760.0, cg_vibrance=1.12, cg_saturation=0.98, cg_contrast=1.04,
                            vignette_midpoint=0.66)
    st = dict(stats)
    st.update(n_saguaros=len(sag), n_barrels=len(barrels), n_rocks=len(rocks), n_ring_rocks=len(ring))
    return WorldSpec(
        id=INFO.id, title=INFO.title,
        assets_xml="\n    ".join(A), worldbody_xml="\n    ".join(W), custom_xml=custom_xml(flags),
        visual_xml='<map znear="0.02" zfar="800"/><quality shadowsize="4096"/>',
        spawn=SPAWN, ground_height=gh, bounds_radius=BOUNDS, minimap=minimap,
        sky_rgb=tuple(SKY["zenith"]), fog_rgb=fog, clear_rgb=tuple(SKY["horizon"]),
        surface_at=surface_at, geom_surface=geom_surface, ambient="desert", default_surface="sand",
        ground_rgb=tuple(PAL["sand"][2]),
        hero_camera=dict(distance=1.45, azimuth=200.0, elevation=-6.0, lookat_z=0.22, wide_distance=11.0),
        stats=st,
    )
