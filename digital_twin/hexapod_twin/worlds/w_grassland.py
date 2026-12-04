"""Meadow: a Ghibli-style rolling meadow under a big painted sky (simulated test world).

Walkable core: rolling grass (+-0.3 m, <= 8 deg) with a flat spawn clearing, worn dirt
paths, a few lone oaks and boulders as IR obstacles, and a rustic split-rail fence ring at
the edge that keeps the autonomous robot inside. Backdrop: green hills rising with distance,
groves of oaks and pines, low-poly trees and a lumpy hill ring on the horizon.
"""
from __future__ import annotations

import math

import numpy as np

from . import props as P
from . import terrain as TR
from . import textures as T
from .base import (WorldInfo, WorldSpec, custom_xml, decor_geom, f, lights_xml, material_xml, mesh_asset_xml,
                   obstacle_geom, path_attr, sun_direction, texture_xml)
from .cache import WorldCache

VERSION = "2"
INFO = WorldInfo(
    id="grassland", title="Meadow",
    tagline="Rolling green hills, wildflowers and lone oaks",
    description=("A sunny late-morning meadow with gentle rolling ground (up to +-0.3 m, slopes <= 8 deg), "
                 "worn dirt paths, wildflowers, boulders and lone oaks as IR obstacles, and a split-rail "
                 "fence around the play area. Simulated test environment."),
    order=20, accent_rgb=(0.49, 0.70, 0.26))

BOUNDS = 12.0
SPAWN = (0.0, 0.0, 0.0)
FENCE_R = 12.9
PAL = T.PALETTES["meadow"]
SKY = dict(T.SKY_STYLES["meadow"])
SUN_AZ, SUN_EL = SKY["sun_az"], SKY["sun_el"]
MASK_HALF = 24.0          # surface mask covers [-24, 24]^2 m
MASK_N = 1024


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------
def _terrain(seed: int) -> TR.Heightfield:
    hf = TR.Heightfield(120.0, 1025)
    core = TR.rolling_core(hf, amp=0.28, wl=(4.0, 12.0), seed=seed, extent=17.0)
    core = core * TR.clearing_weight(hf.R, 1.6, 4.0)
    core = TR.limit_slope(hf, core, max_deg=7.5, r_max=BOUNDS + 2.0)
    far = TR.backdrop_hills(hf, r0=BOUNDS + 7.0, r1=105.0, amp=17.0, seed=seed, wl=(22.0, 90.0), power=1.5,
                            base_rise=0.45)
    hf.h = core + far
    return hf


def _dirt_mask(seed: int) -> np.ndarray:
    """Worn paths (a winding path through the spawn clearing + a branch) and a few bare patches.
    Values 0..1 on a MASK_N^2 grid over [-MASK_HALF, MASK_HALF]^2 (row 0 = -y)."""
    rng = np.random.default_rng(seed + 500)
    xs = np.linspace(-MASK_HALF, MASK_HALF, MASK_N, dtype=np.float32)
    X, Y = np.meshgrid(xs, xs)
    from scipy import ndimage as ndi
    px_m = 2 * MASK_HALF / (MASK_N - 1)
    d = np.full(X.shape, 1e9, np.float32)

    def stamp(points, width):
        """distance (m) to a set of centre-line points minus the half width (EDT on the grid)."""
        nonlocal d
        g = np.ones(X.shape, bool)
        for x0, y0 in points:
            j, i = int(round((x0 + MASK_HALF) / px_m)), int(round((y0 + MASK_HALF) / px_m))
            if 0 <= i < MASK_N and 0 <= j < MASK_N:
                g[i, j] = False
        d = np.minimum(d, ndi.distance_transform_edt(g).astype(np.float32) * px_m - width)

    def path(p0, p1, wiggle, width):
        t = np.linspace(0, 1, 900)
        ph = rng.uniform(0, 6.28)
        px = p0[0] + (p1[0] - p0[0]) * t
        py = p0[1] + (p1[1] - p0[1]) * t
        nx, ny = -(p1[1] - p0[1]), (p1[0] - p0[0])
        L = math.hypot(nx, ny)
        nx, ny = nx / L, ny / L
        w = wiggle * (np.sin(t * 7.0 + ph) * 0.6 + np.sin(t * 13.0 + 2 * ph) * 0.25)
        stamp(zip(px + nx * w, py + ny * w), width)
    path((-22, -6), (22, 5), 2.2, 0.55)
    path((1.5, 0.5), (6, 22), 1.6, 0.42)
    # trampled ring around the spawn
    d = np.minimum(d, np.hypot(X, Y) - 1.15)
    for _ in range(4):
        a = rng.uniform(0, 6.28)
        r = rng.uniform(6, 11)
        d = np.minimum(d, np.hypot(X - r * math.cos(a), Y - r * math.sin(a)) - rng.uniform(0.6, 1.1))
    # irregular edge
    edge = T.spectral(MASK_N, 2.0, seed + 501, 8, 120) * 0.12
    m = np.clip(0.5 - (d + edge) / 0.35, 0, 1)
    return m.astype(np.float32)


def _place(seed: int, gh):
    """Obstacles: lone trees, boulders (inside bounds, >= 2.4 m from spawn, gaps >= 1.2 m)."""
    rng = np.random.default_rng(seed + 77)
    guides = TR.guide_points(SPAWN)            # boulders on the AUTO heading (IR avoidance within ~40 s)
    gav = TR.guide_avoid(guides)
    trees = TR.scatter(5, 4.5, 10.0, 4.5, seed=seed + 1, avoid=[(0, 0, 4.0)] + [(x, y, c + 1.0) for x, y, c in gav])
    trees = [(x, y, rng.uniform(4.8, 6.4)) for x, y in trees]
    av = [(x, y, 2.4) for x, y, _ in trees] + [(0, 0, 2.6)] + gav
    rocks = TR.scatter(9, 2.8, 11.0, 2.4, seed=seed + 2, avoid=av)
    rocks = guides + [(x, y, rng.uniform(0.45, 0.85)) for x, y in rocks]
    return trees, rocks


# ---------------------------------------------------------------------------
def build(cfg, seed: int = 0) -> WorldSpec:
    c = WorldCache(INFO.id, VERSION, seed, module=__name__)
    # ---- terrain ----
    hf = TR.Heightfield(120.0, 1025)
    hf.h = c.array("heights", lambda: _terrain(seed).h).astype(np.float64)
    gh = hf.sampler()
    hf_file = c.file("terrain.hf", hf.write)
    mask = c.array("dirt_mask", lambda: _dirt_mask(seed))
    dirt_at = TR.mask_sampler(mask, MASK_HALF)
    dirt_field = TR.mask_field(mask, MASK_HALF)
    nrm = lambda x, y: TR.surface_normal(gh, x, y, 0.25)
    trees, rocks = _place(seed, gh)
    stats = c.json("stats", lambda: {
        "max_slope_bounds_deg": hf.max_slope_deg(BOUNDS),
        "max_slope_fence_deg": hf.max_slope_deg(FENCE_R + 1.0),
        "clearing_max_abs_mm": float(np.abs(hf.h[hf.R <= 1.6]).max() * 1000),
    })

    # ---- textures ----
    grass, rockm, barkm, wood, sky, dirtm = c.parallel(
        lambda: T.save_material(c, "grass", lambda: T.grass_ground(2048, PAL, seed, flowers=0.025), normal_strength=1.6),
        lambda: T.save_material(c, "rock", lambda: T.rock_surface(1024, PAL["rock"], seed + 3, lichen=PAL["lichen"]),
                                normal_strength=3.0),
        lambda: T.save_material(c, "bark", lambda: T.bark(512, PAL["bark"], seed + 4), normal_strength=3.0),
        lambda: T.save_material(c, "fence", lambda: T.wood_planks(512, PAL["bark"][1:], seed + 5, planks=2),
                                normal_strength=2.0),
        lambda: T.save_sky(c, "sky", lambda: T.sky_cube(1024, SKY)),
        lambda: T.save_material(c, "dirt", lambda: T.dirt_ground(1024, PAL["dirt"], seed + 6), normal_strength=2.5))
    leaf_png = c.file("leaf_strip.png", lambda p: T.save_png(p, T.foliage_gradient(PAL["leaf"], 8, seed=seed + 7)))
    pine_png = c.file("pine_strip.png", lambda p: T.save_png(p, T.foliage_gradient(PAL["pine"], 8, seed=seed + 8)))
    blade_png = c.file("blade_strip.png", lambda p: T.save_png(p, T.foliage_gradient(
        PAL["blade"], 8, seed=seed + 9, bands=4, softness=0.6, noise=0.1)))
    flower_png = c.file("flower_strip.png", lambda p: T.save_png(p, P.flower_strip(PAL["flowers"])))
    hill_png = c.file("hill_strip.png", lambda p: T.save_png(p, T.foliage_gradient(
        PAL["far_hill"][::-1] + [PAL["far_hill"][0]], 1, width=64, height=128, seed=seed + 10, noise=0.05)))

    # ---- meshes (batched decor) ----
    def _grass_chunks():
        short = [P.grass_tuft(seed * 100 + k, blades=14, height=0.085 + 0.012 * (k % 4), spread=0.055,
                              width=0.007, variant=k % 8, curl=0.8) for k in range(12)]
        tall = [P.grass_tuft(seed * 100 + 50 + k, blades=16, height=0.20 + 0.03 * (k % 4), spread=0.09,
                             width=0.011, variant=k % 8, curl=0.7) for k in range(8)]
        av = [(x, y, 0.35) for x, y, _ in trees] + [(x, y, r * 0.7) for x, y, r in rocks]
        pts = TR.scatter(7000, 1.3, 15.0, 0.2, seed=seed + 20, avoid=av,
                         accept=lambda x, y: dirt_at(x, y) < 0.3, max_tries=90000)
        rim = TR.scatter(1500, 1.0, 15.0, 0.12, seed=seed + 23, avoid=av,
                         accept=lambda x, y: 0.22 < dirt_at(x, y) < 0.5, max_tries=60000)
        far_pts = TR.scatter(3500, 15.0, 32.0, 0.42, seed=seed + 21, max_tries=40000,
                             accept=lambda x, y: dirt_at(x, y) < 0.3)
        allp = pts + rim + far_pts
        nin = len(pts) + len(rim)

        def inst(i, rng):
            return short[i % len(short)] if i < nin else tall[i % len(tall)]
        return P.scatter_batch(allp, inst, gh, chunk=12.0, seed=seed + 22, normal_fn=nrm, scale_range=(0.8, 1.3))

    def _flower_chunks():
        protos = [P.flower(seed * 50 + k, color=k % len(PAL["flowers"]), colors=len(PAL["flowers"]),
                           height=0.12 + 0.02 * (k % 3)) for k in range(18)]
        rng = np.random.default_rng(seed + 30)
        centers = TR.scatter(26, 2.0, 22.0, 3.0, seed=seed + 31)
        pts = []
        for (cx, cy) in centers:
            for _ in range(int(rng.integers(10, 26))):
                x, y = cx + rng.normal(0, 0.9), cy + rng.normal(0, 0.9)
                if dirt_at(x, y) < 0.2 and math.hypot(x, y) > 1.3:
                    pts.append((x, y))
        col_of = {}

        def inst(i, r):
            return protos[i % len(protos)]
        return P.scatter_batch(pts, inst, gh, chunk=12.0, seed=seed + 32, normal_fn=nrm, scale_range=(0.8, 1.3))

    def _trees():
        """Lone oaks (obstacles) + background groves -> merged trunk / canopy meshes."""
        rng = np.random.default_rng(seed + 40)
        trunks, crowns, pines_t, pines_f = [], [], [], []
        for k, (x, y, h) in enumerate(trees):
            tr, cp, r0 = P.broadleaf_tree(seed * 10 + k, h, variant=k % 8, subdiv=3)
            z = gh(x, y) - 0.05
            R = P.rot_z(rng.uniform(0, 6.28))
            trunks.append(P.transform(tr, R, (x, y, z)))
            crowns.append(P.transform(cp, R, (x, y, z)))
        bg = TR.scatter(70, 17.0, 60.0, 4.0, seed=seed + 41)
        for k, (x, y) in enumerate(bg):
            z = gh(x, y) - 0.1
            R = P.rot_z(rng.uniform(0, 6.28))
            if rng.random() < 0.35:
                tr, fo, _ = P.pine(seed * 20 + k, rng.uniform(6, 11), tiers=int(rng.integers(5, 8)), variant=k % 8,
                                   radius=rng.uniform(1.3, 2.0))
                pines_t.append(P.transform(tr, R, (x, y, z)))
                pines_f.append(P.transform(fo, R, (x, y, z)))
            else:
                tr, cp, _ = P.broadleaf_tree(seed * 30 + k, rng.uniform(5, 9), variant=k % 8)
                trunks.append(P.transform(tr, R, (x, y, z)))
                crowns.append(P.transform(cp, R, (x, y, z)))
        return trunks + pines_t, crowns, pines_f

    def _far():
        rng = np.random.default_rng(seed + 50)
        lp = []
        for k, (x, y) in enumerate(TR.scatter(260, 60.0, 112.0, 4.5, seed=seed + 51)):
            kind = "pine" if rng.random() < 0.4 else "broadleaf"
            m = P.lowpoly_tree(seed * 7 + k, rng.uniform(7, 14), kind, variant=k % 8)
            lp.append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y) - 0.3)))
        return lp

    def _rocks_decor():
        rng = np.random.default_rng(seed + 60)
        out = []
        for k, (x, y) in enumerate(TR.scatter(60, 3.0, 40.0, 1.5, seed=seed + 61,
                                              avoid=[(a, b, 1.0) for a, b, _ in rocks])):
            s = rng.uniform(0.12, 0.35) if math.hypot(x, y) < BOUNDS else rng.uniform(0.3, 1.6)
            m = P.rock(seed * 90 + k, (s, s * 0.8, s * 0.55), subdiv=2)
            out.append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y) - s * 0.12)))
        return out

    def _decal_mesh():
        """Worn dirt paths: opaque patch draped 2 cm above the terrain, outline snapped to mask = 0.5."""
        return P.drape_patch(gh, dirt_field, MASK_HALF - 0.5, step=0.12, lift=0.02, uv_tile=2.5)

    def _fence():
        """Split-rail fence ring: posts + 3 rails between posts (heights relative to the ground)."""
        pts = TR.ring_positions(FENCE_R, 1.7, seed=seed + 70, jitter=0.05, phase=0.13)
        posts = []
        for (x, y, a) in pts:
            posts.append((x, y, gh(x, y)))
        return posts
    posts = c.json("fence", lambda: _fence())

    def _mesh_set(name, make):
        """Cache a list of chunk meshes as name_k.msh; returns list of paths."""
        lst = c.json(name + "_index", lambda: _write_chunks(name, make()))
        if any(c._lookup(p) is None for p in lst):          # partial cache: regenerate the set
            lst = _write_chunks(name, make())
        return [c.path(p) for p in lst]

    def _write_chunks(name, meshes):
        names = []
        for k, m in enumerate(meshes):
            if isinstance(m, tuple):
                m = m[1]
            nm = f"{name}_{k}.msh"
            c.file(nm, lambda p, m=m: P.write_msh(p, m))
            names.append(nm)
        return names

    grass_files = _mesh_set("grass", _grass_chunks)
    flower_files = _mesh_set("flowers", _flower_chunks)

    def _trees_merged():
        t, cr, pf = _trees()
        return [P.merge(t), P.merge(cr), P.merge(pf)]
    tree_files = _mesh_set("trees", _trees_merged)
    far_files = _mesh_set("far", lambda: [P.merge(_far())])
    rock_dec_files = _mesh_set("rockdec", lambda: [P.merge(_rocks_decor())])
    hill_files = _mesh_set("hills", lambda: [P.hill_ring(118.0, 26.0, seed + 80, segments=128, rows=6, depth=60.0),
                                             P.hill_ring(150.0, 46.0, seed + 81, segments=96, rows=5, depth=60.0)])
    decal_file = c.file("decal.msh", lambda p: P.write_msh(p, _decal_mesh()))
    rock_obs_files = []
    for k, (x, y, s) in enumerate(rocks):
        rock_obs_files.append(c.file(f"boulder_{k}.msh", lambda p, k=k, s=s: P.write_msh(
            p, P.rock(seed * 200 + k, (s * 1.3, s, s * 0.85), subdiv=3))))

    # ---- assets ----
    A = []
    A.append(T.sky_texture_xml("sky", sky))
    A.append(T.pbr_texture_xml("w_grass", grass))
    A.append(T.pbr_texture_xml("w_rock", rockm))
    A.append(T.pbr_texture_xml("w_bark", barkm))
    A.append(T.pbr_texture_xml("w_fence", wood))
    A.append(T.pbr_texture_xml("w_dirt", dirtm))
    A.append(texture_xml("w_leaf_rgb", leaf_png, colorspace="sRGB"))
    A.append(texture_xml("w_pine_rgb", pine_png, colorspace="sRGB"))
    A.append(texture_xml("w_blade_rgb", blade_png, colorspace="sRGB"))
    A.append(texture_xml("w_flower_rgb", flower_png, colorspace="sRGB"))
    A.append(texture_xml("w_hill_rgb", hill_png, colorspace="sRGB"))
    A.append(hf.asset_xml("w_terrain", hf_file, base=2.0))
    A.append(material_xml("w_ground", rgb="w_grass_rgb", normal="w_grass_n", orm="w_grass_orm", roughness=1.0,
                          texrepeat=(48, 48), rgba=(1, 1, 1, 1)))
    A.append(material_xml("w_rock", rgb="w_rock_rgb", normal="w_rock_n", orm="w_rock_orm", roughness=1.0))
    A.append(material_xml("w_bark", rgb="w_bark_rgb", normal="w_bark_n", orm="w_bark_orm", roughness=1.0))
    A.append(material_xml("w_fence", rgb="w_fence_rgb", normal="w_fence_n", orm="w_fence_orm", roughness=1.0,
                          texrepeat=(1, 1), texuniform=True))
    A.append(material_xml("w_dirt", rgb="w_dirt_rgb", normal="w_dirt_n", orm="w_dirt_orm", roughness=1.0))
    A.append(material_xml("w_leaf", rgb="w_leaf_rgb", roughness=0.75))
    A.append(material_xml("w_pine", rgb="w_pine_rgb", roughness=0.8))
    A.append(material_xml("w_blade", rgb="w_blade_rgb", roughness=0.7))
    A.append(material_xml("w_flower", rgb="w_flower_rgb", roughness=0.6))
    A.append(material_xml("w_hill", rgb="w_hill_rgb", roughness=1.0))
    meshes = []
    for nm, files in (("grass", grass_files), ("flowers", flower_files), ("trees", tree_files), ("far", far_files),
                      ("rockdec", rock_dec_files), ("hills", hill_files)):
        for k, p in enumerate(files):
            A.append(mesh_asset_xml(f"w_{nm}_{k}", p))
            meshes.append((nm, k))
    A.append(mesh_asset_xml("w_decal", decal_file))
    for k, p in enumerate(rock_obs_files):
        A.append(mesh_asset_xml(f"w_boulder_{k}", p))

    # ---- worldbody ----
    sd = sun_direction(SUN_AZ, SUN_EL)
    W = [lights_xml(sun_dir=sd, sun_intensity=110000.0, sun_rgb=(1.0, 0.95, 0.86), ibl_texture="sky",
                    ibl_intensity=26000.0, bulbradius=0.04)]
    W.append(hf.geom_xml("floor", "w_terrain", "w_ground", cfg))
    W.append(decor_geom("decal_dirt", mesh="w_decal", material="w_dirt", extra='castshadow="false"'))
    mat_of = {"grass": "w_blade", "flowers": "w_flower", "far": "w_leaf", "rockdec": "w_rock", "hills": "w_hill"}
    tree_mats = ["w_bark", "w_leaf", "w_pine"]
    for nm, k in meshes:
        mat = tree_mats[k] if nm == "trees" else mat_of[nm]
        extra = 'castshadow="false"' if nm in ("hills",) else ""
        W.append(decor_geom(f"decor_{nm}_{k}", mesh=f"w_{nm}_{k}", material=mat, extra=extra))
    minimap = []
    for k, (x, y, h) in enumerate(trees):
        r0 = (0.10 + 0.03 * h) * 0.92       # hidden inside the (flared, tapering) visual trunk
        z = gh(x, y)
        W.append(obstacle_geom(f"obs_tree_{k}", cfg, gtype="cylinder", size=(r0, 0.45), pos=(x, y, z + 0.3),
                               material="w_bark"))
        minimap.append(("tree", x, y, round(h * 0.36, 2)))
    for k, (x, y, s) in enumerate(rocks):
        z = gh(x, y) - s * 0.10
        W.append(obstacle_geom(f"obs_rock_{k}", cfg, gtype="mesh", mesh=f"w_boulder_{k}", size=None,
                               pos=(x, y, z), material="w_rock"))
        minimap.append(("rock", x, y, round(s * 0.6, 2)))
    # fence (posts + rails)
    npost = len(posts)
    for k in range(npost):
        x0, y0, z0 = posts[k]
        x1, y1, z1 = posts[(k + 1) % npost]
        W.append(obstacle_geom(f"obs_fence_post_{k}", cfg, gtype="box", size=(0.045, 0.045, 0.55),
                               pos=(x0, y0, z0 + 0.45), material="w_fence",
                               quat=_yaw_q(math.atan2(y1 - y0, x1 - x0))))
        for j, hz in enumerate((0.12, 0.40, 0.72)):
            W.append(obstacle_geom(f"obs_fence_rail_{k}_{j}", cfg, gtype="capsule", size=(0.032,),
                                   material="w_fence", fromto=(x0, y0, z0 + hz, x1, y1, z1 + hz)))
        ang = math.atan2(y1 - y0, x1 - x0)
        minimap.append(("wall", (x0 + x1) / 2, (y0 + y1) / 2, math.hypot(x1 - x0, y1 - y0) / 2, 0.04, ang))

    def surface_at(x: float, y: float) -> str:
        if dirt_at(x, y) > 0.5:
            return "dirt"
        return "grass"

    def geom_surface(name: str) -> str:
        if name.startswith(("obs_tree", "obs_fence")):
            return "wood"
        return "rock"

    fog = (0.80, 0.87, 0.93)
    flags = T.grading_flags("anime_day", fog_rgb=fog)
    st = dict(stats)
    st.update(n_trees=len(trees), n_rocks=len(rocks), n_fence_posts=npost)
    return WorldSpec(
        id=INFO.id, title=INFO.title,
        assets_xml="\n    ".join(A), worldbody_xml="\n    ".join(W), custom_xml=custom_xml(flags),
        visual_xml='<map znear="0.02" zfar="600" haze="0.3"/><rgba haze="0.80 0.87 0.93 1"/><quality shadowsize="4096"/>',
        spawn=SPAWN, ground_height=gh, bounds_radius=BOUNDS, minimap=minimap,
        sky_rgb=tuple(SKY["zenith"]), fog_rgb=fog, clear_rgb=tuple(SKY["horizon"]),
        surface_at=surface_at, geom_surface=geom_surface, ambient="meadow", default_surface="grass",
        ground_rgb=tuple(PAL["grass"][1]),
        hero_camera=dict(distance=1.2, azimuth=155.0, elevation=-3.0, lookat_z=0.24),
        stats=st,
    )


def _yaw_q(a: float):
    return (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))
