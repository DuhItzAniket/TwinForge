"""Rocky Highlands: an alpine plateau under snow-capped peaks (simulated test world).

Walkable core: gently rolling gravel/scree plateau (+-0.3 m, <= 8 deg) with a flat spawn
clearing, patches of short alpine turf with flowers and flat bedrock slabs. IR obstacles:
many lichen-covered boulders. A dry-stone wall ring keeps the autonomous robot inside.
Backdrop: green foothills, wind-bent pines and scree fans, then jagged ridged mountains
(40-150 m) with snow caps by height and slope, a deep blue alpine sky and thin cool haze.
"""
from __future__ import annotations

import math

import numpy as np

from . import _nature_props as NP
from . import _nature_terrain as NTR
from . import _nature_tex as NT
from . import props as P
from . import terrain as TR
from . import textures as T
from .base import (WorldInfo, WorldSpec, custom_xml, decor_geom, lights_xml, material_xml, mesh_asset_xml,
                   obstacle_geom, sun_direction, texture_xml)
from .cache import WorldCache

VERSION = "2"
INFO = WorldInfo(
    id="mountain", title="Rocky Highlands",
    tagline="Boulders, scree and snow-capped peaks on an alpine plateau",
    description=("A high alpine plateau of gravel, bedrock slabs and sparse turf with gently rolling ground "
                 "(up to +-0.3 m, slopes <= 8 deg). Lichen-covered boulders are the IR obstacles and a "
                 "dry-stone wall rings the play area; jagged snow-capped peaks rise in the distance. "
                 "Simulated test environment."),
    order=40, accent_rgb=(0.42, 0.55, 0.78))

BOUNDS = 12.0
WALL_R = 12.9
HALF = 160.0                  # heightfield half size (m): peaks up to ~150 m away
HF_N = 1025
PAL = NT.ALPINE
SKY = dict(T.SKY_STYLES["alpine"])
SKY.update(sun_az=210.0, sun_el=40.0, zenith=T._hex("1a46ad"), mid=T._hex("3f7fe0"), horizon=T._hex("c6dcf4"),
           horizon_warm=T._hex("e8eef6"), ground=T._hex("7d8a96"), glow=0.32, cumulus=7, cumulus_scale=0.9,
           cirrus=0.5, puffs=0.3, seed=7)
SUN_AZ, SUN_EL = SKY["sun_az"], SKY["sun_el"]
MASSIFS = [(32.0, 122.0, 0.75, 48.0), (80.0, 130.0, 0.45, 42.0), (-14.0, 132.0, 0.5, 45.0),
           (130.0, 125.0, 0.4, 48.0), (200.0, 135.0, 0.35, 50.0), (275.0, 128.0, 0.42, 45.0)]
SPAWN_YAW = math.radians(173.0)            # hero/wide cameras face the highest peak (az ~-32 deg), sun behind-left
SPAWN = (0.0, 0.0, SPAWN_YAW)
MASK_HALF = 26.0
FOG = (0.78, 0.86, 0.96)
_EXTRA = {"nature_tex": NT.VERSION, "nature_props": NP.VERSION, "nature_terrain": NTR.VERSION}


# ---------------------------------------------------------------------------
def _terrain(seed: int) -> TR.Heightfield:
    hf = TR.Heightfield(HALF, HF_N)
    with np.errstate(over="ignore"):
        core = TR.rolling_core(hf, amp=0.28, wl=(4.0, 12.0), seed=seed + 5, extent=17.0)
    core = core * TR.clearing_weight(hf.R, 1.6, 4.0)
    core = TR.limit_slope(hf, core, max_deg=7.5, r_max=BOUNDS + 2.0)
    far = NTR.alpine_backdrop(hf, seed, r_foot=BOUNDS + 6.0, massifs=MASSIFS, mtn_amp=36.0, foot_amp=3.0)
    hf.h = core + far
    return hf


def _layout(seed: int, gh) -> dict:
    rng = np.random.default_rng(seed + 77)
    guides = [list(g) for g in TR.guide_points(SPAWN)]   # boulders on the AUTO heading (IR within ~40 s)
    gav = TR.guide_avoid(guides)
    big = [[float(x), float(y), float(rng.uniform(0.95, 1.35))]
           for x, y in TR.scatter(4, 4.5, 10.0, 4.5, seed=seed + 1, avoid=[(0, 0, 4.0)] + [(x, y, c + 0.6) for x, y, c in gav])]
    av = [(x, y, s * 0.8 + 1.4) for x, y, s in big] + [(0, 0, 2.8)] + gav
    small = guides + [[float(x), float(y), float(rng.uniform(0.45, 0.85))]
                      for x, y in TR.scatter(16, 2.9, 10.6, 2.2, seed=seed + 2, avoid=av)]
    wall = [[float(x), float(y), float(a)] for x, y, a in TR.ring_positions(WALL_R, 1.6, seed=seed + 70, jitter=0.0,
                                                                            phase=0.05)]
    return {"rocks": big + small, "wall": wall}


def build(cfg, seed: int = 0) -> WorldSpec:
    c = WorldCache(INFO.id, VERSION, seed, module=__name__, extra=_EXTRA)
    hf = TR.Heightfield(HALF, HF_N)
    hf.h = c.array("heights", lambda: _terrain(seed).h).astype(np.float64)
    gh = hf.sampler()
    hf_file = c.file("terrain.hf", hf.write)
    nrm = lambda x, y: TR.surface_normal(gh, x, y, 0.25)

    def _make_masks():
        m = NTR.alpine_masks(hf, seed, r_near=20.0)
        k = int(round((2 * MASK_HALF) / hf.dx))                 # near masks: crop the centre at full res
        i0 = HF_N // 2 - k // 2
        near = np.stack([m[nm][i0:i0 + k + 1, i0:i0 + k + 1] for nm in ("turf", "slab")])
        far = np.stack([NTR.downsample(m[nm], 2) for nm in ("turf", "rock", "snow")])
        return near, far
    _mm = {}

    def _masks():
        if "v" not in _mm:
            _mm["v"] = _make_masks()
        return _mm["v"]
    near = c.array("near_masks", lambda: _masks()[0])
    far = c.array("far_masks", lambda: _masks()[1])
    near_half = (near.shape[1] - 1) * hf.dx / 2
    turf_at, slab_at = TR.mask_sampler(near[0], near_half), TR.mask_sampler(near[1], near_half)
    far_turf_at, far_rock_at, far_snow_at = (TR.mask_sampler(far[k], HALF) for k in range(3))
    lay = c.json("layout", lambda: _layout(seed, gh))
    rocks, wall = lay["rocks"], lay["wall"]
    stats = c.json("stats", lambda: {
        "max_slope_bounds_deg": hf.max_slope_deg(BOUNDS),
        "max_slope_wall_deg": hf.max_slope_deg(WALL_R + 1.0),
        "clearing_max_abs_mm": float(np.abs(hf.h[hf.R <= 1.6]).max() * 1000),
        "core_relief_m": float(hf.h[hf.R <= BOUNDS].max() - hf.h[hf.R <= BOUNDS].min()),
        "peak_m": float(hf.h.max()),
    })

    # ---- textures ----
    gravel, turf, rock_m, snow, bark_m, sky, rockfar = c.parallel(
        lambda: T.save_material(c, "gravel", lambda: NT.gravel_ground(1024, PAL, seed, cells=115),
                                normal_strength=2.0),
        lambda: T.save_material(c, "turf", lambda: NT.alpine_turf(1024, PAL, seed + 1), normal_strength=1.8),
        lambda: T.save_material(c, "rock", lambda: T.rock_surface(1024, PAL["boulder"], seed + 2, lichen=PAL["lichen"],
                                                                  lichen_amount=0.12, strata=0.0),
                                normal_strength=3.0),
        lambda: T.save_material(c, "snow", lambda: NT.snow_ground(1024, PAL["snow"], seed + 3), normal_strength=1.2),
        lambda: T.save_material(c, "bark", lambda: NT.furrowed_bark(512, PAL["bark"], seed + 4), normal_strength=3.0),
        lambda: T.save_sky(c, "sky", lambda: T.sky_cube(1024, SKY)),
        lambda: T.save_material(c, "rockfar", lambda: NT.mountain_rock(1024, PAL["far_rock"], seed + 5),
                                normal_strength=2.5))
    strips = {
        "pine": lambda: T.foliage_gradient(PAL["pine"], 8, seed=seed + 7),
        "blade": lambda: T.foliage_gradient(PAL["blade"], 8, seed=seed + 8, bands=4, softness=0.6, noise=0.1),
        "flower": lambda: P.flower_strip(PAL["flowers"]),
    }
    strip_png = {k: c.file(f"{k}_strip.png", lambda p, fn=fn: T.save_png(p, fn())) for k, fn in strips.items()}

    # ---- meshes ----
    def _mesh_set(name, make):
        lst = c.json(name + "_index", lambda: _write_chunks(name, make()))
        if any(c._lookup(p) is None for _, p in lst):
            lst = _write_chunks(name, make())
        return [(key, c.path(p)) for key, p in lst]

    def _write_chunks(name, meshes):
        names = []
        for k, m in enumerate(meshes):
            key, m = m if isinstance(m, tuple) else ("", m)
            nm = f"{name}_{k}.msh"
            c.file(nm, lambda p, m=m: P.write_msh(p, m))
            names.append([key, nm])
        return names

    def _decor():
        rng = np.random.default_rng(seed + 60)
        out = []
        obst = [(x, y, s * 0.75 + 0.15) for x, y, s in rocks]
        # alpine grass tufts + flowers on the turf patches (dense near, sparse far)
        tufts = [P.grass_tuft(seed * 100 + k, blades=10, height=0.07 + 0.012 * (k % 4), spread=0.05, width=0.006,
                              variant=k % 8, curl=0.9) for k in range(10)]
        g_pts = TR.scatter(2400, 1.6, 24.0, 0.2, seed=seed + 61, avoid=obst + [(0, 0, 1.6)], max_tries=90000,
                           accept=lambda x, y: turf_at(x, y) > 0.35 or (math.hypot(x, y) > 22 and far_turf_at(x, y) > 0.5))
        g_pts += TR.scatter(500, 1.6, 22.0, 0.35, seed=seed + 62, avoid=obst + [(0, 0, 1.6)], max_tries=30000,
                            accept=lambda x, y: turf_at(x, y) < 0.2 and slab_at(x, y) < 0.3)
        for key, m in P.scatter_batch(g_pts, lambda i, r: tufts[i % 10], gh, chunk=12.0, seed=seed + 63,
                                      normal_fn=nrm, scale_range=(0.7, 1.3)):
            out.append(("blade", m))
        fl = [P.flower(seed * 40 + k, color=k % len(PAL["flowers"]), colors=len(PAL["flowers"]), height=0.06,
                       petals=5, petal_len=0.012) for k in range(10)]
        fpts = []
        for cx, cy in TR.scatter(40, 2.0, 22.0, 1.6, seed=seed + 64, accept=lambda x, y: turf_at(x, y) > 0.5):
            for _ in range(int(rng.integers(4, 12))):
                x, y = cx + rng.normal(0, 0.35), cy + rng.normal(0, 0.35)
                if turf_at(x, y) > 0.45 and math.hypot(x, y) > 1.8:
                    fpts.append((x, y))
        for key, m in P.scatter_batch(fpts, lambda i, r: fl[i % 10], gh, chunk=24.0, seed=seed + 65, normal_fn=nrm,
                                      scale_range=(0.8, 1.25)):
            out.append(("flower", m))
        # scree: small stone prototypes in fans below the boulders, along the wall and on far slopes
        protos = [P.rock(seed * 500 + k, (1.0, 0.8, 0.55), subdiv=1, roughness=0.3) for k in range(16)]
        sc = []
        for x, y, s in rocks:
            a0 = rng.uniform(0, 6.28)
            for _ in range(int(10 + 14 * s)):
                a = a0 + rng.normal(0, 0.9)
                d = s * 0.7 + abs(rng.normal(0, 0.45))
                px, py = x + d * math.cos(a), y + d * math.sin(a)
                if math.hypot(px, py) > 1.9:
                    sc.append((px, py, rng.uniform(0.04, 0.12)))
        for x, y in TR.scatter(260, 2.0, 22.0, 0.6, seed=seed + 66, avoid=obst + [(0, 0, 1.9)], max_tries=30000):
            sc.append((x, y, rng.uniform(0.03, 0.08)))
        for x, y in TR.scatter(900, 16.0, 75.0, 1.0, seed=seed + 67, max_tries=60000,
                               accept=lambda x, y: far_rock_at(x, y) < 0.5 and far_snow_at(x, y) < 0.5):
            sc.append((x, y, rng.uniform(0.15, 0.6) * (1 + math.hypot(x, y) / 60)))
        stones = []
        for k, (x, y, s) in enumerate(sc):
            m = protos[k % len(protos)]
            R = P.align_z_to(nrm(x, y)) @ P.rot_z(rng.uniform(0, 6.28))
            stones.append(P.transform(m, R, (x, y, gh(x, y) - s * 0.15), (s, s * rng.uniform(0.7, 1.0), s)))
        half = len(stones) // 2
        out += [("rock", P.merge(stones[:half])), ("rock", P.merge(stones[half:]))]
        # big crags on the foothills
        crags = []
        for k, (x, y) in enumerate(TR.scatter(28, 24.0, 70.0, 7.0, seed=seed + 68, max_tries=20000)):
            s = rng.uniform(2.5, 7.0)
            m = P.rock(seed * 600 + k, (s * 1.3, s, s * 0.9), subdiv=2)
            crags.append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y) - s * 0.2)))
        out.append(("rock", P.merge(crags)))
        # wind-bent pines on the lower slopes (prevailing wind from the west: bend toward +x)
        pt, pf = [], []
        tp = [NP.windswept_pine(seed * 70 + k, 7.0, k % 8, direction=(1.0, 0.25), lean=0.32, radius=1.25)
              for k in range(6)]
        for k, (x, y) in enumerate(TR.scatter(34, 17.0, 60.0, 4.5, seed=seed + 69, max_tries=40000,
                                              accept=lambda x, y: gh(x, y) < 11.0 and far_rock_at(x, y) < 0.5)):
            tr, fo, _ = tp[k % len(tp)]
            s = rng.uniform(0.6, 1.25)
            z = gh(x, y) - 0.1
            pt.append(P.transform(tr, None, (x, y, z), s))
            pf.append(P.transform(_uv_shift(fo, int(rng.integers(0, 8))), None, (x, y, z), s))
        out += [("bark", P.merge(pt)), ("pine", P.merge(pf))]
        return out

    def _wall():
        stones = NP.stone_course([(x, y, a) for x, y, a in wall], seed + 90, gh, size=(0.34, 0.24, 0.17), courses=3)
        return [("rock", stones)]

    def _drapes():
        """Ground patches: near turf/slabs (12 cm grid), far turf/rock/snow (2 hfield cells)."""
        nt, ns = TR.mask_field(near[0], near_half), TR.mask_field(near[1], near_half)
        ft, fr, fs = (TR.mask_field(far[k], HALF) for k in range(3))
        hm = near_half - 0.5
        return [
            ("turf", P.drape_patch(gh, nt, hm, step=0.12, lift=0.02, uv_tile=2.5)),
            ("slab", P.drape_patch(gh, ns, hm, step=0.12, lift=0.025, uv_tile=8.0)),
            ("turf", P.drape_patch(gh, lambda x, y: ft(x, y) * (np.hypot(x, y) > 18.0), HALF - 2.5, step=hf.dx * 2,
                                   lift=0.08, uv_tile=5.0)),
            ("rockfar", P.drape_patch(gh, fr, HALF - 2.5, step=hf.dx * 2, lift=0.18, uv_tile=9.0)),
            ("snow", P.drape_patch(gh, fs, HALF - 2.5, step=hf.dx * 2, lift=0.30, uv_tile=7.0)),
        ]

    def _boulders():
        files = {}
        for k, (x, y, s) in enumerate(rocks):
            m = P.rock(seed * 200 + k, (s * 1.3, s, s * 0.85), subdiv=3)
            R = P.align_z_to(nrm(x, y) * np.array([0.5, 0.5, 1.0])) @ P.rot_z(k * 1.7)
            mw = P.transform(m, R, (x, y, gh(x, y) - s * 0.1))
            nm = f"boulder_{k}.msh"
            c.file(nm, lambda p, mw=mw: P.write_msh(p, mw))
            files[str(k)] = nm
        return files
    boulder_files = c.json("boulders", _boulders)
    decor_files = _mesh_set("decor", _decor)
    wall_files = _mesh_set("wall", _wall)
    drape_files = _mesh_set("drape", _drapes)

    # ---- assets ----
    A = [T.sky_texture_xml("sky", sky)]
    for nm, files in (("gravel", gravel), ("turf", turf), ("rock", rock_m), ("snow", snow), ("bark", bark_m),
                      ("rockfar", rockfar)):
        A.append(T.pbr_texture_xml(f"w_{nm}", files))
    for k, p in strip_png.items():
        A.append(texture_xml(f"w_{k}_rgb", p, colorspace="sRGB"))
    A.append(hf.asset_xml("w_terrain", hf_file, base=2.0))
    A.append(material_xml("w_ground", rgb="w_gravel_rgb", normal="w_gravel_n", orm="w_gravel_orm", roughness=1.0,
                          texrepeat=(128, 128)))
    for nm, tex in (("turf", "turf"), ("slab", "rock"), ("rock", "rock"), ("rockfar", "rockfar"), ("snow", "snow"),
                    ("bark", "bark")):
        A.append(material_xml(f"w_{nm}", rgb=f"w_{tex}_rgb", normal=f"w_{tex}_n", orm=f"w_{tex}_orm", roughness=1.0))
    for k, rough in (("pine", 0.8), ("blade", 0.7), ("flower", 0.6)):
        A.append(material_xml(f"w_{k}", rgb=f"w_{k}_rgb", roughness=rough))
    for nm, files in (("decor", decor_files), ("wall", wall_files), ("drape", drape_files)):
        for k, (_, p) in enumerate(files):
            A.append(mesh_asset_xml(f"w_{nm}_{k}", p))
    for k, nm in boulder_files.items():
        A.append(mesh_asset_xml(f"w_boulder_{k}", c.path(nm)))

    # ---- worldbody ----
    sd = sun_direction(SUN_AZ, SUN_EL)
    W = [lights_xml(sun_dir=sd, sun_intensity=115000.0, sun_rgb=(1.0, 0.97, 0.92), ibl_texture="sky",
                    ibl_intensity=28000.0, bulbradius=0.03)]
    W.append(hf.geom_xml("floor", "w_terrain", "w_ground", cfg))
    for k, (key, _) in enumerate(drape_files):
        W.append(decor_geom(f"decal_{key}_{k}", mesh=f"w_drape_{k}", material=f"w_{key}", extra='castshadow="false"'))
    for k, (key, _) in enumerate(decor_files):
        extra = 'castshadow="false"' if key in ("blade", "flower") else ""
        W.append(decor_geom(f"decor_{key}_{k}", mesh=f"w_decor_{k}", material=f"w_{key}", extra=extra))
    for k, (key, _) in enumerate(wall_files):
        W.append(decor_geom(f"decor_wall_{k}", mesh=f"w_wall_{k}", material="w_rock"))
    minimap = []
    for k, (x, y, s) in enumerate(rocks):
        W.append(obstacle_geom(f"obs_rock_{k}", cfg, gtype="mesh", mesh=f"w_boulder_{k}", size=None, pos=(0, 0, 0),
                               material="w_rock"))
        minimap.append(("rock", x, y, round(s * 0.65, 2)))
    # dry-stone wall colliders: two capsules per segment, following the ground
    n = len(wall)
    for k in range(n):
        x0, y0, _ = wall[k]
        x1, y1, _ = wall[(k + 1) % n]
        z0, z1 = gh(x0, y0), gh(x1, y1)
        for j, hz in enumerate((0.11, 0.30)):
            W.append(obstacle_geom(f"obs_wall_{k}_{j}", cfg, gtype="capsule", size=(0.13,), material="w_rock",
                                   fromto=(x0, y0, z0 + hz, x1, y1, z1 + hz)))
        minimap.append(("wall", (x0 + x1) / 2, (y0 + y1) / 2, math.hypot(x1 - x0, y1 - y0) / 2, 0.2,
                        math.atan2(y1 - y0, x1 - x0)))

    def surface_at(x: float, y: float) -> str:
        if math.hypot(x, y) < near_half - 0.5:
            if slab_at(x, y) > 0.5:
                return "rock"
            if turf_at(x, y) > 0.5:
                return "grass"
            return "gravel"
        if far_snow_at(x, y) > 0.5:
            return "snow"
        if far_rock_at(x, y) > 0.5:
            return "rock"
        if far_turf_at(x, y) > 0.5:
            return "grass"
        return "gravel"

    def geom_surface(name: str) -> str:
        return "rock"

    flags = T.grading_flags("crisp_alpine", fog_rgb=FOG, cg_vibrance=1.12, fog_density=0.0016, fog_distance=35.0,
                            fog_height=10.0, fog_height_falloff=0.03)
    st = dict(stats)
    st.update(n_boulders=len(rocks), n_wall_segments=n)
    return WorldSpec(
        id=INFO.id, title=INFO.title,
        assets_xml="\n    ".join(A), worldbody_xml="\n    ".join(W), custom_xml=custom_xml(flags),
        visual_xml=f'<map znear="0.02" zfar="800" haze="0.3"/><rgba haze="{FOG[0]} {FOG[1]} {FOG[2]} 1"/>'
                   '<quality shadowsize="4096"/>',
        spawn=SPAWN, ground_height=gh, bounds_radius=BOUNDS, minimap=minimap,
        sky_rgb=tuple(SKY["zenith"]), fog_rgb=FOG, clear_rgb=tuple(SKY["horizon"]),
        surface_at=surface_at, geom_surface=geom_surface, ambient="alpine", default_surface="gravel",
        ground_rgb=tuple(PAL["gravel"][1]),
        hero_camera=dict(distance=1.45, azimuth=155.0, elevation=1.0, lookat_z=0.30, wide_distance=11.0),
        stats=st,
    )


def _uv_shift(m: P.Mesh, k: int, variants: int = 8) -> P.Mesh:
    out = m.copy()
    out.uv[:, 0] = (out.uv[:, 0] + k / variants) % 1.0
    return out
