"""Mars Analogue: a dusty crater floor under a butterscotch sky (simulated what-if test world).

The play area sits on the floor of a large impact crater (think Gale crater): red-orange
regolith with gentle rolling ground (<= 8 deg), a few shallow small craters, dark bedrock
outcrop patches (walkable, "rock" footsteps), basalt boulders and wind-carved ventifacts as IR
obstacles and a ring of boulders/ventifacts around the bounds. The crater rim forms the
horizon all around; secondary craters and small buttes sit on the floor beyond the ring.

Gravity is set to Mars' 3.721 m/s^2 as a WHAT-IF: the robot model, servo limits and gait are
the Earth hardware's, only gravity changes (no atmosphere/temperature/dust effects are modelled).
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
MARS_G = 3.721
INFO = WorldInfo(
    id="mars", title="Mars Analogue",
    tagline="What-if: the hexapod on a crater floor at 0.38 g",
    description=("WHAT-IF scenario: the same robot on a Mars-like crater floor with Mars gravity (3.721 m/s^2); "
                 "only gravity changes, not the hardware. Red regolith with gentle rolling ground (slopes <= 8 deg), "
                 "shallow craters, basalt boulders and ventifacts as IR obstacles, a crater rim on the horizon and a "
                 "dusty butterscotch sky. Simulated test environment, not a Mars mission model."),
    order=70, accent_rgb=(0.80, 0.42, 0.24))

BOUNDS = 12.0
SPAWN = (0.0, 0.0, 0.0)
RING_R = 12.9
WIND = math.radians(-35.0)          # prevailing wind (ventifacts point along it)
PAL = dict(T.PALETTES["mars"])
PAL.update({
    "regolith": [CC.H("6e3d29"), CC.H("8f5535"), CC.H("af7149"), CC.H("cc9466")],
    "dust": [CC.H("c7804f"), CC.H("dca06c")],
    "bedrock": [CC.H("4a2c24"), CC.H("6a4034"), CC.H("8c5a46"), CC.H("b07c60")],
    "basalt": [CC.H("33282a"), CC.H("4c3a36"), CC.H("6b5046"), CC.H("8e6e5c")],
    "butte": [CC.H("6e3a28"), CC.H("8e5034"), CC.H("ad6d48"), CC.H("cf9a72")],
    "dust_coat": CC.H("9a6446"),
})
SKY = dict(T.SKY_STYLES["mars"])
SKY.update(zenith=CC.H("8c6450"), mid=CC.H("c08a66"), horizon=CC.H("e4b88c"), horizon_warm=CC.H("ecc49a"),
           ground=CC.H("9a5a3a"), sun_az=55.0, sun_el=34.0, sun_rgb=CC.H("fbf6ee"), glow=0.42, disk=0.9,
           glow_width=(4.0, 22.0), halo=0.22, halo_rgb=CC.H("c9d3dc"), haze_band=0.55, haze_width=4.5,
           low_tint=0.4, low_rgb=CC.H("dfa77a"), cloud_lit=CC.H("f2dcc6"), cloud_mid=CC.H("ddbda0"),
           cloud_shadow=CC.H("b48c74"), cloud_rim=CC.H("f6e4d0"), cumulus=0, puffs=0.0, cirrus=0.32, seed=31)
SUN_AZ, SUN_EL = SKY["sun_az"], SKY["sun_el"]
MASK_HALF = 24.0
MASK_N = 768
RIM_R = 104.0


# ---------------------------------------------------------------------------
# geography
# ---------------------------------------------------------------------------
def _core_craters(seed: int):
    rng = np.random.default_rng(seed + 900)
    out = []
    for (r, a) in ((6.5, 30), (9.0, 145), (7.5, -110), (10.5, -20)):
        a = math.radians(a + rng.uniform(-15, 15))
        out.append((r * math.cos(a), r * math.sin(a), rng.uniform(1.6, 2.6)))
    return out


def _terrain(seed: int) -> TR.Heightfield:
    hf = TR.Heightfield(120.0, 1025)
    X, Y, R = hf.X, hf.Y, hf.R
    core = TR.rolling_core(hf, amp=0.22, wl=(4.0, 12.0), seed=seed + 7, extent=17.0)
    for (cx, cy, cr) in _core_craters(seed):
        core = core + CC.crater(X, Y, cx, cy, cr, depth=0.16, rim=0.07, rim_width=0.4)
    core = core * TR.clearing_weight(R, 1.6, 4.0)
    core = TR.limit_slope(hf, core, max_deg=7.5, r_max=BOUNDS + 2.0)
    # crater floor beyond the bounds: secondary craters, low swells
    rng = np.random.default_rng(seed + 901)
    far = TR.backdrop_hills(hf, r0=BOUNDS + 7.0, r1=80.0, amp=3.0, seed=seed, wl=(12.0, 50.0), power=1.3,
                            base_rise=0.2)
    for _ in range(7):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(28.0, 80.0)
        cr = rng.uniform(5.0, 16.0)
        far = far + CC.crater(X, Y, rr * math.cos(a), rr * math.sin(a), cr, depth=cr * 0.18, rim=cr * 0.08,
                              rim_width=0.3) * TR.smoothstep(BOUNDS + 6.0, BOUNDS + 14.0, R)
    # the big crater rim on the horizon (irregular height, terraced inner wall)
    nz = TR.band_noise(hf.n, hf.dx, 40.0, 160.0, seed=seed + 902)
    nz2 = TR.band_noise(hf.n, hf.dx, 12.0, 40.0, seed=seed + 903)
    Rn = R + 3.0 * nz
    H = 17.0 * (1.0 + 0.2 * nz + 0.06 * nz2)
    rim = H * np.exp(-((Rn - RIM_R) / 18.0) ** 2)
    wall = H * TR.smoothstep(RIM_R - 45.0, RIM_R, Rn) * 0.5
    terr = 0.8 * np.sin(Rn / 4.0) * TR.smoothstep(RIM_R - 35.0, RIM_R - 10.0, Rn) * TR.smoothstep(RIM_R + 5, RIM_R - 5, Rn)
    outer = np.where(Rn > RIM_R, H * 0.6 * np.exp(-(Rn - RIM_R) / 30.0), 0.0)
    big = np.maximum(rim, np.where(Rn < RIM_R, wall + terr, outer))
    hf.h = core + far + big * TR.smoothstep(BOUNDS + 20.0, BOUNDS + 40.0, R)
    return hf


def _bedrock_mask(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 410)
    xs = np.linspace(-MASK_HALF, MASK_HALF, MASK_N)
    X, Y = np.meshgrid(xs, xs)
    d = np.full(X.shape, 1e9)
    for _ in range(8):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(3.5, 18.0)
        cx, cy = r * math.cos(a), r * math.sin(a)
        rx, ry = rng.uniform(0.7, 1.6), rng.uniform(0.4, 1.0)
        th = rng.uniform(0, math.pi)
        u = (X - cx) * math.cos(th) + (Y - cy) * math.sin(th)
        v = -(X - cx) * math.sin(th) + (Y - cy) * math.cos(th)
        d = np.minimum(d, np.hypot(u / rx, v / ry) - 1.0)
    edge = T.spectral(MASK_N, 2.0, seed + 411, 6, 90) * 0.22
    m = np.clip(0.5 - (d + edge) / 0.15, 0, 1)
    m *= np.hypot(X, Y) > 2.2
    return m.astype(np.float32)


def _layout(seed: int, gh):
    rng = np.random.default_rng(seed + 77)
    craters = _core_craters(seed)
    guides = TR.guide_points(SPAWN)            # basalt boulders on the AUTO heading (IR within ~40 s)
    av = [(cx, cy, cr * 1.15) for cx, cy, cr in craters] + [(0, 0, 2.8)] + TR.guide_avoid(guides)
    vents = TR.scatter(6, 3.2, 11.0, 2.6, seed=seed + 1, avoid=av)
    vents = [(x, y, rng.uniform(0.45, 0.7)) for x, y in vents]
    av += [(x, y, 2.0) for x, y, _ in vents]
    rocks = TR.scatter(7, 3.0, 11.0, 2.4, seed=seed + 2, avoid=av)
    rocks = guides + [(x, y, rng.uniform(0.45, 0.8)) for x, y in rocks]
    ring = []
    n = int(round(2 * math.pi * RING_R / 0.95))
    a0 = rng.uniform(0, 2 * math.pi)
    for k in range(n):
        a = a0 + 2 * math.pi * k / n + rng.uniform(-0.01, 0.01)
        rr = RING_R + rng.uniform(-0.2, 0.25)
        # long axis (local x) along the ring: overlapping rocks leave no robot-sized gaps
        ring.append((rr * math.cos(a), rr * math.sin(a), k % 3 == 0, a + math.pi / 2 + rng.uniform(-0.25, 0.25)))
    return craters, vents, rocks, ring


# ---------------------------------------------------------------------------
def build(cfg, seed: int = 0) -> WorldSpec:
    c = CC.CoastCache(INFO.id, VERSION, seed, module=__name__)
    hf = TR.Heightfield(120.0, 1025)
    hf.h = c.array("heights", lambda: _terrain(seed).h).astype(np.float64)
    gh = hf.sampler()
    hf_file = c.file("terrain.hf", hf.write)
    bed_m = c.array("bedrock_mask", lambda: _bedrock_mask(seed))
    bed_at = TR.mask_sampler(bed_m, MASK_HALF)
    bed_field = TR.mask_field(bed_m, MASK_HALF)
    nrm = lambda x, y: TR.surface_normal(gh, x, y, 0.25)
    craters, vents, rocks, ring = _layout(seed, gh)
    stats = c.json("stats", lambda: {
        "max_slope_bounds_deg": hf.max_slope_deg(BOUNDS),
        "max_slope_ring_deg": hf.max_slope_deg(RING_R + 1.0),
        "clearing_max_abs_mm": float(np.abs(hf.h[hf.R <= 1.6]).max() * 1000),
        "rim_height_m": float(hf.h.max()),
    })

    # ---- textures ----
    reg, bed, bas, butte, sky = c.parallel(
        lambda: T.save_material(c, "regolith", lambda: CC.ripple_sand(
            2048, PAL["regolith"], seed, k=(9, 23), amp_ripple=0.18, warp=2.5, shade=0.03, macro_keep=0.25,
            speckle=0.09, speckle_colors=[CC.H("3a2420"), CC.H("5a3a2c"), CC.H("e0a676")], hue=0.6,
            warm=(0.06, 0.02, -0.03), cool=(-0.03, -0.02, 0.02)), normal_strength=1.2),
        lambda: T.save_material(c, "bedrock", lambda: CC.strata_rock(1024, PAL["bedrock"], seed + 1, bands=7,
                                                                     streaks=0.3, facets=0.55), normal_strength=2.5),
        lambda: T.save_material(c, "basalt", lambda: T.rock_surface(1024, PAL["basalt"], seed + 2,
                                                                    lichen=PAL["dust_coat"], lichen_amount=0.2,
                                                                    strata=0.1), normal_strength=3.0),
        lambda: T.save_material(c, "butte", lambda: CC.strata_rock(1024, PAL["butte"], seed + 3, bands=10, streaks=0.8,
                                                                   facets=0.6), normal_strength=2.5),
        lambda: T.save_sky(c, "sky", lambda: CC.sky_cube_ext(1024, SKY)))

    # ---- meshes ----
    def _small_rocks():
        """Lots of small dark rocks and pebbles (decor), denser around the shallow craters (ejecta)."""
        protos = [P.rock(seed * 42 + k, (0.05 + 0.015 * (k % 4), 0.04 + 0.012 * (k % 3), 0.035), subdiv=1,
                         flat_bottom=0.3) for k in range(10)]
        av = [(x, y, s * 0.8) for x, y, s in rocks] + [(x, y, s) for x, y, s in vents]
        pts = TR.scatter(2200, 1.7, 30.0, 0.22, seed=seed + 80, avoid=av, max_tries=60000)
        rng = np.random.default_rng(seed + 82)
        for (cx, cy, cr) in craters:
            for _ in range(40):
                a = rng.uniform(0, 6.28)
                r = cr * rng.uniform(1.0, 1.8)
                pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        b = P.scatter_batch(pts, lambda i, r: protos[i % 10], gh, chunk=20.0, seed=seed + 81, normal_fn=nrm,
                            align_to_slope=1.0, scale_range=(0.5, 2.0), sink=0.008)
        return [P.merge([m for _, m in b])]

    def _mid_rocks():
        """Medium boulders and ventifacts scattered on the crater floor beyond the ring."""
        rng = np.random.default_rng(seed + 90)
        out = []
        for k, (x, y) in enumerate(TR.scatter(110, RING_R + 1.5, 70.0, 2.5, seed=seed + 91)):
            s = rng.uniform(0.4, 1.6)
            if rng.random() < 0.4:
                m = CC.ventifact(seed * 300 + k, s, WIND + rng.uniform(-0.2, 0.2))
            else:
                m = P.rock(seed * 310 + k, (s * 1.2, s, s * 0.7), subdiv=2)
            out.append(P.transform(m, None, (x, y, gh(x, y) - s * 0.1)))
        return [P.merge(out)]

    def _bedrock():
        return [P.drape_patch(gh, bed_field, MASK_HALF - 0.5, step=0.1, lift=0.025, uv_tile=2.5)]

    def _buttes():
        rng = np.random.default_rng(seed + 100)
        out = []
        for k, (r, a, rad, hgt) in enumerate(((66, 200, 7, 5), (82, 228, 11, 8), (72, 150, 5, 4), (86, 300, 9, 7),
                                              (64, 25, 5, 4), (88, 82, 12, 7))):
            x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
            m = CC.mesa(seed * 60 + k, rad, hgt, n_ang=56, aspect=rng.uniform(1.1, 1.6), u_tile=8.0, v_tile=8.0)
            m = P.transform(m, None, (x, y, 0.0))
            # talus/skirt follows the crater wall under the whole footprint (sunk 6 % of the height),
            # the cap rock stays flat: no floating slab edges
            out.append(CC.seat_on_ground(m, gh, sink=hgt * 0.06, fade=0.45, anchor_q=30.0, v_tile=8.0))
        return [P.merge(out)]

    rock_files = CC.mesh_set(c, "smallrocks", _small_rocks)
    mid_files = CC.mesh_set(c, "midrocks", _mid_rocks)
    bed_files = CC.mesh_set(c, "bedrock", _bedrock)
    butte_files = CC.mesh_set(c, "buttes", _buttes)
    rock_obs = []
    for k, (x, y, s) in enumerate(rocks):
        rock_obs.append(c.file(f"rock_{k}.msh", lambda p, k=k, s=s: P.write_msh(
            p, P.rock(seed * 200 + k, (s * 1.3, s, s * 0.85), subdiv=3))))
    vent_obs = []
    for k, (x, y, s) in enumerate(vents):
        vent_obs.append(c.file(f"vent_{k}.msh", lambda p, k=k, s=s: P.write_msh(
            p, CC.ventifact(seed * 220 + k, s, WIND + 0.15 * (k % 3 - 1)))))
    ring_protos = []
    for k in range(10):
        if k < 6:
            mk = (lambda k=k: P.rock(seed * 210 + k, (1.1, 0.95, 0.7), subdiv=3, roughness=0.3))
        else:
            mk = (lambda k=k: CC.ventifact(seed * 230 + k, 0.75, 0.0))
        ring_protos.append(c.file(f"ringrock_{k}.msh", lambda p, mk=mk: P.write_msh(p, mk())))

    # ---- assets ----
    A = [T.sky_texture_xml("sky", sky)]
    for nm, files in (("w_reg", reg), ("w_bed", bed), ("w_basalt", bas), ("w_butte", butte)):
        A.append(T.pbr_texture_xml(nm, files))
    A.append(hf.asset_xml("w_terrain", hf_file, base=2.0))
    A.append(material_xml("w_ground", rgb="w_reg_rgb", normal="w_reg_n", orm="w_reg_orm", roughness=1.0,
                          texrepeat=(56, 56)))
    A.append(material_xml("w_bed", rgb="w_bed_rgb", normal="w_bed_n", orm="w_bed_orm", roughness=1.0))
    A.append(material_xml("w_basalt", rgb="w_basalt_rgb", normal="w_basalt_n", orm="w_basalt_orm", roughness=1.0))
    A.append(material_xml("w_butte", rgb="w_butte_rgb", normal="w_butte_n", orm="w_butte_orm", roughness=1.0))
    meshes = []
    for nm, files in (("smallrocks", rock_files), ("midrocks", mid_files), ("bedrock", bed_files),
                      ("buttes", butte_files)):
        for k, p in enumerate(files):
            A.append(mesh_asset_xml(f"w_{nm}_{k}", p))
            meshes.append((nm, k))
    for k, p in enumerate(rock_obs):
        A.append(mesh_asset_xml(f"w_rock_{k}", p))
    for k, p in enumerate(vent_obs):
        A.append(mesh_asset_xml(f"w_vent_{k}", p))
    for k, p in enumerate(ring_protos):
        A.append(mesh_asset_xml(f"w_ringrock_{k}", p))

    # ---- worldbody ----
    sd = sun_direction(SUN_AZ, SUN_EL)
    W = [lights_xml(sun_dir=sd, sun_intensity=92000.0, sun_rgb=(1.0, 0.94, 0.86), ibl_texture="sky",
                    ibl_intensity=24000.0, bulbradius=0.025)]
    W.append(hf.geom_xml("floor", "w_terrain", "w_ground", cfg))
    mat = {"smallrocks": "w_basalt", "midrocks": "w_basalt", "bedrock": "w_bed", "buttes": "w_butte"}
    noshadow = ("bedrock",)
    for nm, k in meshes:
        extra = 'castshadow="false"' if nm in noshadow else ""
        W.append(decor_geom(f"decor_{nm}_{k}", mesh=f"w_{nm}_{k}", material=mat[nm], extra=extra))
    minimap = []
    for k, (x, y, s) in enumerate(rocks):
        W.append(obstacle_geom(f"obs_rock_{k}", cfg, gtype="mesh", mesh=f"w_rock_{k}", size=None,
                               pos=(x, y, gh(x, y) - s * 0.10), material="w_basalt"))
        minimap.append(("rock", x, y, round(s * 0.6, 2)))
    for k, (x, y, s) in enumerate(vents):
        W.append(obstacle_geom(f"obs_vent_{k}", cfg, gtype="mesh", mesh=f"w_vent_{k}", size=None,
                               pos=(x, y, gh(x, y) - s * 0.08), material="w_basalt"))
        minimap.append(("rock", x, y, round(s * 0.7, 2)))
    for k, (x, y, is_vent, yaw) in enumerate(ring):
        proto = (6 + k % 4) if is_vent else (k % 6)
        W.append(obstacle_geom(f"obs_ringrock_{k}", cfg, gtype="mesh", mesh=f"w_ringrock_{proto}", size=None,
                               pos=(x, y, gh(x, y) - 0.07), material="w_basalt",
                               quat=(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))))
        minimap.append(("rock", x, y, 0.5))

    def surface_at(x: float, y: float) -> str:
        return "rock" if bed_at(x, y) > 0.5 else "regolith"

    def geom_surface(name: str) -> str:
        return "rock"

    fog = (0.88, 0.68, 0.52)
    flags = T.grading_flags("dusty_mars", fog_rgb=fog, fog_density=0.0014, fog_distance=26.0,
                            fog_cut__off__distance=760.0, cg_vibrance=1.06, cg_saturation=0.97,
                            cg_temperature=0.08, vignette_midpoint=0.62)
    st = dict(stats)
    st.update(n_vents=len(vents), n_rocks=len(rocks), n_ring=len(ring), gravity_mps2=MARS_G,
              n_core_craters=len(craters))
    return WorldSpec(
        id=INFO.id, title=INFO.title,
        assets_xml="\n    ".join(A), worldbody_xml="\n    ".join(W), custom_xml=custom_xml(flags),
        visual_xml='<map znear="0.02" zfar="800"/><quality shadowsize="4096"/>',
        option_attrs={"gravity": f"0 0 {-MARS_G}"},
        spawn=SPAWN, ground_height=gh, bounds_radius=BOUNDS, minimap=minimap,
        sky_rgb=tuple(SKY["zenith"]), fog_rgb=fog, clear_rgb=tuple(SKY["horizon"]),
        surface_at=surface_at, geom_surface=geom_surface, ambient="mars", default_surface="regolith",
        ground_rgb=tuple(PAL["regolith"][2]),
        hero_camera=dict(distance=1.45, azimuth=215.0, elevation=-6.0, lookat_z=0.22, wide_distance=11.0),
        stats=st,
    )
