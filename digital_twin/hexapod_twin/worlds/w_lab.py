"""Robotics Lab Arena: a PBR re-skin of the v1 arena (simulated test world).

Same 4 x 4 m obstacle course as the ``arena`` scenario (same obstacle positions, sizes and
spawn, so the IR-avoidance behaviour is comparable), but rendered as a lab: polished
concrete floor, painted block walls with a gold cap, wooden crates, slate blocks and
plastic barrels, traffic cones, shelving, safety tape and soft ceiling light panels.
The legacy ``arena`` scenario itself is unchanged (results/ depend on it).
"""
from __future__ import annotations

import math

import numpy as np

from .. import model_builder as MB
from . import props as P
from . import textures as T
from .base import (WorldInfo, WorldSpec, custom_xml, decor_geom, f, material_xml, mesh_asset_xml, obstacle_geom,
                   ground_contact, texture_xml, WORLD_COLLIDE)
from .cache import WorldCache

VERSION = "1"
INFO = WorldInfo(
    id="lab", title="Robotics Lab Arena",
    tagline="The canonical IR obstacle-avoidance course",
    description=("The 4 x 4 m arena from the v1 twin, re-skinned as a robotics lab: polished concrete, "
                 "painted block walls, crates, barrels and cones. Same obstacle layout as the 'arena' "
                 "results. Flat indoor floor. Simulated test environment."),
    order=10, accent_rgb=(0.83, 0.65, 0.29))

PAL = T.PALETTES["lab"]
HALL = 7.0             # hall half size (m)
HALL_H = 3.6


def build(cfg, seed: int = 0) -> WorldSpec:
    c = WorldCache(INFO.id, VERSION, seed, module=__name__)
    A_half = MB.ARENA_HALF
    conc = T.save_material(c, "concrete", lambda: T.concrete_floor(2048, PAL["concrete"], seed, joints=1),
                           normal_strength=1.2)
    blocks = T.save_material(c, "blocks", lambda: T.painted_blocks(1024, PAL["wall"][2], seed + 1, rows=8, cols=4),
                             normal_strength=2.0)
    hallw = T.save_material(c, "hallwall", lambda: T.painted_blocks(1024, (0.80, 0.80, 0.77), seed + 2, rows=6,
                                                                     cols=3), normal_strength=1.5)
    crate = T.save_material(c, "crate", lambda: T.wood_planks(1024, PAL["wood"], seed + 3, planks=4),
                            normal_strength=2.5)
    room = T.save_sky(c, "room", lambda: T.room_cube(512, half=HALL, height=HALL_H, eye=1.0))
    cone_png = c.file("cone_strip.png", lambda p: T.save_png(p, T.stripes_strip(
        [(0.95, 0.38, 0.06), (0.96, 0.96, 0.94), (0.95, 0.38, 0.06), (0.96, 0.96, 0.94), (0.95, 0.38, 0.06)],
        [0.25, 0.42, 0.55, 0.7])))
    tape_png = c.file("tape.png", lambda p: T.save_png(p, _tape(256)))

    meshes = {}

    def mesh(name, make):
        meshes[name] = c.file(name + ".msh", lambda p: P.write_msh(p, make()))

    # obstacles: same layout as the v1 arena (seed 0)
    rng = np.random.default_rng(seed)
    obs = []
    for i, (kind, x, y, a, b, h, yaw, mat) in enumerate(MB._ARENA_OBSTACLES):
        if seed:
            x += rng.uniform(-0.12, 0.12)
            y += rng.uniform(-0.12, 0.12)
            yaw += rng.uniform(-25, 25)
        obs.append((kind, x, y, a, b, h, yaw, mat))
        if kind == "box":
            mesh(f"obs_box_{i}", lambda a=a, b=b, h=h: P.box_mesh(a, b, h, uv_scale=1.0))
        else:
            mesh(f"obs_cyl_{i}", lambda a=a, b=b: P.cylinder_mesh(a, b, 40, uv_scale=1.0, rings=2))
    t, hgt = 0.04, 0.28
    walls = (("wall_n", 0, A_half + t, A_half + 2 * t, t), ("wall_s", 0, -A_half - t, A_half + 2 * t, t),
             ("wall_e", A_half + t, 0, t, A_half), ("wall_w", -A_half - t, 0, t, A_half))
    for nm, x, y, sx, sy in walls:
        mesh(nm, lambda sx=sx, sy=sy: P.box_mesh(sx, sy, hgt / 2, uv_scale=1.0))
    mesh("cone", lambda: P.merge([P.cone_mesh(0.11, 0.018, 0.42, 24),
                                  P.transform(P.box_mesh(0.15, 0.15, 0.012), None, (0, 0, 0.012))]))
    mesh("cone_base", lambda: P.box_mesh(0.15, 0.15, 0.012))
    mesh("crate_big", lambda: P.box_mesh(0.3, 0.3, 0.3, uv_scale=1.0))
    mesh("crate_small", lambda: P.box_mesh(0.2, 0.25, 0.18, uv_scale=1.0))
    mesh("hall_wall_ns", lambda: P.box_mesh(HALL, 0.1, HALL_H / 2, uv_scale=0.5))
    mesh("hall_wall_ew", lambda: P.box_mesh(0.1, HALL, HALL_H / 2, uv_scale=0.5))

    A = [T.sky_texture_xml("sky", room)]
    for nm, files in (("w_conc", conc), ("w_blocks", blocks), ("w_hallw", hallw), ("w_crate", crate)):
        A.append(T.pbr_texture_xml(nm, files))
    A.append(texture_xml("w_cone_rgb", cone_png, colorspace="sRGB"))
    A.append(texture_xml("w_tape_rgb", tape_png, colorspace="sRGB"))
    A.append(material_xml("w_floor", rgb="w_conc_rgb", normal="w_conc_n", orm="w_conc_orm", roughness=1.0,
                          texrepeat=(0.5, 0.5), texuniform=True))
    A.append(material_xml("w_blocks", rgb="w_blocks_rgb", normal="w_blocks_n", orm="w_blocks_orm", roughness=1.0))
    A.append(material_xml("w_hallw", rgb="w_hallw_rgb", normal="w_hallw_n", orm="w_hallw_orm", roughness=1.0))
    A.append(material_xml("w_crate", rgb="w_crate_rgb", normal="w_crate_n", orm="w_crate_orm", roughness=1.0))
    A.append(material_xml("w_slate", rgba=(0.36, 0.40, 0.47, 1), roughness=0.55))
    A.append(material_xml("w_orange", rgba=(0.90, 0.43, 0.12, 1), roughness=0.38))
    A.append(material_xml("w_teal", rgba=(0.18, 0.47, 0.54, 1), roughness=0.38))
    A.append(material_xml("w_cone", rgb="w_cone_rgb", roughness=0.45))
    A.append(material_xml("w_cap", rgba=(0.78, 0.60, 0.26, 1), roughness=0.35, metallic=0.6))
    A.append(material_xml("w_pad", rgba=(0.14, 0.19, 0.25, 1), roughness=0.5))
    A.append(material_xml("w_tape", rgb="w_tape_rgb", roughness=0.5, texrepeat=(1, 1)))
    A.append(material_xml("w_metal", rgba=(0.55, 0.57, 0.60, 1), roughness=0.35, metallic=0.9))
    A.append(material_xml("w_shelf", rgba=(0.20, 0.33, 0.52, 1), roughness=0.45, metallic=0.4))
    A.append(material_xml("w_ceiling", rgba=(0.75, 0.76, 0.78, 1), roughness=0.9))
    A.append(material_xml("w_panel", rgba=(1.0, 0.98, 0.94, 1), roughness=0.5, emission=1.0))
    A.append(material_xml("w_band", rgba=(0.16, 0.27, 0.42, 1), roughness=0.55))
    A.append(material_xml("w_window", rgba=(0.82, 0.90, 1.0, 1), roughness=0.2, emission=0.8))
    A.append(material_xml("w_bench", rgba=(0.55, 0.40, 0.25, 1), roughness=0.6))
    for nm, p in meshes.items():
        A.append(mesh_asset_xml(f"w_{nm}", p))

    # ---- lights: image light from the room cube + soft overhead key + two fill spots ----
    W = []
    W.append('<light name="w_ibl" type="image" texture="sky" intensity="22000" castshadow="false" diffuse="0.3 0.3 0.3"/>')
    W.append('<light name="w_key" type="directional" pos="0.6 -0.9 6" dir="-0.18 0.24 -1" intensity="60000" '
             'diffuse="0.42 0.41 0.40" specular="0.2 0.2 0.2" castshadow="true" bulbradius="0.2"/>')
    for k, (x, y) in enumerate(((-1.2, -1.0), (1.2, 1.0))):
        W.append(f'<light name="w_spot{k}" type="spot" pos="{f(x, y, 3.3)}" dir="0 0 -1" cutoff="55" exponent="2" '
                 f'intensity="6000" range="12" diffuse="0.12 0.12 0.11" castshadow="false" bulbradius="0.3"/>')
    W.append(f'<geom name="floor" type="plane" size="{HALL} {HALL} 0.05" material="w_floor" '
             f'{ground_contact(cfg)} {WORLD_COLLIDE} group="2"/>')
    # arena walls (IR obstacles) + gold caps
    minimap = []
    for nm, x, y, sx, sy in walls:
        W.append(obstacle_geom(nm, cfg, mesh=f"w_{nm}", pos=(x, y, hgt / 2), material="w_blocks"))
        W.append(decor_geom(f"{nm}_cap", gtype="box", size=(sx + 0.004, sy + 0.004, 0.006), pos=(x, y, hgt + 0.006),
                            material="w_cap"))
        minimap.append(("wall", x, y, sx, sy, 0.0))
    mat_of = {"obs_wood": "w_crate", "obs_slate": "w_slate", "obs_orange": "w_orange", "obs_teal": "w_teal"}
    for i, (kind, x, y, a, b, h, yaw, mat) in enumerate(obs):
        if kind == "box":
            q = (math.cos(math.radians(yaw) / 2), 0, 0, math.sin(math.radians(yaw) / 2))
            W.append(obstacle_geom(f"obs_{i}", cfg, mesh=f"w_obs_box_{i}", pos=(x, y, h), quat=q, material=mat_of[mat]))
            minimap.append(("box", x, y, a, b, math.radians(yaw)))
        else:
            W.append(obstacle_geom(f"obs_{i}", cfg, mesh=f"w_obs_cyl_{i}", pos=(x, y, b), material=mat_of[mat]))
            # a darker rim ring on the barrels
            W.append(decor_geom(f"obs_{i}_rim", gtype="cylinder", size=(a + 0.004, 0.012), pos=(x, y, 2 * b - 0.03),
                                material="w_metal"))
            minimap.append(("cylinder" if False else "rock", x, y, a))
    # start pad (decor) and safety tape border outside the arena walls
    sx, sy, _ = MB.ARENA_SPAWN
    W.append(decor_geom("start_ring", gtype="cylinder", size=(0.30, 0.0008), pos=(sx, sy, 0.0008), material="w_cap"))
    W.append(decor_geom("start_pad", gtype="cylinder", size=(0.285, 0.001), pos=(sx, sy, 0.0011), material="w_pad"))
    tb = A_half + 0.25
    for k, (x, y, hx, hy) in enumerate(((0, tb, tb + 0.05, 0.05), (0, -tb, tb + 0.05, 0.05),
                                         (tb, 0, 0.05, tb - 0.05), (-tb, 0, 0.05, tb - 0.05))):
        W.append(decor_geom(f"tape_{k}", gtype="box", size=(hx, hy, 0.0006), pos=(x, y, 0.0006), material="w_tape"))
    # hall: walls, ceiling with light panels
    W.append(decor_geom("hall_n", mesh="w_hall_wall_ns", pos=(0, HALL + 0.1, HALL_H / 2), material="w_hallw"))
    W.append(decor_geom("hall_s", mesh="w_hall_wall_ns", pos=(0, -HALL - 0.1, HALL_H / 2), material="w_hallw"))
    W.append(decor_geom("hall_e", mesh="w_hall_wall_ew", pos=(HALL + 0.1, 0, HALL_H / 2), material="w_hallw"))
    W.append(decor_geom("hall_w", mesh="w_hall_wall_ew", pos=(-HALL - 0.1, 0, HALL_H / 2), material="w_hallw"))
    # painted wainscot band (blue, lower 1.1 m) and a high window strip on the hall walls
    for nm, (x, y, hx, hy) in (("n", (0, HALL - 0.005, HALL, 0.01)), ("s", (0, -HALL + 0.005, HALL, 0.01)),
                                ("e", (HALL - 0.005, 0, 0.01, HALL)), ("w", (-HALL + 0.005, 0, 0.01, HALL))):
        W.append(decor_geom(f"band_{nm}", gtype="box", size=(hx, hy, 0.55), pos=(x, y, 0.55), material="w_band"))
        W.append(decor_geom(f"bandline_{nm}", gtype="box", size=(hx, hy * 1.5, 0.02), pos=(x, y, 1.12),
                            material="w_cap"))
        W.append(decor_geom(f"window_{nm}", gtype="box", size=(hx * 0.9 if hx > 1 else hx, hy * 0.9 if hy > 1 else hy,
                                                                0.35), pos=(x, y, 2.75), material="w_window",
                            extra='castshadow="false"'))
    W.append(decor_geom("ceiling", gtype="box", size=(HALL + 0.2, HALL + 0.2, 0.05), pos=(0, 0, HALL_H + 0.05),
                        material="w_ceiling", extra='castshadow="false"'))
    for i in range(-2, 3):
        for j in (-1, 0, 1):
            W.append(decor_geom(f"panel_{i}_{j}", gtype="box", size=(0.6, 0.18, 0.01),
                                pos=(i * 2.0, j * 2.0, HALL_H - 0.01), material="w_panel", extra='castshadow="false"'))
    # props around the arena: cones, crates, shelves, workbench
    rng = np.random.default_rng(seed + 9)
    for k, (x, y) in enumerate(((2.75, 2.55), (2.6, -2.7), (-2.7, 2.6), (-2.55, -2.8), (3.1, 0.4), (-3.0, -0.6))):
        W.append(decor_geom(f"cone_{k}", mesh="w_cone", pos=(x, y, 0.0), material="w_cone",
                            quat=(math.cos(k), 0, 0, math.sin(k))))
    for k, (x, y, big) in enumerate(((4.2, 3.4, 1), (4.75, 3.3, 0), (4.4, 2.75, 0), (-4.6, -3.6, 1), (-4.0, -3.9, 0),
                                     (-4.9, 3.0, 1))):
        nm = "w_crate_big" if big else "w_crate_small"
        z = 0.3 if big else 0.18
        W.append(decor_geom(f"crate_{k}", mesh=nm, pos=(x, y, z), material="w_crate",
                            quat=(math.cos(0.2 * k), 0, 0, math.sin(0.2 * k))))
    if True:   # stacked crate
        W.append(decor_geom("crate_top", mesh="w_crate_small", pos=(4.2, 3.4, 0.78), material="w_crate",
                            quat=(math.cos(0.4), 0, 0, math.sin(0.4))))
    # metal shelving along the north hall wall
    for k in range(3):
        x0 = -4.0 + 2.4 * k
        for lvl in (0.05, 0.75, 1.45, 2.1):
            W.append(decor_geom(f"shelf_{k}_{lvl:.2f}", gtype="box", size=(1.1, 0.3, 0.015),
                                pos=(x0, HALL - 0.45, lvl), material="w_shelf"))
        for dx in (-1.08, 1.08):
            for dy in (-0.28, 0.28):
                W.append(decor_geom(f"shelfpost_{k}_{dx}_{dy}", gtype="box", size=(0.02, 0.02, 1.1),
                                    pos=(x0 + dx, HALL - 0.45 + dy, 1.1), material="w_metal"))
        for lvl in (0.78, 1.48):
            for j in range(3):
                W.append(decor_geom(f"bin_{k}_{lvl}_{j}", gtype="box", size=(0.22, 0.18, 0.12),
                                    pos=(x0 - 0.7 + 0.7 * j, HALL - 0.45, lvl + 0.135),
                                    material=("w_orange", "w_teal", "w_slate")[(j + k) % 3]))
    # workbench on the east wall
    W.append(decor_geom("bench_top", gtype="box", size=(0.45, 1.3, 0.03), pos=(HALL - 0.6, -1.5, 0.9),
                        material="w_bench"))
    for dy in (-1.2, 1.2):
        for dx in (-0.38, 0.38):
            W.append(decor_geom(f"bench_leg_{dx}_{dy}", gtype="box", size=(0.03, 0.03, 0.44),
                                pos=(HALL - 0.6 + dx, -1.5 + dy, 0.44), material="w_metal"))

    flags = T.grading_flags("indoor")
    flags["filament.cg.exposure"] = 0.0
    return WorldSpec(
        id=INFO.id, title=INFO.title,
        assets_xml="\n    ".join(A), worldbody_xml="\n    ".join(W), custom_xml=custom_xml(flags),
        visual_xml='<map znear="0.01" zfar="60" haze="0.1"/><quality shadowsize="4096"/>',
        spawn=MB.ARENA_SPAWN, ground_height=lambda x, y: 0.0, bounds_radius=A_half, minimap=minimap,
        sky_rgb=(0.80, 0.80, 0.78), fog_rgb=(0.75, 0.76, 0.78), clear_rgb=(0.20, 0.22, 0.25),
        surface_at=lambda x, y: "concrete", geom_surface=_geom_surface, ambient="lab", default_surface="concrete",
        ground_rgb=(0.62, 0.63, 0.65),
        hero_camera=dict(distance=1.35, azimuth=150.0, elevation=-12.0, lookat_z=0.14, wide_distance=4.2,
                         # QA top view: below the 3.6 m ceiling, wide lens over the arena centre
                         top_distance=3.3, top_fovy=70.0, top_lookat=(0.0, 0.0)),
        stats={"max_slope_bounds_deg": 0.0, "n_obstacles": len(obs)},
    )


def _geom_surface(name: str) -> str:
    if name.startswith("wall_"):
        return "concrete"
    try:
        i = int(name.split("_")[1])
        mat = MB._ARENA_OBSTACLES[i][7]
    except Exception:
        return "concrete"
    return {"obs_wood": "wood", "obs_slate": "concrete", "obs_orange": "metal", "obs_teal": "metal"}.get(mat, "concrete")


def _tape(n: int) -> np.ndarray:
    """Yellow/black diagonal hazard stripes (tileable)."""
    yy, xx = np.mgrid[0:n, 0:n] / n
    s = ((xx + yy) * 6) % 1.0 < 0.5
    img = np.where(s[..., None], np.array([0.95, 0.76, 0.12], np.float32), np.array([0.08, 0.08, 0.08], np.float32))
    return img.astype(np.float32)
