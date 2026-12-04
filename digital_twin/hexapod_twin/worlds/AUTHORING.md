# Writing a world for TwinForge

Worlds are simulated test environments. Each one is a single module, `hexapod_twin/worlds/w_<id>.py`. The registry finds it automatically (`pkgutil`). `w_grassland.py` (the Meadow, outdoor) and `w_lab.py` (indoor) are the reference implementations: copy one and change it.

## 1. Module contract

```python
from .base import WorldInfo, WorldSpec
VERSION = "1"                      # bump when you change the generated look (cache key)
INFO = WorldInfo(id="forest", title="Pine & Oak Forest", tagline="...",
                 description="... Simulated test environment.",   # tests require "simulat"
                 order=30, accent_rgb=(0.3, 0.6, 0.3))
def build(cfg, seed=0) -> WorldSpec: ...
```

`build()` returns a `WorldSpec` (see `base.py`):

- XML fragments, composed with the robot by `model_builder`:
  - `assets_xml`: children of `<asset>`;
  - `worldbody_xml`: children of `<worldbody>`: lights, ground, obstacles and decor, never the robot;
  - `custom_xml`: `<numeric>`/`<text>` `filament.*` flags. Use `base.custom_xml(textures.grading_flags(...))`;
  - `visual_xml`: children of `<visual>`, merged attribute by attribute into the robot defaults, e.g. `'<map znear="0.02" zfar="600"/><rgba haze="..."/>'`.
- Other fields:
  - `option_attrs`, e.g. `{"gravity": "0 0 -3.721"}`. `timestep`, `integrator` and `cone` are ignored;
  - `spawn=(x, y, yaw)`. The ground must be exactly z = 0 within 1.2 m of the spawn point;
  - `ground_height(x, y)`: use `hf.sampler()` for terrain, `lambda x, y: 0.0` for flat floors;
  - `bounds_radius` (10-14 m outdoors);
  - `minimap`: `("tree"|"rock"|"cactus"|"water", x, y, r)` or `("wall"|"box", x, y, hx, hy, yaw_rad)`;
  - `sky_rgb`, `fog_rgb`, `clear_rgb`, `ground_rgb`, all in sRGB 0..1;
  - `hero_camera=dict(distance, azimuth, elevation, lookat_z)`, used by `render_worlds.py`. Azimuth is relative to the robot heading. Optional QA keys: `wide_distance`, `top_distance`, `top_fovy`, `top_lookat` (indoor worlds keep the top camera below the ceiling);
  - `stats`: put `max_slope_bounds_deg` here. The tests check it.
- Section 9.3 (sound) fields:
  - `surface_at(x, y) -> str`: one of `base.SURFACES`. Compute it from the same masks you use for texturing and patches, e.g. `dirt_at(x, y) > 0.5 -> "dirt"`;
  - `geom_surface(geom_name) -> str`: the material of an obstacle, for bump sounds (default `"rock"`);
  - `ambient`: one of `base.AMBIENTS` (`menu lab meadow forest alpine beach desert mars`).

Name assets and geoms `w_*`, `obs_*`, `decor_*`, `floor*`. The robot owns the material names `shell seam link servo horn foot orange red brown pcb gold ir_clear ir_dark led`, and the mesh names `shell_* tibia_blade`. Do not reuse them.

The skybox must be the texture named `sky`: it is the first skybox in the model, and it is also the IBL texture.

## 2. Geom rules (the IR sensors and the contact counters depend on them)

| What | group | collision | name |
|---|---|---|---|
| Walkable ground (hfield, floor plane, walkable rock slab) | **2** | `contype="1" conaffinity="2"` (`base.WORLD_COLLIDE`) | `floor`, `floor_*`, `terrain*` |
| IR-visible obstacle (trunk, boulder, cactus, crate, fence, wall) | **0** | `WORLD_COLLIDE` | `obs_*` (or `wall_*`) |
| Decoration (grass, flowers, canopies, far hills, decals) | **1** | `contype="0" conaffinity="0"` | `decor_*` |

- Ground and terrain are never in group 0. The IR rays (`mj_ray` on group 0) would otherwise "see" an uphill slope. The robot itself uses groups 2 and 3.
- **IR beam height.** The sensors sit 8 mm below the torso centre, which is about **0.10-0.12 m above the ground** when standing. The range is 0.20 m, in a ±12° cone, and the beam tilts with the body (±8°). Obstacles must cover **0.04-0.30 m** above their local ground, so make them at least 0.3 m tall. A tree's collider is a short cylinder (`size=(r, 0.45)`, centred 0.3 m up) hidden inside the visual trunk.
- **Keep gaps of at least 1.2 m** between obstacles, and nothing within about 2.4 m of the spawn point. Put a dense obstacle ring at about `bounds_radius + 0.9` (fence, boulders, logs) so AUTO stays in the walkable area; the robot is about 0.55 m wide.
- **Give AUTO something to avoid.** Put IR obstacles on the spawn heading with `TR.guide_points(SPAWN)` (a boulder about 2.6 m ahead and slightly right, one on the heading after the 60° turn, one more within 6 m) and keep other obstacles away with `TR.guide_avoid(guides)`. AUTO then turns within about 40 s; `test_obstacle_ahead_of_auto_heading` and the slow `test_auto_90s` (at least 1 manoeuvre) check it.
- **Obstacle meshes collide with their convex hull.** Rocks from `props.rock()` are fine. For concave shapes, add primitive colliders.
- **No MuJoCo rangefinder sensors** in worlds (`model_builder` omits them, so `info.ir_rangefinder_adr == -1`). A rangefinder ray-casts against every geom in every physics step, and against the large decor meshes it dropped the RTF to 1.4x.

## 3. Terrain: walkable core plus backdrop (`terrain.py`)

```python
hf = TR.Heightfield(half_size=120.0, n=1025)                   # 240 m square, 0.234 m spacing
core = TR.rolling_core(hf, amp=0.28, wl=(4, 12), seed=seed, extent=17)   # mounds, dips, banks, flat patches
core *= TR.clearing_weight(hf.R, r_flat=1.6, r_blend=4.0)       # z == 0 at the spawn, C1 blend
core = TR.limit_slope(hf, core, max_deg=7.5, r_max=bounds + 2)  # guarantees <= 8 deg where the robot walks
hf.h = core + TR.backdrop_hills(hf, r0=bounds + 7, r1=105, amp=17, seed=seed, ridged=0.0)
gh = hf.sampler()                                               # fast scalar ground_height
assets += hf.asset_xml("w_terrain", c.file("terrain.hf", hf.write), base=2.0)   # MuJoCo binary hfield
world  += hf.geom_xml("floor", "w_terrain", "w_ground", cfg)    # group 2, floor contact params
hf.max_slope_deg(r_max)                                         # report it in stats
```

- Other helpers:
  - `band_noise(n, spacing, wl_min, wl_max, seed)`;
  - `lowpass`, `smoothstep`/`smootherstep`;
  - `ring_positions(radius, spacing, seed)`;
  - `scatter(n, r_min, r_max, min_dist, seed, avoid=[(x, y, clearance)], accept=f(x, y))`;
  - `surface_normal(gh, x, y)`;
  - `mask_sampler(mask, half)` (nearest; use it for `surface_at`);
  - `mask_field(mask, half)` (vectorised bilinear, for patches).
- Spawn on an exact `z = 0` (`clearing_weight` multiplies the core by 0 there). Keep the backdrop at `r0 >= bounds + 6` so the ring area stays gentle.
- `ridged=0.6, power=1.8` gives sharp mountain ridges; `wl=(6, 25)` with a low `amp` gives dunes. Sea, crater rims and mesas are plain mesh decor beyond about 40 m.
- Large decor on slopes (outcrops, mesas, buttes): seat it with `_coast_common.seat_on_ground(mesh, gh, sink, fade, v_tile=)`. The base follows the terrain under the whole footprint (no floating edges), the top keeps its shape, and with `v_tile` horizontal strata stay horizontal. Skip spots whose `footprint_relief` is large.
- Micro-roughness goes in normal maps, never in the hfield (it must stay ≤ 12 mm).

## 4. Textures, sky and look (`textures.py`)

Every 2D generator tiles seamlessly on the unit torus. Check a texture with `tile2x2()`.

- Palettes: `PALETTES[biome][key]` holds dark→light colour stops for each biome. The biomes are `meadow forest alpine beach desert mars lab`, and authors may add keys.
- Generic painterly ground: `paint_ground(n, stops, seed, macro_cells=3, stroke_scale=22, stroke_len=4, fine_scale=90, bands=3, softness=0.45, hue=0.9, warm=, cool=, speckle=, speckle_colors=)` returns `dict(albedo, height, rough)`. Use it for sand, snow, regolith, gravel and so on.
- Ready-made recipes: `grass_ground`, `dirt_ground`, `rock_surface(n, stops, seed, lichen=, strata=)`, `bark(n, stops, seed, moss=)`, `concrete_floor`, `painted_blocks`, `wood_planks`.
- Primitives: `spectral(n, beta, seed, kmin, kmax, aniso, angle)`, `fbm`, `strokes`, `voronoi(n, cells, seed) -> (F1, F2, id)`, `warp`, `blur`, `ramp`, `soft_bands`, `hue_drift`, `normal_map`, `orm_map`.
- Saving: `files = save_material(cache, "sand", lambda: paint_ground(...), normal_strength=2)` writes `{albedo, normal, orm}` PNGs. Then:
  - `pbr_texture_xml("w_sand", files)` creates the textures `w_sand_rgb` (sRGB), `w_sand_n` and `w_sand_orm`;
  - `base.material_xml("w_ground", rgb="w_sand_rgb", normal="w_sand_n", orm="w_sand_orm", roughness=1.0, texrepeat=(48, 48))`.

  On the 240 m hfield, `texrepeat=48` gives a 5 m tile.
- Foliage: `foliage_gradient(stops, variants=8)` returns a UV strip in which u is the colour variant and v runs from dark bottom to bright top (MuJoCo samples v = 0 at image row 0; the function handles that). Use it with `props` meshes. `flower_strip(colors)` and `stripes_strip(colors, bands)` (for traffic cones) work the same way.
- Sky:
  - `save_sky(cache, "sky", lambda: sky_cube(1024, dict(SKY_STYLES["beach"], sun_el=15)))` writes six faces;
  - `sky_texture_xml("sky", files)` creates the skybox, which is also the IBL texture.

  Styles: `meadow forest alpine beach desert mars`. Keys: `zenith mid horizon horizon_warm ground sun_az sun_el sun_rgb glow cloud_lit cloud_mid cloud_shadow cloud_rim cumulus cumulus_scale cirrus puffs seed`. The cumulus are sphere-impostor puffs with cel-shaded light and flat bases, generated in direction space, so there are no seams between cube faces. For indoor worlds use `room_cube()`.
- Colour grading: `grading_flags("anime_day"|"golden_hour"|"misty_forest"|"crisp_alpine"|"hazy_desert"|"dusty_mars"|"indoor", fog_rgb=..., cg_exposure=-0.2, fog_density=0.003)`. Overrides replace the first `_` with a dot.

## 5. Props (`props.py`)

All meshes are `Mesh(v, n, uv, f)`. Write them with `c.file("x.msh", lambda p: P.write_msh(p, mesh))` and reference them with `base.mesh_asset_xml("w_x", path)`.

- Nature:
  - `rock(seed, size=(sx, sy, sz), subdiv=3)`: origin at the base;
  - `broadleaf_tree(seed, height, variant) -> (trunk, canopy, r0)`;
  - `pine(seed, height, tiers, variant, radius) -> (trunk, foliage, r)`;
  - `bush`, `grass_tuft(seed, blades, height, spread, width, variant, curl)`, `flower(seed, color, colors)`;
  - `log(length, radius)`, `lowpoly_tree(seed, height, "broadleaf"|"pine", variant)`;
  - `hill_ring(radius, height, seed)`: a horizon band beyond the hfield.
- Man-made: `box_mesh(hx, hy, hz, uv_scale)` (UVs in metres), `cylinder_mesh`, `cone_mesh`.
- Placement:
  - `transform(mesh, R, t, scale)`, `rot_z/rot_x/rot_y`, `align_z_to(normal)`;
  - `merge([...])`;
  - `scatter_batch(points, make_instance(i, rng), gh, chunk=12, normal_fn=)` returns merged meshes per 12 m chunk.
- Patches: `drape_patch(gh, mask_field, half, step=0.12, lift=0.02, uv_tile=2.5)` makes an opaque ground patch (path, wet sand, moss) whose outline snaps to `mask = 0.5`. Hide the edge with tufts. Note that **alpha/`rgba` texture layers did not render in Filament here** (the patch came out white), so use opaque patches.
- **Batch decor.** Merge thousands of tufts into about 10 chunk meshes; each geom is a draw call. Meadow budget: 440 geoms, about 1.6 M decor vertices, about 21 ms per offscreen 1920x1080 frame in the QA script (readback included, not an app fps figure), headless RTF about 25x.

## 6. Cache (`cache.py`)

```python
c = WorldCache(INFO.id, VERSION, seed, module=__name__)
p = c.file("name.png", lambda tmp_path: ...)   # generated once, atomic write
a = c.array("heights", lambda: ndarray)        # .npy
d = c.json("layout", lambda: dict)
```

- When running from source, the key includes the source hash of your module and of the shared generators, so edits regenerate automatically. Frozen builds use the explicit `VERSION`s.
- The first build must take less than 20 s. A cached build plus compile must take less than 1.5 s; this is tested.
- Generate expensive things (scatter, meshes) inside the makers, not on every build.

## 7. Filament look tips (measured on the RTX 4050, OpenGL backend)

- Any light with `intensity > 0` makes every light photometric. Use `base.lights_xml(sun_dir=sun_direction(az, el), sun_intensity=..., ibl_intensity=...)`.
- Settings that work:

  | Setting | Value |
  |---|---|
  | Outdoor sun | 100-120 k, warm `sun_rgb (1, 0.95, 0.86)` |
  | IBL from the painted sky | 22-30 k |
  | Indoor | IBL 15-25 k from `room_cube` plus a soft directional of about 40-60 k (`bulbradius` 0.2) |
  | Tone mapping | `filmic` |
  | Vibrance | 1.15-1.25 (higher looks neon) |
  | Bloom | about 0.1 |
  | Vignette | midpoint about 0.6 |
  | Fog | `fog.distance` 20-30, `density` 0.002-0.004, `height_falloff` 0.03-0.05, colour equal to the sky horizon |
  | Fog cut-off | `fog.cut_off_distance` 450 (already in the presets) |
  | Visual | `zfar` 600, `znear` 0.02 |

- **Without `fog.cut_off_distance`, fog also covers the skybox.** The painted sky then turns flat white-grey. The cut-off sits beyond the horizon hills (about 210 m) and keeps the sky crisp.
- PBR materials need `roughness` ≥ 0 (or texture layers). Otherwise Filament uses the Phong fallback.
- Generate independent textures concurrently with `c.parallel(lambda: save_material(...), lambda: save_sky(...))`. FFTs release the GIL, and this halved the Meadow's first build from 24.6 s to 11.7 s.
- Very saturated greens look neon after vibrance. Keep the albedo stops moderate and add hue drift instead.

## 8. QA and tests for one world

```bat
.venv\Scripts\python.exe scripts\render_worlds.py --world forest --qa            &REM hero + thumb + chase/wide/top
.venv\Scripts\python.exe scripts\render_worlds.py --world forest --qa --rebuild  &REM clear its cache first
.venv\Scripts\python.exe -m pytest tests\test_worlds.py -k forest -m "not slow"
.venv\Scripts\python.exe -m pytest tests\test_worlds.py -k forest -m slow        &REM 90 s AUTO run
```

- Outputs:
  - `results/worlds/<id>.png` (the hero shot);
  - `hexapod_twin/app/assets/thumbs/<id>.jpg`;
  - `results/worlds/qa/<id>_{chase,wide,top}.png` and `<id>_stats.json`.
- Look at all three QA images every time. Check for: a robot that is clearly visible, nothing pure black or blown out, no seams or z-fighting, no floating props, a sky that is visible in the hero shot, and a sensible scale (the robot is about 0.55 m across; grass near the robot is about 0.1 m tall).
