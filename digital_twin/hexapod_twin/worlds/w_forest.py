"""Pine & Oak Forest: a mossy, sun-dappled mixed forest (simulated test world).

Walkable core: gently rolling leaf-litter ground (+-0.3 m, <= 8 deg) with a flat spawn
clearing, moss carpets and a worn forest trail. IR obstacles: dense oak and pine trunks,
fallen logs and mossy boulders. A ring of old trunks joined by deadfall logs and boulders
keeps the autonomous robot inside. Backdrop: a deep forest of full trees, then low-poly
silhouettes on rising hills, light height mist, dappled warm sun through the canopy.
"""
from __future__ import annotations

import math

import numpy as np

from . import _nature_props as NP
from . import _nature_tex as NT
from . import props as P
from . import terrain as TR
from . import textures as T
from .base import (WorldInfo, WorldSpec, custom_xml, decor_geom, lights_xml, material_xml, mesh_asset_xml,
                   obstacle_geom, sun_direction, texture_xml)
from .cache import WorldCache

VERSION = "2"
INFO = WorldInfo(
    id="forest", title="Pine & Oak Forest",
    tagline="Mossy trunks, ferns and dappled light under the canopy",
    description=("A mixed oak and pine forest with gently rolling leaf-litter ground (up to +-0.3 m, slopes "
                 "<= 8 deg), moss carpets and a forest trail. Dense trunks, fallen logs and mossy boulders are "
                 "the IR obstacles; light mist and dappled sun under the canopy. Simulated test environment."),
    order=30, accent_rgb=(0.36, 0.58, 0.30))

BOUNDS = 11.0
SPAWN = (0.0, 0.0, math.pi)
RING_R = 11.9
PAL = NT.FOREST
SKY = dict(T.SKY_STYLES["forest"])
SKY.update(sun_az=150.0, sun_el=50.0, glow=0.45, horizon=T._hex("d3e3df"), horizon_warm=T._hex("efe6c8"),
           ground=T._hex("3f5a40"), cumulus=8, cumulus_scale=1.0, puffs=0.35, seed=5)
SUN_AZ, SUN_EL = SKY["sun_az"], SKY["sun_el"]
MASK_HALF = 26.0
MASK_N = 1024
FOG = (0.80, 0.86, 0.78)
_EXTRA = {"nature_tex": NT.VERSION, "nature_props": NP.VERSION}


# ---------------------------------------------------------------------------
# terrain + layout
# ---------------------------------------------------------------------------
def _terrain(seed: int) -> TR.Heightfield:
    hf = TR.Heightfield(120.0, 1025)
    core = TR.rolling_core(hf, amp=0.27, wl=(4.0, 12.0), seed=seed + 3, extent=17.0, mounds=12, banks=3)
    core = core * TR.clearing_weight(hf.R, 1.6, 4.0)
    core = TR.limit_slope(hf, core, max_deg=7.5, r_max=BOUNDS + 2.0)
    far = TR.backdrop_hills(hf, r0=BOUNDS + 8.0, r1=100.0, amp=15.0, seed=seed + 3, wl=(20.0, 80.0), power=1.4,
                            base_rise=0.5)
    hf.h = core + far
    return hf


def _layout(seed: int) -> dict:
    """Obstacles (inside bounds + boundary ring). Gaps >= ~1.2 m, nothing within 2.6 m of spawn."""
    rng = np.random.default_rng(seed + 77)
    guides = [list(g) for g in TR.guide_points(SPAWN)]   # boulders on the AUTO heading (IR within ~40 s)
    gav = TR.guide_avoid(guides)
    trees = []
    for k, (x, y) in enumerate(TR.scatter(24, 2.9, 10.2, 2.35, seed=seed + 1, avoid=[(0, 0, 2.9)] + gav)):
        pine = rng.random() < 0.4
        h = rng.uniform(11.0, 15.5) if pine else rng.uniform(8.0, 11.5)
        trees.append([float(x), float(y), float(h), int(pine)])
    av = [(x, y, 2.1) for x, y, _, _ in trees] + [(0, 0, 3.0)] + gav
    rocks = guides + [[float(x), float(y), float(rng.uniform(0.5, 0.85))]
                      for x, y in TR.scatter(6, 3.2, 9.6, 2.2, seed=seed + 2, avoid=av)]
    logs = []
    pts = [(x, y, 0.3) for x, y, _, _ in trees] + [(x, y, s * 0.65) for x, y, s in rocks]
    tries = 0
    while len(logs) < 4 and tries < 4000:
        tries += 1
        a = rng.uniform(0, 2 * math.pi)
        r = math.sqrt(rng.uniform(3.6 ** 2, 9.4 ** 2))
        cx, cy = r * math.cos(a), r * math.sin(a)
        L = rng.uniform(1.6, 2.4)
        yaw = rng.uniform(0, math.pi)
        rad = rng.uniform(0.15, 0.2)
        ends = [(cx + math.cos(yaw) * L / 2 * t, cy + math.sin(yaw) * L / 2 * t) for t in np.linspace(-1, 1, 7)]
        ok = all(math.hypot(px, py) > 3.0 and math.hypot(px, py) < 9.9 for px, py in ends)
        for px, py in ends:
            for ox, oy, orr in pts:
                if math.hypot(px - ox, py - oy) < orr + rad + 1.25:
                    ok = False
        for l in logs:
            if math.hypot(cx - l[0], cy - l[1]) < (L + l[3]) / 2 + 1.3:
                ok = False
        if ok:
            logs.append([cx, cy, yaw, L, rad])
    # boundary ring: old trunks joined by deadfall logs or boulders
    ring = []
    rp = TR.ring_positions(RING_R, 2.3, seed=seed + 70, jitter=0.12, phase=0.2)
    for k, (x, y, a) in enumerate(rp):
        pine = _proto_is_pine(k)
        ring.append([float(x), float(y), float(rng.uniform(12, 16) if pine else rng.uniform(9, 12.5)), int(pine),
                     "log" if rng.random() < 0.68 else "rock"])
    return {"trees": trees, "rocks": rocks, "logs": logs, "ring": ring}


def _masks(seed: int, lay: dict) -> np.ndarray:
    """(2, N, N) masks over [-MASK_HALF, MASK_HALF]^2 (row 0 = -y): [0] trail (dirt), [1] moss."""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed + 500)
    xs = np.linspace(-MASK_HALF, MASK_HALF, MASK_N, dtype=np.float32)
    X, Y = np.meshgrid(xs, xs)
    px_m = 2 * MASK_HALF / (MASK_N - 1)

    def dist_to(points):
        g = np.ones(X.shape, bool)
        for x0, y0 in points:
            j, i = int(round((x0 + MASK_HALF) / px_m)), int(round((y0 + MASK_HALF) / px_m))
            if 0 <= i < MASK_N and 0 <= j < MASK_N:
                g[i, j] = False
        return ndi.distance_transform_edt(g).astype(np.float32) * px_m

    # winding trail through the clearing (avoid obstacles: it bends around them naturally)
    t = np.linspace(0, 1, 1200)
    p0, p1 = np.array([-24.0, 7.5]), np.array([24.0, 1.0])
    nrm = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / np.linalg.norm(p1 - p0)
    w = 2.4 * np.sin(t * 6.0 + 0.7) + 0.9 * np.sin(t * 13.0 + 2.0)
    w *= np.clip(np.abs(t - 0.5) * 6, 0, 1) * 0.6 + 0.4           # straighter through the clearing
    cl = p0[None] + (p1 - p0)[None] * t[:, None] + nrm[None] * w[:, None]
    d = dist_to(cl) - 0.48
    edge = T.spectral(MASK_N, 2.0, seed + 501, 8, 120) * 0.10
    trail = np.clip(0.5 - (d + edge) / 0.3, 0, 1)
    # moss carpets: noise patches, extra around boulders, logs and tree roots
    mn = T.norm01(T.fbm(MASK_N, 5, 5, seed=seed + 502))
    moss = np.clip((mn - 0.60) / 0.08, 0, 1)
    pts = [(x, y, 1.1 + 0.4 * rng.random()) for x, y, _, _ in lay["trees"]]
    pts += [(x, y, s * 1.6) for x, y, s in lay["rocks"]]
    for cx, cy, yaw, L, r in lay["logs"]:
        for tt in np.linspace(-0.5, 0.5, 4):
            pts.append((cx + math.cos(yaw) * L * tt, cy + math.sin(yaw) * L * tt, 0.75))
    near = np.zeros_like(X)
    wob = T.spectral(MASK_N, 2.2, seed + 503, 10, 160) * 0.35
    for x0, y0, rr in pts:                       # windowed stamps (each covers ~rr + wobble)
        j0, j1 = [int(np.clip((v + MASK_HALF) / px_m, 0, MASK_N)) for v in (x0 - rr - 1.0, x0 + rr + 1.0)]
        i0, i1 = [int(np.clip((v + MASK_HALF) / px_m, 0, MASK_N)) for v in (y0 - rr - 1.0, y0 + rr + 1.0)]
        sl = (slice(i0, i1), slice(j0, j1))
        near[sl] = np.maximum(near[sl], np.clip(1.0 - (np.hypot(X[sl] - x0, Y[sl] - y0) + wob[sl]) / rr, 0, 1) * 1.6)
    moss = np.clip(np.maximum(moss, near), 0, 1)
    moss *= np.clip((np.hypot(X, Y) - 1.7) / 0.6, 0, 1)            # keep the spawn clearing bare
    moss = np.minimum(moss, 1 - np.clip(trail * 1.6, 0, 1))         # moss and trail never overlap
    return np.stack([trail, moss]).astype(np.float32)


# ---------------------------------------------------------------------------
def _uv_shift(m: P.Mesh, k: int, variants: int = 8) -> P.Mesh:
    out = m.copy()
    out.uv[:, 0] = (out.uv[:, 0] + k / variants) % 1.0
    return out


def build(cfg, seed: int = 0) -> WorldSpec:
    c = WorldCache(INFO.id, VERSION, seed, module=__name__, extra=_EXTRA)
    # ---- terrain + layout ----
    hf = TR.Heightfield(120.0, 1025)
    hf.h = c.array("heights", lambda: _terrain(seed).h).astype(np.float64)
    gh = hf.sampler()
    hf_file = c.file("terrain.hf", hf.write)
    lay = c.json("layout", lambda: _layout(seed))
    masks = c.array("masks", lambda: _masks(seed, lay))
    trail_at = TR.mask_sampler(masks[0], MASK_HALF)
    moss_at = TR.mask_sampler(masks[1], MASK_HALF)
    trail_field = TR.mask_field(masks[0], MASK_HALF)
    moss_field = TR.mask_field(masks[1], MASK_HALF)
    nrm = lambda x, y: TR.surface_normal(gh, x, y, 0.25)
    trees, rocks, logs, ring = lay["trees"], lay["rocks"], lay["logs"], lay["ring"]
    stats = c.json("stats", lambda: {
        "max_slope_bounds_deg": hf.max_slope_deg(BOUNDS),
        "max_slope_ring_deg": hf.max_slope_deg(RING_R + 1.0),
        "clearing_max_abs_mm": float(np.abs(hf.h[hf.R <= 1.6]).max() * 1000),
        "core_relief_m": float(hf.h[hf.R <= BOUNDS].max() - hf.h[hf.R <= BOUNDS].min()),
    })

    # ---- textures ----
    litter, moss_m, dirt, rock_m, bark_m, pbark_m, sky = c.parallel(
        lambda: T.save_material(c, "litter", lambda: NT.leaf_litter(2048, PAL, seed), normal_strength=2.2),
        lambda: T.save_material(c, "moss", lambda: NT.moss_ground(1024, PAL["moss"], seed + 1), normal_strength=2.0),
        lambda: T.save_material(c, "dirt", lambda: NT.forest_dirt(1024, PAL, seed + 2), normal_strength=2.2),
        lambda: T.save_material(c, "rock", lambda: NT.mossy_rock(1024, PAL["rock"], PAL["moss"], seed + 3, 0.22),
                                normal_strength=3.0),
        lambda: T.save_material(c, "bark", lambda: NT.furrowed_bark(512, PAL["bark"], seed + 4, moss=PAL["moss"]),
                                normal_strength=3.0),
        lambda: T.save_material(c, "pbark", lambda: NT.furrowed_bark(512, PAL["pbark"], seed + 5), normal_strength=3.0),
        lambda: T.save_sky(c, "sky", lambda: T.sky_cube(1024, SKY)))
    strips = {
        "leaf": lambda: T.foliage_gradient(PAL["leaf"], 8, seed=seed + 7),
        "leafw": lambda: T.foliage_gradient(PAL["leaf_warm"], 8, seed=seed + 8, warm=(0.12, 0.05, -0.06)),
        "pine": lambda: T.foliage_gradient(PAL["pine"], 8, seed=seed + 9),
        "fern": lambda: NT.fern_strip(PAL["fern"], 8, seed=seed + 10),
        "bush": lambda: T.foliage_gradient(PAL["bush"], 8, seed=seed + 11),
        "blade": lambda: T.foliage_gradient(PAL["blade"], 8, seed=seed + 12, bands=4, softness=0.6, noise=0.1),
        "flower": lambda: P.flower_strip(PAL["flowers"]),
        "mush": lambda: NT.mushroom_strip(PAL),
        "far": lambda: T.foliage_gradient(PAL["far_tree"], 8, seed=seed + 13, noise=0.08),
        "hill": lambda: T.foliage_gradient(PAL["far_hill"][::-1] + [PAL["far_hill"][0]], 1, width=64, height=128,
                                           seed=seed + 14, noise=0.05),
    }
    strip_png = {k: c.file(f"{k}_strip.png", lambda p, fn=fn: T.save_png(p, fn())) for k, fn in strips.items()}

    # ---- meshes ----
    def _mesh_set(name, make):
        """Cache a list of meshes (or (key, mesh) pairs) as name_k.msh -> [(key, path)]."""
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

    rng_r = np.random.default_rng(seed + 39)

    def _tree(kind_pine, sd, h, variant, warm=False, subdiv=2):
        """-> (wood, crown, r0, crown_material_key); subdiv 1 = light background version"""
        if kind_pine:
            tr, fo, r = NP.forest_pine(sd, h, variant=variant, radius=h * rng_r.uniform(0.11, 0.135),
                                       segments=24 if subdiv > 1 else 16)
            return tr, fo, r, "pine"
        wd, cp, r = NP.forest_oak(sd, h, variant=variant, subdiv=subdiv, r0=0.11 + 0.019 * h)
        return wd, cp, r, ("leafw" if warm else "leaf")

    def _trees():
        """Obstacle trees (inside + ring) and the deep background forest, merged per material."""
        rng = np.random.default_rng(seed + 40)
        groups = {}
        # prototypes (built once, instanced with rotation/scale/colour shift): detailed ones for the
        # boundary ring, light ones (subdiv 1 crowns) for the deep background
        protos = [_tree(_proto_is_pine(k), seed * 50 + 900 + k, 13.0 if _proto_is_pine(k) else 10.0, k % 8,
                        warm=(k % 7 == 6), subdiv=2) for k in range(14)]
        bg_protos = [_tree(_proto_is_pine(k), seed * 50 + 950 + k, 13.0 if _proto_is_pine(k) else 10.0, k % 8,
                           warm=(k % 7 == 6), subdiv=1) for k in range(14)]

        def add(x, y, z, yaw, s, wd, cp, key):
            R = P.rot_z(yaw)
            r = math.hypot(x, y)
            sector = "n" if r < RING_R + 1.0 else str(int(((math.atan2(y, x) + math.pi) / (2 * math.pi)) * 6) % 6)
            groups.setdefault(("pbark" if key == "pine" else "bark", sector), []).append(P.transform(wd, R, (x, y, z), s))
            groups.setdefault((key, sector), []).append(
                P.transform(_uv_shift(cp, int(rng.integers(0, 8))), R, (x, y, z), s))

        for k, (x, y, h, pine) in enumerate(trees):
            wd, cp, r, key = _tree(pine, seed * 10 + k, h, k % 8, warm=(k % 5 == 2))
            add(x, y, gh(x, y) - 0.05, rng.uniform(0, 6.28), 1.0, wd, cp, key)
        for k, (x, y, h, pine, _) in enumerate(ring):
            pr = protos[k % len(protos)]
            href = 13.0 if pr[3] == "pine" else 10.0
            add(x, y, gh(x, y) - 0.05, rng.uniform(0, 6.28), h / href, pr[0], pr[1], pr[3])
        avoid = [(x, y, 1.5) for x, y, *_ in ring]
        for k, (x, y) in enumerate(TR.scatter(250, RING_R + 1.4, 46.0, 3.3, seed=seed + 41, avoid=avoid,
                                              max_tries=60000)):
            pr = bg_protos[int(rng.integers(0, len(bg_protos)))]
            s = rng.uniform(0.8, 1.35)
            add(x, y, gh(x, y) - 0.1, rng.uniform(0, 6.28), s, pr[0], pr[1], pr[3])
        # young trees fill the gaps between the big trunks at eye level
        av2 = avoid + [(x, y, 1.0) for x, y in TR.scatter(250, RING_R + 1.4, 46.0, 3.3, seed=seed + 41,
                                                           avoid=avoid, max_tries=60000)]
        for k, (x, y) in enumerate(TR.scatter(50, RING_R + 1.2, 30.0, 2.2, seed=seed + 42, avoid=av2,
                                              max_tries=30000)):
            pr = bg_protos[(k * 5) % len(bg_protos)]
            s = rng.uniform(0.25, 0.42)
            add(x, y, gh(x, y) - 0.05, rng.uniform(0, 6.28), s, pr[0], pr[1], pr[3])
        return [(f"{key}|{sec}", P.merge(v)) for (key, sec), v in sorted(groups.items())]

    def _far():
        """Low-poly silhouettes: dense 44-75 m (seen between the trunks), sparser to 112 m; 4 sector chunks."""
        rng = np.random.default_rng(seed + 50)
        lp = [[], [], [], []]
        pts = (TR.scatter(1500, 44.0, 75.0, 2.6, seed=seed + 51, max_tries=120000)
               + TR.scatter(900, 75.0, 112.0, 3.6, seed=seed + 52, max_tries=80000))
        protos = [P.lowpoly_tree(seed * 7 + k, 12.0, "pine" if k % 9 < 4 else "broadleaf", variant=k % 8)
                  for k in range(18)]
        for k, (x, y) in enumerate(pts):
            m = _uv_shift(protos[int(rng.integers(0, len(protos)))], int(rng.integers(0, 8)))
            sec = int(((math.atan2(y, x) + math.pi) / (2 * math.pi)) * 4) % 4
            lp[sec].append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y) - 0.3),
                                       rng.uniform(0.75, 1.35)))
        return [P.merge(v) for v in lp if v]

    def _under():
        """Ferns, bushes, grass, flowers, mushrooms, sticks -> merged per material chunk."""
        rng = np.random.default_rng(seed + 60)
        obst = ([(x, y, 0.45) for x, y, *_ in trees] + [(x, y, s * 0.75) for x, y, s in rocks]
                + [(x, y, 0.5) for x, y, *_ in ring])
        log_pts = []
        for cx, cy, yaw, L, r in logs:
            for tt in np.linspace(-0.5, 0.5, 5):
                log_pts.append((cx + math.cos(yaw) * L * tt, cy + math.sin(yaw) * L * tt, r + 0.25))
        avoid_all = obst + log_pts + [(0, 0, 2.0)]
        fern_small = [NP.fern(seed * 70 + k, fronds=6 + k % 3, length=0.22 + 0.03 * (k % 3), variant=k % 8,
                              pinnae=7) for k in range(8)]
        fern_big = [NP.fern(seed * 80 + k, fronds=7 + k % 3, length=0.55 + 0.1 * (k % 3), variant=k % 8, droop=0.6,
                            pinnae=7) for k in range(8)]
        # ferns cluster near trunks and outside the ring
        f_in = TR.scatter(260, 2.2, BOUNDS, 0.55, seed=seed + 61, avoid=avoid_all, max_tries=40000,
                          accept=lambda x, y: trail_at(x, y) < 0.3)
        f_out = TR.scatter(400, RING_R - 0.6, 24.0, 0.85, seed=seed + 62, avoid=obst, max_tries=60000)
        ferns = P.scatter_batch(f_in + f_out, lambda i, r: fern_small[i % 8] if i < len(f_in) else fern_big[i % 8],
                                gh, chunk=12.0, seed=seed + 63, normal_fn=nrm, scale_range=(0.75, 1.3))
        bushes_p = []
        for k in range(6):                                   # light (subdiv 1) bushes: all beyond the ring
            bm = P.canopy(seed * 90 + k, 0.35 + 0.05 * (k % 4), clusters=6, height=(0.35 + 0.05 * (k % 4)) * 1.2,
                          variant=k % 8, subdiv=1, puff=0.5)
            bm.v[:, 2] -= bm.v[:, 2].min() + 0.05
            bushes_p.append(bm)
        b_pts = TR.scatter(140, RING_R - 1.0, 34.0, 1.6, seed=seed + 64, avoid=obst, max_tries=30000)
        bushes = P.scatter_batch(b_pts, lambda i, r: bushes_p[i % 6], gh, chunk=16.0, seed=seed + 66,
                                 normal_fn=nrm, scale_range=(0.8, 1.6))
        tufts = [P.grass_tuft(seed * 100 + k, blades=9, height=0.10 + 0.015 * (k % 4), spread=0.06, width=0.007,
                              variant=k % 8, curl=0.8) for k in range(10)]
        g_pts = TR.scatter(2000, 1.4, 20.0, 0.22, seed=seed + 67, avoid=avoid_all, max_tries=60000,
                           accept=lambda x, y: trail_at(x, y) < 0.25 or 0.25 < trail_at(x, y) < 0.5)
        grass = P.scatter_batch(g_pts, lambda i, r: tufts[i % 10], gh, chunk=12.0, seed=seed + 68, normal_fn=nrm,
                                scale_range=(0.7, 1.3))
        fl = [P.flower(seed * 40 + k, color=k % len(PAL["flowers"]), colors=len(PAL["flowers"]), height=0.08,
                       petals=5, petal_len=0.014) for k in range(9)]
        fl_pts = []
        for cx, cy in TR.scatter(22, 2.5, 20.0, 2.5, seed=seed + 69):
            for _ in range(int(rng.integers(5, 14))):
                x, y = cx + rng.normal(0, 0.5), cy + rng.normal(0, 0.5)
                if trail_at(x, y) < 0.2 and math.hypot(x, y) > 1.8:
                    fl_pts.append((x, y))
        flowers = P.scatter_batch(fl_pts, lambda i, r: fl[i % 9], gh, chunk=12.0, seed=seed + 70, normal_fn=nrm,
                                  scale_range=(0.8, 1.2))
        # mushrooms: little groups at tree roots and along logs
        mush_p = [NP.mushroom(seed * 30 + k, height=0.05 + 0.012 * (k % 4), cap_r=0.025 + 0.006 * (k % 3),
                              kind=0 if k % 3 else 1) for k in range(8)]
        m_pts = []
        anchors = [(x, y, 0.45) for x, y, *_ in trees] + [(x, y, r + 0.18) for x, y, r in log_pts[::2]]
        for ax, ay, rr in anchors:
            if rng.random() < 0.55:
                a = rng.uniform(0, 6.28)
                for _ in range(int(rng.integers(2, 6))):
                    aa = a + rng.normal(0, 0.35)
                    d = rr + abs(rng.normal(0, 0.08))
                    m_pts.append((ax + d * math.cos(aa), ay + d * math.sin(aa)))
        mush = P.scatter_batch(m_pts, lambda i, r: mush_p[i % 8], gh, chunk=24.0, seed=seed + 71, normal_fn=nrm,
                               scale_range=(0.8, 1.4))
        # fallen branches
        sticks = []
        for k, (x, y) in enumerate(TR.scatter(45, 2.0, 24.0, 1.5, seed=seed + 72, avoid=avoid_all)):
            st = NP.branch_stick(seed * 20 + k, rng.uniform(0.5, 1.1), rng.uniform(0.015, 0.03))
            sticks.append(P.transform(st, P.align_z_to(nrm(x, y)) @ P.rot_z(rng.uniform(0, 6.28)),
                                      (x, y, gh(x, y) - 0.008)))
        return {"fern": ferns, "bush": bushes, "grass": grass, "flower": flowers, "mush": mush,
                "stick": [((0, 0), P.merge(sticks))]}

    def _rocks_and_logs():
        """Obstacle meshes (boulders, logs) + their moss caps and the decor pebbles."""
        rng = np.random.default_rng(seed + 80)
        out = {"boulder": [], "log": [], "mosscap": [], "pebble": []}
        cols = {"rock": [], "log": []}
        logs_ring = []
        all_rocks = [(x, y, s, 0) for x, y, s in rocks]
        n = len(ring)
        for k in range(n):
            x0, y0, *_, kind = ring[k]
            x1, y1, *_ = ring[(k + 1) % n]
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            seg = math.hypot(x1 - x0, y1 - y0)
            yaw = math.atan2(y1 - y0, x1 - x0)
            if kind == "rock":
                all_rocks.append((mx, my, (seg - 0.75) / 1.3, yaw))
            else:
                rad = float(rng.uniform(0.17, 0.24))
                logs_ring.append([mx, my, yaw, seg - 0.3, rad])
        for k, (x, y, s, yaw) in enumerate(all_rocks):
            m = P.rock(seed * 200 + k, (s * 1.3, s, s * 0.85), subdiv=3)
            z = gh(x, y) - s * 0.10
            R = P.align_z_to(nrm(x, y) * np.array([0.5, 0.5, 1.0])) @ P.rot_z(yaw + rng.uniform(-0.3, 0.3))
            mw = P.transform(m, R, (x, y, z))
            out["boulder"].append(mw)
            out["mosscap"].append(NP.moss_cap(mw, 0.022 + 0.01 * s, nz_min=0.45, seed=k, uv_scale=0.6))
            cols["rock"].append([x, y, s])
        for k, (cx, cy, yaw, L, rad) in enumerate(logs + logs_ring):
            mw, col, pitch = NP.placed_log(seed * 300 + k, gh, cx, cy, yaw, L, rad)
            out["log"].append(mw)
            out["mosscap"].append(NP.moss_cap(mw, 0.015, nz_min=0.55, seed=100 + k, uv_scale=0.6, patchy=0.35))
            cols["log"].append(list(col) + [rad])
        for k, (x, y) in enumerate(TR.scatter(70, 2.0, 30.0, 1.0, seed=seed + 81,
                                              avoid=[(a, b, 1.0) for a, b, *_ in all_rocks])):
            s = rng.uniform(0.08, 0.22) if math.hypot(x, y) < BOUNDS else rng.uniform(0.2, 0.8)
            m = P.rock(seed * 90 + k, (s, s * 0.8, s * 0.55), subdiv=2)
            out["pebble"].append(P.transform(m, P.rot_z(rng.uniform(0, 6.28)), (x, y, gh(x, y) - s * 0.12)))
        return out, cols

    def _obstacle_bundle():
        out, cols = _rocks_and_logs()
        # obstacle meshes stay separate (one geom each, convex-hull collision for boulders)
        meshes = {f"boulder_{k}": m for k, m in enumerate(out["boulder"])}
        meshes.update({f"log_{k}": m for k, m in enumerate(out["log"])})
        meshes["mosscap_all"] = P.merge(out["mosscap"])
        meshes["pebbles_all"] = P.merge(out["pebble"])
        names = {}
        for nm, m in meshes.items():
            names[nm] = nm + ".msh"
            c.file(nm + ".msh", lambda p, m=m: P.write_msh(p, m))
        return {"files": names, "cols": cols}
    obs = c.json("obstacles", _obstacle_bundle)
    if any(c._lookup(p) is None for p in obs["files"].values()):
        obs = _obstacle_bundle()
    obs_files = {k: c.path(v) for k, v in obs["files"].items()}

    tree_files = _mesh_set("trees", _trees)
    far_files = _mesh_set("far", _far)
    hill_files = _mesh_set("hills", lambda: [P.hill_ring(116.0, 30.0, seed + 80, segments=128, rows=6, depth=60.0),
                                             P.hill_ring(150.0, 50.0, seed + 81, segments=96, rows=5, depth=60.0)])

    _uf = {}

    def _under_flat():
        if "v" not in _uf:
            u = _under()
            _uf["v"] = [(key, m) for key in ("fern", "bush", "grass", "flower", "mush", "stick") for _, m in u[key]]
        return _uf["v"]
    under_files = _mesh_set("under", _under_flat)
    decal_trail = c.file("decal_trail.msh", lambda p: P.write_msh(p, P.drape_patch(
        gh, trail_field, MASK_HALF - 0.5, step=0.12, lift=0.02, uv_tile=2.5)))
    decal_moss = c.file("decal_moss.msh", lambda p: P.write_msh(p, P.drape_patch(
        gh, moss_field, MASK_HALF - 0.5, step=0.12, lift=0.024, uv_tile=2.0)))

    # ---- assets ----
    A = [T.sky_texture_xml("sky", sky)]
    for nm, files in (("litter", litter), ("moss", moss_m), ("dirt", dirt), ("rock", rock_m), ("bark", bark_m),
                      ("pbark", pbark_m)):
        A.append(T.pbr_texture_xml(f"w_{nm}", files))
    for k, p in strip_png.items():
        A.append(texture_xml(f"w_{k}_rgb", p, colorspace="sRGB"))
    A.append(hf.asset_xml("w_terrain", hf_file, base=2.0))
    A.append(material_xml("w_ground", rgb="w_litter_rgb", normal="w_litter_n", orm="w_litter_orm", roughness=1.0,
                          texrepeat=(48, 48)))
    A.append(material_xml("w_moss", rgb="w_moss_rgb", normal="w_moss_n", orm="w_moss_orm", roughness=1.0))
    A.append(material_xml("w_dirt", rgb="w_dirt_rgb", normal="w_dirt_n", orm="w_dirt_orm", roughness=1.0))
    A.append(material_xml("w_rock", rgb="w_rock_rgb", normal="w_rock_n", orm="w_rock_orm", roughness=1.0))
    A.append(material_xml("w_bark", rgb="w_bark_rgb", normal="w_bark_n", orm="w_bark_orm", roughness=1.0))
    A.append(material_xml("w_pbark", rgb="w_pbark_rgb", normal="w_pbark_n", orm="w_pbark_orm", roughness=1.0))
    for k, rough in (("leaf", 0.75), ("leafw", 0.75), ("pine", 0.8), ("fern", 0.7), ("bush", 0.75), ("blade", 0.7),
                     ("flower", 0.6), ("mush", 0.45), ("far", 1.0), ("hill", 1.0)):
        A.append(material_xml(f"w_{k}", rgb=f"w_{k}_rgb", roughness=rough))
    for nm, files in (("trees", tree_files), ("far", far_files), ("hills", hill_files), ("under", under_files)):
        for k, (_, p) in enumerate(files):
            A.append(mesh_asset_xml(f"w_{nm}_{k}", p))
    for nm, p in obs_files.items():
        A.append(mesh_asset_xml(f"w_{nm}", p))
    A.append(mesh_asset_xml("w_decal_trail", decal_trail))
    A.append(mesh_asset_xml("w_decal_moss", decal_moss))

    # ---- worldbody ----
    sd = sun_direction(SUN_AZ, SUN_EL)
    W = [lights_xml(sun_dir=sd, sun_intensity=125000.0, sun_rgb=(1.0, 0.91, 0.76), ibl_texture="sky",
                    ibl_intensity=36000.0, bulbradius=0.05)]
    W.append(hf.geom_xml("floor", "w_terrain", "w_ground", cfg))
    W.append(decor_geom("decal_trail", mesh="w_decal_trail", material="w_dirt", extra='castshadow="false"'))
    W.append(decor_geom("decal_moss", mesh="w_decal_moss", material="w_moss", extra='castshadow="false"'))
    for k, (key, _) in enumerate(tree_files):
        mat, sec = key.split("|")
        W.append(decor_geom(f"decor_trees_{k}", mesh=f"w_trees_{k}", material=f"w_{mat}",
                            extra="" if sec == "n" else 'castshadow="false"'))
    for k in range(len(far_files)):
        W.append(decor_geom(f"decor_far_{k}", mesh=f"w_far_{k}", material="w_far"))
    for k in range(len(hill_files)):
        W.append(decor_geom(f"decor_hills_{k}", mesh=f"w_hills_{k}", material="w_hill", extra='castshadow="false"'))
    umat = {"fern": "w_fern", "bush": "w_bush", "grass": "w_blade", "flower": "w_flower", "mush": "w_mush",
            "stick": "w_bark"}
    for k, (key, _) in enumerate(under_files):
        extra = 'castshadow="false"' if key in ("grass", "flower", "mush") else ""
        W.append(decor_geom(f"decor_{key}_{k}", mesh=f"w_under_{k}", material=umat[key], extra=extra))
    W.append(decor_geom("decor_mosscap", mesh="w_mosscap_all", material="w_moss"))
    W.append(decor_geom("decor_pebbles", mesh="w_pebbles_all", material="w_rock"))

    minimap = []
    # tree colliders: short cylinders hidden inside the flared visual trunk
    for k, (x, y, h, pine) in enumerate(trees):
        r0 = (0.06 + 0.012 * h) if pine else (0.11 + 0.019 * h)
        W.append(obstacle_geom(f"obs_tree_{k}", cfg, gtype="cylinder", size=(r0 * 1.02, 0.40),
                               pos=(x, y, gh(x, y) + 0.25), material="w_pbark" if pine else "w_bark"))
        minimap.append(("tree", x, y, round(max(r0 * 2.5, 0.35), 2)))
    for k, (x, y, h, pine, _) in enumerate(ring):
        # ring trees are scaled prototypes: prototype radius * scale
        r0 = (0.06 + 0.012 * 13.0) * h / 13.0 if pine else (0.11 + 0.019 * 10.0) * h / 10.0
        W.append(obstacle_geom(f"obs_ringtree_{k}", cfg, gtype="cylinder", size=(r0 * 1.02, 0.40),
                               pos=(x, y, gh(x, y) + 0.25), material="w_pbark" if pine else "w_bark"))
        minimap.append(("tree", x, y, round(max(r0 * 2.5, 0.35), 2)))
    for k, (x, y, s) in enumerate(obs["cols"]["rock"]):
        W.append(obstacle_geom(f"obs_rock_{k}", cfg, gtype="mesh", mesh=f"w_boulder_{k}", size=None,
                               pos=(0, 0, 0), material="w_rock"))
        minimap.append(("rock", x, y, round(s * 0.65, 2)))
    for k, (x0, y0, z0, x1, y1, z1, rad) in enumerate(obs["cols"]["log"]):
        W.append(obstacle_geom(f"obs_log_{k}", cfg, gtype="capsule", size=(rad * 0.88,), material="w_bark",
                               fromto=(x0, y0, z0, x1, y1, z1)))
        W.append(decor_geom(f"decor_log_{k}", mesh=f"w_log_{k}", material="w_bark"))
        ang = math.atan2(y1 - y0, x1 - x0)
        minimap.append(("wall", (x0 + x1) / 2, (y0 + y1) / 2, math.hypot(x1 - x0, y1 - y0) / 2, rad, ang))

    def surface_at(x: float, y: float) -> str:
        if trail_at(x, y) > 0.5:
            return "dirt"
        if moss_at(x, y) > 0.5:
            return "moss"
        return "leaves"

    def geom_surface(name: str) -> str:
        if name.startswith(("obs_tree", "obs_ringtree", "obs_log")):
            return "wood"
        return "rock"

    flags = T.grading_flags("misty_forest", fog_rgb=FOG, fog_distance=15.0, fog_density=0.0025, fog_height=2.0,
                            fog_height_falloff=0.01, cg_exposure=0.3, cg_vibrance=1.15, vignette_midpoint=0.66)
    st = dict(stats)
    st.update(n_trees=len(trees), n_ring_trees=len(ring), n_rocks=len(obs["cols"]["rock"]),
              n_logs=len(obs["cols"]["log"]))
    return WorldSpec(
        id=INFO.id, title=INFO.title,
        assets_xml="\n    ".join(A), worldbody_xml="\n    ".join(W), custom_xml=custom_xml(flags),
        visual_xml=f'<map znear="0.02" zfar="600" haze="0.3"/><rgba haze="{FOG[0]} {FOG[1]} {FOG[2]} 1"/>'
                   '<quality shadowsize="4096"/>',
        spawn=SPAWN, ground_height=gh, bounds_radius=BOUNDS, minimap=minimap,
        sky_rgb=tuple(SKY["zenith"]), fog_rgb=FOG, clear_rgb=tuple(SKY["horizon"]),
        surface_at=surface_at, geom_surface=geom_surface, ambient="forest", default_surface="leaves",
        ground_rgb=tuple(PAL["moss"][1]),
        hero_camera=dict(distance=1.25, azimuth=155.0, elevation=-4.0, lookat_z=0.22, wide_distance=10.0),
        stats=st,
    )


def _proto_is_pine(k: int) -> bool:
    """Ring tree k uses background prototype k % 14; prototypes 0, 3, 5, 7, 10, 12 are pines."""
    return (k % 14) % 7 in (0, 3, 5)
