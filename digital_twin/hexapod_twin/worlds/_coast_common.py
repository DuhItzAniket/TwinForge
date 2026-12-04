"""Private helpers for the coast-team worlds (Tropical Beach, Dune Desert, Mars Analogue).

Everything here extends the shared framework (``textures``, ``terrain``, ``props``) without
modifying it:

* caching   : :func:`mesh_set` (lists of chunk meshes cached as ``name_k.msh``)
* sky       : :func:`sky_cube_ext` (painted cube map like ``textures.sky_cube`` plus sun-disk
              size, wide glow, halo colour, horizon-haze controls)
* textures  : :func:`ripple_sand`, :func:`wet_sand`, :func:`water_normal`, :func:`palm_bark`,
              :func:`ribbed_skin` (cactus), :func:`strata_rock` (mesas), :func:`palette_strip`
* terrain   : :func:`crater`, :func:`dune_field`
* props     : :func:`palm`, :func:`lowpoly_palm`, :func:`driftwood`, :func:`shell`, :func:`starfish`,
              :func:`saguaro`, :func:`barrel_cactus`, :func:`mesa`, :func:`ventifact`,
              :func:`hill_arc`, :func:`polar_skirt`, :func:`ribbed_tube`

All generated content belongs to SIMULATED test environments.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import props as P
from . import textures as T
from .props import Mesh, make_mesh, merge, transform

H = T._hex


# =============================================================================
# caching
# =============================================================================
from .cache import WorldCache as _WorldCache


class CoastCache(_WorldCache):
    """WorldCache whose key also covers this helper module's source (when running from source),
    so editing a shared coast generator regenerates the beach/desert/mars caches. Frozen builds
    keep the plain version-based key (the bundled cache is matched by versions)."""

    def __init__(self, world_id, version, seed=0, module=None, **kw):
        super().__init__(world_id, version, seed, module=module, **kw)
        from .. import paths
        if not paths.is_frozen():
            import hashlib
            from .cache import _module_source_hash
            h = _module_source_hash(__name__)
            if h:
                self.key = hashlib.sha1((self.key + "|coast:" + h).encode()).hexdigest()[:12]
                self.dir = self.dir.parent / self.key
                self._ro_dirs = self._find_readonly_dirs()


def mesh_set(c, name: str, make: Callable[[], Sequence]) -> List:
    """Cache a list of meshes (or ``(key, mesh)`` tuples) as ``name_k.msh``; returns their paths."""
    lst = c.json(name + "_index", lambda: _write_chunks(c, name, make()))
    if any(c._lookup(p) is None for p in lst):            # partial cache: regenerate the set
        lst = _write_chunks(c, name, make())
    return [c.path(p) for p in lst]


def _write_chunks(c, name, meshes):
    names = []
    for k, m in enumerate(meshes):
        if isinstance(m, tuple):
            m = m[1]
        if m is None or m.nvert < 4:
            continue
        nm = f"{name}_{k}.msh"
        c.file(nm, lambda p, m=m: P.write_msh(p, m))
        names.append(nm)
    return names


# =============================================================================
# painted sky (extended)
# =============================================================================
def sky_cube_ext(face: int = 1024, style: Optional[dict] = None) -> Dict[str, np.ndarray]:
    """Like :func:`textures.sky_cube` (same clouds, seamless in direction space) plus:

    ``disk`` sun-disk radius (deg, default 1.35), ``glow_width`` (near, far) e-folding widths
    in degrees, ``halo``/``halo_rgb`` a coloured ring around the sun (Mars' bluish halo),
    ``haze_band``/``haze_width`` horizon haze, ``haze_rgb`` its colour (default the horizon),
    ``low_tint``/``low_rgb`` a dusty tint of the lower sky (Mars, desert heat haze)."""
    st = dict(T.SKY_STYLES["meadow"])
    st.update(style or {})
    seed = st.get("seed", 0)
    zen, mid, hor, horw, gnd = (np.asarray(st[k], np.float32) for k in ("zenith", "mid", "horizon", "horizon_warm", "ground"))
    sun_az, sun_el = math.radians(st["sun_az"]), math.radians(st["sun_el"])
    sun = np.array([math.cos(sun_el) * math.cos(sun_az), math.cos(sun_el) * math.sin(sun_az), math.sin(sun_el)], np.float32)
    sun_rgb = np.asarray(st["sun_rgb"], np.float32)
    disk_r = float(st.get("disk", 1.35))
    gw0, gw1 = st.get("glow_width", (6.0, 25.0))
    halo = float(st.get("halo", 0.0))
    halo_rgb = np.asarray(st.get("halo_rgb", sun_rgb), np.float32)
    haze_amt = float(st.get("haze_band", 0.35))
    haze_w = float(st.get("haze_width", 2.5))
    low_tint = float(st.get("low_tint", 0.0))
    low_rgb = np.asarray(st.get("low_rgb", hor), np.float32)
    pano_W = max(2048, face * 4)
    pc, pa, el_min, deg_px = T._cumulus_panorama(st, pano_W, 62.0, seed)
    cir_n = 512
    cirrus_tex = T.norm01(T.spectral(cir_n, 2.2, seed + 50, 2, 90, aniso=5.0, angle=0.4))
    alto_tex = T.norm01(T.fbm(cir_n, 5, 6, seed=seed + 51))
    from scipy import ndimage as ndi
    faces = {}
    for name in T.CUBE_FACES:
        x, y, z = T._face_dirs(name, face)
        el = np.degrees(np.arcsin(np.clip(z, -1, 1)))
        az = np.degrees(np.arctan2(y, x)) % 360.0
        e = np.clip(z, 0, 1)
        t1 = np.clip(e / 0.35, 0, 1) ** 0.8
        t2 = np.clip((e - 0.35) / 0.65, 0, 1) ** 0.9
        cosu = x * sun[0] + y * sun[1] + z * sun[2]
        warm_side = np.clip(0.5 + 0.5 * cosu, 0, 1) ** 2
        horizon = hor * (1 - warm_side[..., None] * 0.6) + horw * (warm_side[..., None] * 0.6)
        col = T.mix(horizon, mid, t1)
        col = T.mix(col, zen, t2)
        if low_tint > 0:
            lt = (np.exp(-np.clip(el, 0, 90) / 14.0) * low_tint)[..., None]
            col = col * (1 - lt) + low_rgb * lt
        below = np.clip(-z / 0.25, 0, 1) ** 0.7
        col = T.mix(col, gnd, below)
        hz_rgb = np.asarray(st.get("haze_rgb"), np.float32) if st.get("haze_rgb") is not None else horizon
        haze = np.exp(-np.abs(el) / haze_w)[..., None] * haze_amt
        col = col * (1 - haze) + hz_rgb * haze
        py = (el - el_min) / deg_px - 0.5
        px = az / deg_px - 0.5
        m = (el > el_min) & (el < 62.0)
        ca = np.zeros_like(x)
        cc = np.zeros(x.shape + (3,), np.float32)
        if m.any() and pa.max() > 0:
            coords = np.stack([py[m], px[m]])
            ca[m] = ndi.map_coordinates(pa, coords, order=1, mode="nearest")
            for k in range(3):
                cc[..., k][m] = ndi.map_coordinates(pc[..., k], coords, order=1, mode="grid-wrap")
        zz = np.maximum(z, 0.06)
        u = (x / zz) * 0.18
        v = (y / zz) * 0.18
        cir = ndi.map_coordinates(cirrus_tex, [(v % 1.0) * cir_n, (u % 1.0) * cir_n], order=1, mode="grid-wrap")
        fade = T._smooth(0.18, 0.45, z)
        ci_a = np.clip((cir - 0.62) / 0.3, 0, 1) * float(st.get("cirrus", 0.3)) * fade
        if float(st.get("puffs", 0.3)) > 0:
            ua, va = (u * 1.7) % 1.0, (v * 1.7) % 1.0
            alt = ndi.map_coordinates(alto_tex, [va * cir_n, ua * cir_n], order=1, mode="grid-wrap")
            al_a = np.clip((alt - 0.70) / 0.06, 0, 1) * float(st.get("puffs", 0.3)) * 0.8 * T._smooth(0.3, 0.55, z)
            so = 4.0 / cir_n
            alt2 = ndi.map_coordinates(alto_tex, [((va - so * sun[1]) % 1.0) * cir_n, ((ua - so * sun[0]) % 1.0) * cir_n],
                                       order=1, mode="grid-wrap")
            al_lit = np.clip(0.5 + (alt - alt2) * 6, 0, 1)
            al_col = T.ramp(T.soft_bands(al_lit, 2, 0.6), [np.asarray(st["cloud_shadow"]), np.asarray(st["cloud_lit"])])
        else:
            al_a = np.zeros_like(x)
            al_col = np.zeros(x.shape + (3,), np.float32)
        lit = np.asarray(st["cloud_lit"], np.float32)
        col = col * (1 - ci_a[..., None]) + T.mix(lit, horizon, 0.2) * ci_a[..., None]
        col = col * (1 - al_a[..., None]) + al_col * al_a[..., None]
        col = col * (1 - ca[..., None]) + cc * ca[..., None]
        ang = np.degrees(np.arccos(np.clip(cosu, -1, 1)))
        glow = float(st.get("glow", 0.4)) * (np.exp(-ang / gw0) * 0.6 + np.exp(-ang / gw1) * 0.4)
        col = col + (sun_rgb - col * 0.5) * np.clip(glow, 0, 1)[..., None] * (1 - 0.5 * ca[..., None])
        if halo > 0:
            hr = halo * np.exp(-((ang - disk_r * 3.0) / (disk_r * 4.0)) ** 2) * (1 - 0.6 * ca)
            col = col * (1 - hr[..., None]) + halo_rgb * hr[..., None]
        disk = T._smooth(disk_r + 0.25, disk_r - 0.2, ang) * (1 - ca)
        col = col * (1 - disk[..., None]) + sun_rgb * disk[..., None]
        faces[name] = np.clip(col, 0, 1).astype(np.float32)
    return faces


# =============================================================================
# textures (all tile seamlessly; see textures.tile2x2)
# =============================================================================
def _grid01(n):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    return xx, yy


def ripple_sand(n: int, stops, seed: int = 0, k=(36, 7), amp_ripple: float = 1.0, warp: float = 1.4,
                stoss: float = 0.72, shade: float = 0.13, speckle: float = 0.0, speckle_colors=(), macro_keep: float = 1.0,
                hue: float = 0.8, warm=(0.07, 0.04, -0.05), cool=(-0.05, -0.01, 0.06)) -> Dict[str, np.ndarray]:
    """Wind-rippled sand: painterly base + asymmetric ripples (gentle stoss, steep lee) that
    bifurcate and fade (amplitude noise). ``k`` = integer ripple wave vector per tile (keeps it
    periodic). Crests are lighter/warm, lee troughs cooler, baked softly into the albedo."""
    base = T.paint_ground(n, stops, seed, macro_cells=3, stroke_scale=18.0, stroke_len=3.0, fine_scale=160.0,
                          bands=3, softness=0.55, hue=hue, warm=warm, cool=cool)
    if speckle > 0 and speckle_colors:
        base["albedo"] = speckles(base["albedo"], int(speckle * 9000), speckle_colors, seed + 29)
    xx, yy = _grid01(n)
    wx = T.spectral(n, 3.2, seed + 21, 1, 5)
    ph = k[0] * xx + k[1] * yy + warp * 0.25 * wx
    p = ph % 1.0
    prof = np.where(p < stoss, p / stoss, (1.0 - p) / (1.0 - stoss))
    prof = prof * prof * (3 - 2 * prof)
    a = 0.35 + 0.65 * T.norm01(T.spectral(n, 2.6, seed + 23, 2, 10))
    rip = prof * a * amp_ripple
    lee = np.clip((p - stoss) / (1.0 - stoss), 0, 1) * a
    rgb = base["albedo"] * (1.0 - shade + 2 * shade * rip[..., None])
    rgb = T.hue_drift(rgb, 1.2 * lee - 0.4 * rip, (0.05, 0.03, -0.03), (-0.05, -0.01, 0.06))
    height = T.norm01(0.75 * rip + 0.25 * base["height"])
    if macro_keep < 1.0:                       # flatten the macro colour patches (visible tiling from above)
        low = fft_blur(rgb, n / 48.0)
        rgb = rgb - (1.0 - macro_keep) * (low - low.reshape(-1, 3).mean(0))
    return {"albedo": np.clip(rgb, 0, 1).astype(np.float32), "height": height, "rough": 0.9 - 0.06 * rip}


def fft_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Periodic Gaussian low-pass for large sigma: box-downsample by f, blur (wrap), upsample
    bilinearly (wrap). Keeps textures tileable; ~20x faster than a full-resolution blur."""
    from scipy import ndimage as ndi
    n = img.shape[0]
    f = 1
    while f < 16 and sigma / (f * 2) >= 2.0 and n % (f * 2) == 0:
        f *= 2
    if img.ndim == 2:
        img = img[..., None]
    small = img.reshape(n // f, f, n // f, f, img.shape[2]).mean((1, 3))
    small = ndi.gaussian_filter(small, (sigma / f, sigma / f, 0), mode="wrap")
    out = np.stack([ndi.zoom(small[..., k], f, order=1, mode="grid-wrap", grid_mode=True)[:n, :n]
                    for k in range(small.shape[2])], -1).astype(np.float32)
    return out[..., 0] if out.shape[2] == 1 else out


def speckles(rgb: np.ndarray, count: int, colors, seed: int = 0, r_px=(1.5, 3.5)) -> np.ndarray:
    """Paint ``count`` small round grains/pebbles (soft discs with a lit top) at random positions,
    wrapping at the tile edges (periodic). Fast replacement for a fine Voronoi speckle."""
    rng = np.random.default_rng(seed)
    n = rgb.shape[0]
    out = rgb.copy()
    cols = np.asarray(colors, np.float32)
    R = int(math.ceil(r_px[1])) + 1
    oy, ox = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    for _ in range(count):
        cy, cx = rng.uniform(0, n, 2)
        r = rng.uniform(*r_px)
        c = cols[rng.integers(0, len(cols))] * rng.uniform(0.85, 1.1)
        iy, ix = int(cy), int(cx)
        dy, dx = oy + (iy - cy), ox + (ix - cx)
        d = np.sqrt(dx * dx + dy * dy)
        a = np.clip((r - d) / 1.0, 0, 1)[..., None]
        lit = (1.0 + 0.25 * np.clip(-dy / r, -1, 1))[..., None]
        ys = (np.arange(iy - R, iy + R + 1) % n)[:, None]
        xs = (np.arange(ix - R, ix + R + 1) % n)[None, :]
        out[ys, xs] = out[ys, xs] * (1 - a) + np.clip(c * lit, 0, 1) * a
    return out


def wet_sand(n: int, stops, seed: int = 0, shine: float = 0.42) -> Dict[str, np.ndarray]:
    """Darker, smoother wet sand with swash marks (curved streaks) and a low, varying roughness."""
    base = T.paint_ground(n, stops, seed, macro_cells=3, stroke_scale=14.0, stroke_len=6.0, fine_scale=150.0,
                          bands=3, softness=0.6, hue=0.6)
    xx, yy = _grid01(n)
    sw = T.spectral(n, 2.4, seed + 31, 3, 30, aniso=6.0, angle=0.1)
    marks = np.clip(1 - np.abs(np.sin(2 * np.pi * (5 * yy + 0.15 * sw))) / 0.08, 0, 1)
    rgb = base["albedo"] * (1 - 0.10 * marks[..., None])
    puddle = T.norm01(T.fbm(n, 4, 4, seed=seed + 33))
    rough = shine + 0.25 * (1 - puddle) + 0.1 * marks
    return {"albedo": rgb, "height": T.norm01(0.7 * base["height"] - 0.3 * marks), "rough": np.clip(rough, 0.15, 1)}


def water_normal(n: int = 512, seed: int = 0, strength: float = 1.2) -> np.ndarray:
    """Tangent-space normal map of small wind waves (periodic)."""
    h = (T.spectral(n, 3.0, seed + 1, 2, 40, aniso=2.5, angle=0.3)
         + 0.4 * T.spectral(n, 2.0, seed + 2, 20, 120, aniso=1.8, angle=-0.5))
    return T.normal_map(T.norm01(h), strength)


def palm_bark(n: int = 512, stops=None, seed: int = 0, rings: int = 6) -> Dict[str, np.ndarray]:
    """Palm trunk: ``rings`` leaf-scar rings per tile (v), fibrous vertical strokes, lighter ring tops."""
    stops = stops or [H("4f3d30"), H("75604c"), H("a08868"), H("c9b394")]
    xx, yy = _grid01(n)
    q = (yy * rings) % 1.0
    wob = 0.05 * T.spectral(n, 3.0, seed + 1, 1, 6)
    q = (q + wob) % 1.0
    scar = np.exp(-((q - 0.04) / 0.035) ** 2) + np.exp(-((q - 1.04) / 0.035) ** 2)
    fib = np.tanh(T.spectral(n, 1.2, seed + 2, 8, 90, aniso=8.0, angle=math.pi / 2) * 0.6)
    v = T.norm01(0.55 * q + 0.25 * fib - 0.8 * scar, 0.01, 0.99)
    tone = 0.7 * T.soft_bands(v, 3, 0.5) + 0.3 * v
    rgb = T.ramp(tone, stops)
    rgb = T.hue_drift(rgb, 0.6 * np.tanh(T.spectral(n, 2.0, seed + 3, 1, 6)), (0.05, 0.03, -0.02), (-0.02, 0.0, 0.03))
    height = T.norm01(0.6 * q - 1.0 * scar + 0.25 * fib)
    return {"albedo": rgb, "height": height, "rough": 0.88}


def ribbed_skin(n: int = 512, stops=None, seed: int = 0, ribs: int = 12, areoles: int = 9,
                spine_rgb=(0.93, 0.88, 0.72)) -> Dict[str, np.ndarray]:
    """Cactus skin: ``ribs`` vertical ribs across u (crests light, grooves dark), areoles with
    pale spine tufts on the crests every 1/``areoles`` of v."""
    stops = stops or T.PALETTES["desert"]["cactus"]
    xx, yy = _grid01(n)
    rc = 0.5 + 0.5 * np.cos(2 * np.pi * ribs * xx)                 # 1 on the crest
    fine = np.tanh(T.spectral(n, 1.4, seed + 1, 10, 80, aniso=4.0, angle=math.pi / 2) * 0.5)
    macro = T.norm01(T.fbm(n, 3, 3, seed=seed + 2))
    v = T.norm01(0.6 * rc ** 0.7 + 0.15 * fine + 0.25 * macro, 0.01, 0.99)
    tone = 0.7 * T.soft_bands(v, 3, 0.45) + 0.3 * v
    rgb = T.ramp(tone, stops)
    # areoles on the crests
    cu = (xx * ribs) % 1.0
    cv = (yy * areoles + 0.5 * np.floor(xx * ribs)) % 1.0
    d = np.hypot(np.minimum(cu, 1 - cu) * 2.2, (cv - 0.5) * 1.0)
    dot = np.clip((0.16 - d) / 0.05, 0, 1)
    rgb = rgb * (1 - dot[..., None]) + np.asarray(spine_rgb, np.float32) * dot[..., None]
    height = T.norm01(rc ** 0.7 + 0.1 * fine + 0.4 * dot)
    return {"albedo": rgb, "height": height, "rough": 0.62 + 0.2 * (1 - rc)}


def strata_rock(n: int = 1024, stops=None, seed: int = 0, bands: int = 7, accent=None,
                streaks: float = 0.5, facets: float = 1.0) -> Dict[str, np.ndarray]:
    """Layered sandstone (horizontal strata along v): bands of varying tone/thickness, cross-bedding
    wiggle, vertical erosion streaks, Voronoi facets for cliff chunks. Periodic."""
    stops = stops or T.PALETTES["desert"]["rock"]
    rng = np.random.default_rng(seed)
    xx, yy = _grid01(n)
    wig = 0.012 * T.spectral(n, 3.0, seed + 1, 1, 8)
    vv = (yy + wig) % 1.0
    # band edges (random thickness), tone per band
    edges = np.sort(rng.uniform(0, 1, bands))
    idx = np.searchsorted(edges, vv) % bands
    tones = rng.uniform(0.25, 0.95, bands).astype(np.float32)
    t = tones[idx]
    # soft edges between bands: blur the tone along v only
    t = T.blur(t, 2.0)
    f1, f2, cid = T.voronoi(n, cells=10, seed=seed + 2, jitter=0.9)
    facet = rng.random(cid.max() + 1).astype(np.float32)[cid]
    edge = np.clip(1 - (f2 - f1) / 0.05, 0, 1)
    st = np.tanh(T.spectral(n, 1.5, seed + 3, 4, 60, aniso=7.0, angle=math.pi / 2) * 0.6)
    fine = np.tanh(T.spectral(n, 1.0, seed + 4, 60, 300) * 0.5)
    v = T.norm01(0.55 * t + 0.15 * facets * facet + streaks * 0.2 * st + 0.08 * fine - 0.25 * facets * edge, 0.01, 0.99)
    tone = 0.75 * T.soft_bands(v, 4, 0.45) + 0.25 * v
    rgb = T.ramp(tone, stops)
    if accent is not None:
        acc = (np.abs(((vv * 3.0) % 1.0) - 0.5) < 0.03).astype(np.float32)
        acc = T.blur(acc, 1.5)
        rgb = rgb * (1 - 0.5 * acc[..., None]) + np.asarray(accent, np.float32) * 0.5 * acc[..., None]
    rgb = T.hue_drift(rgb, 0.7 * np.tanh(T.spectral(n, 2.5, seed + 5, 1, 12)), (0.06, 0.03, -0.03), (-0.03, -0.01, 0.05))
    height = T.norm01(0.4 * t + 0.3 * facets * facet - 0.5 * facets * edge + 0.2 * st + 0.1 * fine)
    return {"albedo": rgb, "height": height, "rough": 0.85}


def driftwood_tex(n: int = 512, stops=None, seed: int = 0) -> Dict[str, np.ndarray]:
    """Weathered, sun-bleached driftwood (u around, v along): long smooth grain, a few dark
    cracks, soft silver-tan tones."""
    stops = stops or [H("5e5249"), H("7b6d60"), H("998a78"), H("b6a891")]
    grain = T.spectral(n, 2.2, seed + 1, 3, 70, aniso=12.0, angle=math.pi / 2)
    fine = T.spectral(n, 1.2, seed + 2, 30, 200, aniso=10.0, angle=math.pi / 2)
    crack_f = T.spectral(n, 2.4, seed + 3, 4, 30, aniso=9.0, angle=math.pi / 2)
    cracks = np.clip(1 - np.abs(crack_f) / 0.06, 0, 1) * (T.norm01(T.fbm(n, 3, 3, seed=seed + 4)) > 0.55)
    v = T.norm01(0.7 * np.tanh(grain * 0.6) + 0.2 * np.tanh(fine * 0.5), 0.01, 0.99)
    tone = 0.6 * T.soft_bands(v, 3, 0.6) + 0.4 * v
    rgb = T.ramp(0.25 + 0.7 * tone, stops) * (1 - 0.45 * cracks[..., None])
    rgb = T.hue_drift(rgb, 0.5 * np.tanh(T.spectral(n, 2.0, seed + 5, 1, 5)), (0.04, 0.025, -0.01), (-0.02, 0.0, 0.025))
    return {"albedo": rgb, "height": T.norm01(0.6 * v - 0.8 * cracks), "rough": 0.82}


def cylinder_uv(m: Mesh, tile: float = 3.0) -> Mesh:
    """Replace UVs by a cylindrical projection around the mesh's vertical axis (u = arc length,
    v = height, both in metres / tile): strata stay horizontal on tall rocks."""
    c = m.v[:, :2].mean(0)
    d = m.v[:, :2] - c
    r = float(np.median(np.linalg.norm(d, axis=1))) or 1.0
    N = max(1, int(round(2 * math.pi * r / tile)))          # whole number of tiles around -> seamless
    u = (np.arctan2(d[:, 1], d[:, 0]) / (2 * math.pi)) * N
    v = (m.v[:, 2] - m.v[:, 2].min()) / tile
    V, Nn, UV, F = m.v.copy(), m.n.copy(), np.stack([u, v], 1), m.f.copy()
    fu = u[F]
    wrap = (fu.max(1) - fu.min(1)) > N / 2                   # faces straddling the u seam
    if wrap.any():
        extra = {}
        newV, newN, newUV = [], [], []
        for fi in np.nonzero(wrap)[0]:
            for k in range(3):
                vi = F[fi, k]
                if u[vi] < 0:
                    if vi not in extra:
                        extra[vi] = len(V) + len(newV)
                        newV.append(V[vi])
                        newN.append(Nn[vi])
                        newUV.append((u[vi] + N, v[vi]))
                    F[fi, k] = extra[vi]
        V = np.vstack([V, newV])
        Nn = np.vstack([Nn, newN])
        UV = np.vstack([UV, newUV])
    return Mesh(V.astype(np.float32), Nn.astype(np.float32), UV.astype(np.float32), F.astype(np.int32))


def palette_strip(columns: Sequence[Sequence], width: int = 16, height: int = 64, seed: int = 0,
                  noise: float = 0.03) -> np.ndarray:
    """UV strip like ``foliage_gradient`` but with an explicit gradient per column: ``columns[k]``
    is a list of colour stops from v = 0 (image row 0) to v = 1."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width * len(columns), 3), np.float32)
    v = (np.arange(height) + 0.5) / height
    for k, stops in enumerate(columns):
        col = T.ramp(v, stops)                                  # (height, 3)
        img[:, k * width:(k + 1) * width] = col[:, None, :]
    img += rng.normal(0, noise, img.shape[:2])[..., None].astype(np.float32)
    return np.clip(img, 0, 1)


# =============================================================================
# terrain helpers (vectorised over the heightfield grid)
# =============================================================================
def crater(X, Y, cx, cy, R, depth, rim, rim_width=0.35, outer_decay=2.5):
    """Simple-crater height: parabolic bowl of ``depth`` below the rim, raised rim of height
    ``rim`` (Gaussian of width rim_width*R), ejecta falling off as (R/r)^outer_decay."""
    r = np.hypot(X - cx, Y - cy) / R
    bowl = np.where(r < 1.0, -depth * (1.0 - r * r), 0.0)
    ring = rim * np.exp(-((r - 1.0) / rim_width) ** 2)
    outer = np.where(r > 1.0, rim * 0.6 * np.minimum(1.0, 1.0 / np.maximum(r, 1e-3) ** outer_decay), 0.0)
    inner_fill = np.where(r < 1.0, rim * 0.6 * r ** 6, 0.0)      # continuous rim plateau
    return bowl + ring * 0.4 + outer + inner_fill


def dune_field(X, Y, wl: float, angle: float, seed: int = 0, warp: float = 0.25, stoss: float = 0.78,
               sharp: float = 1.6):
    """Transverse dunes: asymmetric ridges (gentle windward slope, steep slip face) along wind
    ``angle``, wavelength ``wl`` m, domain-warped so crests meander and bifurcate. Range 0..1."""
    rng = np.random.default_rng(seed)
    c, s = math.cos(angle), math.sin(angle)
    u = X * c + Y * s
    w = -X * s + Y * c
    ph0, ph1, ph2 = rng.uniform(0, 6.28, 3)
    warp_u = (np.sin(w / (wl * 1.7) + ph0) * 0.6 + np.sin(w / (wl * 0.9) + u / (wl * 2.3) + ph1) * 0.4
              + 0.3 * np.sin((u + w) / (wl * 3.1) + ph2)) * wl * warp
    p = ((u + warp_u) / wl) % 1.0
    prof = np.where(p < stoss, p / stoss, (1.0 - p) / (1.0 - stoss))
    prof = np.clip(prof, 0, 1) ** sharp
    # smooth the crest a little
    return prof * prof * (3 - 2 * prof)


# =============================================================================
# geometry primitives
# =============================================================================
def ribbed_tube(path: np.ndarray, radii: np.ndarray, segments: int = 36, ribs: int = 12, rib_amp: float = 0.06,
                uv_v_scale: float = 1.0, uv_u_scale: float = 1.0, cap: str = "round", ref=(1.0, 0.0, 0.0)) -> Mesh:
    """Tube along a polyline with ``ribs`` radial ribs (cactus). ``cap='round'`` closes the end with
    a dome (radius shrinking like a quarter circle over the last ~radius of length)."""
    path = np.asarray(path, np.float64)
    radii = np.asarray(radii, np.float64)
    if cap == "round":
        t_end = path[-1] - path[-2]
        t_end /= np.linalg.norm(t_end)
        r_end = radii[-1]
        extra_p, extra_r = [], []
        for k in range(1, 6):
            a = k / 6 * math.pi / 2
            extra_p.append(path[-1] + t_end * r_end * math.sin(a))
            extra_r.append(max(r_end * math.cos(a), r_end * 0.08))
        path = np.vstack([path, extra_p])
        radii = np.concatenate([radii, extra_r])
    K = len(path)
    tang = np.gradient(path, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    # parallel-transport frame (no twisting)
    a = np.cross(tang[0], ref)
    if np.linalg.norm(a) < 1e-4:
        a = np.cross(tang[0], [0, 1, 0])
    a /= np.linalg.norm(a)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    V, UV = [], []
    th = 2 * np.pi * np.arange(segments + 1) / segments
    rib = 1.0 + rib_amp * np.cos(ribs * th)
    for i in range(K):
        t = tang[i]
        a = a - t * (a @ t)
        a /= np.linalg.norm(a)
        b = np.cross(t, a)
        ring = path[i] + radii[i] * rib[:, None] * (np.cos(th)[:, None] * a + np.sin(th)[:, None] * b)
        V.append(ring)
        UV.append(np.stack([th / (2 * np.pi) * uv_u_scale, np.full_like(th, s[i] * uv_v_scale)], 1))
    V = np.concatenate(V).astype(np.float32)
    UV = np.concatenate(UV).astype(np.float32)
    R = segments + 1
    i = np.arange(K - 1)[:, None]
    k = np.arange(segments)[None, :]
    a0 = (i * R + k).reshape(-1)
    F = np.concatenate([np.stack([a0, a0 + 1, a0 + R + 1], 1), np.stack([a0, a0 + R + 1, a0 + R], 1)]).astype(np.int32)
    m = make_mesh(V, F, UV)
    c = path[np.clip(np.arange(len(V)) // R, 0, K - 1)]
    if np.mean(np.sum(m.n * (V - c), axis=1)) < 0:
        m = make_mesh(V, F[:, ::-1], UV)
    return m


def polar_skirt(height_at, a0: float, a1: float, r0: float, r1: float, na: int, nr: int,
                extra: Callable, v_of: Callable, u_tile: float = 40.0, rpow: float = 1.3) -> Mesh:
    """Mesh over an annular sector [a0, a1] x [r0, r1] (radians, metres): z = height_at(X, Y) +
    extra(X, Y, R, A, t) where t = 0..1 across the radius; UV u = arc length / u_tile, v = v_of(Z, t, A).
    Used for backdrop hills that drape over / rise above the heightfield."""
    A = np.linspace(a0, a1, na)
    t = np.linspace(0, 1, nr) ** rpow
    TT, AA = np.meshgrid(t, A, indexing="ij")
    RR = r0 + (r1 - r0) * TT
    X, Y = RR * np.cos(AA), RR * np.sin(AA)
    Z = height_at(X, Y) + extra(X, Y, RR, AA, TT)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    if v_of is None:                                       # world-space UVs (tileable ground texture)
        UV = np.stack([X.reshape(-1) / u_tile, Y.reshape(-1) / u_tile], 1)
    else:
        U = AA * (r0 + r1) * 0.5 / u_tile
        UV = np.stack([U.reshape(-1), np.asarray(v_of(Z, TT, AA)).reshape(-1)], 1)
    i = np.arange(nr - 1)[:, None]
    k = np.arange(na - 1)[None, :]
    a = (i * na + k).reshape(-1)
    F = np.concatenate([np.stack([a, a + 1, a + na + 1], 1), np.stack([a, a + na + 1, a + na], 1)]).astype(np.int32)
    m = make_mesh(V, F, UV)
    if np.mean(m.n[:, 2]) < 0:
        m = make_mesh(V, F[:, ::-1], UV)
    return m


def hill_arc(radius: float, height: float, seed: int, a0: float, a1: float, segments: int = 96, rows: int = 6,
             depth: float = 40.0, jag: float = 0.35, taper: float = 0.15, base_z: float = -2.0) -> Mesh:
    """Like ``props.hill_ring`` but only over the angular range [a0, a1] (radians), with heights
    tapering to the ground at both ends (fraction ``taper`` of the arc). UV v = 0 foot -> 1 crest."""
    nz = P.Noise3(seed + 5)
    V, UV = [], []
    for i in range(rows + 1):
        t = i / rows
        for s in range(segments + 1):
            f_ = s / segments
            a = a0 + (a1 - a0) * f_
            p = np.array([math.cos(a), math.sin(a), 0.0])
            hmul = 0.55 + jag * nz(p[None] * 3.0, octaves=3)[0] + 0.25 * nz(p[None] * 9.0, octaves=1)[0]
            end = min(f_, 1 - f_) / max(taper, 1e-6)
            end = 1.0 if end >= 1 else end * end * (3 - 2 * end)
            r = radius + depth * t ** 1.5
            z = base_z + height * end * max(hmul, 0.15) * math.sin(math.pi * 0.5 * min(t * 1.6, 1.0)) * (1 - 0.15 * t)
            V.append([r * math.cos(a), r * math.sin(a), z])
            UV.append((f_ * (a1 - a0) / (2 * math.pi) * 8.0, min(0.98, 0.02 + 0.96 * (z - base_z) / max(height, 1e-6))))
    R = segments + 1
    F = []
    for i in range(rows):
        for s in range(segments):
            a0_, a1_ = i * R + s, i * R + s + 1
            F += [(a0_, a0_ + R + 1, a1_), (a0_, a0_ + R, a0_ + R + 1)]
    m = make_mesh(np.array(V, np.float32), np.array(F, np.int32), np.array(UV, np.float32))
    if np.mean(np.sum(m.n[:, :2] * m.v[:, :2], axis=1)) > 0:
        m = make_mesh(m.v, m.f[:, ::-1], m.uv)
    return m


def two_sided(m: Mesh, offset: float = 0.0008) -> Mesh:
    """Add a flipped back face (thin leaves read from both sides)."""
    back = Mesh(m.v - m.n * offset, -m.n, m.uv.copy(), m.f[:, ::-1].copy())
    return merge([m, back])


# =============================================================================
# beach props
# =============================================================================
def palm(seed: int = 0, height: float = 5.0, lean: float = 0.3, variant: int = 0, variants: int = 8,
         fronds: int = 12, lean_dir: float = 0.0, coconuts: bool = True, ring_len: float = 0.16):
    """Coconut palm: curved segmented trunk (leaf-scar bulges every ``ring_len`` m, bark UV v
    in rings) + arching fronds with drooping leaflets (two-sided) + coconuts.

    Returns (trunk, crown, r_base, top_xyz). Origin at the trunk base; lean towards ``lean_dir``."""
    rng = np.random.default_rng(seed)
    K = max(24, int(height / ring_len * 3.0))
    t = np.linspace(0, 1, K)
    bend = lean * height
    d = np.array([math.cos(lean_dir), math.sin(lean_dir)])
    off = bend * t ** 2.0
    wob = rng.normal(0, 0.015 * height, 2)
    xy = np.outer(off, d) + np.outer(np.sin(t * math.pi), wob)
    z = height * t * (1 - 0.12 * lean * t)
    path = np.column_stack([xy, z])
    r0 = 0.10 + 0.010 * height
    radii = r0 * (1.0 - 0.32 * t ** 0.8)
    radii[0] *= 1.45
    radii[1] *= 1.18
    # leaf-scar bulges: each ring slightly wider at its top
    seg_phase = (np.linspace(0, 1, K) * height / ring_len) % 1.0
    radii = radii * (1.0 + 0.035 * seg_phase ** 3)
    trunk = ribbed_tube(path, radii, segments=12, ribs=0, rib_amp=0.0, uv_v_scale=1.0 / (6 * ring_len),
                        uv_u_scale=1.0, cap="none")
    top = path[-1].copy()
    tan_top = path[-1] - path[-2]
    tan_top /= np.linalg.norm(tan_top)
    parts = []
    # crown knob
    knob = P.blob(r0 * 1.5, 1, seed + 3, amp=0.15)
    knob.uv[:] = ((variant + 0.5) / variants, 0.06)
    parts.append(transform(knob, None, top))
    for k in range(fronds):
        phi = 2 * math.pi * k / fronds + rng.uniform(-0.2, 0.2)
        tier = k % 3
        e0 = math.radians(rng.uniform(45, 70) - 22 * tier)          # upper fronds steeper
        L = height * rng.uniform(0.38, 0.48) * (0.85 + 0.1 * tier)
        droop = rng.uniform(0.85, 1.25) * (1.0 + 0.3 * tier)
        parts.append(_frond(rng, top, phi, e0, L, droop, variant, variants))
    if coconuts:
        for k in range(int(rng.integers(3, 6))):
            a = rng.uniform(0, 2 * math.pi)
            cpos = top + np.array([math.cos(a) * r0 * 1.4, math.sin(a) * r0 * 1.4, -r0 * rng.uniform(0.6, 1.4)])
            nut = P.blob(rng.uniform(0.075, 0.095) * height / 5.0, 1, seed * 13 + k, amp=0.08, squash=1.15)
            nut.uv[:] = ((variant + 0.5) / variants, 0.03)
            parts.append(transform(nut, None, cpos))
    crown = merge(parts)
    return trunk, crown, radii[0], top


def _frond(rng, top, phi, e0, L, droop, variant, variants, n: int = 22) -> Mesh:
    """One arching palm frond: spine parabola + leaflets on both sides hanging in a V."""
    dh = np.array([math.cos(phi), math.sin(phi), 0.0])
    side = np.array([-math.sin(phi), math.cos(phi), 0.0])
    s = np.linspace(0, 1, n)
    hor = L * s * math.cos(e0)
    ver = L * (s * math.sin(e0) - droop * 0.55 * s ** 2)
    spine = top[None, :] + hor[:, None] * dh[None, :] + ver[:, None] * np.array([0, 0, 1.0])
    tng = np.gradient(spine, axis=0)
    tng /= np.linalg.norm(tng, axis=1, keepdims=True)
    u = (variant + 0.5 + rng.uniform(-0.3, 0.3)) / variants
    V, UV, F = [], [], []
    # spine as a thin flat ribbon (cheap)
    for i in range(n):
        w = 0.018 * (1 - 0.7 * s[i])
        V += [spine[i] - side * w, spine[i] + side * w]
        UV += [(u, 0.15 + 0.4 * s[i])] * 2
    for i in range(n - 1):
        a = 2 * i
        F += [(a, a + 1, a + 3), (a, a + 3, a + 2)]
    # leaflets: narrow blades (base, widest point at ~45 %, tip) hanging in a V
    for i in range(1, n - 1):
        lf = L * 0.36 * math.sin(math.pi * s[i]) ** 0.6 * (0.8 + 0.2 * (1 - s[i])) + 0.05
        hang = 0.45 + 0.7 * s[i]                         # leaflets droop more towards the tip
        for sg in (-1.0, 1.0):
            dirv = side * sg * math.cos(hang) + np.array([0, 0, -1.0]) * math.sin(hang) + tng[i] * 0.45
            dirv /= np.linalg.norm(dirv)
            wb = 0.022 * (1 - 0.4 * s[i])
            wm = 0.05 * (1 - 0.35 * s[i]) * L / 2.5
            b0 = spine[i] - tng[i] * wb
            b1 = spine[i] + tng[i] * wb
            mc = spine[i] + dirv * lf * 0.45 + np.array([0, 0, 0.02])
            m0 = mc - tng[i] * wm
            m1 = mc + tng[i] * wm
            tip = spine[i] + dirv * lf + tng[i] * lf * 0.12 + np.array([0, 0, -0.04])
            j = len(V)
            V += [b0, b1, m0, m1, tip]
            vv = 0.30 + 0.45 * s[i]
            UV += [(u, vv), (u, vv), (u, vv + 0.12), (u, vv + 0.14), (u, min(0.97, vv + 0.3))]
            fl = [(j, j + 1, j + 3), (j, j + 3, j + 2), (j + 2, j + 3, j + 4)]
            F += fl if sg > 0 else [(a, c_, b) for a, b, c_ in fl]
    m = make_mesh(np.array(V, np.float32), np.array(F, np.int32), np.array(UV, np.float32))
    # light from above: make normals mostly point up for a soft canopy look
    nn = m.n.copy()
    nn[:, 2] = np.abs(nn[:, 2]) * 0.7 + 0.3
    m.n = (nn / np.linalg.norm(nn, axis=1, keepdims=True)).astype(np.float32)
    back = Mesh(m.v - np.array([0, 0, 0.002], np.float32), -m.n, m.uv.copy(), m.f[:, ::-1].copy())
    back.n[:, 2] = np.abs(back.n[:, 2]) * 0.3            # underside still catches some sky light
    back.n = (back.n / np.linalg.norm(back.n, axis=1, keepdims=True)).astype(np.float32)
    return merge([m, back])


def lowpoly_palm(seed: int = 0, height: float = 8.0, variant: int = 0, variants: int = 8) -> Mesh:
    """Cheap background palm (~150 triangles): curved trunk + 7 flat drooping fronds. Uses the
    frond strip (trunk at v ~ 0.04)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 5)
    lean = rng.uniform(0.05, 0.3) * height
    a = rng.uniform(0, 2 * math.pi)
    path = np.column_stack([lean * t ** 2 * math.cos(a), lean * t ** 2 * math.sin(a), height * t])
    tr = P.tube(path - np.array([0, 0, 0.3]), np.full(5, height * 0.022), 5, False)
    tr.uv[:] = ((variant + 0.5) / variants, 0.04)
    top = path[-1] - np.array([0, 0, 0.3])
    V, UV, F = [], [], []
    u = (variant + 0.5) / variants
    for k in range(7):
        phi = 2 * math.pi * k / 7 + rng.uniform(-0.2, 0.2)
        dh = np.array([math.cos(phi), math.sin(phi), 0])
        sd = np.array([-math.sin(phi), math.cos(phi), 0])
        L = height * rng.uniform(0.35, 0.45)
        p1 = top + dh * L * 0.55 + np.array([0, 0, L * 0.12])
        p2 = top + dh * L + np.array([0, 0, -L * 0.35])
        j = len(V)
        V += [top, p1 + sd * L * 0.16, p1 - sd * L * 0.16, p2]
        UV += [(u, 0.3), (u, 0.7), (u, 0.7), (u, 0.95)]
        F += [(j, j + 2, j + 1), (j + 1, j + 2, j + 3)]
    fr = make_mesh(np.array(V, np.float32), np.array(F, np.int32), np.array(UV, np.float32))
    return merge([tr, two_sided(fr, 0.01)])


def driftwood(seed: int, length: float, radius: float, gh, x: float, y: float, yaw: float, sink: float = 0.25,
              stub: bool = False) -> Mesh:
    """Bleached driftwood log lying on the terrain (world coordinates, follows the ground along
    its length). Bark UVs (u around, v along). Optional broken branch stub (decor only: it would
    enlarge the convex hull of an obstacle)."""
    rng = np.random.default_rng(seed)
    K = 9
    u = np.linspace(-length / 2, length / 2, K)
    c, s = math.cos(yaw), math.sin(yaw)
    bend = rng.normal(0, 0.04, K) * np.sin(np.linspace(0, math.pi, K))
    px = x + c * u - s * bend
    py = y + s * u + c * bend
    rad = radius * (1 + 0.12 * np.sin(np.linspace(0, 3.0, K) + rng.uniform(0, 6))) * np.linspace(1.08, 0.85, K)
    pz = np.array([gh(a, b) for a, b in zip(px, py)]) + rad * (1 - sink)
    path = np.column_stack([px, py, pz])
    m = ribbed_tube(path, rad, segments=12, ribs=5, rib_amp=0.05, uv_v_scale=1.0 / (2 * math.pi * radius) * 0.5,
                    cap="round")
    # close the start with a dome too: reverse and rebuild cheaply by adding a cap fan
    start = make_mesh(np.vstack([path[0] - (path[1] - path[0]) / np.linalg.norm(path[1] - path[0]) * rad[0] * 0.6,
                                 m.v[:13]]),
                      np.array([(0, k + 2, k + 1) for k in range(12)], np.int32),
                      np.vstack([[0.5, 0.0], m.uv[:13]]))
    if np.dot(start.n[0], path[0] - path[1]) < 0:
        start = make_mesh(start.v, start.f[:, ::-1], start.uv)
    parts = [m, start]
    if stub:
        i = int(rng.integers(3, K - 3))
        dirv = np.array([-s, c, 0.0]) * rng.choice([-1, 1]) + np.array([0, 0, rng.uniform(0.4, 0.9)])
        dirv /= np.linalg.norm(dirv)
        L = rng.uniform(0.25, 0.5)
        sp = np.array([path[i], path[i] + dirv * L * 0.5, path[i] + dirv * L])
        parts.append(ribbed_tube(sp, np.array([rad[i] * 0.45, rad[i] * 0.35, rad[i] * 0.25]), segments=8, ribs=0,
                                 rib_amp=0.0, uv_v_scale=2.0, cap="round"))
    return merge(parts)


def shell(seed: int, kind: str, color: int, colors: int, size: float = 0.04) -> Mesh:
    """Small sea shell decor: 'scallop' (ribbed fan dome), 'conch' (spiral cone) or 'cowrie'.
    UV u = colour column of a palette strip, v by position (darker underside, lighter ridges)."""
    rng = np.random.default_rng(seed)
    u = (color + 0.5) / colors
    if kind == "scallop":
        nr, na = 5, 17
        V, UV = [], []
        for i in range(nr + 1):
            r = i / nr
            for k in range(na):
                th = math.pi * (0.08 + 0.84 * k / (na - 1))
                rib = 1.0 + 0.08 * math.cos(14 * th)
                zz = size * 0.35 * (1 - r * r) * rib + 0.004
                V.append((r * size * 0.6 * math.cos(th) * 1.15, r * size * 0.6 * math.sin(th) - size * 0.2, zz))
                UV.append((u, 0.35 + 0.6 * (0.5 + 0.5 * math.cos(14 * th)) * r))
        F = []
        for i in range(nr):
            for k in range(na - 1):
                a = i * na + k
                F += [(a, a + 1, a + na + 1), (a, a + na + 1, a + na)]
        m = make_mesh(np.array(V, np.float32), np.array(F, np.int32), np.array(UV, np.float32))
        if np.mean(m.n[:, 2]) < 0:
            m = make_mesh(m.v, m.f[:, ::-1], m.uv)
        return m
    if kind == "conch":
        tt = np.linspace(0, 1, 14)
        ang = tt * 3.2 * math.pi
        rr = size * 0.32 * (1 - 0.85 * tt)
        path = np.column_stack([np.cos(ang) * rr * 0.5 + tt * size, np.sin(ang) * rr * 0.5, rr + 0.002])
        m = ribbed_tube(path, rr * 0.95 + 0.002, segments=8, ribs=0, rib_amp=0, uv_v_scale=8.0, cap="round")
        m.uv[:, 0] = u
        m.uv[:, 1] = 0.3 + 0.6 * (m.uv[:, 1] % 1.0)
        return m
    b = P.blob(size * 0.35, 1, seed, amp=0.05, squash=0.6)            # cowrie
    b.v[:, 0] *= 1.4
    b = make_mesh(b.v + np.array([0, 0, size * 0.12], np.float32), b.f)
    b.uv = np.stack([np.full(len(b.v), u), 0.4 + 0.5 * np.clip(b.v[:, 2] / (size * 0.3), 0, 1)], 1).astype(np.float32)
    return b


def starfish(seed: int, color: int, colors: int, size: float = 0.07) -> Mesh:
    """Flat five-armed starfish with a puffy centre (decor)."""
    rng = np.random.default_rng(seed)
    u = (color + 0.5) / colors
    V, UV, F = [(0.0, 0.0, size * 0.16)], [(u, 0.9)], []
    n = 20
    for k in range(n):
        a = 2 * math.pi * k / n
        arm = 0.5 + 0.5 * math.cos(5 * a)
        r = size * (0.28 + 0.72 * arm ** 2.2) * rng.uniform(0.95, 1.05)
        V.append((r * math.cos(a), r * math.sin(a), 0.004 + size * 0.05 * arm))
        UV.append((u, 0.45 + 0.3 * arm))
    for k in range(n):
        F.append((0, 1 + k, 1 + (k + 1) % n))
    m = make_mesh(np.array(V, np.float32), np.array(F, np.int32), np.array(UV, np.float32))
    if m.n[0, 2] < 0:
        m = make_mesh(m.v, m.f[:, ::-1], m.uv)
    return m


# =============================================================================
# desert props
# =============================================================================
def saguaro(seed: int = 0, height: float = 2.4, radius: float = 0.18, arms: int = 2, ribs: int = 12,
            segments: int = 36) -> Tuple[Mesh, float]:
    """Saguaro-like cactus: ribbed trunk with a rounded top and 0-3 elbowed arms (u around the
    stem in ``ribs`` ribs, v along it). Origin at the base. Returns (mesh, trunk radius)."""
    rng = np.random.default_rng(seed)
    K = 14
    z = np.linspace(-0.08, height - radius, K)
    sway = rng.normal(0, 0.02, 2) * height
    xy = np.outer((z / height) ** 2, sway)
    path = np.column_stack([xy, z])
    rad = radius * (1.06 - 0.12 * (z / height)) * (1 + 0.04 * np.exp(-((z - 0.1) / 0.2) ** 2))
    vs = 1.0 / (2 * math.pi * radius) * 1.0
    parts = [ribbed_tube(path, rad, segments, ribs, 0.07, uv_v_scale=vs, cap="round")]
    used = []
    for k in range(arms):
        for _ in range(20):
            a = rng.uniform(0, 2 * math.pi)
            if all(abs((a - b + math.pi) % (2 * math.pi) - math.pi) > 1.4 for b in used):
                break
        used.append(a)
        za = rng.uniform(0.38, 0.62) * height
        ra = radius * rng.uniform(0.62, 0.75)
        out = rng.uniform(0.22, 0.38) * height / 2.4 + radius
        up = rng.uniform(0.25, 0.5) * height
        d = np.array([math.cos(a), math.sin(a), 0.0])
        base = path[np.argmin(np.abs(path[:, 2] - za))]
        pts = [base + d * radius * 0.2]
        for j in range(1, 7):                                     # quarter-circle elbow
            q = j / 6 * math.pi / 2
            pts.append(base + d * (radius * 0.2 + out * math.sin(q)) + np.array([0, 0, out * (1 - math.cos(q)) * 0.9]))
        top = pts[-1]
        for j in range(1, 5):
            pts.append(top + np.array([0, 0, up * j / 4]) + d * 0.02 * j)
        pts = np.array(pts)
        rr = np.full(len(pts), ra)
        rr[0] = ra * 0.9
        parts.append(ribbed_tube(pts, rr, max(24, segments - 12), ribs - 2, 0.07, uv_v_scale=vs, cap="round"))
    return merge(parts), float(rad[1])


def barrel_cactus(seed: int = 0, height: float = 0.32, radius: float = 0.16, ribs: int = 14,
                  flower_u: Optional[float] = None) -> Mesh:
    """Squat ribbed barrel cactus (rounded top). Origin at the base."""
    rng = np.random.default_rng(seed)
    z = np.linspace(-0.03, height - radius * 0.6, 6)
    rad = radius * (0.85 + 0.15 * np.sin(np.clip(z / height, 0, 1) * math.pi * 0.8 + 0.4))
    m = ribbed_tube(np.column_stack([np.zeros(6), np.zeros(6), z]), rad, 42, ribs, 0.10,
                    uv_v_scale=1.0 / (2 * math.pi * radius), cap="round")
    return m


def seat_on_ground(m: Mesh, gh, sink: float = 0.1, fade: float = 0.5, anchor: Optional[float] = None,
                   z_base: float = 0.0, anchor_q: float = 50.0, v_tile: Optional[float] = None) -> Mesh:
    """Seat a world-placed decor mesh (origin at its base, at ``z_base``) on uneven terrain so it
    never floats: the base ring follows ``gh`` (minus ``sink``) and the deformation fades out
    linearly up to ``fade`` x the mesh height, so the top keeps its shape at ``anchor`` + local
    height. ``anchor`` defaults to the ``anchor_q`` percentile of the terrain under the footprint.
    On a side where the ground rises above what the lower part can reach, the base is buried (never
    lifted). With ``v_tile`` (UV v = z / v_tile, as in ``mesa`` / ``cylinder_uv``) the v coordinate
    follows the moved vertices, so horizontal strata stay horizontal instead of stretching."""
    v = m.v.astype(np.float64).copy()
    hz = v[:, 2] - z_base
    Hm = max(float(hz.max()), 1e-6)
    tg = np.fromiter((gh(float(x), float(y)) for x, y in v[:, :2]), np.float64, len(v))
    foot = hz <= 0.08 * Hm
    if anchor is None:
        anchor = float(np.percentile(tg[foot] if foot.any() else tg, anchor_q))
    zf = max(fade * Hm, 1e-6)
    target = np.minimum(tg - sink, anchor + 0.6 * zf)          # never invert the lower flanks
    w = 1.0 - np.clip(hz / zf, 0.0, 1.0)                        # 1 at/below the base, 0 above fade*H
    z_new = anchor + hz + w * (target - anchor)
    uv = m.uv.copy()
    if v_tile:
        uv[:, 1] += ((z_new - (anchor + hz)) / v_tile).astype(np.float32)
    v[:, 2] = z_new
    v = v.astype(np.float32)
    return Mesh(v, P.vertex_normals(v, m.f), uv, m.f.copy())


def footprint_relief(gh, x: float, y: float, radius: float, n: int = 16) -> Tuple[float, float]:
    """(min, max) terrain height on a disc of ``radius`` around (x, y) (centre + two rings)."""
    zs = [gh(x, y)]
    for rr in (0.5 * radius, radius):
        for t in np.linspace(0, 2 * math.pi, n, endpoint=False):
            zs.append(gh(x + rr * math.cos(t), y + rr * math.sin(t)))
    return float(min(zs)), float(max(zs))


def mesa(seed: int, radius: float, height: float, n_ang: int = 72, aspect: float = 1.4, u_tile: float = 18.0,
         v_tile: float = 18.0) -> Mesh:
    """Layered sandstone mesa/butte: talus apron -> steep stepped cliffs (ledges every few metres)
    -> slightly overhanging cap rock -> flat top. Outline is a noisy, elongated blob.
    UV u = arc length / u_tile, v = z / v_tile (horizontal strata texture)."""
    rng = np.random.default_rng(seed)
    nz = P.Noise3(seed + 9)
    th = np.linspace(0, 2 * math.pi, n_ang + 1)
    dirs = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], 1)
    rn = 1.0 + 0.28 * nz(dirs * 2.0 + seed, octaves=3) + 0.10 * nz(dirs * 6.0 + seed, octaves=2)
    rn[-1] = rn[0]
    ex = np.stack([np.cos(th) * aspect, np.sin(th) / aspect], 1)
    rot = rng.uniform(0, math.pi)
    cr, sr = math.cos(rot), math.sin(rot)
    ex = np.stack([ex[:, 0] * cr - ex[:, 1] * sr, ex[:, 0] * sr + ex[:, 1] * cr], 1)
    # profile (z fraction, radius scale)
    prof = [(-0.6, 1.95), (-0.08, 1.75), (0.0, 1.62), (0.12, 1.38), (0.25, 1.14), (0.32, 1.04)]   # skirt sinks into the ground
    z = 0.32
    ledge = rng.uniform(0.07, 0.11)
    while z < 0.9:
        prof += [(z + ledge * 0.85, 1.0), (z + ledge * 0.9, 0.96)]
        z += ledge
    prof += [(0.93, 0.97), (0.95, 1.02), (1.0, 1.02), (1.0, 0.9)]
    V, UV = [], []
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ex * rn[:, None], axis=0), axis=1))]) * radius
    for zf, rs in prof:
        jit = 1.0 + 0.03 * nz(dirs * 5 + zf * 7, octaves=1) if 0.3 < zf < 0.96 else 1.0
        rr = radius * rs * rn * jit
        V.append(np.column_stack([ex[:, 0] * rr, ex[:, 1] * rr, np.full_like(th, zf * height)]))
        UV.append(np.column_stack([arc / u_tile, np.full_like(th, zf * height / v_tile)]))
    V = np.concatenate(V)
    UV = np.concatenate(UV)
    R = n_ang + 1
    L = len(prof)
    F = []
    for i in range(L - 1):
        for k in range(n_ang):
            a = i * R + k
            F += [(a, a + 1, a + R + 1), (a, a + R + 1, a + R)]
    c = len(V)
    V = np.vstack([V, [[0, 0, height]]])
    UV = np.vstack([UV, [[0.0, height / v_tile]]])
    top = (L - 1) * R
    F += [(c, top + k, top + k + 1) for k in range(n_ang)]
    m = make_mesh(V.astype(np.float32), np.array(F, np.int32), UV.astype(np.float32))
    # orientation: side normals point outwards
    side = m.n[:R * 2]
    if np.mean(np.sum(side[:, :2] * m.v[:R * 2, :2], axis=1)) < 0:
        m = make_mesh(m.v, m.f[:, ::-1], m.uv)
    return m


# =============================================================================
# mars props
# =============================================================================
def ventifact(seed: int, size: float, wind: float = 0.0) -> Mesh:
    """Wind-carved rock: elongated along the wind (teardrop: blunt upwind, tapered downwind),
    with fluted grooves parallel to the wind and sharp facet keels. Origin at the base centre."""
    rng = np.random.default_rng(seed)
    m = P.rock(seed, (size * 1.6, size * 0.85, size * 0.9), subdiv=3, roughness=0.18, flat_bottom=0.22)
    v = m.v.astype(np.float64)
    L = (v[:, 0].max() - v[:, 0].min())
    xn = (v[:, 0] - v[:, 0].min()) / max(L, 1e-6)                 # 0 upwind -> 1 downwind
    taper = 1.0 - 0.45 * xn ** 1.5
    v[:, 1] *= taper
    v[:, 2] *= 1.0 - 0.3 * xn ** 2
    # flutes: grooves parallel to x (wind), cut across the y-z section
    ang = np.arctan2(v[:, 2] - v[:, 2].mean() * 0.5, v[:, 1])
    fl = 0.5 + 0.5 * np.cos(ang * rng.integers(7, 11) + rng.uniform(0, 6))
    rad = np.hypot(v[:, 1], v[:, 2] - v[:, 2].min())
    k = 1.0 - 0.07 * fl ** 2
    v[:, 1] *= k
    v[:, 2] = v[:, 2].min() + (v[:, 2] - v[:, 2].min()) * k
    v[:, 2] -= v[:, 2].min()
    R = P.rot_z(wind)
    v = v @ np.asarray(R, np.float64).T
    uv = np.stack([(v[:, 0] + 0.45 * v[:, 2]) * 0.8, (v[:, 1] * 0.8 + v[:, 2]) * 0.8], 1)
    return make_mesh(v.astype(np.float32), m.f, uv.astype(np.float32))
