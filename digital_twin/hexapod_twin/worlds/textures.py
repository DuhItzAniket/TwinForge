"""Procedural, seamlessly tileable PBR textures and painted skies (stylised "anime" look).

Everything is generated with numpy/scipy on the unit torus, so every 2D texture tiles
without seams (check with :func:`tile2x2`). Colours are sRGB in [0, 1]; albedo PNGs must be
declared ``colorspace="sRGB"`` (see :func:`pbr_texture_xml`), data maps (normal, ORM) linear.

Building blocks
---------------
* noise: :func:`spectral` (FFT power-law), :func:`fbm` (periodic value-noise octaves),
  :func:`strokes` (anisotropic brush-stroke noise), :func:`voronoi` (F1/F2/cell id),
  :func:`warp`, :func:`blur`, :func:`norm01`
* colour: :func:`ramp` (palette gradient), :func:`soft_bands` (2-4 tone cel steps),
  :func:`hue_drift` (warm/cool hue variation), :func:`mix`
* maps: :func:`normal_map`, :func:`orm_map`, :func:`save_png`, :func:`tile2x2`
* painterly recipes: :func:`paint_ground` (generic two-scale painterly ground),
  :func:`grass_ground`, :func:`dirt_ground`, :func:`rock_surface`, :func:`bark`,
  :func:`concrete_floor`, :func:`painted_blocks`, :func:`wood_planks`,
  :func:`foliage_gradient` (UV strip for canopies / grass blades / flowers)
* sky: :func:`sky_cube` (painted cube map: gradient, sun glow, fluffy cumulus in direction
  space, cirrus; seamless across cube faces), :data:`SKY_STYLES`
* look: :data:`PALETTES` (per-biome colours), :data:`GRADING` (Filament colour-grading presets),
  :func:`grading_flags`

Write maps through :class:`~hexapod_twin.worlds.cache.WorldCache` so they are generated once.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi

VERSION = "4"
Color = Tuple[float, float, float]


# =============================================================================
# Palettes (sRGB 0..1). One dict per biome; world authors may add keys freely.
# =============================================================================
def _hex(s: str) -> Color:
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


PALETTES: Dict[str, Dict[str, object]] = {
    "meadow": {
        "grass": [_hex("33602c"), _hex("4f8636"), _hex("77ab45"), _hex("aecf62")],   # dark -> sunlit
        "grass_cool": _hex("2e6b55"), "grass_warm": _hex("c9c25a"),
        "dirt": [_hex("5a3f2c"), _hex("85603f"), _hex("ad8a5e"), _hex("cfb183")],
        "rock": [_hex("56555f"), _hex("7d7b82"), _hex("a7a49f"), _hex("d6d0c0")],
        "lichen": _hex("b3ad62"),
        "bark": [_hex("3a2a22"), _hex("5c4033"), _hex("7f5f4a"), _hex("a3826a")],
        "leaf": [_hex("1f4a2c"), _hex("2f7a3a"), _hex("5fae45"), _hex("c4e36a")],
        "pine": [_hex("173b32"), _hex("24594a"), _hex("3b7d5c"), _hex("8fbf6f")],
        "blade": [_hex("2b5a26"), _hex("4f9135"), _hex("97c94c"), _hex("dbe98a")],
        "flowers": [_hex("f7f4ea"), _hex("ffd84d"), _hex("f49ac1"), _hex("a98bf0"), _hex("ff8a5c"), _hex("8fd3ff")],
        "far_hill": [_hex("4f8a5c"), _hex("6fa07a"), _hex("9cbfa4")],
    },
    "forest": {
        "grass": [_hex("2a3d22"), _hex("3f5a2b"), _hex("62803c"), _hex("98b357")],
        "leaves": [_hex("4a2f1d"), _hex("7a4c27"), _hex("a8733a"), _hex("d1a35a")],
        "moss": [_hex("26421f"), _hex("3f6b2a"), _hex("6f9a3a"), _hex("a9c95a")],
        "dirt": [_hex("3e2b20"), _hex("5f4331"), _hex("85664b"), _hex("a88a6a")],
        "rock": [_hex("444a52"), _hex("666e74"), _hex("8e9494"), _hex("b9bbb0")],
        "bark": [_hex("2e221c"), _hex("4a372c"), _hex("6b5242"), _hex("8c725f")],
        "leaf": [_hex("1a3d22"), _hex("2b6531"), _hex("4f9a3c"), _hex("a8d45c")],
        "pine": [_hex("12302a"), _hex("1e4d3e"), _hex("2f6f52"), _hex("78a866")],
        "blade": [_hex("223f1f"), _hex("3a6e2c"), _hex("6fa242"), _hex("bcd876")],
        "flowers": [_hex("f2f0e6"), _hex("ffe066"), _hex("c9a7ff")],
        "far_hill": [_hex("2f5a46"), _hex("4a7660"), _hex("7d9e8e")],
    },
    "alpine": {
        "grass": [_hex("3a5230"), _hex("5d7a3e"), _hex("8aa257"), _hex("bccb7f")],
        "gravel": [_hex("54565c"), _hex("7a7c80"), _hex("a2a19c"), _hex("cbc6bb")],
        "rock": [_hex("3f4452"), _hex("646b7a"), _hex("9096a0"), _hex("c9cbcc")],
        "snow": [_hex("b9c7e6"), _hex("d8e2f4"), _hex("f1f5fc"), _hex("ffffff")],
        "bark": [_hex("3a2a22"), _hex("5c4033"), _hex("7f5f4a"), _hex("a3826a")],
        "pine": [_hex("14342e"), _hex("215044"), _hex("33705a"), _hex("7fae7a")],
        "blade": [_hex("3a5530"), _hex("5f803f"), _hex("9cb562"), _hex("d6e09a")],
        "flowers": [_hex("f7f4ea"), _hex("8fb6ff"), _hex("ffd84d")],
        "far_hill": [_hex("5d6e8c"), _hex("8090ad"), _hex("b4c2da")],
    },
    "beach": {
        "sand": [_hex("c9a477"), _hex("dfbf8f"), _hex("efd7a8"), _hex("fbebc8")],
        "wet_sand": [_hex("8d6d4c"), _hex("a4825d"), _hex("b99772"), _hex("cdb08b")],
        "rock": [_hex("4d4a52"), _hex("6f6a6e"), _hex("9a918b"), _hex("c8bba8")],
        "bark": [_hex("5a4334"), _hex("7d6049"), _hex("9e7f63"), _hex("c2a586")],
        "leaf": [_hex("1f5a3a"), _hex("2f8a4a"), _hex("64b84f"), _hex("c8e36a")],
        "blade": [_hex("6b7d3a"), _hex("94a54c"), _hex("c4c76a"), _hex("ece4a0")],
        "flowers": [_hex("ff8fb1"), _hex("ffd84d"), _hex("f7f4ea")],
        "far_hill": [_hex("3f7a6a"), _hex("6aa08e"), _hex("a5c9bd")],
    },
    "desert": {
        "sand": [_hex("b9773f"), _hex("d39a5a"), _hex("e8bd7d"), _hex("f6dca6")],
        "rock": [_hex("7a4433"), _hex("a3604a"), _hex("c98a66"), _hex("e7b98f")],
        "blade": [_hex("7a7a3c"), _hex("a3a052"), _hex("c9c47a"), _hex("e6dfa8")],
        "cactus": [_hex("2f5a3a"), _hex("447a48"), _hex("6c9e5a"), _hex("a6c97a")],
        "far_hill": [_hex("b4705a"), _hex("cf9478"), _hex("e6bca2")],
    },
    "mars": {
        "regolith": [_hex("6a2f1c"), _hex("8f4426"), _hex("b5653a"), _hex("d69462")],
        "rock": [_hex("3f2622"), _hex("5f3a30"), _hex("85574a"), _hex("ad806c")],
        "far_hill": [_hex("8a4a34"), _hex("a7664a"), _hex("c99272")],
    },
    "lab": {
        "concrete": [_hex("8b8e92"), _hex("a3a6aa"), _hex("bcbec0"), _hex("d4d4d2")],
        "wall": [_hex("d9d7cf"), _hex("e6e3da"), _hex("efece4"), _hex("f7f5ef")],
        "wall_band": _hex("2c4a6e"),
        "wood": [_hex("7a5232"), _hex("9a6b42"), _hex("b98a58"), _hex("d6ad78")],
        "safety": _hex("f2c230"),
    },
}


# =============================================================================
# Colour grading presets (filament.* custom flags). Use grading_flags(name, **overrides).
# =============================================================================
GRADING: Dict[str, Dict[str, object]] = {
    # soft bright day, the reference "anime meadow" look
    "anime_day": {
        "filament.cg.tone_mapping": "filmic", "filament.cg.exposure": 0.0,
        "filament.cg.vibrance": 1.20, "filament.cg.saturation": 1.05, "filament.cg.contrast": 1.0,
        "filament.cg.temperature": 0.06, "filament.cg.tint": 0.0,
        "filament.bloom.enabled": 1, "filament.bloom.strength": 0.10,
        "filament.vignette.enabled": 1, "filament.vignette.midpoint": 0.62,
        "filament.shadows.type": "pcss", "filament.ao.enabled": 1,
        "filament.fog.enabled": 1, "filament.fog.distance": 25.0, "filament.fog.density": 0.0022,
        "filament.fog.cut_off_distance": 450.0, "filament.fog.maximum_opacity": 0.8, "filament.fog.height": 6.0, "filament.fog.height_falloff": 0.05,
    },
    "golden_hour": {
        "filament.cg.tone_mapping": "filmic", "filament.cg.vibrance": 1.35, "filament.cg.saturation": 1.12,
        "filament.cg.contrast": 1.02, "filament.cg.temperature": 0.22, "filament.cg.tint": 0.04,
        "filament.bloom.enabled": 1, "filament.bloom.strength": 0.16,
        "filament.vignette.enabled": 1, "filament.vignette.midpoint": 0.58,
        "filament.shadows.type": "pcss", "filament.ao.enabled": 1,
        "filament.fog.enabled": 1, "filament.fog.distance": 20.0, "filament.fog.density": 0.004,
        "filament.fog.cut_off_distance": 450.0, "filament.fog.maximum_opacity": 0.85, "filament.fog.height": 8.0, "filament.fog.height_falloff": 0.04,
    },
    "misty_forest": {
        "filament.cg.tone_mapping": "filmic", "filament.cg.vibrance": 1.25, "filament.cg.saturation": 1.06,
        "filament.cg.contrast": 0.97, "filament.cg.temperature": 0.05,
        "filament.bloom.enabled": 1, "filament.bloom.strength": 0.14,
        "filament.vignette.enabled": 1, "filament.vignette.midpoint": 0.55,
        "filament.shadows.type": "pcss", "filament.ao.enabled": 1,
        "filament.fog.enabled": 1, "filament.fog.distance": 6.0, "filament.fog.density": 0.012,
        "filament.fog.cut_off_distance": 450.0, "filament.fog.maximum_opacity": 0.9, "filament.fog.height": 4.0, "filament.fog.height_falloff": 0.12,
    },
    "crisp_alpine": {
        "filament.cg.tone_mapping": "filmic", "filament.cg.vibrance": 1.22, "filament.cg.saturation": 1.05,
        "filament.cg.contrast": 1.04, "filament.cg.temperature": -0.04,
        "filament.bloom.enabled": 1, "filament.bloom.strength": 0.09,
        "filament.vignette.enabled": 1, "filament.vignette.midpoint": 0.62,
        "filament.shadows.type": "pcss", "filament.ao.enabled": 1,
        "filament.fog.enabled": 1, "filament.fog.distance": 30.0, "filament.fog.density": 0.0025,
        "filament.fog.cut_off_distance": 450.0, "filament.fog.maximum_opacity": 0.75, "filament.fog.height": 20.0, "filament.fog.height_falloff": 0.02,
    },
    "hazy_desert": {
        "filament.cg.tone_mapping": "filmic", "filament.cg.vibrance": 1.2, "filament.cg.saturation": 1.08,
        "filament.cg.contrast": 1.02, "filament.cg.temperature": 0.18,
        "filament.bloom.enabled": 1, "filament.bloom.strength": 0.13,
        "filament.vignette.enabled": 1, "filament.vignette.midpoint": 0.6,
        "filament.shadows.type": "pcss", "filament.ao.enabled": 1,
        "filament.fog.enabled": 1, "filament.fog.distance": 25.0, "filament.fog.density": 0.004,
        "filament.fog.cut_off_distance": 450.0, "filament.fog.maximum_opacity": 0.8, "filament.fog.height": 6.0, "filament.fog.height_falloff": 0.03,
    },
    "dusty_mars": {
        "filament.cg.tone_mapping": "filmic", "filament.cg.vibrance": 1.15, "filament.cg.saturation": 1.05,
        "filament.cg.contrast": 1.0, "filament.cg.temperature": 0.12,
        "filament.bloom.enabled": 1, "filament.bloom.strength": 0.10,
        "filament.vignette.enabled": 1, "filament.vignette.midpoint": 0.58,
        "filament.shadows.type": "pcss", "filament.ao.enabled": 1,
        "filament.fog.enabled": 1, "filament.fog.distance": 20.0, "filament.fog.density": 0.005,
        "filament.fog.cut_off_distance": 450.0, "filament.fog.maximum_opacity": 0.85, "filament.fog.height": 6.0, "filament.fog.height_falloff": 0.03,
    },
    "indoor": {
        "filament.cg.tone_mapping": "filmic", "filament.cg.vibrance": 1.15, "filament.cg.saturation": 1.05,
        "filament.cg.contrast": 1.0, "filament.cg.temperature": 0.03,
        "filament.bloom.enabled": 1, "filament.bloom.strength": 0.08,
        "filament.vignette.enabled": 1, "filament.vignette.midpoint": 0.62,
        "filament.shadows.type": "pcss", "filament.ao.enabled": 1,
        "filament.fog.enabled": 0,
    },
}


def grading_flags(preset: str, fog_rgb: Optional[Color] = None, **overrides) -> Dict[str, object]:
    """Filament flag dict for a :data:`GRADING` preset. Keyword overrides use short names with
    dots replaced by underscores, e.g. ``grading_flags("anime_day", cg_exposure=-0.2, fog_density=0.004)``."""
    d = dict(GRADING[preset])
    if fog_rgb is not None:
        d["filament.fog.color"] = tuple(fog_rgb)
    for k, v in overrides.items():
        key = "filament." + k.replace("__", "#").replace("_", ".", 1).replace("#", "_")
        # cg_tone_mapping -> filament.cg.tone_mapping ; fog_maximum_opacity -> filament.fog.maximum_opacity
        d[key] = v
    return d


# =============================================================================
# Noise (all periodic on the unit square)
# =============================================================================
def _freqs(n: int):
    k = sfft.fftfreq(n) * n
    KX, KY = np.meshgrid(k, k)
    return KX.astype(np.float32), KY.astype(np.float32)


def norm01(a: np.ndarray, lo_q: float = 0.0, hi_q: float = 1.0) -> np.ndarray:
    """Rescale to [0, 1] (optionally between quantiles, clipped)."""
    a = np.asarray(a, np.float32)
    lo = np.quantile(a, lo_q) if lo_q > 0 else a.min()
    hi = np.quantile(a, hi_q) if hi_q < 1 else a.max()
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def spectral(n: int, beta: float = 2.0, seed: int = 0, kmin: float = 1.0, kmax: Optional[float] = None,
             aniso: float = 1.0, angle: float = 0.0) -> np.ndarray:
    """Periodic Gaussian noise with power spectrum ~ k^-beta between kmin..kmax cycles per tile.

    ``aniso`` > 1 stretches features along ``angle`` (radians) -> brush-stroke look."""
    rng = np.random.default_rng(seed)
    KX, KY = _freqs(n)
    if aniso != 1.0:
        c, s = math.cos(angle), math.sin(angle)
        u = c * KX + s * KY
        v = -s * KX + c * KY
        k = np.sqrt((u / aniso) ** 2 + (v * 1.0) ** 2)
    else:
        k = np.hypot(KX, KY)
    kmax = kmax or n / 2
    amp = np.where((k >= kmin * 0.999) & (k <= kmax), np.maximum(k, 1e-6) ** (-beta / 2.0), 0.0).astype(np.float32)
    w = rng.standard_normal((n, n)).astype(np.float32)
    out = sfft.ifft2(sfft.fft2(w) * amp).real.astype(np.float32)
    s = out.std()
    return out / s if s > 0 else out


def fbm(n: int, octaves: int = 6, base: int = 4, persistence: float = 0.5, seed: int = 0) -> np.ndarray:
    """Periodic value-noise fBm in ~[0, 1] (``base`` lattice cells per tile at the first octave)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((n, n), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        g = base * 2 ** o
        if g > n // 2:
            break
        lat = rng.random((g, g)).astype(np.float32)
        acc += amp * ndi.zoom(lat, n / g, order=3, mode="grid-wrap", grid_mode=True)[:n, :n]
        tot += amp
        amp *= persistence
    return np.clip(acc / tot, 0, 1)


def strokes(n: int, seed: int = 0, scale: float = 24.0, length: float = 5.0, directions: int = 3,
            jitter: float = 0.6) -> np.ndarray:
    """Painterly brush-stroke noise: a sum of anisotropic spectral noises in a few directions
    (elongated blobs), std ~1. ``scale`` = strokes per tile across, ``length`` = elongation."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((n, n), np.float32)
    for d in range(directions):
        ang = (d / directions) * math.pi + rng.uniform(-jitter, jitter)
        acc += spectral(n, beta=1.6, seed=seed * 7 + d, kmin=scale * 0.5, kmax=scale * 3.0,
                        aniso=length, angle=ang)
    return acc / max(acc.std(), 1e-6)


def voronoi(n: int, cells: int = 16, seed: int = 0, jitter: float = 0.9):
    """Periodic Voronoi: returns (F1, F2, cell_id) with distances in cell units."""
    rng = np.random.default_rng(seed)
    pts = (np.arange(cells)[:, None, None] * 0 + np.stack(np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij"), -1)
           + 0.5 + jitter * (rng.random((cells, cells, 2)) - 0.5)).astype(np.float32)   # (i, j, [x, y]) in cell units
    ids = rng.permutation(cells * cells).reshape(cells, cells)
    c = (np.arange(n, dtype=np.float32) + 0.5) * cells / n
    X, Y = np.meshgrid(c, c)                                  # pixel in cell units, row = y
    cx, cy = np.floor(X).astype(int), np.floor(Y).astype(int)
    f1 = np.full((n, n), 1e9, np.float32)
    f2 = np.full((n, n), 1e9, np.float32)
    cid = np.zeros((n, n), np.int32)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ix, iy = cx + di, cy + dj
            wx, wy = ix % cells, iy % cells
            px = pts[wx, wy, 0] + (ix - wx) - X
            py = pts[wx, wy, 1] + (iy - wy) - Y
            dist = px * px + py * py                     # squared; sqrt at the end
            closer = dist < f1
            f2 = np.where(closer, f1, np.minimum(f2, dist))
            cid = np.where(closer, ids[wx, wy], cid)
            f1 = np.where(closer, dist, f1)
    return np.sqrt(f1), np.sqrt(f2), cid


def warp(img: np.ndarray, dx: np.ndarray, dy: np.ndarray, amount: float) -> np.ndarray:
    """Periodic domain warp: sample ``img`` at (x + amount*dx, y + amount*dy) (amount in pixels)."""
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    coords = [yy + amount * dy, xx + amount * dx]
    if img.ndim == 2:
        return ndi.map_coordinates(img, coords, order=1, mode="grid-wrap").astype(np.float32)
    return np.stack([ndi.map_coordinates(img[..., c], coords, order=1, mode="grid-wrap")
                     for c in range(img.shape[2])], -1).astype(np.float32)


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if img.ndim == 3:
        return ndi.gaussian_filter(img, (sigma, sigma, 0), mode="wrap")
    return ndi.gaussian_filter(img, sigma, mode="wrap")


# =============================================================================
# Colour
# =============================================================================
def mix(a, b, t):
    t = np.asarray(t, np.float32)
    if t.ndim and np.ndim(a) and t.shape[-1:] != (3,):
        t = t[..., None]
    return np.asarray(a, np.float32) * (1 - t) + np.asarray(b, np.float32) * t


def soft_bands(t: np.ndarray, levels: int = 3, softness: float = 0.35) -> np.ndarray:
    """Soft posterisation into ``levels`` value bands (anime tone ramps). softness 1 = linear."""
    t = np.clip(t, 0, 1) * levels
    q = np.floor(np.minimum(t, levels - 1e-4))
    fr = t - q
    s = max(softness, 1e-3)
    step = np.clip((fr - (0.5 - s / 2)) / s, 0, 1)
    step = step * step * (3 - 2 * step)
    return ((q + step) / levels).astype(np.float32)


def ramp(t: np.ndarray, stops: Sequence[Color], positions: Optional[Sequence[float]] = None) -> np.ndarray:
    """Map scalar field t in [0, 1] through a colour gradient -> (..., 3)."""
    stops = np.asarray(stops, np.float32)
    k = len(stops)
    pos = np.linspace(0, 1, k) if positions is None else np.asarray(positions, np.float32)
    t = np.clip(np.asarray(t, np.float32), 0, 1)
    out = np.empty(t.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, pos, stops[:, c])
    return out


def hue_drift(rgb: np.ndarray, field: np.ndarray, warm: Color = (0.06, 0.035, -0.05),
              cool: Color = (-0.04, 0.0, 0.05)) -> np.ndarray:
    """Shift colours towards warm (field > 0) or cool (field < 0); field ~ N(0, 1) scaled by the caller."""
    f_ = np.asarray(field, np.float32)[..., None]
    w = np.asarray(warm, np.float32)
    c = np.asarray(cool, np.float32)
    return np.clip(rgb + np.where(f_ > 0, f_ * w, -f_ * c), 0, 1)


def scale_color(c: Color, k: float) -> Color:
    return tuple(min(1.0, x * k) for x in c)


# =============================================================================
# Maps + I/O
# =============================================================================
def normal_map(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Tangent-space normal map (uint8 RGB, OpenGL +Y convention) from a periodic height field.
    ``strength`` scales the slopes; height in [0, 1] over one texture tile."""
    h = np.asarray(height, np.float32)
    n = h.shape[0]
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * strength * n / 256.0
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * strength * n / 256.0
    nz = np.ones_like(h)
    # image rows go down = -v, so +y slope uses -gy
    v = np.stack([-gx, gy, nz], -1)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return ((v * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8)


def orm_map(occlusion: np.ndarray, roughness: np.ndarray, metallic=0.0) -> np.ndarray:
    """Packed [occlusion, roughness, metallic] uint8 RGB."""
    o = np.clip(np.asarray(occlusion, np.float32), 0, 1)
    r = np.clip(np.broadcast_to(np.asarray(roughness, np.float32), o.shape), 0, 1)
    m = np.clip(np.broadcast_to(np.asarray(metallic, np.float32), o.shape), 0, 1)
    return (np.stack([o, r, m], -1) * 255 + 0.5).astype(np.uint8)


def to_u8(rgb: np.ndarray) -> np.ndarray:
    if rgb.dtype == np.uint8:
        return rgb
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def save_png(path, arr: np.ndarray, compress: int = 1) -> None:
    from PIL import Image
    Image.fromarray(to_u8(arr)).save(str(path), compress_level=compress)


def tile2x2(img: np.ndarray) -> np.ndarray:
    """2 x 2 tiling of a texture, for checking seams by eye."""
    return np.concatenate([np.concatenate([img, img], 1)] * 2, 0)


def pbr_texture_xml(prefix: str, files: Dict[str, Path]) -> str:
    """<texture> lines for a material set saved by :func:`save_material`:
    ``{prefix}_rgb`` (sRGB), ``{prefix}_n`` (linear normal), ``{prefix}_orm`` (linear)."""
    from .base import texture_xml
    out = [texture_xml(f"{prefix}_rgb", files["albedo"], colorspace="sRGB")]
    if "normal" in files:
        out.append(texture_xml(f"{prefix}_n", files["normal"], colorspace="linear"))
    if "orm" in files:
        out.append(texture_xml(f"{prefix}_orm", files["orm"], colorspace="linear"))
    return "\n    ".join(out)


def save_material(cache, prefix: str, make_maps, normal_strength: float = 2.0) -> Dict[str, Path]:
    """Generate (once) and cache albedo/normal/ORM PNGs for a material.

    ``make_maps()`` returns dict(albedo=(n,n,3) float, height=(n,n) float [0..1],
    rough=(n,n) or float, ao=(n,n) optional). Returns {"albedo", "normal", "orm"} paths."""
    names = {"albedo": f"{prefix}_rgb.png", "normal": f"{prefix}_n.png", "orm": f"{prefix}_orm.png"}
    if all(cache._lookup(v) is not None for v in names.values()):
        return {k: cache.path(v) for k, v in names.items()}
    maps = make_maps()
    out = {}
    out["albedo"] = cache.file(names["albedo"], lambda p: save_png(p, maps["albedo"]))
    out["normal"] = cache.file(names["normal"], lambda p: save_png(p, normal_map(maps["height"], normal_strength)))
    ao = maps.get("ao")
    if ao is None:
        ao = 0.55 + 0.45 * norm01(blur(maps["height"], 2.0))
    out["orm"] = cache.file(names["orm"], lambda p: save_png(p, orm_map(ao, maps.get("rough", 0.85),
                                                                        maps.get("metal", 0.0))))
    return out


# =============================================================================
# Painterly recipes
# =============================================================================
def paint_ground(n: int, stops: Sequence[Color], seed: int = 0, *, macro_cells: int = 3, stroke_scale: float = 22.0,
                 stroke_len: float = 4.0, fine_scale: float = 90.0, bands: int = 3, softness: float = 0.45,
                 hue: float = 0.9, warm: Color = (0.07, 0.05, -0.05), cool: Color = (-0.05, 0.01, 0.05),
                 contrast: float = 1.0, speckle: float = 0.0, speckle_colors: Sequence[Color] = ()) -> Dict[str, np.ndarray]:
    """Generic two-scale painterly ground (grass, sand, dirt, regolith, snow...).

    macro colour patches (``macro_cells`` per tile) + brush strokes (``stroke_scale``) + fine
    grain (``fine_scale``), mapped through a ``bands``-step soft tone ramp of ``stops`` (dark ->
    light), with warm/cool hue drift. Returns dict(albedo, height, rough)."""
    macro = norm01(fbm(n, octaves=3, base=macro_cells, seed=seed + 1))
    st = strokes(n, seed=seed + 2, scale=stroke_scale, length=stroke_len)
    fine = spectral(n, beta=1.2, seed=seed + 3, kmin=fine_scale * 0.5, kmax=fine_scale * 3)
    v = 0.55 * (macro - 0.5) * 2 + 0.30 * np.tanh(st * 0.7) + 0.15 * np.tanh(fine * 0.8)
    v = norm01(v * contrast, 0.01, 0.99)
    tone = soft_bands(v, bands, softness)
    tone = 0.75 * tone + 0.25 * v                       # keep some of the continuous paint
    rgb = ramp(tone, stops)
    hfield = spectral(n, beta=2.2, seed=seed + 4, kmin=macro_cells, kmax=n / 4)
    rgb = hue_drift(rgb, hue * 0.8 * np.tanh(hfield * 0.8), warm, cool)
    if speckle > 0 and speckle_colors:
        f1, f2, cid = voronoi(n, cells=int(fine_scale * 1.2), seed=seed + 5, jitter=1.0)
        rng = np.random.default_rng(seed + 6)
        pick = rng.random(cid.max() + 1) < speckle
        col_idx = rng.integers(0, len(speckle_colors), cid.max() + 1)
        dot = (f1 < 0.18) & pick[cid]
        cols = np.asarray(speckle_colors, np.float32)[col_idx[cid]]
        a = (np.clip((0.18 - f1) / 0.06, 0, 1) * dot)[..., None]
        rgb = rgb * (1 - a) + cols * a
    height = norm01(0.5 * norm01(st) + 0.3 * norm01(fine) + 0.2 * macro)
    rough = 0.80 + 0.15 * (1 - v)
    return {"albedo": rgb.astype(np.float32), "height": height, "rough": rough}


def grass_ground(n: int = 2048, pal: Optional[dict] = None, seed: int = 0, flowers: float = 0.02) -> Dict[str, np.ndarray]:
    """Meadow ground seen from above: lush painted greens, blade strokes, tiny flower specks."""
    pal = pal or PALETTES["meadow"]
    base = paint_ground(n, pal["grass"], seed, macro_cells=3, stroke_scale=26.0, stroke_len=5.0, fine_scale=110.0,
                        bands=4, softness=0.5, hue=1.0, warm=(0.10, 0.07, -0.04), cool=(-0.06, 0.0, 0.05),
                        speckle=flowers, speckle_colors=pal.get("flowers", ()))
    # short vertical blade marks (anisotropic, fine) for close-ups
    blades = spectral(n, beta=1.0, seed=seed + 11, kmin=140, kmax=420, aniso=6.0, angle=math.pi / 2)
    b = np.tanh(blades * 0.6)[..., None]
    base["albedo"] = np.clip(base["albedo"] * (1 + 0.10 * b), 0, 1)
    base["height"] = norm01(0.6 * base["height"] + 0.4 * norm01(blades))
    base["rough"] = 0.88 + 0.08 * norm01(blades)
    return base


def dirt_ground(n: int = 1024, stops: Optional[Sequence[Color]] = None, seed: int = 0,
                pebbles: float = 0.18, cells: int = 64) -> Dict[str, np.ndarray]:
    """Warm painted dirt: soft macro patches, scuffed strokes, small scattered pebbles (Voronoi)."""
    stops = stops or PALETTES["meadow"]["dirt"]
    base = paint_ground(n, stops, seed, macro_cells=3, stroke_scale=18.0, stroke_len=3.0, fine_scale=120.0,
                        bands=3, softness=0.55, hue=0.7)
    f1, f2, cid = voronoi(n, cells=cells, seed=seed + 7, jitter=0.95)
    rng = np.random.default_rng(seed + 8)
    pick = (rng.random(cid.max() + 1) < pebbles)[cid]
    size = rng.uniform(0.18, 0.38, cid.max() + 1).astype(np.float32)[cid]
    peb = np.clip((size - f1) / 0.07, 0, 1) * pick
    shade = rng.random(cid.max() + 1).astype(np.float32)[cid]
    pcol = ramp(0.45 + 0.5 * shade, stops)
    top = np.clip(1 - f1 / np.maximum(size, 1e-3), 0, 1)[..., None]          # lit top of the pebble
    a = peb[..., None]
    rgb = base["albedo"] * (1 - a) + pcol * (0.85 + 0.3 * top) * a
    # soft contact shadow around pebbles
    ring = np.clip((size + 0.08 - f1) / 0.08, 0, 1) * (1 - peb) * pick
    rgb *= (1 - 0.18 * ring)[..., None]
    height = norm01(0.6 * base["height"] + 0.6 * peb * top[..., 0])
    return {"albedo": rgb, "height": height, "rough": 0.92 - 0.12 * peb}


def rock_surface(n: int = 1024, stops: Optional[Sequence[Color]] = None, seed: int = 0,
                 lichen: Optional[Color] = None, lichen_amount: float = 0.18, strata: float = 0.3) -> Dict[str, np.ndarray]:
    """Stylised rock: faceted Voronoi planes, soft strata, cool shadows / warm lights, lichen spots."""
    stops = stops or PALETTES["meadow"]["rock"]
    f1, f2, cid = voronoi(n, cells=9, seed=seed + 1, jitter=0.9)
    rng = np.random.default_rng(seed + 2)
    facet = rng.random(cid.max() + 1).astype(np.float32)[cid]
    edges = np.clip(1 - (f2 - f1) / 0.06, 0, 1)
    st = strokes(n, seed=seed + 3, scale=14.0, length=3.0, directions=2)
    yy = np.linspace(0, 1, n, endpoint=False, dtype=np.float32)[:, None]
    layer = np.sin(2 * np.pi * (6 * yy + 0.25 * np.tanh(spectral(n, 2.5, seed + 4, 1, 8)))) * strata
    v = norm01(0.45 * facet + 0.25 * np.tanh(st * 0.5) + 0.2 * layer - 0.35 * edges, 0.01, 0.99)
    tone = 0.7 * soft_bands(v, 3, 0.4) + 0.3 * v
    rgb = ramp(tone, stops)
    rgb = hue_drift(rgb, 0.8 * np.tanh(spectral(n, 2.5, seed + 5, 1, 16)), (0.06, 0.04, -0.02), (-0.03, -0.01, 0.06))
    if lichen is not None and lichen_amount > 0:
        lm = norm01(fbm(n, 4, 6, seed=seed + 6))
        spots = np.clip((lm - (1 - lichen_amount)) / 0.06, 0, 1)
        speck = norm01(spectral(n, 1.0, seed + 7, 60, 300)) > 0.45
        a = (spots * (0.6 + 0.4 * speck))[..., None]
        rgb = rgb * (1 - a) + np.asarray(lichen, np.float32) * (0.8 + 0.3 * tone[..., None]) * a
    height = norm01(0.5 * facet + 0.3 * norm01(st) - 0.5 * edges + 0.15 * layer)
    return {"albedo": rgb, "height": height, "rough": 0.72 + 0.2 * (1 - v)}


def bark(n: int = 512, stops: Optional[Sequence[Color]] = None, seed: int = 0, moss: Optional[Color] = None) -> Dict[str, np.ndarray]:
    """Painted bark (tile: u around the trunk, v along it): vertical ridges and dark crevices."""
    stops = stops or PALETTES["meadow"]["bark"]
    ridges = spectral(n, beta=1.4, seed=seed + 1, kmin=6, kmax=60, aniso=7.0, angle=math.pi / 2)
    fine = spectral(n, beta=1.0, seed=seed + 2, kmin=40, kmax=200, aniso=3.0, angle=math.pi / 2)
    v = norm01(np.tanh(ridges * 0.8) + 0.3 * np.tanh(fine), 0.01, 0.99)
    tone = 0.75 * soft_bands(v, 3, 0.35) + 0.25 * v
    rgb = ramp(tone, stops)
    rgb = hue_drift(rgb, 0.6 * np.tanh(spectral(n, 2.0, seed + 3, 1, 6)), (0.05, 0.03, -0.02), (-0.02, 0.0, 0.03))
    if moss is not None:
        mm = norm01(fbm(n, 3, 3, seed=seed + 4))
        a = np.clip((mm - 0.62) / 0.1, 0, 1)[..., None] * 0.8
        rgb = rgb * (1 - a) + np.asarray(moss, np.float32) * a
    return {"albedo": rgb, "height": v, "rough": 0.9}


def concrete_floor(n: int = 2048, stops: Optional[Sequence[Color]] = None, seed: int = 0, joints: int = 2) -> Dict[str, np.ndarray]:
    """Polished concrete: soft mottling, trowel swirls, aggregate specks and ``joints`` x ``joints``
    saw-cut joints per tile (put joints on the tile edges so the grid tiles cleanly)."""
    stops = stops or PALETTES["lab"]["concrete"]
    mott = norm01(fbm(n, 5, 4, seed=seed + 1))
    swirl = strokes(n, seed=seed + 2, scale=10.0, length=3.0, directions=3)
    agg = spectral(n, beta=0.3, seed=seed + 3, kmin=n / 10, kmax=n / 2.2)
    v = norm01(0.6 * mott + 0.25 * np.tanh(swirl * 0.5) + 0.04 * np.tanh(agg), 0.01, 0.99)
    rgb = ramp(0.45 + 0.3 * v, stops)
    speck = (agg > 2.4)[..., None]
    rgb = np.where(speck, rgb * 0.78, rgb)
    rgb = np.where((agg < -2.6)[..., None], np.minimum(rgb * 1.12, 1), rgb)
    # saw-cut joints along tile edges and at 1/joints
    c = (np.arange(n) % (n // joints)).astype(np.float32)
    d = np.minimum(c, n // joints - c)
    line = np.clip(1 - d / 2.5, 0, 1)
    J = np.maximum(line[None, :], line[:, None])
    rgb *= (1 - 0.45 * J)[..., None]
    rough = 0.32 + 0.25 * (1 - mott) + 0.3 * J
    height = norm01(0.2 * mott + 0.1 * norm01(agg) - 1.0 * J)
    return {"albedo": rgb, "height": height, "rough": rough}


def painted_blocks(n: int = 1024, base: Color = (0.9, 0.89, 0.85), seed: int = 0, rows: int = 8, cols: int = 4,
                   mortar: float = 0.010) -> Dict[str, np.ndarray]:
    """Painted concrete-block wall, running bond, ``rows`` x ``cols`` blocks per tile."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    r = np.floor(yy * rows)
    off = (r % 2) * 0.5 / cols
    bx = (xx + off) * cols
    fy = yy * rows - r
    fx = bx - np.floor(bx)
    mort = np.clip(1 - np.minimum(np.minimum(fx, 1 - fx) * n / cols, np.minimum(fy, 1 - fy) * n / rows) / (mortar * n), 0, 1)
    rng = np.random.default_rng(seed)
    bid = (r * cols * 2 + np.floor(bx)).astype(int) % 997
    tint = rng.normal(0, 1, 997).astype(np.float32)[bid]
    mott = norm01(fbm(n, 5, 8, seed=seed + 1))
    rgb = np.asarray(base, np.float32) * (0.95 + 0.04 * tint[..., None] * 0.5 + 0.06 * (mott[..., None] - 0.5))
    rgb *= (1 - 0.22 * mort)[..., None]
    height = norm01(0.15 * mott - mort)
    return {"albedo": np.clip(rgb, 0, 1), "height": height, "rough": 0.7 + 0.15 * mort}


def wood_planks(n: int = 1024, stops: Optional[Sequence[Color]] = None, seed: int = 0, planks: int = 5) -> Dict[str, np.ndarray]:
    """Crate planks along u with grain, knots and dark gaps (tile = planks across v)."""
    stops = stops or PALETTES["lab"]["wood"]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    p = np.floor(yy * planks)
    fy = yy * planks - p
    rng = np.random.default_rng(seed)
    ptone = rng.random(planks).astype(np.float32)[p.astype(int)]
    grain = spectral(n, beta=2.4, seed=seed + 1, kmin=2, kmax=60, aniso=10.0, angle=0.0)
    fine = spectral(n, beta=1.2, seed=seed + 2, kmin=30, kmax=160, aniso=14.0, angle=0.0)
    rings = np.sin(grain * 3.0) * 0.5 + 0.5
    v = norm01(0.45 * ptone + 0.35 * rings + 0.1 * np.tanh(fine * 0.5), 0.01, 0.99)
    rgb = ramp(0.25 + 0.6 * (0.7 * soft_bands(v, 3, 0.6) + 0.3 * v), stops)
    gap = np.clip(1 - np.minimum(fy, 1 - fy) * n / planks / 3.0, 0, 1)
    rgb *= (1 - 0.6 * gap)[..., None]
    return {"albedo": rgb, "height": norm01(0.3 * v - gap), "rough": 0.75}


def foliage_gradient(stops: Sequence[Color], variants: int = 8, width: int = 32, height: int = 256, seed: int = 0,
                     hue: float = 0.9, bands: int = 3, softness: float = 0.45, noise: float = 0.18,
                     warm: Color = (0.10, 0.06, -0.05), cool: Color = (-0.05, 0.0, 0.06)) -> np.ndarray:
    """UV gradient strip for foliage meshes (props.py assigns u = variant column, v = height).

    Column block k (k = 0..variants-1) holds one hue variant; within it the colour runs from
    ``stops[0]`` at v = 0 (bottom/interior, image row 0: MuJoCo maps v = 0 to the first row) to
    ``stops[-1]`` at v = 1 (sunlit top),
    with soft anime tone bands and a little painterly noise. Returns float RGB (height, width*variants, 3)."""
    rng = np.random.default_rng(seed)
    W = width * variants
    v = np.linspace(1, 0, height, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
    nz = rng.standard_normal((height // 8 + 1, W // 4 + 1)).astype(np.float32)
    nz = ndi.zoom(nz, (height / nz.shape[0], W / nz.shape[1]), order=1)[:height, :W]
    t = np.clip(v + noise * nz * 0.3, 0, 1)
    t = 0.7 * soft_bands(t, bands, softness) + 0.3 * t
    rgb = ramp(t, stops)
    shifts = rng.uniform(-1, 1, variants).astype(np.float32)
    col = np.repeat(shifts, width)[None, :] * np.ones((height, 1), np.float32)
    rgb = hue_drift(rgb, hue * col, warm, cool)
    bright = np.repeat(rng.uniform(0.92, 1.08, variants).astype(np.float32), width)[None, :, None]
    # MuJoCo samples v = 0 at image row 0 (verified on grass blades), so flip: row 0 = v 0 = dark bottom
    return np.clip(rgb * bright, 0, 1)[::-1].copy()


# =============================================================================
# Painted sky cube map
# =============================================================================
SKY_STYLES: Dict[str, Dict[str, object]] = {
    "meadow": dict(zenith=_hex("2a62c9"), mid=_hex("5b95e6"), horizon=_hex("cfe3f2"), horizon_warm=_hex("f3e7cf"),
                   ground=_hex("8aa88a"), sun_az=35.0, sun_el=48.0, sun_rgb=_hex("fff4d6"), glow=0.35,
                   cloud_lit=_hex("ffffff"), cloud_mid=_hex("e9ecf7"), cloud_shadow=_hex("a9b0d6"),
                   cloud_rim=_hex("fff6e0"), cumulus=9, cumulus_scale=1.0, cirrus=0.35, puffs=0.45, seed=3),
    "forest": dict(zenith=_hex("3f78c2"), mid=_hex("7aa9d8"), horizon=_hex("d6e6e6"), horizon_warm=_hex("e9ead2"),
                   ground=_hex("51704e"), sun_az=40.0, sun_el=42.0, sun_rgb=_hex("fff0cf"), glow=0.35,
                   cloud_lit=_hex("fbfbf6"), cloud_mid=_hex("e1e6ea"), cloud_shadow=_hex("9fa9c4"),
                   cloud_rim=_hex("fff1d8"), cumulus=7, cumulus_scale=0.9, cirrus=0.25, puffs=0.3, seed=5),
    "alpine": dict(zenith=_hex("1f4fb8"), mid=_hex("4a86e0"), horizon=_hex("cde0f5"), horizon_warm=_hex("e6ecf5"),
                   ground=_hex("8e97a6"), sun_az=210.0, sun_el=38.0, sun_rgb=_hex("fff8ea"), glow=0.3,
                   cloud_lit=_hex("ffffff"), cloud_mid=_hex("e6ebf5"), cloud_shadow=_hex("9aa6cf"),
                   cloud_rim=_hex("ffffff"), cumulus=6, cumulus_scale=0.8, cirrus=0.55, puffs=0.25, seed=7),
    "beach": dict(zenith=_hex("2f6cc4"), mid=_hex("6aa0dc"), horizon=_hex("f6d9b5"), horizon_warm=_hex("ffc48f"),
                  ground=_hex("9ab5c0"), sun_az=250.0, sun_el=16.0, sun_rgb=_hex("ffd49a"), glow=0.75,
                  cloud_lit=_hex("fff1dc"), cloud_mid=_hex("f3d7c9"), cloud_shadow=_hex("a99ac4"),
                  cloud_rim=_hex("ffd59e"), cumulus=8, cumulus_scale=1.0, cirrus=0.45, puffs=0.35, seed=11),
    "desert": dict(zenith=_hex("3a78c9"), mid=_hex("86b2de"), horizon=_hex("f0e2c8"), horizon_warm=_hex("f6dcb2"),
                   ground=_hex("c9a47a"), sun_az=140.0, sun_el=58.0, sun_rgb=_hex("fff3dc"), glow=0.45,
                   cloud_lit=_hex("ffffff"), cloud_mid=_hex("f1ece6"), cloud_shadow=_hex("bdb4c6"),
                   cloud_rim=_hex("fff3e0"), cumulus=3, cumulus_scale=0.7, cirrus=0.4, puffs=0.12, seed=13),
    "mars": dict(zenith=_hex("8a6a55"), mid=_hex("c4946a"), horizon=_hex("e6bd8f"), horizon_warm=_hex("f0caa0"),
                 ground=_hex("a5633f"), sun_az=120.0, sun_el=30.0, sun_rgb=_hex("f2f2ff"), glow=0.5,
                 cloud_lit=_hex("f3dcc3"), cloud_mid=_hex("e0bf9f"), cloud_shadow=_hex("b88f78"),
                 cloud_rim=_hex("f6e4d0"), cumulus=0, cumulus_scale=0.6, cirrus=0.25, puffs=0.0, seed=17),
}

# cube face -> direction for face pixel (s from column, t from row, both in [-1, 1]).
# Verified with the classic renderer (fileright/left/up/down/front/back attributes).
_FACE_DIRS = {
    "right": lambda s, t: (np.ones_like(s), s, -t),
    "left": lambda s, t: (-np.ones_like(s), -s, -t),
    "back": lambda s, t: (-s, np.ones_like(s), -t),       # +y
    "front": lambda s, t: (s, -np.ones_like(s), -t),      # -y
    "up": lambda s, t: (s, -t, np.ones_like(s)),
    "down": lambda s, t: (s, t, -np.ones_like(s)),
}
CUBE_FACES = tuple(_FACE_DIRS)


def _face_dirs(face: str, n: int):
    c = (np.arange(n, dtype=np.float32) + 0.5) / n * 2 - 1
    S, T = np.meshgrid(c, c)
    x, y, z = _FACE_DIRS[face](S, T)
    L = np.sqrt(x * x + y * y + z * z)
    return x / L, y / L, z / L


def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _cumulus_panorama(style: dict, W: int, el_max: float, seed: int):
    """Rasterise fluffy cumulus (sphere-impostor puffs with cel-shaded lighting) into an
    (az, el) panorama RGBA, az in [0, 360), el in [-2, el_max] degrees."""
    rng = np.random.default_rng(seed)
    el_min = -2.0
    H = int(W * (el_max - el_min) / 360.0)
    rgb = np.zeros((H, W, 3), np.float32)
    alpha = np.zeros((H, W), np.float32)
    deg_px = 360.0 / W
    sun_az, sun_el = math.radians(style["sun_az"]), math.radians(style["sun_el"])
    sun = np.array([math.cos(sun_el) * math.cos(sun_az), math.cos(sun_el) * math.sin(sun_az), math.sin(sun_el)])
    lit, mid, shadow, rim = (np.asarray(style[k], np.float32) for k in ("cloud_lit", "cloud_mid", "cloud_shadow", "cloud_rim"))
    puffs = []
    ncu = int(style.get("cumulus", 8))
    sc = float(style.get("cumulus_scale", 1.0))
    azs = np.sort(rng.uniform(0, 360, ncu)) if ncu else []
    for ci, az0 in enumerate(azs):
        base_el = rng.uniform(0.5, 6.0) if ci % 3 else rng.uniform(7.0, 16.0)
        dist_k = 1.0 / (1.0 + base_el / 18.0)            # higher clouds are farther away -> smaller
        width = rng.uniform(32, 60) * sc * dist_k
        tall = rng.uniform(0.5, 1.0) * width * 0.6
        nb = int(rng.integers(6, 11))
        for k in range(nb):                              # bottom row: wide flattish puffs
            u = (k + 0.5) / nb - 0.5
            r = width / nb * rng.uniform(0.75, 1.05) * (1.0 - 0.5 * abs(u))
            puffs.append((az0 + u * width, base_el + r * 0.55, r, 0, ci))
        layers = int(rng.integers(2, 5))
        for L in range(1, layers + 1):                   # towers: cauliflower stacks
            span = width * (1 - L / (layers + 1.2)) * 0.8
            cnt = max(1, int(nb * (1 - L / (layers + 1.5))))
            for k in range(cnt):
                u = (k + 0.5) / cnt - 0.5 + rng.uniform(-0.15, 0.15)
                r = width / nb * rng.uniform(0.7, 1.15) * (1.15 - 0.15 * L)
                puffs.append((az0 + u * span, base_el + r * 0.6 + L * tall / layers * rng.uniform(0.7, 1.1), r, L, ci))
        for _ in range(int(rng.integers(6, 14))):        # small knobs on the silhouette
            u = rng.uniform(-0.45, 0.45)
            Lk = rng.uniform(0.3, 1.0)
            r = width / nb * rng.uniform(0.3, 0.55)
            puffs.append((az0 + u * width * (1.1 - Lk * 0.7), base_el + r + Lk * tall * rng.uniform(0.6, 1.1), r, 5, ci))
    # scattered small fair-weather puffs higher up
    for _ in range(int(60 * float(style.get("puffs", 0.4)))):
        az0 = rng.uniform(0, 360)
        el0 = rng.uniform(14, el_max - 6)
        w = rng.uniform(6, 14) * sc * (1.0 / (1.0 + el0 / 20.0)) / max(math.cos(math.radians(el0)), 0.3)
        for k in range(int(rng.integers(2, 5))):
            r = w * rng.uniform(0.22, 0.4)
            puffs.append((az0 + rng.uniform(-0.5, 0.5) * w, el0 + rng.uniform(0, 0.35) * w * 0.4, r, 1, -1))
    # draw back-to-front: bottom rows first, knobs last
    puffs.sort(key=lambda p: (p[3], p[1]))
    base_by_cloud = {}
    for (az0, el0, r, L, ci) in puffs:
        if ci >= 0:
            base_by_cloud[ci] = min(base_by_cloud.get(ci, 1e9), el0 - r * 0.55)
    for (az0, el0, r, L, ci) in puffs:
        cosel = max(math.cos(math.radians(el0)), 0.2)
        rx = r / cosel                                    # azimuth degrees are shorter near the zenith
        x0 = int((az0 - rx * 1.2) / deg_px) - 1
        x1 = int((az0 + rx * 1.2) / deg_px) + 2
        y0 = max(0, int((el0 - r * 1.2 - el_min) / deg_px) - 1)
        y1 = min(H, int((el0 + r * 1.2 - el_min) / deg_px) + 2)
        if y1 <= y0:
            continue
        xs = np.arange(x0, x1)
        ys = np.arange(y0, y1)
        AZ = (xs[None, :] + 0.5) * deg_px
        EL = (ys[:, None] + 0.5) * deg_px + el_min
        a = (AZ - az0) / rx
        b = (EL - el0) / r
        # lumpy (cauliflower) edge: perturb radius by angle-dependent bumps
        ang = np.arctan2(b, a)
        ph = (az0 * 13.7 + el0 * 7.1) % (2 * math.pi)
        bump = 1.0 + 0.07 * np.sin(5 * ang + ph) + 0.045 * np.sin(9 * ang + 2 * ph) + 0.03 * np.sin(14 * ang + 3 * ph)
        rr = np.sqrt(a * a + b * b) / bump
        aa = deg_px / r * 1.5
        cov = np.clip((1.0 - rr) / aa, 0, 1)
        if ci >= 0:                                       # flat bottom
            cov *= _smooth(base_by_cloud[ci] - 0.15, base_by_cloud[ci] + 0.25, EL)
        else:
            cov *= _smooth(el0 - r * 0.45, el0 - r * 0.2, EL)
        if not cov.any():
            continue
        # sphere-impostor normal (right, up, toward viewer) and the sun in that frame
        nz = np.sqrt(np.clip(1 - np.minimum(rr, 1) ** 2, 0, 1))
        azr, elr = math.radians(az0), math.radians(el0)
        c = np.array([math.cos(elr) * math.cos(azr), math.cos(elr) * math.sin(azr), math.sin(elr)])
        e_r = np.array([-math.sin(azr), math.cos(azr), 0.0])          # +azimuth direction
        e_u = np.cross(c, e_r)
        Ls = np.array([sun @ e_r, sun @ e_u, -(sun @ c)])
        Ls /= np.linalg.norm(Ls) + 1e-9
        ndl = (a / np.maximum(1, rr) * Ls[0] + b / np.maximum(1, rr) * Ls[1] + nz * Ls[2])
        hl = np.clip(0.5 + 0.5 * ndl, 0, 1)
        vert = np.clip((EL - (base_by_cloud.get(ci, el0 - r))) / (r * 2.5), 0, 1)
        shade = np.clip(0.55 * hl + 0.45 * vert, 0, 1)
        tone = soft_bands(shade, 3, 0.55)
        col = ramp(tone, [shadow, mid, lit])
        rimw = np.clip((rr - 0.82) / 0.18, 0, 1) * np.clip(-Ls[2] + 0.3, 0, 1)   # silver lining when back-lit
        col = col * (1 - rimw[..., None] * 0.6) + rim * rimw[..., None] * 0.6
        # composite (wrap in azimuth)
        xi = np.mod(xs, W)
        sub_a = alpha[y0:y1][:, xi]
        sub_c = rgb[y0:y1][:, xi]
        new_a = cov + sub_a * (1 - cov)
        new_c = (col * cov[..., None] + sub_c * (sub_a * (1 - cov))[..., None]) / np.maximum(new_a, 1e-6)[..., None]
        alpha[y0:y1, xi] = new_a
        rgb[y0:y1, xi] = new_c
    return rgb, alpha, el_min, deg_px


def sky_cube(face: int = 1024, style: Optional[dict] = None, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Painted anime sky as six cube faces {"right","left","back","front","up","down"} (float RGB).

    Gradient zenith -> horizon with warm sun side, sun disk + glow, big cumulus near the horizon
    (lit tops, lavender bases, crisp silhouettes), scattered puffs and wispy cirrus. Clouds are
    generated as functions of the 3D view direction, so the cube faces join without seams.
    Save with :func:`save_sky` and reference with :func:`sky_texture_xml`."""
    st = dict(SKY_STYLES["meadow"])
    st.update(style or {})
    seed = st.get("seed", 0) if seed is None else seed
    zen, mid, hor, horw, gnd = (np.asarray(st[k], np.float32) for k in ("zenith", "mid", "horizon", "horizon_warm", "ground"))
    sun_az, sun_el = math.radians(st["sun_az"]), math.radians(st["sun_el"])
    sun = np.array([math.cos(sun_el) * math.cos(sun_az), math.cos(sun_el) * math.sin(sun_az), math.sin(sun_el)], np.float32)
    sun_rgb = np.asarray(st["sun_rgb"], np.float32)
    # clouds: panorama of cumulus + periodic cirrus/puff textures sampled on the cloud plane
    pano_W = max(2048, face * 4)
    pc, pa, el_min, deg_px = _cumulus_panorama(st, pano_W, 62.0, seed)
    cir_n = 512
    cirrus_tex = norm01(spectral(cir_n, 2.2, seed + 50, 2, 90, aniso=5.0, angle=0.4))
    alto_tex = norm01(fbm(cir_n, 5, 6, seed=seed + 51))
    faces = {}
    for name in CUBE_FACES:
        x, y, z = _face_dirs(name, face)
        el = np.degrees(np.arcsin(np.clip(z, -1, 1)))
        az = np.degrees(np.arctan2(y, x)) % 360.0
        # --- base gradient ---
        e = np.clip(z, 0, 1)
        t1 = np.clip(e / 0.35, 0, 1) ** 0.8
        t2 = np.clip((e - 0.35) / 0.65, 0, 1) ** 0.9
        cosu = x * sun[0] + y * sun[1] + z * sun[2]
        warm_side = np.clip(0.5 + 0.5 * cosu, 0, 1) ** 2
        horizon = hor * (1 - warm_side[..., None] * 0.6) + horw * (warm_side[..., None] * 0.6)
        col = mix(horizon, mid, t1)
        col = mix(col, zen, t2)
        below = np.clip(-z / 0.25, 0, 1) ** 0.7
        col = mix(col, gnd, below)
        # horizon haze band
        haze = np.exp(-np.abs(el) / 2.5)[..., None] * 0.35
        col = col * (1 - haze) + horizon * haze
        # --- clouds: cumulus panorama ---
        py = (el - el_min) / deg_px - 0.5
        px = az / deg_px - 0.5
        m = (el > el_min) & (el < 62.0)
        ca = np.zeros_like(x)
        cc = np.zeros(x.shape + (3,), np.float32)
        if m.any():
            coords = np.stack([py[m], px[m]])
            ca[m] = ndi.map_coordinates(pa, coords, order=1, mode="nearest")
            for k in range(3):
                cc[..., k][m] = ndi.map_coordinates(pc[..., k], coords, order=1, mode="grid-wrap")
        # --- cirrus + altocumulus on a cloud plane (continuous across faces) ---
        zz = np.maximum(z, 0.06)
        u = (x / zz) * 0.18
        v = (y / zz) * 0.18
        cir = ndi.map_coordinates(cirrus_tex, [(v % 1.0) * cir_n, (u % 1.0) * cir_n], order=1, mode="grid-wrap")
        fade = _smooth(0.18, 0.45, z)
        ci_a = np.clip((cir - 0.62) / 0.3, 0, 1) * float(st.get("cirrus", 0.3)) * fade
        ua, va = (u * 1.7) % 1.0, (v * 1.7) % 1.0
        alt = ndi.map_coordinates(alto_tex, [va * cir_n, ua * cir_n], order=1, mode="grid-wrap")
        al_a = np.clip((alt - 0.70) / 0.06, 0, 1) * float(st.get("puffs", 0.3)) * 0.8 * _smooth(0.3, 0.55, z)
        # lit side of alto puffs: sample offset towards the sun (texture is periodic -> wrap)
        so = 4.0 / cir_n
        alt2 = ndi.map_coordinates(alto_tex, [((va - so * sun[1]) % 1.0) * cir_n, ((ua - so * sun[0]) % 1.0) * cir_n],
                                   order=1, mode="grid-wrap")
        al_lit = np.clip(0.5 + (alt - alt2) * 6, 0, 1)
        al_col = ramp(soft_bands(al_lit, 2, 0.6), [np.asarray(st["cloud_shadow"]), np.asarray(st["cloud_lit"])])
        lit = np.asarray(st["cloud_lit"], np.float32)
        col = col * (1 - ci_a[..., None]) + mix(lit, horizon, 0.2) * ci_a[..., None]
        col = col * (1 - al_a[..., None]) + al_col * al_a[..., None]
        col = col * (1 - ca[..., None]) + cc * ca[..., None]
        # --- sun disk + glow (glow also brightens clouds a little) ---
        ang = np.degrees(np.arccos(np.clip(cosu, -1, 1)))
        glow = float(st.get("glow", 0.4)) * (np.exp(-ang / 6.0) * 0.6 + np.exp(-ang / 25.0) * 0.4)
        col = col + (sun_rgb - col * 0.5) * np.clip(glow, 0, 1)[..., None] * (1 - 0.5 * ca[..., None])
        disk = _smooth(1.6, 1.1, ang) * (1 - ca)
        col = col * (1 - disk[..., None]) + sun_rgb * disk[..., None]
        faces[name] = np.clip(col, 0, 1).astype(np.float32)
    return faces


def save_sky(cache, prefix: str, make_faces) -> Dict[str, Path]:
    """Cache six face PNGs ``{prefix}_{face}.png``; ``make_faces()`` -> dict from :func:`sky_cube`."""
    names = {f_: f"{prefix}_{f_}.png" for f_ in CUBE_FACES}
    if all(cache._lookup(v) is not None for v in names.values()):
        return {k: cache.path(v) for k, v in names.items()}
    faces = make_faces()
    return {k: cache.file(v, lambda p, k=k: save_png(p, faces[k])) for k, v in names.items()}


def sky_texture_xml(name: str, files: Dict[str, Path]) -> str:
    """Skybox <texture> from six face files (also usable as the IBL image light texture)."""
    from .base import path_attr
    attrs = " ".join(f'file{k}="{path_attr(v)}"' for k, v in files.items())
    return f'<texture name="{name}" type="skybox" colorspace="sRGB" {attrs}/>'


def room_cube(face: int = 512, *, half: float = 8.0, height: float = 4.0, eye: float = 1.0,
              wall=(0.86, 0.85, 0.81), wall_band=(0.17, 0.29, 0.43), band_z=(0.0, 1.1), floor=(0.55, 0.56, 0.57),
              ceiling=(0.72, 0.73, 0.75), panel=(1.0, 0.98, 0.94), panel_pitch: float = 2.0,
              panel_size=(1.2, 0.35), windows: bool = True) -> Dict[str, np.ndarray]:
    """Indoor environment cube map (for an IBL image light / skybox of an indoor world): a box room
    of ``2*half`` x ``2*half`` x ``height`` m seen from ``eye`` m, painted walls with a colour band,
    bright ceiling light panels and optional high windows. Seamless (computed per direction)."""
    faces = {}
    wall, wall_band, floor, ceiling, panel = (np.asarray(c, np.float32) for c in (wall, wall_band, floor, ceiling, panel))
    for name in CUBE_FACES:
        x, y, z = _face_dirs(name, face)
        # ray from (0, 0, eye) to the room box
        tx = half / np.maximum(np.abs(x), 1e-6)
        ty = half / np.maximum(np.abs(y), 1e-6)
        tz = np.where(z > 0, (height - eye) / np.maximum(z, 1e-6), eye / np.maximum(-z, 1e-6))
        t = np.minimum(np.minimum(tx, ty), tz)
        px, py, pz = x * t, y * t, eye + z * t
        col = np.empty(x.shape + (3,), np.float32)
        is_ceil = (tz <= np.minimum(tx, ty)) & (z > 0)
        is_floor = (tz <= np.minimum(tx, ty)) & (z <= 0)
        is_wall = ~(is_ceil | is_floor)
        # walls: band near the floor, soft vertical gradient, windows high up
        wz = np.clip(pz / height, 0, 1)[..., None]
        wc = wall * (0.92 + 0.08 * wz)
        band = ((pz > band_z[0]) & (pz < band_z[1]))[..., None]
        wc = np.where(band, wall_band, wc)
        if windows:
            u = np.where(tx < ty, py, px)
            win = (np.abs(((u / 3.0) % 1.0) - 0.5) < 0.28) & (pz > height * 0.55) & (pz < height * 0.85)
            wc = np.where(win[..., None], np.asarray((0.95, 0.97, 1.0), np.float32), wc)
        col[:] = 0
        col = np.where(is_wall[..., None], wc, col)
        # ceiling panels
        gx = np.abs(((px / panel_pitch) % 1.0) - 0.5) * panel_pitch < panel_size[0] / 2
        gy = np.abs(((py / panel_pitch) % 1.0) - 0.5) * panel_pitch < panel_size[1] / 2
        cc = np.where((gx & gy)[..., None], panel, ceiling)
        col = np.where(is_ceil[..., None], cc, col)
        fc = floor * (0.9 + 0.1 * np.exp(-np.hypot(px, py) / half))[..., None]
        col = np.where(is_floor[..., None], fc, col)
        faces[name] = np.clip(col, 0, 1)
    return faces


def stripes_strip(colors: Sequence[Color], bands: Sequence[float], width: int = 8, height: int = 128) -> np.ndarray:
    """Vertical stripe strip (e.g. traffic cone: orange/white/orange). ``bands`` = v boundaries
    (0..1, ascending), colours[i] between bands[i-1] and bands[i]. Row 0 = v 0."""
    img = np.zeros((height, width, 3), np.float32)
    v = (np.arange(height) + 0.5) / height
    edges = list(bands) + [1.0]
    lo = 0.0
    for c, hi in zip(colors, edges):
        img[(v >= lo) & (v < hi)] = c
        lo = hi
    return img
