"""Private terrain helpers for the Rocky Highlands world (worlds-nature).

* :func:`alpine_backdrop` - foothills rising beyond the walkable plateau, then jagged ridged
  mountains whose amplitude ramps up with distance (40-150 m), plus a few named massifs placed
  at chosen azimuths so the hero/wide cameras frame a big snowy peak.
* :func:`slope_deg_grid`   - per-sample slope (deg) on the heightfield grid.
* :func:`alpine_masks`     - surface masks from height + slope + noise: snow, bare rock,
  alpine turf (used both for the drape meshes and for ``surface_at``).

All numbers are for a SIMULATED test environment; the walkable core itself comes from the
shared :mod:`terrain` helpers (rolling core, flat spawn clearing, slope limiter).
"""
from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np

from . import terrain as TR
from . import textures as T

VERSION = "10"


def _ridged(n: np.ndarray, sharp: float = 1.3) -> np.ndarray:
    """1 on the zero-crossings of a Gaussian field (sharp crest lines), ~0 elsewhere."""
    return 1.0 - np.abs(np.tanh(n * sharp))


def alpine_backdrop(hf: TR.Heightfield, seed: int, *, r_foot: float, r_mtn0: float = 28.0, r_mtn1: float = 140.0,
                    foot_amp: float = 7.0, mtn_amp: float = 62.0,
                    massifs: Sequence[Tuple[float, float, float, float]] = ()) -> np.ndarray:
    """Backdrop heights (m), 0 inside ``r_foot``.

    ``massifs`` = [(azimuth_deg, distance_m, height_gain, width_m)]: broad uplifts that turn
    the ridged noise into a dominant peak at that bearing."""
    X, Y, R = hf.X, hf.Y, hf.R
    n, dx = hf.n, hf.dx
    # foothills: soft swells rising from the plateau edge
    with np.errstate(over="ignore"):
        f1 = TR.band_noise(n, dx, 12.0, 45.0, seed=seed + 11)
    foot = foot_amp * TR.smootherstep(r_foot, r_foot + 26.0, R) * np.clip(0.75 + 0.35 * f1, 0.2, 1.6)
    # where the mountains stand: smooth large-scale mass + named massifs
    with np.errstate(over="ignore"):
        mass = 0.40 + 0.28 * TR.band_noise(n, dx, 70.0, 240.0, seed=seed + 15, rolloff=1.2)
        n1 = TR.band_noise(n, dx, 36.0, 120.0, seed=seed + 12, rolloff=1.1)
        n2 = TR.band_noise(n, dx, 10.0, 36.0, seed=seed + 13, rolloff=1.0)
    for az, dist, gain, width in massifs:
        cx, cy = dist * math.cos(math.radians(az)), dist * math.sin(math.radians(az))
        d2 = (X - cx) ** 2 + (Y - cy) ** 2
        mass += gain * np.exp(-d2 / (2 * width ** 2)) + 0.25 * gain * np.exp(-d2 / (2 * (width * 0.45) ** 2))
    mass = np.clip(mass, 0.0, None)
    # crest shaping: ridged noise (aretes and gullies) modulating the smooth mass
    r1 = _ridged(n1, 0.8)
    r2 = _ridged(n2, 1.0)
    shape = mass ** 1.5 * (0.74 + 0.26 * r1 ** 1.4) * (0.88 + 0.12 * r2)
    ramp = TR.smootherstep(r_mtn0, r_mtn1, R)
    mtn = TR.lowpass(mtn_amp * ramp * shape, dx, 1.5)
    # never dip below the foothill level, so the plateau looks enclosed by a rising bowl
    return foot + mtn


def slope_deg_grid(hf: TR.Heightfield, h: np.ndarray = None) -> np.ndarray:
    """Slope (deg) per grid sample (central differences), shape (n, n)."""
    h = hf.h if h is None else h
    gy, gx = np.gradient(h, hf.dx)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def alpine_masks(hf: TR.Heightfield, seed: int, *, r_near: float, snowline: float = 36.0) -> Dict[str, np.ndarray]:
    """Surface masks on the heightfield grid (0..1, row 0 = -y): ``snow``, ``rock``, ``turf``.

    Near the plateau (R < r_near) turf comes in organic patches and ``slab`` marks flat bedrock
    outcrops; far away, snow caps the high ground (less on steep faces), bare rock covers steep
    or high slopes, and turf the gentle lower slopes. Masks are mutually exclusive at 0.5."""
    R, h = hf.R, hf.h
    n = hf.n
    sl = slope_deg_grid(hf)
    with np.errstate(over="ignore"):
        nz1 = TR.band_noise(n, hf.dx, 6.0, 30.0, seed=seed + 21)
        nz2 = TR.band_noise(n, hf.dx, 2.0, 8.0, seed=seed + 22)
        slab_n = TR.band_noise(n, hf.dx, 2.5, 7.0, seed=seed + 23)
        t_n = TR.band_noise(n, hf.dx, 3.0, 14.0, seed=seed + 24)
    # snow: above a ragged snowline, sliding off faces steeper than ~42 deg, more in hollows
    hollow = TR.lowpass(h, hf.dx, 12.0) - h
    snow = TR.smoothstep(snowline - 2.0, snowline + 2.0, h + 4.0 * nz1 + 0.4 * nz2 + 1.2 * np.clip(hollow, -3, 3))
    snow *= 1.0 - TR.smoothstep(60.0, 72.0, sl - 6.0 * nz2 - 6.0 * TR.smoothstep(snowline + 10, snowline + 30, h))
    snow *= TR.smoothstep(40.0, 55.0, R)
    # bare rock: steep or high, plus crags
    rock = np.maximum(TR.smoothstep(26.0, 34.0, sl + 5.0 * nz2), TR.smoothstep(16.0, 24.0, h + 4.0 * nz1) * 0.9)
    rock *= TR.smoothstep(r_near + 6.0, r_near + 14.0, R)
    # flat bedrock slabs on the plateau
    slab = np.clip((slab_n - 1.25) / 0.25, 0, 1) * (1.0 - TR.smoothstep(r_near - 6.0, r_near, R))
    slab *= TR.smoothstep(2.2, 3.2, R)
    # turf: organic patches on the plateau, gentle lower slopes far away
    t_n = t_n + 0.35 * nz2
    turf_near = np.clip((t_n - 0.35) / 0.3, 0, 1) * (1.0 - TR.smoothstep(r_near - 5.0, r_near, R))
    turf_near *= TR.smoothstep(1.4, 2.2, R) * (1.0 - TR.smoothstep(r_near, r_near + 3.0, R)) / np.maximum(
        1.0 - TR.smoothstep(r_near - 5.0, r_near, R), 1e-3) * (R < r_near + 3.0)
    turf_far = (1.0 - TR.smoothstep(18.0, 28.0, sl + 3 * nz2)) * (1.0 - TR.smoothstep(14.0, 22.0, h + 3 * nz1))
    turf_far *= np.clip((t_n + 1.2) / 0.4, 0, 1) * TR.smoothstep(r_near - 2.0, r_near + 2.0, R)
    turf = np.maximum(turf_near, turf_far)
    # exclusivity (snow > rock > slab > turf)
    rock = np.minimum(rock, 1.0 - snow)
    slab = np.minimum(slab, 1.0 - np.maximum(snow, rock))
    turf = np.minimum(turf, 1.0 - np.maximum(np.maximum(snow, rock), slab))
    return {k: v.astype(np.float32) for k, v in (("snow", snow), ("rock", rock), ("slab", slab), ("turf", turf))}


def downsample(mask: np.ndarray, k: int) -> np.ndarray:
    """Take every k-th sample (keeps the grid aligned with the heightfield samples)."""
    return np.ascontiguousarray(mask[::k, ::k])
