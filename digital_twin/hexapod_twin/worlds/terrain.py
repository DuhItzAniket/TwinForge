"""Heightfield terrain: walkable rolling core, flat spawn clearing, dramatic backdrop.

Typical world recipe (see AUTHORING.md)::

    hf = Heightfield(half_size=120.0, n=1025)                  # 240 x 240 m, 0.234 m spacing
    core = rolling_core(hf, amp=0.28, seed=seed)                # +-0.30 m, wavelengths 4-12 m
    core *= clearing_weight(hf.R, r_flat=1.5, r_blend=4.0)      # z = 0 inside the spawn clearing, C1 blend
    core = limit_slope(hf, core, max_deg=7.5, r_max=bounds + 2) # guarantee <= 8 deg where the robot walks
    hf.h = core + backdrop_hills(hf, r0=bounds + 8, r1=95, amp=22, seed=seed)
    asset = hf.asset_xml("w_terrain", cache.file("terrain.hf", hf.write))
    geom = hf.geom_xml("floor", "w_ground", cfg)                # group 2 = walkable, invisible to IR

Rules enforced by the helpers / tests: the spawn clearing is exactly z = 0, slopes inside
``bounds_radius`` stay <= 8 deg, and the terrain is in group 2 so horizontal IR rays never
see it. Micro detail belongs in normal maps, not in the heightfield.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .base import WORLD_COLLIDE, f, ground_contact, path_attr

VERSION = "3"


# ---------------------------------------------------------------------------
# smooth steps
# ---------------------------------------------------------------------------
def smoothstep(e0: float, e1: float, x):
    """Cubic Hermite step, C1 continuous (zero slope at both ends)."""
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(e0: float, e1: float, x):
    """Quintic step, C2 continuous."""
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def clearing_weight(R, r_flat: float = 1.5, r_blend: float = 4.0):
    """0 inside the flat spawn clearing (r <= r_flat), rising C1-smoothly to 1 at r_flat + r_blend."""
    return smoothstep(r_flat, r_flat + r_blend, R)


# ---------------------------------------------------------------------------
# Heightfield
# ---------------------------------------------------------------------------
class Heightfield:
    """Square heightfield centred on the world origin.

    ``h[i, j]`` is the terrain height (m) at ``x = xs[j]``, ``y = ys[i]`` (row 0 = most
    negative y, the same order as ``mjModel.hfield_data``).
    """

    def __init__(self, half_size: float = 120.0, n: int = 1025):
        self.half = float(half_size)
        self.n = int(n)
        self.xs = np.linspace(-self.half, self.half, self.n)
        self.dx = float(self.xs[1] - self.xs[0])
        self._XY = None
        self.h = np.zeros((self.n, self.n))

    # ---- grids ---------------------------------------------------------------
    @property
    def X(self) -> np.ndarray:
        return self._grid()[0]

    @property
    def Y(self) -> np.ndarray:
        return self._grid()[1]

    @property
    def R(self) -> np.ndarray:
        return self._grid()[2]

    def _grid(self):
        if self._XY is None:
            X, Y = np.meshgrid(self.xs, self.xs)
            self._XY = (X, Y, np.hypot(X, Y))
        return self._XY

    # ---- queries -------------------------------------------------------------
    def height_at(self, x, y, h: Optional[np.ndarray] = None):
        """Bilinear height lookup (scalar or arrays). Outside the field: edge value."""
        h = self.h if h is None else h
        fx = (np.asarray(x, float) + self.half) / self.dx
        fy = (np.asarray(y, float) + self.half) / self.dx
        fx = np.clip(fx, 0, self.n - 1.000001)
        fy = np.clip(fy, 0, self.n - 1.000001)
        j0 = np.floor(fx).astype(int)
        i0 = np.floor(fy).astype(int)
        tx, ty = fx - j0, fy - i0
        v = (h[i0, j0] * (1 - tx) * (1 - ty) + h[i0, j0 + 1] * tx * (1 - ty)
             + h[i0 + 1, j0] * (1 - tx) * ty + h[i0 + 1, j0 + 1] * tx * ty)
        return float(v) if np.ndim(v) == 0 else v

    def sampler(self) -> Callable[[float, float], float]:
        """A fast scalar ``ground_height(x, y)`` closure over a float32 copy of the heights."""
        h = self.h.astype(np.float32)
        half, dx, n = self.half, self.dx, self.n

        def ground_height(x: float, y: float) -> float:
            fx = min(max((x + half) / dx, 0.0), n - 1.000001)
            fy = min(max((y + half) / dx, 0.0), n - 1.000001)
            j, i = int(fx), int(fy)
            tx, ty = fx - j, fy - i
            return float((h[i, j] * (1 - tx) + h[i, j + 1] * tx) * (1 - ty)
                         + (h[i + 1, j] * (1 - tx) + h[i + 1, j + 1] * tx) * ty)
        return ground_height

    def slope_deg(self, h: Optional[np.ndarray] = None) -> np.ndarray:
        """Max slope (deg) of the two triangles of every cell, shape (n-1, n-1)."""
        h = self.h if h is None else h
        a, b, c, d = h[:-1, :-1], h[:-1, 1:], h[1:, :-1], h[1:, 1:]
        g1 = np.hypot(b - a, c - a) / self.dx
        g2 = np.hypot(d - c, d - b) / self.dx
        return np.degrees(np.arctan(np.maximum(g1, g2)))

    def max_slope_deg(self, r_max: float, center=(0.0, 0.0), h: Optional[np.ndarray] = None) -> float:
        s = self.slope_deg(h)
        cx = 0.5 * (self.xs[:-1] + self.xs[1:])
        CX, CY = np.meshgrid(cx, cx)
        m = np.hypot(CX - center[0], CY - center[1]) <= r_max
        return float(s[m].max()) if m.any() else 0.0

    # ---- MuJoCo I/O ----------------------------------------------------------
    def write(self, path) -> None:
        """MuJoCo binary hfield: int32 nrow, int32 ncol, float32 data (row 0 = -y; verified with mj_ray)."""
        data = np.ascontiguousarray(self.h.astype(np.float32))
        with open(path, "wb") as fh:
            np.array([self.n, self.n], dtype=np.int32).tofile(fh)
            data.tofile(fh)

    @property
    def zmin(self) -> float:
        return float(self.h.min())

    @property
    def zmax(self) -> float:
        return float(self.h.max())

    def asset_xml(self, name: str, file, base: float = 1.0) -> str:
        rng = max(self.zmax - self.zmin, 1e-6)
        return (f'<hfield name="{name}" file="{path_attr(file)}" content_type="image/vnd.mujoco.hfield" '
                f'size="{f(self.half, self.half, rng, base)}"/>')

    def geom_xml(self, name: str, hfield: str, material: str, cfg, friction_mult: float = 1.0) -> str:
        """Walkable terrain geom: group 2 (IR rays never see it), collides with the robot."""
        return (f'<geom name="{name}" type="hfield" hfield="{hfield}" pos="0 0 {self.zmin:.6f}" '
                f'material="{material}" {ground_contact(cfg, friction_mult)} {WORLD_COLLIDE} group="2"/>')


# ---------------------------------------------------------------------------
# noise on the heightfield grid
# ---------------------------------------------------------------------------
def band_noise(n: int, spacing: float, wl_min: float, wl_max: float, seed: int = 0,
               rolloff: float = 1.0) -> np.ndarray:
    """Gaussian noise band-limited to wavelengths [wl_min, wl_max] metres (std 1).

    Computed on the grid with an FFT (periodic over the field, which is far larger than
    the wavelengths)."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n, n))
    kx = np.fft.fftfreq(n, d=spacing)
    KX, KY = np.meshgrid(kx, kx)
    k = np.hypot(KX, KY)
    kmin, kmax = 1.0 / wl_max, 1.0 / wl_min
    # smooth band-pass with a power-law tilt (bigger features stronger)
    lo = 1.0 / (1.0 + np.exp(-(k - kmin) / (0.15 * kmin)))
    hi = 1.0 / (1.0 + np.exp(np.minimum((k - kmax) / (0.15 * kmax), 700.0)))   # clamp: no overflow warning
    amp = lo * hi * np.where(k > 0, (kmin / np.maximum(k, 1e-9)) ** rolloff, 0.0)
    out = np.real(np.fft.ifft2(np.fft.fft2(white) * amp))
    s = out.std()
    return out / s if s > 0 else out


def lowpass(field: np.ndarray, spacing: float, wl: float) -> np.ndarray:
    """Gaussian low-pass (removes features shorter than ~wl metres)."""
    n = field.shape[0]
    kx = np.fft.fftfreq(n, d=spacing)
    KX, KY = np.meshgrid(kx, kx)
    g = np.exp(-0.5 * (np.hypot(KX, KY) * wl) ** 2 * 4.0)
    return np.real(np.fft.ifft2(np.fft.fft2(field) * g))


def rolling_core(hf: Heightfield, amp: float = 0.28, wl: Tuple[float, float] = (4.0, 12.0), seed: int = 0,
                 flat_fraction: float = 0.3, mounds: int = 10, banks: int = 3, extent: float = 18.0) -> np.ndarray:
    """Gentle rolling undulations for the walkable core (section 9.2).

    A mix of band-limited swells, flat patches, round mounds/dips and curved banks,
    normalised to +-``amp`` within ``extent`` metres of the origin. Combine with
    :func:`clearing_weight` and :func:`limit_slope`."""
    rng = np.random.default_rng(10_000 + seed)
    X, Y, R = hf.X, hf.Y, hf.R
    base = band_noise(hf.n, hf.dx, wl[0], wl[1], seed=seed + 1)
    # flat patches: a slow mask that flattens ~flat_fraction of the area
    m = band_noise(hf.n, hf.dx, 10.0, 30.0, seed=seed + 2, rolloff=0.5)
    thr = np.quantile(m[R < extent], flat_fraction)
    mask = smoothstep(thr - 0.35, thr + 0.35, m)
    h = base * mask
    # round mounds and shallow dips
    for _ in range(mounds):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(3.0, extent)
        cx, cy = rr * math.cos(a), rr * math.sin(a)
        sig = rng.uniform(1.4, 2.8)
        sgn = 1.0 if rng.random() < 0.65 else -0.7
        h += sgn * 1.4 * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sig ** 2))
    # curved banks: a soft step across an arc
    for _ in range(banks):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(5.0, extent)
        cx, cy = rr * math.cos(a), rr * math.sin(a)
        rad = rng.uniform(4.0, 9.0)
        d = np.hypot(X - cx, Y - cy) - rad
        ang = np.arctan2(Y - cy, X - cx)
        a0 = rng.uniform(-math.pi, math.pi)
        span = rng.uniform(0.7, 1.6)
        fade = smoothstep(span, span * 0.4, np.abs((ang - a0 + math.pi) % (2 * math.pi) - math.pi))
        h += 1.2 * np.tanh(d / 1.6) * fade * smoothstep(rad + 6, rad, np.hypot(X - cx, Y - cy))
    h = lowpass(h, hf.dx, wl[0] * 0.5)
    inner = R < extent
    h -= np.median(h[inner])
    peak = np.abs(h[inner]).max()
    return h * (amp / peak if peak > 0 else 0.0)


def limit_slope(hf: Heightfield, core: np.ndarray, max_deg: float = 7.5, r_max: float = 14.0,
                center=(0.0, 0.0)) -> np.ndarray:
    """Scale ``core`` down (never up) until its max slope within ``r_max`` is <= max_deg."""
    for _ in range(8):
        s = hf.max_slope_deg(r_max, center, h=core)
        if s <= max_deg:
            break
        core = core * (math.tan(math.radians(max_deg)) / math.tan(math.radians(s))) * 0.995
    return core


def backdrop_hills(hf: Heightfield, r0: float, r1: float, amp: float, seed: int = 0, *,
                   wl: Tuple[float, float] = (18.0, 90.0), ridged: float = 0.0, power: float = 1.6,
                   base_rise: float = 0.35) -> np.ndarray:
    """Hills that grow with distance from the centre: 0 for r < r0, full amplitude for r > r1.

    ``ridged`` in [0, 1] blends in sharp ridge lines (mountains); ``base_rise`` lifts the whole
    rim like a bowl so the horizon is never flat."""
    R = hf.R
    n1 = band_noise(hf.n, hf.dx, wl[0], wl[1], seed=seed + 31, rolloff=1.2)
    h = 0.5 + 0.25 * n1
    if ridged > 0:
        n2 = band_noise(hf.n, hf.dx, wl[0] * 0.6, wl[1] * 0.6, seed=seed + 32, rolloff=0.8)
        rid = 1.0 - np.abs(np.tanh(n2))
        h = (1 - ridged) * h + ridged * rid ** 2
    h = np.clip(h, 0, None) ** power
    w = smootherstep(r0, r1, R)
    bowl = base_rise * smootherstep(r0, r1 * 1.15, R)
    return amp * w * (h + bowl)


# ---------------------------------------------------------------------------
# placement helpers
# ---------------------------------------------------------------------------
def ring_positions(radius: float, spacing: float, seed: int = 0, jitter: float = 0.15,
                   phase: Optional[float] = None) -> List[Tuple[float, float, float]]:
    """Points around a circle every ~``spacing`` m: [(x, y, angle)], radial jitter +-jitter m."""
    rng = np.random.default_rng(seed)
    n = max(3, int(round(2 * math.pi * radius / spacing)))
    ph = rng.uniform(0, 2 * math.pi) if phase is None else phase
    out = []
    for k in range(n):
        a = ph + 2 * math.pi * k / n + rng.uniform(-0.15, 0.15) * (2 * math.pi / n)
        r = radius + rng.uniform(-jitter, jitter)
        out.append((r * math.cos(a), r * math.sin(a), a))
    return out


# Obstacles placed relative to the spawn heading so the autonomous (AUTO) robot meets one within
# about 20-40 s and exercises IR avoidance: a boulder ~2.6 m ahead and slightly to the right (the
# right IR fires -> turn left), one on the new heading after that turn, and one more further on.
# (ahead_m, left_m, size); the near surface of the first stays outside the 2.4 m spawn clearing.
GUIDE_OFFSETS = ((2.6, -0.2, 0.72), (3.4, 2.12, 0.66), (5.2, -1.7, 0.68))


def guide_points(spawn, offsets=GUIDE_OFFSETS) -> List[Tuple[float, float, float]]:
    """``offsets`` [(ahead, left, size)] in the spawn frame -> [(x, y, size)] in world coordinates."""
    sx, sy, yaw = spawn
    c, s = math.cos(yaw), math.sin(yaw)
    return [(float(sx + a * c - l * s), float(sy + a * s + l * c), float(sz)) for a, l, sz in offsets]


def guide_avoid(guides, clearance: float = 1.9) -> List[Tuple[float, float, float]]:
    """Avoid-list entries (for ``scatter``) that keep other obstacles >= ~1.2 m from the guides."""
    return [(x, y, clearance + 0.35 * s) for x, y, s in guides]


def scatter(n: int, r_min: float, r_max: float, min_dist: float, seed: int = 0,
            avoid: Sequence[Tuple[float, float, float]] = (), accept: Optional[Callable[[float, float], bool]] = None,
            max_tries: int = 30000, center=(0.0, 0.0)) -> List[Tuple[float, float]]:
    """Blue-noise points in an annulus (dart throwing). ``avoid`` = [(x, y, clearance)]."""
    rng = np.random.default_rng(seed)
    pts: List[Tuple[float, float]] = []
    cell = max(min_dist, 1e-3)
    grid = {}
    tries = 0
    while len(pts) < n and tries < max_tries:
        tries += 1
        a = rng.uniform(0, 2 * math.pi)
        r = math.sqrt(rng.uniform(r_min ** 2, r_max ** 2))
        x, y = center[0] + r * math.cos(a), center[1] + r * math.sin(a)
        if any((x - ax) ** 2 + (y - ay) ** 2 < c * c for ax, ay, c in avoid):
            continue
        if accept is not None and not accept(x, y):
            continue
        gx, gy = int(math.floor(x / cell)), int(math.floor(y / cell))
        ok = True
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for (px, py) in grid.get((gx + i, gy + j), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < min_dist * min_dist:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            continue
        pts.append((x, y))
        grid.setdefault((gx, gy), []).append((x, y))
    return pts


def surface_normal(ground_height: Callable[[float, float], float], x: float, y: float, eps: float = 0.15):
    """Unit terrain normal at (x, y) from finite differences."""
    gx = (ground_height(x + eps, y) - ground_height(x - eps, y)) / (2 * eps)
    gy = (ground_height(x, y + eps) - ground_height(x, y - eps)) / (2 * eps)
    nvec = np.array([-gx, -gy, 1.0])
    return nvec / np.linalg.norm(nvec)


def mask_sampler(mask: np.ndarray, half: float) -> Callable[[float, float], float]:
    """Nearest-pixel lookup of a square mask covering [-half, half]^2 (row 0 = -y)."""
    m = np.asarray(mask, np.float32)
    n = m.shape[0]
    s = (n - 1) / (2 * half)

    def at(x: float, y: float) -> float:
        j = int(round((x + half) * s))
        i = int(round((y + half) * s))
        if 0 <= i < n and 0 <= j < n:
            return float(m[i, j])
        return 0.0
    return at


def mask_field(mask: np.ndarray, half: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Vectorised bilinear lookup of a square mask over [-half, half]^2 (row 0 = -y); 0 outside."""
    m = np.asarray(mask, np.float32)
    n = m.shape[0]
    s = (n - 1) / (2 * half)

    def at(x, y):
        fx = (np.asarray(x, np.float64) + half) * s
        fy = (np.asarray(y, np.float64) + half) * s
        inside = (fx >= 0) & (fx <= n - 1) & (fy >= 0) & (fy <= n - 1)
        fx = np.clip(fx, 0, n - 1.000001)
        fy = np.clip(fy, 0, n - 1.000001)
        j, i = fx.astype(int), fy.astype(int)
        tx, ty = fx - j, fy - i
        v = (m[i, j] * (1 - tx) + m[i, j + 1] * tx) * (1 - ty) + (m[i + 1, j] * (1 - tx) + m[i + 1, j + 1] * tx) * ty
        return np.where(inside, v, 0.0)
    return at
