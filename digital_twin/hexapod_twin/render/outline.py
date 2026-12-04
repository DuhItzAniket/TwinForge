"""Anime-style ink outlines as a cheap numpy post-process.

Input is reversed-Z depth ``d = near*(far - z) / (z*(far - near))`` (z = view-space
distance along the camera axis; 1 at the near plane, 0 at the far plane and for the
cleared sky/background). That is exactly what Filament's ``DRAW_MODE_DEPTH`` writes
into an ``R32F`` colour target (verified against planes at 0.5, 2, 10 and 40 m:
z recovered to 4 significant digits). Linear depth is
``z = near*far / (d*(far - near) + near)``.

Why this depth: ``d`` is an affine function of ``1/z``, and ``1/z`` is an affine
function of the pixel coordinates on any planar surface, so its second difference is exactly zero on floors and walls (no
false lines at grazing angles) and non-zero only at

* silhouettes: a depth step. We use the *signed* second difference
  ``s = 2 d_c - d_left - d_right``, which is positive only on the *near* side of
  the step, so each silhouette gets a single 1-px line (2 px after the 2x upsample);
* convex creases (box edges, the robot's chamfers): ``s > 0`` as well;
* concave creases (where a rock meets the ground): small negative ``s``. These are
  drawn more faintly, and big negative steps (the far side of a silhouette) are
  ignored.

Everything is computed at half resolution (``depth`` comes from a half-size target),
and the ink is composited into the full-resolution colour image only at the edge
pixels (sparse fancy indexing). That keeps it at about 2-3 ms at 1920x1080.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class OutlineStyle:
    color: Tuple[int, int, int] = (28, 22, 40)   # dark indigo ink (sRGB)
    opacity: float = 0.82          # maximum ink opacity
    convex_t0: float = 0.012       # relative 2nd difference where convex lines start
    convex_t1: float = 0.06        # ... and reach full strength
    concave_t0: float = 0.025      # concave creases (contact lines) start
    concave_t1: float = 0.12
    concave_gain: float = 0.55     # concave lines are fainter
    jump: float = 0.35             # larger negative steps = far side of a silhouette
    fade_start: float = 14.0       # metres: lines start to fade ...
    fade_end: float = 70.0         # ... and are at ``fade_floor`` beyond this
    fade_floor: float = 0.35
    min_alpha: float = 0.06        # ignore fainter pixels (saves compositing time)


def depth_value(z: float, near: float, far: float) -> float:
    """Reversed-Z depth value of view distance ``z``."""
    return near * (far - z) / (z * (far - near))


def linear_depth(d: np.ndarray, near: float, far: float) -> np.ndarray:
    """View-space distance from reversed-Z depth (inf for the background)."""
    with np.errstate(divide="ignore"):
        return near * far / (np.asarray(d, np.float64) * (far - near) + near)


_WS: dict = {}


def _buf(name: str, shape, dtype):
    key = (name, shape, np.dtype(dtype).str)
    b = _WS.get(key)
    if b is None:
        if len(_WS) > 24:
            _WS.clear()
        b = _WS[key] = np.empty(shape, dtype)
    return b


def ink_points(d: np.ndarray, near: float, style: OutlineStyle, far: float = 1e9):
    """Sparse ink: ``(ys, xs, alpha)`` for the pixels of ``d`` that get a line.

    Two stages for speed: a cheap candidate mask from the second differences
    (about a dozen vectorised ops into preallocated buffers, no divisions; fresh
    temporaries cost 5x more because of page faults), then the exact ramp/fade
    only at the few percent of pixels that are candidates.
    """
    d = np.asarray(d, dtype=np.float32)
    h, w = d.shape
    if h < 3 or w < 3:
        e = np.zeros(0, np.intp)
        return e, e, np.zeros(0, np.float32)
    sh = (h - 2, w - 2)
    c = d[1:-1, 1:-1]
    sx = np.add(d[1:-1, :-2], d[1:-1, 2:], out=_buf("sx", sh, np.float32))
    sy = np.add(d[:-2, 1:-1], d[2:, 1:-1], out=_buf("sy", sh, np.float32))
    k = np.multiply(c, np.float32(2.0 - style.convex_t0), out=_buf("k", sh, np.float32))
    m = np.less(sx, k, out=_buf("m", sh, bool))        # convex: sx < (2 - t0) c
    t = _buf("t", sh, bool)
    m |= np.less(sy, k, out=t)
    np.multiply(c, np.float32(2.0 + style.concave_t0), out=k)   # concave: sx > (2 + t0) c
    m |= np.greater(sx, k, out=t)
    m |= np.greater(sy, k, out=t)
    m &= np.greater(c, 0.0, out=t)
    idx = np.flatnonzero(m)                           # 20x faster than 2-D nonzero
    if idx.size == 0:
        e = np.zeros(0, np.intp)
        return e, e, np.zeros(0, np.float32)
    ys, xs = np.divmod(idx, sh[1])
    cc = c[ys, xs]
    inv = 1.0 / cc
    rx = (2.0 * cc - sx.ravel()[idx]) * inv           # relative 2nd differences
    ry = (2.0 * cc - sy.ravel()[idx]) * inv
    pos = np.maximum(rx, ry)
    neg = -np.minimum(rx, ry)
    a = np.clip((pos - style.convex_t0) / (style.convex_t1 - style.convex_t0), 0.0, 1.0)
    an = np.clip((neg - style.concave_t0) / (style.concave_t1 - style.concave_t0), 0.0, 1.0)
    an *= style.concave_gain * (neg < style.jump)
    a = np.maximum(a, an)
    if style.fade_end > style.fade_start:
        d_fs = depth_value(style.fade_start, near, far)
        d_fe = max(depth_value(style.fade_end, near, far), 0.0)
        f = np.clip((cc - d_fe) / max(d_fs - d_fe, 1e-12), 0.0, 1.0)
        a *= style.fade_floor + (1.0 - style.fade_floor) * f
    a *= style.opacity
    keep = a > style.min_alpha
    return ys[keep] + 1, xs[keep] + 1, a[keep].astype(np.float32)


def ink_alpha(d: np.ndarray, near: float, style: OutlineStyle, far: float = 1e9) -> np.ndarray:
    """Dense version of :func:`ink_points` (float32 opacity image, same shape as ``d``)."""
    ys, xs, al = ink_points(d, near, style, far)
    a = np.zeros(np.shape(d), np.float32)
    a[ys, xs] = al
    return a


def composite_points(img: np.ndarray, pts, src_shape, style: OutlineStyle) -> int:
    """Darken ``img`` (H, W, 3 uint8, in place) at sparse ink points given in a
    ``src_shape`` (h, w) grid; each source pixel covers a block of the image."""
    ys, xs, al = pts
    n = int(ys.size)
    if n == 0:
        return 0
    H, W = img.shape[:2]
    h, w = src_shape
    ry, rx = H / float(h), W / float(w)
    by = (ys * ry).astype(np.intp)
    bx = (xs * rx).astype(np.intp)
    ny = max(1, int(round(ry)))
    nx = max(1, int(round(rx)))
    # one gather + one scatter over all covered pixels (flat indices)
    offs = [(dy, dx) for dy in range(ny) for dx in range(nx)]
    flat = np.empty(n * len(offs), np.intp)
    for i, (dy, dx) in enumerate(offs):
        yy = np.minimum(by + dy, H - 1) if dy else by
        xx = np.minimum(bx + dx, W - 1) if dx else bx
        np.add(yy * W, xx, out=flat[i * n:(i + 1) * n])
    a8 = (al * 256.0).astype(np.uint16)              # integer blend: (p*(256-a) + ink*a) >> 8
    a = np.tile(a8, len(offs))[:, None]
    flat_img = img.reshape(-1, 3)
    px = flat_img[flat].astype(np.uint16)
    px *= 256 - a
    px += np.asarray(style.color, np.uint16)[None, :] * a
    px >>= 8
    flat_img[flat] = px
    return n


def composite_ink(img: np.ndarray, alpha_half: np.ndarray, style: OutlineStyle) -> int:
    """Dense-alpha variant of :func:`composite_points`."""
    ys, xs = np.nonzero(alpha_half > style.min_alpha)
    return composite_points(img, (ys, xs, alpha_half[ys, xs]), alpha_half.shape, style)


def luminance_edges(img_small: np.ndarray, style: OutlineStyle) -> np.ndarray:
    """Fallback when no depth is available: Sobel on luminance (half-res input).

    Noisier than the depth version (textures produce lines), so the thresholds are
    high and only strong edges are inked.
    """
    f = img_small.astype(np.float32)
    lum = f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[1:-1, 1:-1] = (lum[:-2, 2:] + 2 * lum[1:-1, 2:] + lum[2:, 2:]
                      - lum[:-2, :-2] - 2 * lum[1:-1, :-2] - lum[2:, :-2])
    gy[1:-1, 1:-1] = (lum[2:, :-2] + 2 * lum[2:, 1:-1] + lum[2:, 2:]
                      - lum[:-2, :-2] - 2 * lum[:-2, 1:-1] - lum[:-2, 2:])
    g = np.sqrt(gx * gx + gy * gy)
    a = np.clip((g - 140.0) / 220.0, 0.0, 1.0) * style.opacity * 0.8
    return a.astype(np.float32)
