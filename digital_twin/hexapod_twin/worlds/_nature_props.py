"""Private prop helpers for the Forest and Rocky Highlands worlds (worlds-nature).

Builds on :mod:`props` (same :class:`props.Mesh`, foliage-UV and batching conventions):

* :func:`forest_oak`  - tall broadleaf with a forked trunk: 3-5 bent branches, each carrying
  a noise-displaced foliage cluster, plus a crown cluster; one vertical colour gradient over
  the whole crown (dark interior/bottom -> sunlit yellow-green top).
* :func:`fern`        - arching fronds with paired pinnae (double-sided, upward-lit normals).
* :func:`mushroom`    - small stylised toadstools (cap + stem), UVs for ``_nature_tex.mushroom_strip``.
* :func:`moss_cap`    - a moss blanket over the upward-facing part of a rock / log mesh.
* :func:`bend`        - wind bend (quadratic shear with height), for wind-bent alpine pines.
* :func:`branch_stick`, :func:`stone_course` - fallen branches and dry-stone-wall stones.
* :func:`placed_log`  - a fallen log lying on sloped ground (mesh + collider end points).

Everything here decorates SIMULATED test environments.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

from . import props as P

VERSION = "6"          # bump when a generator's output changes (part of the world cache key)
Mesh = P.Mesh


# =============================================================================
# trees
# =============================================================================
def _bezier(p0, p1, p2, k: int = 6) -> np.ndarray:
    t = np.linspace(0, 1, k)[:, None]
    return ((1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2).astype(np.float32)


def forest_oak(seed: int = 0, height: float = 9.0, variant: int = 0, variants: int = 8, subdiv: int = 2,
               trunk_frac: float = 0.52, r0: float = None, crown: float = 1.0) -> Tuple[Mesh, Mesh, float]:
    """(wood mesh: trunk + branches, crown mesh, trunk base radius). Origin at the trunk base.

    The trunk has a flared root base; 3-5 branches fork off the upper trunk and each carries a
    clustered canopy, so the silhouette reads as a real oak/beech rather than a lollipop."""
    rng = np.random.default_rng(seed)
    th = height * trunk_frac * rng.uniform(0.92, 1.08)
    r0 = r0 if r0 is not None else 0.10 + 0.020 * height
    tr = P.trunk(th, r0, r0 * 0.55, seed, lean=0.10, segments=12, rings=9, flare=1.75)
    zs = tr.v[:, 2]
    top = tr.v[zs > th * 0.97].mean(0)
    wood: List[Mesh] = [tr]
    crowns: List[Mesh] = []
    cr = height * 0.19 * crown
    nb = int(rng.integers(3, 6))
    a0 = rng.uniform(0, 2 * math.pi)
    for b in range(nb):
        a = a0 + 2 * math.pi * b / nb + rng.uniform(-0.35, 0.35)
        fz = rng.uniform(0.62, 0.97)
        start = np.array([top[0] * fz ** 1.5, top[1] * fz ** 1.5, th * fz], np.float32)
        L = height * rng.uniform(0.20, 0.30)
        el = math.radians(rng.uniform(28, 55))
        d = np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)], np.float32)
        end = start + d * L
        mid = start + d * L * 0.5 + np.array([0, 0, L * 0.12], np.float32)
        path = _bezier(start, mid, end, 6)
        rad = np.linspace(r0 * 0.42, r0 * 0.16, len(path)).astype(np.float32)
        wood.append(P.tube(path, rad, segments=7, cap_top=True, uv_v_scale=1.0 / (2 * math.pi * r0) * 0.5))
        rr = cr * rng.uniform(0.75, 1.0)
        cp = P.canopy(seed * 31 + b, rr, clusters=int(rng.integers(5, 7)), height=rr * 1.25, variant=variant,
                      variants=variants, subdiv=subdiv, puff=0.5)
        crowns.append(P.transform(cp, P.rot_z(rng.uniform(0, 6.28)), end - np.array([0, 0, rr * 0.45], np.float32)))
    cp = P.canopy(seed * 7 + 1, cr * 1.15, clusters=7, height=cr * 1.5, variant=variant, variants=variants,
                  subdiv=subdiv, puff=0.55)
    crowns.append(P.transform(cp, None, top + np.array([0, 0, cr * 0.15], np.float32)))
    crown_m = P.merge(crowns)
    z0, z1 = crown_m.v[:, 2].min(), crown_m.v[:, 2].max()
    crown_m = P.foliage_uv(crown_m, variant, variants, z0, z1, center=(top[0], top[1], (z0 + z1) * 0.45),
                           interior=0.35)
    return P.merge(wood), crown_m, r0


def forest_pine(seed: int = 0, height: float = 13.0, variant: int = 0, variants: int = 8, radius: float = None,
                tiers: int = None, bare: float = 0.30, teeth: int = 8, segments: int = 24) -> Tuple[Mesh, Mesh, float]:
    """Tall forest pine/spruce: a bare lower trunk (``bare`` * height), then many narrow, jagged,
    slightly drooping tiers whose tips curl up a little (stylised anime conifer).
    Returns (trunk, foliage, trunk base radius); origin at the trunk base."""
    rng = np.random.default_rng(seed)
    radius = radius if radius is not None else height * 0.12
    tiers = tiers if tiers is not None else int(rng.integers(8, 11))
    r_tr = 0.06 + 0.012 * height
    tr = P.trunk(height * 0.75, r_tr, r_tr * 0.35, seed, lean=0.03, segments=10, rings=6, flare=1.45)
    nz = P.Noise3(seed + 3)
    parts = []
    base = height * bare
    for k in range(tiers):
        f_ = k / max(tiers - 1, 1)
        z0 = base + (height - base) * f_ ** 0.9 * 0.86
        r = radius * (1.0 - 0.85 * f_) ** 0.9 * rng.uniform(0.9, 1.1)
        hgt = max((height - base) / tiers * 1.7, r * 0.55)
        ring_n = 4
        verts = []
        ph = rng.uniform(0, 6.28)
        for i in range(ring_n + 1):
            t = i / ring_n
            for s in range(segments + 1):
                a = 2 * math.pi * s / segments
                saw = ((a * teeth / (2 * math.pi) + ph) % 1.0)
                tooth = 1.0 - 0.42 * abs(saw - 0.5) * 2 * t                 # deep sawtooth at the rim
                rr = r * t * tooth
                zz = z0 + hgt * (1 - t) - 0.22 * hgt * t ** 2 + 0.10 * hgt * t ** 4 * (1 - abs(saw - 0.5) * 2)
                verts.append((rr * math.cos(a), rr * math.sin(a), zz))
        verts = np.array(verts, np.float32)
        verts[:, :2] *= (1 + 0.10 * nz(verts * 1.2, octaves=2))[:, None]
        Rn = segments + 1
        fc = []
        for i in range(ring_n):
            for s in range(segments):
                a0, a1 = i * Rn + s, i * Rn + s + 1
                b0, b1 = a0 + Rn, a1 + Rn
                fc += [(a0, b1, a1), (a0, b0, b1)]
        cidx = len(verts)
        verts = np.vstack([verts, [[0, 0, z0 - 0.02 * hgt]]])
        rim0 = ring_n * Rn
        for s in range(segments):
            fc.append((cidx, rim0 + s + 1, rim0 + s))
        m = P.make_mesh(verts, np.array(fc, np.int32))
        if np.mean(m.n[:Rn * 2, 2]) < 0:
            m = P.make_mesh(verts, np.array(fc, np.int32)[:, ::-1])
        parts.append(m)
    fol = P.merge(parts)
    z0, z1 = fol.v[:, 2].min(), fol.v[:, 2].max()
    fol = P.foliage_uv(fol, variant, variants, z0, z1, center=(0, 0, z0), interior=0.5)
    return tr, fol, r_tr


def bend(m: Mesh, direction: Tuple[float, float], amount: float, height: float) -> Mesh:
    """Wind bend: shift xy by ``amount * (z / height)^2`` along ``direction`` (normals kept)."""
    d = np.asarray(direction, np.float32)
    d = d / max(np.linalg.norm(d), 1e-9)
    out = m.copy()
    t = np.clip(out.v[:, 2] / height, 0, None) ** 2
    out.v[:, 0] += d[0] * amount * t
    out.v[:, 1] += d[1] * amount * t
    return out


def windswept_pine(seed: int, height: float, variant: int, direction=(1.0, 0.0), lean: float = 0.25,
                   radius: float = 1.4) -> Tuple[Mesh, Mesh, float]:
    """Alpine pine bent by the prevailing wind (foliage tiers shifted downwind, sparser windward)."""
    rng = np.random.default_rng(seed)
    tr, fo, r = P.pine(seed, height, tiers=int(rng.integers(5, 8)), variant=variant, radius=radius)
    d = np.asarray(direction, np.float32)
    d /= np.linalg.norm(d)
    # squash the windward side of the foliage (flag-tree look)
    v = fo.v.copy()
    side = v[:, 0] * d[0] + v[:, 1] * d[1]
    k = np.where(side < 0, 0.55, 1.15).astype(np.float32)
    v[:, 0] = v[:, 0] * k
    v[:, 1] = v[:, 1] * k
    fo = Mesh(v, fo.n, fo.uv, fo.f)
    return bend(tr, d, lean * height, height), bend(fo, d, lean * height, height), r


# =============================================================================
# understorey
# =============================================================================
def _double_sided(v: np.ndarray, f: np.ndarray, uv: np.ndarray, up: float = 0.6) -> Mesh:
    """Thin-leaf mesh: both windings, normals biased upward so both sides light like foliage."""
    m = P.make_mesh(v, f, uv)
    n = m.n.copy()
    n[n[:, 2] < 0] *= -1
    n = n * (1 - up) + np.array([0, 0, 1.0], np.float32) * up
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return Mesh(m.v, n.astype(np.float32), m.uv, np.vstack([f, f[:, ::-1]]).astype(np.int32))


def fern(seed: int = 0, fronds: int = 7, length: float = 0.45, variant: int = 0, variants: int = 8,
         droop: float = 0.55, pinnae: int = 9) -> Mesh:
    """Fern clump: arching fronds with paired, tapering pinnae. UV u = variant column,
    v = 0.1 at the frond base -> ~0.95 at the tips (fern strip: dark base, bright tips)."""
    rng = np.random.default_rng(seed)
    V, F, UV = [], [], []
    for fr in range(fronds):
        a = 2 * math.pi * fr / fronds + rng.uniform(-0.3, 0.3)
        L = length * rng.uniform(0.7, 1.1)
        e0 = math.radians(rng.uniform(48, 72))
        dr = droop * rng.uniform(0.8, 1.2)
        hd = np.array([math.cos(a), math.sin(a), 0], np.float32)
        side = np.array([-math.sin(a), math.cos(a), 0], np.float32)
        u = (variant + 0.5 + rng.uniform(-0.3, 0.3)) / variants
        K = pinnae + 2
        ts = np.linspace(0, 1, K)
        spine = np.array([hd * (t * L * math.cos(e0)) + np.array([0, 0, L * (t * math.sin(e0) - dr * t * t)])
                          for t in ts], np.float32)
        spine[:, 2] += 0.01
        tang = np.gradient(spine, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        # spine ribbon
        w = 0.004
        b0 = len(V)
        for i, t in enumerate(ts):
            V += [spine[i] - side * w, spine[i] + side * w]
            UV += [(u, 0.1 + 0.6 * t)] * 2
        for i in range(K - 1):
            p = b0 + 2 * i
            F += [(p, p + 1, p + 3), (p, p + 3, p + 2)]
        # pinnae
        for i in range(1, K - 1):
            t = ts[i]
            pl = L * 0.30 * math.sin(math.pi * min(t * 1.15, 1.0)) ** 0.7 * (1 - 0.35 * t) + 0.01
            pw = pl * 0.22
            for sgn in (-1, 1):
                sd = side * sgn
                tip = spine[i] + sd * pl + tang[i] * pl * 0.45 - np.array([0, 0, pl * 0.25], np.float32)
                c0 = spine[i] - tang[i] * pw
                c1 = spine[i] + tang[i] * pw
                mid = spine[i] + sd * pl * 0.5 + tang[i] * pl * 0.2 + np.array([0, 0, pl * 0.05], np.float32)
                q = len(V)
                V += [c0, c1, mid, tip]
                UV += [(u, 0.15 + 0.6 * t), (u, 0.15 + 0.6 * t), (u, 0.4 + 0.5 * t), (u, 0.55 + 0.4 * t)]
                F += [(q, q + 2, q + 1), (q + 1, q + 2, q + 3), (q, q + 3, q + 2)]
    return _double_sided(np.array(V, np.float32), np.array(F, np.int32), np.array(UV, np.float32), up=0.55)


def mushroom(seed: int = 0, height: float = 0.07, cap_r: float = 0.035, kind: int = 0, kinds: int = 2) -> Mesh:
    """Stylised toadstool: slightly bent stem + domed cap with a rim. UV: u = cap colour column,
    v 0.2 stem, 0.5 gills (underside), 0.6..0.98 cap (brighter at the top)."""
    rng = np.random.default_rng(seed)
    u = (kind + 0.5) / kinds
    lean = rng.normal(0, 0.15, 2) * height
    stem = P.tube(np.array([[0, 0, -0.01], [lean[0] * 0.4, lean[1] * 0.4, height * 0.5], [lean[0], lean[1], height]]),
                  np.array([cap_r * 0.32, cap_r * 0.26, cap_r * 0.24]), segments=8, cap_top=False)
    stem.uv[:] = (u, 0.2)
    v0, f = P._ico(2)
    v = v0.copy()
    up = v[:, 2] >= -0.05
    v[:, 2] = np.where(up, v[:, 2] * 0.62, -0.05 * 0.62)          # dome with a flat underside
    v *= cap_r
    v += np.array([lean[0], lean[1], height], np.float32)
    cap = P.make_mesh(v, f)
    hz = np.clip((v[:, 2] - height) / (cap_r * 0.62), 0, 1)
    cap.uv = np.stack([np.full(len(v), u), np.where(up, 0.6 + 0.38 * hz, 0.5)], 1).astype(np.float32)
    return P.merge([stem, cap])


def moss_cap(m: Mesh, thickness: float, nz_min: float = 0.35, seed: int = 0, uv_scale: float = 1.0,
             patchy: float = 0.25) -> Mesh:
    """Moss blanket on the upward-facing faces of ``m`` (a rock or log), pushed out along the
    vertex normals by up to ``thickness`` (thinner toward the edge so it hugs the surface).
    ``patchy`` adds noise to the coverage threshold. UVs: planar (x, y) * uv_scale."""
    fn = np.cross(m.v[m.f[:, 1]] - m.v[m.f[:, 0]], m.v[m.f[:, 2]] - m.v[m.f[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    nz = P.Noise3(seed + 99)
    cen = m.v[m.f].mean(1)
    thr = nz_min + patchy * nz(cen * 3.0, octaves=2)
    keep = fn[:, 2] > thr
    if keep.sum() < 4:
        keep = fn[:, 2] > np.quantile(fn[:, 2], 0.7)
    f = m.f[keep]
    used = np.unique(f)
    remap = -np.ones(len(m.v), np.int64)
    remap[used] = np.arange(len(used))
    n = m.n[used]
    w = np.clip((n[:, 2] - nz_min) / 0.4, 0, 1)
    v = m.v[used] + n * (thickness * (0.35 + 0.65 * w))[:, None]
    uv = np.stack([v[:, 0] * uv_scale, v[:, 1] * uv_scale], 1)
    return Mesh(v.astype(np.float32), n.astype(np.float32), uv.astype(np.float32), remap[f].astype(np.int32))


def branch_stick(seed: int, length: float = 0.9, radius: float = 0.025) -> Mesh:
    """Fallen branch lying on z = 0 along +x, with one or two side twigs (bark UVs)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-length / 2, length / 2, 5)
    path = np.column_stack([x, rng.normal(0, 0.03, 5), np.full(5, radius)]).astype(np.float32)
    parts = [P.tube(path, np.linspace(radius, radius * 0.55, 5).astype(np.float32), 6, True, uv_v_scale=4.0)]
    for k in range(int(rng.integers(1, 3))):
        i = int(rng.integers(1, 4))
        a = rng.choice([-1, 1]) * rng.uniform(0.5, 1.1)
        L = length * rng.uniform(0.2, 0.35)
        d = np.array([math.cos(a), math.sin(a), 0.15], np.float32)
        tw = np.array([path[i], path[i] + d * L * 0.5, path[i] + d * L], np.float32)
        tw[:, 2] = np.maximum(tw[:, 2], radius * 0.5)
        parts.append(P.tube(tw, np.array([radius * 0.5, radius * 0.4, radius * 0.25], np.float32), 5, True,
                            uv_v_scale=4.0))
    return P.merge(parts)


def log_mesh(length: float = 1.6, radius: float = 0.14, seed: int = 0, segments: int = 14) -> Mesh:
    """Fallen log along +x resting on z = 0: bark tube plus end caps whose UVs are a tiny planar
    patch (reads as an end-grain smudge instead of a stretched bark spiral)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-length / 2, length / 2, 6)
    path = np.column_stack([x, rng.normal(0, 0.02, 6), np.full(6, radius)]).astype(np.float32)
    rad = (radius * (1 + rng.normal(0, 0.05, 6))).astype(np.float32)
    body = P.tube(path, rad, segments, cap_top=False, uv_v_scale=1.0 / (2 * math.pi * radius) * 0.5)
    caps = []
    for end, sgn in ((0, -1.0), (len(path) - 1, 1.0)):
        c = path[end]
        V = [c + np.array([sgn * 0.004, 0, 0], np.float32)]
        for k in range(segments + 1):
            th = 2 * math.pi * k / segments
            V.append(c + np.array([0, rad[end] * 0.97 * math.cos(th), rad[end] * 0.97 * math.sin(th)], np.float32))
        V = np.array(V, np.float32)
        F = np.array([(0, k + 1, k + 2) for k in range(segments)], np.int32)
        uv = np.stack([0.02 + (V[:, 1] - c[1]) * 0.15, 0.02 + (V[:, 2] - c[2]) * 0.15], 1)
        cm = P.make_mesh(V, F, uv)
        if np.sign(cm.n[0, 0]) != sgn:
            cm = P.make_mesh(V, F[:, ::-1], uv)
        caps.append(cm)
    return P.merge([body] + caps)


def placed_log(seed: int, gh, x: float, y: float, yaw: float, length: float, radius: float):
    """A fallen log centred at (x, y) lying along ``yaw`` on the terrain.

    Returns (mesh in world coords, collider (x0, y0, z0, x1, y1, z1) at the log axis, pitch).
    The log rests on its lower end points; the collider capsule sits inside the visual log."""
    c, s = math.cos(yaw), math.sin(yaw)
    x0, y0 = x - c * length / 2, y - s * length / 2
    x1, y1 = x + c * length / 2, y + s * length / 2
    # rest on the higher of (end, quarter, middle) samples so the log never sinks deeply
    zs = [gh(x + c * t * length / 2, y + s * t * length / 2) for t in np.linspace(-1, 1, 7)]
    z0, z1 = gh(x0, y0), gh(x1, y1)
    slope = (z1 - z0) / length
    lift = max(z - (z0 + slope * (t + 1) * length / 2) for z, t in zip(zs, np.linspace(-1, 1, 7)))
    z0 += lift - 0.03
    z1 += lift - 0.03
    pitch = math.atan2(z1 - z0, length)
    m = log_mesh(length, radius, seed=seed, segments=14)
    R = P.rot_z(yaw) @ P.rot_y(-pitch)
    mid = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1))
    mw = P.transform(m, R, mid)
    col = (x0 + c * radius * 1.05, y0 + s * radius * 1.05, z0 + radius * 0.95,
           x1 - c * radius * 1.05, y1 - s * radius * 1.05, z1 + radius * 0.95)
    return mw, col, pitch


def stone_course(points: Sequence[Tuple[float, float, float]], seed: int, gh, size=(0.32, 0.22, 0.18),
                 courses: int = 3, closed: bool = True) -> Mesh:
    """Dry-stone wall: stones laid along a polyline in ``courses`` staggered layers, the top
    course as upright cap stones. ``points`` = [(x, y, angle)] from ``terrain.ring_positions``."""
    rng = np.random.default_rng(seed)
    pts = [(p[0], p[1]) for p in points]
    if closed:
        pts.append(pts[0])
    out = []
    k = 0
    for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
        L = math.hypot(xb - xa, yb - ya)
        yaw = math.atan2(yb - ya, xb - xa)
        for c in range(courses):
            step = size[0] * (0.9 if c < courses - 1 else 0.6)
            n = max(1, int(L / step))
            off = (0.5 if c % 2 else 0.0) * step
            for i in range(n):
                t = min((i * step + off + step * 0.5) / L, 1.0)
                x, y = xa + (xb - xa) * t, ya + (yb - ya) * t
                z = gh(x, y)
                if c < courses - 1:
                    sz = (size[0] * rng.uniform(0.85, 1.15), size[1] * rng.uniform(0.8, 1.2),
                          size[2] * rng.uniform(0.8, 1.2))
                    zc = z - 0.04 + c * size[2] * 0.85
                    for side in (-1, 1):                  # two faces of the wall
                        st = P.rock(seed * 1000 + k, sz, subdiv=1, roughness=0.18, flat_bottom=0.3)
                        k += 1
                        jx = rng.normal(0, 0.015)
                        dx, dy = -math.sin(yaw) * side * size[1] * 0.42, math.cos(yaw) * side * size[1] * 0.42
                        out.append(P.transform(st, P.rot_z(yaw + rng.normal(0, 0.12)), (x + dx + jx, y + dy, zc)))
                else:
                    sz = (size[1] * rng.uniform(0.7, 0.95), size[1] * rng.uniform(1.4, 1.8),
                          size[2] * rng.uniform(1.2, 1.6))
                    st = P.rock(seed * 1000 + k, sz, subdiv=1, roughness=0.2, flat_bottom=0.3)
                    k += 1
                    zc = z - 0.04 + c * size[2] * 0.85
                    out.append(P.transform(st, P.rot_z(yaw + rng.normal(0, 0.15)), (x, y, zc)))
    return P.merge(out)
