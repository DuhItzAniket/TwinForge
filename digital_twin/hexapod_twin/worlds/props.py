"""Procedural prop meshes (stylised): rocks, broadleaf trees, pines, bushes, grass tufts,
flowers, logs and low-poly background trees/hills, plus batching and MuJoCo I/O.

A mesh is a :class:`Mesh` (vertices, normals, uv, faces). Foliage meshes use the UV
convention of :func:`textures.foliage_gradient`: ``u`` picks a colour-variant column,
``v`` runs from 0 (bottom / shaded interior) to 1 (sunlit top), so one small gradient
texture gives every instance its own hue and a soft vertical light ramp.

Static decoration should be **batched**: :func:`merge` many transformed instances into one
mesh (one geom, one draw call) per area chunk, see :func:`scatter_batch`. IR-visible
obstacles (trunks, boulders) are separate group-0 geoms; for trees use a simple collision
cylinder (``tree_collider``) hidden inside the visual trunk mesh.

Write with :func:`write_msh` (MuJoCo binary .msh, fast to load) through the world cache
and reference with ``base.mesh_asset_xml``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

VERSION = "3"


# =============================================================================
# Mesh container + utilities
# =============================================================================
@dataclass
class Mesh:
    v: np.ndarray           # (N, 3) float32 positions
    n: np.ndarray           # (N, 3) float32 unit normals
    uv: np.ndarray          # (N, 2) float32
    f: np.ndarray           # (M, 3) int32 (counter-clockwise seen from outside)

    @property
    def nvert(self) -> int:
        return len(self.v)

    @property
    def nface(self) -> int:
        return len(self.f)

    def copy(self) -> "Mesh":
        return Mesh(self.v.copy(), self.n.copy(), self.uv.copy(), self.f.copy())

    def bounds(self):
        return self.v.min(0), self.v.max(0)


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    L = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(L, 1e-12)).astype(np.float32)


def make_mesh(v, f, uv=None, n=None) -> Mesh:
    v = np.asarray(v, np.float32)
    f = np.asarray(f, np.int32)
    uv = np.zeros((len(v), 2), np.float32) if uv is None else np.asarray(uv, np.float32)
    n = vertex_normals(v, f) if n is None else np.asarray(n, np.float32)
    return Mesh(v, n, uv, f)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def align_z_to(nrm) -> np.ndarray:
    """Rotation taking +z to the unit vector ``nrm`` (for tilting props onto slopes)."""
    z = np.array([0, 0, 1.0])
    nv = np.asarray(nrm, float)
    nv = nv / np.linalg.norm(nv)
    ax = np.cross(z, nv)
    s = np.linalg.norm(ax)
    c = float(z @ nv)
    if s < 1e-9:
        return np.eye(3, dtype=np.float32)
    ax /= s
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return (np.eye(3) + K * s + K @ K * (1 - c)).astype(np.float32)


def transform(m: Mesh, R=None, t=(0, 0, 0), scale=1.0, uv_offset=(0.0, 0.0), uv_scale=(1.0, 1.0)) -> Mesh:
    """Rotate (3x3), scale (scalar or xyz) and translate a mesh; optionally remap UVs."""
    R = np.eye(3, dtype=np.float32) if R is None else np.asarray(R, np.float32)
    sc = np.broadcast_to(np.asarray(scale, np.float32), (3,))
    v = (m.v * sc) @ R.T + np.asarray(t, np.float32)
    n = (m.n / sc) @ R.T
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    uv = m.uv * np.asarray(uv_scale, np.float32) + np.asarray(uv_offset, np.float32)
    f = m.f
    if np.prod(sc) < 0:
        f = f[:, ::-1]
    return Mesh(v.astype(np.float32), n.astype(np.float32), uv.astype(np.float32), f.copy())


def merge(meshes: Sequence[Mesh]) -> Mesh:
    """Concatenate meshes into one (for batching static decoration)."""
    meshes = [m for m in meshes if m is not None and m.nvert]
    if not meshes:
        raise ValueError("nothing to merge")
    off = np.cumsum([0] + [m.nvert for m in meshes[:-1]])
    return Mesh(np.concatenate([m.v for m in meshes]), np.concatenate([m.n for m in meshes]),
                np.concatenate([m.uv for m in meshes]),
                np.concatenate([m.f + o for m, o in zip(meshes, off)]).astype(np.int32))


def write_msh(path, m: Mesh) -> None:
    """MuJoCo legacy binary MSH (positions, normals, texcoords, faces)."""
    if m.nvert < 4:
        raise ValueError("MSH needs >= 4 vertices")
    with open(path, "wb") as fh:
        np.array([m.nvert, m.nvert, m.nvert, m.nface], np.int32).tofile(fh)
        np.ascontiguousarray(m.v, np.float32).tofile(fh)
        np.ascontiguousarray(m.n, np.float32).tofile(fh)
        np.ascontiguousarray(m.uv, np.float32).tofile(fh)
        np.ascontiguousarray(m.f, np.int32).tofile(fh)


def cache_mesh(cache, name: str, make) -> "Path":
    """Write ``make()`` (a Mesh) once into the world cache as ``name.msh``; returns the path."""
    return cache.file(name + ".msh", lambda p: write_msh(p, make()))


# =============================================================================
# 3D value noise (for displacement), periodic lattice
# =============================================================================
class Noise3:
    def __init__(self, seed: int = 0, size: int = 32):
        self.g = np.random.default_rng(seed).random((size, size, size)).astype(np.float32)
        self.size = size

    def __call__(self, p: np.ndarray, freq: float = 1.0, octaves: int = 3) -> np.ndarray:
        p = np.asarray(p, np.float32)
        acc = np.zeros(len(p), np.float32)
        amp, tot, fq = 1.0, 0.0, freq
        for o in range(octaves):
            c = (p * fq + 7.31 * o) % self.size
            acc += amp * (ndi.map_coordinates(self.g, c.T, order=1, mode="grid-wrap") - 0.5)
            tot += amp
            amp *= 0.5
            fq *= 2.0
        return acc / tot * 2.0          # ~[-1, 1]


# =============================================================================
# Primitives
# =============================================================================
def icosphere(subdiv: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdiv):
        cache = {}
        nf = []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[key] = len(v) - 1
            return cache[key]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v, np.float32), np.array(f, np.int32)


_ICO = {}


def _ico(subdiv):
    if subdiv not in _ICO:
        _ICO[subdiv] = icosphere(subdiv)
    return _ICO[subdiv]


def blob(radius: float = 1.0, subdiv: int = 2, seed: int = 0, amp: float = 0.25, freq: float = 1.6,
         octaves: int = 3, squash: float = 1.0) -> Mesh:
    """Noise-displaced sphere (base of rocks, canopy clusters, bushes)."""
    v0, f = _ico(subdiv)
    nz = Noise3(seed)
    d = nz(v0 * 2.0 + seed * 0.37, freq=freq, octaves=octaves)
    v = v0 * (1.0 + amp * d)[:, None] * radius
    v[:, 2] *= squash
    return make_mesh(v, f)


def tube(path: np.ndarray, radii: np.ndarray, segments: int = 10, cap_top: bool = True,
         uv_v_scale: float = 1.0, uv_u_scale: float = 1.0) -> Mesh:
    """Generalised cylinder along a polyline (rings perpendicular to the path).
    UV: u wraps around (0..u_scale, seam duplicated), v = arc length * v_scale."""
    path = np.asarray(path, np.float32)
    K = len(path)
    tang = np.gradient(path, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    ref = np.array([1, 0, 0], np.float32)
    verts, uvs = [], []
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    for i in range(K):
        t = tang[i]
        a = np.cross(t, ref)
        if np.linalg.norm(a) < 1e-4:
            a = np.cross(t, [0, 1, 0])
        a /= np.linalg.norm(a)
        b = np.cross(t, a)
        for k in range(segments + 1):
            th = 2 * math.pi * k / segments
            verts.append(path[i] + radii[i] * (math.cos(th) * a + math.sin(th) * b))
            uvs.append((k / segments * uv_u_scale, s[i] * uv_v_scale))
    f = []
    R = segments + 1
    for i in range(K - 1):
        for k in range(segments):
            a0, a1 = i * R + k, i * R + k + 1
            b0, b1 = a0 + R, a1 + R
            f += [(a0, a1, b1), (a0, b1, b0)]
    verts = np.array(verts, np.float32)
    f = np.array(f, np.int32)
    # check orientation (normals should point away from the axis)
    m = make_mesh(verts, f, np.array(uvs, np.float32))
    c = path[np.clip(np.arange(len(verts)) // R, 0, K - 1)]
    if np.mean(np.sum(m.n * (verts - c), axis=1)) < 0:
        f = f[:, ::-1]
        m = make_mesh(verts, f, np.array(uvs, np.float32))
    if cap_top:
        top = len(verts)
        cv = np.vstack([verts, path[-1][None]])
        cf = [(top, (K - 1) * R + k, (K - 1) * R + k + 1) for k in range(segments)]
        cf = np.array(cf, np.int32)
        tmp = make_mesh(cv, np.vstack([f, cf]), np.vstack([m.uv, [[0.5, s[-1] * uv_v_scale]]]))
        if np.dot(tmp.n[top], tang[-1]) < 0:
            cf = cf[:, ::-1]
        m = make_mesh(cv, np.vstack([f, cf]), np.vstack([m.uv, [[0.5, s[-1] * uv_v_scale]]]))
    return m


def foliage_uv(m: Mesh, variant: int, variants: int, z0: float, z1: float, center=None, interior: float = 0.35,
               u_span: float = 0.8) -> Mesh:
    """Assign foliage-gradient UVs: u inside the variant's column (planar x/y projection for
    a little texture variation), v = blend of normalised height and outward-ness."""
    v = m.v
    h = np.clip((v[:, 2] - z0) / max(z1 - z0, 1e-6), 0, 1)
    if center is None:
        center = v.mean(0)
    out = v - np.asarray(center, np.float32)
    r = np.linalg.norm(out[:, :2], axis=1)
    rn = r / max(r.max(), 1e-6)
    up = np.clip(m.n[:, 2] * 0.5 + 0.5, 0, 1)
    vv = np.clip((1 - interior) * (0.6 * h + 0.4 * up) + interior * rn, 0.02, 0.98)
    px = (v[:, 0] + 0.7 * v[:, 1])
    px = (px - px.min()) / max(px.max() - px.min(), 1e-6)
    u = (variant + 0.5 + (px - 0.5) * u_span) / variants
    m = m.copy()
    m.uv = np.stack([u, vv], 1).astype(np.float32)
    return m


# =============================================================================
# Props
# =============================================================================
def rock(seed: int = 0, size=(1.0, 0.8, 0.6), subdiv: int = 3, roughness: float = 0.28, uv_scale: float = 0.8,
         flat_bottom: float = 0.25) -> Mesh:
    """Boulder: displaced icosphere with chunky facets, flattened base (sinks into the ground).
    UVs: oblique planar projection (tileable rock texture, no seams). Origin at the base centre."""
    rng = np.random.default_rng(seed)
    v0, f = _ico(subdiv)
    nz = Noise3(seed + 1)
    big = nz(v0 * 1.3 + seed, freq=1.0, octaves=2)
    small = nz(v0 * 3.0 + seed * 2, freq=1.0, octaves=3)
    v = v0 * (1 + roughness * big + 0.08 * small)[:, None]
    # chunky facets: pull vertices toward a few random planes
    for _ in range(4):
        nrm = rng.normal(size=3)
        nrm /= np.linalg.norm(nrm)
        d = v @ nrm
        cut = np.quantile(d, 0.86)
        v -= np.clip(d - cut, 0, None)[:, None] * nrm * 0.8
    v *= np.asarray(size, np.float32) * 0.5
    zb = v[:, 2].min() + flat_bottom * (v[:, 2].max() - v[:, 2].min())
    v[:, 2] = np.maximum(v[:, 2], zb)
    v[:, 2] -= zb
    uv = np.stack([(v[:, 0] + 0.45 * v[:, 2]) * uv_scale, (v[:, 1] * 0.8 + v[:, 2]) * uv_scale], 1)
    return make_mesh(v, f, uv)


def trunk(height: float = 2.5, r0: float = 0.16, r1: float = 0.07, seed: int = 0, lean: float = 0.08,
          segments: int = 10, rings: int = 8, flare: float = 1.6) -> Mesh:
    """Tapered, slightly bent trunk with a flared root base. UV: bark tile (u around, v up)."""
    rng = np.random.default_rng(seed)
    z = np.linspace(0, height, rings)
    bend = rng.normal(size=2) * lean
    wob = rng.normal(size=(rings, 2)) * lean * 0.25
    xy = np.outer((z / height) ** 1.5, bend) + wob * (z / height)[:, None]
    path = np.column_stack([xy, z])
    rad = r0 + (r1 - r0) * (z / height) ** 0.8
    rad[0] *= flare
    rad[1] *= 1 + (flare - 1) * 0.35
    return tube(path, rad, segments, cap_top=True, uv_v_scale=1.0 / (2 * math.pi * r0) * 0.5, uv_u_scale=1.0)


def canopy(seed: int = 0, radius: float = 1.3, clusters: int = 7, height: float = 1.2, variant: int = 0,
           variants: int = 8, subdiv: int = 2, puff: float = 0.55) -> Mesh:
    """Fluffy stylised canopy: noise-displaced sphere clusters arranged in a dome.
    Origin = canopy base centre. UVs follow :func:`foliage_uv`."""
    rng = np.random.default_rng(seed)
    parts = []
    for k in range(clusters):
        if k == 0:
            c = np.array([0, 0, height * 0.55])
            r = radius * 0.75
        else:
            a = 2 * math.pi * k / (clusters - 1) + rng.uniform(-0.3, 0.3)
            rr = radius * rng.uniform(0.45, 0.7)
            c = np.array([rr * math.cos(a), rr * math.sin(a), height * rng.uniform(0.25, 0.75)])
            r = radius * rng.uniform(0.42, 0.6)
        b = blob(r, subdiv, seed * 31 + k, amp=0.22, freq=2.2, octaves=3, squash=0.85)
        parts.append(transform(b, rot_z(rng.uniform(0, 6.28)), c))
    for k in range(int(clusters * puff)):                       # small puffs on the top/rim
        a = rng.uniform(0, 2 * math.pi)
        rr = radius * rng.uniform(0.3, 0.85)
        c = np.array([rr * math.cos(a), rr * math.sin(a), height * rng.uniform(0.6, 1.0)])
        b = blob(radius * rng.uniform(0.22, 0.32), max(1, subdiv - 1), seed * 57 + k, amp=0.2, freq=2.5, squash=0.9)
        parts.append(transform(b, None, c))
    m = merge(parts)
    z0, z1 = m.v[:, 2].min(), m.v[:, 2].max()
    return foliage_uv(m, variant, variants, z0, z1, center=(0, 0, height * 0.4))


def broadleaf_tree(seed: int = 0, height: float = 4.0, variant: int = 0, variants: int = 8,
                   crown: float = 1.0, subdiv: int = 2) -> Tuple[Mesh, Mesh, float]:
    """(trunk mesh, canopy mesh, trunk base radius). Origin at the trunk base."""
    rng = np.random.default_rng(seed)
    th = height * rng.uniform(0.5, 0.6)
    r0 = 0.10 + 0.03 * height
    tr = trunk(th + 0.4, r0, r0 * 0.45, seed, lean=0.1)
    top = tr.v[np.argmax(tr.v[:, 2])]
    cr = height * 0.36 * crown * rng.uniform(0.9, 1.1)
    cp = canopy(seed + 1, cr, clusters=int(rng.integers(6, 9)), height=height - th + 0.3, variant=variant,
                variants=variants, subdiv=subdiv)
    cp = transform(cp, None, (top[0], top[1], th - 0.35))
    return tr, cp, r0


def pine(seed: int = 0, height: float = 6.0, tiers: int = 6, variant: int = 0, variants: int = 8,
         radius: float = 1.4, segments: int = 14) -> Tuple[Mesh, Mesh, float]:
    """Layered pine: stacked, slightly drooping, noise-jagged cone tiers + a thin trunk.
    Returns (trunk, foliage, trunk radius); origin at the trunk base."""
    rng = np.random.default_rng(seed)
    r_tr = 0.06 + 0.012 * height
    tr = trunk(height * 0.35, r_tr, r_tr * 0.7, seed, lean=0.02, segments=8, rings=4, flare=1.4)
    nz = Noise3(seed + 3)
    parts = []
    base = height * 0.18
    for k in range(tiers):
        f_ = k / max(tiers - 1, 1)
        z0 = base + (height - base) * f_ * 0.82
        r = radius * (1 - 0.82 * f_) * rng.uniform(0.92, 1.08)
        hgt = (height - base) / tiers * 1.9
        # cone with a drooping skirt: rings from apex to rim
        ring_n = 4
        verts, uvs = [], []
        for i in range(ring_n + 1):
            t = i / ring_n
            rr = r * t
            zz = z0 + hgt * (1 - t) - 0.18 * hgt * t ** 2          # droop
            for s in range(segments + 1):
                a = 2 * math.pi * s / segments + k * 0.7
                jag = 1 + 0.18 * (0.5 + 0.5 * math.sin(a * 7 + k)) * t
                p = np.array([rr * jag * math.cos(a), rr * jag * math.sin(a), zz])
                verts.append(p)
                uvs.append((s / segments, 1 - t))
        verts = np.array(verts, np.float32)
        verts[:, :2] *= (1 + 0.12 * nz(verts * 1.5, octaves=2))[:, None]
        Rn = segments + 1
        fc = []
        for i in range(ring_n):
            for s in range(segments):
                a0, a1 = i * Rn + s, i * Rn + s + 1
                b0, b1 = a0 + Rn, a1 + Rn
                fc += [(a0, b1, a1), (a0, b0, b1)]
        # underside (flat-ish disc) so the tier is closed
        cidx = len(verts)
        verts = np.vstack([verts, [[0, 0, z0 - 0.05 * hgt]]])
        rim0 = ring_n * Rn
        for s in range(segments):
            fc.append((cidx, rim0 + s + 1, rim0 + s))
        m = make_mesh(verts, np.array(fc, np.int32))
        if np.mean(m.n[:Rn * 2, 2]) < 0:
            m = make_mesh(verts, np.array(fc, np.int32)[:, ::-1])
        parts.append(m)
    fol = merge(parts)
    z0, z1 = fol.v[:, 2].min(), fol.v[:, 2].max()
    fol = foliage_uv(fol, variant, variants, z0, z1, center=(0, 0, z0), interior=0.45)
    return tr, fol, r_tr


def bush(seed: int = 0, radius: float = 0.45, variant: int = 0, variants: int = 8) -> Mesh:
    """Low rounded bush (a small squat canopy sitting on the ground)."""
    m = canopy(seed, radius, clusters=5, height=radius * 1.2, variant=variant, variants=variants, subdiv=2, puff=0.6)
    v = m.v.copy()
    v[:, 2] -= v[:, 2].min() + radius * 0.12
    m.v = v
    return m


def grass_tuft(seed: int = 0, blades: int = 9, height: float = 0.22, spread: float = 0.06, width: float = 0.012,
               variant: int = 0, variants: int = 8, curl: float = 0.5) -> Mesh:
    """Clump of tapered, curved blades (3-sided wedges so they read from any side).
    UV: u = variant column, v = 0 at the root -> 1 at the tip (base-to-tip gradient)."""
    rng = np.random.default_rng(seed)
    V, UV, F = [], [], []
    segs = 2
    for b in range(blades):
        a = rng.uniform(0, 2 * math.pi)
        r = spread * math.sqrt(rng.uniform(0, 1))
        base = np.array([r * math.cos(a), r * math.sin(a), -0.01])
        h = height * rng.uniform(0.55, 1.1) * (1.0 - 0.35 * r / max(spread, 1e-6))   # taller in the middle
        da = rng.uniform(-0.5, 0.5)
        lean_dir = np.array([math.cos(a + da), math.sin(a + da), 0])                  # splay outwards
        lean = rng.uniform(0.25, 0.7) * curl * (0.5 + r / max(spread, 1e-6))
        w = width * rng.uniform(0.7, 1.3)
        side = np.cross(lean_dir, [0, 0, 1.0])
        u = (variant + 0.5 + rng.uniform(-0.35, 0.35)) / variants
        start = len(V)
        for i in range(segs + 1):
            t = i / segs
            c = base + np.array([0, 0, h * t]) + lean_dir * lean * h * t ** 2
            ww = w * (1 - t) ** 0.9 + 1e-4
            # triangular cross-section: two front corners + back ridge
            for k, off in enumerate((side * ww, -side * ww, -lean_dir * ww * 0.6)):
                V.append(c + off)
                UV.append((u, t if i < segs else 1.0))
        for i in range(segs):
            for k in range(3):
                a0 = start + i * 3 + k
                a1 = start + i * 3 + (k + 1) % 3
                b0, b1 = a0 + 3, a1 + 3
                F += [(a0, a1, b1), (a0, b1, b0)]
    V = np.array(V, np.float32)
    F = np.array(F, np.int32)
    m = make_mesh(V, F, np.array(UV, np.float32))
    # orient: blades are thin, so just make normals face mostly outward/up for nice shading
    n = m.n.copy()
    n[:, 2] = np.abs(n[:, 2]) * 0.6 + 0.4
    m.n = (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)
    return m


def flower(seed: int = 0, color: int = 0, colors: int = 6, height: float = 0.16, petals: int = 5,
           petal_len: float = 0.022) -> Mesh:
    """Stem + flat star of petals + centre. UV: u = colour column of a flower strip
    (see ``flower_strip``), v = 0 stem, 0.5 petals, 0.95 centre."""
    rng = np.random.default_rng(seed)
    u = (color + 0.5) / colors
    stem = tube(np.array([[0, 0, -0.01], [rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), height]]),
                np.array([0.0025, 0.0018]), segments=4, cap_top=False)
    stem.uv[:] = (u, 0.05)
    top = np.array([stem.v[-1, 0], stem.v[-1, 1], height])
    V, F = [top + [0, 0, 0.004]], []
    for k in range(petals):
        a = 2 * math.pi * k / petals + rng.uniform(-0.1, 0.1)
        a1, a2 = a - math.pi / petals * 0.8, a + math.pi / petals * 0.8
        V.append(top + [petal_len * 0.45 * math.cos(a1), petal_len * 0.45 * math.sin(a1), 0.002])
        V.append(top + [petal_len * math.cos(a), petal_len * math.sin(a), -0.003])
        V.append(top + [petal_len * 0.45 * math.cos(a2), petal_len * 0.45 * math.sin(a2), 0.002])
        i = 1 + 3 * k
        F += [(0, i, i + 1), (0, i + 1, i + 2)]
    V = np.array(V, np.float32)
    F = np.array(F, np.int32)
    uv = np.full((len(V), 2), (u, 0.55), np.float32)
    uv[0] = (u, 0.95)
    head = make_mesh(V, F, uv)
    if head.n[0, 2] < 0:
        head = make_mesh(V, F[:, ::-1], uv)
    # double-sided petals: add a flipped copy slightly below
    under = Mesh(head.v - np.array([0, 0, 0.0015], np.float32), -head.n, head.uv.copy(), head.f[:, ::-1].copy())
    return merge([stem, head, under])


def flower_strip(colors: Sequence[Tuple[float, float, float]], stem=(0.25, 0.5, 0.2), center=(1.0, 0.82, 0.25),
                 width: int = 16, height: int = 64) -> np.ndarray:
    """Texture for :func:`flower`: column k = colours[k]; bottom = stem green, middle = petal, top = centre."""
    k = len(colors)
    img = np.zeros((height, width * k, 3), np.float32)
    for i, c in enumerate(colors):
        col = slice(i * width, (i + 1) * width)
        img[:, col] = c
        img[:int(height * 0.2), col] = stem          # v < 0.2 (MuJoCo: v = 0 is image row 0)
        img[int(height * 0.85):, col] = center       # v > 0.85
    return img


def log(length: float = 1.6, radius: float = 0.14, seed: int = 0, segments: int = 12) -> Mesh:
    """Fallen log lying along +x, resting on z = 0 (bark UVs, closed end caps)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-length / 2, length / 2, 6)
    path = np.column_stack([x, rng.normal(0, 0.02, 6), np.full(6, radius)])
    rad = radius * (1 + rng.normal(0, 0.05, 6))
    m = tube(path, rad, segments, cap_top=True, uv_v_scale=1.0 / (2 * math.pi * radius) * 0.5)
    # cap the start too
    s = len(m.v)
    cv = np.vstack([m.v, path[0][None]])
    cf = np.array([(s, k + 1, k) for k in range(segments)], np.int32)
    out = make_mesh(cv, np.vstack([m.f, cf]), np.vstack([m.uv, [[0.5, 0.0]]]))
    if out.n[s, 0] > 0:
        out = make_mesh(cv, np.vstack([m.f, cf[:, ::-1]]), np.vstack([m.uv, [[0.5, 0.0]]]))
    return out


def lowpoly_tree(seed: int = 0, height: float = 8.0, kind: str = "broadleaf", variant: int = 0,
                 variants: int = 8) -> Mesh:
    """Cheap background tree (one mesh incl. trunk, ~100-200 triangles). UV = foliage strip;
    the trunk uses v ~ 0 (darkest) of the strip."""
    rng = np.random.default_rng(seed)
    if kind == "pine":
        parts = []
        for k in range(3):
            f_ = k / 2
            r = height * 0.22 * (1 - 0.6 * f_)
            z0 = height * (0.15 + 0.27 * k)
            ang = np.linspace(0, 2 * math.pi, 9)[:-1]
            V = [[0, 0, z0 + height * 0.42]] + [[r * math.cos(a), r * math.sin(a), z0] for a in ang] + [[0, 0, z0 + 0.1]]
            F = [(0, 1 + i, 1 + (i + 1) % 8) for i in range(8)] + [(9, 1 + (i + 1) % 8, 1 + i) for i in range(8)]
            parts.append(make_mesh(np.array(V, np.float32), np.array(F, np.int32)))
        fol = merge(parts)
    else:
        b = blob(height * 0.3, 1, seed, amp=0.25, freq=1.4, squash=0.85)
        fol = transform(b, None, (0, 0, height * 0.62))
    z0, z1 = fol.v[:, 2].min(), fol.v[:, 2].max()
    fol = foliage_uv(fol, variant, variants, z0, z1, center=(0, 0, z0))
    tr = tube(np.array([[0, 0, -0.3], [0, 0, height * 0.45]]), np.array([height * 0.03, height * 0.02]), 5, False)
    tr.uv[:] = ((variant + 0.5) / variants, 0.02)
    return merge([tr, fol])


def hill_ring(radius: float, height: float, seed: int = 0, segments: int = 96, rows: int = 6,
              jag: float = 0.35, depth: float = 30.0) -> Mesh:
    """Low-poly ring of distant hills (a lumpy band facing the centre) for the horizon beyond
    the heightfield. UV: u around (repeats), v = 0 at the foot -> 1 at the crest (use a
    far_hill gradient strip, fog does the rest)."""
    rng = np.random.default_rng(seed)
    nz = Noise3(seed + 5)
    V, UV = [], []
    for i in range(rows + 1):
        t = i / rows
        for s in range(segments + 1):
            a = 2 * math.pi * s / segments
            p = np.array([math.cos(a), math.sin(a), 0.0])
            hmul = 0.55 + jag * nz(p[None] * 3.0, octaves=3)[0] + 0.25 * nz(p[None] * 9.0, octaves=1)[0]
            r = radius + depth * t ** 1.5
            z = -2.0 + height * max(hmul, 0.15) * math.sin(math.pi * 0.5 * min(t * 1.6, 1.0)) * (1 - 0.15 * t)
            V.append([r * math.cos(a), r * math.sin(a), z])
            UV.append((s / segments * 8.0, t))
    R = segments + 1
    F = []
    for i in range(rows):
        for s in range(segments):
            a0, a1 = i * R + s, i * R + s + 1
            b0, b1 = a0 + R, a1 + R
            F += [(a0, b1, a1), (a0, b0, b1)]
    m = make_mesh(np.array(V, np.float32), np.array(F, np.int32), np.array(UV, np.float32))
    # normals should face the centre (inward/up)
    if np.mean(np.sum(m.n[:, :2] * m.v[:, :2], axis=1)) > 0:
        m = make_mesh(m.v, m.f[:, ::-1], m.uv)
    return m


# =============================================================================
# Scatter batching
# =============================================================================
def scatter_batch(points: Sequence[Tuple[float, float]], make_instance, ground_height, *, chunk: float = 10.0,
                  seed: int = 0, align_to_slope: float = 0.6, scale_range=(0.8, 1.25), sink: float = 0.0,
                  normal_fn=None) -> List[Tuple[Tuple[int, int], Mesh]]:
    """Instance ``make_instance(i, rng) -> Mesh`` at every (x, y), standing on the terrain
    (partly tilted to the slope), random yaw/scale; merged per ``chunk`` x ``chunk`` m tile.
    Returns [((cx, cy), merged_mesh)]. Build one decor geom per chunk."""
    rng = np.random.default_rng(seed)
    buckets = {}
    for i, (x, y) in enumerate(points):
        m = make_instance(i, rng)
        z = ground_height(x, y) - sink
        R = rot_z(rng.uniform(0, 2 * math.pi))
        if align_to_slope > 0 and normal_fn is not None:
            nrm = normal_fn(x, y)
            nrm = np.array([nrm[0] * align_to_slope, nrm[1] * align_to_slope, 1.0])
            R = align_z_to(nrm) @ R
        s = rng.uniform(*scale_range)
        key = (int(math.floor(x / chunk)), int(math.floor(y / chunk)))
        buckets.setdefault(key, []).append(transform(m, R, (x, y, z), s))
    return [(k, merge(v)) for k, v in sorted(buckets.items())]


def drape_patch(ground_height, mask_at, half: float, step: float = 0.12, lift: float = 0.02,
                uv_tile: float = 2.5, iso: float = 0.5, center=(0.0, 0.0)) -> Mesh:
    """Opaque ground patch (dirt path, sand, puddle...) draped ``lift`` m above the terrain where
    ``mask_at(x, y) >= iso`` (vectorised mask, e.g. ``terrain.mask_field``). Boundary vertices are
    snapped onto the iso-line (Newton steps on the mask), so the outline is smooth and organic
    instead of stair-stepped. UVs are world-space (x, y) / uv_tile, so use a tileable texture
    with ``texrepeat="1 1"``. Hide the edge with tufts/pebbles for the best look."""
    xs = np.arange(center[0] - half, center[0] + half + 1e-9, step)
    ys = np.arange(center[1] - half, center[1] + half + 1e-9, step)
    X, Y = np.meshgrid(xs, ys)
    nx, ny = len(xs), len(ys)
    M = mask_at(X, Y)
    inside = M >= iso
    # keep cells with any corner inside
    cell = inside[:-1, :-1] | inside[1:, :-1] | inside[:-1, 1:] | inside[1:, 1:]
    ii, jj = np.nonzero(cell)
    a = ii * nx + jj
    F = np.concatenate([np.stack([a, a + 1, a + nx + 1], 1), np.stack([a, a + nx + 1, a + nx], 1)])
    used = np.unique(F)
    remap = -np.ones(nx * ny, np.int64)
    remap[used] = np.arange(len(used))
    px, py = X.reshape(-1)[used].astype(np.float64), Y.reshape(-1)[used].astype(np.float64)
    out = ~inside.reshape(-1)[used]
    # Newton-snap outside vertices onto the iso-line
    e = step * 0.25
    for _ in range(4):
        qx, qy = px[out], py[out]
        mv = mask_at(qx, qy)
        gx = (mask_at(qx + e, qy) - mask_at(qx - e, qy)) / (2 * e)
        gy = (mask_at(qx, qy + e) - mask_at(qx, qy - e)) / (2 * e)
        g2 = gx * gx + gy * gy + 1e-9
        d = np.clip((iso - mv) / g2, -step * 2, step * 2)
        px[out] = qx + d * gx
        py[out] = qy + d * gy
    pz = np.array([ground_height(x, y) for x, y in zip(px, py)]) + lift
    V = np.stack([px, py, pz], 1)
    m = make_mesh(V, remap[F], np.stack([px / uv_tile, py / uv_tile], 1))
    # drop degenerate (collapsed) triangles
    fa = np.linalg.norm(np.cross(m.v[m.f[:, 1]] - m.v[m.f[:, 0]], m.v[m.f[:, 2]] - m.v[m.f[:, 0]]), axis=1)
    keep = fa > 1e-7
    m = make_mesh(m.v, m.f[keep], m.uv)
    if np.mean(m.n[:, 2]) < 0:
        m = make_mesh(m.v, m.f[:, ::-1], m.uv)
    return m


# =============================================================================
# Man-made primitives with proper UVs (lab, crates, barrels, cones, signs)
# =============================================================================
def box_mesh(hx: float, hy: float, hz: float, uv_scale: float = 1.0, bevel: float = 0.0) -> Mesh:
    """Box centred at the origin with per-face UVs in metres * uv_scale (tileable textures
    keep their real-world scale on every face). ``bevel`` > 0 rounds the vertical edges slightly
    via normals only (cheap soft look)."""
    V, UV, F = [], [], []
    faces = [((1, 0, 0), (0, 1, 0), (0, 0, 1), hx, hy, hz), ((-1, 0, 0), (0, -1, 0), (0, 0, 1), hx, hy, hz),
             ((0, 1, 0), (-1, 0, 0), (0, 0, 1), hy, hx, hz), ((0, -1, 0), (1, 0, 0), (0, 0, 1), hy, hx, hz),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0), hz, hx, hy), ((0, 0, -1), (-1, 0, 0), (0, 1, 0), hz, hx, hy)]
    N = []
    for nrm, u, v, d, hu, hv in faces:
        nrm, u, v = (np.array(a, np.float32) for a in (nrm, u, v))
        b = len(V)
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            V.append(nrm * d + u * su * hu + v * sv * hv)
            UV.append(((su * hu + hu) * uv_scale, (sv * hv + hv) * uv_scale))
            N.append(nrm)
        F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    m = Mesh(np.array(V, np.float32), np.array(N, np.float32), np.array(UV, np.float32), np.array(F, np.int32))
    if bevel > 0:
        nn = m.n + bevel * m.v / np.linalg.norm(m.v, axis=1, keepdims=True)
        m.n = (nn / np.linalg.norm(nn, axis=1, keepdims=True)).astype(np.float32)
    return m


def cylinder_mesh(radius: float, half_height: float, segments: int = 32, uv_scale: float = 1.0,
                  rings: int = 1) -> Mesh:
    """Closed cylinder along z centred at the origin; side UV u = arc length, v = height (metres * uv_scale)."""
    zs = np.linspace(-half_height, half_height, rings + 1)
    V, N, UV, F = [], [], [], []
    for i, z in enumerate(zs):
        for k in range(segments + 1):
            a = 2 * math.pi * k / segments
            V.append((radius * math.cos(a), radius * math.sin(a), z))
            N.append((math.cos(a), math.sin(a), 0))
            UV.append((a * radius * uv_scale, (z + half_height) * uv_scale))
    R = segments + 1
    for i in range(rings):
        for k in range(segments):
            a0, a1 = i * R + k, i * R + k + 1
            F += [(a0, a1, a1 + R), (a0, a1 + R, a0 + R)]
    for sgn in (1, -1):
        c = len(V)
        V.append((0, 0, sgn * half_height))
        N.append((0, 0, sgn))
        UV.append((0.5, 0.5))
        for k in range(segments + 1):
            a = 2 * math.pi * k / segments
            V.append((radius * math.cos(a), radius * math.sin(a), sgn * half_height))
            N.append((0, 0, sgn))
            UV.append((0.5 + 0.5 * math.cos(a) * radius * uv_scale, 0.5 + 0.5 * math.sin(a) * radius * uv_scale))
        for k in range(segments):
            F.append((c, c + 1 + k, c + 2 + k) if sgn > 0 else (c, c + 2 + k, c + 1 + k))
    return Mesh(np.array(V, np.float32), np.array(N, np.float32), np.array(UV, np.float32), np.array(F, np.int32))


def cone_mesh(r0: float, r1: float, height: float, segments: int = 24, v0: float = 0.0, v1: float = 1.0) -> Mesh:
    """Truncated cone (frustum) from z = 0 (radius r0) to z = height (radius r1); UV v from v0 to v1
    along the height (use a stripe texture for traffic cones), u around."""
    V, N, UV, F = [], [], [], []
    slope = (r0 - r1) / height
    for i, (z, r, vv) in enumerate(((0.0, r0, v0), (height, r1, v1))):
        for k in range(segments + 1):
            a = 2 * math.pi * k / segments
            V.append((r * math.cos(a), r * math.sin(a), z))
            nn = np.array([math.cos(a), math.sin(a), slope])
            N.append(nn / np.linalg.norm(nn))
            UV.append((k / segments, vv))
    R = segments + 1
    for k in range(segments):
        F += [(k, k + 1, k + 1 + R), (k, k + 1 + R, k + R)]
    c = len(V)
    V.append((0, 0, height))
    N.append((0, 0, 1))
    UV.append((0.5, v1))
    for k in range(segments):
        F.append((c, R + k, R + k + 1))
    return Mesh(np.array(V, np.float32), np.array(N, np.float32), np.array(UV, np.float32), np.array(F, np.int32))
