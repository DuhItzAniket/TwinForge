"""North-up minimap of the current world (simulated test environment).

The static layer (terrain tint from ``WorldSpec.surface_at`` + hill-shading from
``WorldSpec.ground_height``, obstacles from ``WorldSpec.minimap``, the bounds ring) is
rendered once per world and size; only the trail, the robot arrow and the camera wedge
are drawn per frame.

``WorldSpec.minimap`` entries (see worlds/AUTHORING.md):
``("tree"|"rock"|"cactus"|"water", x, y, r)`` or ``("wall"|"box", x, y, hx, hy, yaw_rad)``.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np
import pygame

from .hud import GOLD, MUTED, NAVY_DEEP, TextCache, WHITE, aa_polygon, blit_disc, lerp_col

SURFACE_RGB = {
    "grass": (92, 150, 64), "leaves": (122, 98, 52), "moss": (78, 122, 62), "dirt": (150, 112, 72),
    "sand": (222, 198, 146), "wet_sand": (172, 150, 110), "gravel": (150, 146, 136), "rock": (128, 128, 130),
    "snow": (236, 242, 248), "concrete": (150, 154, 158), "wood": (140, 100, 62), "metal": (160, 166, 172),
    "regolith": (176, 96, 60), "water": (58, 120, 172), "cactus": (90, 140, 80),
}


def _rgb01(c, default=(0.4, 0.5, 0.35)):
    try:
        c = tuple(float(v) for v in c[:3])
        if max(c) <= 1.0:
            return tuple(int(255 * v) for v in c)
        return tuple(int(v) for v in c)
    except Exception:
        return tuple(int(255 * v) for v in default)


class Minimap:
    """``mm = Minimap(spec_or_None, info)``; ``mm.prepare()`` (can run in a worker thread);
    ``mm.draw(surface, rect, s, tc)`` every frame."""

    GRID = 112

    def __init__(self, spec=None, *, bounds_radius: float = 0.0, extent: Optional[float] = None,
                 legacy_obstacles: Sequence[tuple] = ()):
        self.spec = spec
        br = float(getattr(spec, "bounds_radius", 0.0) or bounds_radius or 3.0)
        self.bounds = br
        self.extent = float(extent if extent is not None else br * 1.12 + 0.4)
        self.center = (0.0, 0.0)
        self.items = list(getattr(spec, "minimap", None) or legacy_obstacles or [])
        self.is_indoor = (getattr(spec, "id", "") == "lab") or spec is None
        self._grid_rgb: Optional[np.ndarray] = None
        self._static: Optional[pygame.Surface] = None
        self._static_size = None
        self.robot_xy = (0.0, 0.0)
        self.robot_yaw = 0.0
        self.trail: Sequence[Tuple[float, float]] = ()
        self.cam_az: Optional[float] = None
        self.ir_hot = False

    # --------------------------------------------------------------- static layer
    def prepare(self) -> None:
        """Sample terrain colour + hill-shading into an RGB grid (numpy; thread-safe)."""
        n = self.GRID
        e = self.extent
        xs = np.linspace(-e, e, n)
        ys = np.linspace(e, -e, n)            # row 0 = north
        spec = self.spec
        base = np.array(_rgb01(getattr(spec, "ground_rgb", (0.42, 0.44, 0.46))), float)
        rgb = np.empty((n, n, 3), float)
        rgb[:] = base
        hgt = np.zeros((n, n))
        sa = getattr(spec, "surface_at", None)
        gh = getattr(spec, "ground_height", None)
        cache = {}
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                if sa is not None:
                    try:
                        sname = sa(float(x), float(y))
                    except Exception:
                        sname = None
                    if sname is not None:
                        c = cache.get(sname)
                        if c is None:
                            c = cache[sname] = np.array(SURFACE_RGB.get(sname, base), float) * 0.55 + base * 0.45 \
                                if sname in ("grass", "moss", "leaves", "dirt") else np.array(SURFACE_RGB.get(sname, base), float)
                        rgb[i, j] = c
                if gh is not None:
                    try:
                        hgt[i, j] = float(gh(float(x), float(y)))
                    except Exception:
                        pass
        # hill-shading (light from the north-west)
        cell = 2 * e / (n - 1)
        gy, gx = np.gradient(hgt, cell)
        nx, ny, nz = -gx, gy, np.ones_like(hgt)       # rows go south: flip y
        L = np.array([-0.5, 0.5, 0.75])
        L /= np.linalg.norm(L)
        nn = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
        shade = (nx * L[0] + ny * L[1] + nz * L[2]) / nn
        shade = 0.80 + 0.55 * (shade - L[2])
        rgb *= np.clip(shade, 0.6, 1.25)[..., None]
        # outside the bounds: darker, desaturated (not walkable)
        X, Y = np.meshgrid(xs, ys)
        r = np.hypot(X, Y)
        out = np.clip((r - self.bounds) / max(0.3, 0.06 * self.bounds), 0, 1)[..., None]
        grey = rgb.mean(axis=2, keepdims=True)
        rgb = rgb * (1 - 0.55 * out) + grey * 0.25 * out
        rgb = rgb * 0.82 + np.array([18, 26, 34]) * 0.18          # sit in the HUD palette
        self._grid_rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        self._static = None

    def _w2m(self, x, y, size) -> Tuple[float, float]:
        e = self.extent
        return ((x + e) / (2 * e) * size[0], (e - y) / (2 * e) * size[1])

    def _build_static(self, size: Tuple[int, int], s: float) -> pygame.Surface:
        if self._grid_rgb is None:
            self.prepare()
        g = self._grid_rgb
        surf = pygame.image.frombuffer(np.ascontiguousarray(g).tobytes(), (g.shape[1], g.shape[0]), "RGB")
        surf = pygame.transform.smoothscale(surf, size).convert_alpha() if pygame.display.get_surface() \
            else pygame.transform.smoothscale(surf, size)
        # grid lines every N metres (drawn on a layer: drawing alpha straight into an
        # opaque-alpha surface would punch see-through holes)
        e = self.extent
        layer = pygame.Surface(size, pygame.SRCALPHA)
        step = 1.0 if e < 4 else 2.0 if e < 8 else 5.0
        k = -math.floor(e / step) * step
        while k <= e:
            a = self._w2m(k, 0, size)[0]
            b = self._w2m(0, k, size)[1]
            pygame.draw.line(layer, (255, 255, 255, 22), (a, 0), (a, size[1]))
            pygame.draw.line(layer, (255, 255, 255, 22), (0, b), (size[0], b))
            k += step
        surf.blit(layer, (0, 0))
        ppm = size[0] / (2 * e)
        # obstacles
        for it in self.items:
            try:
                kind = it[0]
                x, y = float(it[1]), float(it[2])
                p = self._w2m(x, y, size)
                if kind in ("wall", "box"):
                    hx, hy = float(it[3]), float(it[4])
                    yaw = float(it[5]) if len(it) > 5 else 0.0
                    c, sn = math.cos(yaw), math.sin(yaw)
                    pts = []
                    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                        wx, wy = x + c * sx * hx - sn * sy * hy, y + sn * sx * hx + c * sy * hy
                        pts.append(self._w2m(wx, wy, size))
                    col = (196, 186, 170) if kind == "wall" else (190, 140, 80)
                    if any(min(abs(px), abs(py)) > -1 for px, py in pts):
                        pygame.draw.polygon(surf, col, pts)
                        pygame.draw.aalines(surf, lerp_col(col, (0, 0, 0), 0.4), True, pts)
                else:
                    r = float(it[3]) if len(it) > 3 else 0.3
                    rp = max(2.0 * s, r * ppm)
                    if kind == "tree":
                        blit_disc(surf, p, rp, (46, 98, 52))
                        blit_disc(surf, (p[0] - rp * 0.25, p[1] - rp * 0.25), rp * 0.55, (78, 140, 70))
                        blit_disc(surf, p, max(1.5 * s, 0.12 * ppm), (98, 66, 40))
                    elif kind == "cactus":
                        blit_disc(surf, p, max(2.5 * s, rp), (70, 128, 74), ring=(30, 70, 40), ring_w=max(1.0, s))
                    elif kind == "water":
                        blit_disc(surf, p, rp, (58, 120, 176))
                    else:   # rock / boulder / anything else
                        blit_disc(surf, p, rp, (150, 150, 156), ring=(92, 92, 100), ring_w=max(1.0, 1.2 * s))
            except Exception:
                continue
        # bounds ring (dashed)
        c = self._w2m(0, 0, size)
        R = self.bounds * ppm
        if not self.is_indoor:
            n = 72
            ring = pygame.Surface(size, pygame.SRCALPHA)
            for i in range(0, n, 2):
                a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
                pygame.draw.line(ring, (*GOLD, 170), (c[0] + R * math.cos(a0), c[1] + R * math.sin(a0)),
                                 (c[0] + R * math.cos(a1), c[1] + R * math.sin(a1)), max(1, int(1.6 * s)))
            surf.blit(ring, (0, 0))
        # rounded mask
        mask = pygame.Surface(size, pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=int(9 * s))
        surf.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        return surf

    # --------------------------------------------------------------- per frame
    def update(self, robot_xy, robot_yaw: float, trail=(), cam_az: Optional[float] = None, ir_hot: bool = False):
        self.robot_xy = (float(robot_xy[0]), float(robot_xy[1]))
        self.robot_yaw = float(robot_yaw)
        self.trail = trail
        self.cam_az = cam_az
        self.ir_hot = ir_hot

    def draw(self, surf: pygame.Surface, rect: pygame.Rect, s: float, tc: TextCache) -> None:
        size = (rect.w, rect.h)
        key = (size, round(s, 3))
        if self._static is None or self._static_size != key:
            self._static = self._build_static(size, s)
            self._static_size = key
        surf.blit(self._static, rect.topleft)
        ox, oy = rect.topleft
        clip = surf.get_clip()
        surf.set_clip(rect)
        try:
            # trail
            tr = self.trail
            if tr is not None and len(tr) > 1:
                step = max(1, len(tr) // 400)
                pts = [self._w2m(p[0], p[1], size) for p in tr[::step]]
                pts.append(self._w2m(tr[-1][0], tr[-1][1], size))
                pts = [(ox + x, oy + y) for x, y in pts]
                pygame.draw.lines(surf, (240, 200, 110), False, pts, max(1, int(2 * s)))
            # camera view wedge
            rx, ry = self._w2m(*self.robot_xy, size)
            rx += ox
            ry += oy
            if self.cam_az is not None:
                a = math.radians(self.cam_az)
                L = 34 * s
                half = math.radians(28)
                p1 = (rx + math.cos(a - half) * L, ry - math.sin(a - half) * L)
                p2 = (rx + math.cos(a + half) * L, ry - math.sin(a + half) * L)
                wedge = pygame.Surface(size, pygame.SRCALPHA)
                pygame.draw.polygon(wedge, (255, 255, 255, 34), [(rx - ox, ry - oy), (p1[0] - ox, p1[1] - oy),
                                                                 (p2[0] - ox, p2[1] - oy)])
                surf.blit(wedge, rect.topleft)
            # robot arrow
            yaw = self.robot_yaw
            f = (math.cos(yaw), -math.sin(yaw))
            n = (-f[1], f[0])
            L = 12 * s
            halo = pygame.Surface((int(6 * L), int(6 * L)), pygame.SRCALPHA)
            for i in range(8, 0, -1):
                pygame.draw.circle(halo, (255, 255, 255, int(10 * (9 - i))), (halo.get_width() // 2,) * 2, int(L * 0.32 * i))
            surf.blit(halo, halo.get_rect(center=(int(rx), int(ry))))
            pts = [(rx + f[0] * L, ry + f[1] * L), (rx - f[0] * L * 0.7 + n[0] * L * 0.7, ry - f[1] * L * 0.7 + n[1] * L * 0.7),
                   (rx - f[0] * L * 0.35, ry - f[1] * L * 0.35),
                   (rx - f[0] * L * 0.7 - n[0] * L * 0.7, ry - f[1] * L * 0.7 - n[1] * L * 0.7)]
            sh =[(x + 1.5 * s, y + 1.5 * s) for x, y in pts]
            aa_polygon(surf, NAVY_DEEP, sh)
            aa_polygon(surf, (255, 96, 86) if self.ir_hot else WHITE, pts)
            pygame.draw.aalines(surf, NAVY_DEEP, True, pts)
        finally:
            surf.set_clip(clip)
        # north marker + scale bar
        tc.blit(surf, "N", "title", 12 * s, WHITE, (rect.x + 10 * s, rect.y + 6 * s))
        e = self.extent
        ppm = rect.w / (2 * e)
        sc = 1.0 if e < 4 else 5.0
        bw = sc * ppm
        bx, by = rect.right - 10 * s - bw, rect.bottom - 10 * s
        pygame.draw.line(surf, WHITE, (bx, by), (bx + bw, by), max(1, int(2 * s)))
        pygame.draw.line(surf, WHITE, (bx, by - 4 * s), (bx, by), max(1, int(1.5 * s)))
        pygame.draw.line(surf, WHITE, (bx + bw, by - 4 * s), (bx + bw, by), max(1, int(1.5 * s)))
        tc.blit(surf, f"{sc:.0f} m", "num", 11 * s, WHITE, (bx + bw / 2, by - 4 * s), "midbottom")
