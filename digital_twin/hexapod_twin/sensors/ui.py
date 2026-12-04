"""SensorDashboard: a telemetry ground-station view of the simulated Mk2 sensor suite (pygame).

::

    dash = SensorDashboard(sim.sensors)            # theme: optional dict of colour overrides
    dash.draw(surface, rect, t)                     # every frame (or at ~20 Hz into a cached surface)
    dash.handle_event(ev)                           # mouse wheel / PageUp / PageDown pages

A responsive grid of tiles, one per sensor, picked by sensor TYPE: IR-ring radar, lidar
point cloud with a rotating sweep, compass rose, GPS mini-track, barometric altitude,
temperatures with an 18-servo heat map on a hexapod silhouette, thermal / RGB / depth
images, foot forces with a gait timeline and the centre of pressure, power, IMU attitude,
radio link, and a generic tile (numbers + sparkline) for any other or plugin sensor.
When the tiles do not fit, the dashboard pages (indicator in the header).

Every tile carries the part, its interface and a "SIMULATED" tag: all values come from
the twin's typical-datasheet noise models (Mk2 payload, virtual prototype).
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pygame
import pygame.gfxdraw

# ============================================================================ palette
BG = (11, 16, 22)
PANEL = (18, 26, 35)
PANEL_HI = (24, 34, 45)
PLOT = (13, 20, 28)
GRID = (36, 50, 64)
GRID_HI = (52, 70, 88)
BORDER = (42, 57, 72)
NAVY = (35, 47, 58)             # #232F3A
GOLD = (212, 166, 74)           # #D4A64A
GOLD_HI = (240, 202, 120)
GOLD_DIM = (120, 96, 48)
TEXT = (234, 239, 244)
DIM = (170, 184, 198)
MUTED = (112, 129, 146)
FAINT = (74, 90, 106)
OK = (88, 204, 128)
WARN = (242, 184, 64)
ERR = (236, 96, 84)
INFO = (96, 170, 238)
CYAN = (86, 206, 224)
VIOLET = (170, 130, 240)
GROUP_A = (212, 166, 74)
GROUP_B = (79, 176, 232)

DEFAULT_THEME = dict(BG=BG, PANEL=PANEL, GOLD=GOLD, TEXT=TEXT, DIM=DIM, MUTED=MUTED, NAVY=NAVY)

CATEGORY_COLOR = {"proximity": (236, 120, 84), "navigation": INFO, "environment": OK, "vision": VIOLET,
                  "contact": GOLD, "power": WARN, "comms": CYAN, "custom": (200, 160, 220)}

# short tile titles per type (the full LABEL is long); plugins use their LABEL
SHORT_TITLES = {"thermal_camera": "Thermal camera", "rgb_camera": "RGB camera", "depth_camera": "Depth camera",
                "lidar2d": "2D lidar", "ir_ring": "IR / ToF ring", "ultrasonic": "Ultrasonic", "magnetometer": "Compass",
                "gps": "GNSS / GPS", "imu9": "9-axis IMU", "foot_force": "Foot force", "temperature": "Temperatures",
                "servo_feedback": "Servo feedback", "power_monitor": "Power monitor", "barometer": "Barometer",
                "radio_link": "Radio link"}

# display order of the built-in types (others follow in suite order)
TYPE_ORDER = ["thermal_camera", "rgb_camera", "depth_camera", "lidar2d", "ir_ring", "ultrasonic",
              "magnetometer", "gps", "imu9", "foot_force", "temperature", "servo_feedback",
              "power_monitor", "barometer", "radio_link"]


# ============================================================================ text
_FONT_CACHE: Dict[tuple, pygame.font.Font] = {}
_TEXT_CACHE: "OrderedDict[tuple, pygame.Surface]" = OrderedDict()


def _font(px: float, weight: str = "regular", mono: bool = False) -> pygame.font.Font:
    size = max(7, int(round(px)))
    key = (size, weight, mono)
    f = _FONT_CACHE.get(key)
    if f is not None:
        return f
    try:
        from ..app import theme as _T          # Atkinson Hyperlegible (app fonts) if available
        f = _T.font(size, weight, mono)
    except Exception:
        f = None
    if f is None:
        try:
            if mono:
                f = pygame.font.SysFont("consolas", size)
            else:
                f = pygame.font.SysFont("segoeui", size, bold=weight in ("bold", "semibold", "extrabold"))
        except Exception:
            f = pygame.font.Font(None, int(size * 1.3))
    _FONT_CACHE[key] = f
    return f


def _text(s: str, px: float, color=TEXT, weight: str = "regular", mono: bool = False,
          tracking: float = 0.0) -> pygame.Surface:
    key = (s, int(round(px)), tuple(color), weight, mono, tracking)
    t = _TEXT_CACHE.get(key)
    if t is not None:
        _TEXT_CACHE.move_to_end(key)
        return t
    f = _font(px, weight, mono)
    col = tuple(color[:3])
    if tracking and s:
        gap = tracking * f.get_height()
        gl = [f.render(ch, True, col) for ch in s]
        w = int(sum(g.get_width() for g in gl) + gap * (len(gl) - 1)) + 1
        t = pygame.Surface((max(1, w), f.get_height()), pygame.SRCALPHA)
        x = 0.0
        for g in gl:
            t.blit(g, (int(round(x)), 0))
            x += g.get_width() + gap
    else:
        t = f.render(s if s else " ", True, col)
    _TEXT_CACHE[key] = t
    if len(_TEXT_CACHE) > 1500:
        _TEXT_CACHE.popitem(last=False)
    return t


def text(surf, s, pos, px, color=TEXT, weight="regular", anchor="topleft", mono=False, tracking=0.0) -> pygame.Rect:
    t = _text(str(s), px, color, weight, mono, tracking)
    r = t.get_rect(**{anchor: (int(round(pos[0])), int(round(pos[1])))})
    surf.blit(t, r)
    return r


_FIT_CACHE: "OrderedDict[tuple, str]" = OrderedDict()


def fit(s: str, px: float, width: float, weight="regular", mono=False, tracking: float = 0.0) -> str:
    """``s`` shortened with an ellipsis to fit ``width`` pixels (cached)."""
    key = (s, int(round(px)), int(width), weight, mono, tracking)
    v = _FIT_CACHE.get(key)
    if v is None:
        v = _fit(s, px, width, weight, mono, tracking)
        _FIT_CACHE[key] = v
        if len(_FIT_CACHE) > 2000:
            _FIT_CACHE.popitem(last=False)
    return v


def _fit(s: str, px: float, width: float, weight="regular", mono=False, tracking: float = 0.0) -> str:
    def w(x):
        return _text(x, px, TEXT, weight, mono, tracking).get_width() if tracking else _font(px, weight, mono).size(x)[0]
    if w(s) <= width:
        return s
    while s and w(s + "…") > width:
        s = s[:-1]
    return s.rstrip() + "…"


# ============================================================================ drawing helpers
def rrect(surf, color, rect, radius=6, width=0):
    pygame.draw.rect(surf, color, rect, width, border_radius=int(radius))


_FILL_CACHE: "OrderedDict[tuple, pygame.Surface]" = OrderedDict()


def alpha_fill(surf, color, rect, alpha, radius=0):
    r = pygame.Rect(rect)
    if r.w <= 0 or r.h <= 0:
        return
    key = (r.w, r.h, tuple(color[:3]), int(alpha), int(radius))
    s = _FILL_CACHE.get(key)
    if s is None:
        s = pygame.Surface(r.size, pygame.SRCALPHA)
        pygame.draw.rect(s, (*color[:3], int(alpha)), s.get_rect(), border_radius=int(radius))
        _FILL_CACHE[key] = s
        if len(_FILL_CACHE) > 400:
            _FILL_CACHE.popitem(last=False)
    surf.blit(s, r.topleft)


def aacircle(surf, color, c, r, filled=False):
    x, y, r = int(round(c[0])), int(round(c[1])), int(round(r))
    if r < 1:
        return
    if filled:
        pygame.gfxdraw.filled_circle(surf, x, y, r, color)
    pygame.gfxdraw.aacircle(surf, x, y, r, color)


def aapoly(surf, color, pts, filled=True):
    pts = [(int(round(x)), int(round(y))) for x, y in pts]
    if len(pts) < 3:
        return
    if filled:
        pygame.gfxdraw.filled_polygon(surf, pts, color)
    pygame.gfxdraw.aapolygon(surf, pts, color)


def aaline(surf, color, a, b, width=1):
    if width <= 1:
        pygame.draw.aaline(surf, color, a, b)
    else:
        pygame.draw.line(surf, color, a, b, int(width))


def lerp_color(a, b, t):
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def ramp(t, stops=((0.0, OK), (0.5, WARN), (1.0, ERR))):
    """Colour along stops at t in 0..1."""
    t = max(0.0, min(1.0, float(t)))
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
        if t <= t1:
            return lerp_color(c0, c1, (t - t0) / max(1e-9, t1 - t0))
    return stops[-1][1]


def heat_color(temp_c, lo, hi):
    from .vision import IRON
    i = int(np.clip((temp_c - lo) / max(1e-6, hi - lo) * 255, 0, 255))
    return tuple(int(v) for v in IRON[i])


def sparkline(surf, rect, values, color, *, vmin=None, vmax=None, fill=True, width=2, baseline=None):
    r = pygame.Rect(rect)
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if v.size < 2 or r.w < 4 or r.h < 4:
        return
    lo = float(v.min()) if vmin is None else float(vmin)
    hi = float(v.max()) if vmax is None else float(vmax)
    if hi - lo < 1e-9:
        lo, hi = lo - 0.5, hi + 0.5
    n = v.size
    xs = r.x + np.arange(n) * (r.w - 1) / max(1, n - 1)
    ys = r.bottom - 1 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (r.h - 2)
    pts = list(zip(xs.tolist(), ys.tolist()))
    if fill:
        poly = [(r.x, r.bottom)] + pts + [(r.right - 1, r.bottom)]
        s = pygame.Surface(r.size, pygame.SRCALPHA)
        pygame.draw.polygon(s, (*color[:3], 46), [(x - r.x, y - r.y) for x, y in poly])
        surf.blit(s, r.topleft)
    if baseline is not None and lo < baseline < hi:
        yb = r.bottom - 1 - (baseline - lo) / (hi - lo) * (r.h - 2)
        pygame.draw.line(surf, GRID_HI, (r.x, yb), (r.right, yb), 1)
    pygame.draw.lines(surf, color, False, pts, max(1, int(width)))
    aacircle(surf, color, pts[-1], max(2, width + 1), filled=True)


def plot_box(surf, rect, s, left: str = "", right: str = "") -> pygame.Rect:
    """A plot panel with an optional caption strip (left label, right scale) ABOVE the trace,
    so the trace never draws over its labels. Returns the inner rect for the sparkline."""
    r = pygame.Rect(rect)
    rrect(surf, PLOT, r, 4)
    top = 4 * s
    if left or right:
        if left:
            text(surf, fit(left, 9.5 * s, r.w * (0.55 if right else 0.95)), (r.x + 5 * s, r.y + 2 * s), 9.5 * s, DIM)
        if right:
            text(surf, right, (r.right - 5 * s, r.y + 3 * s), 9 * s, MUTED, anchor="topright", mono=True)
        top = 16 * s
    return pygame.Rect(r.x + 4 * s, r.y + top, r.w - 8 * s, max(0, r.h - top - 4 * s))


def hbar(surf, rect, frac, color, bg=PLOT, radius=3, marker=None):
    r = pygame.Rect(rect)
    rrect(surf, bg, r, radius)
    f = max(0.0, min(1.0, float(frac) if np.isfinite(frac) else 0.0))
    if f > 0:
        rrect(surf, color, pygame.Rect(r.x, r.y, max(int(radius * 2), int(r.w * f)), r.h), radius)
    if marker is not None and np.isfinite(marker):
        x = r.x + int(r.w * max(0.0, min(1.0, marker)))
        pygame.draw.line(surf, TEXT, (x, r.y - 2), (x, r.bottom + 1), 2)


def value_block(surf, pos, label, value, unit="", s=1.0, color=TEXT, vpx=19, anchor_right=False):
    """Small-caps label above a big value + unit. Returns the bottom y."""
    x, y = pos
    lt = _text(label.upper(), 9.5 * s, MUTED, "bold", tracking=0.09)
    vt = _text(str(value), vpx * s, color, "semibold")
    ut = _text(unit, 11 * s, DIM) if unit else None
    if anchor_right:
        w = vt.get_width() + (ut.get_width() + 3 * s if ut else 0)
        surf.blit(lt, (x - lt.get_width(), y))
        vx = x - w
    else:
        surf.blit(lt, (x, y))
        vx = x
    vy = y + lt.get_height() - 1 * s
    surf.blit(vt, (vx, vy))
    if ut:
        surf.blit(ut, (vx + vt.get_width() + 3 * s, vy + vt.get_height() - ut.get_height() - 2 * s))
    return vy + vt.get_height()


def chip(surf, pos, label, s=1.0, color=OK, filled=False, anchor="topleft", px=9.5):
    t = _text(label, px * s, BG if filled else color, "bold", tracking=0.08)
    pad_x, pad_y = 6 * s, 2 * s
    r = pygame.Rect(0, 0, t.get_width() + 2 * pad_x, t.get_height() + 2 * pad_y)
    setattr(r, anchor, (int(pos[0]), int(pos[1])))
    if filled:
        rrect(surf, color, r, r.h // 2)
    else:
        alpha_fill(surf, color, r, 38, r.h // 2)
        rrect(surf, color, r, r.h // 2, 1)
    surf.blit(t, (r.x + pad_x, r.y + pad_y))
    return r


def color_bar(surf, rect, lut, lo_label, hi_label, s=1.0, vertical=True):
    r = pygame.Rect(rect)
    if vertical:
        col = lut[np.linspace(255, 0, max(2, r.h)).astype(int)]
        arr = np.repeat(col[None, :, :], r.w, axis=0)
    else:
        col = lut[np.linspace(0, 255, max(2, r.w)).astype(int)]
        arr = np.repeat(col[:, None, :], r.h, axis=1)
    surf.blit(pygame.surfarray.make_surface(np.ascontiguousarray(arr)), r.topleft)
    pygame.draw.rect(surf, BORDER, r, 1)
    if vertical:
        text(surf, hi_label, (r.centerx, r.y - 2 * s), 9.5 * s, DIM, anchor="midbottom", mono=True)
        text(surf, lo_label, (r.centerx, r.bottom + 2 * s), 9.5 * s, DIM, anchor="midtop", mono=True)
    else:
        if lo_label:
            text(surf, lo_label, (r.x, r.bottom + 2 * s), 9.5 * s, DIM, mono=True)
        if hi_label:
            text(surf, hi_label, (r.right, r.bottom + 2 * s), 9.5 * s, DIM, anchor="topright", mono=True)


def _fmt(v, nd=1, unit=""):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v) if v is not None else "—"
    if not np.isfinite(x):
        return "—"
    return f"{x:.{nd}f}{unit}"


def _get(r, *keys, default=None):
    """First of ``keys`` found in reading.values, then reading.extra."""
    if r is None:
        return default
    for k in keys:
        if k in r.values and r.values[k] is not None:
            return r.values[k]
    ex = r.extra if isinstance(r.extra, dict) else {}
    for k in keys:
        if k in ex and ex[k] is not None:
            return ex[k]
    return default


def _arr(r, *keys):
    v = _get(r, *keys)
    if v is None:
        return None
    try:
        a = np.asarray(v, dtype=float)
        return a if a.size else None
    except (TypeError, ValueError):
        return None


def hexapod_outline(cx, cy, scale, yaw=0.0):
    """Top-view hexagonal body polygon (forward = up on screen) for silhouettes."""
    pts = [(1.00, 0.00), (0.62, 0.62), (-0.62, 0.62), (-1.00, 0.00), (-0.62, -0.62), (0.62, -0.62)]
    out = []
    c, s = math.cos(yaw), math.sin(yaw)
    for x, y in pts:
        xr, yr = x * c - y * s, x * s + y * c
        out.append((cx - yr * scale * 0.82, cy - xr * scale))
    return out


# legs in firmware order with top-view coordinates (forward x, left y), normalised
LEG_XY = {"LF": (0.62, 0.55), "LM": (0.0, 0.86), "LR": (-0.62, 0.55),
          "RF": (0.62, -0.55), "RM": (0.0, -0.86), "RR": (-0.62, -0.55)}


# ============================================================================ tiles
class Tile:
    """One sensor tile. Subclasses override :meth:`body` (and :meth:`feed` for history)."""

    KIND = "generic"
    COLS, ROWS = 1, 1
    HIST = 240

    def __init__(self, dash: "SensorDashboard", sensor):
        self.dash = dash
        self.sensor = sensor
        self.name = sensor.name
        self.last_t = None
        self.last_new_wall = 0.0
        self.hist: Dict[str, deque] = {}
        self.times: deque = deque(maxlen=self.HIST)
        self.rate_est = 0.0

    # history ------------------------------------------------------------
    def push(self, key, v, maxlen=None):
        d = self.hist.get(key)
        if d is None:
            d = self.hist[key] = deque(maxlen=maxlen or self.HIST)
        try:
            d.append(float(v))
        except (TypeError, ValueError):
            d.append(float("nan"))

    def feed(self, r) -> None:
        for k, v in r.scalars().items():
            self.push(k, v)

    def _on_reading(self, r) -> None:
        if r.t != self.last_t:
            if self.last_t is not None and r.t > self.last_t:
                dt = r.t - self.last_t
                self.rate_est = 1.0 / dt if self.rate_est == 0 else 0.85 * self.rate_est + 0.15 / dt
            self.last_t = r.t
            self.last_new_wall = time.perf_counter()
            self.times.append(r.t)
            try:
                self.feed(r)
            except Exception:
                pass

    # drawing ------------------------------------------------------------
    def title(self) -> str:
        t = SHORT_TITLES.get(self.sensor.TYPE)
        if t is None:
            t = (getattr(self.sensor, "LABEL", "") or self.sensor.TYPE).split("(")[0].strip()
        return t

    def subtitle(self) -> str:
        part = getattr(self.sensor, "EXAMPLE_PART", "") or "custom"
        itf = getattr(self.sensor, "INTERFACE", "")
        return f"{part}  ·  {itf}" if itf else part

    def body(self, surf, rect: pygame.Rect, r, s: float, t: float) -> None:
        GenericTile.body(self, surf, rect, r, s, t)


class GenericTile(Tile):
    """Unknown / plugin sensors: the numeric values plus a sparkline of the first one."""

    KIND = "generic"
    SKIP = ("render_ms", "frames", "valid")

    def body(self, surf, rect, r, s, t):
        if r is None:
            return
        sc = [(k, v) for k, v in r.scalars().items() if k not in self.SKIP]
        units = r.units or {}
        if not sc:
            text(surf, "no numeric values", rect.center, 11 * s, MUTED, anchor="center")
            return
        key0 = sc[0][0]
        row_h = 36 * s
        cols = 2 if len(sc) > 2 and rect.w > 220 * s else 1
        max_rows = max(1, int((rect.h - 44 * s) // row_h))
        rows = sc[:cols * max_rows]
        cw = rect.w / cols
        for i, (k, v) in enumerate(rows):
            cx = rect.x + (i % cols) * cw
            cy = rect.y + (i // cols) * row_h
            nd = 0 if abs(v) >= 100 else (1 if abs(v) >= 10 else 2)
            value_block(surf, (cx, cy), fit(k.replace("_", " "), 9.5 * s, cw - 8 * s, "bold", tracking=0.09),
                        _fmt(v, nd), units.get(k, ""), s, vpx=15)
        used = math.ceil(len(rows) / cols) * row_h
        sr = pygame.Rect(rect.x, rect.y + used + 4 * s, rect.w, rect.bottom - rect.y - used - 4 * s)
        if sr.h >= 24 * s:
            h = [x for x in self.hist.get(key0, []) if x is not None and np.isfinite(x)]
            u = units.get(key0, "")
            rng = f"{_fmt(min(h), 0 if max(map(abs, h)) >= 100 else 2)} … {_fmt(max(h), 0 if max(map(abs, h)) >= 100 else 2)}"                 f"{(' ' + u) if u else ''}" if len(h) > 1 else ""
            inner = plot_box(surf, sr, s, f"{key0.replace('_', ' ')} history", rng)
            sparkline(surf, inner, self.hist.get(key0, []), CATEGORY_COLOR.get(
                getattr(self.sensor, "CATEGORY", "custom"), GOLD))


class ImageTile(Tile):
    """Camera feeds (RGB / depth / thermal) with overlays."""

    KIND = "image"

    def __init__(self, dash, sensor):
        super().__init__(dash, sensor)
        self._surf_key = None
        self._surf = None

    def _image_surface(self, r, size):
        key = (id(r.image), r.t, size)
        if key != self._surf_key:
            img = np.ascontiguousarray(r.image)
            h, w = img.shape[:2]
            src = pygame.image.frombuffer(img.tobytes(), (w, h), "RGB")
            smooth = self.sensor.TYPE != "depth_camera"
            self._surf = (pygame.transform.smoothscale if smooth else pygame.transform.scale)(src, size)
            self._surf_key = key
        return self._surf

    def image_rect(self, rect, aspect, right_pad=0):
        w = rect.w - right_pad
        h = int(w / aspect)
        if h > rect.h:
            h = rect.h
            w = int(h * aspect)
        return pygame.Rect(rect.x + (rect.w - right_pad - w) // 2, rect.y, w, h)

    def body(self, surf, rect, r, s, t):
        typ = self.sensor.TYPE
        if r is None or r.image is None:
            rrect(surf, PLOT, rect, 4)
            text(surf, "waiting for first frame…", rect.center, 11 * s, MUTED, anchor="center")
            return
        h, w = r.image.shape[:2]
        bar_w = int(30 * s) if typ in ("thermal_camera", "depth_camera") else 0
        info_h = int(20 * s)
        ir = self.image_rect(pygame.Rect(rect.x, rect.y, rect.w, rect.h - info_h), w / h, bar_w)
        surf.blit(self._image_surface(r, ir.size), ir.topleft)
        pygame.draw.rect(surf, BORDER, ir, 1)
        if typ == "thermal_camera":
            self._thermal_overlay(surf, ir, r, s, bar_w)
        elif typ == "depth_camera":
            self._depth_overlay(surf, ir, r, s, bar_w)
        else:
            self._rgb_overlay(surf, ir, r, s)
        # info line under the image
        y = ir.bottom + 5 * s
        fps = self.rate_est
        if typ == "thermal_camera":
            res = "32x24 px"
        else:
            res = f"{w}x{h} px"
        left = f"{res}  {fps:4.1f} fps" if fps > 0 else res
        lt = text(surf, left, (ir.x, y), 10 * s, DIM, mono=True)
        ms = r.values.get("render_ms")
        right_edge = rect.right
        if typ == "thermal_camera":
            extra = f"air {_fmt(r.values.get('ambient_c'), 0)} °C   min {_fmt(r.values.get('t_min_c'), 1)} °C"
        elif typ == "depth_camera":
            extra = f"valid {_fmt(r.values.get('valid_pct'), 0)} %   nearest {_fmt(r.values.get('min_m'), 2)} m"
        else:
            backend = (r.extra or {}).get("backend", "")
            extra = ("Filament PBR" if backend == "filament" else "OpenGL") + (
                f"   {float(ms):.0f} ms" if ms is not None else "")
        et = _text(extra, 10 * s, MUTED, mono=True)
        if lt.right + 12 * s + et.get_width() <= right_edge:
            surf.blit(et, (right_edge - et.get_width(), y))

    # overlays ------------------------------------------------------------
    def _corner_brackets(self, surf, ir, s, color=(255, 255, 255)):
        L = int(10 * s)
        for (x, y, dx, dy) in ((ir.x + 4, ir.y + 4, 1, 1), (ir.right - 5, ir.y + 4, -1, 1),
                               (ir.x + 4, ir.bottom - 5, 1, -1), (ir.right - 5, ir.bottom - 5, -1, -1)):
            pygame.draw.line(surf, color, (x, y), (x + dx * L, y), 2)
            pygame.draw.line(surf, color, (x, y), (x, y + dy * L), 2)

    def _crosshair(self, surf, c, s, color=(255, 255, 255)):
        x, y = c
        g = int(4 * s)
        L = int(9 * s)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pygame.draw.line(surf, (0, 0, 0), (x + dx * g, y + dy * g + 1), (x + dx * (g + L), y + dy * (g + L) + 1), 2)
            pygame.draw.line(surf, color, (x + dx * g, y + dy * g), (x + dx * (g + L), y + dy * (g + L)), 2)

    def _label_box(self, surf, pos, label, s, anchor="topleft", color=TEXT):
        t = _text(label, 11 * s, color, "semibold", mono=False)
        r = t.get_rect(**{anchor: pos}).inflate(8 * s, 3 * s)
        alpha_fill(surf, (0, 0, 0), r, 150, 3)
        surf.blit(t, t.get_rect(center=r.center))
        return r

    def _rgb_overlay(self, surf, ir, r, s):
        self._corner_brackets(surf, ir, s)
        blink = (int(time.perf_counter() * 2) % 2) == 0
        rr = self._label_box(surf, (ir.x + 8 * s, ir.y + 8 * s), f"t = {r.t:6.2f} s", s)
        if blink:
            aacircle(surf, ERR, (rr.right + 8 * s, rr.centery), 3.5 * s, filled=True)
        self._label_box(surf, (ir.right - 8 * s, ir.bottom - 8 * s), f"FOV {_fmt(r.values.get('fovy_deg'), 0)}°v", s,
                        anchor="bottomright", color=DIM)

    def _thermal_overlay(self, surf, ir, r, s, bar_w):
        ex = r.extra or {}
        lo, hi = ex.get("range_c", (0.0, 1.0))
        from .vision import IRON
        br = pygame.Rect(ir.right + 10 * s, ir.y + 14 * s, 9 * s, ir.h - 28 * s)
        color_bar(surf, br, IRON, f"{lo:.0f}°", f"{hi:.0f}°", s)
        frame = ex.get("frame_c")
        c = ir.center
        self._crosshair(surf, c, s)
        tc = r.values.get("t_center_c")
        cbox = self._label_box(surf, (c[0] + 12 * s, c[1] + 10 * s), f"{_fmt(tc, 1)} °C", s)
        if frame is not None:
            fh, fw = frame.shape
            hr, hc = ex.get("hot_rc", (0, 0))
            hx = ir.x + (hc + 0.5) / fw * ir.w
            hy = ir.y + (hr + 0.5) / fh * ir.h
            pygame.draw.polygon(surf, (0, 0, 0), [(hx, hy - 7 * s), (hx - 6 * s, hy + 4 * s), (hx + 6 * s, hy + 4 * s)], 0)
            pygame.draw.polygon(surf, (255, 255, 255), [(hx, hy - 7 * s), (hx - 6 * s, hy + 4 * s), (hx + 6 * s, hy + 4 * s)], 2)
            lab = f"max {_fmt(r.values.get('t_max_c'), 1)} °C"
            for up in (hy >= ir.centery, hy < ir.centery):
                a = ("bottom" if up else "top") + ("left" if hx < ir.centerx else "right")
                pos = (hx + (8 if hx < ir.centerx else -8) * s, hy + (-8 if up else 8) * s)
                tr = _text(lab, 11 * s, GOLD_HI, "semibold").get_rect(**{a: pos}).inflate(8 * s, 3 * s)
                if not tr.colliderect(cbox):
                    break
            self._label_box(surf, pos, lab, s, anchor=a, color=GOLD_HI)

    def _depth_overlay(self, surf, ir, r, s, bar_w):
        ex = r.extra or {}
        lo, hi = ex.get("range_m", (0.2, 6.0))
        from .vision import TURBO
        br = pygame.Rect(ir.right + 10 * s, ir.y + 14 * s, 9 * s, ir.h - 28 * s)
        color_bar(surf, br, TURBO, f"{hi:.0f} m", f"{lo:.1f}", s)
        self._crosshair(surf, ir.center, s)
        c = r.values.get("center_m")
        self._label_box(surf, (ir.centerx + 12 * s, ir.centery + 10 * s), f"{_fmt(c, 2)} m", s)


class RadarTile(Tile):
    """IR ring: polar radar of the N sensors (forward = up)."""

    KIND = "radar"

    def body(self, surf, rect, r, s, t):
        rng_mm = float(_get(r, "range_mm", "max_range_mm", default=None) or
                       self.sensor.p("range_mm", None) or 800.0)
        ranges = _arr(r, "ranges_mm", "dist_mm", "distances_mm")
        if ranges is None:
            rm = _arr(r, "ranges_m", "dist_m")
            ranges = rm * 1000.0 if rm is not None else None
        angles = _arr(r, "angles_deg", "yaw_deg", "bearings_deg")
        n = len(ranges) if ranges is not None else int(self.sensor.p("count", 8) or 8)
        if angles is None or len(angles) != n:
            angles = np.arange(n) * 360.0 / max(1, n)
        cone = float(getattr(self.sensor, "cone", None) or self.sensor.p("cone_deg", None) or
                     _get(r, "cone_deg", default=None) or 25.0)
        side = int(min(rect.w * 0.62, rect.h))
        R = side / 2 - 6 * s
        c = (rect.x + side / 2 + 2 * s, rect.y + rect.h / 2)
        # rings
        for k in (1, 2, 3, 4):
            rr = R * k / 4
            aacircle(surf, GRID if k < 4 else GRID_HI, c, rr)
        for a in range(0, 360, 45):
            ar = math.radians(a)
            pygame.draw.line(surf, GRID, c, (c[0] - math.sin(ar) * R, c[1] - math.cos(ar) * R), 1)
        text(surf, f"{rng_mm / 1000:.1f} m", (c[0] + 3 * s, c[1] - R - 1 * s), 9 * s, MUTED)
        nearest = None
        if ranges is not None:
            for a, d in zip(angles, ranges):
                ok = np.isfinite(d) and 0 < d < rng_mm
                frac = (d / rng_mm) if ok else 1.0
                col = ramp(1.0 - frac) if ok else (52, 78, 70)
                a0, a1 = math.radians(a - cone / 2), math.radians(a + cone / 2)
                rad = R * frac
                pts = [c]
                for k in range(9):
                    aa = a0 + (a1 - a0) * k / 8
                    pts.append((c[0] - math.sin(aa) * rad, c[1] - math.cos(aa) * rad))
                aapoly(surf, (*col, 150) if ok else (*col, 90), pts)
                if ok:
                    arc = [(c[0] - math.sin(a0 + (a1 - a0) * k / 8) * rad, c[1] - math.cos(a0 + (a1 - a0) * k / 8) * rad)
                           for k in range(9)]
                    pygame.draw.lines(surf, col, False, arc, max(2, int(2.5 * s)))
                    if nearest is None or d < nearest[1]:
                        nearest = (a, d)
        # robot
        aapoly(surf, NAVY, hexapod_outline(c[0], c[1], 11 * s))
        aapoly(surf, GOLD, hexapod_outline(c[0], c[1], 11 * s), filled=False)
        pygame.draw.line(surf, GOLD, (c[0], c[1] - 4 * s), (c[0], c[1] - 14 * s), 2)
        # side readouts
        x = rect.x + side + 12 * s
        y = rect.y + 2 * s
        nh = sum(1 for d in (ranges if ranges is not None else []) if np.isfinite(d) and 0 < d < rng_mm)
        y = value_block(surf, (x, y), "nearest", _fmt(nearest[1], 0) if nearest else "clear",
                        "mm" if nearest else "", s, color=ramp(1 - nearest[1] / rng_mm) if nearest else OK) + 6 * s
        if nearest:
            y = value_block(surf, (x, y), "bearing", f"{(nearest[0] + 180) % 360 - 180:+.0f}", "°", s, vpx=16) + 6 * s
        value_block(surf, (x, y), "returns", f"{nh}/{n}", "", s, vpx=16)


class LidarTile(Tile):
    """2-D lidar: polar point cloud with a rotating sweep line."""

    KIND = "lidar"
    COLS = 1

    def body(self, surf, rect, r, s, t):
        rmax = float(self.sensor.p("max_m", None) or _get(r, "max_m", "range_max_m", default=None) or 12.0)
        disp = min(rmax, float(self.sensor.p("display_m", None) or 4.0))
        ranges = _arr(r, "ranges_m", "ranges", "scan_m")
        angles = _arr(r, "angles_deg")
        if angles is None:
            ar = _arr(r, "angles_rad", "angles")
            angles = np.degrees(ar) if ar is not None else None
        side = int(min(rect.w * 0.66, rect.h))
        R = side / 2 - 4 * s
        c = (rect.x + side / 2, rect.y + rect.h / 2)
        pygame.draw.circle(surf, PLOT, (int(c[0]), int(c[1])), int(R))
        for k in (1, 2, 3, 4):
            aacircle(surf, GRID if k < 4 else GRID_HI, c, R * k / 4)
        for a in range(0, 360, 30):
            ar = math.radians(a)
            pygame.draw.line(surf, GRID, c, (c[0] - math.sin(ar) * R, c[1] - math.cos(ar) * R), 1)
        text(surf, f"{disp:g} m", (c[0] + 3 * s, c[1] - R + 1 * s), 9 * s, MUTED)
        # sweep (cosmetic: follows the scan rate)
        hz = float(self.sensor.rate_hz or 5.5)
        sweep = (t * hz * 360.0) % 360.0
        glow = pygame.Surface((side, side), pygame.SRCALPHA)
        for k in range(18):
            a0 = math.radians(sweep - k * 2.2)
            a1 = math.radians(sweep - (k + 1) * 2.2)
            al = int(70 * (1 - k / 18))
            p = [(side / 2, side / 2), (side / 2 - math.sin(a0) * R, side / 2 - math.cos(a0) * R),
                 (side / 2 - math.sin(a1) * R, side / 2 - math.cos(a1) * R)]
            pygame.draw.polygon(glow, (*OK, al), p)
        surf.blit(glow, (c[0] - side / 2, c[1] - side / 2))
        asw = math.radians(sweep)
        pygame.draw.line(surf, OK, c, (c[0] - math.sin(asw) * R, c[1] - math.cos(asw) * R), 2)
        nearest = None
        npts = 0
        if ranges is not None and angles is not None and len(angles) == len(ranges):
            ok = np.isfinite(ranges) & (ranges > 0) & (ranges <= rmax)
            a = np.radians(angles[ok])
            d = ranges[ok]
            npts = int(ok.sum())
            if d.size:
                i = int(np.argmin(d))
                nearest = (float(angles[ok][i]), float(d[i]))
            inside = d <= disp
            px = c[0] - np.sin(a[inside]) * d[inside] / disp * R
            py = c[1] - np.cos(a[inside]) * d[inside] / disp * R
            dd = d[inside]
            for x, y, dv in zip(px.tolist(), py.tolist(), dd.tolist()):
                col = ramp(1 - dv / disp, ((0.0, CYAN), (0.6, WARN), (1.0, ERR)))
                pygame.draw.circle(surf, col, (int(x), int(y)), max(1, int(1.6 * s)))
        aapoly(surf, GOLD, hexapod_outline(c[0], c[1], 6 * s))
        x = rect.x + side + 10 * s
        y = rect.y + 2 * s
        y = value_block(surf, (x, y), "nearest", _fmt(nearest[1], 2) if nearest else "—", "m", s,
                        color=ramp(1 - nearest[1] / disp) if nearest and nearest[1] < disp else TEXT) + 6 * s
        if nearest:
            y = value_block(surf, (x, y), "bearing", f"{(nearest[0] + 180) % 360 - 180:+.0f}", "°", s, vpx=16) + 6 * s
        if y + 30 * s < rect.bottom:
            value_block(surf, (x, y), "points", f"{npts}", "", s, vpx=15)


class CompassTile(Tile):
    """Magnetometer: compass rose with the tilt-compensated heading vs the true heading."""

    KIND = "compass"

    def feed(self, r):
        e = _get(r, "error_deg", "heading_error_deg")
        if e is not None:
            self.push("err", e)

    def body(self, surf, rect, r, s, t):
        hdg = _get(r, "heading_deg", "mag_heading_deg", "heading")
        tru = _get(r, "true_heading_deg", "heading_true_deg", "true_deg")
        err = _get(r, "error_deg", "heading_error_deg")
        if err is None and hdg is not None and tru is not None:
            err = (float(hdg) - float(tru) + 180) % 360 - 180
        side = int(min(rect.w * 0.6, rect.h))
        R = side / 2 - 4 * s
        c = (rect.x + side / 2, rect.y + rect.h / 2)
        pygame.draw.circle(surf, PLOT, (int(c[0]), int(c[1])), int(R))
        aacircle(surf, GRID_HI, c, R)
        rot = float(hdg) if hdg is not None and np.isfinite(hdg) else 0.0   # heading-up rose
        for a in range(0, 360, 10):
            ar = math.radians(a - rot)
            L = 9 * s if a % 30 == 0 else 4 * s
            p0 = (c[0] + math.sin(ar) * R, c[1] - math.cos(ar) * R)
            p1 = (c[0] + math.sin(ar) * (R - L), c[1] - math.cos(ar) * (R - L))
            pygame.draw.line(surf, DIM if a % 30 == 0 else FAINT, p0, p1, 2 if a % 90 == 0 else 1)
        for lab, a in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
            ar = math.radians(a - rot)
            text(surf, lab, (c[0] + math.sin(ar) * (R - 20 * s), c[1] - math.cos(ar) * (R - 20 * s)), 12 * s,
                 ERR if lab == "N" else TEXT, "bold", anchor="center")
        # true heading marker (relative to the rose)
        if tru is not None and np.isfinite(tru):
            ar = math.radians(float(tru) - rot)
            p = (c[0] + math.sin(ar) * (R + 1), c[1] - math.cos(ar) * (R + 1))
            q = (c[0] + math.sin(ar) * (R - 12 * s), c[1] - math.cos(ar) * (R - 12 * s))
            pygame.draw.line(surf, CYAN, p, q, 3)
        # lubber line (robot nose = up)
        aapoly(surf, GOLD, [(c[0], c[1] - R * 0.62), (c[0] - 6 * s, c[1] - R * 0.40), (c[0] + 6 * s, c[1] - R * 0.40)])
        pygame.draw.line(surf, GOLD, (c[0], c[1] - R * 0.42), (c[0], c[1] + R * 0.35), 2)
        aacircle(surf, GOLD, c, 3 * s, filled=True)
        x = rect.x + side + 12 * s
        y = rect.y + 2 * s
        y = value_block(surf, (x, y), "mag heading", _fmt(hdg, 1), "°", s, color=GOLD_HI) + 5 * s
        y = value_block(surf, (x, y), "true", _fmt(tru, 1), "°", s, vpx=15, color=CYAN) + 5 * s
        ec = OK if err is not None and abs(float(err)) < 5 else WARN
        y = value_block(surf, (x, y), "error", _fmt(err, 1) if err is not None else "—", "°", s, vpx=15, color=ec) + 5 * s
        f = _get(r, "field_ut", "b_ut", "norm_ut", "field_uT")
        if f is not None and y + 30 * s < rect.bottom:
            value_block(surf, (x, y), "|B|", _fmt(f, 1), "uT", s, vpx=14)


class GpsTile(Tile):
    """GPS: mini-track in local metres, error circle, fix / sats / HDOP."""

    KIND = "gps"

    def feed(self, r):
        tr = (r.extra or {}).get("track")
        if tr:
            a = np.asarray(tr, float)[-600:]
            if a.ndim == 2 and a.shape[1] >= 5:
                for k, col in (("e", 1), ("n", 2), ("te", 3), ("tn", 4)):
                    self.hist[k] = deque(a[:, col].tolist(), maxlen=1200)
                return
        enu, tru = _arr(r, "enu_m"), _arr(r, "true_enu_m")
        if enu is not None and np.all(np.isfinite(enu[:2])) and r.valid:
            self.push("e", enu[0], 1200)
            self.push("n", enu[1], 1200)
        if tru is not None:
            self.push("te", tru[0], 1200)
            self.push("tn", tru[1], 1200)

    def body(self, surf, rect, r, s, t):
        side = int(min(rect.w * 0.56, rect.h))
        pr = pygame.Rect(rect.x, rect.y + (rect.h - side) // 2, side, side)
        rrect(surf, PLOT, pr, 4)
        E = np.asarray(self.hist.get("e", []), float)
        N = np.asarray(self.hist.get("n", []), float)
        TE = np.asarray(self.hist.get("te", []), float)
        TN = np.asarray(self.hist.get("tn", []), float)
        cep = float(_get(r, "cep_m", "cep", default=None) or self.sensor.p("cep_m", None) or 2.5)
        if E.size:
            ce, cn = (TE[-1], TN[-1]) if TE.size else (E[-1], N[-1])
            span = max(4.0 * cep, 6.0)
            allx = np.concatenate([E, TE]) if TE.size else E
            ally = np.concatenate([N, TN]) if TN.size else N
            span = max(span, float(np.nanmax(np.abs(allx - ce))) * 2.2 if allx.size else 0,
                       float(np.nanmax(np.abs(ally - cn))) * 2.2 if ally.size else 0)
            span = min(span, 200.0)
            sc = (side - 12 * s) / span

            def P(e, n):
                return (pr.centerx + (e - ce) * sc, pr.centery - (n - cn) * sc)
            # grid: 1 m / 5 m / 10 m depending on span
            step = 1.0 if span < 12 else (5.0 if span < 60 else 20.0)
            g0 = math.floor((ce - span / 2) / step) * step
            k = g0
            while k <= ce + span / 2:
                x = P(k, cn)[0]
                if pr.x < x < pr.right:
                    pygame.draw.line(surf, GRID, (x, pr.y + 2), (x, pr.bottom - 3), 1)
                k += step
            k = math.floor((cn - span / 2) / step) * step
            while k <= cn + span / 2:
                y = P(ce, k)[1]
                if pr.y < y < pr.bottom:
                    pygame.draw.line(surf, GRID, (pr.x + 2, y), (pr.right - 3, y), 1)
                k += step
            clip = surf.get_clip()
            surf.set_clip(pr.inflate(-2, -2))
            if TE.size > 1:
                pygame.draw.lines(surf, (90, 110, 128), False, [P(a, b) for a, b in zip(TE, TN)], 2)
            if E.size > 1:
                pts = [P(a, b) for a, b in zip(E, N)]
                pygame.draw.lines(surf, INFO, False, pts, 1)
                for p in pts[-40:]:
                    pygame.draw.circle(surf, INFO, (int(p[0]), int(p[1])), max(1, int(1.5 * s)))
            p = P(E[-1], N[-1])
            rc = cep * sc
            if rc > 2:
                g = pygame.Surface((int(rc * 2 + 4), int(rc * 2 + 4)), pygame.SRCALPHA)
                pygame.draw.circle(g, (*INFO, 40), (int(rc + 2), int(rc + 2)), int(rc))
                surf.blit(g, (p[0] - rc - 2, p[1] - rc - 2))
                aacircle(surf, (*INFO, 255), p, rc)
            aacircle(surf, TEXT, p, 3.5 * s, filled=True)
            if TE.size:
                q = P(TE[-1], TN[-1])
                pygame.draw.line(surf, GOLD, (q[0] - 5 * s, q[1]), (q[0] + 5 * s, q[1]), 2)
                pygame.draw.line(surf, GOLD, (q[0], q[1] - 5 * s), (q[0], q[1] + 5 * s), 2)
            surf.set_clip(clip)
            text(surf, f"grid {step:g} m", (pr.x + 4 * s, pr.bottom - 3 * s), 9 * s, MUTED, anchor="bottomleft")
        else:
            text(surf, "acquiring…", pr.center, 11 * s, MUTED, anchor="center")
        text(surf, "N", (pr.right - 6 * s, pr.y + 4 * s), 10 * s, ERR, "bold", anchor="topright")
        x = pr.right + 10 * s
        y = rect.y + 1 * s
        lat, lon = _get(r, "lat", "lat_deg"), _get(r, "lon", "lon_deg")
        fix = _get(r, "fix", "fix_type")
        fixs = {0: "NO FIX", 1: "GPS FIX", 2: "DGPS FIX", 3: "PPS FIX", 4: "RTK FIXED", 5: "RTK FLOAT"}.get(
            int(fix) if isinstance(fix, (int, float, np.integer, np.floating)) and np.isfinite(fix) else -1, str(fix)) \
            if isinstance(fix, (int, float, np.integer)) and not isinstance(fix, bool) else (str(fix) if fix is not None else "—")
        if isinstance(fix, (bool, np.bool_)):
            fixs = "3D FIX" if fix else "NO FIX"
        text(surf, "LAT", (x, y), 9.5 * s, MUTED, "bold", tracking=0.09)
        text(surf, _fmt(lat, 6) + "°", (x, y + 11 * s), 14 * s, TEXT, "semibold", mono=True)
        y += 31 * s
        text(surf, "LON", (x, y), 9.5 * s, MUTED, "bold", tracking=0.09)
        text(surf, _fmt(lon, 6) + "°", (x, y + 11 * s), 14 * s, TEXT, "semibold", mono=True)
        y += 34 * s
        good = "NO" not in fixs.upper() and fixs != "—"
        chip(surf, (x, y), fixs.upper(), s, OK if good else ERR)
        y += 22 * s
        sats, hdop = _get(r, "sats", "satellites"), _get(r, "hdop")
        hd = _fmt(hdop, 1) if hdop is not None and np.isfinite(float(hdop)) and float(hdop) < 50 else "—"
        text(surf, fit(f"sats {_fmt(sats, 0)} HDOP {hd}", 10.5 * s, rect.right - x, mono=True), (x, y), 10.5 * s, DIM, mono=True)
        y += 15 * s
        err = _get(r, "error_m", "err_m", "pos_error_m")
        if err is not None:
            text(surf, f"error {_fmt(err, 1)} m", (x, y), 10.5 * s, DIM, mono=True)


class BaroTile(Tile):
    """Barometer: relative-altitude sparkline + pressure / temperature / humidity."""

    KIND = "baro"

    def feed(self, r):
        a = _get(r, "rel_alt_m", "altitude_rel_m", "rel_altitude_m", "alt_m")
        if a is not None:
            self.push("alt", a)
        p = _get(r, "pressure_hpa", "p_hpa")
        if p is not None:
            self.push("p", p)

    def body(self, surf, rect, r, s, t):
        p = _get(r, "pressure_hpa", "p_hpa")
        tc = _get(r, "temp_c", "temperature_c")
        hum = _get(r, "humidity_pct", "rh_pct", "humidity")
        alt = _get(r, "rel_alt_m", "altitude_rel_m", "rel_altitude_m")
        absalt = _get(r, "alt_m", "altitude_m")
        x, y = rect.x, rect.y
        bot = value_block(surf, (x, y), "pressure", _fmt(p, 2), "hPa", s, color=TEXT)
        value_block(surf, (rect.right, y), "rel. altitude", _fmt(alt, 2), "m", s, color=GREEN_A, anchor_right=True)
        sr = pygame.Rect(rect.x, bot + 6 * s, rect.w, rect.bottom - bot - 26 * s)
        h = self.hist.get("alt", [])
        inner = plot_box(surf, sr, s, "rel. altitude", f"{min(h):+.2f} … {max(h):+.2f} m" if len(h) > 2 else "")
        sparkline(surf, inner, h, GREEN_A, width=2)
        yy = rect.bottom - 16 * s
        parts = []
        if tc is not None:
            parts.append(f"{_fmt(tc, 1)} °C")
        if hum is not None:
            parts.append(f"RH {_fmt(hum, 0)} %")
        if absalt is not None:
            parts.append(f"alt {_fmt(absalt, 1)} m")
        text(surf, "   ".join(parts), (rect.x, yy), 10.5 * s, DIM, mono=True)


GREEN_A = (110, 214, 160)


class TempTile(Tile):
    """Temperatures: ambient, buck (colour states) and an 18-servo heat map on a hexapod silhouette."""

    KIND = "temp"
    COLS = 1

    def body(self, surf, rect, r, s, t):
        amb = _get(r, "ambient_c", "air_c")
        buck = _get(r, "buck_c", "buck_temp_c")
        st = _get(r, "buck_status", "status")
        servo = _arr(r, "servo_c", "servo_temps_c", "servo_temp_c")
        # buck status colour
        bcol = OK
        if isinstance(st, str):
            bcol = {"OK": OK, "WARM": WARN, "HOT": WARN, "CRITICAL": ERR, "FAILED": ERR}.get(st.upper(), OK)
        elif buck is not None:
            bcol = OK if buck < 70 else (WARN if buck < 95 else ERR)
        side = int(min(rect.w * 0.54, rect.h - 22 * s))
        cx, cy = rect.x + side / 2, rect.y + 10 * s + side / 2
        # silhouette
        body = hexapod_outline(cx, cy, side * 0.20)
        aapoly(surf, (28, 38, 50), body)
        aapoly(surf, BORDER, body, filled=False)
        lo, hi = (amb if amb is not None else 25.0), None
        if servo is not None and servo.size:
            hi = max(float(np.nanmax(servo)), lo + 10.0)
        else:
            hi = lo + 10.0
        legs = list(LEG_XY.items())
        dof = 3
        for li, (leg, (lx, ly)) in enumerate(legs):
            ux, uy = lx / math.hypot(lx, ly), ly / math.hypot(lx, ly)
            base = (cx - ly * side * 0.20 * 0.82, cy - lx * side * 0.20)
            for j in range(dof):
                d = side * (0.07 + 0.105 * j)
                px = base[0] - uy * d
                py = base[1] - ux * d
                if j > 0:
                    pd = side * (0.07 + 0.105 * (j - 1))
                    pygame.draw.line(surf, FAINT, (base[0] - uy * pd, base[1] - ux * pd), (px, py), max(2, int(3 * s)))
                k = li * dof + j
                v = float(servo[k]) if servo is not None and k < servo.size else float("nan")
                col = heat_color(v, lo - 2, hi + 2) if np.isfinite(v) else FAINT
                rr = pygame.Rect(0, 0, 14 * s, 10 * s)
                rr.center = (px, py)
                rrect(surf, col, rr, 2)
                rrect(surf, (0, 0, 0), rr, 2, 1)
        if buck is not None:
            aacircle(surf, bcol, (cx, cy + side * 0.06), 7 * s, filled=True)
            text(surf, "B", (cx, cy + side * 0.06), 9 * s, BG, "bold", anchor="center")
        text(surf, "FRONT", (cx, rect.y), 8.5 * s, MUTED, "bold", anchor="midtop", tracking=0.1)
        # readouts
        x = rect.x + side + 8 * s
        y = rect.y + 1 * s
        y = value_block(surf, (x, y), "ambient", _fmt(amb, 1), "°C", s, vpx=17) + 5 * s
        y = value_block(surf, (x, y), "buck (model)", _fmt(buck, 1), "°C", s, vpx=17, color=bcol) + 3 * s
        if isinstance(st, str):
            chip(surf, (x, y), st.upper(), s, bcol)
            y += 20 * s
        if servo is not None and servo.size and y + 34 * s < rect.bottom:
            i = int(np.nanargmax(servo))
            names = [f"{lg} {('coxa', 'femur', 'tibia')[j]}" for lg, _ in legs for j in range(dof)]
            nm = names[i] if i < len(names) else f"#{i}"
            y = value_block(surf, (x, y), f"hottest: {nm}", _fmt(servo[i], 1), "°C", s, vpx=15) + 4 * s
        # mini legend under the silhouette
        from .vision import IRON
        lr = pygame.Rect(rect.x + 6 * s, rect.bottom - 22 * s, side - 12 * s, 5 * s)
        if lr.w > 20 and rect.h > 150 * s:
            color_bar(surf, lr, IRON, f"{lo - 2:.0f}", f"{hi + 2:.0f} °C", s, vertical=False)


class FootTile(Tile):
    """Foot forces: bars per foot, a 6-foot gait timeline and the CoP inside the support polygon."""

    KIND = "foot"
    COLS = 2
    HIST = 150

    def feed(self, r):
        f = _arr(r, "forces_n", "force_n", "foot_n", "fz_n")
        c = _arr(r, "contact", "contacts")
        if f is not None:
            self.hist.setdefault("_f", deque(maxlen=self.HIST)).append(f.copy())
        if c is None and f is not None:
            c = (f > float(self.sensor.p("contact_n", None) or 0.5)).astype(float)
        if c is not None:
            self.hist.setdefault("_c", deque(maxlen=self.HIST)).append(np.asarray(c, float).copy())
        tot = _get(r, "sum_n", "total_n")
        if tot is not None:
            self.push("total", tot)

    def body(self, surf, rect, r, s, t):
        f = _arr(r, "forces_n", "force_n", "foot_n", "fz_n")
        names = _get(r, "leg_names", "feet", "legs", "names") or list(LEG_XY.keys())
        n = len(f) if f is not None else 6
        names = list(names)[:n] + [f"F{i}" for i in range(len(names), n)]
        fmax = float(self.sensor.p("max_n", None) or _get(r, "max_n", default=None) or 20.0)
        tot = _get(r, "sum_n", "total_n")
        mg = _get(r, "weight_n", "mg_n")
        if mg is None and getattr(self.sensor, "cfg", None) is not None:
            try:
                g = 9.81
                sim = getattr(self.dash.suite, "sim", None)
                if sim is not None:
                    g = float(abs(sim.model.opt.gravity[2]))       # Mars: 3.72 m/s2
                mg = float(self.sensor.cfg.total_mass_kg) * g
            except Exception:
                mg = None
        # left: bars
        bw = int(rect.w * 0.30)
        bh = (rect.h - 34 * s) / max(1, n)
        y0 = rect.y + 1 * s
        for i in range(n):
            y = y0 + i * bh
            v = float(f[i]) if f is not None else float("nan")
            text(surf, names[i], (rect.x, y + bh / 2), 10.5 * s, DIM, "semibold", anchor="midleft")
            br = pygame.Rect(rect.x + 26 * s, y + bh * 0.22, bw - 30 * s, bh * 0.56)
            col = GROUP_A if names[i] in ("LF", "RM", "LR") else GROUP_B
            hbar(surf, br, v / fmax if np.isfinite(v) else 0, col)
            text(surf, _fmt(v, 1), (br.right - 3 * s, br.centery), 9.5 * s, TEXT if v / fmax > 0.25 else DIM,
                 "semibold", anchor="midright", mono=True)
        ty = rect.bottom - 30 * s
        text(surf, f"sum {_fmt(tot, 1)} N" + (f"   m·g {float(mg):.1f} N" if mg is not None else ""),
             (rect.x, ty + 4 * s), 11 * s, TEXT, "semibold", mono=True)
        # middle: gait timeline
        gx = rect.x + bw + 8 * s
        gw = int(rect.w * 0.40)
        C = list(self.hist.get("_c", []))
        gr = pygame.Rect(gx, rect.y, gw, rect.h - 34 * s)
        rrect(surf, PLOT, gr.inflate(0, 4 * s), 4)
        if C:
            m = len(C)
            cw = gr.w / max(1, self.HIST)
            rows = len(C[-1])
            rh = gr.h / max(1, rows)
            for i in range(rows):
                col = GROUP_A if names[i] in ("LF", "RM", "LR") else GROUP_B
                yy = gr.y + i * rh
                pygame.draw.line(surf, GRID, (gr.x, yy + rh - 1), (gr.right, yy + rh - 1), 1)
                start = None
                for k in range(m + 1):
                    on = k < m and i < len(C[k]) and C[k][i] > 0.5
                    if on and start is None:
                        start = k
                    if (not on) and start is not None:
                        x0 = gr.right - (m - start) * cw
                        x1 = gr.right - (m - k) * cw
                        rrect(surf, col, pygame.Rect(x0, yy + rh * 0.2, max(1, x1 - x0), rh * 0.6), 2)
                        start = None
        text(surf, "stance timeline  (3 s)", (gr.x, rect.bottom - 26 * s), 9.5 * s, MUTED)
        # right: CoP in support polygon
        px0 = gr.right + 10 * s
        pr = pygame.Rect(px0, rect.y, rect.right - px0, rect.h - 34 * s)
        side = min(pr.w, pr.h)
        pr = pygame.Rect(pr.x + (pr.w - side) // 2, pr.y + (pr.h - side) // 2, side, side)
        rrect(surf, PLOT, pr, 4)
        feet = _arr(r, "feet_xy_body_mm")
        feet = feet / 1000.0 if feet is not None else _arr(r, "foot_xy_m", "feet_xy_m")
        cop = _arr(r, "cop_xy_body_mm")
        cop = cop / 1000.0 if cop is not None else _arr(r, "cop_xy_m", "cop_m")
        cont = C[-1] if C else None
        if feet is not None and feet.ndim == 2 and feet.shape[1] >= 2:
            ext = max(0.05, float(np.nanmax(np.abs(feet[:, :2]))) * 1.2)
            sc = side / 2 / ext

            def P(x, y):
                return (pr.centerx - y * sc, pr.centery - x * sc)
            stance = [i for i in range(len(feet)) if cont is None or (i < len(cont) and cont[i] > 0.5)]
            if len(stance) >= 3:
                pts = feet[stance, :2]
                hull = _convex_hull(pts)
                poly = [P(x, y) for x, y in hull]
                g = pygame.Surface(pr.size, pygame.SRCALPHA)
                pygame.draw.polygon(g, (*OK, 40), [(a - pr.x, b - pr.y) for a, b in poly])
                surf.blit(g, pr.topleft)
                pygame.draw.lines(surf, OK, True, poly, 1)
            for i, (x, y) in enumerate(feet[:, :2]):
                on = cont is None or (i < len(cont) and cont[i] > 0.5)
                aacircle(surf, (GROUP_A if names[i] in ("LF", "RM", "LR") else GROUP_B) if on else FAINT,
                         P(x, y), 3.5 * s, filled=on)
            aapoly(surf, GOLD_DIM, hexapod_outline(pr.centerx, pr.centery, 0.07 * sc), filled=False)
            if cop is not None and cop.size >= 2 and np.all(np.isfinite(cop[:2])):
                q = P(cop[0], cop[1])
                aacircle(surf, ERR, q, 5 * s, filled=True)
                aacircle(surf, TEXT, q, 5 * s)
        else:
            text(surf, "CoP", pr.center, 10 * s, MUTED, anchor="center")
        text(surf, "centre of pressure", (pr.centerx, rect.bottom - 26 * s), 9.5 * s, MUTED, anchor="midtop")


def _convex_hull(pts: np.ndarray) -> List[Tuple[float, float]]:
    P = sorted(set((float(x), float(y)) for x, y in pts))
    if len(P) < 3:
        return P

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


class PowerTile(Tile):
    """Power monitor: rail V / I / W, SOC gauge, current sparkline."""

    KIND = "power"

    def feed(self, r):
        i = _get(r, "current_a", "i_a", "bus_current_a")
        if i is not None:
            self.push("i", i)

    def body(self, surf, rect, r, s, t):
        v = _get(r, "bus_v", "voltage_v", "v_bus", "rail_v")
        i = _get(r, "current_a", "i_a", "bus_current_a")
        p = _get(r, "power_w", "p_w")
        soc = _get(r, "soc_pct", "soc")
        if soc is not None and float(soc) <= 1.0 and "soc_pct" not in (r.values if r else {}):
            soc = float(soc) * 100.0
        e = _get(r, "energy_wh", "energy_used_wh")
        cw = rect.w / 3
        value_block(surf, (rect.x, rect.y), "volts", _fmt(v, 2), "V", s, vpx=18)
        value_block(surf, (rect.x + cw, rect.y), "amps", _fmt(i, 2), "A", s, vpx=18, color=WARN)
        bot = value_block(surf, (rect.x + 2 * cw, rect.y), "watts", _fmt(p, 1), "W", s, vpx=18)
        sr = pygame.Rect(rect.x, bot + 6 * s, rect.w, rect.bottom - bot - 32 * s)
        hi_ = [x for x in self.hist.get("i", []) if x is not None and np.isfinite(x)]
        inner = plot_box(surf, sr, s, "rail current", f"0 … {max(hi_):.1f} A" if hi_ else "")
        sparkline(surf, inner, self.hist.get("i", []), WARN, vmin=0)
        y = rect.bottom - 20 * s
        text(surf, "SOC", (rect.x, y + 1 * s), 9.5 * s, MUTED, "bold", tracking=0.09)
        frac = float(soc) / 100.0 if soc is not None else float("nan")
        hbar(surf, pygame.Rect(rect.x + 32 * s, y + 2 * s, rect.w * 0.52, 9 * s), frac,
             ramp(1 - frac, ((0.0, OK), (0.6, WARN), (1.0, ERR))) if np.isfinite(frac) else FAINT)
        text(surf, f"{_fmt(soc, 0)} %", (rect.x + 38 * s + rect.w * 0.52, y), 10.5 * s, TEXT, "semibold", mono=True)
        if e is not None:
            text(surf, f"{_fmt(e, 2)} Wh", (rect.right, y), 10.5 * s, DIM, anchor="topright", mono=True)


class AttitudeTile(Tile):
    """IMU9 (fused orientation): artificial horizon + heading + calibration status."""

    KIND = "attitude"

    def body(self, surf, rect, r, s, t):
        roll = _get(r, "roll_deg", "roll")
        pitch = _get(r, "pitch_deg", "pitch")
        yaw = _get(r, "yaw_deg", "heading_deg", "yaw")
        side = int(min(rect.w * 0.56, rect.h))
        R = side / 2 - 3 * s
        c = (rect.x + side / 2, rect.y + rect.h / 2)
        sz = int(R * 2)
        hz = pygame.Surface((sz, sz), pygame.SRCALPHA)
        rl = math.radians(float(roll) if roll is not None and np.isfinite(roll) else 0.0)
        pt = float(pitch) if pitch is not None and np.isfinite(pitch) else 0.0
        ppd = R / 40.0                     # px per degree of pitch
        cxh, cyh = sz / 2, sz / 2 + pt * ppd
        # sky / ground split by the horizon line rotated by roll
        dx, dy = math.cos(rl), -math.sin(rl)
        L = sz * 2
        a = (cxh - dx * L, cyh - dy * L)
        b = (cxh + dx * L, cyh + dy * L)
        nx, ny = -dy, dx
        sky = [a, b, (b[0] - nx * L, b[1] - ny * L), (a[0] - nx * L, a[1] - ny * L)]
        gnd = [a, b, (b[0] + nx * L, b[1] + ny * L), (a[0] + nx * L, a[1] + ny * L)]
        pygame.draw.polygon(hz, (58, 116, 178), sky)
        pygame.draw.polygon(hz, (122, 86, 52), gnd)
        pygame.draw.line(hz, (240, 240, 240), a, b, 2)
        for k in (-20, -10, 10, 20):
            off = -k * ppd
            w = R * (0.28 if abs(k) == 10 else 0.42)
            p0 = (cxh + nx * off - dx * w / 2, cyh + ny * off - dy * w / 2)
            p1 = (cxh + nx * off + dx * w / 2, cyh + ny * off + dy * w / 2)
            pygame.draw.line(hz, (230, 230, 230), p0, p1, 1)
        mask = pygame.Surface((sz, sz), pygame.SRCALPHA)
        pygame.draw.circle(mask, (255, 255, 255, 255), (sz // 2, sz // 2), sz // 2)
        hz.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surf.blit(hz, (c[0] - sz / 2, c[1] - sz / 2))
        aacircle(surf, GRID_HI, c, R)
        pygame.draw.line(surf, GOLD, (c[0] - R * 0.55, c[1]), (c[0] - R * 0.18, c[1]), 3)
        pygame.draw.line(surf, GOLD, (c[0] + R * 0.18, c[1]), (c[0] + R * 0.55, c[1]), 3)
        aacircle(surf, GOLD, c, 3 * s, filled=True)
        x = rect.x + side + 10 * s
        y = rect.y + 1 * s
        y = value_block(surf, (x, y), "roll", _fmt(roll, 1), "°", s, vpx=15) + 2 * s
        y = value_block(surf, (x, y), "pitch", _fmt(pitch, 1), "°", s, vpx=15) + 2 * s
        y = value_block(surf, (x, y), "heading", _fmt(yaw, 1), "°", s, vpx=15) + 5 * s
        cal = _get(r, "cal_sys", "calib", "calibration", "calib_sys", "sys_cal")
        if cal is not None:
            ok = (float(cal) >= 3) if isinstance(cal, (int, float, np.integer, np.floating)) else bool(cal)
            chip(surf, (x, y), f"CAL {int(cal)}/3" if isinstance(cal, (int, float, np.integer, np.floating)) else "CAL",
                 s, OK if ok else WARN)


class RadioTile(Tile):
    """Radio link: RSSI bars, packet loss, link quality and an RSSI sparkline."""

    KIND = "radio"

    def feed(self, r):
        v = _get(r, "rssi_dbm", "rssi")
        if v is not None:
            self.push("rssi", v)

    def body(self, surf, rect, r, s, t):
        rssi = _get(r, "rssi_dbm", "rssi")
        loss = _get(r, "loss_pct", "packet_loss_pct", "per_pct")
        q = _get(r, "quality_pct", "link_quality_pct", "lq_pct")
        dist = _get(r, "distance_m", "range_m")
        nob = _get(r, "n_obstacles", "walls")
        # bars
        lvl = 0
        if rssi is not None and np.isfinite(rssi):
            lvl = int(np.clip((float(rssi) + 100) / 10, 0, 5))
        bx, by = rect.x, rect.y + 44 * s
        for k in range(5):
            h = (8 + k * 7) * s
            rr = pygame.Rect(bx + k * 10 * s, by - h, 7 * s, h)
            rrect(surf, (OK if lvl >= 4 else WARN if lvl >= 2 else ERR) if k < lvl else PLOT, rr, 2)
        value_block(surf, (rect.x + 58 * s, rect.y), "rssi", _fmt(rssi, 0), "dBm", s, vpx=18)
        value_block(surf, (rect.right, rect.y), "loss", _fmt(loss, 1), "%", s, vpx=18,
                    color=OK if loss is not None and float(loss) < 5 else WARN, anchor_right=True)
        sr = pygame.Rect(rect.x, rect.y + 52 * s, rect.w, rect.h - 74 * s)
        inner = plot_box(surf, sr, s, "RSSI (model)", "-100 … 0 dBm")
        sparkline(surf, inner, self.hist.get("rssi", []), CYAN, vmin=-100, vmax=0)
        parts = []
        if q is not None:
            parts.append(f"LQ {_fmt(q, 0)} %")
        if dist is not None:
            parts.append(f"{_fmt(dist, 1)} m to op.")
        if nob is not None:
            parts.append(f"{_fmt(nob, 0)} obst.")
        text(surf, "   ".join(parts), (rect.x, rect.bottom - 16 * s), 10.5 * s, DIM, mono=True)


class RangeTile(Tile):
    """Single-beam rangers (ultrasonic): distance bar + history."""

    KIND = "range"

    def feed(self, r):
        d = self._dist(r)
        self.push("d", d if d is not None else float("nan"))

    def _dist(self, r):
        d = _get(r, "range_m", "distance_m", "dist_m")
        if d is None:
            mm = _get(r, "range_mm", "distance_mm", "dist_mm")
            d = float(mm) / 1000.0 if mm is not None else None
        return d

    def body(self, surf, rect, r, s, t):
        d = self._dist(r)
        mxmm = _get(r, "max_mm")
        mx = float(mxmm) / 1000.0 if mxmm is not None else float(self.sensor.p("max_m", None) or 4.0)
        ok = d is not None and np.isfinite(d) and d > 0 and bool(_get(r, "echo", default=True))
        col = ramp(1 - min(1.0, d / min(mx, 1.5))) if ok else MUTED
        bot = value_block(surf, (rect.x, rect.y), "range", _fmt(d, 2) if ok else "no echo", "m" if ok else "", s,
                          color=col, vpx=20)
        echo = _get(r, "echo_us", "tof_us")
        if echo is not None:
            value_block(surf, (rect.right, rect.y), "echo", _fmt(echo, 0), "us", s, vpx=15, anchor_right=True)
        br = pygame.Rect(rect.x, bot + 8 * s, rect.w, 10 * s)
        hbar(surf, br, (d / mx) if ok else 0.0, col)
        for k in range(0, int(mx) + 1):
            x = br.x + br.w * k / mx
            pygame.draw.line(surf, GRID_HI, (x, br.bottom + 2), (x, br.bottom + 5 * s), 1)
            text(surf, f"{k}", (x, br.bottom + 5 * s), 8.5 * s, MUTED, anchor="midtop")
        sr = pygame.Rect(rect.x, br.bottom + 20 * s, rect.w, rect.bottom - br.bottom - 20 * s)
        if sr.h > 12:
            hd = [x for x in self.hist.get("d", []) if x is not None and np.isfinite(x)]
            inner = plot_box(surf, sr, s, "range history", f"0 … {max(hd):.2f} m" if hd else "")
            sparkline(surf, inner, self.hist.get("d", []), (236, 120, 84), vmin=0)


class ServoTile(Tile):
    """Smart-servo feedback: load per joint, grouped by leg, plus the hottest/most loaded joint."""

    KIND = "servo"

    def body(self, surf, rect, r, s, t):
        load = _arr(r, "load_pct", "loads_pct", "load")
        temp = _arr(r, "temp_c", "servo_c", "temps_c")
        pos = _arr(r, "pos_deg", "position_deg")
        n = len(load) if load is not None else 18
        legs = list(LEG_XY.keys())
        dof = max(1, n // 6)
        gw = rect.w / 6
        gh = rect.h - 40 * s
        for li, lg in enumerate(legs):
            x0 = rect.x + li * gw
            text(surf, lg, (x0 + gw / 2, rect.bottom - 36 * s), 10 * s, DIM, "semibold", anchor="midtop")
            for j in range(dof):
                k = li * dof + j
                v = float(load[k]) if load is not None and k < len(load) else float("nan")
                bw = (gw - 8 * s) / dof
                bxr = pygame.Rect(x0 + 4 * s + j * bw, rect.y, bw - 2 * s, gh)
                rrect(surf, PLOT, bxr, 2)
                if np.isfinite(v):
                    f = min(1.0, abs(v) / 100.0)
                    hh = max(2, int(gh * f))
                    rrect(surf, ramp(f), pygame.Rect(bxr.x, bxr.bottom - hh, bxr.w, hh), 2)
        parts = []
        if load is not None and len(load):
            i = int(np.nanargmax(np.abs(load)))
            nm = (r.extra or {}).get("names") or []
            lab = nm[i] if i < len(nm) else f"{legs[min(5, i // dof)]}{'CFT'[i % dof] if dof == 3 else i % dof}"
            parts.append(f"max load {abs(float(load[i])):.0f} % ({lab})")
        if temp is not None and len(temp):
            parts.append(f"max {float(np.nanmax(temp)):.0f} °C")
        text(surf, "   ".join(parts), (rect.x, rect.bottom - 18 * s), 10.5 * s, DIM, mono=True)


TILE_TYPES = {
    "rgb_camera": ImageTile, "depth_camera": ImageTile, "thermal_camera": ImageTile,
    "ir_ring": RadarTile, "lidar2d": LidarTile, "magnetometer": CompassTile, "gps": GpsTile,
    "barometer": BaroTile, "temperature": TempTile, "foot_force": FootTile, "power_monitor": PowerTile,
    "imu9": AttitudeTile, "radio_link": RadioTile, "ultrasonic": RangeTile, "servo_feedback": ServoTile,
}


# ============================================================================ dashboard
class SensorDashboard:
    """Ground-station style grid of sensor tiles (see the module docstring)."""

    def __init__(self, suite=None, theme=None, *, title: str = "MK2 SENSOR SUITE",
                 subtitle: str = "Mk2 payload (virtual prototype) · simulated · typical-datasheet noise models"):
        self.theme = dict(DEFAULT_THEME, **(theme or {}))
        self.title = title
        self.subtitle = subtitle
        self.page = 0
        self.pages = 1
        self.tiles: List[Tile] = []
        self.suite = None
        self.logging_csv = False
        self.status_text = ""
        self._page_rects: List[pygame.Rect] = []
        self._rect = None
        self.tile_errors: Dict[str, str] = {}
        self.set_suite(suite)

    # ------------------------------------------------------------------ setup
    def set_suite(self, suite) -> None:
        self.suite = suite
        self.tiles = []
        self.page = 0
        if suite is None:
            return
        sensors = list(getattr(suite, "sensors", []) or [])
        order = {t: i for i, t in enumerate(TYPE_ORDER)}
        ranked = sorted(enumerate(sensors), key=lambda kv: (order.get(kv[1].TYPE, 100), kv[0]))
        for _, sn in ranked:
            cls = TILE_TYPES.get(sn.TYPE, GenericTile)
            self.tiles.append(cls(self, sn))

    # ------------------------------------------------------------------ input
    def handle_event(self, ev) -> bool:
        """Mouse wheel / PageUp / PageDown / clicks on the page dots. Returns True if used."""
        if self.pages <= 1:
            return False
        if ev.type == pygame.MOUSEWHEEL and self._rect is not None and self._rect.collidepoint(pygame.mouse.get_pos()):
            self.page = (self.page - int(np.sign(ev.y))) % self.pages
            return True
        if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_PAGEDOWN, pygame.K_TAB):
            self.page = (self.page + 1) % self.pages
            return True
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_PAGEUP:
            self.page = (self.page - 1) % self.pages
            return True
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for i, r in enumerate(self._page_rects):
                if r.collidepoint(ev.pos):
                    self.page = i
                    return True
        return False

    def next_page(self) -> None:
        self.page = (self.page + 1) % max(1, self.pages)

    # ------------------------------------------------------------------ layout
    def _layout(self, rect: pygame.Rect, s: float):
        """Pages of [(tile, Rect)] for the content rect.

        Masonry columns in row units. The row unit shrinks (down to a minimum) until every
        tile fits on one page; if they still do not fit, the dashboard pages. Finally the
        last tile of each column is stretched so the columns end flush with the page."""
        gap = int(10 * s)
        min_w = 250 * s
        n0 = max(1, int((rect.w + gap) // (min_w + gap)))
        cands = []
        # also try one column fewer: in wide-but-short panels (the app's Sensors page) it
        # fills the height better; fewer pages always wins, then the fuller first page
        for ncols in ((n0, n0 - 1) if n0 >= 4 else (n0,)):
            col_w = (rect.w - gap * (ncols - 1)) / ncols
            hi_u = max(150 * s, min(215 * s, col_w * 0.70))
            lo_u = 146 * s
            best = None
            u = hi_u
            while True:
                pages = self._pack(rect, s, ncols, col_w, gap, u)
                if best is None or len(pages) < len(best[0]):
                    best = (pages, u)
                if len(pages) == 1 or u <= lo_u:
                    break
                u = max(lo_u, u - 6 * s)
            pages = best[0]
            used = max((r.bottom for _, r in pages[0]), default=rect.y) - rect.y
            cands.append((len(pages), -min(1.0, used / max(1, rect.h)), ncols, col_w, pages))
        npages, _, ncols, col_w, pages = min(cands, key=lambda c: (c[0], c[1]))
        for page in pages:
            self._stretch(page, rect, ncols, col_w, gap)
        return pages, ncols

    def _tile_h(self, tile, cols, s, col_w, gap, unit_h):
        h = tile.ROWS * unit_h + (tile.ROWS - 1) * gap
        if tile.KIND == "image":
            try:
                w, hh = tile.sensor.size()
                aspect = w / hh
            except Exception:
                aspect = 4 / 3
            bar = 34 * s if tile.sensor.TYPE != "rgb_camera" else 0
            h = max(unit_h, min(1.7 * unit_h, (col_w * cols - 20 * s - bar) / aspect + 76 * s))
        return h

    def _pack(self, rect, s, ncols, col_w, gap, unit_h):
        pages: List[List[Tuple[Tile, pygame.Rect]]] = [[]]
        heights = [0.0] * ncols
        for tile in self.tiles:
            cols = min(tile.COLS if ncols >= 3 else 1, ncols)
            h = self._tile_h(tile, cols, s, col_w, gap, unit_h)
            best, besty = 0, None
            for c0 in range(0, ncols - cols + 1):
                y = max(heights[c0:c0 + cols])
                if besty is None or y < besty - 1:
                    best, besty = c0, y
            if besty + h > rect.h + 1 and any(heights):
                pages.append([])
                heights = [0.0] * ncols
                best, besty = 0, 0.0
            x = rect.x + best * (col_w + gap)
            r = pygame.Rect(int(x), int(rect.y + besty), int(col_w * cols + gap * (cols - 1)), int(h))
            pages[-1].append((tile, r))
            for c in range(best, best + cols):
                heights[c] = besty + h + gap
        return pages

    @staticmethod
    def _stretch(page, rect, ncols, col_w, gap):
        """Spread each column's leftover height over its single-column, non-image tiles
        (capped at +45 % each) so the columns end (nearly) flush with the page."""
        cols: Dict[int, List[int]] = {}
        for i, (tile, r) in enumerate(page):
            c = int(round((r.x - rect.x) / (col_w + gap)))
            span = max(1, int(round((r.w + gap) / (col_w + gap))))
            for k in range(c, c + span):
                cols.setdefault(k, []).append(i)
        multi = {i for i, (t, r) in enumerate(page) if r.w > col_w * 1.5}
        for c, idx in cols.items():
            idx.sort(key=lambda i: page[i][1].y)
            if any(i in multi for i in idx):
                # only stretch the tiles below the last multi-column tile
                last_m = max(k for k, i in enumerate(idx) if i in multi)
                idx = idx[last_m + 1:]
            grow = [i for i in idx if page[i][0].KIND != "image"]
            if not idx or not grow:
                continue
            extra = rect.bottom - page[idx[-1]][1].bottom
            if extra <= 0:
                continue
            per = extra / len(grow)
            shift = 0.0
            for i in idx:
                tile, r = page[i]
                add = min(per, r.h * 0.45) if i in grow else 0.0
                page[i] = (tile, pygame.Rect(r.x, int(r.y + shift), r.w, int(r.h + add)))
                shift += add

    # ------------------------------------------------------------------ drawing
    def draw(self, surface: pygame.Surface, rect, t: float) -> None:
        rect = pygame.Rect(rect)
        self._rect = rect
        s = max(0.6, min(2.2, surface.get_height() / 1080.0))
        s = min(s, max(0.6, rect.w / 900.0) * 1.15)
        clip = surface.get_clip()
        surface.set_clip(rect)
        alpha_fill(surface, BG, rect, 236)
        # header
        hh = int(46 * s)
        hr = pygame.Rect(rect.x, rect.y, rect.w, hh)
        self._header(surface, hr, s, t)
        content = pygame.Rect(rect.x + 12 * s, rect.y + hh + 8 * s, rect.w - 24 * s, rect.h - hh - 16 * s)
        suite = self.suite
        if suite is None or not self.tiles:
            text(surface, "No simulated sensors configured (cfg.sensors is empty).", content.center, 14 * s, MUTED,
                 anchor="center")
            surface.set_clip(clip)
            return
        latest = getattr(suite, "latest", {})
        for tile in self.tiles:
            r = latest.get(tile.name)
            if r is not None:
                tile._on_reading(r)
        pages, _ = self._layout(content, s)
        self.pages = len(pages)
        self.page = min(self.page, self.pages - 1)
        for tile, tr in pages[self.page]:
            self._tile(surface, tile, tr, latest.get(tile.name), s, t)
        self._footer_pages(surface, rect, s)
        surface.set_clip(clip)

    def _header(self, surf, hr, s, t):
        rrect(surf, PANEL, hr)
        pygame.draw.line(surf, GOLD, (hr.x, hr.bottom - 1), (hr.right, hr.bottom - 1), 2)
        pygame.draw.rect(surf, GOLD, pygame.Rect(hr.x + 12 * s, hr.y + 11 * s, 4 * s, hh_(hr) - 22 * s))
        x = hr.x + 24 * s
        text(surf, self.title, (x, hr.y + 7 * s), 15 * s, GOLD, "bold", tracking=0.12)
        text(surf, self.subtitle, (x, hr.y + 26 * s), 10 * s, MUTED)
        suite = self.suite
        right = hr.right - 12 * s
        if suite is not None:
            n = len(getattr(suite, "sensors", []))
            cost = getattr(suite, "update_ms_last", 0.0)
            mass = suite.total_mass_g() if hasattr(suite, "total_mass_g") else None
            cur = suite.total_current_ma() if hasattr(suite, "total_current_ma") else None
            bits = [f"{n} sensors"]
            if mass is not None:
                bits.append(f"+{mass:.0f} g")
            if cur is not None:
                bits.append(f"{cur / 1000:.2f} A @5V")
            bits.append(f"{cost:.2f} ms/tick")
            r = text(surf, "  ·  ".join(bits), (right, hr.y + 9 * s), 10.5 * s, DIM, anchor="topright", mono=True)
            rr = chip(surf, (right, hr.y + 25 * s), "SIMULATED", s, GOLD, anchor="topright")
            if self.logging_csv:
                blink = (int(time.perf_counter() * 2) % 2) == 0
                cr = chip(surf, (rr.x - 8 * s, rr.y), "● REC CSV" if blink else "  REC CSV", s, ERR, anchor="topright")
                rr = cr
            if self.status_text:
                text(surf, self.status_text, (rr.x - 10 * s, rr.centery), 10 * s, MUTED, anchor="midright")

    def _footer_pages(self, surf, rect, s):
        self._page_rects = []
        if self.pages <= 1:
            return
        n = self.pages
        w = n * 16 * s + 120 * s
        x0 = rect.centerx - w / 2
        y = rect.bottom - 10 * s
        text(surf, f"page {self.page + 1}/{n}  ·  PgUp/PgDn", (x0 + n * 16 * s + 6 * s, y), 9.5 * s, MUTED,
             anchor="midleft")
        for i in range(n):
            c = (x0 + i * 16 * s + 6 * s, y)
            aacircle(surf, GOLD if i == self.page else FAINT, c, 4 * s, filled=True)
            self._page_rects.append(pygame.Rect(c[0] - 7 * s, c[1] - 7 * s, 14 * s, 14 * s))

    def _tile(self, surf, tile: Tile, r: pygame.Rect, reading, s, t):
        rrect(surf, PANEL, r, int(7 * s))
        rrect(surf, BORDER, r, int(7 * s), 1)
        cat = getattr(tile.sensor, "CATEGORY", "custom")
        ccol = CATEGORY_COLOR.get(cat, GOLD)
        pygame.draw.rect(surf, GOLD, pygame.Rect(r.x + 10 * s, r.y + 11 * s, 3 * s, 13 * s))
        tx = r.x + 19 * s
        # status dot
        now = time.perf_counter()
        err = getattr(self.suite, "errors", {}).get(tile.name) if self.suite is not None else None
        disabled = tile.name in getattr(self.suite, "disabled", set())
        fresh = now - tile.last_new_wall < 0.12
        stale = reading is None or (tile.rate_est > 0 and now - tile.last_new_wall > max(1.5, 4.0 / tile.rate_est))
        dcol = ERR if (err and disabled) else (OK if fresh else (FAINT if stale else (60, 150, 96)))
        # title row
        ttl = tile.title().upper()
        tag = _text("SIMULATED", 7.5 * s, MUTED, "bold", tracking=0.08)
        title_w = r.w - (tx - r.x) - tag.get_width() - 44 * s
        text(surf, fit(ttl, 11.5 * s, title_w, "bold", tracking=0.08), (tx, r.y + 9 * s), 11.5 * s, GOLD, "bold",
             tracking=0.08)
        chip(surf, (r.right - 22 * s, r.y + 10 * s), "SIMULATED", s, FAINT, anchor="topright", px=7.5)
        aacircle(surf, dcol, (r.right - 12 * s, r.y + 17 * s), 3.5 * s, filled=True)
        # subtitle: part · interface · rate
        rate = tile.rate_est if tile.rate_est > 0 else getattr(tile.sensor, "rate_hz", 0)
        sub = tile.subtitle()
        rate_s = f"{rate:.1f} Hz" if rate < 10 else f"{rate:.0f} Hz"
        rt = _text(rate_s, 9.5 * s, DIM, mono=True)
        surf.blit(rt, (r.right - 12 * s - rt.get_width(), r.y + 28 * s))
        text(surf, fit(sub, 10 * s, r.w - (tx - r.x) - rt.get_width() - 24 * s), (tx, r.y + 28 * s), 10 * s, MUTED)
        body = pygame.Rect(r.x + 10 * s, r.y + 46 * s, r.w - 20 * s, r.h - 54 * s)
        if err and disabled:
            text(surf, fit(f"sensor disabled: {err}", 10 * s, body.w), body.center, 10 * s, ERR, anchor="center")
            return
        try:
            clip = surf.get_clip()
            surf.set_clip(body.clip(clip) if clip else body)
            tile.body(surf, body, reading, s, t)
            surf.set_clip(clip)
        except Exception as e:  # a broken tile never takes the dashboard down
            surf.set_clip(clip)
            self.tile_errors[tile.name] = f"{type(e).__name__}: {e}"
            text(surf, fit(f"tile error: {type(e).__name__}: {e}", 10 * s, body.w), body.center, 10 * s, ERR,
                 anchor="center")
        if reading is None and tile.KIND != "image":
            text(surf, "waiting for data…", body.center, 11 * s, MUTED, anchor="center")


def hh_(r):
    return r.h
