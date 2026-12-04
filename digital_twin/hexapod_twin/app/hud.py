"""In-simulation HUD for TwinForge (pygame, drawn over the 3D view).

Everything here is drawing code; the simulator (``simulator.py``) owns the state and
passes a :class:`HudState` snapshot every frame. Layout (1920x1080 reference, scaled
with the window height, readable at 1366x768 and crisp at 2560x1600)::

    +-------------------+                                   +-----------+
    | world, mode,state |            toasts                 |  minimap  |
    | heading dial+chart|                                   | IR lamps  |
    | attitude (IMU)    |                                   | power/buck|
    |                   |                                   |           |
    | speed dist time   |       controller overlay          | watermark |
    +-------------------+-----------------------------------+-----------+

Performance: panel backgrounds, static dial faces and text are cached surfaces; no
full-screen alpha surfaces are created per frame (a 2560x1600 SRCALPHA fill+blit costs
several ms), so the whole HUD stays around 1-3 ms.

Pages (SPEC_FINAL 3), cycled with VIEW/BACK or Tab: **Drive** (the layout above),
**Sensors** (the Mk2 ``SensorDashboard`` in a right-hand panel) and **Systems**
(:class:`SystemsPanel`: power tree, 18-joint actuator table, thermal list, events). On the
two side pages the left 38 % keeps the 3D view (lens-shifted so the robot stays in view),
the world card and the stats bar.

Branding: TwinForge navy #232F3A and gold #D4A64A.
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import pygame

# --------------------------------------------------------------------------- palette
NAVY = (35, 47, 58)
NAVY_DEEP = (20, 27, 35)
GOLD = (212, 166, 74)
GOLD_SOFT = (232, 196, 120)
WHITE = (240, 244, 248)
TEXT = (226, 232, 238)
MUTED = (150, 164, 178)
DIM = (98, 112, 126)
GREEN = (76, 205, 138)
AMBER = (242, 182, 64)
ORANGE = (240, 132, 60)
RED = (232, 84, 76)
CYAN = (88, 186, 236)
BLUE = (70, 130, 220)
PANEL_RGBA = (18, 25, 33, 196)
PANEL_BORDER = (255, 255, 255, 26)

PAD_COLORS = {"A": (96, 190, 80), "B": (222, 80, 72), "X": (64, 140, 230), "Y": (236, 190, 50)}

STATE_COLORS = {"OFF": MUTED, "STAND_UP": AMBER, "ACTIVE": GREEN, "SIT_DOWN": AMBER, "LOWBATT": RED}
AUTO_LABELS = {"FWD": "FORWARD", "TURN": "TURN", "BACKUP": "BACKUP"}
BUCK_COLORS = {"OK": GREEN, "WARM": AMBER, "HOT": ORANGE, "CRITICAL": RED, "FAILED": RED}


def lerp_col(a, b, t: float):
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def with_alpha(c, a: int):
    return (int(c[0]), int(c[1]), int(c[2]), int(max(0, min(255, a))))


# --------------------------------------------------------------------------- fonts
_WIN_FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
_FONT_FILES = {
    # role: candidates (first existing wins)
    "title": ["segoeuib.ttf", "seguisb.ttf"],
    "label": ["seguisb.ttf", "segoeuib.ttf"],
    "body": ["segoeui.ttf"],
    "num": ["bahnschrift.ttf", "seguisb.ttf"],
    "mono": ["consola.ttf"],
    "black": ["seguibl.ttf", "segoeuib.ttf"],
}


def _asset_fonts() -> Dict[str, Path]:
    """Fonts shipped by the menu-launcher in app/assets/fonts (classified by file name)."""
    out: Dict[str, Path] = {}
    try:
        d = Path(__file__).resolve().parent / "assets" / "fonts"
        if not d.is_dir():
            return out
        files = sorted([p for p in d.iterdir() if p.suffix.lower() in (".ttf", ".otf")])
        for p in files:
            n = p.stem.lower()
            if "variable" in n:
                continue
            if "mono" in n:
                out.setdefault("mono", p)
            elif "black" in n or "extrabold" in n:
                out.setdefault("black", p)
            elif "semibold" in n:
                out["label"] = p
            elif "medium" in n:
                out.setdefault("label", p)
            elif "bold" in n:
                out.setdefault("title", p)
            elif "regular" in n or n.endswith("-r"):
                out.setdefault("body", p)
    except Exception:
        pass
    return out


class Fonts:
    """Font cache by (role, pixel size). Roles: title, label, body, num, mono, black."""

    def __init__(self):
        self._cache: Dict[Tuple[str, int], pygame.font.Font] = {}
        self._glyphs: Dict[Tuple[str, str], bool] = {}
        self._paths: Dict[str, Optional[Path]] = {}
        assets = _asset_fonts()
        for role, cands in _FONT_FILES.items():
            p = None
            if role in assets and role != "num":
                p = assets[role]
            else:
                for c in cands:
                    q = _WIN_FONTS / c
                    if q.is_file():
                        p = q
                        break
            if p is None and role in assets:
                p = assets[role]
            self._paths[role] = p

    def fallback(self, role: str, px: int) -> pygame.font.Font:
        """Segoe UI of the same role, for glyphs the primary (asset) font lacks (→ ≈ ×)."""
        key = ("fb:" + role, max(8, int(round(px))))
        f = self._cache.get(key)
        if f is None:
            name = {"title": "segoeuib.ttf", "black": "seguibl.ttf", "label": "seguisb.ttf"}.get(role, "segoeui.ttf")
            p = _WIN_FONTS / name
            try:
                f = pygame.font.Font(str(p), key[1]) if p.is_file() else pygame.font.SysFont("segoeui", key[1])
            except Exception:
                f = self.get(role, px)
            self._cache[key] = f
        return f

    def has_glyph(self, role: str, ch: str) -> bool:
        if ord(ch) < 128:
            return True
        key = (role, ch)
        v = self._glyphs.get(key)
        if v is None:
            f = self.get(role, 20)
            try:
                nd = pygame.image.tobytes(f.render("🧿", True, (255, 255, 255)), "RGB")
                g = pygame.image.tobytes(f.render(ch, True, (255, 255, 255)), "RGB")
                v = g != nd
            except Exception:
                v = True
            self._glyphs[key] = v
        return v

    def get(self, role: str, px: int) -> pygame.font.Font:
        px = max(8, int(round(px)))
        key = (role, px)
        f = self._cache.get(key)
        if f is None:
            p = self._paths.get(role)
            try:
                f = pygame.font.Font(str(p), px) if p else None
            except Exception:
                f = None
            if f is None:
                try:
                    f = pygame.font.SysFont("segoeui", px, bold=role in ("title", "label", "black"))
                except Exception:
                    f = pygame.font.Font(None, px)
            self._cache[key] = f
        return f


class TextCache:
    """LRU cache of rendered text surfaces."""

    def __init__(self, fonts: Fonts, size: int = 700):
        self.fonts = fonts
        self.size = size
        self._c: "OrderedDict[tuple, pygame.Surface]" = OrderedDict()
        self._sizes: Dict[tuple, Tuple[int, int]] = {}     # (text, role, px) -> size (HUD measures every frame)

    def render(self, text: str, role: str, px: int, color, *, tracking: int = 0) -> pygame.Surface:
        key = (text, role, int(px), tuple(color), tracking)
        s = self._c.get(key)
        if s is not None:
            self._c.move_to_end(key)
            return s
        f = self.fonts.get(role, px)
        col = tuple(color[:3])
        if any(not self.fonts.has_glyph(role, ch) for ch in text):
            s = self._render_mixed(text, role, px, col)
        elif tracking and text:
            parts = [f.render(ch, True, col) for ch in text]
            w = sum(p.get_width() for p in parts) + tracking * (len(parts) - 1)
            s = pygame.Surface((max(1, w), f.get_height()), pygame.SRCALPHA)
            x = 0
            for p in parts:
                s.blit(p, (x, 0))
                x += p.get_width() + tracking
        else:
            s = f.render(text, True, col)
        if len(color) > 3 and color[3] < 255:
            s = s.convert_alpha() if pygame.display.get_surface() else s
            s.set_alpha(color[3])
        self._c[key] = s
        if len(self._c) > self.size:
            self._c.popitem(last=False)
        return s

    def _render_mixed(self, text: str, role: str, px, col) -> pygame.Surface:
        """Render runs with the primary font and the Segoe fallback for missing glyphs."""
        runs: List[Tuple[bool, str]] = []
        for ch in text:
            ok = self.fonts.has_glyph(role, ch)
            if runs and runs[-1][0] == ok:
                runs[-1] = (ok, runs[-1][1] + ch)
            else:
                runs.append((ok, ch))
        f, fb = self.fonts.get(role, px), self.fonts.fallback(role, px)
        parts = [(f if ok else fb).render(t, True, col) for ok, t in runs]
        asc = max(f.get_ascent(), fb.get_ascent())
        h = max(p.get_height() for p in parts) + abs(f.get_ascent() - fb.get_ascent())
        out = pygame.Surface((max(1, sum(p.get_width() for p in parts)), h), pygame.SRCALPHA)
        x = 0
        for (ok, _), p in zip(runs, parts):
            out.blit(p, (x, asc - (f if ok else fb).get_ascent()))
            x += p.get_width()
        return out

    def blit(self, surf, text, role, px, color, pos, anchor="topleft", *, tracking: int = 0) -> pygame.Rect:
        s = self.render(text, role, px, color, tracking=tracking)
        r = s.get_rect(**{anchor: (int(pos[0]), int(pos[1]))})
        surf.blit(s, r)
        return r

    def size_of(self, text, role, px) -> Tuple[int, int]:
        key = (text, role, max(8, int(round(px))))
        sz = self._sizes.get(key)
        if sz is not None:
            return sz
        if any(not self.fonts.has_glyph(role, ch) for ch in text):
            sz = self.render(text, role, px, (255, 255, 255)).get_size()
        else:
            sz = self.fonts.get(role, px).size(text)
        if len(self._sizes) > 4000:
            self._sizes.clear()
        self._sizes[key] = sz
        return sz


# --------------------------------------------------------------------------- primitives
_RR_CACHE: "OrderedDict[tuple, pygame.Surface]" = OrderedDict()


def rounded_surface(w: int, h: int, radius: int, fill, border=None, border_w: int = 1,
                    top_highlight: bool = False) -> pygame.Surface:
    """Anti-aliased rounded rectangle (2x supersampled once, then cached)."""
    key = (w, h, radius, tuple(fill), tuple(border) if border else None, border_w, top_highlight)
    s = _RR_CACHE.get(key)
    if s is not None:
        _RR_CACHE.move_to_end(key)
        return s
    w, h = max(2, int(w)), max(2, int(h))
    k = 2
    big = pygame.Surface((w * k, h * k), pygame.SRCALPHA)
    rr = max(0, int(radius) * k)
    if border:
        pygame.draw.rect(big, border, big.get_rect(), border_radius=rr)
        inner = big.get_rect().inflate(-2 * border_w * k, -2 * border_w * k)
        pygame.draw.rect(big, (0, 0, 0, 0), inner, border_radius=max(0, rr - border_w * k))
        # draw fill without blending over the cleared area
        tmp = pygame.Surface(inner.size, pygame.SRCALPHA)
        pygame.draw.rect(tmp, fill, tmp.get_rect(), border_radius=max(0, rr - border_w * k))
        big.blit(tmp, inner.topleft)
    else:
        pygame.draw.rect(big, fill, big.get_rect(), border_radius=rr)
    if top_highlight:
        hl = pygame.Surface((w * k - 2 * rr, 2 * k), pygame.SRCALPHA)
        hl.fill((255, 255, 255, 22))
        big.blit(hl, (rr, k))
    s = pygame.transform.smoothscale(big, (w, h))
    _RR_CACHE[key] = s
    if len(_RR_CACHE) > 300:
        _RR_CACHE.popitem(last=False)
    return s


def draw_panel(surf: pygame.Surface, rect: pygame.Rect, s: float, *, fill=PANEL_RGBA, border=PANEL_BORDER,
               radius: Optional[int] = None) -> None:
    r = int(round((radius if radius is not None else 12) * s))
    surf.blit(rounded_surface(rect.w, rect.h, r, fill, border, 1, True), rect.topleft)


_CIRCLE_CACHE: Dict[tuple, pygame.Surface] = {}


def aa_disc(r: float, color, *, ring=None, ring_w: float = 0.0) -> pygame.Surface:
    """Anti-aliased filled disc (optionally with a ring), supersampled and cached."""
    key = (round(r, 1), tuple(color), tuple(ring) if ring else None, round(ring_w, 1))
    s = _CIRCLE_CACHE.get(key)
    if s is not None:
        return s
    k = 3
    d = int(math.ceil(r * 2 + 2))
    big = pygame.Surface((d * k, d * k), pygame.SRCALPHA)
    c = (d * k / 2, d * k / 2)
    if ring and ring_w > 0:
        pygame.draw.circle(big, ring, c, r * k)
        pygame.draw.circle(big, color, c, max(0.0, (r - ring_w) * k))
    else:
        pygame.draw.circle(big, color, c, r * k)
    s = pygame.transform.smoothscale(big, (d, d))
    if len(_CIRCLE_CACHE) > 400:
        _CIRCLE_CACHE.clear()
    _CIRCLE_CACHE[key] = s
    return s


def blit_disc(surf, center, r, color, **kw) -> None:
    d = aa_disc(r, color, **kw)
    surf.blit(d, d.get_rect(center=(int(round(center[0])), int(round(center[1])))))


_GLOW_CACHE: Dict[tuple, pygame.Surface] = {}


def glow(r: float, color, alpha: int = 140) -> pygame.Surface:
    key = (int(r), tuple(color), alpha)
    s = _GLOW_CACHE.get(key)
    if s is None:
        d = int(r * 2)
        s = pygame.Surface((d, d), pygame.SRCALPHA)
        steps = 14
        for i in range(steps, 0, -1):
            t = i / steps
            a = int(alpha * (1 - t) ** 1.6)
            pygame.draw.circle(s, (*color[:3], a), (d // 2, d // 2), max(1, int(r * t)))
        _GLOW_CACHE[key] = s
    return s


def aa_polygon(surf, color, pts) -> None:
    pygame.draw.polygon(surf, color, pts)
    pygame.draw.aalines(surf, color, True, pts)


def thick_aaline(surf, color, p0, p1, w: float) -> None:
    """Anti-aliased line of width w (polygon + aa edges)."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return
    if w <= 1.5:
        pygame.draw.aaline(surf, color, p0, p1)
        return
    nx, ny = -dy / L * w / 2, dx / L * w / 2
    pts = [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]
    aa_polygon(surf, color, pts)


def chip(tc: TextCache, surf, x: int, y: int, text: str, s: float, *, fg=WHITE, bg=(60, 70, 82), outline=None,
         px: float = 13, pad_x: float = 9, h: float = 22, role="label", tracking: float = 0.6) -> pygame.Rect:
    """A small rounded label (status chips, badges). Returns its rect."""
    fpx = px * s
    trk = int(round(tracking * s))
    tw, th = tc.render(text, role, fpx, fg, tracking=trk).get_size()
    H = int(round(h * s))
    W = int(tw + 2 * pad_x * s)
    rr = H // 2
    if outline is not None:
        surf.blit(rounded_surface(W, H, rr, bg, outline, max(1, int(round(1.3 * s)))), (x, y))
    else:
        surf.blit(rounded_surface(W, H, rr, bg), (x, y))
    tc.blit(surf, text, role, fpx, fg, (x + W / 2, y + H / 2 + 0.5 * s), "center", tracking=trk)
    return pygame.Rect(x, y, W, H)


def pad_glyph(tc: TextCache, surf, center, name: str, s: float, r: float = 10.5) -> pygame.Rect:
    """Inline controller button glyph: coloured disc for A/B/X/Y, rounded tag otherwise."""
    cx, cy = center
    if name in PAD_COLORS:
        rr = r * s
        blit_disc(surf, (cx, cy), rr, PAD_COLORS[name], ring=(255, 255, 255), ring_w=max(1.0, 1.2 * s))
        tc.blit(surf, name, "title", 12.5 * s, (255, 255, 255), (cx, cy + 0.5 * s), "center")
        return pygame.Rect(int(cx - rr), int(cy - rr), int(2 * rr), int(2 * rr))
    label = name.replace("DPAD", "D-pad")
    tw, _ = tc.size_of(label, "label", 11 * s)
    W, H = int(tw + 12 * s), int(19 * s)
    rect = pygame.Rect(0, 0, W, H)
    rect.center = (int(cx), int(cy))
    surf.blit(rounded_surface(W, H, int(5 * s), (78, 90, 104), (200, 210, 220), max(1, int(s))), rect.topleft)
    tc.blit(surf, label, "label", 11 * s, WHITE, rect.center, "center")
    return rect


def glyph_width(tc: TextCache, name: str, s: float, r: float = 10.5) -> int:
    if name in PAD_COLORS:
        return int(2 * r * s)
    label = name.replace("DPAD", "D-pad")
    return int(tc.size_of(label, "label", 11 * s)[0] + 12 * s)


def rich_text(tc: TextCache, surf, x, y, text: str, s: float, *, px=15.0, color=TEXT, role="label",
              measure_only=False) -> int:
    """Text with inline pad glyphs: ``"Press [A] to stand up"``. Returns the width."""
    parts: List[Tuple[str, str]] = []
    i = 0
    while i < len(text):
        j = text.find("[", i)
        if j < 0:
            parts.append(("t", text[i:]))
            break
        k = text.find("]", j)
        if k < 0:
            parts.append(("t", text[i:]))
            break
        if j > i:
            parts.append(("t", text[i:j]))
        parts.append(("g", text[j + 1:k]))
        i = k + 1
    fpx = px * s
    h = tc.fonts.get(role, fpx).get_height()
    cx = x
    for kind, val in parts:
        if kind == "t":
            if not val:
                continue
            if not measure_only:
                tc.blit(surf, val, role, fpx, color, (cx, y), "topleft")
            cx += tc.size_of(val, role, fpx)[0]
        else:
            gw = glyph_width(tc, val, s)
            if not measure_only:
                pad_glyph(tc, surf, (cx + gw / 2 + 2 * s, y + h / 2), val, s)
            cx += gw + 4 * s
    return int(cx - x)


def fmt_time(t: float) -> str:
    t = max(0.0, float(t))
    m, sec = divmod(int(t), 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h:d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


# --------------------------------------------------------------------------- state
@dataclass
class HudState:
    """Snapshot the simulator hands to the HUD every frame."""
    world_title: str = ""
    world_tag: str = ""
    mode_auto: bool = False
    tel: Any = None                       # simulation.Telemetry (latest tick)
    err_hist: Sequence[Tuple[float, float]] = ()   # (sim t, heading err deg)
    pid_enabled: bool = True
    buck_temp_c: float = 30.0
    buck_status: str = "OK"
    buck_label: str = ""
    buck_loss_w: float = 0.0
    buck_timelapse: float = 1.0
    servo_power: bool = True
    fps: float = 0.0
    rtf: float = 1.0
    behind: bool = False
    sim_time: float = 0.0
    camera_label: str = ""
    backend_label: str = ""
    speed_level: int = 5
    pot2: int = 128
    recording: bool = False
    rec_time: float = 0.0
    ir_range_mm: float = 200.0
    paused: bool = False


# --------------------------------------------------------------------------- the HUD
class Hud:
    """Draws all HUD panels. ``hud.draw(screen, state, minimap=..., layout_only=False)``."""

    LEFT_W = 330
    RIGHT_W = 290

    def __init__(self, fonts: Optional[Fonts] = None):
        self.fonts = fonts or Fonts()
        self.tc = TextCache(self.fonts)
        self.s = 1.0
        self.size = (0, 0)
        self._dial_face: Optional[pygame.Surface] = None
        self._dial_key = None
        self._horizon_mask: Optional[pygame.Surface] = None
        self._horizon_key = None
        self.rects: Dict[str, pygame.Rect] = {}
        self._ir_anim = [0.0, 0.0]

    # ------------------------------------------------------------- layout
    def layout(self, w: int, h: int) -> float:
        # small windows (1366x768) get a scale floor of 0.8 so 10-11 px labels stay readable;
        # the columns still fit (left 264 px + right 232 px of 1366)
        s = max(0.8 if h >= 700 else 0.7, min(2.2, h / 1080.0))
        if w / max(h, 1) < 1.5:          # narrow windows: keep the side columns from meeting
            s = min(s, w / 1700.0)
        s = max(0.62, s)
        if (w, h) != self.size or abs(s - self.s) > 1e-6:
            self.size = (w, h)
            self.s = s
            self._dial_face = None
            self._horizon_mask = None
        m = int(22 * s)
        L = int(self.LEFT_W * s)
        R = int(self.RIGHT_W * s)
        gap = int(12 * s)
        r = {}
        r["title"] = pygame.Rect(m, m, L, int(98 * s))
        r["heading"] = pygame.Rect(m, r["title"].bottom + gap, L, int(252 * s))
        r["attitude"] = pygame.Rect(m, r["heading"].bottom + gap, L, int(128 * s))
        r["minimap"] = pygame.Rect(w - m - R, m, R, R + int(28 * s))
        r["ir"] = pygame.Rect(w - m - R, r["minimap"].bottom + gap, R, int(98 * s))
        r["power"] = pygame.Rect(w - m - R, r["ir"].bottom + gap, R, int(206 * s))
        r["stats"] = pygame.Rect(m, h - m - int(64 * s), int(520 * s), int(64 * s))
        self.rects = r
        return s

    # ------------------------------------------------------------- helpers
    def _title(self, surf, rect, text, s, *, right_text=None, right_color=MUTED):
        x, y = rect.x + int(14 * s), rect.y + int(10 * s)
        pygame.draw.rect(surf, GOLD, (rect.x + int(1 * s), y + int(2 * s), max(2, int(3 * s)), int(13 * s)),
                         border_radius=max(1, int(1.5 * s)))
        self.tc.blit(surf, text, "label", 12.5 * s, GOLD_SOFT, (x, y - 1 * s), tracking=int(round(1.2 * s)))
        if right_text:
            self.tc.blit(surf, right_text, "label", 12 * s, right_color, (rect.right - int(14 * s), y - 1 * s),
                         "topright")
        return y + int(22 * s)

    # ------------------------------------------------------------- panels
    def draw_title(self, surf, st: HudState, s: float) -> None:
        rect = self.rects["title"]
        draw_panel(surf, rect, s)
        tc = self.tc
        x = rect.x + int(16 * s)
        y = rect.y + int(9 * s)
        tc.blit(surf, "SIMULATED WORLD", "label", 10.5 * s, GOLD_SOFT, (x, y), tracking=int(round(1.4 * s)))
        title = (st.world_title or "World").upper()
        px = 24.0
        while px > 15 and tc.size_of(title, "black", px * s)[0] + len(title) * 1.0 * s > rect.w - 30 * s:
            px -= 1.0
        tc.blit(surf, title, "black", px * s, WHITE, (x, y + 15 * s), tracking=int(round(1.0 * s)))
        tel = st.tel
        cy = rect.y + int(62 * s)
        if st.mode_auto:
            r = chip(tc, surf, x, cy, "AUTONOMOUS", s, fg=(10, 28, 38), bg=CYAN)
        else:
            r = chip(tc, surf, x, cy, "MANUAL", s, fg=GOLD_SOFT, bg=(40, 44, 40, 255), outline=GOLD)
        state = getattr(tel, "state", "OFF") if tel is not None else "OFF"
        col = STATE_COLORS.get(state, MUTED)
        if not st.servo_power:
            r2 = chip(tc, surf, r.right + int(7 * s), cy, "SERVO RAIL OFF", s, fg=WHITE, bg=RED)
        else:
            r2 = chip(tc, surf, r.right + int(7 * s), cy, state, s, fg=(14, 22, 28) if state != "OFF" else WHITE,
                      bg=col if state != "OFF" else (70, 80, 92))
        if st.mode_auto and tel is not None and state == "ACTIVE":
            sub = AUTO_LABELS.get(getattr(tel, "auto_state", "FWD"), getattr(tel, "auto_state", ""))
            subc = {"FORWARD": (120, 210, 160), "TURN": AMBER, "BACKUP": ORANGE}.get(sub, MUTED)
            chip(tc, surf, r2.right + int(7 * s), cy, sub, s, fg=subc, bg=(30, 40, 50), outline=subc)

    def _dial_face_surface(self, R: int, s: float) -> pygame.Surface:
        key = (R, round(s, 3))
        if self._dial_face is not None and self._dial_key == key:
            return self._dial_face
        k = 2
        D = 2 * R + 4
        big = pygame.Surface((D * k, D * k), pygame.SRCALPHA)
        c = (D * k / 2, D * k / 2)
        Rk = R * k
        pygame.draw.circle(big, (12, 18, 24, 235), c, Rk)
        pygame.draw.circle(big, (255, 255, 255, 40), c, Rk, max(1, int(1.2 * s * k)))
        pygame.draw.circle(big, (255, 255, 255, 18), c, Rk * 0.62, max(1, int(1 * s * k)))
        for deg in range(0, 360, 5):
            a = math.radians(deg - 90)
            major = deg % 30 == 0
            mid = deg % 10 == 0
            r0 = Rk * (0.80 if major else 0.86 if mid else 0.90)
            col = (235, 240, 245, 230) if major else (180, 190, 200, 150) if mid else (140, 150, 160, 90)
            w = max(1, int((2.2 if major else 1.3) * s * k))
            pygame.draw.line(big, col, (c[0] + math.cos(a) * r0, c[1] + math.sin(a) * r0),
                             (c[0] + math.cos(a) * Rk * 0.96, c[1] + math.sin(a) * Rk * 0.96), w)
        face = pygame.transform.smoothscale(big, (D, D))
        f = self.fonts.get("num", int(11 * s))
        for deg, lab in ((0, "0"), (90, "90"), (180, "180"), (270, "-90")):
            a = math.radians(deg - 90)
            t = f.render(lab, True, (190, 200, 210))
            p = (D / 2 + math.cos(a) * R * 0.64, D / 2 + math.sin(a) * R * 0.64)
            face.blit(t, t.get_rect(center=(int(p[0]), int(p[1]))))
        self._dial_face = face
        self._dial_key = key
        return face

    def draw_heading(self, surf, st: HudState, s: float) -> None:
        rect = self.rects["heading"]
        draw_panel(surf, rect, s)
        tc = self.tc
        tel = st.tel
        pid_on = st.pid_enabled
        y0 = self._title(surf, rect, "HEADING  ·  IMU PID", s)
        R = int(64 * s)
        cx, cy = rect.x + int(18 * s) + R, y0 + int(6 * s) + R
        face = self._dial_face_surface(R, s)
        surf.blit(face, face.get_rect(center=(cx, cy)))
        yaw = float(getattr(tel, "yaw_est", 0.0)) if tel is not None else 0.0
        tgt = float(getattr(tel, "target", 0.0)) if tel is not None else 0.0
        err = float(getattr(tel, "err", 0.0)) if tel is not None else 0.0

        def pt(deg, rr):
            a = math.radians(deg - 90)
            return (cx + math.cos(a) * rr, cy + math.sin(a) * rr)

        # error arc between yaw and target
        e = ((tgt - yaw + 180) % 360) - 180
        if abs(e) > 0.4:
            n = max(2, int(abs(e) / 3))
            ecol = GREEN if abs(e) < 5 else AMBER if abs(e) < 20 else RED
            pts = [pt(yaw + e * i / n, R * 0.74) for i in range(n + 1)]
            pygame.draw.lines(surf, ecol, False, pts, max(2, int(3 * s)))
        # target marker (cyan notch on the rim)
        tp = pt(tgt, R * 0.98)
        a = math.radians(tgt - 90)
        nrm = (math.cos(a), math.sin(a))
        tng = (-nrm[1], nrm[0])
        w = 7 * s
        tri = [(tp[0] - nrm[0] * 12 * s, tp[1] - nrm[1] * 12 * s),
               (tp[0] + tng[0] * w, tp[1] + tng[1] * w), (tp[0] - tng[0] * w, tp[1] - tng[1] * w)]
        aa_polygon(surf, CYAN, tri)
        # needle (current yaw)
        a = math.radians(yaw - 90)
        f = (math.cos(a), math.sin(a))
        n = (-f[1], f[0])
        tip = (cx + f[0] * R * 0.80, cy + f[1] * R * 0.80)
        tail = (cx - f[0] * R * 0.22, cy - f[1] * R * 0.22)
        bw = 5.5 * s
        needle = [tip, (cx + n[0] * bw, cy + n[1] * bw), tail, (cx - n[0] * bw, cy - n[1] * bw)]
        aa_polygon(surf, GOLD, needle)
        blit_disc(surf, (cx, cy), 5.5 * s, NAVY_DEEP, ring=GOLD, ring_w=2 * s)
        # numbers
        x = cx + R + int(20 * s)
        yy = y0 + int(2 * s)
        rows = (("YAW", f"{yaw:+.1f}°", WHITE), ("TARGET", f"{tgt:+.1f}°", CYAN),
                ("ERROR", f"{err:+.1f}°", GREEN if abs(err) < 5 else AMBER if abs(err) < 20 else RED))
        for lab, val, col in rows:
            tc.blit(surf, lab, "label", 10.5 * s, MUTED, (x, yy), tracking=int(round(0.8 * s)))
            tc.blit(surf, val, "num", 21 * s, col, (x, yy + 13 * s))
            yy += int(40 * s)
        if pid_on:
            chip(tc, surf, x, yy + int(2 * s), "PID ON", s, fg=(10, 30, 20), bg=GREEN, px=12)
        else:
            chip(tc, surf, x, yy + int(2 * s), "PID OFF", s, fg=WHITE, bg=RED, px=12)
        # strip chart of the heading error
        ch = pygame.Rect(rect.x + int(14 * s), rect.bottom - int(62 * s), rect.w - int(28 * s), int(50 * s))
        self._strip_chart(surf, ch, st.err_hist, s, pid_on)

    def _strip_chart(self, surf, r: pygame.Rect, hist, s: float, pid_on: bool) -> None:
        tc = self.tc
        pygame.draw.rect(surf, (10, 15, 20), r, border_radius=int(6 * s))
        mid = r.centery
        pygame.draw.line(surf, (70, 82, 94), (r.x + 4, mid), (r.right - 4, mid), 1)
        tc.blit(surf, "heading error · last 10 s", "body", 10 * s, DIM, (r.x + 6 * s, r.y + 2 * s))
        if not hist or len(hist) < 2:
            return
        t1 = hist[-1][0]
        t0 = t1 - 10.0
        vals = [e for t, e in hist if t >= t0]
        if len(vals) < 2:
            return
        peak = max(5.0, max(abs(v) for v in vals))
        scale = 10.0 if peak <= 10 else 30.0 if peak <= 30 else 90.0 if peak <= 90 else 180.0
        tc.blit(surf, f"±{scale:.0f}°", "num", 10 * s, DIM, (r.right - 6 * s, r.y + 2 * s), "topright")
        hh = (r.h / 2 - 4 * s)
        pts = []
        step = max(1, len(hist) // max(60, r.w // 2))
        for i in range(0, len(hist), step):
            t, e = hist[i]
            if t < t0:
                continue
            px = r.x + 4 + (t - t0) / 10.0 * (r.w - 8)
            py = mid - max(-1.0, min(1.0, e / scale)) * hh
            pts.append((px, py))
        t, e = hist[-1]
        pts.append((r.x + 4 + (t - t0) / 10.0 * (r.w - 8), mid - max(-1.0, min(1.0, e / scale)) * hh))
        if len(pts) >= 2:
            col = GOLD if pid_on else RED
            pygame.draw.lines(surf, lerp_col(col, (10, 15, 20), 0.35), False, pts, max(2, int(round(2.2 * s))))
            pygame.draw.aalines(surf, col, False, pts)
            blit_disc(surf, pts[-1], 2.8 * s, col)

    def _horizon_mask_surface(self, R: int) -> pygame.Surface:
        if self._horizon_mask is not None and self._horizon_key == R:
            return self._horizon_mask
        k = 3
        big = pygame.Surface((2 * R * k, 2 * R * k), pygame.SRCALPHA)
        big.fill((255, 255, 255, 0))
        pygame.draw.circle(big, (255, 255, 255, 255), (R * k, R * k), R * k)
        self._horizon_mask = pygame.transform.smoothscale(big, (2 * R, 2 * R))
        self._horizon_key = R
        return self._horizon_mask

    def draw_attitude(self, surf, st: HudState, s: float) -> None:
        rect = self.rects["attitude"]
        draw_panel(surf, rect, s)
        tc = self.tc
        tel = st.tel
        y0 = self._title(surf, rect, "ATTITUDE  ·  MPU6050", s)
        roll = float(getattr(tel, "roll_est", 0.0)) if tel is not None else 0.0
        pitch = float(getattr(tel, "pitch_est", 0.0)) if tel is not None else 0.0
        R = int(40 * s)
        cx, cy = rect.x + int(18 * s) + R + int(22 * s), y0 + R + int(2 * s)
        ball = pygame.Surface((2 * R, 2 * R), pygame.SRCALPHA)
        sky, ground = (58, 120, 182, 255), (122, 84, 52, 255)
        ball.fill(ground)
        # horizon line: rotated by roll, shifted by pitch (nose up -> horizon moves down)
        ppd = R / 25.0                       # pixels per degree of pitch
        a = math.radians(roll)               # roll right -> horizon tilts left-up
        dx, dy = math.cos(a), -math.sin(a)   # horizon direction on screen
        nx, ny = dy, -dx                     # normal pointing "up" (towards the sky)
        if ny > 0:
            nx, ny = -nx, -ny
        off = pitch * ppd                    # nose up -> horizon moves down
        hx, hy = R - nx * off, R - ny * off
        L = 4 * R
        p0 = (hx - dx * L, hy - dy * L)
        p1 = (hx + dx * L, hy + dy * L)
        poly = [p0, p1, (p1[0] + nx * L, p1[1] + ny * L), (p0[0] + nx * L, p0[1] + ny * L)]
        pygame.draw.polygon(ball, sky, poly)
        pygame.draw.line(ball, (240, 240, 240), p0, p1, max(1, int(1.6 * s)))
        for pd in (-20, -10, 10, 20):
            o = (pd - pitch) * ppd
            qx, qy = R + nx * o, R + ny * o
            hw = R * (0.22 if abs(pd) == 10 else 0.36)
            pygame.draw.line(ball, (235, 240, 245), (qx - dx * hw, qy - dy * hw), (qx + dx * hw, qy + dy * hw), 1)
        ball.blit(self._horizon_mask_surface(R), (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(ball, (cx - R, cy - R))
        pygame.draw.circle(surf, (230, 236, 242), (cx, cy), R + 1, max(1, int(1.4 * s)))
        # roll scale ticks
        for d in (-45, -30, -20, -10, 0, 10, 20, 30, 45):
            aa = math.radians(d - 90)
            r0, r1 = R + 3 * s, R + (9 if d % 30 == 0 or d == 0 else 6) * s
            pygame.draw.line(surf, (200, 208, 216), (cx + math.cos(aa) * r0, cy + math.sin(aa) * r0),
                             (cx + math.cos(aa) * r1, cy + math.sin(aa) * r1), max(1, int(s)))
        ra = math.radians(-roll - 90)
        tip = (cx + math.cos(ra) * (R + 2 * s), cy + math.sin(ra) * (R + 2 * s))
        n2 = (-math.sin(ra), math.cos(ra))
        aa_polygon(surf, GOLD, [tip, (tip[0] - math.cos(ra) * 8 * s + n2[0] * 5 * s, tip[1] - math.sin(ra) * 8 * s + n2[1] * 5 * s),
                                (tip[0] - math.cos(ra) * 8 * s - n2[0] * 5 * s, tip[1] - math.sin(ra) * 8 * s - n2[1] * 5 * s)])
        # fixed robot symbol
        w = R * 0.55
        g = max(2, int(3 * s))
        pygame.draw.line(surf, GOLD, (cx - w, cy), (cx - w * 0.35, cy), g)
        pygame.draw.line(surf, GOLD, (cx + w * 0.35, cy), (cx + w, cy), g)
        blit_disc(surf, (cx, cy), 3.2 * s, GOLD)
        # numbers
        x = cx + R + int(30 * s)
        yy = y0 - int(2 * s)
        for lab, val in (("ROLL", roll), ("PITCH", pitch)):
            col = WHITE if abs(val) < 10 else AMBER if abs(val) < 25 else RED
            tc.blit(surf, lab, "label", 10.5 * s, MUTED, (x, yy), tracking=int(round(0.8 * s)))
            tc.blit(surf, f"{val:+.1f}°", "num", 21 * s, col, (x, yy + 13 * s))
            yy += int(42 * s)
        tc.blit(surf, "complementary filter", "body", 10 * s, DIM, (rect.right - int(14 * s), rect.bottom - int(20 * s)),
                "topright")

    def draw_ir(self, surf, st: HudState, s: float, dt: float) -> None:
        rect = self.rects["ir"]
        draw_panel(surf, rect, s)
        tc = self.tc
        tel = st.tel
        y0 = self._title(surf, rect, "IR SENSORS", s, right_text=f"FC-51 · range {st.ir_range_mm:.0f} mm")
        sides = (("L", bool(getattr(tel, "irL", False)), float(getattr(tel, "irL_dist_mm", -1.0))),
                 ("R", bool(getattr(tel, "irR", False)), float(getattr(tel, "irR_dist_mm", -1.0))))
        colw = (rect.w - int(28 * s)) // 2
        for i, (lab, det, dist) in enumerate(sides):
            self._ir_anim[i] += ((1.0 if det else 0.0) - self._ir_anim[i]) * min(1.0, dt * 14.0)
            k = self._ir_anim[i]
            x = rect.x + int(14 * s) + i * colw
            cy = y0 + int(26 * s)
            lx = x + int(20 * s)
            if k > 0.05:
                g = glow(26 * s, RED, int(170 * k))
                surf.blit(g, g.get_rect(center=(lx, cy)))
            col = lerp_col((30, 70, 48), RED, k)
            ring = lerp_col((70, 170, 110), (255, 170, 160), k)
            blit_disc(surf, (lx, cy), 13 * s, col, ring=ring, ring_w=2.2 * s)
            tc.blit(surf, lab, "title", 13 * s, WHITE, (lx, cy + 0.5 * s), "center")
            tx = lx + int(22 * s)
            tc.blit(surf, "OBSTACLE" if det else "clear", "label", 11 * s, RED if det else (120, 200, 150),
                    (tx, cy - 17 * s), tracking=int(round(0.6 * s)))
            rng = st.ir_range_mm
            if 0 <= dist <= rng:
                tc.blit(surf, f"{dist:.0f} mm", "num", 19 * s, WHITE, (tx, cy - 3 * s))
            else:
                tc.blit(surf, f"> {rng:.0f} mm", "num", 19 * s, DIM, (tx, cy - 3 * s))

    def draw_power(self, surf, st: HudState, s: float) -> None:
        rect = self.rects["power"]
        draw_panel(surf, rect, s)
        tc = self.tc
        tel = st.tel
        y0 = self._title(surf, rect, "POWER", s, right_text="3S LiPo · SZBK buck 6 V")
        x = rect.x + int(14 * s)
        W = rect.w - int(28 * s)
        vb = float(getattr(tel, "vbat", 0.0)) if tel is not None else 0.0
        soc = float(getattr(tel, "soc", 0.0)) if tel is not None else 0.0
        cur = float(getattr(tel, "servo_current_a", 0.0)) if tel is not None else 0.0
        lim = bool(getattr(tel, "buck_limited", False)) if tel is not None else False
        # battery
        tc.blit(surf, "BATTERY", "label", 10.5 * s, MUTED, (x, y0), tracking=int(round(0.8 * s)))
        tc.blit(surf, f"{vb:.2f} V", "num", 20 * s, WHITE, (x, y0 + 12 * s))
        socc = GREEN if soc > 0.35 else AMBER if soc > 0.15 else RED
        bx = x + int(104 * s)
        bw = W - int(104 * s)
        self._bar(surf, pygame.Rect(bx, y0 + int(20 * s), bw, int(12 * s)), soc, socc, s)
        tc.blit(surf, f"{soc * 100:.0f} %", "num", 12 * s, MUTED, (bx + bw, y0 + 3 * s), "topright")
        # servo rail
        y1 = y0 + int(46 * s)
        tc.blit(surf, "SERVO RAIL", "label", 10.5 * s, MUTED, (x, y1), tracking=int(round(0.8 * s)))
        if not st.servo_power:
            tc.blit(surf, "0.0 A", "num", 20 * s, RED, (x, y1 + 12 * s))
        else:
            tc.blit(surf, f"{cur:.1f} A", "num", 20 * s, AMBER if lim else WHITE, (x, y1 + 12 * s))
        frac = min(1.0, cur / 15.0)
        ccol = GREEN if cur < 9 else AMBER if cur < 13 else RED
        self._bar(surf, pygame.Rect(bx, y1 + int(20 * s), bw, int(12 * s)), frac, ccol, s, marker=1.0)
        if lim:
            chip(tc, surf, bx + bw - int(92 * s), y1 - int(3 * s), "CC LIMIT", s, fg=WHITE, bg=RED, px=10.5, h=17)
        else:
            tc.blit(surf, "limit 15 A", "body", 11 * s, DIM, (bx + bw, y1 + 2 * s), "topright")
        # buck temperature
        y2 = y1 + int(48 * s)
        status = st.buck_status
        bcol = BUCK_COLORS.get(status, MUTED)
        tc.blit(surf, "BUCK TEMP", "label", 10.5 * s, MUTED, (x, y2), tracking=int(round(0.8 * s)))
        tc.blit(surf, f"{st.buck_temp_c:.0f} °C", "num", 20 * s, bcol if status != "OK" else WHITE, (x, y2 + 12 * s))
        t = (st.buck_temp_c - 25.0) / (130.0 - 25.0)
        self._bar(surf, pygame.Rect(bx, y2 + int(20 * s), bw, int(12 * s)), t, bcol, s,
                  marker=(120.0 - 25.0) / (130.0 - 25.0), gradient=True)
        chip(tc, surf, bx + bw - int(tc.size_of(status, "label", 10.5 * s)[0] + 18 * s), y2 - int(3 * s), status, s,
             fg=(14, 22, 28) if status in ("OK", "WARM") else WHITE, bg=bcol, px=10.5, h=17)
        lab = st.buck_label or "closed shell"
        tl = f"{lab} · model estimate"
        if st.buck_timelapse > 1.01:
            tl += f" · ×{st.buck_timelapse:.0f} time-lapse"
        tc.blit(surf, tl, "body", 10.5 * s, DIM, (x, rect.bottom - int(20 * s)))

    def _bar(self, surf, r: pygame.Rect, frac: float, col, s: float, *, marker: Optional[float] = None,
             gradient: bool = False) -> None:
        rad = max(2, r.h // 2)
        pygame.draw.rect(surf, (12, 18, 24), r, border_radius=rad)
        f = max(0.0, min(1.0, float(frac)))
        if f > 0.005:
            fw = max(r.h, int(r.w * f))
            fr = pygame.Rect(r.x, r.y, fw, r.h)
            pygame.draw.rect(surf, col, fr, border_radius=rad)
            hl = pygame.Rect(r.x + rad // 2, r.y + 1, max(1, fw - rad), max(1, r.h // 3))
            pygame.draw.rect(surf, lerp_col(col, (255, 255, 255), 0.35), hl, border_radius=max(1, rad // 2))
        pygame.draw.rect(surf, (255, 255, 255, 40), r, 1, border_radius=rad)
        if marker is not None:
            mx = r.x + int(r.w * marker)
            pygame.draw.line(surf, (255, 255, 255), (mx, r.y - int(3 * s)), (mx, r.bottom + int(2 * s)), max(1, int(1.5 * s)))

    def draw_stats(self, surf, st: HudState, s: float) -> None:
        rect = self.rects["stats"]
        tc = self.tc
        tel = st.tel
        items = [
            ("SPEED", f"{(getattr(tel, 'speed', 0.0) if tel is not None else 0.0) * 1000:.0f}", "mm/s", WHITE),
            ("DISTANCE", f"{(getattr(tel, 'path_len', 0.0) if tel is not None else 0.0):.2f}", "m", WHITE),
            ("SIM TIME", fmt_time(st.sim_time), "", WHITE),
            ("RTF", f"{st.rtf:.2f}", "×", AMBER if st.behind or st.rtf < 0.93 else WHITE),
            ("FPS", f"{st.fps:.0f}", "", WHITE if st.fps >= 55 else AMBER if st.fps >= 30 else RED),
        ]
        # measure
        pad = int(16 * s)
        widths = []
        for lab, val, unit, col in items:
            vw = tc.size_of(val, "num", 22 * s)[0] + (tc.size_of(" " + unit, "body", 12 * s)[0] if unit else 0)
            lw = tc.size_of(lab, "label", 10.5 * s)[0] + 2 * s * len(lab) * 0.6
            widths.append(int(max(vw, lw)))
        total = sum(widths) + pad * (len(items) + 1)
        r = pygame.Rect(rect.x, rect.y, total, rect.h)
        draw_panel(surf, r, s)
        x = r.x + pad
        for (lab, val, unit, col), w in zip(items, widths):
            tc.blit(surf, lab, "label", 10.5 * s, MUTED, (x, r.y + 9 * s), tracking=int(round(0.8 * s)))
            vr = tc.blit(surf, val, "num", 22 * s, col, (x, r.y + 23 * s))
            if unit:
                tc.blit(surf, " " + unit, "body", 12 * s, MUTED, (vr.right, vr.bottom - 19 * s))
            x += w + pad
        # second line: camera + renderer + speed level
        line = f"{st.camera_label}   ·   {st.backend_label}   ·   speed level {st.speed_level}/5   ·   height {st.pot2}"
        tc.blit(surf, line, "body", 11 * s, (175, 186, 198), (r.x + 4 * s, r.y - 20 * s))

    def draw_watermark(self, surf, s: float) -> None:
        w, h = surf.get_size()
        tc = self.tc
        m = int(22 * s)
        txt = "SIMULATION  ·  digital twin"
        tw, th = tc.size_of(txt, "label", 13 * s)
        tw += int(len(txt) * 1.2 * s)
        rr = pygame.Rect(0, 0, tw + int(26 * s), int(28 * s))
        rr.bottomright = (w - m, h - m)
        surf.blit(rounded_surface(rr.w, rr.h, rr.h // 2, (14, 20, 26, 150), (212, 166, 74, 120), 1), rr.topleft)
        blit_disc(surf, (rr.x + 13 * s, rr.centery), 3.5 * s, GOLD)
        tc.blit(surf, txt, "label", 13 * s, (236, 226, 200), (rr.x + 22 * s, rr.centery + 0.5 * s), "midleft",
                tracking=int(round(1.2 * s)))

    def draw_rec(self, surf, st: HudState, s: float, t: float) -> None:
        if not st.recording:
            return
        w = surf.get_width()
        txt = f"REC  {fmt_time(st.rec_time)}"
        tw, _ = self.tc.size_of(txt, "num", 16 * s)
        r = pygame.Rect(0, 0, tw + int(44 * s), int(30 * s))
        r.midtop = (w // 2, int(14 * s))
        surf.blit(rounded_surface(r.w, r.h, r.h // 2, (20, 10, 12, 210), (232, 84, 76, 200), 1), r.topleft)
        if int(t * 2) % 2 == 0:
            blit_disc(surf, (r.x + 16 * s, r.centery), 6 * s, RED)
        self.tc.blit(surf, txt, "num", 16 * s, WHITE, (r.x + 30 * s, r.centery + 0.5 * s), "midleft")

    # ------------------------------------------------------------- main entry
    def draw(self, surf: pygame.Surface, st: HudState, dt: float, *, minimap=None, show_minimap: bool = True) -> None:
        w, h = surf.get_size()
        s = self.layout(w, h)
        self.draw_title(surf, st, s)
        self.draw_heading(surf, st, s)
        self.draw_attitude(surf, st, s)
        if show_minimap and minimap is not None:
            r = self.rects["minimap"]
            draw_panel(surf, r, s)
            self._title(surf, r, "MAP", s, right_text="north up")
            inner = pygame.Rect(r.x + int(10 * s), r.y + int(34 * s), r.w - int(20 * s), r.h - int(44 * s))
            minimap.draw(surf, inner, s, self.tc)
        else:
            # shift IR/power up when the minimap is hidden
            dy = self.rects["ir"].y - self.rects["minimap"].y
            self.rects["ir"].move_ip(0, -dy)
            self.rects["power"].move_ip(0, -dy)
        self.draw_ir(surf, st, s, dt)
        self.draw_power(surf, st, s)
        self.draw_stats(surf, st, s)


# =========================================================================== pages (SPEC_FINAL 3)
PAGES = ("DRIVE", "SENSORS", "SYSTEMS")
SIDE_BG = (11, 16, 22)
STATUS_COLORS = {"OK": GREEN, "WARM": AMBER, "HOT": ORANGE, "CRITICAL": RED, "FAILED": (255, 70, 70)}
LEVEL_COLORS = {"INFO": CYAN, "WARN": AMBER, "CRITICAL": RED, "FAILED": (255, 70, 70)}


def fit_text(tc: TextCache, text: str, role: str, px: float, maxw: float) -> str:
    """Truncate with an ellipsis so the text fits ``maxw`` pixels."""
    if maxw <= 0:
        return ""
    if tc.size_of(text, role, px)[0] <= maxw:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tc.size_of(text[:mid].rstrip() + "…", role, px)[0] <= maxw:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "…"


def side_layout(w: int, h: int, s: float) -> Dict[str, pygame.Rect]:
    """Rects of the side pages: ``panel`` (right), ``view`` (left 3D area)."""
    m = int(22 * s)
    tabs_h = int(36 * s)
    x0 = int(w * 0.385)
    top = m + tabs_h + int(12 * s)
    bottom = h - m - int(28 * s) - int(10 * s)          # above the watermark
    return {"panel": pygame.Rect(x0, top, w - m - x0, bottom - top), "view": pygame.Rect(0, 0, x0, h)}


def draw_page_tabs(tc: TextCache, surf, s: float, page: int, *, cx: Optional[int] = None,
                   hold: float = 0.0, sensors_ok: bool = True, systems_ok: bool = True) -> pygame.Rect:
    """Segmented control "DRIVE · SENSORS · SYSTEMS" + the [BACK] / Tab hint (top centre).

    ``hold`` in 0..1 draws the "hold to reset" progress card under the strip."""
    w, _ = surf.get_size()
    m = int(22 * s)
    H = int(36 * s)
    px = 12.5 * s
    trk = int(round(1.4 * s))
    segs = []
    for name in PAGES:
        tw = tc.render(name, "label", px, WHITE, tracking=trk).get_width()
        segs.append((name, int(tw + 34 * s)))
    hint = "[BACK] / Tab"
    hw = rich_text(tc, surf, 0, 0, hint, s, px=11.5, measure_only=True)
    W = sum(sw for _, sw in segs) + int(8 * s) + int(hw + 26 * s)
    r = pygame.Rect(0, m, W, H)
    r.centerx = w // 2 if cx is None else int(cx)
    surf.blit(rounded_surface(r.w, r.h, r.h // 2, (14, 20, 27, 226), (255, 255, 255, 34), 1), r.topleft)
    x = r.x + int(4 * s)
    for i, (name, sw) in enumerate(segs):
        seg = pygame.Rect(x, r.y + int(4 * s), sw, r.h - int(8 * s))
        on = i == page
        avail = (i == 0) or (i == 1 and sensors_ok) or (i == 2 and systems_ok)
        if on:
            surf.blit(rounded_surface(seg.w, seg.h, seg.h // 2, GOLD), seg.topleft)
        col = NAVY_DEEP if on else (WHITE if avail else DIM)
        tc.blit(surf, name, "label", px, col, (seg.centerx, seg.centery + 0.5 * s), "center", tracking=trk)
        x += sw
    hx = x + int(14 * s)
    rich_text(tc, surf, hx, r.centery - tc.fonts.get("label", 11.5 * s).get_height() / 2, hint, s, px=11.5,
              color=MUTED)
    if hold > 0.0:
        lab = "Keep holding to reset the robot"
        lw, _ = tc.size_of(lab, "label", 12 * s)
        card = pygame.Rect(0, 0, lw + int(44 * s), int(42 * s))
        card.midtop = (r.centerx, r.bottom + int(8 * s))
        surf.blit(rounded_surface(card.w, card.h, int(10 * s), (24, 14, 14, 232), (232, 84, 76, 160), 1), card.topleft)
        tc.blit(surf, lab, "label", 12 * s, (255, 205, 195), (card.centerx, card.y + 7 * s), "midtop")
        bar = pygame.Rect(card.x + int(16 * s), card.bottom - int(12 * s), card.w - int(32 * s), max(3, int(4 * s)))
        pygame.draw.rect(surf, (70, 40, 40), bar, border_radius=bar.h // 2)
        f = bar.copy()
        f.w = max(bar.h, int(bar.w * min(1.0, hold)))
        pygame.draw.rect(surf, RED, f, border_radius=bar.h // 2)
    return r


def draw_offer_card(tc: TextCache, surf, rect: pygame.Rect, s: float, *, kicker: str, title: str,
                    lines: Sequence[str], button: str, hint: str, icon: str = "gear") -> pygame.Rect:
    """Centred call-to-action card inside ``rect``. Returns the button rect (for clicks)."""
    W = int(min(rect.w - 40 * s, 620 * s))
    font = tc.fonts.get("body", 15 * s)
    wrapped: List[str] = []
    for ln in lines:
        cur = ""
        for wd in ln.split():
            t = (cur + " " + wd).strip()
            if font.size(t)[0] > W - 64 * s and cur:
                wrapped.append(cur)
                cur = wd
            else:
                cur = t
        wrapped.append(cur)
    H = int(266 * s + len(wrapped) * 23 * s)
    r = pygame.Rect(0, 0, W, H)
    r.center = rect.center
    draw_panel(surf, r, s, fill=(20, 28, 37, 255), border=(212, 166, 74, 90), radius=16)
    cx = r.centerx
    iy = r.y + int(52 * s)
    blit_disc(surf, (cx, iy), 30 * s, (30, 40, 52), ring=GOLD, ring_w=2.2 * s)
    if icon == "gear":
        for k in range(8):
            a = k * math.pi / 4
            p0 = (cx + math.cos(a) * 10 * s, iy + math.sin(a) * 10 * s)
            p1 = (cx + math.cos(a) * 17 * s, iy + math.sin(a) * 17 * s)
            thick_aaline(surf, GOLD_SOFT, p0, p1, 4.5 * s)
        blit_disc(surf, (cx, iy), 11 * s, GOLD_SOFT)
        blit_disc(surf, (cx, iy), 5 * s, (30, 40, 52))
    else:                       # sensors glyph (radar)
        for rr in (17, 11):
            pygame.draw.circle(surf, GOLD_SOFT, (cx, iy), int(rr * s), max(1, int(2 * s)))
        blit_disc(surf, (cx, iy), 4.5 * s, GOLD_SOFT)
        thick_aaline(surf, GOLD_SOFT, (cx, iy), (cx + 15 * s, iy - 13 * s), 2.4 * s)
    y = iy + int(44 * s)
    tc.blit(surf, kicker, "label", 11.5 * s, GOLD_SOFT, (cx, y), "midtop", tracking=int(round(1.4 * s)))
    tc.blit(surf, title, "black", 24 * s, WHITE, (cx, y + 18 * s), "midtop")
    y += int(62 * s)
    for ln in wrapped:
        tc.blit(surf, ln, "body", 15 * s, MUTED, (cx, y), "midtop")
        y += int(23 * s)
    bw = tc.size_of(button, "label", 15 * s)[0] + int(56 * s)
    br = pygame.Rect(0, 0, bw, int(42 * s))
    br.midtop = (cx, y + int(14 * s))
    surf.blit(rounded_surface(br.w, br.h, br.h // 2, GOLD), br.topleft)
    tc.blit(surf, button, "label", 15 * s, NAVY_DEEP, br.center, "center")
    hw = rich_text(tc, surf, 0, 0, hint, s, px=12, measure_only=True)
    rich_text(tc, surf, cx - hw / 2, br.bottom + 11 * s, hint, s, px=12, color=DIM)
    return br


# ------------------------------------------------------------------------- systems page
class SystemsPanel:
    """The Systems page: a ``RobotSystems.snapshot()`` drawn as four cards.

    ::

        panel = SystemsPanel(tc)
        panel.draw(surface, rect, snapshot, s, info=dict(timelapse=1.0, enclosure="closed shell"))

    Power tree (battery -> regulators -> rails -> loads with V/I/W, efficiency, losses),
    the per-joint actuator table (torque % with saturation highlight, current, winding
    temperature, latency), the thermal list (component temperatures against their limits,
    shell air included) and the events log. All values are model estimates."""

    def __init__(self, tc: TextCache):
        self.tc = tc

    # ---------------------------------------------------------------- helpers
    def _card(self, surf, r: pygame.Rect, s: float, title: str, right: str = "") -> int:
        pygame.draw.rect(surf, (18, 26, 35), r, border_radius=int(9 * s))
        pygame.draw.rect(surf, (40, 54, 68), r, 1, border_radius=int(9 * s))
        tc = self.tc
        pygame.draw.rect(surf, GOLD, (r.x + int(12 * s), r.y + int(13 * s), max(2, int(3 * s)), int(14 * s)))
        tr = tc.blit(surf, title, "label", 12.5 * s, GOLD_SOFT, (r.x + int(22 * s), r.y + int(11 * s)),
                     tracking=int(round(1.3 * s)))
        if right:
            right = fit_text(tc, right, "body", 11.5 * s, r.right - tr.right - 34 * s)
            tc.blit(surf, right, "body", 11.5 * s, DIM, (r.right - int(14 * s), r.y + int(13 * s)), "topright")
        return r.y + int(40 * s)

    def _status_chip(self, surf, xr, y, status: str, s: float) -> pygame.Rect:
        col = STATUS_COLORS.get(status, MUTED)
        trk = int(round(0.3 * s))
        tw = self.tc.render(status, "label", 9.5 * s, WHITE, tracking=trk).get_width()
        W = int(tw + 2 * 7 * s)
        return chip(self.tc, surf, int(xr - W), int(y), status, s, fg=(14, 22, 28) if status in ("OK", "WARM") else WHITE,
                    bg=col, px=9.5, h=16, pad_x=7, tracking=0.3)

    # ---------------------------------------------------------------- entry
    def draw(self, surf, rect: pygame.Rect, snap: Optional[dict], s: float, *, info: Optional[dict] = None) -> None:
        tc = self.tc
        info = info or {}
        pygame.draw.rect(surf, SIDE_BG, rect)
        hh = int(56 * s)
        hr = pygame.Rect(rect.x, rect.y, rect.w, hh)
        pygame.draw.rect(surf, (18, 26, 35), hr)
        pygame.draw.line(surf, GOLD, (hr.x, hr.bottom - 1), (hr.right, hr.bottom - 1), max(1, int(2 * s)))
        pygame.draw.rect(surf, GOLD, (hr.x + int(14 * s), hr.y + int(13 * s), max(3, int(4 * s)), hh - int(26 * s)))
        tc.blit(surf, "ROBOT SYSTEMS", "black", 19 * s, GOLD_SOFT, (hr.x + int(28 * s), hr.y + int(7 * s)),
                tracking=int(round(1.6 * s)))
        sub = "Actuators · power · thermal  ·  typical datasheet values, model estimates"
        tc.blit(surf, sub, "body", 11.5 * s, MUTED, (hr.x + int(28 * s), hr.y + int(33 * s)))
        xr = hr.right - int(14 * s)
        trk = int(round(0.6 * s))
        w1 = int(tc.render("MODEL ESTIMATE", "label", 10 * s, WHITE, tracking=trk).get_width() + 18 * s)
        r1 = chip(tc, surf, xr - w1, hr.y + int(9 * s), "MODEL ESTIMATE", s, fg=(255, 205, 180), bg=(52, 32, 28),
                  outline=(232, 130, 100), px=10, h=19)
        w2 = int(tc.render("SIM", "label", 10 * s, WHITE, tracking=trk).get_width() + 18 * s)
        chip(tc, surf, r1.x - w2 - int(6 * s), hr.y + int(9 * s), "SIM", s, fg=NAVY_DEEP, bg=GOLD, px=10, h=19)
        if snap:
            act = snap.get("actuator", {}) or {}
            batt = ((snap.get("power") or {}).get("battery") or {}).get("name", "")
            tl = float(snap.get("time_scale_thermal", 1.0) or 1.0) * float(info.get("timelapse", 1.0) or 1.0)
            bits = [str(act.get("id", "")).upper() or "servo", batt.replace(" mAh", ""), info.get("enclosure", "")]
            if tl > 1.01:
                bits.append(f"thermal ×{tl:.0f} (accelerated)")
            line = "  ·  ".join(b for b in bits if b)
            line = fit_text(tc, line, "body", 11.5 * s, hr.w * 0.48)
            tc.blit(surf, line, "body", 11.5 * s, TEXT, (xr, hr.y + int(34 * s)), "topright")
        if not snap:
            return
        pad = int(12 * s)
        body = pygame.Rect(rect.x + pad, hr.bottom + pad, rect.w - 2 * pad, rect.bottom - hr.bottom - 2 * pad)
        gap = int(12 * s)
        lw = int(body.w * 0.585)
        rw = body.w - lw - gap
        top_h = int(min(body.h * 0.42, 380 * s))
        r_power = pygame.Rect(body.x, body.y, lw, top_h)
        r_act = pygame.Rect(body.x, r_power.bottom + gap, lw, body.bottom - r_power.bottom - gap)
        nrows = len([n for n in (snap.get("thermal") or []) if not str(n.get("group", "")).startswith("servo")]) + 2
        th = int(min(body.h * 0.62, 40 * s + nrows * 27 * s + 14 * s))
        r_therm = pygame.Rect(body.x + lw + gap, body.y, rw, th)
        r_ev = pygame.Rect(r_therm.x, r_therm.bottom + gap, rw, body.bottom - r_therm.bottom - gap)
        self._info = info
        for fn, r in ((self._power, r_power), (self._actuators, r_act), (self._thermal, r_therm), (self._events, r_ev)):
            try:
                fn(surf, r, snap, s)
            except Exception as e:  # one broken card never takes the page down
                tc.blit(surf, fit_text(tc, f"{type(e).__name__}: {e}", "body", 11 * s, r.w - 20 * s), "body",
                        11 * s, RED, (r.x + 12 * s, r.bottom - 22 * s))

    # ---------------------------------------------------------------- power tree
    def _node(self, surf, r: pygame.Rect, s: float, title: str, big: str, sub: str, *, col=(30, 41, 53),
              edge=(62, 78, 96), badge: Optional[Tuple[str, tuple]] = None, small: str = "") -> None:
        tc = self.tc
        pygame.draw.rect(surf, col, r, border_radius=int(8 * s))
        pygame.draw.rect(surf, edge, r, max(1, int(1.2 * s)), border_radius=int(8 * s))
        x = r.x + int(10 * s)
        inner = r.w - int(20 * s)
        tc.blit(surf, fit_text(tc, title.upper(), "label", 9.5 * s, inner - (44 * s if badge else 0)), "label", 9.5 * s,
                MUTED, (x, r.y + int(7 * s)), tracking=int(round(0.5 * s)))
        tc.blit(surf, fit_text(tc, big, "num", 17 * s, inner), "num", 17 * s, WHITE, (x, r.y + int(21 * s)))
        if r.h > 62 * s:
            tc.blit(surf, fit_text(tc, sub, "body", 11 * s, inner), "body", 11 * s, TEXT, (x, r.y + int(45 * s)))
        if small and r.h > 80 * s:
            tc.blit(surf, fit_text(tc, small, "body", 10.5 * s, inner), "body", 10.5 * s, DIM, (x, r.y + int(62 * s)))
        if badge:
            txt, bc = badge
            tw = tc.render(txt, "label", 9 * s, WHITE, tracking=int(round(0.3 * s))).get_width()
            chip(tc, surf, int(r.right - tw - 18 * s), int(r.y + 6 * s), txt, s, fg=WHITE, bg=bc, px=9, h=15, pad_x=6,
                 tracking=0.3)

    def _wire(self, surf, a, b, s: float, power_w: float, col=GOLD) -> None:
        """Orthogonal connector a -> b (elbow in the middle), thickness by power."""
        w = max(1.6, min(6.0, 1.4 + power_w / 14.0)) * s
        mx = (a[0] + b[0]) / 2
        dim = lerp_col(col, (18, 26, 35), 0.3)
        for p0, p1 in (((a[0], a[1]), (mx, a[1])), ((mx, a[1]), (mx, b[1])), ((mx, b[1]), (b[0] - 6 * s, b[1]))):
            if abs(p0[0] - p1[0]) + abs(p0[1] - p1[1]) > 0.5:
                thick_aaline(surf, dim, p0, p1, w)
        if abs(a[1] - b[1]) > 1:
            blit_disc(surf, (mx, a[1]), w * 0.5, dim)
            blit_disc(surf, (mx, b[1]), w * 0.5, dim)
        tri = [(b[0], b[1]), (b[0] - 8 * s, b[1] - 5 * s), (b[0] - 8 * s, b[1] + 5 * s)]
        aa_polygon(surf, col, tri)

    def _power(self, surf, r: pygame.Rect, snap: dict, s: float) -> None:
        tc = self.tc
        pw = snap.get("power") or {}
        bt = pw.get("battery") or {}
        regs = list(pw.get("regulators") or [])
        lr = pw.get("logic_regulator") or {}
        rails = {rl.get("name"): rl for rl in (pw.get("rails") or [])}
        loads = pw.get("loads") or {}
        losses = pw.get("losses") or {}
        led = pw.get("energy_wh") or {}
        tot = snap.get("actuator_totals") or {}
        act = snap.get("actuator") or {}
        joints = snap.get("joints") or []
        y0 = self._card(surf, r, s, "POWER TREE", "battery → regulators → rails → loads")
        foot_h = int(38 * s)
        area = pygame.Rect(r.x + int(12 * s), y0, r.w - int(24 * s), r.bottom - y0 - foot_h)
        rows = len(regs) + 1
        gapx = int(24 * s)
        cw = int((area.w - 3 * gapx) / 4)
        rg = int(10 * s)
        nh = int(min(92 * s, (area.h - (rows - 1) * rg) / rows))
        xs = [area.x + k * (cw + gapx) for k in range(4)]
        tot_h = rows * nh + (rows - 1) * rg
        top = area.y + max(0, (area.h - tot_h) // 2)
        ys = [top + k * (nh + rg) for k in range(rows)]
        bh = min(tot_h, max(nh, int(118 * s)))
        brc = pygame.Rect(xs[0], top + (tot_h - bh) // 2, cw, bh)
        soc = float(bt.get("soc", 0.0) or 0.0)
        bat_out = (brc.right, brc.centery)
        for k, rg_d in enumerate(regs + [None]):
            y = ys[k]
            if rg_d is not None:
                failed = bool(rg_d.get("failed"))
                lim = bool(rg_d.get("limited"))
                badge = ("FAILED", RED) if failed else (("LIMIT", AMBER) if lim else None)
                rr = pygame.Rect(xs[1], y, cw, nh)
                rail = rails.get(rg_d.get("rail")) or {}
                nj = len(rail.get("joints") or [])
                rl = pygame.Rect(xs[2], y, cw, nh)
                ld = pygame.Rect(xs[3], y, cw, nh)
                wc = RED if failed else GOLD
                pw_in = float(rg_d.get("pout_w", 0)) + float(rg_d.get("loss_w", 0))
                self._wire(surf, bat_out, (rr.x - 2, rr.centery), s, pw_in, wc)
                self._wire(surf, (rr.right, rr.centery), (rl.x - 2, rl.centery), s, float(rg_d.get("pout_w", 0)), wc)
                self._wire(surf, (rl.right, rl.centery), (ld.x - 2, ld.centery), s, float(rail.get("p", 0)), wc)
                t = rg_d.get("temp_c")
                small = f"loss {rg_d.get('loss_w', 0):.1f} W" + (f" · {t:.0f} °C" if t is not None else "")
                self._node(surf, rr, s, str(rg_d.get("name", "regulator")).replace(" buck", ""),
                           f"{rg_d.get('vout', 0):.2f} V · {rg_d.get('iout', 0):.1f} A",
                           f"η {float(rg_d.get('eff', 0) or 0) * 100:.1f} % · in {rg_d.get('iin', 0):.1f} A",
                           edge=RED if failed else ((200, 150, 60) if lim else (62, 78, 96)), badge=badge, small=small)
                vs = rail.get("v_servo")
                self._node(surf, rl, s, f"{rg_d.get('rail', 'servo')} rail", f"{rail.get('p', 0):.1f} W",
                           (f"{vs:.2f} V at the servos" if vs is not None else f"{rail.get('v', 0):.2f} V"),
                           small=f"{rail.get('i', 0):.1f} A · {nj} joints")
                share = nj / max(1, len(joints)) if joints else 1.0
                self._node(surf, ld, s, f"{nj} × {str(act.get('id', 'servo')).upper()}",
                           f"{float(loads.get('servos_w', 0)) * share:.1f} W",
                           f"peak torque {float(tot.get('max_torque_pct', 0)):.0f} %",
                           small=f"{int(tot.get('saturated', 0))} saturated · {float(tot.get('latency_ms', 0)):.0f} ms lag",
                           col=(26, 34, 44))
            else:
                rr = pygame.Rect(xs[1], y, cw, nh)
                rail = rails.get("logic") or {}
                rl = pygame.Rect(xs[2], y, cw, nh)
                ld = pygame.Rect(xs[3], y, cw, nh)
                pin = float(lr.get("vout", 0)) * float(lr.get("iout", 0)) + float(lr.get("loss_w", 0))
                self._wire(surf, bat_out, (rr.x - 2, rr.centery), s, pin, CYAN)
                self._wire(surf, (rr.right, rr.centery), (rl.x - 2, rl.centery), s, pin, CYAN)
                self._wire(surf, (rl.right, rl.centery), (ld.x - 2, ld.centery), s, pin, CYAN)
                self._node(surf, rr, s, str(lr.get("name", "logic regulator")).replace(" logic buck", ""),
                           f"{lr.get('vout', 0):.1f} V · {lr.get('iout', 0):.2f} A",
                           f"η {float(lr.get('eff', 0) or 0) * 100:.1f} %", small=f"loss {lr.get('loss_w', 0):.2f} W")
                self._node(surf, rl, s, "logic rail", f"{float(rail.get('p', loads.get('logic_w', 0))):.1f} W",
                           f"{rail.get('v', 0):.1f} V · {rail.get('i', 0):.2f} A")
                self._node(surf, ld, s, "logic loads", f"{float(loads.get('logic_w', 0)):.1f} W",
                           "MCU · radio · IMU · IR", col=(26, 34, 44))
        self._node(surf, brc, s, str(bt.get("name", "Battery")).replace(" mAh", ""), f"{bt.get('v', 0):.2f} V",
                   f"{bt.get('i', 0):.1f} A · {bt.get('p', 0):.0f} W", col=(36, 40, 30), edge=(160, 132, 66),
                   small=f"{bt.get('temp_c', 0):.0f} °C · {bt.get('r_mohm', 0):.0f} mΩ")
        if bh >= 100 * s:
            bar = pygame.Rect(brc.x + int(10 * s), brc.bottom - int(16 * s), brc.w - int(20 * s), max(3, int(6 * s)))
            pygame.draw.rect(surf, (14, 18, 24), bar, border_radius=bar.h // 2)
            fb = bar.copy()
            fb.w = max(bar.h, int(bar.w * max(0.0, min(1.0, soc))))
            pygame.draw.rect(surf, GREEN if soc > 0.35 else AMBER if soc > 0.15 else RED, fb, border_radius=bar.h // 2)
            tc.blit(surf, f"{soc * 100:.0f} %", "num", 10 * s, MUTED, (bar.right, bar.y - 2 * s), "bottomright")
        # losses footer
        fy = r.bottom - foot_h + int(8 * s)
        pygame.draw.line(surf, (40, 54, 68), (r.x + 12 * s, fy - 4 * s), (r.right - 12 * s, fy - 4 * s), 1)
        tot_loss = sum(float(v or 0) for v in losses.values())
        parts = [f"pack {float(losses.get('battery_w', 0)):.2f}", f"wiring {float(losses.get('wiring_w', 0)):.2f}",
                 f"regulators {float(losses.get('regulators_w', 0)):.2f}",
                 f"logic {float(losses.get('logic_reg_w', 0)):.2f}",
                 f"distribution {float(losses.get('distribution_w', 0)):.2f} W"]
        x = r.x + int(14 * s)
        lab = tc.blit(surf, f"LOSSES {tot_loss:.1f} W", "label", 10.5 * s, AMBER, (x, fy + 4 * s),
                      tracking=int(round(0.8 * s)))
        rest = "  ·  ".join(parts)
        err = led.get("rel_error")
        if err is not None:
            rest += f"   ·   energy ledger closes to {abs(float(err)) * 100:.1f} %"
        tc.blit(surf, fit_text(tc, rest, "body", 11 * s, r.right - lab.right - 30 * s), "body", 11 * s, MUTED,
                (lab.right + int(12 * s), fy + 4 * s))

    # ---------------------------------------------------------------- actuators
    def _actuators(self, surf, r: pygame.Rect, snap: dict, s: float) -> None:
        tc = self.tc
        act = snap.get("actuator") or {}
        tot = snap.get("actuator_totals") or {}
        joints = list(snap.get("joints") or [])
        y0 = self._card(surf, r, s, "ACTUATORS",
                        f"{act.get('name', '')} · {float(act.get('supply_v', 0)):.1f} V · stall "
                        f"{float(act.get('stall_torque_kgcm', 0)):.1f} kg·cm")
        x = r.x + int(16 * s)
        items = (("CURRENT", f"{float(tot.get('current_a', 0)):.1f} A"), ("POWER", f"{float(tot.get('power_w', 0)):.0f} W"),
                 ("PEAK TORQUE", f"{float(tot.get('max_torque_pct', 0)):.0f} %"),
                 ("SATURATED", f"{int(tot.get('saturated', 0))} / {len(joints)}"),
                 ("LATENCY", f"{float(tot.get('latency_ms', 0)):.0f} ms"))
        cw = (r.w - int(32 * s)) / len(items)
        for i, (lab, val) in enumerate(items):
            xx = x + i * cw
            tc.blit(surf, lab, "label", 9.5 * s, MUTED, (xx, y0 - 2 * s), tracking=int(round(0.6 * s)))
            col = WHITE
            if lab == "SATURATED" and int(tot.get("saturated", 0)):
                col = RED
            if lab == "PEAK TORQUE":
                v = float(tot.get("max_torque_pct", 0))
                col = GREEN if v < 60 else AMBER if v < 85 else RED
            tc.blit(surf, val, "num", 18 * s, col, (xx, y0 + 10 * s))
        y = y0 + int(42 * s)
        if not joints:
            tc.blit(surf, "no joints", "body", 12 * s, MUTED, (x, y))
            return
        avail = r.bottom - y - int(10 * s)
        two = avail / (len(joints) + 1) < 17 * s and r.w > 560 * s
        cols = 2 if two else 1
        per = int(math.ceil(len(joints) / cols))
        rh = max(12.0 * s, min(23.0 * s, avail / (per + 1)))
        fpx = min(12.0, rh / s * 0.56) * s
        colw = (r.w - int(32 * s) - (cols - 1) * int(18 * s)) / cols
        fx = {"joint": 0.0, "bar": 0.16, "pct": 0.50, "cur": 0.61, "temp": 0.75, "lat": 0.88}
        info = getattr(self, "_info", None) or {}
        # every joint off while the rail is up = the robot is simply disarmed (grey, not a fault)
        idle = not any(bool(j.get("enabled", True)) for j in joints) and not info.get("rail_lost", False)
        for c in range(cols):
            cx0 = x + c * (colw + 18 * s)
            hx = (lambda k, cx0=cx0: cx0 + fx[k] * colw)
            for k, lab in (("joint", "JOINT"), ("bar", "TORQUE / AVAILABLE"), ("cur", "CURRENT"), ("temp", "WINDING"),
                           ("lat", "LATENCY")):
                tc.blit(surf, lab, "label", 9 * s, DIM, (hx(k), y), tracking=int(round(0.5 * s)))
            pygame.draw.line(surf, (40, 54, 68), (cx0 - 4 * s, y + 16 * s), (cx0 + colw + 4 * s, y + 16 * s), 1)
            yy = y + max(rh, 20 * s)
            for i, j in enumerate(joints[c * per:(c + 1) * per]):
                en = bool(j.get("enabled", True))
                sat = bool(j.get("saturated", False))
                pct = float(j.get("torque_pct_available", 0.0) or 0.0)
                tmp = float(j.get("temp_c", 0.0) or 0.0)
                row = pygame.Rect(int(cx0 - 6 * s), int(yy), int(colw + 12 * s), int(rh - 2 * s))
                fault = (sat or not en) and not idle
                if fault:
                    pygame.draw.rect(surf, (74, 30, 30), row, border_radius=int(4 * s))
                elif i % 2 == 0:
                    pygame.draw.rect(surf, (23, 32, 42), row, border_radius=int(4 * s))
                cy = row.centery
                name = str(j.get("name", f"J{i}"))
                tc.blit(surf, name, "label", fpx, WHITE if en else DIM, (hx("joint"), cy), "midleft")
                bar = pygame.Rect(int(hx("bar")), int(cy - 3.5 * s), int((fx["pct"] - fx["bar"] - 0.025) * colw),
                                  max(4, int(7 * s)))
                pygame.draw.rect(surf, (12, 18, 24), bar, border_radius=bar.h // 2)
                bc = GREEN if pct < 60 else AMBER if pct < 85 else RED
                if pct > 0.3:
                    fb = bar.copy()
                    fb.w = max(bar.h, int(bar.w * min(1.0, pct / 100.0)))
                    pygame.draw.rect(surf, bc if en else DIM, fb, border_radius=bar.h // 2)
                tc.blit(surf, f"{pct:.0f} %", "num", fpx, bc if pct >= 60 else TEXT, (hx("pct"), cy), "midleft")
                tc.blit(surf, f"{float(j.get('current_a', 0)):.2f} A", "num", fpx, TEXT, (hx("cur"), cy), "midleft")
                tcol = WHITE if tmp < 70 else AMBER if tmp < 95 else RED
                tc.blit(surf, f"{tmp:.0f} °C", "num", fpx, tcol, (hx("temp"), cy), "midleft")
                if not en and idle:
                    lt, lc, role = "OFF", DIM, "label"
                elif not en:
                    lt, lc, role = "LIMP", RED, "label"
                elif sat:
                    lt, lc, role = "SAT", RED, "label"
                else:
                    lt, lc, role = f"{float(j.get('latency_ms', 0)):.0f} ms", MUTED, "num"
                tc.blit(surf, lt, role, fpx, lc, (hx("lat"), cy), "midleft")
                yy += rh

    # ---------------------------------------------------------------- thermal
    def _thermal(self, surf, r: pygame.Rect, snap: dict, s: float) -> None:
        tc = self.tc
        nodes = list(snap.get("thermal") or [])
        amb = float(snap.get("ambient_c", 25.0) or 25.0)
        y0 = self._card(surf, r, s, "THERMAL", f"ambient {amb:.0f} °C · temperature / limit")
        comps = [n for n in nodes if not str(n.get("group", "")).startswith("servo")]
        wind = [n for n in nodes if str(n.get("group", "")) == "servo winding"]
        case = [n for n in nodes if str(n.get("group", "")) == "servo case"]
        comps.sort(key=lambda n: (0 if n.get("group") == "shell" else 1, -float(n.get("temp_c", 0))))
        rows = [(str(n.get("name", "")), n) for n in comps]
        if wind:
            h = max(wind, key=lambda n: float(n.get("temp_c", 0)))
            rows.append((f"Hottest winding · {str(h.get('name', '')).replace(' winding', '')}", h))
        if case:
            h = max(case, key=lambda n: float(n.get("temp_c", 0)))
            rows.append((f"Hottest case · {str(h.get('name', '')).replace(' case', '')}", h))
        x = r.x + int(16 * s)
        avail = r.bottom - y0 - int(8 * s)
        rh = max(16.0 * s, min(28.0 * s, avail / max(1, len(rows))))
        rows = rows[: max(1, int(avail / rh + 1e-3))]
        fpx = min(12.5, rh / s * 0.5) * s
        inner = r.w - int(32 * s)
        nw = inner * 0.40
        bx = x + nw + 4 * s
        bw = inner * 0.27
        y = y0
        for name, n in rows:
            t = float(n.get("temp_c", 0.0) or 0.0)
            lim = float(n.get("limit_c", 100.0) or 100.0)
            st = str(n.get("status", "OK"))
            col = STATUS_COLORS.get(st, MUTED)
            cy = y + rh / 2
            shell = n.get("group") == "shell"
            tc.blit(surf, fit_text(tc, name, "label", fpx, nw), "label", fpx, GOLD_SOFT if shell else TEXT, (x, cy),
                    "midleft")
            bar = pygame.Rect(int(bx), int(cy - 3.5 * s), int(bw), max(4, int(7 * s)))
            pygame.draw.rect(surf, (12, 18, 24), bar, border_radius=bar.h // 2)
            lo = min(amb, t)
            f = max(0.0, min(1.0, (t - lo) / max(1.0, lim - lo)))
            if f > 0.01:
                fb = bar.copy()
                fb.w = max(bar.h, int(bar.w * f))
                pygame.draw.rect(surf, col, fb, border_radius=bar.h // 2)
            pygame.draw.line(surf, (230, 236, 242), (bar.right, bar.y - 2 * s), (bar.right, bar.bottom + 1 * s),
                             max(1, int(s)))
            vr = tc.blit(surf, f"{t:.0f}", "num", fpx * 1.12, WHITE if st == "OK" else col, (bar.right + 10 * s, cy),
                         "midleft")
            tc.blit(surf, f"/ {lim:.0f} °C", "body", fpx * 0.85, DIM, (vr.right + 3 * s, cy + 1 * s), "midleft")
            self._status_chip(surf, r.right - 14 * s, cy - 8 * s, st, s)
            y += rh

    # ---------------------------------------------------------------- events
    def _events(self, surf, r: pygame.Rect, snap: dict, s: float) -> None:
        tc = self.tc
        ev = list(snap.get("events") or [])
        y0 = self._card(surf, r, s, "EVENTS", f"{len(ev)} logged · newest first" if ev else "")
        x = r.x + int(16 * s)
        if not ev:
            blit_disc(surf, (x + 6 * s, y0 + 9 * s), 5 * s, GREEN)
            tc.blit(surf, "All systems nominal · no events yet", "label", 12.5 * s, TEXT, (x + 18 * s, y0))
            return
        rh = int(22 * s)
        n = max(1, (r.bottom - y0 - int(4 * s)) // rh)
        trk = int(round(0.3 * s))
        cwid = max(tc.render(k, "label", 8.5 * s, WHITE, tracking=trk).get_width() for k in LEVEL_COLORS) + int(10 * s)
        for e in list(reversed(ev))[:n]:
            try:
                t, lvl, msg = float(e[0]), str(e[1]), str(e[2])
            except Exception:
                continue
            col = LEVEL_COLORS.get(lvl, MUTED)
            tc.blit(surf, f"{t:.1f} s", "num", 11 * s, DIM, (x + 50 * s, y0), "topright")
            lw = tc.render(lvl, "label", 8.5 * s, WHITE, tracking=trk).get_width() + int(10 * s)
            chip(tc, surf, int(x + 58 * s + (cwid - lw) / 2), int(y0 + 0.5 * s), lvl, s,
                 fg=NAVY_DEEP if lvl in ("WARN", "INFO") else WHITE, bg=col, px=8.5, h=15, pad_x=5, tracking=0.3)
            mx = x + 58 * s + cwid + 8 * s
            tc.blit(surf, fit_text(tc, msg, "body", 11.5 * s, r.right - mx - 14 * s), "body", 11.5 * s, TEXT,
                    (mx, y0 - 1 * s))
            y0 += rh
