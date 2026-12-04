"""TwinForge look: colours, fonts and procedural UI drawing helpers (pygame).

Palette: the TwinForge brand navy ``#232F3A`` + gold ``#D4A64A`` (see
:mod:`hexapod_twin.branding`) with a neutral slate scale. Fonts: Atkinson Hyperlegible Next (OFL, ``assets/fonts``), falling back
to Segoe UI and then pygame's default font.

Everything is drawn procedurally (no copyrighted art): rounded panels with soft
shadows, buttons with a focus glow, controller glyphs (A green, B red, X blue,
Y yellow), key caps, arrows, a gamepad icon, the TwinForge logo mark (drawn by
:mod:`hexapod_twin.app.logo`) and the TWINFORGE wordmark.

Anti-aliasing: shapes with rounded corners are rendered 3x super-sampled and
smooth-scaled down, then cached, so they stay crisp at 2560x1600 and cheap
per frame. Text renders are cached too (LRU).

Sizes are given in *reference pixels* for a 1080 p layout; multiply by
``ui_scale(w, h)`` (``min(w/1920, h/1080)``) for the actual window.
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pygame

Color = Tuple[int, ...]

# ---------------------------------------------------------------------------- palette
NAVY = (35, 47, 58)            # #232F3A
NAVY_DEEP = (19, 26, 34)
NAVY_MID = (44, 59, 73)
NAVY_HI = (60, 79, 97)
NAVY_LINE = (78, 98, 118)
GOLD = (212, 166, 74)          # #D4A64A
GOLD_HI = (240, 202, 120)
GOLD_DARK = (150, 112, 42)
GOLD_GLOW = (255, 214, 130)
TEXT = (240, 243, 246)
TEXT_DIM = (184, 196, 208)
TEXT_MUTED = (130, 146, 162)
TEXT_DARK = (24, 30, 38)
OK = (98, 202, 126)
WARN = (242, 184, 64)
ERR = (236, 96, 84)
INFO = (96, 168, 236)
# controller face buttons (generic colours, drawn procedurally)
PAD_COLORS = {"A": (92, 184, 76), "B": (224, 72, 62), "X": (64, 132, 226), "Y": (238, 192, 44)}

REF_W, REF_H = 1920, 1080


def ui_scale(w: int, h: int) -> float:
    """Scale factor of the 1080 p reference layout for a w x h window."""
    return max(0.5, min(w / REF_W, h / REF_H))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c1: Sequence[int], c2: Sequence[int], t: float) -> Color:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


def with_alpha(c: Sequence[int], a: int) -> Color:
    return (int(c[0]), int(c[1]), int(c[2]), int(max(0, min(255, a))))


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def approach(cur: float, target: float, rate: float, dt: float) -> float:
    """Frame-rate independent exponential smoothing (rate in 1/s)."""
    return target + (cur - target) * math.exp(-rate * max(0.0, dt))


# ---------------------------------------------------------------------------- fonts
def fonts_dir() -> Path:
    try:
        from .. import paths
        return paths.asset_path("fonts")
    except Exception:
        return Path(__file__).resolve().parent / "assets" / "fonts"


_WEIGHTS = {"regular": "Regular", "medium": "Medium", "semibold": "SemiBold", "bold": "Bold",
            "extrabold": "ExtraBold"}
_SEGOE = {"regular": "segoeui.ttf", "medium": "seguisb.ttf", "semibold": "seguisb.ttf", "bold": "segoeuib.ttf",
          "extrabold": "seguibl.ttf"}
_font_cache: Dict[tuple, pygame.font.Font] = {}
_font_files: Dict[str, Optional[str]] = {}


def _font_file(weight: str, mono: bool) -> Optional[str]:
    key = f"{weight}:{mono}"
    if key in _font_files:
        return _font_files[key]
    d = fonts_dir()
    cands: List[Path] = []
    if mono:
        cands.append(d / "AtkinsonHyperlegibleMono-Regular.ttf")
        cands.append(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "consola.ttf")
    else:
        cands.append(d / f"AtkinsonHyperlegibleNext-{_WEIGHTS.get(weight, 'Regular')}.ttf")
        cands.append(d / "AtkinsonHyperlegibleNext-Variable.ttf")
        cands.append(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / _SEGOE.get(weight, "segoeui.ttf"))
        cands.append(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "segoeui.ttf")
    found = next((str(p) for p in cands if p.is_file()), None)
    _font_files[key] = found
    return found


def font(px: float, weight: str = "regular", mono: bool = False) -> pygame.font.Font:
    """A cached font of ``px`` pixel size (rounded)."""
    size = max(6, int(round(px)))
    key = (size, weight, mono)
    f = _font_cache.get(key)
    if f is None:
        path = _font_file(weight, mono)
        try:
            f = pygame.font.Font(path, size)
        except Exception:
            f = pygame.font.Font(None, int(size * 1.3))
            if weight in ("bold", "extrabold", "semibold"):
                f.set_bold(True)
        _font_cache[key] = f
    return f


_text_cache: "OrderedDict[tuple, pygame.Surface]" = OrderedDict()
_TEXT_CACHE_MAX = 900


def render_text(s: str, px: float, color: Sequence[int] = TEXT, weight: str = "regular",
                mono: bool = False, tracking: float = 0.0) -> pygame.Surface:
    """Cached anti-aliased text surface. ``tracking`` adds letter spacing (em fraction)."""
    key = (s, int(round(px)), tuple(color), weight, mono, round(tracking, 3))
    surf = _text_cache.get(key)
    if surf is not None:
        _text_cache.move_to_end(key)
        return surf
    f = font(px, weight, mono)
    col = tuple(color[:3])
    if tracking and s:
        gap = tracking * f.get_height()
        glyphs = [f.render(ch, True, col) for ch in s]
        w = int(sum(g.get_width() for g in glyphs) + gap * (len(glyphs) - 1)) + 1
        surf = pygame.Surface((max(1, w), f.get_height()), pygame.SRCALPHA)
        x = 0.0
        for g in glyphs:
            surf.blit(g, (int(round(x)), 0))
            x += g.get_width() + gap
    else:
        surf = f.render(s if s else " ", True, col)
    if len(color) > 3 and color[3] < 255:
        surf = surf.convert_alpha() if pygame.display.get_surface() else surf
        surf.set_alpha(color[3])
    _text_cache[key] = surf
    if len(_text_cache) > _TEXT_CACHE_MAX:
        _text_cache.popitem(last=False)
    return surf


def draw_text(surface: pygame.Surface, s: str, pos: Tuple[float, float], px: float,
              color: Sequence[int] = TEXT, weight: str = "regular", anchor: str = "topleft",
              mono: bool = False, shadow: int = 0, tracking: float = 0.0, alpha: int = 255) -> pygame.Rect:
    """Draw text anchored at ``pos`` (pygame Rect attribute name). Returns the rect."""
    t = render_text(s, px, color, weight, mono, tracking)
    r = t.get_rect(**{anchor: (int(round(pos[0])), int(round(pos[1])))})
    if shadow:
        sh = render_text(s, px, (0, 0, 0), weight, mono, tracking)
        sh = sh.copy()
        sh.set_alpha(int(110 * alpha / 255))
        surface.blit(sh, r.move(0, shadow))
    if alpha < 255:
        t = t.copy()
        t.set_alpha(alpha)
    surface.blit(t, r)
    return r


def wrap_text(s: str, px: float, width: float, weight: str = "regular", mono: bool = False) -> List[str]:
    """Greedy word wrap into lines that fit ``width`` pixels (keeps explicit newlines)."""
    f = font(px, weight, mono)
    out: List[str] = []
    for para in str(s).split("\n"):
        words = para.split(" ")
        line = ""
        for w in words:
            cand = (line + " " + w) if line else w
            if f.size(cand)[0] <= width or not line:
                line = cand
            else:
                out.append(line)
                line = w
        out.append(line)
    return out


def draw_paragraph(surface: pygame.Surface, s: str, rect: pygame.Rect, px: float, color=TEXT_DIM,
                   weight: str = "regular", line_gap: float = 1.32, max_lines: Optional[int] = None,
                   mono: bool = False) -> int:
    """Wrapped text inside rect; returns the y below the last line."""
    lines = wrap_text(s, px, rect.w, weight, mono)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(" .,;") + "..."
    y = rect.y
    lh = int(round(font(px, weight, mono).get_height() * line_gap / 1.18))
    for ln in lines:
        draw_text(surface, ln, (rect.x, y), px, color, weight, mono=mono)
        y += lh
    return y


# ---------------------------------------------------------------------------- shapes (cached, AA)
_shape_cache: "OrderedDict[tuple, pygame.Surface]" = OrderedDict()
_SHAPE_CACHE_MAX = 600
SS = 3   # super-sampling factor


def _cache_get(key):
    s = _shape_cache.get(key)
    if s is not None:
        _shape_cache.move_to_end(key)
    return s


def _cache_put(key, surf):
    _shape_cache[key] = surf
    if len(_shape_cache) > _SHAPE_CACHE_MAX:
        _shape_cache.popitem(last=False)
    return surf


def rounded_surface(w: int, h: int, radius: float, color: Sequence[int], border: float = 0,
                    border_color: Optional[Sequence[int]] = None) -> pygame.Surface:
    """Anti-aliased rounded rectangle (optionally with a border) on a transparent surface."""
    w, h = max(1, int(w)), max(1, int(h))
    r = int(max(0, min(radius, w / 2, h / 2)))
    key = ("rr", w, h, r, tuple(color), round(border, 2), tuple(border_color) if border_color else None)
    s = _cache_get(key)
    if s is not None:
        return s
    big = pygame.Surface((w * SS, h * SS), pygame.SRCALPHA)
    col = tuple(color) if len(color) == 4 else tuple(color) + (255,)
    if border and border_color is not None:
        bc = tuple(border_color) if len(border_color) == 4 else tuple(border_color) + (255,)
        pygame.draw.rect(big, bc, big.get_rect(), border_radius=r * SS)
        b = int(round(border * SS))
        inner = big.get_rect().inflate(-2 * b, -2 * b)
        if col[3] > 0:
            pygame.draw.rect(big, (0, 0, 0, 0), inner, border_radius=max(0, int((r - border) * SS)))
            pygame.draw.rect(big, col, inner, border_radius=max(0, int((r - border) * SS)))
        else:
            pygame.draw.rect(big, (0, 0, 0, 0), inner, border_radius=max(0, int((r - border) * SS)))
    else:
        pygame.draw.rect(big, col, big.get_rect(), border_radius=r * SS)
    s = pygame.transform.smoothscale(big, (w, h))
    return _cache_put(key, s)


def draw_round_rect(surface: pygame.Surface, rect: pygame.Rect, color: Sequence[int], radius: float,
                    border: float = 0, border_color: Optional[Sequence[int]] = None) -> None:
    rect = pygame.Rect(rect)
    if rect.w <= 0 or rect.h <= 0:
        return
    surface.blit(rounded_surface(rect.w, rect.h, radius, color, border, border_color), rect.topleft)


def soft_shadow(w: int, h: int, radius: float, blur: float, alpha: int = 120,
                color: Sequence[int] = (0, 0, 0)) -> pygame.Surface:
    """Blurred rounded-rect shadow; the returned surface is (w + 4 blur, h + 4 blur)."""
    w, h, b = int(w), int(h), max(1, int(blur))
    key = ("sh", w, h, int(radius), b, alpha, tuple(color))
    s = _cache_get(key)
    if s is not None:
        return s
    pad = 2 * b
    # blur at half resolution for speed
    q = 2
    sw, sh = max(4, (w + 2 * pad) // q), max(4, (h + 2 * pad) // q)
    base = pygame.Surface((sw, sh), pygame.SRCALPHA)
    pygame.draw.rect(base, tuple(color) + (alpha,), pygame.Rect(pad // q, pad // q, max(1, w // q), max(1, h // q)),
                     border_radius=max(0, int(radius) // q))
    try:
        base = pygame.transform.gaussian_blur(base, max(1, b // q))
    except Exception:
        base = pygame.transform.box_blur(base, max(1, b // q)) if hasattr(pygame.transform, "box_blur") else base
    s = pygame.transform.smoothscale(base, (w + 2 * pad, h + 2 * pad))
    return _cache_put(key, s)


def draw_shadow(surface: pygame.Surface, rect: pygame.Rect, radius: float, blur: float, alpha: int = 120,
                offset: Tuple[int, int] = (0, 6), color: Sequence[int] = (0, 0, 0)) -> None:
    rect = pygame.Rect(rect)
    s = soft_shadow(rect.w, rect.h, radius, blur, alpha, color)
    pad = 2 * max(1, int(blur))
    surface.blit(s, (rect.x - pad + offset[0], rect.y - pad + offset[1]))


def glow(surface: pygame.Surface, rect: pygame.Rect, radius: float, color: Sequence[int] = GOLD_GLOW,
         strength: float = 1.0, blur: float = 14) -> None:
    """Additive-looking soft glow around a rounded rect (focus highlight)."""
    if strength <= 0.01:
        return
    rect = pygame.Rect(rect)
    a = int(max(0, min(255, 150 * strength)))
    draw_shadow(surface, rect.inflate(4, 4), radius + 2, blur, a, (0, 0), color)


def vertical_gradient(w: int, h: int, stops: Sequence[Tuple[float, Sequence[int]]]) -> pygame.Surface:
    """RGBA vertical gradient from ``stops`` = [(0..1, (r,g,b,a)), ...] (cached)."""
    key = ("vg", int(w), int(h), tuple((round(p, 3), tuple(c)) for p, c in stops))
    s = _cache_get(key)
    if s is not None:
        return s
    col = pygame.Surface((1, max(1, h)), pygame.SRCALPHA)
    for y in range(max(1, h)):
        t = y / max(1, h - 1)
        c = _stops_at(stops, t)
        col.set_at((0, y), c)
    s = pygame.transform.scale(col, (max(1, w), max(1, h)))
    return _cache_put(key, s)


def horizontal_gradient(w: int, h: int, stops: Sequence[Tuple[float, Sequence[int]]]) -> pygame.Surface:
    key = ("hg", int(w), int(h), tuple((round(p, 3), tuple(c)) for p, c in stops))
    s = _cache_get(key)
    if s is not None:
        return s
    row = pygame.Surface((max(1, w), 1), pygame.SRCALPHA)
    for x in range(max(1, w)):
        row.set_at((x, 0), _stops_at(stops, x / max(1, w - 1)))
    s = pygame.transform.scale(row, (max(1, w), max(1, h)))
    return _cache_put(key, s)


def _stops_at(stops, t):
    stops = list(stops)
    if t <= stops[0][0]:
        c = stops[0][1]
    elif t >= stops[-1][0]:
        c = stops[-1][1]
    else:
        for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
            if p0 <= t <= p1:
                u = (t - p0) / max(1e-6, p1 - p0)
                u = u * u * (3 - 2 * u)
                c = tuple(int(round(a + (b - a) * u)) for a, b in zip(c0, c1))
                break
    c = tuple(c)
    return c if len(c) == 4 else c + (255,)


def radial_vignette(w: int, h: int, strength: int = 150, inner: float = 0.55) -> pygame.Surface:
    """Dark elliptical vignette (cached), built at low res and smooth-scaled."""
    key = ("vig", int(w), int(h), strength, round(inner, 2))
    s = _cache_get(key)
    if s is not None:
        return s
    lw, lh = 160, max(2, int(160 * h / max(1, w)))
    low = pygame.Surface((lw, lh), pygame.SRCALPHA)
    for y in range(lh):
        for x in range(lw):
            dx = (x + 0.5) / lw * 2 - 1
            dy = (y + 0.5) / lh * 2 - 1
            d = math.sqrt(dx * dx + dy * dy) / math.sqrt(2)
            t = max(0.0, (d - inner) / (1 - inner))
            a = int(strength * (t * t * (3 - 2 * t)))
            low.set_at((x, y), (6, 10, 16, min(255, a)))
    s = pygame.transform.smoothscale(low, (max(1, w), max(1, h)))
    return _cache_put(key, s)


# ---------------------------------------------------------------------------- AA primitives
def aa_circle(surface: pygame.Surface, color: Sequence[int], center: Tuple[float, float], r: float,
              width: int = 0) -> None:
    c = (int(round(center[0])), int(round(center[1])))
    r = max(1, int(round(r)))
    if len(color) == 4 and color[3] < 255:
        key = ("aac", r, tuple(color), int(width))
        tmp = _cache_get(key)
        if tmp is None:
            tmp = pygame.Surface((2 * r + 4, 2 * r + 4), pygame.SRCALPHA)
            _aac(tmp, tuple(color[:3]) + (255,), (r + 2, r + 2), r, width)
            tmp.set_alpha(color[3])
            _cache_put(key, tmp)
        surface.blit(tmp, (c[0] - r - 2, c[1] - r - 2))
        return
    _aac(surface, color, c, r, width)


def _aac(surface, color, c, r, width):
    if hasattr(pygame.draw, "aacircle"):
        pygame.draw.aacircle(surface, color, c, r, width)
    else:  # pragma: no cover
        pygame.draw.circle(surface, color, c, r, width)


def aa_polygon(surface: pygame.Surface, color: Sequence[int], pts: Sequence[Tuple[float, float]]) -> None:
    """Super-sampled anti-aliased filled polygon."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0 = int(math.floor(min(xs))) - 2, int(math.floor(min(ys))) - 2
    w, h = int(math.ceil(max(xs))) - x0 + 3, int(math.ceil(max(ys))) - y0 + 3
    if w <= 0 or h <= 0:
        return
    big = pygame.Surface((w * SS, h * SS), pygame.SRCALPHA)
    col = tuple(color) if len(color) == 4 else tuple(color) + (255,)
    pygame.draw.polygon(big, col, [((x - x0) * SS, (y - y0) * SS) for x, y in pts])
    surface.blit(pygame.transform.smoothscale(big, (w, h)), (x0, y0))


def aa_thick_line(surface: pygame.Surface, color: Sequence[int], p0, p1, width: float) -> None:
    """Thick anti-aliased line with round caps (polygon + circles)."""
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / L * width / 2, dx / L * width / 2
    aa_polygon(surface, color, [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)])
    aa_circle(surface, color, p0, width / 2)
    aa_circle(surface, color, p1, width / 2)


def arrow(surface: pygame.Surface, center: Tuple[float, float], size: float, direction: str = "right",
          color: Sequence[int] = TEXT) -> None:
    """Filled triangle arrow (the UI font has no arrow glyphs)."""
    cx, cy = center
    s = size / 2
    pts = {"right": [(cx - s * 0.6, cy - s), (cx + s * 0.8, cy), (cx - s * 0.6, cy + s)],
           "left": [(cx + s * 0.6, cy - s), (cx - s * 0.8, cy), (cx + s * 0.6, cy + s)],
           "up": [(cx - s, cy + s * 0.6), (cx, cy - s * 0.8), (cx + s, cy + s * 0.6)],
           "down": [(cx - s, cy - s * 0.6), (cx, cy + s * 0.8), (cx + s, cy - s * 0.6)]}[direction]
    aa_polygon(surface, color, pts)


def chevron(surface: pygame.Surface, center: Tuple[float, float], size: float, direction: str = "right",
            color: Sequence[int] = TEXT, width: float = 3) -> None:
    cx, cy = center
    s = size / 2
    if direction == "right":
        a, b, c = (cx - s * 0.4, cy - s), (cx + s * 0.5, cy), (cx - s * 0.4, cy + s)
    elif direction == "left":
        a, b, c = (cx + s * 0.4, cy - s), (cx - s * 0.5, cy), (cx + s * 0.4, cy + s)
    elif direction == "up":
        a, b, c = (cx - s, cy + s * 0.4), (cx, cy - s * 0.5), (cx + s, cy + s * 0.4)
    else:
        a, b, c = (cx - s, cy - s * 0.4), (cx, cy + s * 0.5), (cx + s, cy - s * 0.4)
    aa_thick_line(surface, color, a, b, width)
    aa_thick_line(surface, color, b, c, width)


# ---------------------------------------------------------------------------- widgets
def panel(surface: pygame.Surface, rect: pygame.Rect, s: float = 1.0, *, alpha: int = 200,
          radius: float = 18, frosted: Optional[pygame.Surface] = None, frosted_offset=(0, 0),
          border: bool = True, shadow: bool = True, tint: Sequence[int] = NAVY_DEEP) -> None:
    """Glass panel: drop shadow, optional frosted (pre-blurred) background, navy tint, hairline border.

    ``frosted`` is a blurred copy of the backdrop in screen coordinates (shifted by
    ``frosted_offset``); the panel shows that region through its tint.
    """
    rect = pygame.Rect(rect)
    rad = radius * s
    if shadow:
        draw_shadow(surface, rect, rad, 22 * s, 110, (0, int(8 * s)))
    if frosted is not None:
        mask = rounded_surface(rect.w, rect.h, rad, (255, 255, 255, 255))
        region = pygame.Surface(rect.size, pygame.SRCALPHA)
        region.blit(frosted, (0, 0), pygame.Rect(rect.x - frosted_offset[0], rect.y - frosted_offset[1],
                                                 rect.w, rect.h))
        region.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surface.blit(region, rect.topleft)
    draw_round_rect(surface, rect, with_alpha(tint, alpha), rad)
    if border:
        draw_round_rect(surface, rect, (0, 0, 0, 0), rad, max(1.0, 1.2 * s), (255, 255, 255, 34))
        # top highlight line (glass edge)
        hl = horizontal_gradient(max(1, rect.w - int(2 * rad)), max(1, int(1.2 * s)),
                                 [(0, (255, 255, 255, 0)), (0.5, (255, 255, 255, 60)), (1, (255, 255, 255, 0))])
        surface.blit(hl, (rect.x + int(rad), rect.y + 1))


def button(surface: pygame.Surface, rect: pygame.Rect, label: str, s: float = 1.0, *, focus: float = 0.0,
           primary: bool = False, hover: bool = False, sub: str = "", icon=None, enabled: bool = True,
           align: str = "left", px: float = 26) -> None:
    """Menu button. ``focus`` 0..1 animates the gold highlight, glow and a left accent bar."""
    rect = pygame.Rect(rect)
    rad = 12 * s
    f = max(0.0, min(1.0, focus))
    if primary:
        top = lerp_color(GOLD_DARK, GOLD, 0.55 + 0.45 * f)
        if f > 0.01:
            glow(surface, rect, rad, GOLD_GLOW, 0.85 * f, 18 * s)
        draw_shadow(surface, rect, rad, 12 * s, 120, (0, int(5 * s)))
        draw_round_rect(surface, rect, top, rad)
        grad = vertical_gradient(rect.w, rect.h, [(0, (255, 255, 255, 46)), (0.5, (255, 255, 255, 0)),
                                                  (1, (0, 0, 0, 30))])
        mask = rounded_surface(rect.w, rect.h, rad, (255, 255, 255, 255))
        g2 = grad.copy()
        g2.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surface.blit(g2, rect.topleft)
        fg = TEXT_DARK
    else:
        base_a = int(lerp(0, 235, f) + (40 if hover and f < 0.5 else 0))
        if f > 0.01:
            glow(surface, rect, rad, GOLD, 0.45 * f, 14 * s)
        if base_a > 0:
            draw_round_rect(surface, rect, with_alpha(lerp_color(NAVY_HI, (246, 240, 226), f), base_a), rad)
        fg = lerp_color(TEXT if enabled else TEXT_MUTED, TEXT_DARK, f)
        if f > 0.01:
            bar = pygame.Rect(rect.x + int(8 * s), rect.y + int(rect.h * 0.24), max(2, int(5 * s)),
                              int(rect.h * 0.52))
            draw_round_rect(surface, bar, GOLD if f > 0.5 else with_alpha(GOLD, int(255 * f)), 3 * s)
    x = rect.x + int((26 if not primary else 26) * s)
    if icon is not None:
        icon(surface, (x + int(12 * s), rect.centery), s, fg)
        x += int(36 * s)
    weight = "bold" if primary else ("semibold" if f > 0.5 else "medium")
    if sub:
        draw_text(surface, label, (x, rect.centery - int(2 * s)), px * s, fg, weight, anchor="bottomleft")
        draw_text(surface, sub, (x, rect.centery + int(2 * s)), 16 * s,
                  lerp_color(TEXT_MUTED, (70, 76, 86), f) if not primary else (70, 54, 20), "regular",
                  anchor="topleft")
    elif align == "center":
        draw_text(surface, label, rect.center, px * s, fg, weight, anchor="center", tracking=0.04 if primary else 0)
    else:
        draw_text(surface, label, (x, rect.centery), px * s, fg, weight, anchor="midleft",
                  tracking=0.04 if primary else 0)


def toggle_switch(surface: pygame.Surface, center_left: Tuple[float, float], s: float, on: float,
                  focus: float = 0.0) -> pygame.Rect:
    """iOS-style switch; ``on`` 0..1 animates the knob."""
    w, h = int(64 * s), int(34 * s)
    r = pygame.Rect(0, 0, w, h)
    r.midleft = (int(center_left[0]), int(center_left[1]))
    track = lerp_color((92, 104, 118), GOLD, on)
    draw_round_rect(surface, r, track, h / 2)
    kx = r.x + h / 2 + (w - h) * on
    aa_circle(surface, (0, 0, 0, 60), (kx, r.centery + 2 * s), h / 2 - 3 * s)
    aa_circle(surface, (250, 250, 250), (kx, r.centery), h / 2 - 4 * s)
    return r


def slider(surface: pygame.Surface, rect: pygame.Rect, s: float, value: float, focus: float = 0.0,
           color: Sequence[int] = GOLD) -> None:
    rect = pygame.Rect(rect)
    v = max(0.0, min(1.0, value))
    th = max(4, int(8 * s))
    track = pygame.Rect(rect.x, rect.centery - th // 2, rect.w, th)
    draw_round_rect(surface, track, (90, 102, 116, 220), th / 2)
    fill = pygame.Rect(track.x, track.y, max(th, int(track.w * v)), th)
    draw_round_rect(surface, fill, color, th / 2)
    kx = track.x + track.w * v
    kr = (12 + 3 * focus) * s
    aa_circle(surface, (0, 0, 0, 70), (kx, track.centery + 2 * s), kr)
    aa_circle(surface, (252, 250, 246), (kx, track.centery), kr)
    aa_circle(surface, color, (kx, track.centery), kr * 0.45)


def segmented(surface: pygame.Surface, rect: pygame.Rect, s: float, options: Sequence[str], index: int,
              focus: float = 0.0, anim_x: Optional[float] = None) -> List[pygame.Rect]:
    """Segmented selector; returns the option rects (for mouse hit tests)."""
    rect = pygame.Rect(rect)
    n = max(1, len(options))
    rad = rect.h / 2
    draw_round_rect(surface, rect, (12, 18, 26, 170), rad, max(1, s), (255, 255, 255, 30 + int(60 * focus)))
    seg_w = rect.w / n
    pos = anim_x if anim_x is not None else index
    knob = pygame.Rect(int(rect.x + 3 * s + seg_w * pos), rect.y + int(3 * s), int(seg_w - 6 * s), rect.h - int(6 * s))
    draw_round_rect(surface, knob, lerp_color(GOLD_DARK, GOLD, 0.4 + 0.6 * focus), knob.h / 2)
    rects = []
    for i, o in enumerate(options):
        r = pygame.Rect(int(rect.x + seg_w * i), rect.y, int(seg_w), rect.h)
        rects.append(r)
        sel = abs(pos - i) < 0.5
        draw_text(surface, o, r.center, 19 * s, TEXT_DARK if sel else TEXT_DIM, "bold" if sel else "medium",
                  anchor="center")
    return rects


def chip(surface: pygame.Surface, pos: Tuple[float, float], text: str, s: float, *, color=TEXT,
         bg=(12, 18, 26, 190), dot: Optional[Sequence[int]] = None, icon=None, anchor: str = "topright",
         px: float = 18, weight: str = "semibold") -> pygame.Rect:
    """Pill-shaped status chip; returns its rect."""
    t = render_text(text, px * s, color, weight)
    pad = 16 * s
    lead = 0
    if dot is not None:
        lead += 20 * s
    if icon is not None:
        lead += 34 * s
    h = int(max(t.get_height() + 14 * s, 40 * s))
    w = int(t.get_width() + 2 * pad + lead)
    r = pygame.Rect(0, 0, w, h)
    setattr(r, anchor, (int(pos[0]), int(pos[1])))
    draw_shadow(surface, r, h / 2, 10 * s, 90, (0, int(3 * s)))
    draw_round_rect(surface, r, bg, h / 2, max(1, s), (255, 255, 255, 40))
    x = r.x + pad
    if dot is not None:
        aa_circle(surface, with_alpha(dot, 70), (x + 6 * s, r.centery), 9 * s)
        aa_circle(surface, dot, (x + 6 * s, r.centery), 5 * s)
        x += 20 * s
    if icon is not None:
        icon(surface, (x + 14 * s, r.centery), s, color)
        x += 34 * s
    surface.blit(t, t.get_rect(midleft=(int(x), r.centery)))
    return r


def progress_ring(surface: pygame.Surface, center, radius: float, frac: float, s: float,
                  color=GOLD, width: float = 4) -> None:
    """Arc from 12 o'clock, ``frac`` of a full turn."""
    frac = max(0.0, min(1.0, frac))
    if frac <= 0:
        return
    n = max(3, int(64 * frac))
    pts = []
    for i in range(n + 1):
        a = -math.pi / 2 + 2 * math.pi * frac * i / n
        pts.append((center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)))
    for p0, p1 in zip(pts, pts[1:]):
        pygame.draw.line(surface, color, p0, p1, max(1, int(width * s)))


def spinner(surface: pygame.Surface, center, radius: float, t: float, s: float, color=GOLD) -> None:
    """Rotating dots spinner."""
    for i in range(10):
        a = t * 5.0 + i * (2 * math.pi / 10)
        fade = (i + 1) / 10
        aa_circle(surface, with_alpha(color, int(255 * fade)),
                  (center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)), max(1.5, 3.6 * s * fade))


# ---------------------------------------------------------------------------- glyphs and icons
def pad_glyph(surface: pygame.Surface, name: str, center: Tuple[float, float], s: float,
              size: float = 30, active: bool = False) -> pygame.Rect:
    """Procedural controller-button glyph: A/B/X/Y coloured circles, LB/RB/LT/RT pills,
    START/BACK, D-pad and stick icons. Returns the bounding rect."""
    cx, cy = center
    d = size * s
    n = name.upper()
    if n in PAD_COLORS:
        col = PAD_COLORS[n]
        aa_circle(surface, (0, 0, 0, 90), (cx, cy + 1.5 * s), d / 2)
        aa_circle(surface, lerp_color(col, (255, 255, 255), 0.25) if active else col, (cx, cy), d / 2)
        aa_circle(surface, (255, 255, 255, 50), (cx, cy - d * 0.12), d * 0.34)
        draw_text(surface, n, (cx, cy + 0.5 * s), d * 0.62, (255, 255, 255), "extrabold", anchor="center")
        return pygame.Rect(int(cx - d / 2), int(cy - d / 2), int(d), int(d))
    if n in ("LB", "RB", "LT", "RT", "LS", "RS", "BACK", "START", "VIEW", "MENU", "HOME", "GUIDE"):
        label = {"BACK": "BACK", "VIEW": "VIEW", "START": "START", "MENU": "MENU", "GUIDE": "HOME"}.get(n, n)
        t = render_text(label, d * (0.46 if len(label) > 2 else 0.52), TEXT_DARK, "extrabold")
        w = max(d * 1.35, t.get_width() + d * 0.6)
        h = d * 0.82
        r = pygame.Rect(0, 0, int(w), int(h))
        r.center = (int(cx), int(cy))
        rad = h / 2 if n in ("LB", "RB", "BACK", "START", "VIEW", "MENU", "GUIDE", "HOME") else h * 0.28
        if n in ("LS", "RS"):
            rad = h / 2
        draw_round_rect(surface, r.move(0, int(1.5 * s)), (0, 0, 0, 90), rad)
        draw_round_rect(surface, r, (250, 250, 250) if active else (222, 228, 236), rad)
        surface.blit(t, t.get_rect(center=r.center))
        return r
    if n.startswith("DPAD") or n == "D-PAD":
        arm = d * 0.36
        col = (222, 228, 236)
        r1 = pygame.Rect(0, 0, int(arm), int(d))
        r1.center = (int(cx), int(cy))
        r2 = pygame.Rect(0, 0, int(d), int(arm))
        r2.center = (int(cx), int(cy))
        draw_round_rect(surface, r1, col, arm * 0.25)
        draw_round_rect(surface, r2, col, arm * 0.25)
        hi = {"DPAD_UP": "up", "DPAD_DOWN": "down", "DPAD_LEFT": "left", "DPAD_RIGHT": "right"}.get(n)
        dirs = ("up", "down", "left", "right") if hi is None else (hi,)
        for dname in ("up", "down", "left", "right"):
            ox, oy = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}[dname]
            arrow(surface, (cx + ox * d * 0.32, cy + oy * d * 0.32), d * 0.2, dname,
                  TEXT_DARK if dname in dirs else (150, 158, 168))
        return pygame.Rect(int(cx - d / 2), int(cy - d / 2), int(d), int(d))
    if n in ("L", "R", "LSTICK", "RSTICK", "L-STICK", "R-STICK"):
        aa_circle(surface, (222, 228, 236), (cx, cy), d / 2)
        aa_circle(surface, (160, 170, 182), (cx, cy), d * 0.32)
        draw_text(surface, n[0], (cx, cy), d * 0.42, TEXT_DARK, "extrabold", anchor="center")
        return pygame.Rect(int(cx - d / 2), int(cy - d / 2), int(d), int(d))
    return keycap(surface, name, center, s, size)


def keycap(surface: pygame.Surface, label: str, center: Tuple[float, float], s: float,
           size: float = 30) -> pygame.Rect:
    """Keyboard key cap glyph."""
    d = size * s
    t = render_text(label, d * 0.5, TEXT_DARK, "bold")
    w = max(d, t.get_width() + d * 0.55)
    r = pygame.Rect(0, 0, int(w), int(d * 0.9))
    r.center = (int(center[0]), int(center[1]))
    draw_round_rect(surface, r.move(0, int(2.5 * s)), (120, 130, 142), d * 0.18)
    draw_round_rect(surface, r, (232, 236, 242), d * 0.18)
    surface.blit(t, t.get_rect(center=r.center))
    return r


def _glyph_width(g: str, s: float, size: float = 30) -> float:
    d = size * s
    if g.startswith("key:"):
        return max(d, render_text(g[4:], d * 0.5, TEXT_DARK, "bold").get_width() + d * 0.55)
    G = g.upper()
    if G in PAD_COLORS or G.startswith("DPAD") or G in ("L", "R"):
        return d
    return max(d * 1.35, render_text(G, d * (0.46 if len(G) > 2 else 0.52), TEXT_DARK, "extrabold").get_width()
               + d * 0.6)


def hint_bar(surface: pygame.Surface, pos: Tuple[float, float], items: Iterable[Tuple[str, str]], s: float,
             anchor: str = "bottomright", px: float = 19, color=TEXT_DIM) -> pygame.Rect:
    """Footer hints: [(glyph, label), ...]; glyph is a pad name (A, B, LB...), 'key:Esc', or
    several joined with '+' (e.g. 'LB+RB')."""
    items = list(items)
    gap = 30 * s
    parts = []
    total = 0.0
    for g, lab in items:
        t = render_text(lab, px * s, color, "medium")
        gl = g.split("+") if not g.startswith("key:") else [g]
        ws = [_glyph_width(x, s) for x in gl]
        gw = sum(ws) + 6 * s * (len(ws) - 1)
        parts.append((gl, ws, t, gw))
        total += gw + 10 * s + t.get_width() + gap
    total -= gap
    h = 34 * s
    r = pygame.Rect(0, 0, int(max(1, total)), int(h))
    setattr(r, anchor, (int(pos[0]), int(pos[1])))
    x = r.x
    for gl, ws, t, gw in parts:
        for g, w in zip(gl, ws):
            c = (x + w / 2, r.centery)
            if g.startswith("key:"):
                keycap(surface, g[4:], c, s, 30)
            else:
                pad_glyph(surface, g, c, s, 30)
            x += w + 6 * s
        x += 4 * s
        surface.blit(t, t.get_rect(midleft=(int(x), r.centery)))
        x += t.get_width() + gap
    return r


def ellipsize(s: str, px: float, width: float, weight: str = "regular", mono: bool = False) -> str:
    """Shorten ``s`` with a middle ellipsis so it fits ``width`` pixels (paths stay recognisable)."""
    f = font(px, weight, mono)
    if f.size(s)[0] <= width:
        return s
    keep = len(s)
    while keep > 8:
        keep -= 2
        head = s[: keep // 3]
        tail = s[-(keep - keep // 3):]
        cand = head + "…" + tail
        if f.size(cand)[0] <= width:
            return cand
    return s[:8] + "…"


def gamepad_icon(surface: pygame.Surface, center: Tuple[float, float], s: float,
                 color: Sequence[int] = TEXT, size: float = 26) -> None:
    """Small generic controller silhouette (procedural, not a brand shape)."""
    cx, cy = center
    w, h = size * s, size * s * 0.62
    body = pygame.Rect(0, 0, int(w), int(h * 0.78))
    body.center = (int(cx), int(cy - h * 0.06))
    draw_round_rect(surface, body, color, body.h * 0.45)
    # grips
    aa_circle(surface, color, (cx - w * 0.30, cy + h * 0.18), h * 0.36)
    aa_circle(surface, color, (cx + w * 0.30, cy + h * 0.18), h * 0.36)
    bg = (20, 28, 36)
    # d-pad + buttons cut-outs
    pygame.draw.rect(surface, bg, (int(cx - w * 0.33), int(cy - h * 0.10), max(1, int(w * 0.16)), max(1, int(h * 0.08))))
    pygame.draw.rect(surface, bg, (int(cx - w * 0.29), int(cy - h * 0.22), max(1, int(w * 0.08)), max(1, int(h * 0.32))))
    for dx, dy in ((0.24, -0.16), (0.32, -0.06), (0.16, -0.06), (0.24, 0.04)):
        aa_circle(surface, bg, (cx + w * dx, cy + h * dy), max(1.2, w * 0.045))


def keyboard_icon(surface: pygame.Surface, center: Tuple[float, float], s: float,
                  color: Sequence[int] = TEXT, size: float = 26) -> None:
    cx, cy = center
    w, h = size * s, size * s * 0.6
    r = pygame.Rect(0, 0, int(w), int(h))
    r.center = (int(cx), int(cy))
    draw_round_rect(surface, r, color, 3 * s)
    bg = (20, 28, 36)
    kw = w / 7
    for row in range(2):
        for i in range(5):
            pygame.draw.rect(surface, bg, (int(r.x + kw * (0.9 + i * 1.1)), int(r.y + h * (0.18 + row * 0.3)),
                                           max(1, int(kw * 0.7)), max(1, int(h * 0.18))))
    pygame.draw.rect(surface, bg, (int(r.x + w * 0.25), int(r.y + h * 0.74), max(1, int(w * 0.5)), max(1, int(h * 0.14))))


def logo_mark(surface: pygame.Surface, center: Tuple[float, float], size: float,
              color: Sequence[int] = GOLD, body: Optional[Sequence[int]] = None) -> None:
    """The TwinForge mark: a gold-rimmed navy hexagon with the TF ligature (see ``app/logo.py``).

    With the default colours the full brand rendering (gradients, echo, spark) is used;
    custom ``color`` / ``body`` give a flat two-colour version (e.g. on the controller's
    centre button). Rendered once per size with PIL and cached as a surface.
    """
    cx, cy = center
    S = max(8, int(round(size)))
    branded = tuple(color) == tuple(GOLD) and (body is None or tuple(body) == tuple(NAVY_DEEP))
    key = ("tf_logo", S, tuple(color), tuple(body) if body is not None else None)
    surf = _cache_get(key)
    if surf is None:
        try:
            from . import logo as _logo
            if branded:
                (w, h), data = _logo.mark_rgba_bytes(S)
            else:
                (w, h), data = _logo.mark_rgba_bytes(S, tuple(color[:3]), tuple((body or NAVY_DEEP)[:3]), True)
            surf = pygame.image.frombuffer(data, (w, h), "RGBA").copy()
            try:
                surf = surf.convert_alpha()
            except pygame.error:
                pass
        except Exception:
            surf = _logo_fallback(S, color, body or NAVY_DEEP)
        surf = _cache_put(key, surf)
    surface.blit(surf, surf.get_rect(center=(int(cx), int(cy))))


def _logo_fallback(S: int, color: Sequence[int], body: Sequence[int]) -> pygame.Surface:
    """Pure-pygame hexagon + TF (used only if PIL is unavailable)."""
    big = pygame.Surface((S * SS, S * SS), pygame.SRCALPHA)
    c = S * SS / 2
    u = S * SS / 1000.0
    hexp = [(c + 492 * u * math.cos(math.radians(90 + 60 * i)), c - 492 * u * math.sin(math.radians(90 + 60 * i)))
            for i in range(6)]
    inner = [(c + 446 * u * math.cos(math.radians(90 + 60 * i)), c - 446 * u * math.sin(math.radians(90 + 60 * i)))
             for i in range(6)]
    pygame.draw.polygon(big, color, hexp)
    pygame.draw.polygon(big, body, inner)
    for x0, y0, x1, y1 in ((286, 292, 714, 384), (452, 292, 544, 712), (452, 478, 664, 564)):
        pygame.draw.rect(big, color, pygame.Rect(int(x0 * u), int(y0 * u), int((x1 - x0) * u), int((y1 - y0) * u)))
    return pygame.transform.smoothscale(big, (S, S))


def wordmark(surface: pygame.Surface, pos: Tuple[float, float], px: float, *, anchor: str = "topleft",
             shadow: int = 0, tracking: float = 0.06, twin_color: Sequence[int] = TEXT,
             forge_color: Sequence[int] = GOLD_HI) -> pygame.Rect:
    """The TWINFORGE wordmark: "TWIN" in white, "FORGE" in gold, one extra-bold line."""
    a = render_text("TWIN", px, twin_color, "extrabold", tracking=tracking)
    b = render_text("FORGE", px, forge_color, "extrabold", tracking=tracking)
    gap = int(px * tracking)
    r = pygame.Rect(0, 0, a.get_width() + gap + b.get_width(), max(a.get_height(), b.get_height()))
    setattr(r, anchor, (int(pos[0]), int(pos[1])))
    if shadow:
        sa = render_text("TWIN", px, (0, 0, 0), "extrabold", tracking=tracking)
        sb = render_text("FORGE", px, (0, 0, 0), "extrabold", tracking=tracking)
        for sf, x in ((sa, r.x), (sb, r.x + a.get_width() + gap)):
            sf.set_alpha(110)
            surface.blit(sf, (x + shadow, r.y + shadow))
            sf.set_alpha(None)
    surface.blit(a, (r.x, r.y))
    surface.blit(b, (r.x + a.get_width() + gap, r.y))
    return r


def make_window_icon(size: int = 64) -> pygame.Surface:
    """Window icon: the TwinForge hexagon mark on a transparent background."""
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    logo_mark(s, (size / 2, size / 2), size)
    return s
