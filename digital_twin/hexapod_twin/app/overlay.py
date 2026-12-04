"""Overlays drawn by the simulator on top of the 3D view.

* :class:`Toasts`: event notifications (top centre), with inline pad glyphs ``[A]``.
* :class:`ControllerOverlay`: small live pad (sticks, triggers, buttons) + mapping hints
  that auto-hide after 15 s (F1 / GUIDE shows them again).
* :func:`draw_ir_beams`, :func:`draw_trail`: the projected 3D IR beams and path trail.
* :class:`Menu`: the pause menu (pages, toggles, sliders, gamepad/keyboard/mouse).
* :class:`AlertDialog`: modal card (the buck-failure explanation).
* :func:`draw_failure_card`: the failure-scenario thermal card (MODEL ESTIMATE).
* :func:`draw_loading`: the world loading screen.

Everything is labelled as simulation.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pygame

from .hud import (AMBER, BUCK_COLORS, CYAN, DIM, GOLD, GOLD_SOFT, GREEN, MUTED, NAVY, NAVY_DEEP, PAD_COLORS, RED,
                  TEXT, WHITE, TextCache, aa_polygon, blit_disc, chip, draw_panel, fmt_time, glow, lerp_col,
                  pad_glyph, rich_text, rounded_surface, thick_aaline)


def _ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


# =============================================================================== toasts
@dataclass
class _Toast:
    text: str
    color: Tuple[int, int, int]
    t0: float
    life: float
    key: str = ""


class Toasts:
    MAX = 4

    def __init__(self):
        self.items: List[_Toast] = []
        self.log: List[Tuple[float, str]] = []

    def push(self, text: str, color=GOLD, life: float = 3.0, key: str = "") -> None:
        now = time.perf_counter()
        if key:
            for it in self.items:
                if it.key == key:
                    visible = now - it.t0 < it.life
                    it.text, it.color, it.life = text, tuple(color), life
                    it.t0 = now - 0.25 if visible else now      # no second slide-in when updating
                    self.log.append((now, text))
                    return
        self.items.append(_Toast(text, tuple(color), now, life, key))
        self.log.append((now, text))
        if len(self.items) > self.MAX:
            self.items = self.items[-self.MAX:]

    def clear(self, key: str = "") -> None:
        self.items = [t for t in self.items if key and t.key != key]

    def draw(self, surf, tc: TextCache, s: float, top: int, cx: Optional[int] = None) -> None:
        now = time.perf_counter()
        self.items = [t for t in self.items if now - t.t0 < t.life + 0.4]
        y = top
        w = surf.get_width()
        # a fading toast keeps its full slot until it is mostly transparent, so the next
        # toast never slides over its still-readable text (verifier fix)
        placed = []
        for it in self.items:
            age = now - it.t0
            a_in = _ease(age / 0.25)
            a_out = 1.0 - _ease((age - it.life) / 0.4) if age > it.life else 1.0
            a = a_in * a_out
            if a <= 0.01:
                continue
            placed.append((it, int(y - (1 - a_in) * 12 * s), a))
            y += int((int(38 * s) + 8 * s) * min(1.0, a / 0.35))
        for it, yy, a in placed:
            tw = rich_text(tc, surf, 0, 0, it.text, s, px=16, measure_only=True)
            W, H = int(tw + 46 * s), int(38 * s)
            x = (w // 2 if cx is None else int(cx)) - W // 2
            x = max(int(8 * s), min(x, w - W - int(8 * s)))
            card = rounded_surface(W, H, H // 2, (16, 23, 30, 228), (*it.color, 150), 1)
            if a < 0.99:
                card = card.copy()
                card.set_alpha(int(255 * a))
            surf.blit(card, (x, yy))
            blit_disc(surf, (x + 18 * s, yy + H / 2), 5 * s, it.color)
            rich_text(tc, surf, x + 32 * s, yy + (H - tc.fonts.get("label", 16 * s).get_height()) / 2, it.text, s,
                      px=16, color=WHITE)


# =============================================================================== pad overlay
class ControllerOverlay:
    HINT_S = 15.0

    def __init__(self):
        self.hint_t0 = time.perf_counter()

    def show_hints(self) -> None:
        self.hint_t0 = time.perf_counter()

    def hint_alpha(self) -> float:
        age = time.perf_counter() - self.hint_t0
        if age < self.HINT_S:
            return 1.0
        return max(0.0, 1.0 - (age - self.HINT_S) / 0.8)

    def draw(self, surf, tc: TextCache, s: float, pad, chip_text: str, source: str, *, keyboard_hint: bool) -> None:
        w, h = surf.get_size()
        connected = bool(pad is not None and getattr(pad, "connected", False))
        ct = chip_text
        tw, _ = tc.size_of(ct, "label", 11 * s)
        W = int(max(236 * s, tw + 50 * s))
        H = int(124 * s)
        cx = w // 2
        rect = pygame.Rect(cx - W // 2, h - int(22 * s) - H, W, H)
        draw_panel(surf, rect, s, fill=(18, 25, 33, 176))
        # status line inside the panel
        col = GREEN if connected else AMBER
        ty = rect.y + int(15 * s)
        x0 = cx - (tw + 22 * s) / 2
        self._pad_icon(surf, (x0 + 7 * s, ty), s, col)
        tc.blit(surf, ct, "label", 11 * s, (205, 214, 224), (x0 + 20 * s, ty + 0.5 * s), "midleft")
        self._pad(surf, tc, rect.move(0, int(12 * s)), s, pad if connected else None)
        # hints
        ha = self.hint_alpha()
        if ha > 0.01:
            if connected and not keyboard_hint:
                txt = "[A] Arm   [X] Mode   [B] E-stop   [Y] Camera   [LB] PID   [RB] IR   [BACK] Page   [START] Menu"
            else:
                txt = "W/S walk · A/D strafe · Q/E turn · Space arm · M mode · Backspace E-stop · C camera · Tab page · Esc menu"
            tw = rich_text(tc, surf, 0, 0, txt, s, px=13, measure_only=True)
            hr = pygame.Rect(0, 0, int(tw + 28 * s), int(32 * s))
            hr.midbottom = (cx, rect.y - int(8 * s))
            card = rounded_surface(hr.w, hr.h, int(10 * s), (16, 23, 30, 200), (255, 255, 255, 30), 1)
            if ha < 0.99:
                card = card.copy()
                card.set_alpha(int(255 * ha))
            surf.blit(card, hr.topleft)
            if ha > 0.5:
                rich_text(tc, surf, hr.x + 14 * s, hr.y + (hr.h - tc.fonts.get("label", 13 * s).get_height()) / 2, txt,
                          s, px=13, color=TEXT)

    @staticmethod
    def _pad_icon(surf, c, s, col) -> None:
        x, y = c
        r = pygame.Rect(0, 0, int(15 * s), int(9 * s))
        r.center = (int(x), int(y))
        pygame.draw.rect(surf, col, r, border_radius=int(4 * s))
        pygame.draw.circle(surf, NAVY_DEEP, (r.x + int(4 * s), r.centery), max(1, int(1.5 * s)))
        pygame.draw.circle(surf, NAVY_DEEP, (r.right - int(4 * s), r.centery), max(1, int(1.5 * s)))

    def _pad(self, surf, tc, rect: pygame.Rect, s: float, pad) -> None:
        b = (pad.buttons if pad is not None else {}) or {}
        cx, cy = rect.centerx, rect.y + int(58 * s)
        body = (52, 62, 74)
        hi = (82, 94, 108)
        # body: two grips + bridge
        for sx in (-1, 1):
            blit_disc(surf, (cx + sx * 62 * s, cy + 10 * s), 30 * s, body)
        br = pygame.Rect(0, 0, int(140 * s), int(56 * s))
        br.center = (cx, cy - 2 * s)
        pygame.draw.rect(surf, body, br, border_radius=int(22 * s))
        # bumpers + triggers
        for sx, nb, nt in ((-1, "LB", "lt"), (1, "RB", "rt")):
            bx = cx + sx * 62 * s
            r = pygame.Rect(0, 0, int(40 * s), int(8 * s))
            r.center = (int(bx), int(cy - 36 * s))
            on = bool(b.get(nb))
            pygame.draw.rect(surf, GOLD if on else hi, r, border_radius=int(4 * s))
            tv = float(getattr(pad, nt, 0.0)) if pad is not None else 0.0
            tr = pygame.Rect(0, 0, int(26 * s), int(6 * s))
            tr.center = (int(bx), int(cy - 46 * s))
            pygame.draw.rect(surf, (30, 36, 44), tr, border_radius=int(3 * s))
            if tv > 0.02:
                fr = tr.copy()
                fr.w = max(2, int(tr.w * tv))
                pygame.draw.rect(surf, AMBER, fr, border_radius=int(3 * s))
        # sticks
        for (ox, oy), ax, ay, nb in (((-50, -6), "lx", "ly", "LS"), ((24, 16), "rx", "ry", "RS")):
            px, py = cx + ox * s, cy + oy * s
            blit_disc(surf, (px, py), 13 * s, (24, 30, 38), ring=hi, ring_w=1.5 * s)
            vx = float(getattr(pad, ax, 0.0)) if pad is not None else 0.0
            vy = float(getattr(pad, ay, 0.0)) if pad is not None else 0.0
            on = bool(b.get(nb))
            blit_disc(surf, (px + vx * 7 * s, py - vy * 7 * s), 7.5 * s, GOLD if (on or abs(vx) + abs(vy) > 0.15) else (150, 160, 172))
        # d-pad
        dx, dy = cx - 24 * s, cy + 16 * s
        for name, (ux, uy) in (("DPAD_UP", (0, -1)), ("DPAD_DOWN", (0, 1)), ("DPAD_LEFT", (-1, 0)), ("DPAD_RIGHT", (1, 0))):
            r = pygame.Rect(0, 0, int(8 * s), int(8 * s))
            r.center = (int(dx + ux * 8 * s), int(dy + uy * 8 * s))
            pygame.draw.rect(surf, GOLD if b.get(name) else hi, r, border_radius=int(2 * s))
        # face buttons
        fx, fy = cx + 50 * s, cy - 6 * s
        for name, (ux, uy) in (("Y", (0, -1)), ("A", (0, 1)), ("X", (-1, 0)), ("B", (1, 0))):
            col = PAD_COLORS[name]
            on = bool(b.get(name))
            p = (fx + ux * 11 * s, fy + uy * 11 * s)
            if on:
                g = glow(14 * s, col, 200)
                surf.blit(g, g.get_rect(center=(int(p[0]), int(p[1]))))
            blit_disc(surf, p, 5.5 * s, col if on else lerp_col(col, body, 0.55))
        # start/back
        for sx, name in ((-1, "BACK"), (1, "START")):
            r = pygame.Rect(0, 0, int(9 * s), int(5 * s))
            r.center = (int(cx + sx * 12 * s), int(cy - 12 * s))
            pygame.draw.rect(surf, GOLD if b.get(name) else hi, r, border_radius=int(2 * s))


# =============================================================================== 3D overlays
def draw_ir_beams(surf, offset, beams_px: Sequence[Tuple[Tuple[float, float], Tuple[float, float], bool]], s: float,
                  cones: Sequence[Tuple[Sequence[Tuple[float, float]], bool]] = ()) -> None:
    """beams_px: [((x0,y0), (x1,y1), detected)] already projected (pixels of the 3D view);
    cones: [(polygon, detected)] translucent sensor cones drawn underneath."""
    ox, oy = offset
    W, H = surf.get_size()
    for poly, det in cones:
        if len(poly) < 3:
            continue
        xs = [p[0] + ox for p in poly]
        ys = [p[1] + oy for p in poly]
        x0, y0 = max(0, int(min(xs)) - 2), max(0, int(min(ys)) - 2)
        x1, y1 = min(W, int(max(xs)) + 3), min(H, int(max(ys)) + 3)
        if x1 - x0 < 2 or y1 - y0 < 2 or (x1 - x0) * (y1 - y0) > W * H * 0.25:
            continue
        layer = pygame.Surface((x1 - x0, y1 - y0), pygame.SRCALPHA)
        col = (255, 80, 64, 70) if det else (80, 240, 150, 46)
        pygame.draw.polygon(layer, col, [(x - x0, y - y0) for x, y in zip(xs, ys)])
        surf.blit(layer, (x0, y0))
    for (p0, p1, det) in beams_px:
        a = (p0[0] + ox, p0[1] + oy)
        b = (p1[0] + ox, p1[1] + oy)
        if isinstance(det, str):          # hidden behind the robot: dotted "x-ray" line
            col = (255, 120, 110) if det == "hidden-det" else (120, 236, 170)
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            n = int(L / max(4.0, 6 * s))
            for i in range(n + 1):
                t = i / max(1, n)
                blit_disc(surf, (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t), max(0.9, 1.15 * s), col)
            continue
        col = (255, 82, 70) if det else (90, 236, 150)
        dark = (60, 16, 14) if det else (10, 60, 34)
        thick_aaline(surf, dark, a, b, max(2.5, 4.2 * s))
        thick_aaline(surf, col, a, b, max(1.4, 2.2 * s))
        if det:
            g = glow(16 * s, (255, 90, 70), 190)
            surf.blit(g, g.get_rect(center=(int(b[0]), int(b[1]))))
            blit_disc(surf, b, 3.6 * s, (255, 236, 220))
        else:
            blit_disc(surf, b, 2.0 * s, col)


def draw_trail(surf, offset, xy: np.ndarray, vis: np.ndarray, s: float) -> None:
    """Projected trail polyline; older segments dimmer. xy (N,2) pixels, vis (N,) bool."""
    n = len(xy)
    if n < 2:
        return
    ox, oy = offset
    w = max(2, int(round(2.6 * s)))
    chunks = 4
    for c in range(chunks):
        i0 = c * n // chunks
        i1 = min(n, (c + 1) * n // chunks + 1)
        t = (c + 1) / chunks
        col = lerp_col((70, 62, 40), (246, 206, 112), t)
        run: List[Tuple[float, float]] = []
        for i in range(i0, i1):
            if vis[i]:
                run.append((xy[i, 0] + ox, xy[i, 1] + oy))
            else:
                if len(run) > 1:
                    pygame.draw.lines(surf, col, False, run, w)
                run = []
        if len(run) > 1:
            pygame.draw.lines(surf, col, False, run, w)


# =============================================================================== menu
@dataclass
class MenuItem:
    label: str
    kind: str = "action"            # action | toggle | choice | slider | page | info
    key: str = ""
    get: Optional[Callable[[], Any]] = None
    options: Sequence[Tuple[Any, str]] = ()
    hint: str = ""
    danger: bool = False
    enabled: bool = True


@dataclass
class MenuPage:
    title: str
    items: List[MenuItem]
    subtitle: str = ""
    focus: int = 0


class Menu:
    """Pause menu. The simulator builds pages and gets callbacks:
    ``on_action(key)``, ``on_change(key, value)``, ``on_page(name)``."""

    def __init__(self, on_action, on_change, sound=None):
        self.on_action = on_action
        self.on_change = on_change
        self.sound = sound
        self.stack: List[MenuPage] = []
        self.rects: List[Tuple[pygame.Rect, int]] = []
        self.backdrop: Optional[pygame.Surface] = None
        self.t_open = time.perf_counter()
        self.info_lines: List[str] = []
        self.help_tables: Optional[Tuple] = None

    @property
    def open(self) -> bool:
        return bool(self.stack)

    @property
    def page(self) -> Optional[MenuPage]:
        return self.stack[-1] if self.stack else None

    def push(self, page: MenuPage) -> None:
        self.stack.append(page)
        page.focus = self._next_enabled(page, page.focus, 0)

    def pop(self) -> bool:
        if self.stack:
            self.stack.pop()
        return bool(self.stack)

    def close(self) -> None:
        self.stack.clear()
        self.backdrop = None

    def _ui(self, name) -> None:
        if self.sound is not None:
            try:
                self.sound.ui(name)
            except Exception:
                pass

    @staticmethod
    def _next_enabled(page, i, d) -> int:
        n = len(page.items)
        if n == 0:
            return 0
        i = max(0, min(n - 1, i))
        for _ in range(n):
            it = page.items[i]
            if it.enabled and it.kind != "info":
                return i
            i = (i + (d or 1)) % n
        return i

    def _value(self, it: MenuItem):
        try:
            return it.get() if it.get else None
        except Exception:
            return None

    def _adjust(self, it: MenuItem, d: int) -> None:
        v = self._value(it)
        if it.kind == "toggle":
            self.on_change(it.key, not bool(v))
            self._ui("toggle_on" if not v else "toggle_off")
        elif it.kind == "choice" and it.options:
            vals = [o[0] for o in it.options]
            k = vals.index(v) if v in vals else 0
            self.on_change(it.key, vals[(k + d) % len(vals)])
            self._ui("move")
        elif it.kind == "slider":
            nv = round(max(0.0, min(1.0, float(v or 0.0) + 0.05 * d)), 2)
            self.on_change(it.key, nv)
            self._ui("slider")

    def activate(self, idx: int) -> None:
        page = self.page
        if page is None or not (0 <= idx < len(page.items)):
            return
        it = page.items[idx]
        if not it.enabled or it.kind == "info":
            self._ui("error")
            return
        if it.kind in ("toggle", "choice"):
            self._adjust(it, 1)
        elif it.kind == "slider":
            self._adjust(it, 1)
        else:
            self._ui("select")
            self.on_action(it.key)

    def handle(self, cmds: Sequence[str], events: Sequence[Any]) -> None:
        page = self.page
        if page is None:
            return
        for c in cmds:
            page = self.page
            if page is None:
                return
            if c == "up":
                page.focus = self._next_enabled(page, (page.focus - 1) % len(page.items), -1)
                self._ui("move")
            elif c == "down":
                page.focus = self._next_enabled(page, (page.focus + 1) % len(page.items), 1)
                self._ui("move")
            elif c in ("left", "right"):
                it = page.items[page.focus]
                if it.kind in ("toggle", "choice", "slider"):
                    self._adjust(it, -1 if c == "left" else 1)
            elif c == "accept":
                self.activate(page.focus)
            elif c in ("back", "start"):
                self._ui("back")
                if c == "start" or len(self.stack) <= 1:
                    self.on_action("resume")
                else:
                    self.pop()
        for ev in events:
            t = getattr(ev, "type", None)
            if t == pygame.MOUSEMOTION:
                for r, i in self.rects:
                    if r.collidepoint(ev.pos) and self.page and self.page.focus != i:
                        it = self.page.items[i]
                        if it.enabled and it.kind != "info":
                            self.page.focus = i
                            self._ui("move")
            elif t == pygame.MOUSEBUTTONDOWN and getattr(ev, "button", 0) in (1, 3):
                for r, i in self.rects:
                    if r.collidepoint(ev.pos):
                        it = self.page.items[i]
                        if it.kind == "slider":
                            rel = (ev.pos[0] - (r.right - r.w * 0.42)) / (r.w * 0.38)
                            if 0 <= rel <= 1.05:
                                self.on_change(it.key, round(max(0.0, min(1.0, rel)), 2))
                                self._ui("slider")
                                break
                        if ev.button == 3 and it.kind in ("choice", "slider"):
                            self._adjust(it, -1)
                        else:
                            self.activate(i)
                        break
            elif t == pygame.MOUSEWHEEL and self.page:
                it = self.page.items[self.page.focus]
                if it.kind in ("choice", "slider"):
                    self._adjust(it, 1 if ev.y > 0 else -1)

    # -------------------------------------------------------------------- drawing
    def draw(self, surf, tc: TextCache, s: float, *, header: str, subheader: str, side=None) -> None:
        w, h = surf.get_size()
        if self.backdrop is not None:
            surf.blit(self.backdrop, (0, 0))
        page = self.page
        if page is None:
            return
        age = time.perf_counter() - self.t_open
        slide = (1 - _ease(age / 0.22)) * 40 * s
        W = int(min(560 * s, w * 0.46))
        x0 = int(70 * s - slide)
        y = int(max(60 * s, h * 0.10))
        tc.blit(surf, header, "label", 14 * s, GOLD_SOFT, (x0, y), tracking=int(round(2.0 * s)))
        y += int(22 * s)
        tc.blit(surf, page.title, "black", 40 * s, WHITE, (x0, y))
        y += int(56 * s)
        if page.subtitle or subheader:
            tc.blit(surf, page.subtitle or subheader, "body", 15 * s, MUTED, (x0, y))
            y += int(34 * s)
        pygame.draw.rect(surf, GOLD, (x0, y, int(56 * s), max(2, int(3 * s))))
        y += int(18 * s)
        self.rects = []
        row_h = int(46 * s)
        avail = h - y - int(70 * s)
        n = len(page.items)
        if n * row_h > avail:
            row_h = max(int(32 * s), avail // max(1, n))
        for i, it in enumerate(page.items):
            r = pygame.Rect(x0 - int(16 * s), y, W, row_h - int(4 * s))
            focused = i == page.focus
            if it.kind == "info":
                tc.blit(surf, it.label, "body", 14 * s, DIM, (x0, r.centery), "midleft")
                y += row_h
                continue
            if focused:
                surf.blit(rounded_surface(r.w, r.h, int(10 * s), (212, 166, 74, 38), (212, 166, 74, 150), 1), r.topleft)
                pygame.draw.rect(surf, GOLD, (r.x, r.y + int(8 * s), max(3, int(4 * s)), r.h - int(16 * s)),
                                 border_radius=int(2 * s))
            col = WHITE if it.enabled else DIM
            if it.danger:
                col = (255, 150, 140) if it.enabled else DIM
            fpx = 20 * s if row_h >= 40 * s else 17 * s
            tc.blit(surf, it.label, "label", fpx, col if focused else lerp_col(col, (0, 0, 0), 0.12),
                    (x0 + int(10 * s), r.centery), "midleft")
            rx = r.right - int(16 * s)
            v = self._value(it)
            if it.kind == "toggle":
                self._toggle(surf, (rx, r.centery), bool(v), s)
            elif it.kind == "choice":
                lab = next((o[1] for o in it.options if o[0] == v), str(v))
                tr = tc.blit(surf, lab, "label", 17 * s, GOLD_SOFT if focused else TEXT, (rx - int(20 * s), r.centery), "midright")
                if focused:
                    tc.blit(surf, "‹", "label", 20 * s, GOLD, (tr.x - int(10 * s), r.centery - 1 * s), "midright")
                    tc.blit(surf, "›", "label", 20 * s, GOLD, (rx, r.centery - 1 * s), "midright")
            elif it.kind == "slider":
                self._slider(surf, tc, r, float(v or 0.0), s, focused)
            elif it.kind == "page":
                tc.blit(surf, "›", "label", 22 * s, GOLD if focused else MUTED, (rx, r.centery - 1 * s), "midright")
            self.rects.append((r, i))
            y += row_h
        # hint line at the bottom
        hint = page.items[page.focus].hint if page.items else ""
        foot = "[A] select   [B] back   ‹ › change   [START] resume"
        rich_text(tc, surf, x0, h - int(56 * s), foot, s, px=13, color=MUTED)
        if hint:
            tc.blit(surf, hint, "body", 14 * s, (190, 200, 210), (x0, h - int(84 * s)))
        if side is not None:
            side(pygame.Rect(x0 + W + int(60 * s), int(max(60 * s, h * 0.10)), w - (x0 + W + int(130 * s)),
                             h - int(max(60 * s, h * 0.10)) - int(110 * s)))

    @staticmethod
    def _toggle(surf, right_center, on: bool, s: float) -> None:
        W, H = int(46 * s), int(24 * s)
        r = pygame.Rect(0, 0, W, H)
        r.midright = right_center
        surf.blit(rounded_surface(W, H, H // 2, (76, 176, 116) if on else (60, 70, 82)), r.topleft)
        kx = r.right - H // 2 if on else r.x + H // 2
        blit_disc(surf, (kx, r.centery), H / 2 - 3 * s, WHITE)

    @staticmethod
    def _slider(surf, tc, r: pygame.Rect, v: float, s: float, focused: bool) -> None:
        bw = int(r.w * 0.38)
        bx = r.right - int(r.w * 0.42)
        by = r.centery
        track = pygame.Rect(bx, by - int(3 * s), bw, max(4, int(6 * s)))
        pygame.draw.rect(surf, (40, 50, 60), track, border_radius=track.h // 2)
        f = track.copy()
        f.w = max(track.h, int(bw * v))
        pygame.draw.rect(surf, GOLD if focused else (170, 140, 80), f, border_radius=track.h // 2)
        blit_disc(surf, (bx + bw * v, by), 9 * s, WHITE)
        tc.blit(surf, f"{v * 100:.0f}%", "num", 15 * s, TEXT, (bx - int(12 * s), by), "midright")


def make_backdrop(frame: pygame.Surface, darken: int = 150) -> pygame.Surface:
    """Blurred + darkened copy of the last frame for menus/dialogs."""
    w, h = frame.get_size()
    small = pygame.transform.smoothscale(frame, (max(1, w // 6), max(1, h // 6)))
    try:
        small = pygame.transform.gaussian_blur(small, 4)
    except Exception:
        pass
    big = pygame.transform.smoothscale(small, (w, h))
    shade = pygame.Surface((w, h), pygame.SRCALPHA)
    # left side darker (menu column), gradient to the right
    for x in range(0, w, 8):
        t = x / max(1, w)
        a = int(darken + (210 - darken) * max(0.0, 1.0 - t * 1.6))
        pygame.draw.rect(shade, (10, 15, 22, a), (x, 0, 8, h))
    big.blit(shade, (0, 0))
    return big.convert() if pygame.display.get_surface() else big


# =============================================================================== alert dialog
class AlertDialog:
    def __init__(self, title: str, lines: Sequence[str], buttons: Sequence[Tuple[str, str]], *, color=RED,
                 icon: str = "!", footer: str = ""):
        self.title = title
        self.lines = list(lines)
        self.buttons = list(buttons)          # (key, label)
        self.color = color
        self.icon = icon
        self.footer = footer
        self.focus = 0
        self.t0 = time.perf_counter()
        self.rects: List[Tuple[pygame.Rect, int]] = []

    def handle(self, cmds, events) -> Optional[str]:
        for c in cmds:
            if c in ("left", "up"):
                self.focus = (self.focus - 1) % len(self.buttons)
            elif c in ("right", "down"):
                self.focus = (self.focus + 1) % len(self.buttons)
            elif c == "accept":
                return self.buttons[self.focus][0]
        for ev in events:
            if getattr(ev, "type", None) == pygame.MOUSEMOTION:
                for r, i in self.rects:
                    if r.collidepoint(ev.pos):
                        self.focus = i
            elif getattr(ev, "type", None) == pygame.MOUSEBUTTONDOWN and getattr(ev, "button", 0) == 1:
                for r, i in self.rects:
                    if r.collidepoint(ev.pos):
                        return self.buttons[i][0]
        return None

    def draw(self, surf, tc: TextCache, s: float, extra: Optional[Callable] = None) -> None:
        w, h = surf.get_size()
        age = time.perf_counter() - self.t0
        k = _ease(age / 0.3)
        W = int(min(860 * s, w - 80 * s))
        body_px = 16 * s
        lh = int(25 * s)
        # wrap lines
        font = tc.fonts.get("body", body_px)
        wrapped: List[str] = []
        for ln in self.lines:
            if not ln:
                wrapped.append("")
                continue
            words = ln.split(" ")
            cur = ""
            for wd in words:
                t = (cur + " " + wd).strip()
                if font.size(t)[0] > W - 80 * s and cur:
                    wrapped.append(cur)
                    cur = wd
                else:
                    cur = t
            wrapped.append(cur)
        extra_h = int(140 * s) if extra is not None else 0
        foot_lines: List[str] = []
        if self.footer:
            ff = tc.fonts.get("body", 12.5 * s)
            cur = ""
            for wd in self.footer.split(" "):
                t = (cur + " " + wd).strip()
                if ff.size(t)[0] > W - 80 * s and cur:
                    foot_lines.append(cur)
                    cur = wd
                else:
                    cur = t
            if cur:
                foot_lines.append(cur)
        H = int(96 * s + len(wrapped) * lh + extra_h + len(foot_lines) * 18 * s + 86 * s)
        r = pygame.Rect(0, 0, W, H)
        r.center = (w // 2, int(h // 2 + (1 - k) * 30 * s))
        surf.blit(rounded_surface(W, H, int(18 * s), (16, 22, 30, 246), (*self.color, 200), max(1, int(2 * s))), r.topleft)
        band = pygame.Rect(r.x, r.y, W, int(74 * s))
        surf.blit(rounded_surface(W, band.h, int(18 * s), (*lerp_col(self.color, (20, 20, 20), 0.55), 255)), band.topleft)
        pygame.draw.rect(surf, (16, 22, 30), (r.x, band.bottom - int(18 * s), W, int(18 * s)))
        pygame.draw.line(surf, self.color, (r.x + 1, band.bottom - int(18 * s)), (r.right - 2, band.bottom - int(18 * s)),
                         max(1, int(2 * s)))
        ic = (r.x + int(44 * s), r.y + int(30 * s))
        if int(age * 2.5) % 2 == 0 or age > 3:
            g = glow(30 * s, self.color, 180)
            surf.blit(g, g.get_rect(center=ic))
        blit_disc(surf, ic, 17 * s, self.color)
        tc.blit(surf, self.icon, "black", 22 * s, WHITE, (ic[0], ic[1] + 1 * s), "center")
        tc.blit(surf, self.title, "black", 25 * s, WHITE, (r.x + int(76 * s), r.y + int(14 * s)))
        y = band.bottom - int(4 * s)
        for ln in wrapped:
            if ln.startswith("**"):
                tc.blit(surf, ln.strip("*"), "label", body_px, GOLD_SOFT, (r.x + int(40 * s), y))
            else:
                tc.blit(surf, ln, "body", body_px, TEXT, (r.x + int(40 * s), y))
            y += lh
        if extra is not None:
            extra(pygame.Rect(r.x + int(40 * s), y + int(6 * s), W - int(80 * s), extra_h - int(16 * s)))
            y += extra_h
        for ln in foot_lines:
            tc.blit(surf, ln, "body", 12.5 * s, DIM, (r.x + int(40 * s), y))
            y += int(18 * s)
        # buttons
        self.rects = []
        bx = r.right - int(36 * s)
        by = r.bottom - int(66 * s)
        for i in reversed(range(len(self.buttons))):
            key, lab = self.buttons[i]
            tw, _ = tc.size_of(lab, "label", 16 * s)
            br = pygame.Rect(0, 0, int(tw + 44 * s), int(42 * s))
            br.topright = (bx, by)
            f = i == self.focus
            fill = (*GOLD, 255) if f else (40, 52, 64, 255)
            surf.blit(rounded_surface(br.w, br.h, br.h // 2, fill, (255, 255, 255, 60) if not f else None), br.topleft)
            tc.blit(surf, lab, "label", 16 * s, NAVY_DEEP if f else WHITE, br.center, "center")
            self.rects.append((br, i))
            bx = br.x - int(14 * s)


# =============================================================================== failure card
def draw_temp_chart(surf, tc: TextCache, r: pygame.Rect, s: float, hist: Sequence[Tuple[float, float]],
                    t_fail: float = 120.0, band=(110.0, 130.0), horizon_s: Optional[float] = None) -> None:
    """Temperature vs model time (min). hist = [(model_s, temp_c)]."""
    pygame.draw.rect(surf, (10, 15, 20), r, border_radius=int(6 * s))
    tmin, tmax = 25.0, 135.0

    def ty(T):
        return r.bottom - 6 * s - (T - tmin) / (tmax - tmin) * (r.h - 12 * s)

    tb = pygame.Rect(r.x + 2, int(ty(band[1])), r.w - 4, int(ty(band[0]) - ty(band[1])))
    bs = pygame.Surface(tb.size, pygame.SRCALPHA)
    bs.fill((232, 84, 76, 46))
    surf.blit(bs, tb.topleft)
    yf = ty(t_fail)
    for x in range(r.x + 4, r.right - 4, int(10 * s)):
        pygame.draw.line(surf, (232, 84, 76), (x, yf), (min(x + 5 * s, r.right - 4), yf), max(1, int(1.5 * s)))
    tc.blit(surf, f"failure {t_fail:.0f} °C", "label", 10.5 * s, (255, 140, 130), (r.right - 6 * s, yf - 2 * s), "bottomright")
    for T in (40, 70, 100):
        yy = ty(T)
        pygame.draw.line(surf, (40, 50, 60), (r.x + 4, yy), (r.right - 4, yy), 1)
        tc.blit(surf, f"{T}°", "num", 10 * s, DIM, (r.x + 5 * s, yy - 1 * s), "bottomleft")
    if len(hist) < 2:
        return
    tmax_s = max(hist[-1][0], horizon_s or 0.0, 60.0)
    pts = [(r.x + 4 + (t / tmax_s) * (r.w - 8), ty(T)) for t, T in hist[:: max(1, len(hist) // 300)]]
    pts.append((r.x + 4 + (hist[-1][0] / tmax_s) * (r.w - 8), ty(hist[-1][1])))
    T = hist[-1][1]
    col = GREEN if T < 70 else AMBER if T < 90 else (240, 132, 60) if T < 110 else RED
    pygame.draw.lines(surf, col, False, pts, max(2, int(2.4 * s)))
    blit_disc(surf, pts[-1], 4 * s, col)
    tc.blit(surf, f"model time {tmax_s / 60:.0f} min", "body", 10 * s, DIM, (r.right - 6 * s, r.bottom - 4 * s), "bottomright")


def draw_failure_card(surf, tc: TextCache, s: float, *, temp_c: float, status: str, enclosure_label: str,
                      factor: float, model_t: float, ttf_s: float, hist, steady_c: Optional[float],
                      p_loss_w: float, failed: bool, bottom: int, peak_c: Optional[float] = None,
                      title: str = "FAILURE SCENARIO  ·  BUCK CONVERTER THERMAL MODEL",
                      t_fail: float = 120.0, cx: Optional[int] = None) -> pygame.Rect:
    w, h = surf.get_size()
    W, H = int(640 * s), int(196 * s)
    r = pygame.Rect(0, 0, W, H)
    r.midbottom = (w // 2 if cx is None else int(cx), bottom)
    r.x = max(int(8 * s), r.x)
    bcol = BUCK_COLORS.get(status, MUTED)
    draw_panel(surf, r, s, fill=(18, 25, 33, 222))
    pygame.draw.rect(surf, bcol, (r.x, r.y + int(14 * s), max(3, int(4 * s)), r.h - int(28 * s)), border_radius=int(2 * s))
    x = r.x + int(18 * s)
    tc.blit(surf, title, "label", 12.5 * s, GOLD_SOFT, (x, r.y + 10 * s),
            tracking=int(round(1.0 * s)))
    tc.blit(surf, "MODEL ESTIMATE · not a measurement", "label", 11 * s, (255, 170, 150), (r.right - 16 * s, r.y + 11 * s),
            "topright")
    tc.blit(surf, f"{temp_c:.0f} °C", "num", 46 * s, bcol if status != "OK" else WHITE, (x, r.y + 30 * s))
    cr0 = chip(tc, surf, x, r.y + int(88 * s), status, s, fg=(14, 22, 28) if status in ("OK", "WARM") else WHITE, bg=bcol)
    if failed and peak_c is not None:
        tc.blit(surf, f"peak {peak_c:.0f} °C", "label", 13 * s, (255, 150, 140), (cr0.right + 10 * s, cr0.centery), "midleft")
    yy = r.y + int(122 * s)
    tc.blit(surf, enclosure_label, "label", 13 * s, TEXT, (x, yy))
    tc.blit(surf, f"buck loss {p_loss_w:.1f} W", "body", 12.5 * s, MUTED, (x, yy + 18 * s))
    tl = f"×{factor:.0f} time-lapse · model time {fmt_time(model_t)}"
    tc.blit(surf, tl, "body", 12.5 * s, MUTED, (x, yy + 36 * s))
    if failed:
        pred = "SERVO RAIL LOST"
        pc = RED
    elif math.isfinite(ttf_s):
        pred = f"est. failure in {ttf_s / 60:.0f} min (model time)" if ttf_s > 90 else f"est. failure in {ttf_s:.0f} s (model time)"
        pc = AMBER
    else:
        pred = f"stays safe · steady ≈ {steady_c:.0f} °C (est.)" if steady_c is not None else "stays below failure"
        pc = GREEN
    cw = int(380 * s)
    cr = pygame.Rect(r.right - cw - int(16 * s), r.y + int(34 * s), cw, int(122 * s))
    draw_temp_chart(surf, tc, cr, s, hist, t_fail=t_fail)
    tc.blit(surf, pred, "label", 13 * s, pc, (cr.x, r.bottom - 32 * s))
    rich_text(tc, surf, cr.right - rich_text(tc, surf, 0, 0, "[DPAD] ‹ › time-lapse", s, px=11.5, measure_only=True),
              r.bottom - 31 * s, "[DPAD] ‹ › time-lapse", s, px=11.5, color=DIM)
    return r


# =============================================================================== loading screen
def draw_loading(surf, tc: TextCache, s: float, *, title: str, tagline: str, description: str, stage: str,
                 progress: float, t: float, background: Optional[pygame.Surface] = None, accent=GOLD) -> None:
    w, h = surf.get_size()
    if background is not None:
        surf.blit(background, (0, 0))
    else:
        surf.fill(NAVY_DEEP)
        # soft vertical gradient
        for y in range(0, h, 6):
            k = y / h
            pygame.draw.rect(surf, lerp_col((24, 33, 42), (12, 17, 23), k), (0, y, w, 6))
    x = int(90 * s)
    y = int(h * 0.58)
    tc.blit(surf, "LOADING WORLD  ·  SIMULATED TEST ENVIRONMENT", "label", 14 * s, GOLD_SOFT, (x, y),
            tracking=int(round(2.0 * s)))
    tc.blit(surf, title, "black", 60 * s, WHITE, (x, y + 24 * s))
    if tagline:
        tc.blit(surf, tagline, "label", 20 * s, (220, 226, 232), (x, y + 104 * s))
    if description:
        font = tc.fonts.get("body", 15 * s)
        maxw = min(int(900 * s), w - 2 * x)
        words, cur, lines = description.split(), "", []
        for wd in words:
            tt = (cur + " " + wd).strip()
            if font.size(tt)[0] > maxw and cur:
                lines.append(cur)
                cur = wd
            else:
                cur = tt
        if cur:
            lines.append(cur)
        for i, ln in enumerate(lines[:3]):
            tc.blit(surf, ln, "body", 15 * s, MUTED, (x, y + 140 * s + i * 22 * s))
    # progress bar
    bw = min(int(900 * s), w - 2 * x)
    by = h - int(110 * s)
    bar = pygame.Rect(x, by, bw, max(4, int(6 * s)))
    pygame.draw.rect(surf, (40, 50, 62), bar, border_radius=bar.h // 2)
    p = max(0.0, min(1.0, progress))
    f = bar.copy()
    f.w = max(bar.h, int(bw * p))
    pygame.draw.rect(surf, accent, f, border_radius=bar.h // 2)
    # shimmer
    sx = bar.x + ((t * 0.6) % 1.0) * f.w
    g = glow(18 * s, (255, 240, 200), 120)
    surf.blit(g, g.get_rect(center=(int(sx), bar.centery)))
    tc.blit(surf, stage, "label", 15 * s, TEXT, (x, by - 30 * s))
    tc.blit(surf, f"{p * 100:.0f}%", "num", 15 * s, MUTED, (bar.right, by - 30 * s), "topright")
    # spinner
    cx, cy = bar.right + int(34 * s), bar.centery
    for i in range(10):
        a = t * 5 + i * (2 * math.pi / 10)
        al = int(40 + 200 * (i / 10))
        blit_disc(surf, (cx + math.cos(a) * 16 * s, cy + math.sin(a) * 16 * s), 3 * s, lerp_col((40, 50, 60), accent, al / 255))
    tc.blit(surf, "SIMULATION  ·  digital twin", "label", 13 * s, (200, 190, 160), (w - int(40 * s), h - int(40 * s)),
            "bottomright", tracking=int(round(1.2 * s)))
