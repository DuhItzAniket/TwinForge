"""TwinForge main menu (pygame): the platform launcher of the robotics digital-twin studio.

Screens: main menu (active project, Simulate with the world carousel, mode and
quality, then the tools), Robot Library (project cards plus roadmap cards),
Sensor Lab and Studio launchers (separate processes, with the selected robot),
Systems Analysis (actuator / power / thermal figures and the live hardware
validation report of the selected robot), Settings (Graphics / Sound /
Controls & HUD / Simulation tabs), Controller Setup (live pad, rumble,
learn-mapping wizard, Windows diagnostics), Help and About. A loading screen
pre-builds the world in a worker thread before ``run_simulator`` takes over the
window.

Fully navigable with a gamepad (D-pad / left stick + A/B, LB/RB), the keyboard
(arrows, Enter, Esc, Tab) and the mouse. Every interaction plays a UI sound
through the shared :class:`hexapod_twin.audio.AudioEngine` (``settings.audio``).

Background: the focused world's hero render (``results/worlds/<id>.png``, or the
bundled copy in ``app/assets/heroes/<id>.jpg``) with a slow ken-burns pan, a
cross-fade between worlds, drifting light motes and frosted-glass panels. A live
Filament render was not used here on purpose: Filament errors are process-fatal
and the simulator needs the GPU context right after, so the menu stays on cheap,
crash-proof 2-D drawing (about 2-4 ms per frame at 2560x1600).

Everything shown is labelled as a simulation (digital twin).

``python -m hexapod_twin.app.menu --sync-heroes`` copies the current hero renders
into ``app/assets/heroes`` (JPEG) and the systems figures into ``app/assets/figures``
so a frozen build has them without ``results/``.
"""
from __future__ import annotations

import io
import json
import logging
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pygame

from . import theme as T
from .settings import (ENCLOSURE_LABELS, ENCLOSURES, MODE_LABELS, QUALITIES, QUALITY_LABELS, Settings)

log = logging.getLogger("hexapod_twin.app.menu")

from .. import branding as B
from . import projects as PR

APP_TITLE = B.APP_NAME.upper()
APP_SUBTITLE = B.APP_SUBTITLE
APP_CREDIT = B.CREDIT
APP_TAGLINE = B.TAGLINE
FPS_CAP = 60


# =====================================================================================
# helpers
# =====================================================================================
def _paths():
    from .. import paths
    return paths


def _version() -> str:
    return B.APP_VERSION


def _play(app, name: str) -> None:
    a = getattr(app.settings, "audio", None)
    if a is not None:
        try:
            a.ui(name)
        except Exception:
            pass


def open_in_explorer(path: Path) -> bool:
    """Open a folder (or file) in the OS shell. Never raises."""
    try:
        p = Path(path)
        if not p.exists():
            return False
        if sys.platform == "win32":
            os.startfile(str(p))  # noqa: S606 (local path we built)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
        return True
    except Exception as e:
        log.warning("could not open %s: %s", path, e)
        return False


def studio_command(config: Optional[Path] = None) -> List[str]:
    """Command line that starts the Studio in a separate process (source or frozen)."""
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--studio"]
    else:
        cmd = [sys.executable, "-m", "hexapod_twin", "--studio"]
    if config is not None:
        cmd += ["--config", str(config)]
    return cmd


def sensor_lab_command(config: Optional[Path] = None, world: Optional[str] = None,
                       quality: Optional[str] = None, mode: str = "manual") -> List[str]:
    """Command line that starts the Sensor Lab in a separate process.

    Source: ``python -m hexapod_twin.sensors.lab ...``; frozen: ``TwinForge.exe --sensor-lab ...``.
    """
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--sensor-lab"]
    else:
        cmd = [sys.executable, "-m", "hexapod_twin.sensors.lab"]
    if config is not None:
        cmd += ["--config", str(config)]
    if world:
        cmd += ["--world", world]
    if quality and quality != "classic":
        cmd += ["--quality", quality]
    if mode in ("manual", "auto"):
        cmd += ["--mode", mode]
    return cmd


def hero_candidates(world_id: str) -> List[Path]:
    p = _paths()
    return [p.results_dir() / "worlds" / f"{world_id}.png",
            p.asset_path("heroes", f"{world_id}.jpg"),
            p.asset_path("heroes", f"{world_id}.png")]


def thumb_candidates(world_id: str) -> List[Path]:
    p = _paths()
    return [p.asset_path("thumbs", f"{world_id}.jpg"), p.asset_path("thumbs", f"{world_id}.png"),
            p.cache_dir() / "app" / "thumbs" / f"{world_id}.jpg"]


def sync_heroes(quality: int = 88) -> List[str]:
    """Copy results/worlds/<id>.png hero renders into app/assets/heroes/<id>.jpg (for frozen builds)."""
    from PIL import Image
    p = _paths()
    src_dir = p.results_dir() / "worlds"
    out_dir = p.asset_path("heroes")
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for src in sorted(src_dir.glob("*.png")):
        dst = out_dir / (src.stem + ".jpg")
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        im = Image.open(src).convert("RGB")
        if im.width > 1920:
            im = im.resize((1920, round(im.height * 1920 / im.width)), Image.LANCZOS)
        im.save(dst, "JPEG", quality=quality, optimize=True, progressive=True)
        done.append(dst.name)
    return done


@dataclass
class WorldEntry:
    id: str
    title: str
    tagline: str = ""
    description: str = ""
    accent: Tuple[int, int, int] = T.GOLD
    order: int = 100


def load_worlds() -> Tuple[List[WorldEntry], Dict[str, str]]:
    """Registered worlds (via ``hexapod_twin.worlds.list_worlds()``) plus load errors. Never raises."""
    entries: List[WorldEntry] = []
    errs: Dict[str, str] = {}
    try:
        from .. import worlds
        for w in worlds.list_worlds():
            acc = tuple(int(max(0, min(255, round(c * 255)))) for c in (w.accent_rgb or (0.83, 0.65, 0.29)))
            entries.append(WorldEntry(w.id, w.title, w.tagline, w.description, acc, w.order))
        errs = worlds.errors()
    except Exception as e:
        errs["registry"] = traceback.format_exc()
        log.error("world registry failed: %s", e)
    if not entries:
        entries.append(WorldEntry("arena", "Obstacle Arena (v1)", "The original 4 x 4 m IR test arena",
                                  "Fallback: the world registry could not be loaded. Simulated test environment."))
    return entries, errs


# =====================================================================================
# image loading (background thread, PIL releases the GIL for decode / resize / blur)
# =====================================================================================
class ImageLoader:
    """Decodes and resizes images off the main thread. Results are raw RGB bytes that the
    main thread turns into surfaces with ``pygame.image.frombuffer`` (fast)."""

    def __init__(self) -> None:
        self._q: "queue.Queue[tuple]" = queue.Queue()
        self._done: "queue.Queue[tuple]" = queue.Queue()
        self._pending: set = set()
        self._thread = threading.Thread(target=self._work, name="menu-image-loader", daemon=True)
        self._thread.start()

    def request(self, key: tuple, fn: Callable[[], Any]) -> None:
        if key in self._pending:
            return
        self._pending.add(key)
        self._q.put((key, fn))

    def pending(self, key: tuple) -> bool:
        return key in self._pending

    def _work(self) -> None:
        while True:
            key, fn = self._q.get()
            try:
                res = fn()
            except Exception as e:     # pragma: no cover - logged and returned as None
                log.warning("image job %s failed: %s", key, e)
                res = None
            self._done.put((key, res))

    def collect(self, max_items: int = 2) -> List[tuple]:
        out = []
        for _ in range(max_items):
            try:
                key, res = self._done.get_nowait()
            except queue.Empty:
                break
            self._pending.discard(key)
            out.append((key, res))
        return out


def _pil_cover(path: Path, w: int, h: int, blur_too: bool = True):
    """Load ``path`` and resize to *cover* (w, h); also a blurred copy for frosted glass."""
    from PIL import Image, ImageFilter
    im = Image.open(path).convert("RGB")
    sc = max(w / im.width, h / im.height)
    tw, th = max(w, int(math.ceil(im.width * sc))), max(h, int(math.ceil(im.height * sc)))
    sharp = im.resize((tw, th), Image.BICUBIC)
    blur = None
    if blur_too:
        small = im.resize((max(16, tw // 6), max(16, th // 6)), Image.BILINEAR)
        small = small.filter(ImageFilter.GaussianBlur(radius=5))
        blur = small.resize((tw, th), Image.BILINEAR).tobytes()
    return (tw, th), sharp.tobytes(), blur


def _pil_fit(path: Path, w: int, h: int):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    sc = min(w / im.width, h / im.height)
    tw, th = max(1, int(im.width * sc)), max(1, int(im.height * sc))
    return (tw, th), im.resize((tw, th), Image.LANCZOS if sc < 1 else Image.BICUBIC).tobytes()


def placeholder_art(w: int, h: int, accent: Sequence[int], title: str, seed: int = 0) -> pygame.Surface:
    """Painterly placeholder for a world without a thumbnail / hero yet."""
    surf = pygame.Surface((w, h))
    top = T.lerp_color(accent, (255, 255, 255), 0.35)
    bot = T.lerp_color(accent, T.NAVY_DEEP, 0.65)
    surf.blit(T.vertical_gradient(w, h, [(0, top + (255,)), (0.55, T.lerp_color(top, bot, 0.5) + (255,)),
                                         (1, bot + (255,))]), (0, 0))
    rnd = random.Random(hash(title) ^ seed)
    # soft rolling hills
    for layer in range(3):
        col = T.lerp_color(accent, T.NAVY_DEEP, 0.35 + 0.18 * layer)
        base = h * (0.55 + 0.12 * layer)
        amp = h * (0.08 - 0.02 * layer)
        ph = rnd.random() * 6.28
        pts = [(0, h)]
        for x in range(0, w + 8, 8):
            pts.append((x, base + amp * math.sin(x / w * 6.0 + ph) + amp * 0.4 * math.sin(x / w * 13 + ph * 2)))
        pts.append((w, h))
        pygame.draw.polygon(surf, col, pts)
    # sun glow
    T.aa_circle(surf, (255, 246, 220, 70), (w * 0.78, h * 0.26), h * 0.16)
    T.aa_circle(surf, (255, 250, 236, 150), (w * 0.78, h * 0.26), h * 0.07)
    return surf


# =====================================================================================
# backdrop: ken-burns hero, cross-fade, motes, overlays
# =====================================================================================
class Backdrop:
    COVER = 1.12          # cover scale so the pan has room

    def __init__(self, loader: ImageLoader) -> None:
        self.loader = loader
        self.world: Optional[WorldEntry] = None
        self.cur: Optional[Tuple[pygame.Surface, Optional[pygame.Surface]]] = None
        self.prev: Optional[Tuple[pygame.Surface, Optional[pygame.Surface]]] = None
        self.fade = 1.0
        self.cache: "Dict[tuple, Tuple[pygame.Surface, Optional[pygame.Surface]]]" = {}
        self.order: List[tuple] = []
        self.t = random.random() * 100
        self.size = (0, 0)
        self.offset = (0, 0)
        self.motes = [self._new_mote(True) for _ in range(26)]
        self._sprites: Dict[int, pygame.Surface] = {}
        self.dim = 0.0          # extra darkening for sub-screens (animated)
        self.dim_target = 0.0

    # ---------------------------------------------------------------- loading
    def _key(self, wid: str) -> tuple:
        w, h = self.size
        return ("hero", wid, int(w * self.COVER), int(h * self.COVER))

    def set_world(self, world: WorldEntry, size: Tuple[int, int], instant: bool = False) -> None:
        if size != self.size:
            self.size = size
            self.cache.clear()
            self.order.clear()
            self.cur = None
            self.prev = None
        if self.world is not None and world.id == self.world.id and self.cur is not None:
            return
        self.world = world
        key = self._key(world.id)
        if key in self.cache:
            self._show(self.cache[key], instant)
        else:
            self._request(world)
            if instant or self.cur is None:
                # placeholder until the real image arrives
                ph = placeholder_art(key[2], key[3], world.accent, world.title)
                self._show((ph, None), True)

    def _request(self, world: WorldEntry) -> None:
        key = self._key(world.id)
        path = next((p for p in hero_candidates(world.id) if p.is_file()), None)
        if path is None:
            th = next((p for p in thumb_candidates(world.id) if p.is_file()), None)
            path = th
        if path is None:
            surf = placeholder_art(key[2], key[3], world.accent, world.title)
            self._store(key, (surf, None))
            return
        self.loader.request(key, lambda p=path, k=key: _pil_cover(p, k[2], k[3]))

    def prefetch(self, world: WorldEntry) -> None:
        key = self._key(world.id)
        if key not in self.cache and not self.loader.pending(key):
            self._request(world)

    def _store(self, key, pair):
        self.cache[key] = pair
        if key in self.order:
            self.order.remove(key)
        self.order.append(key)
        while len(self.order) > 4:
            old = self.order.pop(0)
            if self.cur is not self.cache.get(old):
                self.cache.pop(old, None)
        if self.world is not None and key == self._key(self.world.id):
            self._show(pair, False)

    def on_loaded(self, key, res) -> None:
        if res is None or key[0] != "hero" or (key[2], key[3]) != (int(self.size[0] * self.COVER),
                                                                    int(self.size[1] * self.COVER)):
            return
        (tw, th), sharp, blur = res
        s1 = pygame.image.frombuffer(sharp, (tw, th), "RGB").convert()
        s2 = pygame.image.frombuffer(blur, (tw, th), "RGB").convert() if blur else None
        self._store(key, (s1, s2))

    def _show(self, pair, instant: bool) -> None:
        if pair is self.cur:
            return
        self.prev = None if instant else self.cur
        self.cur = pair
        self.fade = 1.0 if instant or self.prev is None else 0.0

    # ---------------------------------------------------------------- motes
    def _new_mote(self, anywhere: bool) -> list:
        return [random.random(), random.random() if anywhere else 1.05, 0.5 + random.random() * 1.6,
                0.004 + random.random() * 0.012, random.random() * 6.28, 0.25 + random.random() * 0.75]

    def _sprite(self, r: int) -> pygame.Surface:
        """Soft warm glow dot (per-pixel alpha, smooth falloff)."""
        s = self._sprites.get(r)
        if s is None:
            n = 2 * r
            big = pygame.Surface((n * 2, n * 2), pygame.SRCALPHA)
            for i in range(n, 0, -1):
                u = i / n
                a = int(150 * (1 - u) ** 2.2)
                if a > 0:
                    pygame.draw.circle(big, (255, 238, 200, a), (n, n), i)
            s = pygame.transform.smoothscale(big, (n, n))
            self._sprites[r] = s
        return s

    # ---------------------------------------------------------------- per frame
    def update(self, dt: float) -> None:
        self.t += dt
        self.fade = min(1.0, self.fade + dt / 0.9)
        self.dim = T.approach(self.dim, self.dim_target, 7.0, dt)
        for m in self.motes:
            m[1] -= m[3] * dt * 2.2
            m[0] += math.sin(self.t * 0.6 + m[4]) * 0.0009
            if m[1] < -0.05:
                m[:] = self._new_mote(False)

    def pan_offset(self, cover: Tuple[int, int]) -> Tuple[int, int]:
        w, h = self.size
        rx, ry = max(0, cover[0] - w), max(0, cover[1] - h)
        u = 0.5 + 0.5 * math.sin(self.t * 0.045)
        v = 0.5 + 0.5 * math.sin(self.t * 0.031 + 1.3)
        return int(round(rx * u)), int(round(ry * v))

    def draw(self, surf: pygame.Surface) -> None:
        w, h = surf.get_size()
        if (w, h) != self.size and self.world is not None:
            self.set_world(self.world, (w, h), instant=True)
        surf.fill(T.NAVY_DEEP)
        if self.cur is not None:
            img = self.cur[0]
            ox, oy = self.pan_offset(img.get_size())
            self.offset = (-ox, -oy)
            if self.prev is not None and self.fade < 1.0:
                p = self.prev[0]
                pox, poy = self.pan_offset(p.get_size())
                surf.blit(p, (0, 0), pygame.Rect(pox, poy, w, h))
                img.set_alpha(int(255 * T.ease_in_out(self.fade)))
                surf.blit(img, (0, 0), pygame.Rect(ox, oy, w, h))
                img.set_alpha(None)
            else:
                surf.blit(img, (0, 0), pygame.Rect(ox, oy, w, h))
                self.prev = None
        # light motes (pollen / dust in sunlight)
        for m in self.motes:
            r = max(2, int(m[2] * 4.5 * h / 1080))
            spr = self._sprite(r)
            a = int(200 * m[5] * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(self.t * 1.1 + m[4]))))
            spr.set_alpha(a)
            surf.blit(spr, (int(m[0] * w) - r, int(m[1] * h) - r))

    @property
    def frosted(self) -> Optional[pygame.Surface]:
        return self.cur[1] if self.cur is not None else None


def overlay_surface(w: int, h: int, s: float, kind: str = "main") -> pygame.Surface:
    """One pre-composed overlay per (size, kind): legibility gradients and a vignette."""
    key = ("overlay", w, h, kind)
    surf = T._cache_get(key)
    if surf is not None:
        return surf
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    nd = T.NAVY_DEEP
    if kind == "main":
        surf.blit(T.horizontal_gradient(w, h, [(0, nd + (236,)), (0.30, nd + (200,)), (0.52, nd + (60,)),
                                               (0.75, nd + (0,)), (1, nd + (30,))]), (0, 0))
        surf.blit(T.vertical_gradient(w, h, [(0, nd + (150,)), (0.16, nd + (0,)), (0.55, nd + (0,)),
                                             (0.78, nd + (130,)), (1, nd + (235,))]), (0, 0))
    elif kind == "loading":
        surf.blit(T.vertical_gradient(w, h, [(0, nd + (90,)), (0.3, nd + (30,)), (0.55, nd + (70,)),
                                             (0.78, nd + (205,)), (1, nd + (245,))]), (0, 0))
    else:
        surf.fill(nd + (150,))
        surf.blit(T.vertical_gradient(w, h, [(0, nd + (120,)), (0.25, nd + (0,)), (0.8, nd + (0,)),
                                             (1, nd + (160,))]), (0, 0))
    surf.blit(T.radial_vignette(w, h, 150, 0.5), (0, 0))
    return T._cache_put(key, surf)


# =====================================================================================
# toasts
# =====================================================================================
class Toasts:
    def __init__(self) -> None:
        self.items: List[list] = []     # [text, color, t_left, t_total]

    def push(self, text: str, color=T.GOLD, seconds: float = 3.5) -> None:
        self.items = [i for i in self.items if i[0] != text][-2:]
        self.items.append([text, color, seconds, seconds])

    def update(self, dt: float) -> None:
        for i in self.items:
            i[2] -= dt
        self.items = [i for i in self.items if i[2] > 0]

    def draw(self, surf: pygame.Surface, s: float) -> None:
        w, h = surf.get_size()
        y = h - 110 * s
        for text, color, left, total in reversed(self.items):
            age = total - left
            a = min(1.0, age / 0.25, left / 0.4)
            t = T.render_text(text, 21 * s, T.TEXT, "semibold")
            r = pygame.Rect(0, 0, int(t.get_width() + 64 * s), int(54 * s))
            r.midbottom = (w // 2, int(y + (1 - T.ease_out_cubic(min(1, age / 0.3))) * 20 * s))
            tmp = pygame.Surface(r.inflate(60 * s, 60 * s).size, pygame.SRCALPHA)
            rr = pygame.Rect(int(30 * s), int(30 * s), r.w, r.h)
            T.draw_shadow(tmp, rr, r.h / 2, 14 * s, 130, (0, int(4 * s)))
            T.draw_round_rect(tmp, rr, (16, 23, 31, 238), r.h / 2, max(1, s), T.with_alpha(color, 160))
            T.aa_circle(tmp, color, (rr.x + 26 * s, rr.centery), 6 * s)
            tmp.blit(t, t.get_rect(midleft=(rr.x + int(44 * s), rr.centery)))
            tmp.set_alpha(int(255 * a))
            surf.blit(tmp, (r.x - int(30 * s), r.y - int(30 * s)))
            y -= 64 * s


# =====================================================================================
# screens
# =====================================================================================
class Screen:
    title = ""
    dim = 0.55              # backdrop darkening for sub-screens

    def __init__(self, app: "MenuApp") -> None:
        self.app = app
        self.t = 0.0

    # lifecycle
    def enter(self) -> None:
        pass

    def leave(self) -> None:
        pass

    # input
    def nav(self, cmd: str) -> None:
        if cmd == "back":
            self.app.pop()

    def mouse(self, ev) -> None:
        pass

    def update(self, dt: float) -> None:
        self.t += dt

    def draw(self, surf: pygame.Surface, s: float) -> None:
        pass

    def draw_live(self, surf: pygame.Surface, s: float) -> None:
        """Drawn every frame on top of the (cached) screen layer."""

    def signature(self):
        """Hashable state of everything ``draw`` shows; None = no caching (draw every frame)."""
        return None

    # shared chrome
    def header(self, surf: pygame.Surface, s: float, title: str, subtitle: str = "") -> pygame.Rect:
        """Back button + title; returns the back button rect (mouse)."""
        M = int(64 * s)
        back = pygame.Rect(M, int(52 * s), int(58 * s), int(58 * s))
        hov = back.collidepoint(pygame.mouse.get_pos())
        T.draw_round_rect(surf, back, (255, 255, 255, 40 if hov else 22), back.h / 2, max(1, s), (255, 255, 255, 60))
        T.chevron(surf, back.center, 22 * s, "left", T.TEXT, 3.4 * s)
        T.draw_text(surf, title.upper(), (back.right + 24 * s, back.centery - 2 * s), 40 * s, T.TEXT, "extrabold",
                    anchor="midleft", tracking=0.05, shadow=int(2 * s))
        if subtitle:
            T.draw_text(surf, subtitle, (back.right + 26 * s, back.bottom + 10 * s), 19 * s, T.TEXT_DIM, "regular")
        bar = pygame.Rect(back.right + int(24 * s), back.bottom + int(subtitle and 44 * s or 10 * s), int(90 * s),
                          max(2, int(3 * s)))
        T.draw_round_rect(surf, bar, T.GOLD, 2 * s)
        return back


# ----------------------------------------------------------------------------- main
@dataclass
class Row:
    id: str
    kind: str                       # "primary" | "choice" | "button" | "sep"
    label: str
    sub: str = ""
    options: Sequence[Tuple[Any, str]] = ()


class MainScreen(Screen):
    dim = 0.0

    def __init__(self, app: "MenuApp") -> None:
        super().__init__(app)
        self.rows: List[Row] = [
            Row("projects", "project", "Robot Library", "Choose the robot for every tool"),
            Row("start", "primary", "SIMULATE"),
            Row("mode", "choice", "Mode", options=(("manual", "Manual"), ("auto", "Autonomous"))),
            Row("quality", "choice", "Graphics",
                options=(("ultra", "Ultra"), ("high", "High"), ("performance", "Perf."), ("classic", "Classic"))),
            Row("sep", "sep", "TOOLS"),
            Row("sensorlab", "button", "Sensor Lab", "Live sensor suite"),
            Row("studio", "button", "Studio", "Configure, calibrate, tune"),
            Row("results", "button", "Systems Analysis", "Actuators, power, thermal"),
            Row("controller", "button", "Controller Setup"),
            Row("settings", "button", "Settings"),
            Row("help", "button", "Help"),
            Row("about", "button", "About"),
            Row("quit", "button", "Quit"),
        ]
        self.focus = self.row_index("start")
        self.focus_anim: Dict[int, float] = {i: 0.0 for i in range(len(self.rows))}
        self.focus_y = 0.0
        self.choice_anim: Dict[str, float] = {}
        self.row_rects: Dict[int, pygame.Rect] = {}
        self.seg_rects: Dict[int, List[pygame.Rect]] = {}
        self.card_rects: List[Tuple[int, pygame.Rect]] = []
        self.arrow_rects: Dict[str, pygame.Rect] = {}
        self.scroll = float(app.world_index)
        self.world_anim = 1.0
        self._last_mouse = (-1, -1)

    def signature(self):
        a = self.app
        st = a.settings
        return ("main", self.focus, tuple(round(v, 2) for v in self.focus_anim.values()), round(self.scroll, 3),
                tuple(round(v, 2) for v in self.choice_anim.values()), a.world_index, st.last_mode, st.quality,
                bool(st.fullscreen), a.pad.connected, a.pad.label, len(a._thumb_src), a.project.id,
                len(a._proj_src))

    def selectable(self) -> List[int]:
        return [i for i, r in enumerate(self.rows) if r.kind != "sep"]

    def row_index(self, rid: str) -> int:
        return next(i for i, r in enumerate(self.rows) if r.id == rid)

    # ------------------------------------------------------------ values
    def value(self, row: Row):
        st = self.app.settings
        if row.id == "mode":
            return st.last_mode
        if row.id == "quality":
            return st.quality
        if row.id == "display":
            return bool(st.fullscreen)
        return None

    def set_value(self, row: Row, idx: int) -> None:
        st = self.app.settings
        opts = list(row.options)
        idx %= len(opts)
        v = opts[idx][0]
        if row.id == "mode":
            st.last_mode = v
        elif row.id == "quality":
            st.quality = v
        elif row.id == "display":
            self.app.set_fullscreen(bool(v))
        self.app.settings_dirty = True
        _play(self.app, "toggle_on" if idx else "toggle_off")

    def cycle(self, row: Row, d: int) -> None:
        opts = [o[0] for o in row.options]
        cur = self.value(row)
        i = opts.index(cur) if cur in opts else 0
        self.set_value(row, i + d)

    # ------------------------------------------------------------ input
    def move(self, d: int) -> None:
        sel = self.selectable()
        k = sel.index(self.focus) if self.focus in sel else 0
        k = max(0, min(len(sel) - 1, k + d))
        if sel[k] != self.focus:
            self.focus = sel[k]
            _play(self.app, "move")

    def nav(self, cmd: str) -> None:
        row = self.rows[self.focus]
        if cmd == "up":
            self.move(-1)
        elif cmd == "down":
            self.move(1)
        elif cmd in ("left", "right"):
            d = -1 if cmd == "left" else 1
            if row.kind == "choice":
                self.cycle(row, d)
            else:
                self.app.change_world(d)
        elif cmd in ("prev_tab", "next_tab"):
            self.app.change_world(-1 if cmd == "prev_tab" else 1)
        elif cmd in ("accept", "start"):
            if cmd == "start":
                self.activate(self.rows[self.row_index("start")])
            else:
                self.activate(row)
        elif cmd == "back":
            if row.id != "start":
                self.focus = self.row_index("start")
                _play(self.app, "back")

    def activate(self, row: Row) -> None:
        a = self.app
        if row.kind == "choice":
            self.cycle(row, 1)
        elif row.id == "start":
            _play(a, "start")
            a.request_start()
        elif row.id == "projects":
            _play(a, "select")
            a.push(ProjectsScreen(a))
        elif row.id == "sensorlab":
            _play(a, "select")
            a.launch_sensor_lab()
        elif row.id == "studio":
            _play(a, "select")
            a.launch_studio()
        elif row.id == "controller":
            _play(a, "select")
            a.push(ControllerScreen(a))
        elif row.id == "results":
            _play(a, "select")
            a.push(SystemsAnalysisScreen(a))
        elif row.id == "settings":
            _play(a, "select")
            a.push(SettingsScreen(a))
        elif row.id == "help":
            _play(a, "select")
            a.push(HelpScreen(a))
        elif row.id == "about":
            _play(a, "select")
            a.push(AboutScreen(a))
        elif row.id == "quit":
            _play(a, "back")
            a.request_quit()

    def mouse(self, ev) -> None:
        if ev.type == pygame.MOUSEMOTION:
            if ev.pos == self._last_mouse:
                return
            self._last_mouse = ev.pos
            for i, r in self.row_rects.items():
                if r.collidepoint(ev.pos) and i != self.focus:
                    self.focus = i
                    _play(self.app, "move")
                    break
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for i, segs in self.seg_rects.items():
                for k, r in enumerate(segs):
                    if r.collidepoint(ev.pos):
                        self.focus = i
                        self.set_value(self.rows[i], k)
                        return
            for i, r in self.row_rects.items():
                if r.collidepoint(ev.pos):
                    self.focus = i
                    self.activate(self.rows[i])
                    return
            for wi, r in self.card_rects:
                if r.collidepoint(ev.pos):
                    if wi == self.app.world_index:
                        _play(self.app, "start")
                        self.app.request_start()
                    else:
                        self.app.set_world(wi)
                    return
            for d, r in self.arrow_rects.items():
                if r.collidepoint(ev.pos):
                    self.app.change_world(-1 if d == "left" else 1)
                    return
        elif ev.type == pygame.MOUSEWHEEL:
            mx, my = pygame.mouse.get_pos()
            if any(r.collidepoint((mx, my)) for _, r in self.card_rects) or my > self.app.screen.get_height() * 0.55 \
                    and mx > self.app.screen.get_width() * 0.33:
                self.app.change_world(-1 if ev.y > 0 or ev.x < 0 else 1)

    # ------------------------------------------------------------ frame
    def update(self, dt: float) -> None:
        super().update(dt)
        for i in self.focus_anim:
            self.focus_anim[i] = T.approach(self.focus_anim[i], 1.0 if i == self.focus else 0.0, 14.0, dt)
        self.scroll = T.approach(self.scroll, float(self.app.world_index), 9.0, dt)
        for row in self.rows:
            if row.kind == "choice":
                opts = [o[0] for o in row.options]
                v = self.value(row)
                tgt = float(opts.index(v)) if v in opts else 0.0
                self.choice_anim[row.id] = T.approach(self.choice_anim.get(row.id, tgt), tgt, 16.0, dt)

    def draw(self, surf: pygame.Surface, s: float) -> None:
        app = self.app
        W, H = surf.get_size()
        M = int(72 * s)
        frost = app.backdrop.frosted
        foff = app.backdrop.offset

        # ---- title block: hexagon mark + TWINFORGE wordmark
        T.logo_mark(surf, (M + 44 * s, M + 38 * s), 100 * s)
        tx = M + int(110 * s)
        T.wordmark(surf, (tx, M - 8 * s), 54 * s, shadow=int(3 * s))
        T.draw_text(surf, APP_SUBTITLE, (tx + 2 * s, M + 56 * s), 22 * s, T.GOLD_HI, "semibold", shadow=int(2 * s))
        T.draw_text(surf, APP_CREDIT, (tx + 2 * s, M + 88 * s), 17 * s, T.TEXT_DIM, "regular", shadow=int(1 * s))

        # ---- left menu column
        col_w = int(500 * s)
        x0 = M
        y = int(M + 140 * s)
        self.row_rects.clear()
        self.seg_rects.clear()
        for i, row in enumerate(self.rows):
            f = self.focus_anim[i]
            if row.kind == "sep":
                ty = y + int(14 * s)
                lr = T.draw_text(surf, row.label, (x0 + 4 * s, ty), 13 * s, T.GOLD_HI, "bold", tracking=0.22,
                                 anchor="midleft", shadow=int(1 * s)) if row.label else pygame.Rect(x0, ty, 0, 0)
                r = pygame.Rect(lr.right + int(14 * s), ty, col_w - (lr.right - x0) - int(18 * s), max(1, int(1.5 * s)))
                surf.blit(T.horizontal_gradient(r.w, r.h, [(0, (255, 255, 255, 70)), (1, (255, 255, 255, 0))]), r)
                y += int(30 * s)
                continue
            if row.kind == "project":
                r = pygame.Rect(x0, y, col_w, int(70 * s))
                self.draw_project_row(surf, r, f, s)
                y += r.h + int(14 * s)
            elif row.kind == "primary":
                r = pygame.Rect(x0, y, col_w, int(76 * s))
                w = app.current_world()
                sub = f"{app.project.title}  ·  {w.title}  ·  {MODE_LABELS.get(app.settings.last_mode, 'Autonomous')}"
                T.button(surf, r, row.label, s, focus=f, primary=True, sub=sub, px=28,
                         icon=lambda sf, c, sc, col: T.arrow(sf, c, 26 * sc, "right", col))
                y += r.h + int(12 * s)
            elif row.kind == "choice":
                r = pygame.Rect(x0, y, col_w, int(56 * s))
                if f > 0.01:
                    T.glow(surf, r, 14 * s, T.GOLD, 0.35 * f, 12 * s)
                T.draw_round_rect(surf, r, (10, 16, 24, int(120 + 80 * f)), 14 * s, max(1, s),
                                  T.with_alpha(T.GOLD, int(40 + 180 * f)))
                T.draw_text(surf, row.label, (r.x + 22 * s, r.centery), 20 * s, T.lerp_color(T.TEXT_DIM, T.TEXT, f),
                            "semibold", anchor="midleft")
                seg = pygame.Rect(r.x + int(148 * s), r.y + int(8 * s), r.w - int(158 * s), r.h - int(16 * s))
                labels = [o[1] for o in row.options]
                opts = [o[0] for o in row.options]
                v = self.value(row)
                idx = opts.index(v) if v in opts else 0
                self.seg_rects[i] = T.segmented(surf, seg, s, labels, idx, f, self.choice_anim.get(row.id, idx))
                y += r.h + int(8 * s)
            else:
                r = pygame.Rect(x0, y, col_w, int(44 * s))
                T.button(surf, r, row.label, s, focus=f, hover=False, px=21)
                if row.sub and f > 0.3:
                    T.draw_text(surf, row.sub, (r.right - 18 * s, r.centery), 15 * s,
                                T.with_alpha((60, 66, 76), int(255 * min(1, (f - 0.3) / 0.5))), "medium",
                                anchor="midright")
                y += r.h + int(4 * s)
            self.row_rects[i] = r

        # ---- top right: status chips
        self.draw_status(surf, s)

        # ---- world info + carousel (right region)
        self.draw_worlds(surf, s, x_left=int(x0 + col_w + 90 * s), frost=frost, foff=foff)

        # ---- footer hints
        self.app.draw_footer(surf, s, [("A", "Select"), ("DPAD", "Navigate"), ("LB+RB", "Change world"), ("START", "Start")],
                             [("key:Enter", "Select"), ("key:Tab", "Next world"), ("key:F11", "Fullscreen")])

    def draw_project_row(self, surf: pygame.Surface, r: pygame.Rect, f: float, s: float) -> None:
        """The active project: thumbnail, name and a "Change" affordance (opens the Robot Library)."""
        app = self.app
        pj = app.project
        rad = 14 * s
        if f > 0.01:
            T.glow(surf, r, rad, T.GOLD, 0.40 * f, 14 * s)
        T.draw_round_rect(surf, r, (10, 16, 24, int(150 + 70 * f)), rad, max(1, s),
                          T.with_alpha(T.GOLD, int(50 + 190 * f)))
        th = pygame.Rect(r.x + int(8 * s), r.y + int(8 * s), int((r.h - 16 * s) * 1.6), r.h - int(16 * s))
        img = app.project_thumb(pj, th.w, th.h)
        card = pygame.Surface(th.size, pygame.SRCALPHA)
        card.blit(img, (0, 0))
        card.blit(T.rounded_surface(th.w, th.h, 9 * s, (255, 255, 255, 255)), (0, 0),
                  special_flags=pygame.BLEND_RGBA_MIN)
        surf.blit(card, th.topleft)
        x = th.right + int(16 * s)
        T.draw_text(surf, "ACTIVE PROJECT", (x, r.y + 13 * s), 12 * s, T.GOLD_HI, "bold", tracking=0.2)
        tr = T.draw_text(surf, pj.title, (x, r.y + 30 * s), 23 * s, T.TEXT, "bold")
        badge, bcol = PR.STATUS_BADGES.get(pj.status, ("", T.TEXT_DIM))
        col = T.lerp_color(T.TEXT_MUTED, T.GOLD_HI, f)
        T.draw_text(surf, "Change", (r.right - 44 * s, r.centery), 16 * s, col, "semibold", anchor="midright")
        T.chevron(surf, (r.right - 26 * s, r.centery), 12 * s, "right", col, 2.6 * s)
        if badge:
            T.draw_text(surf, badge, (tr.right + 14 * s, tr.centery + 1 * s), 11 * s, bcol, "bold",
                        anchor="midleft", tracking=0.14)

    def draw_status(self, surf: pygame.Surface, s: float) -> None:
        app = self.app
        W = surf.get_width()
        M = int(72 * s)
        r = app.draw_pad_chip(surf, s, (W - M, M - 6 * s))
        T.chip(surf, (r.x - 14 * s, r.y), "SIMULATED", s, color=T.GOLD_HI,
               bg=(30, 24, 12, 200), dot=T.GOLD, anchor="topright", px=16, weight="bold")

    def draw_worlds(self, surf: pygame.Surface, s: float, x_left: int, frost, foff) -> None:
        app = self.app
        W, H = surf.get_size()
        M = int(72 * s)
        worlds = app.worlds
        n = len(worlds)
        w = app.current_world()
        region = pygame.Rect(x_left, 0, W - M - x_left, H)

        # world info: top of the right region (the robot in the hero render stays visible below it)
        desc_w = min(region.w - int(40 * s), int(820 * s))
        lines = T.wrap_text(w.description or "", 19 * s, desc_w)[:3]
        lh = int(19 * s * 1.42)
        y0 = int(M + 150 * s)
        scrim = pygame.Rect(region.x - int(30 * s), y0 - int(20 * s), desc_w + int(60 * s),
                            int(150 * s) + lh * len(lines) + int(30 * s))
        T.draw_shadow(surf, scrim, 40 * s, 46 * s, 150, (0, 0), T.NAVY_DEEP)
        lr = T.draw_text(surf, f"WORLD  {app.world_index + 1} / {n}", (region.x, y0), 16 * s, T.GOLD_HI,
                         "bold", tracking=0.2, shadow=int(2 * s))
        acc = pygame.Rect(lr.right + int(14 * s), lr.centery - int(1 * s), int(46 * s), max(2, int(3 * s)))
        T.draw_round_rect(surf, acc, w.accent, 2 * s)
        T.draw_text(surf, w.title, (region.x - 2 * s, y0 + 22 * s), 58 * s, T.TEXT, "extrabold", shadow=int(3 * s))
        T.draw_text(surf, w.tagline, (region.x, y0 + 98 * s), 24 * s, T.TEXT, "semibold", shadow=int(2 * s))
        yy = y0 + int(140 * s)
        for ln in lines:
            T.draw_text(surf, ln, (region.x, yy), 19 * s, T.TEXT_DIM, "regular", shadow=int(1 * s))
            yy += lh

        # carousel geometry: a whole number of cards fills the strip exactly
        strip = pygame.Rect(region.x, 0, region.w - int(64 * s), H)
        gap = int(20 * s)
        visible = 4 if strip.w >= 1000 * s else 3
        visible = max(1, min(visible, n))
        cw = int((strip.w - (visible - 1) * gap) / visible)
        chh = int(cw * 9 / 16)
        cy_bottom = H - int(112 * s)
        card_top = cy_bottom - chh
        region = strip

        # cards
        self.card_rects = []
        clip = pygame.Rect(region.x - gap + 2, card_top - int(40 * s), region.w + 2 * gap - 4, chh + int(80 * s))
        old_clip = surf.get_clip()
        surf.set_clip(clip)
        # keep the focused card in view: centre it when possible
        first = self.scroll - (visible - 1) / 2.0
        first = max(0.0, min(first, max(0.0, n - visible)))
        for i, we in enumerate(worlds):
            x = region.x + (i - first) * (cw + gap)
            if x > region.right + cw or x < region.x - 2 * cw:
                continue
            foc = 1.0 - min(1.0, abs(self.scroll - i))
            scale = 1.0 + 0.10 * foc
            rw, rh = int(cw * scale), int(chh * scale)
            r = pygame.Rect(0, 0, rw, rh)
            r.midbottom = (int(x + cw / 2), cy_bottom + int(8 * s * foc))
            self.card_rects.append((i, r))
            self.draw_card(surf, r, we, foc, s, i == app.world_index)
        surf.set_clip(old_clip)
        # arrows
        self.arrow_rects = {}
        for d, cx in (("left", region.x - int(44 * s)), ("right", region.right + int(44 * s))):
            enabled = (app.world_index > 0) if d == "left" else (app.world_index < n - 1)
            rr = pygame.Rect(0, 0, int(44 * s), int(44 * s))
            rr.center = (cx, card_top + chh // 2)
            self.arrow_rects[d] = rr
            T.draw_round_rect(surf, rr, (10, 16, 24, 170 if enabled else 80), rr.h / 2, max(1, s),
                              (255, 255, 255, 60 if enabled else 20))
            T.chevron(surf, rr.center, 16 * s, d, T.TEXT if enabled else T.TEXT_MUTED, 3 * s)
        # dots
        dots_y = cy_bottom + int(34 * s)
        dx = int(18 * s)
        x0 = region.centerx - (n - 1) * dx // 2
        for i in range(n):
            on = i == app.world_index
            T.aa_circle(surf, T.GOLD if on else (255, 255, 255, 90), (x0 + i * dx, dots_y), (5 if on else 3.5) * s)

    def draw_card(self, surf, r: pygame.Rect, we: WorldEntry, foc: float, s: float, selected: bool) -> None:
        app = self.app
        rad = 14 * s
        if foc > 0.02:
            T.glow(surf, r, rad, T.GOLD_GLOW, 0.9 * foc, 20 * s)
        T.draw_shadow(surf, r, rad, 14 * s, 140, (0, int(6 * s)))
        img = app.thumb(we, r.w, r.h)
        card = pygame.Surface(r.size, pygame.SRCALPHA)
        card.blit(img, (0, 0))
        # bottom gradient + title
        card.blit(T.vertical_gradient(r.w, r.h, [(0, (0, 0, 0, 0)), (0.45, (0, 0, 0, 0)), (1, (8, 12, 18, 225))]),
                  (0, 0))
        if foc < 0.98:
            dimmer = pygame.Surface(r.size, pygame.SRCALPHA)
            dimmer.fill((12, 18, 26, int(110 * (1 - foc))))
            card.blit(dimmer, (0, 0))
        T.draw_text(card, we.title, (int(16 * s), r.h - int(14 * s)), 21 * s, T.TEXT, "bold", anchor="bottomleft",
                    shadow=int(2 * s))
        # accent tab
        acc = pygame.Rect(int(16 * s), r.h - int(48 * s), int(28 * s), max(2, int(3 * s)))
        T.draw_round_rect(card, acc, we.accent, 2 * s)
        mask = T.rounded_surface(r.w, r.h, rad, (255, 255, 255, 255))
        card.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surf.blit(card, r.topleft)
        border = T.with_alpha(T.GOLD if selected else (255, 255, 255), int(70 + 185 * foc) if selected else 50)
        T.draw_round_rect(surf, r, (0, 0, 0, 0), rad, max(1.0, (1 + 2.0 * foc) * s), border)

# ----------------------------------------------------------------------------- robot library
def project_art(w: int, h: int, pj: "PR.Project") -> pygame.Surface:
    """Blueprint-style card art for projects without a render (custom robot, roadmap)."""
    surf = pygame.Surface((w, h))
    road = pj.status == "roadmap"
    top = (34, 46, 58) if not road else (30, 36, 44)
    bot = (16, 22, 30) if not road else (18, 22, 28)
    surf.blit(T.vertical_gradient(w, h, [(0, top + (255,)), (1, bot + (255,))]), (0, 0))
    grid = pygame.Surface((w, h), pygame.SRCALPHA)
    step = max(12, w // 20)
    for x in range(0, w, step):
        pygame.draw.line(grid, (255, 255, 255, 14 if x % (step * 4) else 26), (x, 0), (x, h))
    for y in range(0, h, step):
        pygame.draw.line(grid, (255, 255, 255, 14 if y % (step * 4) else 26), (0, y), (w, y))
    surf.blit(grid, (0, 0))
    col = T.GOLD if not road else (150, 164, 180)
    u = h / 100.0
    cx, cy = w / 2, h / 2 + 2 * u
    lw = max(2.0, 2.6 * u)
    L = lambda a, b, wd=lw: T.aa_thick_line(surf, col, a, b, wd)  # noqa: E731

    def ring(c, r, wd=lw):
        T.aa_circle(surf, col, c, r, int(max(1, round(wd))))
    if pj.icon == "rover":
        body = pygame.Rect(0, 0, int(62 * u), int(20 * u))
        body.center = (int(cx), int(cy - 6 * u))
        T.draw_round_rect(surf, body, (0, 0, 0, 0), 4 * u, lw, col)
        for k in (-1, 0, 1):
            ring((cx + k * 24 * u, cy + 14 * u), 9 * u)
            T.aa_circle(surf, col, (cx + k * 24 * u, cy + 14 * u), 2.4 * u)
        L((cx + 20 * u, body.top), (cx + 26 * u, body.top - 16 * u))
        T.aa_circle(surf, col, (cx + 26 * u, body.top - 18 * u), 3 * u)
        L((cx - 24 * u, body.top), (cx - 24 * u, body.top - 8 * u))
        L((cx - 30 * u, body.top - 8 * u), (cx - 14 * u, body.top - 8 * u))
    elif pj.icon == "arm":
        base = (cx - 18 * u, cy + 26 * u)
        L((base[0] - 16 * u, base[1]), (base[0] + 16 * u, base[1]), lw * 1.4)
        j1 = (base[0], base[1] - 8 * u)
        j2 = (j1[0] + 14 * u, j1[1] - 30 * u)
        j3 = (j2[0] + 32 * u, j2[1] + 8 * u)
        L(base, j1, lw * 1.6)
        L(j1, j2, lw * 1.5)
        L(j2, j3, lw * 1.3)
        for j in (j1, j2, j3):
            T.aa_circle(surf, bot, j, 4.2 * u)
            ring(j, 4.2 * u)
        L(j3, (j3[0] + 8 * u, j3[1] - 6 * u))
        L(j3, (j3[0] + 8 * u, j3[1] + 6 * u))
    elif pj.icon == "drone":
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            tip = (cx + dx * 24 * u, cy + dy * 20 * u)
            L((cx, cy), tip, lw * 1.2)
            ring(tip, 11 * u, max(1.5, lw * 0.7))
            T.aa_circle(surf, col, tip, 2.4 * u)
        body = pygame.Rect(0, 0, int(18 * u), int(14 * u))
        body.center = (int(cx), int(cy))
        T.draw_round_rect(surf, body, bot + (255,), 4 * u, lw, col)
    else:   # custom: the TwinForge hexagon with a plus
        pts = [(cx + 30 * u * math.cos(math.radians(90 + 60 * i)), cy - 30 * u * math.sin(math.radians(90 + 60 * i)))
               for i in range(6)]
        for i in range(6):
            L(pts[i], pts[(i + 1) % 6])
        for i in range(6):
            a = math.radians(90 + 60 * i + 30)
            p0 = (cx + 26 * u * math.cos(a), cy - 26 * u * math.sin(a))
            p1 = (cx + 40 * u * math.cos(a), cy - 40 * u * math.sin(a))
            L(p0, p1, lw * 0.8)
        L((cx - 10 * u, cy), (cx + 10 * u, cy), lw * 1.5)
        L((cx, cy - 10 * u), (cx, cy + 10 * u), lw * 1.5)
    return surf


class ProjectsScreen(Screen):
    """Robot Library: the implemented robots as large cards, the roadmap below."""
    title = "Robot Library"
    dim = 0.7

    def __init__(self, app: "MenuApp") -> None:
        super().__init__(app)
        self.main = PR.available()
        self.road = PR.roadmap()
        self.items = self.main + self.road
        ids = [p.id for p in self.items]
        self.focus = ids.index(app.project.id) if app.project.id in ids else 0
        self.anim: Dict[int, float] = {i: 0.0 for i in range(len(self.items))}
        self.rects: List[Tuple[int, pygame.Rect]] = []
        self.back_rect = pygame.Rect(0, 0, 0, 0)
        self._last_mouse = (-1, -1)

    def signature(self):
        return ("projects", self.focus, tuple(round(v, 2) for v in self.anim.values()), self.app.project.id,
                self.app.pad.connected, len(self.app._proj_src))

    # ------------------------------------------------------------ input
    def _move(self, i: int) -> None:
        i = max(0, min(len(self.items) - 1, i))
        if i != self.focus:
            self.focus = i
            _play(self.app, "move")

    def nav(self, cmd: str) -> None:
        nm = len(self.main)
        if cmd == "back":
            _play(self.app, "back")
            self.app.pop()
        elif cmd in ("left", "prev_tab"):
            self._move(self.focus - 1)
        elif cmd in ("right", "next_tab"):
            self._move(self.focus + 1)
        elif cmd == "down":
            if self.focus < nm:
                frac = self.focus / max(1, nm - 1)
                self._move(nm + int(round(frac * (len(self.road) - 1))))
        elif cmd == "up":
            if self.focus >= nm:
                frac = (self.focus - nm) / max(1, len(self.road) - 1)
                self._move(int(round(frac * (nm - 1))))
        elif cmd in ("accept", "start"):
            self.choose(self.items[self.focus])

    def choose(self, pj: "PR.Project") -> None:
        a = self.app
        if pj.status == "roadmap":
            _play(a, "error")
            a.toasts.push(f"{pj.title}: on the TwinForge roadmap, not available yet", T.TEXT_DIM)
            return
        if pj.opens_studio:
            _play(a, "select")
            a.launch_studio(use_project=False)
            return
        _play(a, "start")
        a.set_project(pj)
        a.pop()

    def mouse(self, ev) -> None:
        if ev.type == pygame.MOUSEMOTION:
            if ev.pos == self._last_mouse:
                return
            self._last_mouse = ev.pos
            for i, r in self.rects:
                if r.collidepoint(ev.pos) and i != self.focus:
                    self.focus = i
                    _play(self.app, "move")
                    break
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.back_rect.collidepoint(ev.pos):
                _play(self.app, "back")
                self.app.pop()
                return
            for i, r in self.rects:
                if r.collidepoint(ev.pos):
                    self.focus = i
                    self.choose(self.items[i])
                    return

    def update(self, dt: float) -> None:
        super().update(dt)
        for i in self.anim:
            self.anim[i] = T.approach(self.anim[i], 1.0 if i == self.focus else 0.0, 14.0, dt)

    # ------------------------------------------------------------ draw
    def draw(self, surf: pygame.Surface, s: float) -> None:
        W, H = surf.get_size()
        M = int(64 * s)
        app = self.app
        self.back_rect = self.header(surf, s, "Robot Library",
                                     "Choose the robot used by Simulate, Sensor Lab and Studio")
        # active project chip (top right)
        T.chip(surf, (W - M, int(60 * s)), f"Active: {app.project.title}", s, color=T.TEXT, dot=T.GOLD,
               anchor="topright", px=17)
        self.rects = []
        gap = int(22 * s)
        n = len(self.main)
        cw = int((W - 2 * M - (n - 1) * gap) / n)
        img_h = int(cw * 0.68)
        ch = img_h + int(232 * s)
        y0 = int(196 * s)
        for i, pj in enumerate(self.main):
            r = pygame.Rect(M + i * (cw + gap), y0, cw, ch)
            self.rects.append((i, r))
            self.draw_card(surf, r, img_h, pj, self.anim[i], s, pj.id == app.project.id)
        # roadmap strip
        ry = y0 + ch + int(40 * s)
        lr = T.draw_text(surf, "ROADMAP", (M, ry), 14 * s, T.GOLD_HI, "bold", tracking=0.22, anchor="midleft")
        T.draw_text(surf, "Wheeled, manipulator and aerial robots: the same platform layers, next.",
                    (lr.right + 18 * s, ry), 16 * s, T.TEXT_DIM, "regular", anchor="midleft")
        nr = len(self.road)
        rw = int((W - 2 * M - (nr - 1) * gap) / nr)
        rh = int(min(H - int(120 * s) - (ry + 22 * s), 150 * s))
        for k, pj in enumerate(self.road):
            i = n + k
            r = pygame.Rect(M + k * (rw + gap), int(ry + 22 * s), rw, rh)
            self.rects.append((i, r))
            self.draw_road(surf, r, pj, self.anim[i], s)
        self.app.draw_footer(surf, s, [("DPAD", "Browse"), ("A", "Select"), ("B", "Back")],
                             [("key:Enter", "Select"), ("key:Esc", "Back")])

    def draw_card(self, surf, r: pygame.Rect, img_h: int, pj, f: float, s: float, active: bool) -> None:
        rad = 16 * s
        if f > 0.02:
            T.glow(surf, r, rad, T.GOLD_GLOW, 0.8 * f, 20 * s)
        T.draw_shadow(surf, r, rad, 16 * s, 140, (0, int(6 * s)))
        card = pygame.Surface(r.size, pygame.SRCALPHA)
        card.fill((14, 20, 28, 238))
        img = self.app.project_thumb(pj, r.w, img_h)
        card.blit(img, (0, 0))
        card.blit(T.vertical_gradient(r.w, img_h, [(0, (0, 0, 0, 0)), (0.6, (0, 0, 0, 0)),
                                                   (1, (14, 20, 28, 235))]), (0, 0))
        if f < 0.98:
            dimmer = pygame.Surface((r.w, img_h), pygame.SRCALPHA)
            dimmer.fill((12, 18, 26, int(70 * (1 - f))))
            card.blit(dimmer, (0, 0))
        # status badge on the image
        badge, bcol = PR.STATUS_BADGES.get(pj.status, ("", T.TEXT))
        if badge:
            T.chip(card, (int(14 * s), int(14 * s)), badge, s, color=bcol, bg=(10, 14, 20, 215), anchor="topleft",
                   px=12, weight="bold")
        if active:
            T.chip(card, (r.w - int(14 * s), int(14 * s)), "ACTIVE", s, color=T.TEXT_DARK, bg=T.GOLD + (245,),
                   anchor="topright", px=12, weight="extrabold")
        x = int(20 * s)
        y = img_h + int(14 * s)
        T.draw_text(card, pj.title, (x, y), 26 * s, T.TEXT, "extrabold")
        T.draw_text(card, pj.kind, (x, y + 36 * s), 15 * s, T.GOLD_HI, "semibold")
        T.draw_paragraph(card, pj.description, pygame.Rect(x, int(y + 66 * s), r.w - 2 * x, int(100 * s)), 15 * s,
                         T.TEXT_DIM, max_lines=4)
        # feature tags
        tx = x
        ty = r.h - int(40 * s)
        for feat in pj.features[:3]:
            t = T.render_text(feat, 12.5 * s, T.TEXT, "semibold")
            tr = pygame.Rect(tx, ty, t.get_width() + int(18 * s), int(24 * s))
            if tr.right > r.w - x:
                break
            T.draw_round_rect(card, tr, (255, 255, 255, 22), tr.h / 2, max(1, s), (255, 255, 255, 40))
            card.blit(t, t.get_rect(center=tr.center))
            tx = tr.right + int(8 * s)
        mask = T.rounded_surface(r.w, r.h, rad, (255, 255, 255, 255))
        card.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surf.blit(card, r.topleft)
        border = T.with_alpha(T.GOLD, int(90 + 165 * f)) if (active or f > 0.05) else (255, 255, 255, 40)
        T.draw_round_rect(surf, r, (0, 0, 0, 0), rad, max(1.0, (1 + 2.0 * max(f, 0.5 if active else 0)) * s), border)

    def draw_road(self, surf, r: pygame.Rect, pj, f: float, s: float) -> None:
        rad = 14 * s
        card = pygame.Surface(r.size, pygame.SRCALPHA)
        card.fill((14, 20, 28, 200))
        iw = int(r.h * 1.6)
        card.blit(self.app.project_thumb(pj, iw, r.h), (0, 0))
        x = iw + int(20 * s)
        T.draw_text(card, pj.title, (x, int(r.h / 2 - 30 * s)), 22 * s, T.lerp_color(T.TEXT_DIM, T.TEXT, f), "bold")
        T.draw_paragraph(card, pj.description, pygame.Rect(x, int(r.h / 2 + 2 * s), r.w - x - int(16 * s),
                                                           int(48 * s)), 14 * s, T.TEXT_MUTED)
        T.chip(card, (r.w - int(12 * s), int(12 * s)), "COMING SOON", s, color=T.TEXT_MUTED, bg=(10, 14, 20, 200),
               anchor="topright", px=11, weight="bold")
        card.blit(T.rounded_surface(r.w, r.h, rad, (255, 255, 255, 255)), (0, 0),
                  special_flags=pygame.BLEND_RGBA_MIN)
        surf.blit(card, r.topleft)
        T.draw_round_rect(surf, r, (0, 0, 0, 0), rad, max(1.0, (1 + 1.5 * f) * s),
                          (255, 255, 255, int(36 + 110 * f)))



# ----------------------------------------------------------------------------- settings
@dataclass
class SetItem:
    key: str
    label: str
    kind: str                       # "toggle" | "slider" | "choice" | "button"
    help: str = ""
    options: Sequence[Tuple[Any, str]] = ()
    lo: float = 0.0
    hi: float = 1.0
    step: float = 0.05
    fmt: Callable[[float], str] = lambda v: f"{int(round(v * 100))} %"


class SettingsScreen(Screen):
    title = "Settings"
    TABS = ("Graphics", "Sound", "Controls & HUD", "Simulation")

    def __init__(self, app: "MenuApp") -> None:
        super().__init__(app)
        self.tab = 0
        self.focus = 0
        self.anim: Dict[str, float] = {}
        self.tab_anim = 0.0
        self.item_rects: List[Tuple[int, pygame.Rect, Optional[pygame.Rect]]] = []
        self.tab_rects: List[pygame.Rect] = []
        self.back_rect = pygame.Rect(0, 0, 0, 0)
        self._drag: Optional[int] = None
        self._last_mouse = (-1, -1)
        self.items: Dict[int, List[SetItem]] = {
            0: [SetItem("quality", "Render quality", "choice",
                        "Ultra: full resolution and every effect. High: full resolution, medium-quality ambient occlusion. Performance: 66 % "
                        "scale, no ambient occlusion or bloom. Classic: the OpenGL fallback renderer.",
                        options=tuple((q, QUALITY_LABELS[q]) for q in QUALITIES)),
                SetItem("ink_outlines", "Anime ink outlines", "toggle",
                        "Thin dark lines on silhouettes and creases (Filament renderer only). A stylised look; "
                        "costs about 2-3 ms per frame."),
                SetItem("fullscreen", "Fullscreen", "toggle", "Use the whole screen at native resolution. F11 "
                                                              "toggles it at any time."),
                SetItem("fov", "Field of view", "slider", "Vertical camera field of view in the simulator.",
                        lo=30, hi=90, step=5, fmt=lambda v: f"{int(round(v))}°"),
                SetItem("render_scale", "Resolution scale", "slider",
                        "Extra scale on top of the quality preset. Lower it if the frame rate drops.",
                        lo=0.5, hi=1.0, step=0.05)],
            1: [SetItem("sound", "Sound", "toggle", "All sound effects and ambience on or off (mute)."),
                SetItem("master_volume", "Master volume", "slider", "Overall loudness."),
                SetItem("sfx_volume", "Effects volume", "slider", "Footsteps, servos, buzzer events and UI sounds."),
                SetItem("ambient_volume", "Ambience volume", "slider",
                        "Looping world ambience: wind, birds, waves, room tone. All sounds are synthesised.")],
            2: [SetItem("rumble", "Controller rumble", "toggle",
                        "Vibration on IR detection, obstacle contacts and mode changes (if the pad supports it)."),
                SetItem("invert_camera_y", "Invert camera Y", "toggle", "Right stick / mouse vertical camera axis."),
                SetItem("stick_deadzone", "Stick deadzone", "slider",
                        "Radial deadzone of both sticks. Raise it if the robot creeps when the sticks are released.",
                        lo=0.0, hi=0.30, step=0.01, fmt=lambda v: f"{v:.2f}"),
                SetItem("show_hud", "Show HUD", "toggle", "Telemetry panels in the simulator (LS click / H)."),
                SetItem("show_minimap", "Minimap", "toggle", "Top-right map with obstacles and the path trail."),
                SetItem("show_ir_overlay", "IR beam overlay", "toggle",
                        "Draw the two IR sensor beams in 3-D (green, red on detection). RB / I."),
                SetItem("show_controller_overlay", "Controller overlay", "toggle",
                        "Small live pad display with mapping hints at the bottom of the screen.")],
            3: [SetItem("enclosure", "Buck converter enclosure", "choice",
                        "Enclosure assumed by the buck-converter thermal model shown in the HUD and the failure "
                        "scenario. Closed shell = the robot as built. Model estimate, not a measurement.",
                        options=tuple((e, ENCLOSURE_LABELS[e]) for e in ENCLOSURES)),
                SetItem("last_mode", "Start mode", "choice", "Mode of the remote's MODE switch at start.",
                        options=(("manual", "Manual"), ("auto", "Autonomous"))),
                SetItem("reset", "Reset all settings", "button", "Restore every setting to its default value.")],
        }

    def cur_items(self) -> List[SetItem]:
        return self.items[self.tab]

    def signature(self):
        a = getattr(self.app.settings, "audio", None)
        vals = tuple(repr(self.get(it)) for it in self.cur_items())
        return ("settings", self.tab, self.focus, round(self.tab_anim, 3),
                tuple(sorted((k, round(v, 2)) for k, v in self.anim.items())), vals,
                a.status if (a is not None and self.tab == 1) else None, self.app.pad.connected)

    # ------------------------------------------------------------ values
    def get(self, it: SetItem):
        return getattr(self.app.settings, it.key, None)

    def set(self, it: SetItem, v) -> None:
        st = self.app.settings
        if it.key == "fullscreen":
            self.app.set_fullscreen(bool(v))
        else:
            setattr(st, it.key, v)
        self.app.settings_dirty = True
        if it.key in ("sound", "master_volume", "sfx_volume", "ambient_volume"):
            a = getattr(st, "audio", None)
            if a is not None:
                try:
                    a.update(0.0)
                except Exception:
                    pass

    def adjust(self, it: SetItem, d: int) -> None:
        if it.kind == "toggle":
            nv = not bool(self.get(it)) if d == 0 else d > 0
            if nv == bool(self.get(it)):
                return
            self.set(it, nv)
            _play(self.app, "toggle_on" if nv else "toggle_off")
        elif it.kind == "slider":
            v = float(self.get(it) or 0.0)
            nv = max(it.lo, min(it.hi, round((v + d * it.step) / it.step) * it.step))
            if abs(nv - v) > 1e-9:
                self.set(it, nv)
                _play(self.app, "slider")
        elif it.kind == "choice":
            opts = [o[0] for o in it.options]
            cur = self.get(it)
            i = opts.index(cur) if cur in opts else 0
            self.set(it, opts[(i + (d or 1)) % len(opts)])
            _play(self.app, "toggle_on")
        elif it.kind == "button" and d == 0:
            self.reset_all()

    def reset_all(self) -> None:
        st = self.app.settings
        fresh = Settings()
        keep = ("last_world", "window_w", "window_h")
        for f in fresh.to_dict():
            if f in ("version",) or f in keep:
                continue
            if f == "fullscreen":
                continue
            setattr(st, f, getattr(fresh, f))
        if st.fullscreen:
            self.app.set_fullscreen(False)
        self.app.settings_dirty = True
        _play(self.app, "select")
        self.app.toasts.push("Settings restored to defaults", T.GOLD)

    # ------------------------------------------------------------ input
    def nav(self, cmd: str) -> None:
        items = self.cur_items()
        if cmd == "back":
            _play(self.app, "back")
            self.app.pop()
        elif cmd == "up":
            if self.focus > 0:
                self.focus -= 1
                _play(self.app, "move")
        elif cmd == "down":
            if self.focus < len(items) - 1:
                self.focus += 1
                _play(self.app, "move")
        elif cmd in ("left", "right"):
            self.adjust(items[self.focus], -1 if cmd == "left" else 1)
        elif cmd in ("prev_tab", "next_tab"):
            self.switch_tab(self.tab + (-1 if cmd == "prev_tab" else 1))
        elif cmd == "accept":
            it = items[self.focus]
            self.adjust(it, 0)

    def switch_tab(self, k: int) -> None:
        k %= len(self.TABS)
        if k != self.tab:
            self.tab = k
            self.focus = 0
            _play(self.app, "move")

    def mouse(self, ev) -> None:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.back_rect.collidepoint(ev.pos):
                _play(self.app, "back")
                self.app.pop()
                return
            for k, r in enumerate(self.tab_rects):
                if r.collidepoint(ev.pos):
                    self.switch_tab(k)
                    return
            for i, r, ctl in self.item_rects:
                if r.collidepoint(ev.pos):
                    self.focus = i
                    it = self.cur_items()[i]
                    if it.kind == "slider" and ctl is not None:
                        self._drag = i
                        self._slide_to(it, ctl, ev.pos[0])
                    else:
                        self.adjust(it, 0)
                    return
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            self._drag = None
        elif ev.type == pygame.MOUSEMOTION:
            if self._drag is not None:
                for i, r, ctl in self.item_rects:
                    if i == self._drag and ctl is not None:
                        self._slide_to(self.cur_items()[i], ctl, ev.pos[0])
                return
            if ev.pos != self._last_mouse:
                self._last_mouse = ev.pos
                for i, r, _ in self.item_rects:
                    if r.collidepoint(ev.pos) and i != self.focus:
                        self.focus = i
                        _play(self.app, "move")
        elif ev.type == pygame.MOUSEWHEEL:
            it = self.cur_items()[self.focus]
            if it.kind in ("slider", "choice"):
                self.adjust(it, 1 if ev.y > 0 else -1)

    def _slide_to(self, it: SetItem, ctl: pygame.Rect, x: int) -> None:
        u = max(0.0, min(1.0, (x - ctl.x) / max(1, ctl.w)))
        v = it.lo + u * (it.hi - it.lo)
        v = round(v / it.step) * it.step
        if abs(v - float(self.get(it) or 0)) > 1e-9:
            self.set(it, v)
            _play(self.app, "slider")

    def update(self, dt: float) -> None:
        super().update(dt)
        self.tab_anim = T.approach(self.tab_anim, float(self.tab), 14.0, dt)
        for i, it in enumerate(self.cur_items()):
            k = f"{self.tab}:{i}"
            self.anim[k] = T.approach(self.anim.get(k, 0.0), 1.0 if i == self.focus else 0.0, 14.0, dt)
            if it.kind == "toggle":
                kk = "tg:" + it.key
                self.anim[kk] = T.approach(self.anim.get(kk, 1.0 if self.get(it) else 0.0),
                                           1.0 if self.get(it) else 0.0, 16.0, dt)

    def draw(self, surf: pygame.Surface, s: float) -> None:
        W, H = surf.get_size()
        M = int(64 * s)
        self.back_rect = self.header(surf, s, "Settings", "Saved automatically to your user profile")
        # tabs
        ty = int(190 * s)
        tx = M
        self.tab_rects = []
        tab_w = [int(T.font(21 * s, "bold").size(t)[0] + 56 * s) for t in self.TABS]
        x = tx
        for k, t in enumerate(self.TABS):
            r = pygame.Rect(x, ty, tab_w[k], int(50 * s))
            self.tab_rects.append(r)
            x += r.w + int(10 * s)
        # animated tab knob
        k0 = int(math.floor(self.tab_anim))
        k1 = min(len(self.TABS) - 1, k0 + 1)
        u = self.tab_anim - k0
        kr = pygame.Rect(int(T.lerp(self.tab_rects[k0].x, self.tab_rects[k1].x, u)), ty,
                         int(T.lerp(self.tab_rects[k0].w, self.tab_rects[k1].w, u)), int(50 * s))
        T.draw_round_rect(surf, kr, T.GOLD, kr.h / 2)
        for k, (t, r) in enumerate(zip(self.TABS, self.tab_rects)):
            on = k == self.tab
            if not on:
                T.draw_round_rect(surf, r, (10, 16, 24, 150), r.h / 2, max(1, s), (255, 255, 255, 40))
            T.draw_text(surf, t, r.center, 21 * s, T.TEXT_DARK if on else T.TEXT_DIM, "bold" if on else "semibold",
                        anchor="center")
        lbx = self.tab_rects[-1].right + int(30 * s)
        T.pad_glyph(surf, "LB", (lbx + 22 * s, ty + 25 * s), s, 28)
        T.pad_glyph(surf, "RB", (lbx + 72 * s, ty + 25 * s), s, 28)
        T.draw_text(surf, "switch tab", (lbx + 104 * s, ty + 25 * s), 17 * s, T.TEXT_MUTED, "medium", anchor="midleft")

        # list panel
        n_items = len(self.cur_items())
        ph = int(44 * s + n_items * 72 * s)
        panel = pygame.Rect(M, ty + int(78 * s), int(min(W * 0.58, 1060 * s)),
                            min(ph, H - ty - int(78 * s) - int(120 * s)))
        T.panel(surf, panel, s, alpha=196, frosted=self.app.backdrop.frosted, frosted_offset=self.app.backdrop.offset)
        items = self.cur_items()
        self.item_rects = []
        y = panel.y + int(22 * s)
        rh = int(66 * s)
        for i, it in enumerate(items):
            f = self.anim.get(f"{self.tab}:{i}", 0.0)
            r = pygame.Rect(panel.x + int(16 * s), y, panel.w - int(32 * s), rh)
            if f > 0.01:
                T.draw_round_rect(surf, r, (255, 255, 255, int(26 * f)), 12 * s, max(1, s),
                                  T.with_alpha(T.GOLD, int(200 * f)))
                bar = pygame.Rect(r.x + int(6 * s), r.y + int(16 * s), max(2, int(4 * s)), r.h - int(32 * s))
                T.draw_round_rect(surf, bar, T.with_alpha(T.GOLD, int(255 * f)), 2 * s)
            T.draw_text(surf, it.label, (r.x + 26 * s, r.centery), 23 * s, T.lerp_color(T.TEXT_DIM, T.TEXT, 0.5 + f / 2),
                        "semibold", anchor="midleft")
            ctl = None
            right = r.right - int(24 * s)
            if it.kind == "toggle":
                on = self.anim.get("tg:" + it.key, 0.0)
                sw = T.toggle_switch(surf, (right - 64 * s, r.centery), s, on, f)
                T.draw_text(surf, "On" if self.get(it) else "Off", (sw.x - 16 * s, r.centery), 19 * s,
                            T.GOLD_HI if self.get(it) else T.TEXT_MUTED, "semibold", anchor="midright")
            elif it.kind == "slider":
                ctl = pygame.Rect(right - int(330 * s), r.centery - int(12 * s), int(250 * s), int(24 * s))
                v = float(self.get(it) or 0.0)
                T.slider(surf, ctl, s, (v - it.lo) / max(1e-9, it.hi - it.lo), f)
                T.draw_text(surf, it.fmt(v), (right, r.centery), 20 * s, T.TEXT, "semibold", anchor="midright",
                            mono=False)
            elif it.kind == "choice":
                opts = list(it.options)
                cur = self.get(it)
                lab = next((o[1] for o in opts if o[0] == cur), str(cur))
                cw = int(330 * s)
                cr = pygame.Rect(right - cw, r.centery - int(20 * s), cw, int(40 * s))
                T.draw_round_rect(surf, cr, (8, 12, 18, 170), cr.h / 2, max(1, s), (255, 255, 255, 40 + int(80 * f)))
                T.chevron(surf, (cr.x + 22 * s, cr.centery), 13 * s, "left", T.GOLD if f > 0.5 else T.TEXT_MUTED, 2.6 * s)
                T.chevron(surf, (cr.right - 22 * s, cr.centery), 13 * s, "right", T.GOLD if f > 0.5 else T.TEXT_MUTED,
                          2.6 * s)
                T.draw_text(surf, lab, cr.center, 19 * s, T.TEXT, "semibold", anchor="center")
            elif it.kind == "button":
                br = pygame.Rect(right - int(220 * s), r.centery - int(21 * s), int(220 * s), int(42 * s))
                T.draw_round_rect(surf, br, T.with_alpha(T.ERR, 60 + int(120 * f)), br.h / 2, max(1, s),
                                  T.with_alpha(T.ERR, 200))
                T.draw_text(surf, "Reset", br.center, 19 * s, T.TEXT, "bold", anchor="center")
            self.item_rects.append((i, r, ctl))
            y += rh + int(6 * s)

        # help panel
        hp = pygame.Rect(panel.right + int(28 * s), panel.y, W - M - panel.right - int(28 * s), int(330 * s))
        if hp.w > 200 * s:
            nl = len(T.wrap_text(items[self.focus].help, 19 * s, hp.w - 56 * s))
            hp.h = int(max(200 * s, 86 * s + nl * 19 * s * 1.32 / 1.18 * 1.18 + (80 if self.tab == 1 else 40) * s))
            T.panel(surf, hp, s, alpha=176, frosted=self.app.backdrop.frosted, frosted_offset=self.app.backdrop.offset)
            it = items[self.focus]
            T.draw_text(surf, it.label, (hp.x + 28 * s, hp.y + 26 * s), 26 * s, T.TEXT, "bold")
            bar = pygame.Rect(hp.x + int(28 * s), hp.y + int(66 * s), int(60 * s), max(2, int(3 * s)))
            T.draw_round_rect(surf, bar, T.GOLD, 2 * s)
            T.draw_paragraph(surf, it.help, pygame.Rect(hp.x + 28 * s, hp.y + 86 * s, hp.w - 56 * s, hp.h),
                             19 * s, T.TEXT_DIM)
            # sound status line
            if self.tab == 1:
                a = getattr(self.app.settings, "audio", None)
                st = a.status if a is not None else "audio engine unavailable"
                T.draw_text(surf, f"Audio: {st}", (hp.x + 28 * s, hp.bottom - 40 * s), 16 * s, T.TEXT_MUTED, "medium")
        self.app.draw_footer(surf, s, [("A", "Change"), ("DPAD", "Adjust"), ("B", "Back")],
                             [("key:Enter", "Change"), ("key:Esc", "Back")])


# ----------------------------------------------------------------------------- controller test
class ControllerScreen(Screen):
    title = "Controller Test & Setup"
    ACTIONS = (("rumble", "Rumble test"), ("learn", "Learn mapping (D-input pads)"),
               ("forget", "Forget saved mapping"), ("diag", "Run Windows diagnostics again"))

    def __init__(self, app: "MenuApp") -> None:
        super().__init__(app)
        self.focus = 0
        self.anim = [0.0] * len(self.ACTIONS)
        self.diag: Optional[Dict[str, Any]] = None
        self.diag_future = None
        self.diag_t0 = 0.0
        self.wizard = None
        self.wiz_msg = ""
        self.hold_b = 0.0
        self.action_rects: List[pygame.Rect] = []
        self.back_rect = pygame.Rect(0, 0, 0, 0)
        self.press_flash: Dict[str, float] = {}
        self._last_mouse = (-1, -1)

    def signature(self):
        pad = self.app.pad
        d = self.diag
        wz = self.wizard
        return ("ctl", self.focus, tuple(round(v, 2) for v in self.anim), id(d), None if d else int(self.t * 30),
                pad.connected, pad.label, pad.backend, pad.mapping, pad.battery,
                (wz.index, wz.done, wz.prompt) if wz is not None else None)

    @property
    def wants_nav(self) -> bool:
        return self.wizard is None or not getattr(self.wizard, "active", False)

    def enter(self) -> None:
        self.run_diag()

    def run_diag(self) -> None:
        try:
            from ..input import diagnose_in_background
            sdl = self.app.gamepad.sdl_devices() if self.app.gamepad is not None else None
            self.diag_future = diagnose_in_background(sdl_devices=sdl)
            self.diag_t0 = time.perf_counter()
            self.diag = None
        except Exception as e:
            self.diag = {"status": "error", "headline": f"Diagnostics unavailable: {e}", "hints": []}

    def diag_done(self) -> bool:
        return self.diag is not None

    def do_action(self, key: str) -> None:
        gm = self.app.gamepad
        if key == "rumble":
            ok = False
            if gm is not None:
                try:
                    ok = gm.rumble_preset("test")
                except Exception:
                    ok = False
            _play(self.app, "select" if ok else "error")
            self.app.toasts.push("Rumble pulse sent" if ok else
                                 ("Rumble is off in Settings" if not self.app.settings.rumble else
                                  "This controller does not support rumble"), T.GOLD if ok else T.WARN)
        elif key == "learn":
            if gm is None:
                _play(self.app, "error")
                return
            from ..input import LearnWizard
            wz = LearnWizard(gm)
            if wz.error:
                _play(self.app, "error")
                self.app.toasts.push(wz.error, T.WARN, 5)
                return
            self.wizard = wz
            self.wiz_msg = ""
            _play(self.app, "select")
        elif key == "forget":
            try:
                from ..input.gamepad import remove_override
                pad = self.app.pad
                ok = bool(pad.guid) and remove_override(pad.guid, gm.map_file if gm else None)
                if ok and gm is not None:
                    gm.reload_overrides()
                _play(self.app, "select" if ok else "error")
                self.app.toasts.push("Saved mapping removed" if ok else "No saved mapping for this controller",
                                     T.GOLD if ok else T.TEXT_MUTED)
            except Exception as e:
                _play(self.app, "error")
                self.app.toasts.push(f"Could not remove mapping: {e}", T.ERR)
        elif key == "diag":
            _play(self.app, "select")
            self.run_diag()

    def nav(self, cmd: str) -> None:
        if self.wizard is not None:
            self.wizard_nav(cmd)
            return
        pad = self.app.pad
        if cmd == "back":
            if pad.connected and pad.buttons.get("B"):
                return            # pad B is tested on this screen: hold it to leave (see update)
            _play(self.app, "back")
            self.app.pop()
        elif cmd == "up" and self.focus > 0:
            self.focus -= 1
            _play(self.app, "move")
        elif cmd == "down" and self.focus < len(self.ACTIONS) - 1:
            self.focus += 1
            _play(self.app, "move")
        elif cmd == "accept":
            self.do_action(self.ACTIONS[self.focus][0])

    def wizard_nav(self, cmd: str) -> None:
        wz = self.wizard
        if wz.done:
            if cmd == "accept":
                p = None
                try:
                    p = wz.save()
                except Exception as e:
                    self.app.toasts.push(f"Could not save mapping: {e}", T.ERR)
                self.wizard = None
                _play(self.app, "select" if p else "error")
                if p:
                    self.app.toasts.push(f"Mapping saved ({Path(p).name})", T.OK, 4)
            elif cmd == "back":
                self.wizard = None
                _play(self.app, "back")
                self.app.toasts.push("Mapping discarded", T.TEXT_MUTED)
        elif not wz.active:
            self.wizard = None

    def key_event(self, ev) -> bool:
        """Keyboard control of the wizard (pad input belongs to the wizard while it runs)."""
        if self.wizard is None or ev.type != pygame.KEYDOWN:
            return False
        if self.wizard.active:
            if ev.key == pygame.K_ESCAPE:
                self.wizard.cancel()
                self.wizard = None
                _play(self.app, "back")
                self.app.toasts.push("Learn mapping cancelled - nothing saved", T.TEXT_MUTED)
                return True
            if ev.key in (pygame.K_SPACE, pygame.K_TAB):
                self.wizard.skip()
                _play(self.app, "move")
                return True
            return True
        if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.wizard_nav("accept")
            return True
        if ev.key in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
            self.wizard_nav("back")
            return True
        return False

    def mouse(self, ev) -> None:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.back_rect.collidepoint(ev.pos):
                if self.wizard is not None:
                    self.wizard.cancel()
                    self.wizard = None
                _play(self.app, "back")
                self.app.pop()
                return
            if self.wizard is None:
                for i, r in enumerate(self.action_rects):
                    if r.collidepoint(ev.pos):
                        self.focus = i
                        self.do_action(self.ACTIONS[i][0])
                        return
        elif ev.type == pygame.MOUSEMOTION and ev.pos != self._last_mouse:
            self._last_mouse = ev.pos
            for i, r in enumerate(self.action_rects):
                if r.collidepoint(ev.pos) and i != self.focus:
                    self.focus = i
                    _play(self.app, "move")

    def update(self, dt: float) -> None:
        super().update(dt)
        for i in range(len(self.anim)):
            self.anim[i] = T.approach(self.anim[i], 1.0 if i == self.focus and self.wizard is None else 0.0, 14.0, dt)
        if self.diag is None and self.diag_future is not None and self.diag_future.done():
            try:
                self.diag = self.diag_future.result()
            except Exception as e:
                self.diag = {"status": "error", "headline": f"Diagnostics failed: {e}", "hints": []}
        pad = self.app.pad
        for b in pad.pressed:
            self.press_flash[b] = 1.0
        for b in list(self.press_flash):
            self.press_flash[b] = max(0.0, self.press_flash[b] - dt * 2.5)
        if self.wizard is not None and self.wizard.active:
            try:
                self.wizard.update()
            except Exception as e:
                self.app.toasts.push(f"Wizard stopped: {e}", T.ERR)
                self.wizard = None
        # hold B ~0.8 s to leave
        if pad.connected and pad.buttons.get("B") and self.wizard is None:
            self.hold_b += dt
            if self.hold_b >= 0.8:
                self.hold_b = 0.0
                _play(self.app, "back")
                self.app.pop()
        else:
            self.hold_b = 0.0

    # ------------------------------------------------------------ drawing
    def draw(self, surf: pygame.Surface, s: float) -> None:
        W, H = surf.get_size()
        M = int(64 * s)
        pad = self.app.pad
        self.back_rect = self.header(surf, s, "Controller Test & Setup",
                                     "Live input, rumble, mapping and Windows diagnostics")
        top = int(200 * s)
        bottom = H - int(110 * s)
        left = pygame.Rect(M, top, int((W - 2 * M) * 0.56), bottom - top)
        right = pygame.Rect(left.right + int(28 * s), top, W - M - left.right - int(28 * s), bottom - top)
        T.panel(surf, left, s, alpha=190, frosted=self.app.backdrop.frosted, frosted_offset=self.app.backdrop.offset)
        T.panel(surf, right, s, alpha=196, frosted=self.app.backdrop.frosted, frosted_offset=self.app.backdrop.offset)

        # -- device line
        name = pad.label if pad.connected else "No controller connected"
        T.draw_text(surf, name, (left.x + 32 * s, left.y + 28 * s), 28 * s, T.TEXT if pad.connected else T.TEXT_DIM,
                    "bold")
        if pad.connected:
            bits = [f"backend {pad.backend}", f"mapping {pad.mapping or '-'}"]
            if pad.battery:
                bits.append(f"battery {pad.battery}")
            T.draw_text(surf, "   ·   ".join(bits), (left.x + 32 * s, left.y + 70 * s), 18 * s, T.TEXT_MUTED,
                        "medium")
        else:
            T.draw_text(surf, "Keyboard and mouse remain fully usable. See the diagnostics on the right.",
                        (left.x + 32 * s, left.y + 70 * s), 18 * s, T.TEXT_MUTED, "medium")
        self._left = left
        # readout captions (values are live)
        ry = left.bottom - int(96 * s)
        cw = (left.w - int(64 * s)) / 4
        for i, k in enumerate(("LEFT STICK", "RIGHT STICK", "TRIGGERS", "HELD")):
            T.draw_text(surf, k, (left.x + int(32 * s + i * cw), ry), 14 * s, T.GOLD_HI, "bold", tracking=0.12)


        # -- actions
        y = right.y + int(26 * s)
        T.draw_text(surf, "ACTIONS", (right.x + 28 * s, y), 15 * s, T.GOLD_HI, "bold", tracking=0.16)
        y += int(32 * s)
        self.action_rects = []
        for i, (k, lab) in enumerate(self.ACTIONS):
            r = pygame.Rect(right.x + int(20 * s), y, right.w - int(40 * s), int(50 * s))
            T.button(surf, r, lab, s, focus=self.anim[i], px=21)
            self.action_rects.append(r)
            y += r.h + int(6 * s)
        # -- diagnostics
        y += int(18 * s)
        T.draw_text(surf, "WINDOWS DIAGNOSTICS", (right.x + 28 * s, y), 15 * s, T.GOLD_HI, "bold", tracking=0.16)
        y += int(34 * s)
        box = pygame.Rect(right.x + int(20 * s), y, right.w - int(40 * s), right.bottom - y - int(20 * s))
        T.draw_round_rect(surf, box, (6, 10, 16, 150), 12 * s, max(1, s), (255, 255, 255, 26))
        if self.diag is None:
            T.spinner(surf, (box.x + 36 * s, box.y + 36 * s), 14 * s, self.t, s)
            T.draw_text(surf, "Scanning USB / HID devices, XInput slots and SDL...", (box.x + 66 * s, box.y + 36 * s),
                        18 * s, T.TEXT_DIM, "medium", anchor="midleft")
        else:
            st = str(self.diag.get("status", ""))
            col = T.OK if st == "ready" else (T.ERR if st in ("usb_error", "driver_error", "error") else T.WARN)
            T.aa_circle(surf, col, (box.x + 28 * s, box.y + 34 * s), 8 * s)
            head_lines = T.wrap_text(str(self.diag.get("headline", "")), 21 * s, box.w - 70 * s, "bold")[:2]
            hy = box.y + int(20 * s)
            for ln in head_lines:
                T.draw_text(surf, ln, (box.x + 48 * s, hy), 21 * s, T.TEXT, "bold")
                hy += int(28 * s)
            hy += int(8 * s)
            hints = list(self.diag.get("hints") or [])
            # shrink the text until every hint fits (the Code-43 case has 7 long hints)
            for pxr in (17, 16, 15, 14, 13):
                px = pxr * s
                lh = int(px * 1.32)
                need = sum(lh * len(T.wrap_text(h, px, box.w - 72 * s)) + int(5 * s) for h in hints)
                if hy + need <= box.bottom - 12 * s:
                    break
            for h in hints:
                lines = T.wrap_text(h, px, box.w - 72 * s)
                if hy + lh * len(lines) > box.bottom - 8 * s:
                    T.draw_text(surf, "... (full report: python -m hexapod_twin.input.doctor)", (box.x + 48 * s, hy),
                                px, T.TEXT_MUTED)
                    break
                T.aa_circle(surf, T.GOLD, (box.x + 34 * s, hy + lh / 2), 3 * s)
                for ln in lines:
                    T.draw_text(surf, ln, (box.x + 48 * s, hy), px, T.TEXT_DIM)
                    hy += lh
                hy += int(5 * s)
        self.app.draw_footer(surf, s, [("A", "Activate"), ("DPAD", "Navigate"), ("B", "Hold: back")],
                             [("key:Enter", "Activate"), ("key:Esc", "Back")])

    def draw_live(self, surf: pygame.Surface, s: float) -> None:
        left = getattr(self, "_left", None)
        if left is None:
            return
        pad = self.app.pad
        pr = pygame.Rect(left.x + int(30 * s), left.y + int(110 * s), left.w - int(60 * s), left.h - int(230 * s))
        target = self.wizard.target if (self.wizard is not None and self.wizard.active) else None
        draw_pad(surf, pr, s, pad, self.press_flash, target, self.t)
        ry = left.bottom - int(96 * s)
        vals = (f"{pad.lx:+.2f}  {pad.ly:+.2f}", f"{pad.rx:+.2f}  {pad.ry:+.2f}", f"LT {pad.lt:.2f}  RT {pad.rt:.2f}",
                ", ".join(b for b, v in pad.buttons.items() if v) or "-")
        cw = (left.w - int(64 * s)) / len(vals)
        for i, v in enumerate(vals):
            T.draw_text(surf, v, (left.x + int(32 * s + i * cw), ry + 26 * s), 20 * s, T.TEXT, "regular", mono=True)
        if pad.connected and pad.buttons.get("B") and self.wizard is None:
            T.progress_ring(surf, (left.right - 52 * s, left.y + 48 * s), 18 * s, self.hold_b / 0.8, s, T.ERR, 4)
            T.draw_text(surf, "hold to exit", (left.right - 80 * s, left.y + 48 * s), 16 * s, T.TEXT_DIM, "medium",
                        anchor="midright")
        if self.wizard is not None:
            self.draw_wizard(surf, s, left)

    def draw_wizard(self, surf: pygame.Surface, s: float, area: pygame.Rect) -> None:
        wz = self.wizard
        r = pygame.Rect(0, 0, int(area.w * 0.86), int(190 * s))
        r.midbottom = (area.centerx, area.bottom - int(24 * s))
        T.panel(surf, r, s, alpha=240, tint=(14, 20, 28))
        T.draw_text(surf, "LEARN MAPPING", (r.x + 28 * s, r.y + 22 * s), 15 * s, T.GOLD_HI, "bold", tracking=0.16)
        T.draw_text(surf, wz.prompt, (r.x + 28 * s, r.y + 52 * s), 27 * s, T.TEXT, "bold")
        n = len(wz.steps)
        frac = min(1.0, wz.index / max(1, n))
        bar = pygame.Rect(r.x + int(28 * s), r.y + int(110 * s), r.w - int(56 * s), int(10 * s))
        T.draw_round_rect(surf, bar, (70, 80, 92), bar.h / 2)
        T.draw_round_rect(surf, pygame.Rect(bar.x, bar.y, max(bar.h, int(bar.w * frac)), bar.h), T.GOLD, bar.h / 2)
        if wz.done:
            hint = "Enter / A: save to gamepad_map.json      Esc / B: discard"
        else:
            hint = "Space: skip this input      Esc: cancel (nothing is saved)"
        T.draw_text(surf, hint, (r.x + 28 * s, r.y + 140 * s), 18 * s, T.TEXT_DIM, "medium")


def _chaikin(pts, it=3):
    for _ in range(it):
        out = []
        n = len(pts)
        for i in range(n):
            p0, p1 = pts[i], pts[(i + 1) % n]
            out.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
            out.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
        pts = out
    return pts


# controller silhouette, right half (unit coords: x -0.5..0.5, y about -0.33..0.45); generic, not a brand shape
_PAD_OUTLINE_R = [(0.0, -0.30), (0.20, -0.33), (0.36, -0.31), (0.45, -0.22), (0.49, -0.06), (0.50, 0.12),
                  (0.47, 0.30), (0.41, 0.42), (0.33, 0.45), (0.26, 0.40), (0.19, 0.27), (0.11, 0.20)]


def _pad_outline():
    right = _PAD_OUTLINE_R
    left = [(-x, y) for x, y in reversed(right[1:])]
    return _chaikin(right + [(0.0, 0.19)] + left, 3)


def draw_pad(surf: pygame.Surface, area: pygame.Rect, s: float, pad, flash: Dict[str, float],
             target: Optional[str], t: float) -> None:
    """Procedural, brand-neutral game controller with live state (sticks, triggers, buttons)."""
    # the drawing (triggers included) spans about 1.0 W wide and 0.95 W tall
    W = min(area.w * 0.80, area.h / 1.02)
    cx = area.centerx
    cy = area.y + W * 0.55
    on = pad.connected
    held = pad.buttons if on else {}
    edge = (104, 120, 138)
    body_top, body_bot = (66, 78, 94), (38, 46, 58)
    dark = (20, 26, 34)
    pulse = 0.5 + 0.5 * math.sin(t * 6.0)

    def P(u, v):
        return (cx + u * W, cy + v * W)

    def tgt(*names):
        return target is not None and target in names

    # --- triggers + bumpers (behind the body)
    for side, val, tn, bn in ((-1, pad.lt, "LT", "LB"), (1, pad.rt, "RT", "RB")):
        tr = pygame.Rect(0, 0, int(W * 0.12), int(W * 0.13))
        tr.midbottom = (int(cx + side * W * 0.31), int(cy - W * 0.385))
        T.draw_round_rect(surf, tr, (30, 38, 48), 10 * s, max(1, s), edge)
        fh = int((tr.h - 6 * s) * max(0.0, min(1.0, val)))
        if fh > 0:
            T.draw_round_rect(surf, pygame.Rect(tr.x + int(3 * s), tr.bottom - int(3 * s) - fh, tr.w - int(6 * s), fh),
                              T.GOLD, 7 * s)
        if tgt(tn.lower()):
            T.glow(surf, tr, 10 * s, T.GOLD_GLOW, 0.6 + 0.4 * pulse, 14 * s)
        T.draw_text(surf, tn, (tr.centerx, tr.y - 8 * s), 17 * s, T.TEXT_DIM, "bold", anchor="midbottom")
        T.draw_text(surf, f"{val:.2f}", tr.center, 15 * s, T.TEXT, "semibold", anchor="center", mono=True)

    # --- body (smooth silhouette, gradient fill, rim, soft drop shadow); cached per size
    key = ("padbody", int(W), round(s, 3))
    body = T._cache_get(key)
    if body is None:
        pts = _pad_outline()
        bw, bh = int(W * 1.04), int(W * 0.84)
        ox, oy = bw / 2, W * 0.36
        k = 3
        big = pygame.Surface((bw * k, bh * k), pygame.SRCALPHA)
        poly = [((ox + x * W) * k, (oy + y * W) * k) for x, y in pts]
        pygame.draw.polygon(big, edge + (255,), poly)
        grad = T.vertical_gradient(bw * k, bh * k, [(0, body_top + (255,)), (1, body_bot + (255,))])
        inner = pygame.Surface((bw * k, bh * k), pygame.SRCALPHA)
        shrink = [((ox + x * W * 0.985) * k, (oy + 0.004 * W + y * W * 0.985) * k) for x, y in pts]
        pygame.draw.polygon(inner, (255, 255, 255, 255), shrink)
        inner.blit(grad, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        big.blit(inner, (0, 0))
        bodys = pygame.transform.smoothscale(big, (bw, bh))
        sh = bodys.copy()
        sh.fill((0, 0, 0, 255), special_flags=pygame.BLEND_RGB_MIN)
        sh.fill((255, 255, 255, 110), special_flags=pygame.BLEND_RGBA_MIN)
        try:
            sh = pygame.transform.gaussian_blur(sh, max(2, int(10 * s)))
        except Exception:
            pass
        body = pygame.Surface((bw, bh + int(16 * s)), pygame.SRCALPHA)
        body.blit(sh, (0, int(12 * s)))
        body.blit(bodys, (0, 0))
        T._cache_put(key, body)
    surf.blit(body, (int(cx - body.get_width() / 2), int(cy - W * 0.36)))
    for side, bn in ((-1, "LB"), (1, "RB")):
        br = pygame.Rect(0, 0, int(W * 0.20), int(W * 0.062))
        br.midbottom = (int(cx + side * W * 0.30), int(cy - W * 0.305))
        a = held.get(bn)
        if tgt(bn):
            T.glow(surf, br, br.h / 2, T.GOLD_GLOW, 0.6 + 0.4 * pulse, 14 * s)
        T.draw_round_rect(surf, br, T.GOLD if a else (84, 98, 116), br.h / 2, max(1, s), edge)
        T.draw_text(surf, bn, br.center, 16 * s, T.TEXT_DARK if a else T.TEXT, "bold", anchor="center")

    # --- sticks
    def stick(u, v, x, y, click, names):
        c = P(u, v)
        R = W * 0.085
        T.aa_circle(surf, dark, c, R)
        T.aa_circle(surf, (78, 90, 106), c, R, max(1, int(2 * s)))
        if tgt(*names):
            T.aa_circle(surf, T.with_alpha(T.GOLD_GLOW, int(90 + 140 * pulse)), c, R + 6 * s, max(2, int(4 * s)))
        kk = (c[0] + x * R * 0.5, c[1] - y * R * 0.5)
        pressed = bool(held.get(click))
        T.aa_circle(surf, (0, 0, 0, 120), (kk[0], kk[1] + 3 * s), R * 0.64)
        T.aa_circle(surf, T.GOLD if pressed else (118, 132, 150), kk, R * 0.64)
        T.aa_circle(surf, T.GOLD_HI if pressed else (146, 160, 178), kk, R * 0.47)
        if abs(x) > 0.02 or abs(y) > 0.02:
            pygame.draw.aaline(surf, T.GOLD_HI, c, kk)
        T.draw_text(surf, click, (c[0], c[1] + R + 10 * s), 14 * s, T.TEXT_MUTED, "bold", anchor="midtop")

    stick(-0.30, -0.10, pad.lx, pad.ly, "LS", ("lx", "ly", "LS"))
    stick(0.14, 0.10, pad.rx, pad.ry, "RS", ("rx", "ry", "RS"))

    # --- d-pad
    dc = P(-0.14, 0.10)
    arm_w, arm_l = W * 0.052, W * 0.15
    T.aa_circle(surf, dark, dc, arm_l * 0.66)
    for name, (ux, uy), dname in (("DPAD_UP", (0, -1), "up"), ("DPAD_DOWN", (0, 1), "down"),
                                  ("DPAD_LEFT", (-1, 0), "left"), ("DPAD_RIGHT", (1, 0), "right")):
        rr = pygame.Rect(0, 0, int(arm_w if ux == 0 else arm_l * 0.5), int(arm_l * 0.5 if ux == 0 else arm_w))
        rr.center = (int(dc[0] + ux * arm_l * 0.26), int(dc[1] + uy * arm_l * 0.26))
        a = held.get(name)
        if tgt(name):
            T.glow(surf, rr, 4 * s, T.GOLD_GLOW, 0.6 + 0.4 * pulse, 10 * s)
        T.draw_round_rect(surf, rr, T.GOLD if a else (130, 142, 158), 4 * s)
        T.arrow(surf, (rr.centerx + ux * rr.w * 0.1, rr.centery + uy * rr.h * 0.1), arm_w * 0.5, dname,
                T.TEXT_DARK if a else (74, 84, 98))
    cr = pygame.Rect(0, 0, int(arm_w), int(arm_w))
    cr.center = (int(dc[0]), int(dc[1]))
    pygame.draw.rect(surf, (130, 142, 158), cr)

    # --- face buttons
    fc = P(0.30, -0.10)
    d = W * 0.068
    for name, (ux, uy) in (("Y", (0, -1)), ("A", (0, 1)), ("X", (-1, 0)), ("B", (1, 0))):
        c = (fc[0] + ux * d, fc[1] + uy * d)
        a = bool(held.get(name))
        fl = flash.get(name, 0.0)
        if tgt(name):
            T.aa_circle(surf, T.with_alpha(T.GOLD_GLOW, int(110 + 130 * pulse)), c, d * 0.62 + 6 * s)
        if a or fl > 0:
            T.aa_circle(surf, T.with_alpha(T.PAD_COLORS[name], int(120 * max(fl, 1.0 if a else 0))), c, d * 0.85)
        col = T.PAD_COLORS[name] if a else T.lerp_color(T.PAD_COLORS[name], (52, 60, 72), 0.30 if on else 0.55)
        T.aa_circle(surf, (0, 0, 0, 120), (c[0], c[1] + 3 * s), d * 0.52)
        cc = (c[0], c[1] + (2 * s if a else 0))
        T.aa_circle(surf, T.lerp_color(col, (255, 255, 255), 0.18) if a else col, cc, d * 0.52)
        T.draw_text(surf, name, cc, d * 0.56, (255, 255, 255), "extrabold", anchor="center")

    # --- centre buttons + guide
    for name, u in (("BACK", -0.07), ("START", 0.07)):
        c = P(u, -0.12)
        rr = pygame.Rect(0, 0, int(W * 0.06), int(W * 0.032))
        rr.center = (int(c[0]), int(c[1]))
        a = held.get(name)
        if tgt(name):
            T.glow(surf, rr, rr.h / 2, T.GOLD_GLOW, 0.6 + 0.4 * pulse, 10 * s)
        T.draw_round_rect(surf, rr, T.GOLD if a else (124, 136, 152), rr.h / 2)
        T.draw_text(surf, name, (rr.centerx, rr.bottom + 6 * s), 12 * s, T.TEXT_MUTED, "bold", anchor="midtop")
    g = P(0.0, -0.235)
    a = held.get("GUIDE")
    T.aa_circle(surf, (0, 0, 0, 90), (g[0], g[1] + 2 * s), W * 0.035)
    T.aa_circle(surf, T.GOLD if a else (92, 106, 124), g, W * 0.035)
    T.logo_mark(surf, g, W * 0.06, T.TEXT_DARK if a else (36, 44, 54), T.GOLD if a else (92, 106, 124))
    if not on:
        ov = pygame.Rect(0, 0, int(W * 0.62), int(60 * s))
        ov.center = (int(cx), int(cy + W * 0.02))
        T.draw_round_rect(surf, ov, (10, 14, 20, 230), ov.h / 2, max(1, s), (255, 255, 255, 50))
        T.draw_text(surf, "Connect a controller to test it", ov.center, 21 * s, T.TEXT, "semibold", anchor="center")


# ----------------------------------------------------------------------------- help
HELP_TIPS = (
    ("Pick a project.", "Robot Library on the main menu chooses the robot for Simulate, Sensor Lab and Studio: "
                        "Hexapod H1 is the physical robot, Mk2 the virtual prototype with sensors."),
    ("Start in the Lab (Autonomous).", "The robot arms itself after 2 s, stands up and avoids the crates with its "
                                       "two IR sensors: left hit = turn right 60°, both = back up."),
    ("Show the heading PID.", "Press LB to switch the IMU heading PID off: the heading drifts. Press LB again and "
                              "it locks back on."),
    ("Drive it yourself.", "Press X for MANUAL, A to stand up, then walk with the left stick and turn with the "
                           "right stick. RT = turbo, LT = precision."),
    ("Explain the failure.", "Pause (START) > Failure scenario: the buck converter overheats in the closed shell "
                             "(model estimate, accelerated time). Re-run with vents + fan to compare."),
    ("Labelling.", "Everything shown is simulated (digital twin). Thermal numbers are model estimates with "
                   "stated assumptions, not measurements."),
)

_STICK_GLYPH = {"Left stick": "L", "Right stick X": "R", "Right stick Y": "R", "D-pad up/down": "DPAD",
                "D-pad left/right": "DPAD", "BACK / VIEW": "BACK", "START / MENU": "START",
                "LS click": "LS", "RS click": "RS"}


class HelpScreen(Screen):
    title = "Help"

    def signature(self):
        return ("help", self.app.pad.connected)

    def __init__(self, app: "MenuApp") -> None:
        super().__init__(app)
        self.back_rect = pygame.Rect(0, 0, 0, 0)

    def mouse(self, ev) -> None:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.back_rect.collidepoint(ev.pos):
            _play(self.app, "back")
            self.app.pop()

    def nav(self, cmd: str) -> None:
        if cmd in ("back", "accept"):
            _play(self.app, "back")
            self.app.pop()

    def draw(self, surf: pygame.Surface, s: float) -> None:
        from ..input import KEY_BINDINGS, MOUSE_BINDINGS, PAD_BINDINGS
        W, H = surf.get_size()
        M = int(64 * s)
        self.back_rect = self.header(surf, s, "Help & Controls",
                                     "The gamepad maps 1:1 onto Hexapod H1's NRF24 remote")
        top = int(196 * s)
        bottom = H - int(100 * s)
        lw = int((W - 2 * M) * 0.53)
        left = pygame.Rect(M, top, lw, bottom - top)
        right = pygame.Rect(left.right + int(26 * s), top, W - M - left.right - int(26 * s), bottom - top)
        fr, fo = self.app.backdrop.frosted, self.app.backdrop.offset
        T.panel(surf, left, s, alpha=200, frosted=fr, frosted_offset=fo)
        # gamepad table
        x0 = left.x + int(28 * s)
        y = left.y + int(24 * s)
        T.draw_text(surf, "GAMEPAD", (x0, y), 15 * s, T.GOLD_HI, "bold", tracking=0.16)
        cx_act = x0 + int(140 * s)
        cx_rem = left.x + int(left.w * 0.66)
        T.draw_text(surf, "TWIN ACTION", (cx_act, y), 13 * s, T.TEXT_MUTED, "bold", tracking=0.12)
        T.draw_text(surf, "REAL REMOTE", (cx_rem, y), 13 * s, T.TEXT_MUTED, "bold", tracking=0.12)
        y += int(30 * s)
        n = len(PAD_BINDINGS)
        rh = (left.bottom - y - int(18 * s)) / n
        px = min(19.0, rh / s * 0.52) * s
        for i, (ctl, act, rem) in enumerate(PAD_BINDINGS):
            ry = y + i * rh
            if i % 2 == 0:
                T.draw_round_rect(surf, pygame.Rect(left.x + int(12 * s), int(ry), left.w - int(24 * s), int(rh)),
                                  (255, 255, 255, 12), 8 * s)
            g = _STICK_GLYPH.get(ctl, ctl.split(" ")[0])
            T.pad_glyph(surf, g, (x0 + 22 * s, ry + rh / 2), s, min(30, rh / s * 0.78))
            small = {"Right stick X": "X", "Right stick Y": "Y", "D-pad up/down": "up/dn",
                     "D-pad left/right": "lt/rt"}.get(ctl, "")
            if small:
                T.draw_text(surf, small, (x0 + 46 * s, ry + rh / 2), 14 * s, T.TEXT_MUTED, "bold", anchor="midleft")
            T.draw_text(surf, act, (cx_act, ry + rh / 2), px, T.TEXT, "semibold", anchor="midleft")
            T.draw_text(surf, rem, (cx_rem, ry + rh / 2), px * 0.94, T.GOLD_HI if rem != "-" else T.TEXT_MUTED,
                        "medium", anchor="midleft")
        # keyboard + mouse
        kb_h = int(right.h * 0.52)
        kb = pygame.Rect(right.x, right.y, right.w, kb_h)
        T.panel(surf, kb, s, alpha=200, frosted=fr, frosted_offset=fo)
        T.draw_text(surf, "KEYBOARD & MOUSE", (kb.x + 28 * s, kb.y + 24 * s), 15 * s, T.GOLD_HI, "bold", tracking=0.16)
        items = list(KEY_BINDINGS) + list(MOUSE_BINDINGS)
        half = (len(items) + 1) // 2
        colw = (kb.w - int(56 * s)) / 2
        y0 = kb.y + int(58 * s)
        rh2 = (kb.bottom - y0 - int(14 * s)) / half
        kpx = min(17.0, rh2 / s * 0.55) * s
        for i, (k, a) in enumerate(items):
            c = i // half
            r = i % half
            x = kb.x + int(28 * s + c * colw)
            yy = y0 + r * rh2 + rh2 / 2
            T.draw_text(surf, k, (x, yy), kpx, T.TEXT, "bold", anchor="midleft")
            T.draw_text(surf, a, (x + colw * 0.50, yy), kpx, T.TEXT_DIM, "regular", anchor="midleft")
        # tips
        tp = pygame.Rect(right.x, kb.bottom + int(22 * s), right.w, right.bottom - kb.bottom - int(22 * s))
        T.panel(surf, tp, s, alpha=200, frosted=fr, frosted_offset=fo)
        T.draw_text(surf, "PRESENTATION TIPS", (tp.x + 28 * s, tp.y + 24 * s), 15 * s, T.GOLD_HI, "bold",
                    tracking=0.16)
        yy = tp.y + int(56 * s)
        tpx = 16.5 * s
        for head, body in HELP_TIPS:
            lines = T.wrap_text(head + "  " + body, tpx, tp.w - 76 * s)
            lh = int(tpx * 1.34)
            if yy + lh * len(lines) > tp.bottom - 10 * s:
                break
            T.aa_circle(surf, T.GOLD, (tp.x + 36 * s, yy + lh / 2), 4 * s)
            first = True
            for ln in lines:
                if first and ln.startswith(head):
                    hr = T.draw_text(surf, head, (tp.x + 52 * s, yy), tpx, T.TEXT, "bold")
                    T.draw_text(surf, ln[len(head):], (hr.right, yy), tpx, T.TEXT_DIM)
                else:
                    T.draw_text(surf, ln, (tp.x + 52 * s, yy), tpx, T.TEXT_DIM)
                first = False
                yy += lh
            yy += int(8 * s)
        self.app.draw_footer(surf, s, [("B", "Back")], [("key:Esc", "Back")])


# ----------------------------------------------------------------------------- results gallery
RESULT_CAPTIONS = {
    "fig_auto_arena_map": "Autonomous run: path through the arena (IR avoidance)",
    "fig_auto_timeline": "Autonomous run: IR detections and manoeuvres over time",
    "fig_autotune": "Heading PID auto-tune convergence",
    "fig_buck_losses": "Buck converter losses vs current (model estimate)",
    "fig_buck_thermal": "Buck converter temperature in a walking session (model estimate)",
    "fig_gait_diagram": "Tripod gait diagram",
    "fig_pid_on_off": "Heading hold: PID on vs off",
    "fig_power_current": "Servo-rail current while standing and walking",
    "fig_power_joint_util": "Joint torque utilisation",
    "fig_power_runtime": "Battery runtime estimate",
    "fig_power_voltage_reach": "Supply voltage vs reach",
    "fig_static_topview": "Static analysis: top view",
    "fig_static_workspace": "Static analysis: leg workspace",
    "fig_turn_step": "Turn step response",
    "hero_1_ir_detection": "IR detection close-up",
    "hero_2_turning": "Avoidance turn",
    "hero_3_walking_closeup": "Walking close-up",
    "hero_4_arena_overview": "Arena overview",
    "render_morph_gallery": "Configurator: morphology gallery",
    "render_morph_hexapod": "Hexapod (as built)",
    "render_morph_octopod": "Octopod variant",
    "render_morph_quadruped": "Quadruped variant",
    "twin_autonomous_poster": "Autonomous run (video poster)",
    "twin_pid_on_off_poster": "Heading PID on / off comparison (video poster)",
    "fig_actuator_comparison": "Actuator comparison: torque margin, current, power, temperature and latency",
    "fig_power_tree": "Power tree: battery, regulators, rails and loads (simulated)",
    "fig_component_thermal": "Component thermal network: temperatures vs limits (model estimate)",
}


def list_results() -> List[Path]:
    p = _paths()
    root = p.results_dir()
    out: List[Path] = []
    try:
        if root.is_dir():
            out += sorted(x for x in root.glob("*.png") if not x.name.startswith("_"))
            w = root / "worlds"
            if w.is_dir():
                out += sorted(w.glob("*.png"))
    except Exception:
        pass
    if not out:
        try:
            out = sorted(p.asset_path("heroes").glob("*.jpg"))
        except Exception:
            out = []
    return out


def caption_for(path: Path) -> str:
    stem = path.stem
    if path.parent.name == "worlds" or path.parent.name == "heroes":
        return f"World: {stem.replace('_', ' ').title()} (simulated test environment)"
    return RESULT_CAPTIONS.get(stem, stem.replace("_", " ").capitalize())


class ResultsScreen(Screen):
    title = "Results & Figures"
    dim = 0.75

    def __init__(self, app: "MenuApp") -> None:
        super().__init__(app)
        self.files = list_results()
        self.index = 0
        self.images: Dict[tuple, pygame.Surface] = {}
        self.thumbs: Dict[int, pygame.Surface] = {}
        self.back_rect = pygame.Rect(0, 0, 0, 0)
        self.open_rect = pygame.Rect(0, 0, 0, 0)
        self.thumb_rects: List[Tuple[int, pygame.Rect]] = []
        self.strip = 0.0
        self.view_size = (0, 0)
        self.fade = 1.0

    def signature(self):
        vw, vh = self.view_size
        have = (self.index, vw, vh) in self.images
        return ("results", self.index, round(self.strip, 3), round(self.fade, 2), have, len(self.thumbs),
                None if have else int(self.t * 30), self.view_size, self.app.pad.connected)

    def nav(self, cmd: str) -> None:
        if cmd == "back":
            _play(self.app, "back")
            self.app.pop()
        elif cmd in ("left", "prev_tab", "up"):
            self.go(self.index - 1)
        elif cmd in ("right", "next_tab", "down"):
            self.go(self.index + 1)
        elif cmd in ("accept", "start"):
            self.open_folder()

    def go(self, i: int) -> None:
        if not self.files:
            return
        i = max(0, min(len(self.files) - 1, i))
        if i != self.index:
            self.index = i
            self.fade = 0.0
            _play(self.app, "move")

    def open_folder(self) -> None:
        p = self.files[self.index].parent if self.files else _paths().results_dir()
        ok = open_in_explorer(p)
        _play(self.app, "select" if ok else "error")
        self.app.toasts.push(f"Opened {p}" if ok else "Results folder not available in this build",
                             T.GOLD if ok else T.WARN)

    def mouse(self, ev) -> None:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.back_rect.collidepoint(ev.pos):
                _play(self.app, "back")
                self.app.pop()
            elif self.open_rect.collidepoint(ev.pos):
                self.open_folder()
            else:
                for i, r in self.thumb_rects:
                    if r.collidepoint(ev.pos):
                        self.go(i)
                        return
        elif ev.type == pygame.MOUSEWHEEL:
            self.go(self.index - (1 if ev.y > 0 else -1))

    def update(self, dt: float) -> None:
        super().update(dt)
        self.fade = min(1.0, self.fade + dt / 0.25)
        self.strip = T.approach(self.strip, float(self.index), 10.0, dt)
        for key, res in self.app.loader_results("res"):
            if res is None:
                continue
            (w, h), data = res
            surf = pygame.image.frombuffer(data, (w, h), "RGB").convert()
            if key[1] == "thumb":
                self.thumbs[key[2]] = surf
            else:
                self.images[(key[2], key[3], key[4])] = surf
        # request current + neighbours
        vw, vh = self.view_size
        if vw > 0:
            for i in (self.index, self.index + 1, self.index - 1):
                if 0 <= i < len(self.files):
                    k = ("res", "full", i, vw, vh)
                    if (i, vw, vh) not in self.images:
                        self.app.loader.request(k, lambda p=self.files[i], w=vw, h=vh: _pil_fit(p, w, h))
            for i in range(len(self.files)):
                if i not in self.thumbs:
                    self.app.loader.request(("res", "thumb", i), lambda p=self.files[i]: _pil_fit(p, 220, 124))

    def draw(self, surf: pygame.Surface, s: float) -> None:
        W, H = surf.get_size()
        M = int(64 * s)
        n = len(self.files)
        self.back_rect = self.header(surf, s, "Results & Figures",
                                     "Figures and renders generated by the digital twin (simulation)")
        # open folder button
        self.open_rect = pygame.Rect(0, 0, int(240 * s), int(50 * s))
        self.open_rect.topright = (W - M, int(56 * s))
        hov = self.open_rect.collidepoint(pygame.mouse.get_pos())
        T.draw_round_rect(surf, self.open_rect, (255, 255, 255, 46 if hov else 26), self.open_rect.h / 2, max(1, s),
                          (255, 255, 255, 70))
        T.pad_glyph(surf, "A", (self.open_rect.x + 30 * s, self.open_rect.centery), s, 28)
        T.draw_text(surf, "Open folder", (self.open_rect.x + 56 * s, self.open_rect.centery), 20 * s, T.TEXT,
                    "semibold", anchor="midleft")
        if not n:
            T.draw_text(surf, "No result images found in this build.", (W // 2, H // 2), 26 * s, T.TEXT_DIM, "semibold",
                        anchor="center")
            self.app.draw_footer(surf, s, [("B", "Back")], [("key:Esc", "Back")])
            return
        strip_h = int(150 * s)
        view = pygame.Rect(M, int(180 * s), W - 2 * M, H - int(180 * s) - strip_h - int(120 * s))
        self.view_size = (view.w - int(40 * s), view.h - int(40 * s))
        T.panel(surf, view, s, alpha=215, tint=(10, 14, 20))
        img = self.images.get((self.index, self.view_size[0], self.view_size[1]))
        if img is not None:
            r = img.get_rect(center=view.center)
            if self.fade < 1:
                img.set_alpha(int(255 * T.ease_out_cubic(self.fade)))
            surf.blit(img, r)
            img.set_alpha(None)
        else:
            T.spinner(surf, view.center, 22 * s, self.t, s)
        # caption
        cap = caption_for(self.files[self.index])
        cy = view.bottom + int(18 * s)
        T.draw_text(surf, cap, (M, cy), 24 * s, T.TEXT, "bold")
        T.draw_text(surf, f"{self.files[self.index].name}   ·   {self.index + 1} / {n}", (W - M, cy + 4 * s), 17 * s,
                    T.TEXT_MUTED, "regular", anchor="topright", mono=True)
        # thumbnail strip
        ty = cy + int(48 * s)
        tw, th = int(176 * s), int(99 * s)
        gap = int(14 * s)
        visible = max(1, (W - 2 * M) // (tw + gap))
        first = max(0.0, min(self.strip - (visible - 1) / 2, max(0, n - visible)))
        self.thumb_rects = []
        clip = surf.get_clip()
        surf.set_clip(pygame.Rect(M - int(8 * s), ty - int(10 * s), W - 2 * M + int(16 * s), th + int(20 * s)))
        for i in range(n):
            x = M + (i - first) * (tw + gap)
            if x < M - tw - gap or x > W:
                continue
            r = pygame.Rect(int(x), ty, tw, th)
            self.thumb_rects.append((i, r))
            sel = i == self.index
            t = self.thumbs.get(i)
            T.draw_round_rect(surf, r, (8, 12, 18, 220), 8 * s)
            if t is not None:
                ts = pygame.transform.smoothscale(t, (tw - 4, int((tw - 4) * t.get_height() / max(1, t.get_width()))))
                if ts.get_height() > th - 4:
                    ts = pygame.transform.smoothscale(t, (int((th - 4) * t.get_width() / max(1, t.get_height())), th - 4))
                surf.blit(ts, ts.get_rect(center=r.center))
            if not sel:
                dim = pygame.Surface(r.size, pygame.SRCALPHA)
                dim.fill((10, 14, 20, 120))
                surf.blit(dim, r)
            T.draw_round_rect(surf, r, (0, 0, 0, 0), 8 * s, max(1, (3 if sel else 1) * s),
                              T.GOLD if sel else (255, 255, 255, 40))
        surf.set_clip(clip)
        self.app.draw_footer(surf, s, [("DPAD", "Browse"), ("A", "Open folder"), ("B", "Back")],
                             [("key:Enter", "Open folder"), ("key:Esc", "Back")])


# ----------------------------------------------------------------------------- systems analysis
SYSTEMS_FIGURES = ("fig_actuator_comparison", "fig_power_tree", "fig_component_thermal", "fig_buck_thermal")
VALIDATION_PAGE = Path("<hardware-validation>")
_GLYPH_FIX = str.maketrans({"µ": "μ", "Ω": "Ω", "→": "->"})
LEVEL_COLORS = {"FAIL": T.ERR, "WARN": T.WARN, "PASS": T.OK}


def systems_figures() -> List[Path]:
    """The four systems figures: ``results/`` from source, ``app/assets/figures`` in a frozen build."""
    p = _paths()
    out = []
    for stem in SYSTEMS_FIGURES:
        for cand in (p.results_dir() / f"{stem}.png", p.asset_path("figures", f"{stem}.png"),
                     p.asset_path("figures", f"{stem}.jpg")):
            if cand.is_file():
                out.append(cand)
                break
    return out


def validation_report(config: Optional[Path]) -> Dict[str, Any]:
    """Hardware validation of a robot config as plain data (runs in the loader thread)."""
    from ..hardware import hardware_report
    rep_ = hardware_report(str(config) if config else None)
    checks = [dict(level=c.level, area=c.area, message=str(c.message).translate(_GLYPH_FIX),
                   fix=str(c.fix or "").translate(_GLYPH_FIX)) for c in rep_.sorted_checks()]
    return dict(summary=dict(rep_.summary), checks=checks)


class SystemsAnalysisScreen(ResultsScreen):
    """Systems Analysis: actuator / power / thermal figures, the hardware validation report of the
    active project, then every other result figure."""
    title = "Systems Analysis"

    def __init__(self, app: "MenuApp") -> None:
        super().__init__(app)
        sysf = systems_figures()
        rest = [f for f in list_results() if f.stem not in SYSTEMS_FIGURES]
        self.n_sys = len(sysf) + 1
        self.files = sysf + [VALIDATION_PAGE] + rest
        self.index = 0
        self.report: Optional[Dict[str, Any]] = None
        self.report_err: Optional[str] = None
        cfg = app.project_config()
        self._vkey = ("val", app.project.id)
        app.loader.request(self._vkey, lambda c=cfg: validation_report(c))

    def signature(self):
        return super().signature() + (self.report is not None, self.report_err)

    def caption(self, i: int) -> str:
        f = self.files[i]
        if f == VALIDATION_PAGE:
            return f"Hardware validation: {self.app.project.title}"
        return caption_for(f)

    def open_folder(self) -> None:
        if self.files and self.files[self.index] == VALIDATION_PAGE:
            self.app.toasts.push("Full report: Studio > Hardware & Sensors > Validate", T.GOLD)
            _play(self.app, "select")
            return
        super().open_folder()

    def update(self, dt: float) -> None:
        Screen.update(self, dt)
        self.fade = min(1.0, self.fade + dt / 0.25)
        self.strip = T.approach(self.strip, float(self.index), 10.0, dt)
        for key, res in self.app.loader_results("val"):
            if key != self._vkey:
                continue
            if res is None:
                self.report_err = "The validation could not run for this robot (see the log)."
            else:
                self.report = res
        for key, res in self.app.loader_results("res"):
            if res is None:
                continue
            (w, h), data = res
            surf = pygame.image.frombuffer(data, (w, h), "RGB").convert()
            if key[1] == "thumb":
                self.thumbs[key[2]] = surf
            else:
                self.images[(key[2], key[3], key[4])] = surf
        vw, vh = self.view_size
        if vw > 0:
            for i in (self.index, self.index + 1, self.index - 1):
                if 0 <= i < len(self.files) and self.files[i] != VALIDATION_PAGE:
                    k = ("res", "full", i, vw, vh)
                    if (i, vw, vh) not in self.images:
                        self.app.loader.request(k, lambda p=self.files[i], w=vw, h=vh: _pil_fit(p, w, h))
            for i in range(len(self.files)):
                if i not in self.thumbs and self.files[i] != VALIDATION_PAGE:
                    self.app.loader.request(("res", "thumb", i), lambda p=self.files[i]: _pil_fit(p, 220, 124))

    # ------------------------------------------------------------ draw
    def draw(self, surf: pygame.Surface, s: float) -> None:
        W, H = surf.get_size()
        M = int(64 * s)
        n = len(self.files)
        app = self.app
        self.back_rect = self.header(surf, s, "Systems Analysis",
                                     f"{app.project.title}: actuators, power and thermal  ·  simulated, model "
                                     "estimates")
        self.open_rect = pygame.Rect(0, 0, int(240 * s), int(50 * s))
        self.open_rect.topright = (W - M, int(56 * s))
        hov = self.open_rect.collidepoint(pygame.mouse.get_pos())
        T.draw_round_rect(surf, self.open_rect, (255, 255, 255, 46 if hov else 26), self.open_rect.h / 2,
                          max(1, s), (255, 255, 255, 70))
        T.pad_glyph(surf, "A", (self.open_rect.x + 30 * s, self.open_rect.centery), s, 28)
        T.draw_text(surf, "Open folder", (self.open_rect.x + 56 * s, self.open_rect.centery), 20 * s, T.TEXT,
                    "semibold", anchor="midleft")
        strip_h = int(150 * s)
        view = pygame.Rect(M, int(180 * s), W - 2 * M, H - int(180 * s) - strip_h - int(120 * s))
        self.view_size = (view.w - int(40 * s), view.h - int(40 * s))
        cur = self.files[self.index]
        if cur == VALIDATION_PAGE:
            T.panel(surf, view, s, alpha=225, tint=(12, 17, 24))
            self.draw_validation(surf, view.inflate(-int(56 * s), -int(44 * s)), s)
        else:
            T.panel(surf, view, s, alpha=215, tint=(10, 14, 20))
            img = self.images.get((self.index, self.view_size[0], self.view_size[1]))
            if img is not None:
                r = img.get_rect(center=view.center)
                if self.fade < 1:
                    img.set_alpha(int(255 * T.ease_out_cubic(self.fade)))
                surf.blit(img, r)
                img.set_alpha(None)
            else:
                T.spinner(surf, view.center, 22 * s, self.t, s)
        # caption + section tag
        cy = view.bottom + int(18 * s)
        sec = "SYSTEMS" if self.index < self.n_sys else "FIGURES"
        tag = T.chip(surf, (M, cy - 2 * s), sec, s, color=T.TEXT_DARK if sec == "SYSTEMS" else T.TEXT,
                     bg=(T.GOLD + (240,)) if sec == "SYSTEMS" else (255, 255, 255, 30), anchor="topleft", px=12,
                     weight="extrabold")
        T.draw_text(surf, self.caption(self.index), (tag.right + 14 * s, tag.centery), 23 * s, T.TEXT, "bold",
                    anchor="midleft")
        name = "live report" if cur == VALIDATION_PAGE else cur.name
        T.draw_text(surf, f"{name}   ·   {self.index + 1} / {n}", (W - M, cy + 4 * s), 17 * s, T.TEXT_MUTED,
                    "regular", anchor="topright", mono=True)
        # thumbnails
        ty = cy + int(48 * s)
        tw, th = int(176 * s), int(99 * s)
        gap = int(14 * s)
        visible = max(1, (W - 2 * M) // (tw + gap))
        first = max(0.0, min(self.strip - (visible - 1) / 2, max(0, n - visible)))
        self.thumb_rects = []
        clip = surf.get_clip()
        surf.set_clip(pygame.Rect(M - int(8 * s), ty - int(10 * s), W - 2 * M + int(16 * s), th + int(20 * s)))
        for i in range(n):
            x = M + (i - first) * (tw + gap)
            if x < M - tw - gap or x > W:
                continue
            r = pygame.Rect(int(x), ty, tw, th)
            self.thumb_rects.append((i, r))
            sel = i == self.index
            T.draw_round_rect(surf, r, (8, 12, 18, 220), 8 * s)
            if self.files[i] == VALIDATION_PAGE:
                self.draw_validation_thumb(surf, r, s)
            else:
                t = self.thumbs.get(i)
                if t is not None:
                    ts = pygame.transform.smoothscale(t, (tw - 4, int((tw - 4) * t.get_height() / max(1, t.get_width()))))
                    if ts.get_height() > th - 4:
                        ts = pygame.transform.smoothscale(t, (int((th - 4) * t.get_width() / max(1, t.get_height())),
                                                              th - 4))
                    surf.blit(ts, ts.get_rect(center=r.center))
            if not sel:
                dim = pygame.Surface(r.size, pygame.SRCALPHA)
                dim.fill((10, 14, 20, 120))
                surf.blit(dim, r)
            if i == self.n_sys and i > 0:
                T.draw_round_rect(surf, pygame.Rect(r.x - gap // 2 - 1, r.y + 6, max(2, int(2 * s)), r.h - 12),
                                  T.GOLD, 1)
            T.draw_round_rect(surf, r, (0, 0, 0, 0), 8 * s, max(1, (3 if sel else 1) * s),
                              T.GOLD if sel else (255, 255, 255, 40))
        surf.set_clip(clip)
        self.app.draw_footer(surf, s, [("DPAD", "Browse"), ("A", "Open folder"), ("B", "Back")],
                             [("key:Enter", "Open folder"), ("key:Esc", "Back")])

    def draw_validation_thumb(self, surf, r: pygame.Rect, s: float) -> None:
        T.draw_round_rect(surf, r.inflate(-4, -4), (20, 28, 38, 255), 7 * s)
        T.draw_text(surf, "HARDWARE", (r.x + 14 * s, r.y + 14 * s), 12 * s, T.GOLD_HI, "bold", tracking=0.16)
        T.draw_text(surf, "VALIDATION", (r.x + 14 * s, r.y + 30 * s), 12 * s, T.GOLD_HI, "bold", tracking=0.16)
        if self.report is not None:
            sm = self.report["summary"]
            x = r.x + 14 * s
            for lv, key in (("FAIL", "n_fail"), ("WARN", "n_warn"), ("PASS", "n_pass")):
                T.aa_circle(surf, LEVEL_COLORS[lv], (x + 5 * s, r.bottom - 22 * s), 5 * s)
                tr = T.draw_text(surf, str(sm.get(key, 0)), (x + 14 * s, r.bottom - 22 * s), 15 * s, T.TEXT,
                                 "bold", anchor="midleft")
                x = tr.right + 12 * s
        else:
            T.spinner(surf, (r.right - 26 * s, r.bottom - 24 * s), 9 * s, self.t, s)

    def draw_validation(self, surf, area: pygame.Rect, s: float) -> None:
        app = self.app
        if self.report is None:
            if self.report_err:
                T.draw_text(surf, self.report_err, area.center, 22 * s, T.TEXT_DIM, "semibold", anchor="center")
            else:
                T.spinner(surf, (area.centerx, area.centery - 20 * s), 22 * s, self.t, s)
                T.draw_text(surf, f"Validating {app.project.title}...", (area.centerx, area.centery + 30 * s),
                            19 * s, T.TEXT_DIM, "medium", anchor="center")
            return
        sm = self.report["summary"]
        checks = self.report["checks"]
        lw = int(area.w * 0.30)
        left = pygame.Rect(area.x, area.y, lw, area.h)
        right = pygame.Rect(left.right + int(36 * s), area.y, area.right - left.right - int(36 * s), area.h)
        # ---- left: verdict + budget
        T.draw_text(surf, "HARDWARE VALIDATION", (left.x, left.y), 14 * s, T.GOLD_HI, "bold", tracking=0.2)
        T.draw_text(surf, app.project.title, (left.x, left.y + 22 * s), 34 * s, T.TEXT, "extrabold")
        verdict = sm.get("verdict", "?")
        vcol = LEVEL_COLORS.get(verdict, T.TEXT)
        y = left.y + int(78 * s)
        vr = T.chip(surf, (left.x, y), {"FAIL": "NEEDS CHANGES", "WARN": "REVIEW WARNINGS",
                                        "PASS": "ALL CHECKS PASS"}.get(verdict, verdict), s, color=T.TEXT_DARK,
                    bg=vcol + (240,), anchor="topleft", px=14, weight="extrabold")
        x = left.x
        y = vr.bottom + int(16 * s)
        for lv, key in (("FAIL", "n_fail"), ("WARN", "n_warn"), ("PASS", "n_pass")):
            T.aa_circle(surf, LEVEL_COLORS[lv], (x + 7 * s, y + 13 * s), 6 * s)
            tr = T.draw_text(surf, f"{sm.get(key, 0)} {lv}", (x + 20 * s, y + 13 * s), 18 * s, T.TEXT, "bold",
                             anchor="midleft")
            x = tr.right + int(22 * s)
        y += int(48 * s)
        b = sm.get("budget") or {}

        def fmt(k, f):
            try:
                return f(b[k])
            except Exception:
                return "-"
        rows = [("Mass", fmt("mass_kg", lambda v: f"{v:.2f} kg")),
                ("Worst gait torque", fmt("torque_pct", lambda v: f"{v:.0f} % of stall")),
                ("Servo rail", fmt("rail_walk_a", lambda v: f"{v:.1f} A walking") + "  ·  "
                 + fmt("rail_peak_a", lambda v: f"{v:.1f} A peak")),
                ("Logic / sensor load", fmt("logic_w", lambda v: f"{v:.1f} W")),
                ("Runtime walking", fmt("runtime_min", lambda v: f"~{v:.0f} min")),
                ("Buck hot-spot", fmt("buck_hotspot_c", lambda v: f"~{v:.0f} °C (model estimate)")),
                ("Parts cost", fmt("cost_inr", lambda v: f"~\u20b9{v:,.0f}"))]
        T.draw_text(surf, "BUDGET (ESTIMATES)", (left.x, y), 13 * s, T.TEXT_MUTED, "bold", tracking=0.16)
        y += int(26 * s)
        for k, v in rows:
            if y > left.bottom - 96 * s:
                break
            T.draw_text(surf, k, (left.x, y), 16 * s, T.TEXT_DIM, "medium")
            T.draw_text(surf, v, (left.x, y + 20 * s), 17 * s, T.TEXT, "semibold")
            y += int(46 * s)
        T.draw_paragraph(surf, "Static checks from typical datasheet values and the twin's simulated rail "
                               "currents. A design aid, not a measurement.",
                         pygame.Rect(left.x, left.bottom - int(44 * s), left.w, int(44 * s)), 13.5 * s,
                         T.TEXT_MUTED)
        # ---- right: findings
        pygame.draw.line(surf, (255, 255, 255, 40), (right.x - 18 * s, right.y), (right.x - 18 * s, right.bottom))
        T.draw_text(surf, "FINDINGS", (right.x, right.y), 14 * s, T.GOLD_HI, "bold", tracking=0.2)
        y = right.y + int(30 * s)
        px = 16 * s
        lh = int(px * 1.34)
        area_w = int(150 * s)
        shown = 0
        for c in checks:
            msg = T.wrap_text(c["message"], px, right.w - area_w - int(96 * s))[:2]
            fix = [T.ellipsize("Fix: " + c["fix"], px * 0.9, right.w - area_w - int(96 * s))] \
                if c.get("fix") and c["level"] != "PASS" else []
            need = lh * len(msg) + int(lh * 0.9) * len(fix) + int(14 * s)
            if y + need > right.bottom - int(28 * s):
                break
            col = LEVEL_COLORS.get(c["level"], T.TEXT)
            pill = pygame.Rect(right.x, y + 1, int(62 * s), int(24 * s))
            T.draw_round_rect(surf, pill, col + (230,), pill.h / 2)
            T.draw_text(surf, c["level"], pill.center, 12 * s, T.TEXT_DARK, "extrabold", anchor="center",
                        tracking=0.08)
            T.draw_text(surf, T.ellipsize(c["area"], 15 * s, area_w - 10 * s, "bold"), (pill.right + 14 * s, y + 3 * s),
                        15 * s, T.TEXT, "bold")
            tx = pill.right + int(14 * s) + area_w
            yy = y
            for ln in msg:
                T.draw_text(surf, ln, (tx, yy), px, T.TEXT if c["level"] != "PASS" else T.TEXT_DIM)
                yy += lh
            for ln in fix:
                T.draw_text(surf, ln, (tx, yy), px * 0.9, T.GOLD_HI)
                yy += int(lh * 0.9)
            y = yy + int(14 * s)
            shown += 1
        if shown < len(checks):
            T.draw_text(surf, f"+ {len(checks) - shown} more findings in Studio > Hardware & Sensors",
                        (right.x, right.bottom - 4 * s), 15 * s, T.TEXT_MUTED, "medium", anchor="bottomleft")


# ----------------------------------------------------------------------------- about
class AboutScreen(Screen):
    title = "About"

    def signature(self):
        return ("about", self.app.pad.connected)

    def __init__(self, app: "MenuApp") -> None:
        super().__init__(app)
        self.back_rect = pygame.Rect(0, 0, 0, 0)
        self.info = self._collect()

    def _collect(self) -> List[Tuple[str, str]]:
        rows = [("Version", f"{B.APP_NAME} {_version()}")]
        try:
            import mujoco
            rows.append(("Physics", f"MuJoCo {mujoco.__version__} with the robot's firmware logic in the loop"))
        except Exception:
            pass
        rows.append(("Renderer", "Filament PBR (OpenGL) with automatic classic OpenGL fallback"))
        rows.append(("UI", f"pygame-ce {pygame.version.ver} · SDL {'.'.join(map(str, pygame.get_sdl_version()))}"
                           f" · Python {sys.version.split()[0]}"))
        p = _paths()
        try:
            rows.append(("Settings", str(p.user_data_dir() / "settings.json")))
            rows.append(("Log file", str(p.logs_dir() / "hexapod_twin.log")))
            rows.append(("Captures", str(p.captures_dir())))
        except Exception:
            pass
        rows.append(("Fonts", "Atkinson Hyperlegible Next / Mono (SIL Open Font License 1.1)"))
        rows.append(("Art & sound", "Worlds, textures, logo, UI and all sounds are generated procedurally"))
        return rows

    def nav(self, cmd: str) -> None:
        if cmd in ("back", "accept"):
            _play(self.app, "back")
            self.app.pop()

    def mouse(self, ev) -> None:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.back_rect.collidepoint(ev.pos):
            _play(self.app, "back")
            self.app.pop()

    def draw(self, surf: pygame.Surface, s: float) -> None:
        W, H = surf.get_size()
        self.back_rect = self.header(surf, s, "About")
        pr = pygame.Rect(0, 0, int(min(W - 128 * s, 1320 * s)), int(min(H - 290 * s, 690 * s)))
        pr.midtop = (W // 2, int(180 * s))
        T.panel(surf, pr, s, alpha=210, frosted=self.app.backdrop.frosted, frosted_offset=self.app.backdrop.offset)
        # brand column
        T.logo_mark(surf, (pr.x + 150 * s, pr.y + 150 * s), 200 * s)
        x = pr.x + int(290 * s)
        T.wordmark(surf, (x, pr.y + 44 * s), 52 * s)
        T.draw_text(surf, B.APP_SUBTITLE, (x + 2 * s, pr.y + 112 * s), 23 * s, T.GOLD_HI, "semibold")
        T.draw_text(surf, f"{B.CREDIT}  ·  version {_version()}", (x + 2 * s, pr.y + 148 * s), 18 * s, T.TEXT_DIM)
        T.draw_text(surf, B.TAGLINE, (x + 2 * s, pr.y + 186 * s), 19 * s, T.TEXT, "medium")
        body = ("TwinForge is a robotics digital-twin platform. A robot is defined in JSON, built into a MuJoCo "
                "physics model, and driven by a port of its firmware; actuator, power and thermal models and a "
                "plug-in sensor suite sit on top, in procedurally generated worlds. The first project, Hexapod H1, "
                "is the physically built 18-servo hexapod: its IMU heading PID and IR obstacle avoidance run here "
                "unchanged, and its buck converter overheating in the closed shell is reproduced as the failure "
                "scenario. Everything shown is simulated; thermal numbers are model estimates.")
        y = T.draw_paragraph(surf, body, pygame.Rect(x, pr.y + 236 * s, pr.right - x - 50 * s, 220 * s), 18 * s,
                             T.TEXT_DIM)
        # platform layers (left column, under the logo)
        ly = pr.y + int(290 * s)
        T.draw_text(surf, "PLATFORM", (pr.x + 50 * s, ly), 13 * s, T.GOLD_HI, "bold", tracking=0.2)
        layers = ("Robot definition", "Model builder", "Physics + firmware", "Actuators · power · thermal",
                  "Sensors + plug-ins", "Worlds", "App + Studio")
        ly += int(28 * s)
        for i, name in enumerate(layers):
            r = pygame.Rect(pr.x + int(50 * s), ly, int(200 * s), int(30 * s))
            T.draw_round_rect(surf, r, (255, 255, 255, 18 + 6 * i), 8 * s, max(1, s),
                              T.with_alpha(T.GOLD, 40 + 18 * i))
            T.draw_text(surf, name, r.center, 13.5 * s, T.TEXT, "semibold", anchor="center")
            ly += int(36 * s)
        y += int(22 * s)
        for k, v in self.info:
            if y > pr.bottom - 34 * s:
                break
            T.draw_text(surf, k.upper(), (x, y), 14 * s, T.GOLD_HI, "bold", tracking=0.12)
            mono = k in ("Settings", "Log file", "Captures")
            if mono:
                v = T.ellipsize(v, 16 * s, pr.right - (x + 160 * s) - 40 * s, mono=True)
            T.draw_text(surf, v, (x + 160 * s, y - 2 * s), 16.5 * s, T.TEXT, "regular", mono=mono)
            y += int(29 * s)
        self.app.draw_footer(surf, s, [("B", "Back")], [("key:Esc", "Back")])


# =====================================================================================
# the app (screen stack, input, transitions, smoke driver)
# =====================================================================================
class MenuApp:
    """Owns the menu loop. ``run()`` returns ``{"action": "start", "world": id, "mode": m}`` or
    ``{"action": "quit"}``."""

    def __init__(self, screen: pygame.Surface, settings: Settings, gamepad=None, *, clock=None,
                 smoke: Optional["MenuSmoke"] = None, display=None) -> None:
        self.screen = screen
        self.settings = settings
        self.gamepad = gamepad
        self.clock = clock or pygame.time.Clock()
        self.smoke = smoke
        self.display = display            # main.Display (set_fullscreen) or None
        from ..input import MenuNav, PadState
        self.nav = MenuNav()
        self.pad = PadState()
        self.loader = ImageLoader()
        self._loader_buf: List[tuple] = []
        self.backdrop = Backdrop(self.loader)
        self.toasts = Toasts()
        self.worlds, self.world_errors = load_worlds()
        ids = [w.id for w in self.worlds]
        self.world_index = ids.index(settings.last_world) if settings.last_world in ids else 0
        self.settings.last_world = self.worlds[self.world_index].id
        self.stack: List[Screen] = [MainScreen(self)]
        self.result: Optional[Dict[str, Any]] = None
        self.trans = 1.0            # fade-in progress
        self.trans_out: Optional[Dict[str, Any]] = None
        self.trans_out_t = 0.0
        self.settings_dirty = False
        self._thumbs: Dict[tuple, pygame.Surface] = {}
        self._thumb_src: Dict[str, pygame.Surface] = {}
        self._proj_src: Dict[str, pygame.Surface] = {}
        self.project: PR.Project = PR.get(getattr(settings, "project", PR.DEFAULT_PROJECT))
        self.settings.project = self.project.id
        self.studio_procs: List[subprocess.Popen] = []
        self.frame_ms: List[float] = []
        self.errors: List[str] = []
        self.launched: List[List[str]] = []
        self._seen_errors: set = set()
        self._ui_layer: Optional[pygame.Surface] = None
        self._ui_sig = None
        self.ui_rebuilds = 0
        self._last_pad_connected: Optional[bool] = None
        if self.world_errors:
            log.warning("world modules failed to load: %s", ", ".join(self.world_errors))

    # ------------------------------------------------------------ worlds
    def current_world(self) -> WorldEntry:
        return self.worlds[self.world_index]

    def set_world(self, i: int) -> None:
        i = max(0, min(len(self.worlds) - 1, i))
        if i == self.world_index:
            return
        self.world_index = i
        self.settings.last_world = self.worlds[i].id
        self.settings_dirty = True
        _play(self, "move")
        self.backdrop.set_world(self.worlds[i], self.screen.get_size())
        for j in (i - 1, i + 1):
            if 0 <= j < len(self.worlds):
                self.backdrop.prefetch(self.worlds[j])

    def change_world(self, d: int) -> None:
        j = self.world_index + d
        if 0 <= j < len(self.worlds):
            self.set_world(j)
        else:
            _play(self, "error")

    def thumb(self, we: WorldEntry, w: int, h: int) -> pygame.Surface:
        key = (we.id, w, h)
        t = self._thumbs.get(key)
        if t is not None:
            return t
        src = self._thumb_src.get(we.id)
        if src is None:
            path = next((p for p in thumb_candidates(we.id) if p.is_file()), None)
            try:
                src = pygame.image.load(str(path)).convert() if path else None
            except Exception:
                src = None
            if src is None:
                hero = next((p for p in hero_candidates(we.id) if p.is_file()), None)
                if hero is not None:
                    try:
                        from PIL import Image
                        im = Image.open(hero).convert("RGB")
                        im.thumbnail((640, 360))
                        src = pygame.image.frombuffer(im.tobytes(), im.size, "RGB").convert()
                        try:
                            out = _paths().cache_dir() / "app" / "thumbs"
                            out.mkdir(parents=True, exist_ok=True)
                            im.save(out / f"{we.id}.jpg", "JPEG", quality=88)
                        except Exception:
                            pass
                    except Exception:
                        src = None
            if src is None:
                src = placeholder_art(640, 360, we.accent, we.title)
            self._thumb_src[we.id] = src
        # cover-crop to w x h
        sw, sh = src.get_size()
        sc = max(w / sw, h / sh)
        scaled = pygame.transform.smoothscale(src, (max(w, int(sw * sc + 0.5)), max(h, int(sh * sc + 0.5))))
        t = scaled.subsurface(pygame.Rect((scaled.get_width() - w) // 2, (scaled.get_height() - h) // 2, w, h)).copy()
        if len(self._thumbs) > 80:
            self._thumbs.clear()
        self._thumbs[key] = t
        return t

    # ------------------------------------------------------------ projects
    def project_config(self) -> Optional[Path]:
        """Robot JSON of the active project (None = the simulator's default robot)."""
        return PR.config_path(self.project)

    def set_project(self, pj: "PR.Project") -> None:
        if not pj.selectable or pj.opens_studio:
            return
        if pj.id != self.project.id:
            self.project = pj
            self.settings.project = pj.id
            self.settings_dirty = True
        self.toasts.push(f"Active project: {pj.title}", T.GOLD)

    def project_thumb(self, pj: "PR.Project", w: int, h: int) -> pygame.Surface:
        """Cover-cropped card art of a project (render, or procedural art for roadmap/custom)."""
        key = ("proj", pj.id, w, h)
        t = self._thumbs.get(key)
        if t is not None:
            return t
        src = self._proj_src.get(pj.id)
        if src is None:
            path = PR.image_path(pj)
            try:
                src = pygame.image.load(str(path)).convert() if path else None
            except Exception:
                src = None
            if src is None:
                src = project_art(640, 400, pj)
            self._proj_src[pj.id] = src
        sw, sh = src.get_size()
        sc = max(w / sw, h / sh)
        scaled = pygame.transform.smoothscale(src, (max(w, int(sw * sc + 0.5)), max(h, int(sh * sc + 0.5))))
        t = scaled.subsurface(pygame.Rect((scaled.get_width() - w) // 2, (scaled.get_height() - h) // 2, w, h)).copy()
        if len(self._thumbs) > 80:
            self._thumbs.clear()
        self._thumbs[key] = t
        return t

    # ------------------------------------------------------------ screens
    @property
    def top(self) -> Screen:
        return self.stack[-1]

    def push(self, scr: Screen) -> None:
        self.stack.append(scr)
        self.backdrop.dim_target = scr.dim
        try:
            scr.enter()
        except Exception as e:
            self.record_error(f"{type(scr).__name__}.enter: {e}")

    def pop(self) -> None:
        if len(self.stack) > 1:
            scr = self.stack.pop()
            try:
                scr.leave()
            except Exception:
                pass
            self.backdrop.dim_target = self.top.dim
            if self.settings_dirty:
                self.save_settings()

    def save_settings(self) -> None:
        if self.smoke is None:          # automated runs never touch the user's settings file
            self.settings.save()
        self.settings_dirty = False

    def request_start(self) -> None:
        if self.trans_out is None:
            cfg = self.project_config() if self.project.id != PR.DEFAULT_PROJECT else None
            self.trans_out = {"action": "start", "world": self.current_world().id, "mode": self.settings.last_mode,
                              "project": self.project.id, "config": str(cfg) if cfg else None}
            self.trans_out_t = 0.0

    def request_quit(self) -> None:
        if self.trans_out is None:
            self.trans_out = {"action": "quit"}
            self.trans_out_t = 0.0

    def set_fullscreen(self, on: bool) -> None:
        self.settings.fullscreen = bool(on)
        if self.display is not None:
            try:
                self.screen = self.display.apply(self.settings)
            except Exception as e:
                self.record_error(f"display mode change failed: {e}")
        self.settings_dirty = True

    def _spawn(self, cmd: List[str], name: str, log_name: str) -> Optional[subprocess.Popen]:
        """Start a tool (Studio, Sensor Lab) as a separate process; its output goes to a log file."""
        if self.smoke is not None and os.environ.get("TWINFORGE_SMOKE_NO_SPAWN"):
            self.launched.append(cmd)
            self.toasts.push(f"Opening {name}...", T.GOLD, 4)
            return None
        try:
            logp = _paths().logs_dir() / log_name
            fh = open(logp, "w", encoding="utf-8")
            flags = 0x08000000 if sys.platform == "win32" else 0      # CREATE_NO_WINDOW
            cwd = str(_paths().resource_dir())
            p = subprocess.Popen(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, creationflags=flags)
            p._hx_log = fh          # type: ignore[attr-defined]
            p._hx_log_path = logp   # type: ignore[attr-defined]
            p._hx_t0 = time.time()  # type: ignore[attr-defined]
            p._hx_name = name       # type: ignore[attr-defined]
            self.studio_procs.append(p)
            self.launched.append(cmd)
            log.info("%s started: %s (pid %s)", name, cmd, p.pid)
            return p
        except Exception as e:
            _play(self, "error")
            self.toasts.push(f"Could not start {name}: {e}", T.ERR, 6)
            self.record_error(f"{name} launch: {e}")
            return None

    def launch_studio(self, config: Optional[Path] = None, use_project: bool = True) -> None:
        """Open TwinForge Studio with the active project's robot (or ``config``)."""
        cfg = config if config is not None else (self.project_config() if use_project else None)
        if self._spawn(studio_command(cfg), "Studio", "studio_last.log") is not None or self.smoke is not None:
            what = self.project.title if (config is None and use_project) else "a new robot"
            self.toasts.push(f"Opening Studio with {what} in its own window...", T.GOLD, 5)

    def launch_sensor_lab(self) -> None:
        """Open the Sensor Lab with the active project (Mk2 if the robot has no sensor suite)."""
        pj, fell_back = PR.sensor_lab_project(self.project)
        cfg = PR.config_path(pj)
        world = self.current_world().id
        try:
            from .. import worlds
            if not worlds.is_world(world):
                world = "forest"
        except Exception:
            pass
        cmd = sensor_lab_command(cfg, world, self.settings.quality, "manual")
        if self._spawn(cmd, "Sensor Lab", "sensor_lab_last.log") is not None or self.smoke is not None:
            if fell_back:
                self.toasts.push(f"{self.project.title} has no sensor suite: opening the Sensor Lab with "
                                 f"{pj.title} (virtual prototype)", T.INFO, 7)
            else:
                self.toasts.push(f"Opening the Sensor Lab with {pj.title} in {self.current_world().title}...",
                                 T.GOLD, 5)

    def _check_studio(self) -> None:
        for p in list(self.studio_procs):
            rc = p.poll()
            if rc is None:
                continue
            self.studio_procs.remove(p)
            try:
                p._hx_log.close()
            except Exception:
                pass
            if rc != 0 and time.time() - p._hx_t0 < 30:
                name = getattr(p, "_hx_name", "Studio")
                self.toasts.push(f"{name} closed with code {rc}. Log: {p._hx_log_path}", T.ERR, 8)

    def record_error(self, msg: str) -> None:
        if msg in self._seen_errors:          # draw/update errors repeat every frame: log once
            return
        self._seen_errors.add(msg)
        log.error(msg)
        self.errors.append(msg)

    def loader_results(self, prefix: str) -> List[tuple]:
        out = [x for x in self._loader_buf if x[0][0] == prefix]
        self._loader_buf = [x for x in self._loader_buf if x[0][0] != prefix]
        return out

    # ------------------------------------------------------------ chrome
    def draw_pad_chip(self, surf: pygame.Surface, s: float, pos) -> pygame.Rect:
        pad = self.pad
        if pad.connected:
            kind = f" ({pad.kind})" if pad.kind else ""
            txt = f"{pad.name}{kind} connected"
            return T.chip(surf, pos, txt, s, color=T.TEXT, dot=T.OK, icon=lambda sf, c, sc, col: T.gamepad_icon(
                sf, c, sc, col, 28), anchor="topright")
        return T.chip(surf, pos, "No controller · keyboard active", s, color=T.TEXT_DIM, dot=(130, 140, 150),
                      icon=lambda sf, c, sc, col: T.keyboard_icon(sf, c, sc, col, 26), anchor="topright")

    def draw_footer(self, surf: pygame.Surface, s: float, pad_items, key_items) -> None:
        W, H = surf.get_size()
        M = int(64 * s)
        items = pad_items if self.pad.connected else key_items
        T.hint_bar(surf, (M, H - int(40 * s)), items, s, anchor="bottomleft")
        T.draw_text(surf, f"{B.APP_NAME} {_version()}  ·  {B.CREDIT}  ·  all scenes are simulated",
                    (W - M, H - int(46 * s)), 15 * s, T.TEXT_MUTED, "medium", anchor="midright")

    # ------------------------------------------------------------ loop
    def run(self) -> Dict[str, Any]:
        self.result = None
        self.trans = 0.0
        self.trans_out = None
        try:
            pygame.key.set_repeat(380, 70)
        except Exception:
            pass
        audio = getattr(self.settings, "audio", None)
        if audio is not None:
            try:
                audio.set_ambient("menu")
            except Exception:
                pass
        self.screen = pygame.display.get_surface() or self.screen
        self.backdrop.set_world(self.current_world(), self.screen.get_size(), instant=True)
        for j in (self.world_index - 1, self.world_index + 1):
            if 0 <= j < len(self.worlds):
                self.backdrop.prefetch(self.worlds[j])
        last = time.perf_counter()
        while self.result is None:
            now = time.perf_counter()
            dt = min(0.1, now - last)
            last = now
            self.frame(dt)
            self.frame_ms.append((time.perf_counter() - now) * 1000.0)     # work time (without the cap)
            self.clock.tick(FPS_CAP)
            if len(self.frame_ms) > 20000:
                self.frame_ms = self.frame_ms[-10000:]
        try:
            pygame.key.set_repeat(0, 0)
        except Exception:
            pass
        if self.settings_dirty:
            self.save_settings()
        return self.result

    def frame(self, dt: float) -> None:
        self.screen = pygame.display.get_surface() or self.screen
        surf = self.screen
        W, H = surf.get_size()
        s = T.ui_scale(W, H)
        top = self.top
        key_events = []
        for ev in pygame.event.get():
            if self.gamepad is not None:
                try:
                    self.gamepad.process_event(ev)
                except Exception:
                    pass
            if ev.type == pygame.QUIT:
                self.request_quit()
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_F11:
                    self.set_fullscreen(not self.settings.fullscreen)
                    continue
                if ev.key == pygame.K_F12:
                    self.screenshot()
                    continue
                if isinstance(top, ControllerScreen) and top.key_event(ev):
                    continue
                key_events.append(ev)
            elif ev.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEWHEEL):
                if self.trans_out is None:
                    try:
                        top.mouse(ev)
                    except Exception as e:
                        self.record_error(f"mouse: {e}")
            elif ev.type == pygame.WINDOWSIZECHANGED or ev.type == pygame.VIDEORESIZE:
                self.screen = pygame.display.get_surface() or self.screen
        # pad
        if self.gamepad is not None:
            try:
                self.pad = self.gamepad.poll()
            except Exception as e:
                self.record_error(f"gamepad poll: {e}")
        if self._last_pad_connected is not None and self.pad.connected != self._last_pad_connected:
            if self.pad.connected:
                self.toasts.push(f"Controller connected: {self.pad.label}", T.OK)
                _play(self, "toggle_on")
            else:
                self.toasts.push("Controller disconnected - keyboard active", T.WARN)
                _play(self, "toggle_off")
        self._last_pad_connected = self.pad.connected
        pad_for_nav = self.pad if getattr(top, "wants_nav", True) else None
        cmds = self.nav.update(dt, pad_for_nav, key_events)
        if self.smoke is not None:
            cmds = cmds + self.smoke.update(self, dt)
        if self.trans_out is None:
            for c in cmds:
                try:
                    self.top.nav(c)
                except Exception as e:
                    self.record_error(f"nav {c}: {traceback.format_exc()}")
                    _play(self, "error")
        # loader results -> backdrop
        self._loader_buf.extend(self.loader.collect(3))
        for key, res in self.loader_results("hero"):
            try:
                self.backdrop.on_loaded(key, res)
            except Exception as e:
                self.record_error(f"hero load: {e}")
        # update
        self.backdrop.update(dt)
        try:
            self.top.update(dt)
        except Exception as e:
            self.record_error(f"update: {traceback.format_exc()}")
        self.toasts.update(dt)
        self._check_studio()
        if self.audio is not None:
            try:
                self.audio.update(dt)
            except Exception:
                pass
        # draw
        self.backdrop.draw(surf)
        self.draw_ui(surf, W, H, s)
        self.toasts.draw(surf, s)
        # transitions
        self.trans = min(1.0, self.trans + dt / 0.45)
        if self.trans < 1.0:
            f = pygame.Surface((W, H))
            f.fill(T.NAVY_DEEP)
            f.set_alpha(int(255 * (1 - T.ease_out_cubic(self.trans))))
            surf.blit(f, (0, 0))
        if self.trans_out is not None:
            self.trans_out_t += dt
            u = min(1.0, self.trans_out_t / 0.4)
            f = pygame.Surface((W, H))
            f.fill(T.NAVY_DEEP)
            f.set_alpha(int(255 * T.ease_in_out(u)))
            surf.blit(f, (0, 0))
            if u >= 1.0:
                self.result = self.trans_out
        if self.smoke is not None:
            self.smoke.after_draw(self, surf)
        pygame.display.flip()

    @property
    def audio(self):
        return getattr(self.settings, "audio", None)

    def _compose(self, target: pygame.Surface, W: int, H: int, s: float) -> None:
        target.blit(overlay_surface(W, H, s, "main"), (0, 0))
        if self.backdrop.dim > 0.01:
            dimmer = overlay_surface(W, H, s, "sub")
            dimmer.set_alpha(int(255 * min(1.0, self.backdrop.dim / 0.55)))
            target.blit(dimmer, (0, 0))
            dimmer.set_alpha(None)
        try:
            self.top.draw(target, s)
        except Exception:
            self.record_error(f"draw {type(self.top).__name__}: {traceback.format_exc()}")

    def draw_ui(self, surf: pygame.Surface, W: int, H: int, s: float) -> None:
        """Overlays + the current screen. Screens that provide ``signature()`` are drawn into a
        cached transparent layer that is only rebuilt when their state changes, so an idle menu
        costs two full-screen blits (backdrop + layer) even at 2560x1600. Live parts (the
        controller test pad) are drawn every frame by ``draw_live``."""
        top = self.top
        sig = None
        try:
            sig = top.signature()
        except Exception:
            sig = None
        if sig is None or os.environ.get("HEXAPOD_MENU_NOCACHE"):
            self._compose(surf, W, H, s)
        else:
            off = self.backdrop.offset
            full = (W, H, id(top), sig, round(self.backdrop.dim, 2), pygame.mouse.get_pos() if top.dim else None,
                    (off[0] // 16, off[1] // 16, id(self.backdrop.cur)) if top.dim else None)
            layer = self._ui_layer
            if layer is None or layer.get_size() != (W, H):
                layer = self._ui_layer = pygame.Surface((W, H), pygame.SRCALPHA)
                self._ui_sig = None
            if full != self._ui_sig:
                layer.fill((0, 0, 0, 0))
                self._compose(layer, W, H, s)
                self._ui_sig = full
                self.ui_rebuilds += 1
            surf.blit(layer, (0, 0))
        try:
            top.draw_live(surf, s)
        except Exception:
            self.record_error(f"draw_live {type(top).__name__}: {traceback.format_exc()}")

    def screenshot(self) -> Optional[Path]:
        try:
            d = _paths().captures_dir()
            p = d / f"menu_{time.strftime('%Y%m%d_%H%M%S')}.png"
            pygame.image.save(self.screen, str(p))
            _play(self, "screenshot")
            self.toasts.push(f"Screenshot saved: {p.name}", T.GOLD)
            return p
        except Exception as e:
            self.record_error(f"screenshot: {e}")
            return None


# =====================================================================================
# smoke driver: navigates the menu with injected commands and takes screenshots
# =====================================================================================
class MenuSmoke:
    """Scripted tour of every screen (``--smoke`` without ``--world``)."""

    def __init__(self, shot_dir: Optional[Path], target_world: str = "lab", target_mode: str = "auto",
                 prefix: str = "app_") -> None:
        self.shot_dir = Path(shot_dir) if shot_dir else None
        self.target_world = target_world
        self.target_mode = target_mode
        self.prefix = prefix
        self.gen = None
        self.wait = 0.0
        self.pending_shot: Optional[str] = None
        self.shots: List[str] = []
        self.visited: List[str] = []
        self.inject: List[str] = []
        self.t = 0.0
        self.done = False

    def update(self, app: MenuApp, dt: float) -> List[str]:
        self.t += dt
        if self.gen is None:
            self.gen = self._tour(app)
        out, self.inject = self.inject, []
        if self.done:
            return out
        self.wait -= dt
        while self.wait <= 0 and not self.done:
            try:
                w = next(self.gen)
                self.wait += float(w or 0.0)
            except StopIteration:
                self.done = True
            except Exception as e:
                app.record_error(f"smoke tour: {traceback.format_exc()}")
                self.done = True
            out, self.inject = out + self.inject, []
        return out

    def after_draw(self, app: MenuApp, surf: pygame.Surface) -> None:
        if self.pending_shot and self.shot_dir is not None:
            try:
                self.shot_dir.mkdir(parents=True, exist_ok=True)
                p = self.shot_dir / f"{self.prefix}{self.pending_shot}.png"
                pygame.image.save(surf, str(p))
                self.shots.append(str(p))
            except Exception as e:
                app.record_error(f"smoke screenshot: {e}")
        self.pending_shot = None

    def shot(self, name: str) -> None:
        self.pending_shot = name

    def _goto(self, app: MenuApp, rid: str):
        scr = app.top
        if not isinstance(scr, MainScreen):
            return
        target = scr.row_index(rid)
        for _ in range(20):
            if scr.focus == target:
                break
            self.inject.append("down" if scr.focus < target else "up")
            yield 0.12

    def _tour(self, app: MenuApp):
        yield 1.6                               # fade-in + hero load
        self.visited.append("main")
        # browse worlds with the pad-style commands
        n = len(app.worlds)
        for c in ("next_tab", "next_tab", "right", "prev_tab"):
            self.inject.append(c)
            yield 0.55
        yield 0.9
        self.shot("menu_browse")
        yield 0.1
        # robot library: browse the cards (incl. a roadmap card), then keep the active project
        yield from self._goto(app, "projects")
        self.inject.append("accept")
        yield 0.9
        self.visited.append("projects")
        if isinstance(app.top, ProjectsScreen):
            start_focus = app.top.focus
            for c in ("right", "down", "up"):
                self.inject.append(c)
                yield 0.35
            for _ in range(8):
                if not isinstance(app.top, ProjectsScreen) or app.top.focus == start_focus:
                    break
                self.inject.append("left" if app.top.focus > start_focus else "right")
                yield 0.2
            yield 0.6
            self.shot("projects")
            yield 0.1
            self.inject.append("accept")         # re-select the active project (returns to the menu)
            yield 0.8
            if isinstance(app.top, ProjectsScreen):
                self.inject.append("back")
                yield 0.7
        # settings (all tabs)
        yield from self._goto(app, "settings")
        self.inject.append("accept")
        yield 0.9
        self.visited.append("settings")
        self.shot("settings")
        yield 0.1
        for _ in range(3):
            self.inject.append("next_tab")
            yield 0.5
            self.inject.append("down")
            yield 0.3
        self.shot("settings_sim")
        yield 0.1
        self.inject.append("next_tab")      # back to Graphics
        yield 0.3
        self.inject.append("back")
        yield 0.7
        # controller test
        yield from self._goto(app, "controller")
        self.inject.append("accept")
        yield 0.5
        self.visited.append("controller")
        t0 = time.perf_counter()
        while isinstance(app.top, ControllerScreen) and not app.top.diag_done() and time.perf_counter() - t0 < 6.0:
            yield 0.2
        yield 0.6
        self.shot("controller_test")
        yield 0.1
        if isinstance(app.top, ControllerScreen):
            app.top.nav("back") if not app.pad.buttons.get("B") else app.pop()
        yield 0.7
        # help
        yield from self._goto(app, "help")
        self.inject.append("accept")
        yield 0.9
        self.visited.append("help")
        self.shot("help")
        yield 0.1
        self.inject.append("back")
        yield 0.7
        # systems analysis: first figure, then the live hardware validation page
        yield from self._goto(app, "results")
        self.inject.append("accept")
        yield 1.4
        self.visited.append("systems_analysis")
        self.shot("systems_figures")
        yield 0.1
        if isinstance(app.top, SystemsAnalysisScreen):
            for _ in range(len(app.top.files)):
                if app.top.files[app.top.index] == VALIDATION_PAGE:
                    break
                self.inject.append("right")
                yield 0.25
            t0 = time.perf_counter()
            while isinstance(app.top, SystemsAnalysisScreen) and app.top.report is None and \
                    app.top.report_err is None and time.perf_counter() - t0 < 8.0:
                yield 0.2
            yield 0.8
            self.shot("systems_analysis")
            yield 0.1
        self.inject.append("back")
        yield 0.7
        # about
        yield from self._goto(app, "about")
        self.inject.append("accept")
        yield 0.9
        self.visited.append("about")
        self.shot("about")
        yield 0.1
        self.inject.append("back")
        yield 0.7
        # choose the target world + mode, then start
        ids = [w.id for w in app.worlds]
        if self.target_world in ids:
            ti = ids.index(self.target_world)
            for _ in range(n + 2):
                if app.world_index == ti:
                    break
                self.inject.append("next_tab" if app.world_index < ti else "prev_tab")
                yield 0.3
        yield from self._goto(app, "mode")
        for _ in range(3):
            if app.settings.last_mode == self.target_mode:
                break
            self.inject.append("right")
            yield 0.3
        yield from self._goto(app, "start")
        yield 1.4
        self.shot("menu")
        yield 0.1
        self.inject.append("accept")
        yield 0.2

    def summary(self, app: MenuApp) -> Dict[str, Any]:
        ft = sorted(app.frame_ms[10:]) or [0.0]

        def pct(p):
            return round(ft[min(len(ft) - 1, int(p / 100 * len(ft)))], 2)
        return {"visited": self.visited, "screenshots": self.shots, "frames": len(app.frame_ms),
                "frame_ms_p50": pct(50), "frame_ms_p95": pct(95), "frame_ms_max": round(ft[-1], 2),
                "errors": list(app.errors), "world_errors": list(app.world_errors), "done": self.done}


# =====================================================================================
# loading screen (pre-builds the world in a worker thread)
# =====================================================================================
LOADING_TIPS = (
    "Tip: press LB in the simulator to switch the heading PID off and watch the drift.",
    "Tip: RB toggles the IR beam overlay: green = clear, red = obstacle detected.",
    "Tip: Y cycles the camera: chase, orbit, top, cinematic and first-person.",
    "Tip: START opens the pause menu with the buck-converter failure scenario (model estimate).",
    "Tip: the Robot Library on the main menu switches between Hexapod H1, Mk2 and the variants.",
    "Tip: the gamepad mirrors the real NRF24 remote: A = ARM switch, X = MODE switch.",
)


def loading_screen(app: MenuApp, world_id: str, mode: str, config_path: Optional[str] = None,
                   min_seconds: float = 1.0, max_seconds: float = 120.0) -> Dict[str, Any]:
    """Show an animated loading screen while ``worlds.build`` runs in a thread (memoised, so the
    simulator's own build is then free). Returns timing info. Never raises."""
    info: Dict[str, Any] = {"world": world_id, "prebuild_s": None, "error": None}
    state = {"done": False, "err": None}

    def work():
        t0 = time.perf_counter()
        try:
            from .. import worlds
            if worlds.is_world(world_id):
                from ..config import RobotConfig
                cfg = RobotConfig.load(config_path) if config_path else RobotConfig.load()
                spec = worlds.build(world_id, cfg)
                state["ambient"] = getattr(spec, "ambient", None)
        except Exception as e:
            state["err"] = f"{type(e).__name__}: {e}"
            log.warning("world prebuild failed (the simulator will retry): %s", traceback.format_exc())
        info["prebuild_s"] = round(time.perf_counter() - t0, 3)
        state["done"] = True

    th = threading.Thread(target=work, name="world-prebuild", daemon=True)
    th.start()
    we = next((w for w in app.worlds if w.id == world_id), WorldEntry(world_id, world_id.title()))
    surf = pygame.display.get_surface() or app.screen
    app.backdrop.set_world(we, surf.get_size(), instant=False)
    audio = app.audio
    tip = random.choice(LOADING_TIPS)
    t0 = time.perf_counter()
    last = t0
    ambient_set = False
    while True:
        now = time.perf_counter()
        dt = min(0.1, now - last)
        last = now
        el = now - t0
        for ev in pygame.event.get():
            if app.gamepad is not None:
                try:
                    app.gamepad.process_event(ev)
                except Exception:
                    pass
        if app.gamepad is not None:
            try:
                app.pad = app.gamepad.poll()
            except Exception:
                pass
        if state["done"] and not ambient_set and audio is not None:
            try:
                audio.set_ambient(state.get("ambient") or world_id)
            except Exception:
                pass
            ambient_set = True
        app._loader_buf.extend(app.loader.collect(3))
        for key, res in app.loader_results("hero"):
            app.backdrop.on_loaded(key, res)
        app.backdrop.update(dt)
        if audio is not None:
            try:
                audio.update(dt)
            except Exception:
                pass
        surf = pygame.display.get_surface() or surf
        draw_loading(surf, app, we, mode, el, state["done"], tip)
        if app.smoke is not None and el > 0.6 and "loading" not in [Path(p).stem.replace(app.smoke.prefix, "")
                                                                     for p in app.smoke.shots]:
            app.smoke.shot("loading")
            app.smoke.after_draw(app, surf)
        pygame.display.flip()
        app.clock.tick(FPS_CAP)
        if state["done"] and el >= min_seconds:
            break
        if el > max_seconds:
            info["error"] = "prebuild timeout"
            break
    # final frame: hand over to the simulator (it builds physics + renderer behind this frame)
    draw_loading(surf, app, we, mode, time.perf_counter() - t0, True, tip, final=True)
    pygame.display.flip()
    if state["err"]:
        info["error"] = state["err"]
    if not ambient_set and audio is not None:
        try:
            audio.set_ambient(state.get("ambient") or world_id)
        except Exception:
            pass
    return info


def draw_loading(surf: pygame.Surface, app: MenuApp, we: WorldEntry, mode: str, t: float, built: bool,
                 tip: str, final: bool = False) -> None:
    W, H = surf.get_size()
    s = T.ui_scale(W, H)
    app.backdrop.draw(surf)
    surf.blit(overlay_surface(W, H, s, "loading"), (0, 0))
    M = int(80 * s)
    # title block bottom-left
    y = H - int(370 * s)
    T.draw_text(surf, "LOADING WORLD", (M, y), 17 * s, T.GOLD_HI, "bold", tracking=0.2, shadow=int(2 * s))
    T.draw_text(surf, we.title, (M - 3 * s, y + 26 * s), 72 * s, T.TEXT, "extrabold", shadow=int(3 * s))
    T.draw_text(surf, we.tagline, (M, y + 116 * s), 25 * s, T.TEXT, "semibold", shadow=int(2 * s))
    T.chip(surf, (M, y + 166 * s), f"{MODE_LABELS.get(mode, mode).upper()} MODE", s, color=T.TEXT_DARK,
           bg=T.GOLD + (240,), anchor="topleft", px=16, weight="extrabold")
    # progress
    bar = pygame.Rect(M, H - int(72 * s), W - 2 * M, max(4, int(6 * s)))
    T.draw_round_rect(surf, bar, (255, 255, 255, 40), bar.h / 2)
    if final:
        frac = 1.0
        status = "Starting physics and renderer..."
    elif built:
        frac = 0.85
        status = "World ready - compiling the robot model..."
    else:
        frac = 0.12 + 0.6 * (1 - math.exp(-t / 3.0))
        status = "Building terrain, textures and props" + (" (first run: generating and caching)" if t > 3 else "")
    T.draw_round_rect(surf, pygame.Rect(bar.x, bar.y, max(bar.h, int(bar.w * frac)), bar.h), T.GOLD, bar.h / 2)
    # moving sheen on the bar
    if not final:
        sx = bar.x + (t * 0.6 % 1.0) * bar.w * frac
        sh = T.horizontal_gradient(int(120 * s), bar.h, [(0, (255, 255, 255, 0)), (0.5, (255, 255, 255, 140)),
                                                         (1, (255, 255, 255, 0))])
        surf.blit(sh, (int(sx - 60 * s), bar.y))
    T.spinner(surf, (M + 14 * s, H - int(110 * s)), 12 * s, t, s)
    T.draw_text(surf, status, (M + 40 * s, H - int(110 * s)), 19 * s, T.TEXT_DIM, "medium", anchor="midleft")
    T.draw_text(surf, tip, (W - M, H - int(110 * s)), 18 * s, T.TEXT_DIM, "regular", anchor="midright")
    if mode == "manual":
        r = T.chip(surf, (W - M, int(72 * s)), "Press      to stand up", s, color=T.TEXT, anchor="topright", px=20)
        T.pad_glyph(surf, "A", (r.x + 16 * s + T.render_text("Press ", 20 * s, T.TEXT, "semibold").get_width()
                                + 14 * s, r.centery), s, 28)
    T.draw_text(surf, f"{app.project.title.upper()}  ·  SIMULATED", (W - M, H - int(40 * s)), 15 * s,
                T.TEXT_MUTED, "bold", anchor="midright", tracking=0.12)


# =====================================================================================
# friendly error screen (used by main.py)
# =====================================================================================
def error_screen(screen: pygame.Surface, title: str, details: str, log_path: Optional[Path], *,
                 allow_menu: bool = True, gamepad=None, auto_close: Optional[float] = None) -> str:
    """Blocking in-window error screen. Returns "menu" or "quit". Never raises."""
    try:
        clock = pygame.time.Clock()
        from ..input import MenuNav
        nav = MenuNav()
        opts = (["menu"] if allow_menu else []) + ["log", "quit"]
        labels = {"menu": "Back to main menu", "log": "Open log folder", "quit": "Quit"}
        focus = 0
        t0 = time.perf_counter()
        rects: List[pygame.Rect] = []
        anim = [0.0] * len(opts)
        last = t0
        while True:
            now = time.perf_counter()
            dt = min(0.1, now - last)
            last = now
            surf = pygame.display.get_surface() or screen
            W, H = surf.get_size()
            s = T.ui_scale(W, H)
            keys = []
            choice = None
            for ev in pygame.event.get():
                if gamepad is not None:
                    try:
                        gamepad.process_event(ev)
                    except Exception:
                        pass
                if ev.type == pygame.QUIT:
                    return "quit"
                if ev.type == pygame.KEYDOWN:
                    keys.append(ev)
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    for i, r in enumerate(rects):
                        if r.collidepoint(ev.pos):
                            choice = opts[i]
                if ev.type == pygame.MOUSEMOTION:
                    for i, r in enumerate(rects):
                        if r.collidepoint(ev.pos):
                            focus = i
            pad = None
            if gamepad is not None:
                try:
                    pad = gamepad.poll()
                except Exception:
                    pad = None
            for c in nav.update(dt, pad, keys):
                if c in ("up", "left"):
                    focus = max(0, focus - 1)
                elif c in ("down", "right"):
                    focus = min(len(opts) - 1, focus + 1)
                elif c == "accept":
                    choice = opts[focus]
            if choice == "log":
                if log_path is not None:
                    open_in_explorer(Path(log_path).parent)
                choice = None
            if choice in ("menu", "quit"):
                return choice
            if auto_close is not None and now - t0 > auto_close:
                return "quit"
            for i in range(len(anim)):
                anim[i] = T.approach(anim[i], 1.0 if i == focus else 0.0, 14.0, dt)
            surf.fill(T.NAVY_DEEP)
            surf.blit(T.radial_vignette(W, H, 120, 0.4), (0, 0))
            pr = pygame.Rect(0, 0, int(min(W - 120 * s, 1200 * s)), int(min(H - 120 * s, 720 * s)))
            pr.center = (W // 2, H // 2)
            T.panel(surf, pr, s, alpha=235, tint=(24, 32, 42))
            T.aa_circle(surf, T.ERR, (pr.x + 70 * s, pr.y + 74 * s), 30 * s)
            T.draw_text(surf, "!", (pr.x + 70 * s, pr.y + 74 * s), 40 * s, (255, 255, 255), "extrabold", anchor="center")
            T.draw_text(surf, title, (pr.x + 124 * s, pr.y + 50 * s), 34 * s, T.TEXT, "bold")
            T.draw_text(surf, f"{B.APP_NAME} hit a problem and stopped this part safely. Nothing was lost.",
                        (pr.x + 124 * s, pr.y + 98 * s), 19 * s, T.TEXT_DIM)
            box = pygame.Rect(pr.x + int(40 * s), pr.y + int(150 * s), pr.w - int(80 * s), pr.h - int(330 * s))
            T.draw_round_rect(surf, box, (8, 12, 18, 220), 10 * s, max(1, s), (255, 255, 255, 30))
            lines = []
            for ln in str(details).strip().splitlines()[-14:]:
                lines += T.wrap_text(ln, 15 * s, box.w - 40 * s, mono=True)
            yy = box.y + int(16 * s)
            for ln in lines[-int((box.h - 30 * s) / (20 * s)):]:
                T.draw_text(surf, ln, (box.x + 20 * s, yy), 15 * s, (210, 190, 180), mono=True)
                yy += int(20 * s)
            if log_path is not None:
                T.draw_text(surf, f"Full details are in the log file: {log_path}", (pr.x + 40 * s, box.bottom + 18 * s),
                            16 * s, T.TEXT_MUTED, "medium", mono=False)
            rects = []
            bx = pr.x + int(40 * s)
            for i, o in enumerate(opts):
                r = pygame.Rect(bx, pr.bottom - int(100 * s), int(300 * s), int(58 * s))
                T.button(surf, r, labels[o], s, focus=anim[i], primary=(o == "menu"), align="center", px=21)
                rects.append(r)
                bx += r.w + int(20 * s)
            pygame.display.flip()
            clock.tick(60)
    except Exception:
        log.error("error screen failed: %s", traceback.format_exc())
        return "quit"


def sync_figures() -> List[str]:
    """Copy the systems figures from results/ into app/assets/figures (for frozen builds)."""
    import shutil
    p = _paths()
    out_dir = p.asset_path("figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for stem in SYSTEMS_FIGURES:
        src = p.results_dir() / f"{stem}.png"
        dst = out_dir / f"{stem}.png"
        if src.is_file() and (not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime):
            shutil.copy2(src, dst)
            done.append(dst.name)
    return done


if __name__ == "__main__":      # python -m hexapod_twin.app.menu --sync-heroes
    if "--sync-heroes" in sys.argv:
        print("copied:", sync_heroes() + sync_figures())
