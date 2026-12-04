"""Interactive digital twin: MuJoCo viewer + Tk "Virtual Remote & Telemetry".

    python -m hexapod_twin.sim_app --config configs/hexapod_default.json \
        --scenario arena --mode auto [--smoke 25] [--screenshot results/screens]

Two windows work together:

* the **MuJoCo viewer** (passive mode) with a tracking camera on the torso, a
  HUD (mode, state, yaw/target, battery, current, IR, link), the IR beams drawn
  green/red, the heading-target arrow (gold) next to the current heading
  (white) and a gold breadcrumb trail of the path;
* the **Virtual Remote & Telemetry** window, a drawn copy of the real Uno +
  nRF24 remote (firmware/RemoteController): two spring-loaded joysticks,
  SPEED (pot1) and HEIGHT (pot2) pots, MODE and ARM toggles, the red status
  LED and the buzzer with the *same* rules as RemoteController.ino, plus a
  telemetry panel, IR lamps, scenario buttons and live plots.

Physics is advanced inside Tk ``after()`` callbacks, paced to wall-clock time
(one 20 ms control step = 10 x 2 ms MuJoCo steps, exactly like the firmware
loop at 50 Hz). The viewer renders on its own thread at the display refresh
rate and gets a new state after every control step.

Keyboard (remote window focused): W/A/S/D = left stick, Q/E = turn (right
stick), M = MODE, Enter = ARM/DISARM, P = heading PID on/off, B = push robot,
L = simulate radio loss, R = reset, Space = pause, C = camera view,
Up/Down = speed pot, PgUp/PgDn = height pot.

Everything shown is a SIMULATION (digital twin) of the real robot; it is
never presented as hardware data.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import json
import math
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

PKG_DIR = Path(__file__).resolve().parent
TWIN_DIR = PKG_DIR.parent
if str(TWIN_DIR) not in sys.path:          # allow "python hexapod_twin/sim_app.py"
    sys.path.insert(0, str(TWIN_DIR))

IS_WIN = sys.platform == "win32"

# --------------------------------------------------------------------------
# Palette (template navy / gold + Okabe-Ito colour-blind-safe accents)
# --------------------------------------------------------------------------
NAVY = "#232F3A"
GOLD = "#D4A64A"
BG_TOP = "#0f151c"
BG_BOT = "#0b1015"
PANEL = "#151d26"
PANEL_EDGE = "#263241"
TXT = "#e9eef3"
TXT_DIM = "#93a0ae"
TXT_MUTED = "#5f6d7c"
GREEN = "#3ddc84"
RED = "#ff453a"
SKY = "#56B4E9"
ORANGE = "#E69F00"
BLUISH_GREEN = "#009E73"
PINK = "#CC79A7"


def _rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _mix(a: str, b: str, t: float) -> Tuple[int, int, int]:
    ra, rb = _rgb(a), _rgb(b)
    return tuple(int(round(ra[i] + (rb[i] - ra[i]) * t)) for i in range(3))


# ==========================================================================
# Windows helpers (DPI awareness, timer resolution, window placement, grabs)
# ==========================================================================
def enable_dpi_awareness() -> None:
    """Make the process DPI aware before any window exists, so Tk, GLFW and
    PIL.ImageGrab all use physical pixels (crisp text, correct grab boxes)."""
    if not IS_WIN:
        return
    try:
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):   # PER_MONITOR_AWARE_V2
            return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def simulated_screen() -> Optional[Tuple[int, int, float]]:
    """Testing aid: HEXAPOD_SIMULATE_SCREEN="1366x768@1.25" lays the windows out as if the
    primary screen had that resolution (physical px) and Windows scaling factor."""
    import re
    s = os.environ.get("HEXAPOD_SIMULATE_SCREEN", "").strip().lower()
    m = re.fullmatch(r"(\d+)x(\d+)(?:@([\d.]+))?", s)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), float(m.group(3) or 1.0)


def system_dpi() -> int:
    sim = simulated_screen()
    if sim:
        return int(round(96 * sim[2]))
    if IS_WIN:
        try:
            return int(ctypes.windll.user32.GetDpiForSystem())
        except Exception:
            pass
    return 96


class TimerResolution:
    """timeBeginPeriod(1): ~1 ms Tk after() granularity instead of 15.6 ms."""

    def __init__(self):
        self.on = False

    def begin(self):
        if IS_WIN and not self.on:
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                self.on = True
            except Exception:
                pass

    def end(self):
        if self.on:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
            self.on = False


if IS_WIN:
    import ctypes.wintypes as _wt
    _user32 = ctypes.windll.user32
    _user32.SetWindowPos.argtypes = [_wt.HWND, _wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_uint]
    _user32.GetWindowRect.argtypes = [_wt.HWND, ctypes.POINTER(_wt.RECT)]
    _user32.GetClientRect.argtypes = [_wt.HWND, ctypes.POINTER(_wt.RECT)]
    _user32.ClientToScreen.argtypes = [_wt.HWND, ctypes.POINTER(_wt.POINT)]
    _user32.IsWindowVisible.argtypes = [_wt.HWND]
    _user32.GetWindowThreadProcessId.argtypes = [_wt.HWND, ctypes.POINTER(_wt.DWORD)]
    _user32.GetClassNameW.argtypes = [_wt.HWND, ctypes.c_wchar_p, ctypes.c_int]
    _ENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, _wt.HWND, _wt.LPARAM)
    SWP_NOSIZE, SWP_NOMOVE, SWP_NOZORDER, SWP_NOACTIVATE, SWP_SHOWWINDOW = 0x1, 0x2, 0x4, 0x10, 0x40
    HWND_TOPMOST, HWND_NOTOPMOST = _wt.HWND(-1), _wt.HWND(-2)


def work_area() -> Tuple[int, int, int, int]:
    """(left, top, right, bottom) of the primary work area in physical px."""
    sim = simulated_screen()
    if sim:
        return 0, 0, sim[0], sim[1] - int(round(48 * sim[2]))
    if IS_WIN:
        r = _wt.RECT()
        if _user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0):
            return r.left, r.top, r.right, r.bottom
    return 0, 0, 1920, 1040


def find_viewer_hwnd() -> Optional[int]:
    """The visible GLFW window (MuJoCo viewer) of this process."""
    if not IS_WIN:
        return None
    found: List[int] = []
    pid = os.getpid()

    def cb(h, _l):
        p = _wt.DWORD()
        _user32.GetWindowThreadProcessId(h, ctypes.byref(p))
        if p.value == pid and _user32.IsWindowVisible(h):
            buf = ctypes.create_unicode_buffer(64)
            _user32.GetClassNameW(h, buf, 64)
            if buf.value == "GLFW30":
                found.append(int(h))
        return True

    _user32.EnumWindows(_ENUMPROC(cb), 0)
    return found[0] if found else None


def _window_rects(hwnd):
    """(outer rect incl. invisible borders, visible frame rect)."""
    wr = _wt.RECT()
    _user32.GetWindowRect(hwnd, ctypes.byref(wr))
    fr = _wt.RECT()
    try:
        ctypes.windll.dwmapi.DwmGetWindowAttribute(_wt.HWND(hwnd), 9, ctypes.byref(fr), ctypes.sizeof(fr))
    except Exception:
        fr = wr
    if fr.right <= fr.left:
        fr = wr
    return wr, fr


def place_window_visible(hwnd, x, y, w=None, h=None) -> None:
    """Move (and optionally resize) a window so its *visible* frame starts at
    (x, y) with size (w, h) - compensates Windows 10/11 invisible borders."""
    if not IS_WIN or not hwnd:
        return
    wr, fr = _window_rects(hwnd)
    dl, dt = fr.left - wr.left, fr.top - wr.top
    dr, db = wr.right - fr.right, wr.bottom - fr.bottom
    flags = SWP_NOZORDER | SWP_NOACTIVATE
    if w is None or h is None:
        flags |= SWP_NOSIZE
        w = h = 0
    else:
        w, h = w + dl + dr, h + dt + db
    _user32.SetWindowPos(_wt.HWND(hwnd), None, int(x - dl), int(y - dt), int(w), int(h), flags)


def visible_frame(hwnd) -> Tuple[int, int, int, int]:
    _, fr = _window_rects(hwnd)
    return fr.left, fr.top, fr.right, fr.bottom


def client_box(hwnd) -> Tuple[int, int, int, int]:
    """Client area in screen coordinates (physical px)."""
    cr = _wt.RECT()
    _user32.GetClientRect(_wt.HWND(hwnd), ctypes.byref(cr))
    pt = _wt.POINT(0, 0)
    _user32.ClientToScreen(_wt.HWND(hwnd), ctypes.byref(pt))
    return pt.x, pt.y, pt.x + cr.right, pt.y + cr.bottom


def set_topmost(hwnd, on: bool) -> None:
    if IS_WIN and hwnd:
        _user32.SetWindowPos(_wt.HWND(hwnd), HWND_TOPMOST if on else HWND_NOTOPMOST, 0, 0, 0, 0,
                             SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)


def caption_height(dpi: int) -> int:
    """Title bar + top/bottom frame of a normal window, physical px."""
    if IS_WIN:
        try:
            gsm = ctypes.windll.user32.GetSystemMetricsForDpi
            return int(gsm(4, dpi) + 2 * (gsm(33, dpi) + gsm(92, dpi)))
        except Exception:
            pass
    return int(round(34 * dpi / 96))


# ==========================================================================
# Remote-controller feedback logic: exact port of RemoteController.ino
# ==========================================================================
class RemoteFeedback:
    """LED and buzzer rules of firmware/RemoteController/RemoteController.ino.

    LED: off = linked & disarmed, solid = linked & armed, slow blink (500 ms)
    = AUTO, fast blink (100 ms) = NO LINK. Buzzer: chirp on mode change and on
    ARM/DISARM, long beep when the link is lost, periodic "no link" beeps,
    long beeps on robot low battery. ``now`` is the remote's millis()."""

    def __init__(self, sound: bool = False):
        self.buzz_off_at = 0
        self.prev_auto = False            # firmware initial values
        self.prev_armed = False
        self.prev_link = False
        self.last_ack_ms: Optional[int] = None
        self.led = False
        self.link = False
        self.freq = 0
        self.reason = ""
        self.vis_until = 0
        self.sound = sound
        self._sound_busy = False

    def _beep(self, now: int, ms: int, freq: int, reason: str) -> None:
        self.buzz_off_at = now + ms
        self.freq = freq
        self.reason = reason
        self.vis_until = max(self.vis_until, now + max(ms, 160))      # make 40 ms chirps visible
        if self.sound and IS_WIN and not self._sound_busy:
            self._sound_busy = True

            def play():
                try:
                    import winsound
                    winsound.Beep(int(freq), int(max(ms, 30)))
                except Exception:
                    pass
                self._sound_busy = False
            threading.Thread(target=play, daemon=True).start()

    def update(self, now: int, sw_auto: bool, armed: bool, packet_acked: bool, robot_low_batt: bool) -> None:
        if self.buzz_off_at and now > self.buzz_off_at:              # buzzerUpdate()
            self.buzz_off_at = 0
        if packet_acked:
            self.last_ack_ms = now
        link = self.last_ack_ms is not None and now - self.last_ack_ms < 300
        if sw_auto != self.prev_auto:
            self._beep(now, 200 if sw_auto else 60, 3000 if sw_auto else 2000, "MODE " + ("AUTO" if sw_auto else "MAN"))
        if armed != self.prev_armed:
            self._beep(now, 150, 3200 if armed else 1500, "ARM" if armed else "DISARM")
        if self.prev_link and not link:
            self._beep(now, 400, 1000, "LINK LOST")
        if not link and (now // 500) % 4 == 0 and not self.buzz_off_at:
            self._beep(now, 40, 1000, "NO LINK")
        if link and robot_low_batt and (now // 1000) % 3 == 0 and not self.buzz_off_at:
            self._beep(now, 600, 900, "LOW BATT")
        self.prev_auto, self.prev_armed, self.prev_link = sw_auto, armed, link
        if not link:
            self.led = bool((now // 100) & 1)          # fast blink = no link
        elif sw_auto:
            self.led = bool((now // 500) & 1)          # slow blink = AUTO
        else:
            self.led = bool(armed)                     # solid = armed
        self.link = link

    def buzzing(self, now: int) -> bool:
        return now < self.vis_until


# ==========================================================================
# Viewer overlay: IR rays, heading/target arrows, trail (any MjvScene)
# ==========================================================================
def add_overlay_geoms(scn, sim, tel, trail: List[Tuple[float, float, float]], line_px: float = 4.0,
                      show_trail: bool = True) -> None:
    """Append the twin's overlay geoms to ``scn`` (viewer user_scn or a
    Renderer scene after update_scene)."""
    import mujoco
    G = mujoco.mjtGeom
    eye = np.eye(3).ravel()
    z3 = np.zeros(3)

    def add(gtype, p0, p1, rgba, width):
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, gtype, z3, z3, eye, np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, gtype, width, np.asarray(p0, float), np.asarray(p1, float))
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        scn.ngeom += 1
        return g

    def sphere(p, r, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, G.mjGEOM_SPHERE, np.array([r, r, r]), np.asarray(p, float), eye,
                            np.asarray(rgba, np.float32))
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        scn.ngeom += 1

    # ---- trail (gold breadcrumb of the walked path) ----
    if show_trail and len(trail) > 1:
        pts = trail
        n = len(pts)
        for i in range(1, n):
            a = 0.25 + 0.65 * i / n
            add(G.mjGEOM_LINE, pts[i - 1], pts[i], (0.83, 0.65, 0.29, a), 3.0)
    # ---- IR beams ----
    try:
        rays = sim.ir_rays()
    except Exception:
        rays = []
    for p0, p1, det in rays:
        if det:
            add(G.mjGEOM_LINE, p0, p1, (1.0, 0.18, 0.15, 1.0), line_px + 1)
            sphere(p1, 0.009, (1.0, 0.18, 0.15, 0.95))
        else:
            add(G.mjGEOM_LINE, p0, p1, (0.15, 0.95, 0.35, 0.9), line_px)
    # ---- heading (white) and heading target (gold arrow) ----
    if tel is not None and tel.state in ("STAND_UP", "ACTIVE", "SIT_DOWN"):
        c = sim.data.xpos[sim.info.torso_body_id].copy()
        c[2] += 0.13                       # above the legs / servo horns
        h = math.radians(tel.heading_world)
        tw = h + math.radians(tel.target - tel.yaw_est)
        base = c.copy()
        base[2] -= 0.10
        add(G.mjGEOM_CAPSULE, base, c, (0.83, 0.65, 0.29, 0.55), 0.0022)          # mast to the body
        add(G.mjGEOM_CAPSULE, c, c + 0.24 * np.array([math.cos(h), math.sin(h), 0.0]),
            (0.95, 0.95, 0.95, 0.9), 0.0035)
        # MuJoCo 4.0.1 draws a connector ARROW at ~half the requested length
        # (measured), so ask for 2 x 0.32 m to get a 0.32 m target arrow.
        add(G.mjGEOM_ARROW, c, c + 0.64 * np.array([math.cos(tw), math.sin(tw), 0.0]),
            (0.83, 0.65, 0.29, 1.0), 0.0048)
        sphere(c, 0.011, (0.83, 0.65, 0.29, 1.0))


# ==========================================================================
# PIL sprite helpers (antialiased by supersampling)
# ==========================================================================
SS = 4


def _new(w, h):
    from PIL import Image
    return Image.new("RGBA", (max(1, int(w * SS)), max(1, int(h * SS))), (0, 0, 0, 0))


def _down(im, w, h):
    from PIL import Image
    return im.resize((max(1, int(round(w))), max(1, int(round(h)))), Image.LANCZOS)


def sprite_round_rect(w, h, r, fill, outline=None, width=1.0, inner_hi=None):
    from PIL import ImageDraw
    im = _new(w, h)
    d = ImageDraw.Draw(im)
    k = SS
    if outline:
        d.rounded_rectangle([0, 0, w * k - 1, h * k - 1], radius=r * k, fill=outline)
        ow = width * k
        d.rounded_rectangle([ow, ow, w * k - 1 - ow, h * k - 1 - ow], radius=max(0, r * k - ow), fill=fill)
    else:
        d.rounded_rectangle([0, 0, w * k - 1, h * k - 1], radius=r * k, fill=fill)
    if inner_hi:
        ow = (width + 0.6) * k
        d.line([r * k, ow + k * 0.6, w * k - r * k, ow + k * 0.6], fill=inner_hi, width=max(1, int(k * 0.8)))
    return _down(im, w, h)


def sprite_radial_disc(r, c_in, c_out, light=(-0.3, -0.35), rim=None, rim_w=1.0, pad=0.0):
    """Disc of radius r (px) with a radial gradient whose centre is offset to
    the light direction (fake 3-D)."""
    from PIL import ImageDraw
    size = 2 * (r + pad)
    im = _new(size, size)
    d = ImageDraw.Draw(im)
    k = SS
    cx = cy = (r + pad) * k
    R = r * k
    if rim:
        d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=rim)
        R -= rim_w * k
    n = 40
    for i in range(n):
        t = i / (n - 1)
        rr = R * (1 - t)
        ox, oy = light[0] * R * t, light[1] * R * t
        col = _mix(c_out, c_in, t ** 0.8)
        d.ellipse([cx + ox - rr, cy + oy - rr, cx + ox + rr, cy + oy + rr], fill=col + (255,))
    return _down(im, size, size)


def sprite_glow(r_core, r_glow, core_in, core_out, glow_rgb, glow_alpha=150):
    from PIL import Image, ImageDraw, ImageFilter
    size = 2 * r_glow
    k = SS
    glow = Image.new("RGBA", (int(size * k), int(size * k)), glow_rgb + (0,))
    a = Image.new("L", glow.size, 0)
    da = ImageDraw.Draw(a)
    c = size * k / 2
    rr = r_core * 1.25 * k
    da.ellipse([c - rr, c - rr, c + rr, c + rr], fill=glow_alpha)
    a = a.filter(ImageFilter.GaussianBlur((r_glow - r_core) * k * 0.45))
    glow.putalpha(a)
    glow = _down(glow, size, size)
    core = sprite_radial_disc(r_core, core_in, core_out, light=(-0.25, -0.3))
    off = int(round(r_glow - r_core))
    glow.alpha_composite(core, (off, off))
    return glow


def sprite_knob(r, active=False, s=1.0):
    """Thumb-stick cap: soft shadow, dark rubber body, concave top, rim."""
    from PIL import Image, ImageDraw, ImageFilter
    pad = 7 * s
    size = 2 * (r + pad)
    k = SS
    im = Image.new("RGBA", (int(size * k), int(size * k)), (0, 0, 0, 0))
    sh = Image.new("L", im.size, 0)
    ds = ImageDraw.Draw(sh)
    c = size * k / 2
    R = r * k
    ds.ellipse([c - R + 2 * s * k, c - R + 4 * s * k, c + R + 2 * s * k, c + R + 4 * s * k], fill=170)
    sh = sh.filter(ImageFilter.GaussianBlur(3.2 * s * k))
    black = Image.new("RGBA", im.size, (0, 0, 0, 255))
    black.putalpha(sh)
    im.alpha_composite(black)
    body = sprite_radial_disc(r, "#59626d", "#1d2228", light=(-0.35, -0.4),
                              rim=(GOLD if active else "#0d1014"), rim_w=(2.0 * s if active else 1.0 * s))
    body = body.resize((int(2 * r * k), int(2 * r * k)))
    im.alpha_composite(body, (int(c - R), int(c - R)))
    d = ImageDraw.Draw(im)
    ri = R * 0.62
    d.ellipse([c - ri, c - ri, c + ri, c + ri], fill=_rgb("#262c33") + (255,), outline=_rgb("#3c444e") + (255,),
              width=int(max(1, 0.9 * s * k)))
    ri2 = R * 0.44
    for i in range(10):
        t = i / 9
        rr = ri2 * (1 - t)
        d.ellipse([c - rr, c - rr + ri2 * 0.15 * t, c + rr, c + rr + ri2 * 0.15 * t],
                  fill=_mix("#1f242a", "#30373f", t) + (255,))
    rd = 2.4 * s * k
    d.ellipse([c - rd, c - rd, c + rd, c + rd], fill=_rgb(GOLD if active else "#566170") + (255,))
    return _down(im, size, size)


def sprite_cone(w, h, apex, ang_deg, half_deg, length, rgb, alpha_near, alpha_far, edge_alpha):
    """Fading wedge (IR beam) drawn into a w x h transparent canvas."""
    from PIL import Image, ImageDraw
    k = SS
    im = Image.new("RGBA", (int(w * k), int(h * k)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    ax, ay = apex[0] * k, apex[1] * k
    n = 24
    for i in range(n, 0, -1):
        L = length * k * i / n
        a = alpha_near + (alpha_far - alpha_near) * (i / n)
        pts = [(ax, ay)]
        for sgn in (-1, 1):
            th = math.radians(ang_deg + sgn * half_deg)
            pts.append((ax + L * math.sin(th), ay - L * math.cos(th)))
        pts = [pts[0], pts[1], pts[2]]
        d.polygon(pts, fill=rgb + (int(a),))
    # edges
    for sgn in (-1, 1):
        th = math.radians(ang_deg + sgn * half_deg)
        d.line([(ax, ay), (ax + length * k * math.sin(th), ay - length * k * math.cos(th))],
               fill=rgb + (edge_alpha,), width=int(k * 1.2))
    return _down(im, w, h)


# ==========================================================================
# Virtual Remote & Telemetry window
# ==========================================================================
class Stick:
    """One thumb stick: value in -100..100 per axis, mouse drag, keyboard
    targets with a fast ramp, and spring return to centre."""

    def __init__(self):
        self.x = self.y = 0.0
        self.kx = self.ky = 0.0          # keyboard / script target
        self.drag = False
        self.mx = self.my = 0.0

    def step(self, dt: float) -> None:
        if self.drag:
            self.x, self.y = self.mx, self.my
            return
        for ax in ("x", "y"):
            v = getattr(self, ax)
            tgt = getattr(self, "k" + ax)
            if abs(tgt) > 1e-6:
                v += max(-900 * dt, min(900 * dt, tgt - v))           # keys: 0 -> 100 in ~0.11 s
            else:
                v *= math.exp(-dt / 0.045)                            # spring back
                if abs(v) < 0.5:
                    v = 0.0
            setattr(self, ax, v)

    @staticmethod
    def deadband(v: float) -> int:
        """Like readAxis(): integer percent with an 8 % deadband."""
        p = int(round(max(-100.0, min(100.0, v))))
        return 0 if abs(p) < 8 else p


class RemoteUI:
    """Canvas-drawn replica of the physical remote + telemetry + scenario panel."""
    W = 520          # logical units (scaled by self.s to physical pixels)
    H = 900

    PAD_L = (118, 220)
    PAD_R = (402, 220)
    PAD_R0 = 60      # well radius
    KNOB_R = 22
    TRAVEL = 30
    SW_MODE = (240, 194)     # switch track top-left (40 x 20)
    SW_ARM = (240, 252)
    POT1 = (44, 236, 346)    # x0, x1, y
    POT2 = (284, 476, 346)
    BTN_W, BTN_H = 156, 34
    BTN_X = (16, 182, 348)
    BTN_Y = (590, 630)
    PLOT = (24, 678, 472, 184)   # x, y, w, h

    def __init__(self, root, scale: float, app: "TwinApp"):
        import tkinter as tk
        import tkinter.font as tkfont
        self.tk = tk
        self.tkfont = tkfont
        self.root = root
        self.s = scale
        self.app = app
        self.left = Stick()
        self.right = Stick()
        self.pot1 = 255.0
        self.pot2 = 128.0
        self.sw_auto = False
        self.sw_armed = False
        self._sw_anim = {"mode": 0.0, "arm": 0.0}
        self.keys = set()
        self.hover = None
        self.pressed = None
        self.drag_target = None
        self._fonts: Dict = {}
        self._img: Dict[str, object] = {}
        self._cache: Dict = {}
        self.cv = tk.Canvas(root, width=self.P(self.W), height=self.P(self.H), highlightthickness=0, bd=0,
                            bg=BG_TOP, cursor="arrow")
        self.cv.pack(fill="both", expand=False)
        self._build_sprites()
        self._build_background()
        self._build_items()
        self._build_plots()
        self.cv.bind("<ButtonPress-1>", self._on_press)
        self.cv.bind("<B1-Motion>", self._on_drag)
        self.cv.bind("<ButtonRelease-1>", self._on_release)
        self.cv.bind("<Motion>", self._on_motion)
        self.cv.bind("<Leave>", lambda e: self._set_hover(None))
        self.cv.bind("<MouseWheel>", self._on_wheel)
        root.bind_all("<KeyPress>", self._on_key_down)
        root.bind_all("<KeyRelease>", self._on_key_up)
        root.bind("<FocusOut>", lambda e: root.after(50, self._focus_check))

    def _focus_check(self):
        try:
            if self.root.focus_get() is None:     # focus went to another application
                self._clear_keys()
        except Exception:
            self._clear_keys()

    # ------------------------------------------------------------------ utils
    def P(self, v: float) -> int:
        return int(round(v * self.s))

    def font(self, size: float, family: str = "Bahnschrift", weight: str = "normal"):
        key = (size, family, weight)
        f = self._fonts.get(key)
        if f is None:
            f = self.tkfont.Font(family=family, size=-max(7, int(round(size * self.s))), weight=weight)
            self._fonts[key] = f
        return f

    def _photo(self, name: str, pil_img):
        from PIL import ImageTk
        ph = ImageTk.PhotoImage(pil_img)
        self._img[name] = ph
        return ph

    def text(self, x, y, txt, size=11, fill=TXT, family="Bahnschrift", weight="normal", anchor="w", tag=None):
        return self.cv.create_text(self.P(x), self.P(y), text=txt, fill=fill, anchor=anchor,
                                   font=self.font(size, family, weight), tags=tag)

    def set_text(self, item, txt, fill=None) -> None:
        key = ("t", item)
        val = (txt, fill)
        if self._cache.get(key) == val:
            return
        self._cache[key] = val
        if fill is None:
            self.cv.itemconfigure(item, text=txt)
        else:
            self.cv.itemconfigure(item, text=txt, fill=fill)

    def set_fill(self, item, fill) -> None:
        key = ("f", item)
        if self._cache.get(key) == fill:
            return
        self._cache[key] = fill
        self.cv.itemconfigure(item, fill=fill)

    def set_image(self, item, name) -> None:
        key = ("i", item)
        if self._cache.get(key) == name:
            return
        self._cache[key] = name
        self.cv.itemconfigure(item, image=self._img[name])

    def move_to(self, item, x, y) -> None:
        key = ("m", item)
        v = (self.P(x), self.P(y))
        if self._cache.get(key) == v:
            return
        self._cache[key] = v
        self.cv.coords(item, *v)

    # --------------------------------------------------------------- sprites
    def _build_sprites(self):
        s = self.s
        P = lambda v: v * s
        self._photo("knob", sprite_knob(P(self.KNOB_R), False, s))
        self._photo("knob_on", sprite_knob(P(self.KNOB_R), True, s))
        self._photo("led_on", sprite_glow(P(7), P(19), "#ffb3a8", "#e0261b", (255, 50, 35), 190))
        self._photo("led_off", sprite_glow(P(7), P(19), "#5a2420", "#2a0d0b", (0, 0, 0), 0))
        self._photo("buz_off", sprite_radial_disc(P(10), "#2a3037", "#0b0d10", rim="#3b434d", rim_w=1.2 * s))
        self._photo("buz_on", sprite_glow(P(10), P(22), "#4a4030", "#0b0d10", (212, 166, 74), 170))
        # switches (40 x 20 tracks) and thumb
        for name, col in (("sw_off", "#2b333c"), ("sw_gold", GOLD), ("sw_red", "#e5484d"), ("sw_green", "#2fbf71")):
            self._photo(name, sprite_round_rect(P(40), P(20), P(10), fill=_rgb(col) + (255,),
                                                outline=_rgb("#0b0e12") + (255,), width=1.2 * s))
        self._photo("thumb", sprite_radial_disc(P(8), "#ffffff", "#b9c1ca", light=(-0.2, -0.3),
                                                rim="#11151a", rim_w=0.8 * s))
        # slide-pot thumb
        from PIL import ImageDraw
        th = sprite_round_rect(P(14), P(26), P(4), fill=_rgb("#c9d0d8") + (255,), outline=_rgb("#0c0f13") + (255,),
                               width=1.0 * s)
        d = ImageDraw.Draw(th)
        for i in (-1, 0, 1):
            yy = P(13) + i * P(4)
            d.line([P(3.5), yy, P(10.5), yy], fill=_rgb("#7d8792") + (255,), width=max(1, int(s)))
        self._photo("pot_thumb", th)
        # buttons
        bw, bh = P(self.BTN_W), P(self.BTN_H)
        r = P(9)
        self._photo("btn", sprite_round_rect(bw, bh, r, fill=_rgb("#1c2631") + (255,), outline=_rgb("#2e3b4a") + (255,),
                                             width=1.1 * s, inner_hi=_rgb("#26323f") + (255,)))
        self._photo("btn_hover", sprite_round_rect(bw, bh, r, fill=_rgb("#243140") + (255,), outline=_rgb(GOLD) + (255,),
                                                   width=1.2 * s, inner_hi=_rgb("#2e3d4e") + (255,)))
        self._photo("btn_down", sprite_round_rect(bw, bh, r, fill=_rgb("#121920") + (255,), outline=_rgb(GOLD) + (255,),
                                                  width=1.6 * s))
        self._photo("btn_alert", sprite_round_rect(bw, bh, r, fill=_rgb("#5a1714") + (255,), outline=_rgb(RED) + (255,),
                                                   width=1.6 * s))
        self._photo("btn_warn", sprite_round_rect(bw, bh, r, fill=_rgb("#3d3216") + (255,), outline=_rgb(GOLD) + (255,),
                                                  width=1.6 * s))
        self._photo("pill_on", sprite_round_rect(P(40), P(18), P(9), fill=_rgb("#1f7a4a") + (255,),
                                                 outline=_rgb(GREEN) + (255,), width=1.0 * s))
        self._photo("pill_off", sprite_round_rect(P(40), P(18), P(9), fill=_rgb("#5a1714") + (255,),
                                                  outline=_rgb(RED) + (255,), width=1.0 * s))
        self._photo("keycap", sprite_round_rect(P(22), P(17), P(4), fill=_rgb("#121920") + (255,),
                                                outline=_rgb("#3a4858") + (255,), width=1.0 * s))
        self._photo("keycap_w", sprite_round_rect(P(44), P(17), P(4), fill=_rgb("#121920") + (255,),
                                                  outline=_rgb("#3a4858") + (255,), width=1.0 * s))
        # IR beams (drawn in the IR panel's local box 120 x 150; apex = sensor)
        # local box origin = (IR_GX - 59, IR_GY - 76); sensors sit at (IR_GX -/+ 6, IR_GY - 23)
        bw_, bh_ = P(118), P(150)
        for side, apx, ang in (("L", (P(53), P(53)), -18), ("R", (P(65), P(53)), 18)):
            self._photo(f"ir{side}_clear", sprite_cone(bw_, bh_, apx, ang, 12, P(44), (61, 220, 132), 80, 12, 150))
            self._photo(f"ir{side}_hit", sprite_cone(bw_, bh_, apx, ang, 12, P(44), (255, 69, 58), 230, 70, 255))

    # ------------------------------------------------------------ background
    def _build_background(self):
        from PIL import Image, ImageDraw, ImageFilter
        s = self.s
        W, H = self.P(self.W), self.P(self.H)
        k = 3
        g = Image.linear_gradient("L").resize((W, H))
        bg = Image.composite(Image.new("RGB", (W, H), BG_BOT), Image.new("RGB", (W, H), BG_TOP), g)
        # soft shadow of the remote
        sh = Image.new("L", (W, H), 0)
        ds = ImageDraw.Draw(sh)
        q1 = lambda v: v * s
        self._remote_shapes(ds, q1, grow=0, fill=200, dy=6)
        sh = sh.filter(ImageFilter.GaussianBlur(10 * s))
        bg.paste(Image.new("RGB", (W, H), "#020304"), (0, 0), sh)
        big = bg.resize((W * k, H * k), Image.BILINEAR)
        d = ImageDraw.Draw(big)
        q = lambda v: v * s * k
        # ---- header accent ----
        d.rounded_rectangle([q(16), q(14), q(20), q(48)], radius=q(2), fill=GOLD)
        # SIMULATION badge
        d.rounded_rectangle([q(392), q(17), q(504), q(41)], radius=q(12), fill="#1a232d", outline=GOLD, width=int(q(1.2)))
        d.ellipse([q(402), q(25), q(410), q(33)], fill=GREEN)
        # ---- antenna (behind the body) ----
        d.rounded_rectangle([q(452), q(54), q(464), q(98)], radius=q(5), fill="#1a1e23", outline="#3a424c", width=int(q(1)))
        d.rounded_rectangle([q(450), q(50), q(466), q(60)], radius=q(4), fill="#a8853c")
        d.rounded_rectangle([q(446), q(84), q(470), q(98)], radius=q(3), fill="#2a3038", outline="#3a424c", width=int(q(1)))
        # ---- remote body: edge, then gradient fill ----
        edge = Image.new("L", big.size, 0)
        self._remote_shapes(ImageDraw.Draw(edge), q, grow=1.6, fill=255)
        big.paste(Image.new("RGB", big.size, "#424c58"), (0, 0), edge)
        mask = Image.new("L", big.size, 0)
        self._remote_shapes(ImageDraw.Draw(mask), q, grow=0, fill=255)
        y0, y1 = int(q(84)), int(q(410))
        gb = Image.linear_gradient("L").resize((big.size[0], y1 - y0))
        body = Image.composite(Image.new("RGB", gb.size, "#181c21"), Image.new("RGB", gb.size, "#2e353e"), gb)
        full = Image.new("RGB", big.size, "#22272e")
        full.paste(body, (0, y0))
        big.paste(full, (0, 0), mask)
        d = ImageDraw.Draw(big)
        # top-edge highlight
        d.arc([q(16), q(84), q(16 + 96), q(84 + 96)], 180, 270, fill="#56616e", width=int(q(1.2)))
        d.line([q(64), q(84.8), q(456), q(84.8)], fill="#56616e", width=int(q(1.2)))
        d.arc([q(504 - 96), q(84), q(504), q(84 + 96)], 270, 360, fill="#56616e", width=int(q(1.2)))
        # status strip (recessed)
        d.rounded_rectangle([q(38), q(96), q(482), q(130)], radius=q(10), fill="#0f1317", outline="#080a0c", width=int(q(1.2)))
        d.line([q(48), q(129.5), q(472), q(129.5)], fill="#2f3741", width=int(q(1)))
        # joystick wells
        for cx, cy in (self.PAD_L, self.PAD_R):
            R0 = self.PAD_R0
            # bezel ring with vertical gradient
            ring = Image.new("L", big.size, 0)
            ImageDraw.Draw(ring).ellipse([q(cx - R0 - 8), q(cy - R0 - 8), q(cx + R0 + 8), q(cy + R0 + 8)], fill=255)
            yy0, yy1 = int(q(cy - R0 - 8)), int(q(cy + R0 + 8))
            gr = Image.linear_gradient("L").resize((big.size[0], yy1 - yy0))
            gimg = Image.composite(Image.new("RGB", gr.size, "#15191e"), Image.new("RGB", gr.size, "#4a535e"), gr)
            fullr = Image.new("RGB", big.size, "#2a3038")
            fullr.paste(gimg, (0, yy0))
            big.paste(fullr, (0, 0), ring)
            d = ImageDraw.Draw(big)
            # dark well with radial gradient (light from top-left)
            n = 36
            for i in range(n):
                t = i / (n - 1)
                rr = R0 * (1 - t)
                col = _mix("#07090b", "#1b2128", t ** 1.2)
                ox, oy = 4 * t, 6 * t
                d.ellipse([q(cx + ox - rr), q(cy + oy - rr), q(cx + ox + rr), q(cy + oy + rr)], fill=col)
            # travel ring + cross ticks
            tr = self.TRAVEL + 2
            d.ellipse([q(cx - tr), q(cy - tr), q(cx + tr), q(cy + tr)], outline="#28303a", width=int(q(1)))
            for a in range(0, 360, 45):
                ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
                r1, r2 = R0 - 9, R0 - 3 if a % 90 == 0 else R0 - 6
                d.line([q(cx + r1 * ca), q(cy + r1 * sa), q(cx + r2 * ca), q(cy + r2 * sa)],
                       fill="#3b4652" if a % 90 == 0 else "#2a333d", width=int(q(1.4 if a % 90 == 0 else 1)))
        # toggle plate
        d.rounded_rectangle([q(194), q(158), q(326), q(280)], radius=q(14), fill="#1c2127", outline="#12161a", width=int(q(1.2)))
        # pot grooves
        for x0, x1, y in (self.POT1, self.POT2):
            d.rounded_rectangle([q(x0), q(y - 5), q(x1), q(y + 5)], radius=q(5), fill="#0b0e11", outline="#353e48", width=int(q(1)))
            for i in range(11):
                xx = x0 + (x1 - x0) * i / 10
                d.line([q(xx), q(y + 9), q(xx), q(y + (13 if i % 5 == 0 else 11))], fill="#4a5562", width=int(q(1)))
        # screws
        for cx, cy in ((36, 150), (484, 150), (112, 392), (408, 392)):
            d.ellipse([q(cx - 4.5), q(cy - 4.5), q(cx + 4.5), q(cy + 4.5)], fill="#3c4550", outline="#101317", width=int(q(1)))
            d.line([q(cx - 2.6), q(cy + 1.4), q(cx + 2.6), q(cy - 1.4)], fill="#14181d", width=int(q(1.2)))
        # ---- telemetry panel ----
        d.rounded_rectangle([q(16), q(420), q(504), q(580)], radius=q(14), fill=PANEL, outline=PANEL_EDGE, width=int(q(1.2)))
        d.line([q(384), q(432), q(384), q(568)], fill=PANEL_EDGE, width=int(q(1)))
        # IR glyph (top view, front = up)
        gx, gy = 444, 520
        hexp = [(0, -24), (16, -13), (16, 13), (0, 24), (-16, 13), (-16, -13)]
        for (lx, ly) in [(16, -13), (21, 0), (16, 13), (-16, -13), (-21, 0), (-16, 13)]:
            d.line([q(gx + lx), q(gy + ly), q(gx + lx * 1.9), q(gy + ly * 1.4 + (0 if ly == 0 else (6 if ly > 0 else -6)))],
                   fill="#4b5663", width=int(q(2.2)))
        d.polygon([(q(gx + a), q(gy + b)) for a, b in hexp], fill="#26303a", outline=GOLD)
        d.rounded_rectangle([q(gx - 9), q(gy - 25), q(gx - 3), q(gy - 20)], radius=q(1), fill="#2f6fd6")
        d.rounded_rectangle([q(gx + 3), q(gy - 25), q(gx + 9), q(gy - 20)], radius=q(1), fill="#2f6fd6")
        d.polygon([(q(gx), q(gy - 10)), (q(gx - 5), q(gy - 2)), (q(gx + 5), q(gy - 2))], fill=GOLD)
        # ---- plot panel ----
        d.rounded_rectangle([q(16), q(670), q(504), q(870)], radius=q(14), fill=PANEL, outline=PANEL_EDGE, width=int(q(1.2)))
        img = big.resize((W, H), Image.LANCZOS)
        self.cv.create_image(0, 0, image=self._photo("bg", img), anchor="nw")

    def _remote_shapes(self, d, q, grow=0.0, fill=255, dy=0.0):
        """Gamepad silhouette: rounded body + two grips."""
        g = grow
        d.rounded_rectangle([q(16 - g), q(84 - g + dy), q(504 + g), q(378 + g + dy)], radius=q(46 + g), fill=fill)
        for cx in (112, 408):
            d.ellipse([q(cx - 90 - g), q(318 - g + dy), q(cx + 90 + g), q(410 + g + dy)], fill=fill)

    # ----------------------------------------------------------------- items
    def _build_items(self):
        cv = self.cv
        # header
        self.text(28, 22, "VIRTUAL REMOTE & TELEMETRY", 18, GOLD, "Bahnschrift SemiBold")
        self.text(28, 43, "Hexapod digital twin  |  MuJoCo physics simulation", 11, TXT_DIM)
        self.text(416, 29, "SIMULATION", 10.5, TXT, "Bahnschrift SemiBold")
        # status strip
        self.i_led = cv.create_image(self.P(60), self.P(113), image=self._img["led_off"])
        self.text(76, 113, "STATUS", 10, TXT_DIM)
        self.i_buz = cv.create_image(self.P(146), self.P(113), image=self._img["buz_off"])
        self.t_buz = self.text(162, 113, "BUZZER", 10, TXT_DIM)
        self.text(300, 113, "HEX-RC  2.4 GHz", 10.5, GOLD, "Bahnschrift SemiBold", anchor="center")
        self.i_bars = []
        for i in range(4):
            x0 = 398 + i * 7
            h = 5 + i * 3.5
            it = cv.create_rectangle(self.P(x0), self.P(121 - h), self.P(x0 + 4.5), self.P(121), fill=GREEN, width=0)
            self.i_bars.append(it)
        self.t_link = self.text(432, 113, "LINK", 10, TXT_DIM)
        # sticks
        self.text(self.PAD_L[0], 142, "LEFT STICK  -  MOVE / STRAFE", 9.5, TXT_DIM, anchor="center")
        self.text(self.PAD_R[0], 142, "RIGHT STICK  -  TURN", 9.5, TXT_DIM, anchor="center")
        self.i_knobL = cv.create_image(self.P(self.PAD_L[0]), self.P(self.PAD_L[1]), image=self._img["knob"])
        self.i_knobR = cv.create_image(self.P(self.PAD_R[0]), self.P(self.PAD_R[1]), image=self._img["knob"])
        self.t_stickL = self.text(self.PAD_L[0], 300, "LY +0   LX +0", 10.5, TXT_DIM, "Consolas", anchor="center")
        self.t_stickR = self.text(self.PAD_R[0], 300, "RX +0", 10.5, TXT_DIM, "Consolas", anchor="center")
        # toggles
        self.text(260, 175, "MODE", 9.5, TXT_DIM, anchor="center")
        self.i_swm = cv.create_image(self.P(self.SW_MODE[0]), self.P(self.SW_MODE[1]), image=self._img["sw_off"], anchor="nw")
        self.i_swm_th = cv.create_image(self.P(self.SW_MODE[0] + 10), self.P(self.SW_MODE[1] + 10), image=self._img["thumb"])
        self.t_man = self.text(236, 204, "MANUAL", 10, TXT, "Bahnschrift SemiBold", anchor="e")
        self.t_auto = self.text(284, 204, "AUTO", 10, TXT_MUTED, "Bahnschrift SemiBold", anchor="w")
        self.text(260, 233, "ARM", 9.5, TXT_DIM, anchor="center")
        self.i_swa = cv.create_image(self.P(self.SW_ARM[0]), self.P(self.SW_ARM[1]), image=self._img["sw_off"], anchor="nw")
        self.i_swa_th = cv.create_image(self.P(self.SW_ARM[0] + 10), self.P(self.SW_ARM[1] + 10), image=self._img["thumb"])
        self.t_dis = self.text(236, 262, "DISARM", 10, TXT, "Bahnschrift SemiBold", anchor="e")
        self.t_arm = self.text(284, 262, "ARM", 10, TXT_MUTED, "Bahnschrift SemiBold", anchor="w")
        # pots
        self.text(self.POT1[0], 327, "SPEED  (POT1)", 9.5, TXT_DIM)
        self.t_pot1 = self.text(self.POT1[1], 327, "100 %", 10, TXT, "Consolas", anchor="e")
        self.text(self.POT2[0], 327, "HEIGHT  (POT2)", 9.5, TXT_DIM)
        self.t_pot2 = self.text(self.POT2[1], 327, "110 mm", 10, TXT, "Consolas", anchor="e")
        self.l_pot1 = cv.create_line(0, 0, 1, 1, fill=GOLD, width=max(2, self.P(4)), capstyle="round")
        self.l_pot2 = cv.create_line(0, 0, 1, 1, fill=GOLD, width=max(2, self.P(4)), capstyle="round")
        self.i_pot1 = cv.create_image(0, 0, image=self._img["pot_thumb"])
        self.i_pot2 = cv.create_image(0, 0, image=self._img["pot_thumb"])
        # telemetry
        self.text(32, 437, "TELEMETRY", 11, GOLD, "Bahnschrift SemiBold")
        self.t_clock = self.text(372, 437, "", 9.5, TXT_DIM, "Consolas", anchor="e")
        rows = [("STATE", "MODE"), ("YAW", "TARGET"), ("ERROR", "HDG PID"), ("BATTERY", "SERVO I"),
                ("SPEED", "BATT I"), ("PATH", "MANOEUV.")]
        self.t_vals = {}
        for i, (a, b) in enumerate(rows):
            y = 460 + i * 19.5
            self.text(32, y, a, 9.5, TXT_MUTED)
            self.t_vals[a] = self.text(96, y, "-", 12, TXT, "Consolas")
            self.text(206, y, b, 9.5, TXT_MUTED)
            self.t_vals[b] = self.text(272, y, "-", 12, TXT, "Consolas")
        self.text(444, 437, "IR SENSORS", 11, GOLD, "Bahnschrift SemiBold", anchor="center")
        ox, oy = 444 - 59, 520 - 76
        self.i_irL = cv.create_image(self.P(ox), self.P(oy), image=self._img["irL_clear"], anchor="nw")
        self.i_irR = cv.create_image(self.P(ox), self.P(oy), image=self._img["irR_clear"], anchor="nw")
        self.t_irL = self.text(414, 563, "L  ---", 10, TXT_DIM, "Consolas", anchor="center")
        self.t_irR = self.text(474, 563, "R  ---", 10, TXT_DIM, "Consolas", anchor="center")
        # buttons
        self.buttons = {}
        specs = [("pid", "HEADING PID", "P"), ("push", "PUSH ROBOT", "B"), ("reset", "RESET", "R"),
                 ("radio", "SIMULATE RADIO LOSS", "L"), ("pause", "PAUSE", "SPACE"), ("view", "VIEW: TRACK", "C")]
        for idx, (key, label, hint) in enumerate(specs):
            col, row = idx % 3, idx // 3
            x0, y0 = self.BTN_X[col], self.BTN_Y[row]
            bg = cv.create_image(self.P(x0), self.P(y0), image=self._img["btn"], anchor="nw")
            t = self.text(x0 + 12, y0 + self.BTN_H / 2, label, 10.5, TXT, "Bahnschrift SemiBold")
            wide = len(hint) > 1
            kc = cv.create_image(self.P(x0 + self.BTN_W - 8), self.P(y0 + self.BTN_H / 2),
                                 image=self._img["keycap_w" if wide else "keycap"], anchor="e")
            kt = self.text(x0 + self.BTN_W - 8 - (22 if wide else 11), y0 + self.BTN_H / 2 + 0.5, hint,
                           8 if wide else 9, TXT_DIM, "Consolas", anchor="center")
            self.buttons[key] = {"box": (x0, y0, x0 + self.BTN_W, y0 + self.BTN_H), "bg": bg, "t": t,
                                 "kc": kc, "kt": kt}
        b = self.buttons["pid"]
        x0, y0 = b["box"][0], b["box"][1]
        self.cv.delete(b["kc"])
        self.cv.delete(b["kt"])
        b["pill"] = cv.create_image(self.P(x0 + self.BTN_W - 8), self.P(y0 + self.BTN_H / 2), image=self._img["pill_on"],
                                    anchor="e")
        b["pt"] = self.text(x0 + self.BTN_W - 28, y0 + self.BTN_H / 2, "ON", 9.5, TXT, "Bahnschrift SemiBold", anchor="center")
        # footer
        self.text(self.W / 2, 886, "WASD move  -  Q/E turn  -  M mode  -  Enter arm  -  P pid  -  B push  -  "
                  "L radio  -  R reset  -  Space pause  -  C view", 9, TXT_MUTED, "Bahnschrift SemiCondensed",
                  anchor="center")

    # ----------------------------------------------------------------- plots
    def _build_plots(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        x, y, w, h = self.PLOT
        dpi = 96 * self.s
        fig = Figure(figsize=(self.P(w) / dpi, self.P(h) / dpi), dpi=dpi, facecolor=PANEL)
        self.fig = fig
        ax1 = fig.add_axes([0.105, 0.56, 0.88, 0.40])
        ax2 = fig.add_axes([0.105, 0.13, 0.88, 0.34])
        for ax in (ax1, ax2):
            ax.set_facecolor("#0f161d")
            for sp in ax.spines.values():
                sp.set_color("#2a3644")
            ax.tick_params(colors=TXT_DIM, labelsize=6.5, length=2, pad=1.5)
            ax.grid(True, color="#1f2b38", lw=0.6)
            ax.set_xlim(-20, 0)
        ax1.tick_params(labelbottom=False)
        ax1.set_ylabel("heading (deg)", color=TXT_DIM, fontsize=6.5, labelpad=2)
        ax2.set_ylabel("current (A)", color=TXT_DIM, fontsize=6.5, labelpad=2)
        ax2.set_xlabel("time (s), last 20 s", color=TXT_DIM, fontsize=6.5, labelpad=1)
        self.ln_yaw, = ax1.plot([], [], color=GOLD, lw=1.5, label="yaw (IMU estimate)", animated=True)
        self.ln_tgt, = ax1.plot([], [], color=SKY, lw=1.2, ls=(0, (4, 2)), label="target", animated=True)
        self.ln_rail, = ax2.plot([], [], color=BLUISH_GREEN, lw=1.1, label="servo rail 6 V", animated=True)
        self.ln_bat, = ax2.plot([], [], color=PINK, lw=1.1, label="battery", animated=True)
        lim = self.app.cfg.power.buck_limit_a
        ax2.axhline(lim, color=RED, lw=0.8, ls=":", alpha=0.85, label=f"buck limit {lim:.0f} A")
        for ax, nc in ((ax1, 2), (ax2, 3)):
            ax.legend(loc="upper left", fontsize=5.8, frameon=False, ncol=nc, handlelength=1.6,
                      borderaxespad=0.2, labelcolor=TXT_DIM, columnspacing=1.2)
        ax1.set_ylim(-30, 30)
        ax2.set_ylim(0, 18)
        self.ax1, self.ax2 = ax1, ax2
        self.mpl = FigureCanvasTkAgg(fig, master=self.cv)
        wdg = self.mpl.get_tk_widget()
        # The process is DPI aware and the figure dpi already includes the UI
        # scale: stop matplotlib from multiplying by the device pixel ratio again.
        wdg.unbind("<Map>")
        wdg.configure(highlightthickness=0, bd=0, bg=PANEL)
        self.cv.create_window(self.P(x), self.P(y), window=wdg, anchor="nw", width=self.P(w), height=self.P(h))
        self._plot_bg = None
        self.mpl.mpl_connect("draw_event", self._on_mpl_draw)
        self.mpl.draw()
        self.plot_ms = 0.0

    def _on_mpl_draw(self, _event=None):
        """Full redraw happened (first show, resize, re-scale): refresh the blit
        background and paint the animated lines on top."""
        self._plot_bg = self.mpl.copy_from_bbox(self.fig.bbox)
        for ln, ax in ((self.ln_tgt, self.ax1), (self.ln_yaw, self.ax1), (self.ln_rail, self.ax2), (self.ln_bat, self.ax2)):
            ax.draw_artist(ln)

    def update_plots(self, hist) -> None:
        t0 = time.perf_counter()
        if not hist:
            return
        a = np.asarray(hist, dtype=float)
        tnow = a[-1, 0]
        m = a[:, 0] >= tnow - 20.0
        a = a[m]
        x = a[:, 0] - tnow
        yaw, tgt, ir, ib = a[:, 1], a[:, 2], a[:, 3], a[:, 4]
        full = self._plot_bg is None
        # heading axis: re-scale with hysteresis (full redraw only then)
        lo, hi = float(min(yaw.min(), tgt.min())), float(max(yaw.max(), tgt.max()))
        y0, y1 = self.ax1.get_ylim()
        span = max(hi - lo, 20.0)
        if lo < y0 or hi > y1 or (y1 - y0) > 3.5 * span:
            c = 0.5 * (lo + hi)
            half = 0.5 * span * 1.35 + 4
            self.ax1.set_ylim(math.floor((c - half) / 10) * 10, math.ceil((c + half) / 10) * 10)
            full = True
        cmax = float(max(ir.max(), ib.max()))
        yc0, yc1 = self.ax2.get_ylim()
        want = max(18.0, math.ceil(cmax * 1.15 / 2) * 2)
        if abs(want - yc1) > 1e-6 and (cmax > yc1 * 0.95 or want < yc1 * 0.7):
            self.ax2.set_ylim(0, want)
            full = True
        self.ln_yaw.set_data(x, yaw)
        self.ln_tgt.set_data(x, tgt)
        self.ln_rail.set_data(x, ir)
        self.ln_bat.set_data(x, ib)
        if full:
            self.mpl.draw()                       # -> _on_mpl_draw refreshes the background
        self.mpl.restore_region(self._plot_bg)
        for ln, ax in ((self.ln_tgt, self.ax1), (self.ln_yaw, self.ax1), (self.ln_rail, self.ax2), (self.ln_bat, self.ax2)):
            ax.draw_artist(ln)
        self.mpl.blit(self.fig.bbox)
        self.plot_ms = (time.perf_counter() - t0) * 1000

    def clear_plots(self) -> None:
        self.ax1.set_ylim(-30, 30)
        self.ax2.set_ylim(0, 18)
        for ln in (self.ln_yaw, self.ln_tgt, self.ln_rail, self.ln_bat):
            ln.set_data([], [])
        self.mpl.draw()

    # ----------------------------------------------------------- hit tests
    def _hit(self, X, Y) -> Optional[str]:
        x, y = X / self.s, Y / self.s
        for name, (cx, cy) in (("padL", self.PAD_L), ("padR", self.PAD_R)):
            if (x - cx) ** 2 + (y - cy) ** 2 <= (self.PAD_R0 + 8) ** 2:
                return name
        for name, (x0, x1, yy) in (("pot1", self.POT1), ("pot2", self.POT2)):
            if x0 - 10 <= x <= x1 + 10 and yy - 16 <= y <= yy + 14:
                return name
        if 190 <= x <= 330 and 186 <= y <= 222:
            return "sw_mode"
        if 190 <= x <= 330 and 244 <= y <= 280:
            return "sw_arm"
        for k, b in self.buttons.items():
            x0, y0, x1, y1 = b["box"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return "btn_" + k
        return None

    def _set_hover(self, h):
        if h == self.hover:
            return
        self.hover = h
        self.cv.configure(cursor="hand2" if h else "arrow")

    def _on_motion(self, e):
        if self.drag_target is None:
            self._set_hover(self._hit(e.x, e.y))

    def _stick_from_mouse(self, stick: Stick, center, X, Y):
        dx = X / self.s - center[0]
        dy = Y / self.s - center[1]
        r = math.hypot(dx, dy)
        lim = self.TRAVEL
        if r > lim:
            dx, dy = dx * lim / r, dy * lim / r
        stick.mx = dx / lim * 100
        stick.my = -dy / lim * 100

    def _pot_from_mouse(self, which, X):
        x0, x1, _ = self.POT1 if which == "pot1" else self.POT2
        v = (X / self.s - x0) / (x1 - x0) * 255
        v = max(0.0, min(255.0, v))
        if which == "pot1":
            self.pot1 = v
        else:
            self.pot2 = v

    def _on_press(self, e):
        self.cv.focus_set()
        h = self._hit(e.x, e.y)
        self.drag_target = h
        if h == "padL":
            self.left.drag = True
            self._stick_from_mouse(self.left, self.PAD_L, e.x, e.y)
        elif h == "padR":
            self.right.drag = True
            self._stick_from_mouse(self.right, self.PAD_R, e.x, e.y)
        elif h in ("pot1", "pot2"):
            self._pot_from_mouse(h, e.x)
        elif h == "sw_mode":
            self.app.toggle_mode()
        elif h == "sw_arm":
            self.app.toggle_arm()
        elif h and h.startswith("btn_"):
            self.pressed = h[4:]

    def _on_drag(self, e):
        h = self.drag_target
        if h == "padL":
            self._stick_from_mouse(self.left, self.PAD_L, e.x, e.y)
        elif h == "padR":
            self._stick_from_mouse(self.right, self.PAD_R, e.x, e.y)
        elif h in ("pot1", "pot2"):
            self._pot_from_mouse(h, e.x)

    def _on_release(self, e):
        h = self.drag_target
        self.drag_target = None
        self.left.drag = self.right.drag = False
        if h and h.startswith("btn_") and self._hit(e.x, e.y) == h:
            self.app.button(h[4:])
        self.pressed = None
        self._set_hover(self._hit(e.x, e.y))

    def _on_wheel(self, e):
        h = self._hit(e.x, e.y)
        step = 8 if e.delta > 0 else -8
        if h == "pot1":
            self.pot1 = max(0.0, min(255.0, self.pot1 + step))
        elif h == "pot2":
            self.pot2 = max(0.0, min(255.0, self.pot2 + step))

    # ------------------------------------------------------------ keyboard
    STICK_KEYS = {"w", "a", "s", "d", "q", "e"}

    def _on_key_down(self, e):
        k = (e.keysym or "").lower()
        if k in self.STICK_KEYS:
            self.keys.add(k)
            self._apply_keys()
            return
        if k in self.keys:
            return
        acts = {"m": self.app.toggle_mode, "return": self.app.toggle_arm, "kp_enter": self.app.toggle_arm,
                "p": lambda: self.app.button("pid"), "b": lambda: self.app.button("push"),
                "l": lambda: self.app.button("radio"), "r": lambda: self.app.button("reset"),
                "space": lambda: self.app.button("pause"), "c": lambda: self.app.button("view")}
        if k in acts:
            self.keys.add(k)                 # ignore auto-repeat until released
            acts[k]()
        elif k == "up":
            self.pot1 = min(255.0, self.pot1 + 16)
        elif k == "down":
            self.pot1 = max(0.0, self.pot1 - 16)
        elif k == "prior":
            self.pot2 = min(255.0, self.pot2 + 16)
        elif k == "next":
            self.pot2 = max(0.0, self.pot2 - 16)

    def _on_key_up(self, e):
        k = (e.keysym or "").lower()
        self.keys.discard(k)
        if k in self.STICK_KEYS:
            self._apply_keys()

    def _clear_keys(self):
        self.keys.clear()
        self._apply_keys()

    def _apply_keys(self):
        K = self.keys
        self.left.ky = 100.0 * (("w" in K) - ("s" in K))
        self.left.kx = 100.0 * (("d" in K) - ("a" in K))
        self.right.kx = 100.0 * (("e" in K) - ("q" in K))
        self.right.ky = 0.0

    def press_keys(self, keys) -> None:
        """Smoke/self-test driving: behave as if exactly these stick keys are held."""
        self.keys = {k for k in self.keys if k not in self.STICK_KEYS} | set(keys)
        self._apply_keys()

    # -------------------------------------------------------------- inputs
    def inputs(self) -> Dict:
        return {"lx": Stick.deadband(self.left.x), "ly": Stick.deadband(self.left.y),
                "rx": Stick.deadband(self.right.x), "ry": Stick.deadband(self.right.y),
                "pot1": int(round(self.pot1)), "pot2": int(round(self.pot2)),
                "auto": self.sw_auto, "armed": self.sw_armed}

    # -------------------------------------------------------------- render
    def animate(self, dt: float) -> None:
        self.left.step(dt)
        self.right.step(dt)
        for name, on in (("mode", self.sw_auto), ("arm", self.sw_armed)):
            v = self._sw_anim[name]
            tgt = 1.0 if on else 0.0
            v += max(-dt / 0.12, min(dt / 0.12, tgt - v))
            self._sw_anim[name] = v

    def refresh(self, app: "TwinApp") -> None:
        """Redraw dynamic items from the remote + app state (~30 Hz)."""
        P = self.P
        # sticks
        for st, item, c in ((self.left, self.i_knobL, self.PAD_L), (self.right, self.i_knobR, self.PAD_R)):
            self.move_to(item, c[0] + st.x / 100 * self.TRAVEL, c[1] - st.y / 100 * self.TRAVEL)
            self.set_image(item, "knob_on" if (abs(st.x) > 4 or abs(st.y) > 4) else "knob")
        inp = self.inputs()
        self.set_text(self.t_stickL, f"LY {inp['ly']:+4d}   LX {inp['lx']:+4d}",
                      TXT if (inp["ly"] or inp["lx"]) else TXT_DIM)
        self.set_text(self.t_stickR, f"RX {inp['rx']:+4d}", TXT if inp["rx"] else TXT_DIM)
        # switches
        for name, track, thumb, pos, col, on_t, off_t, on_col in (
                ("mode", self.i_swm, self.i_swm_th, self.SW_MODE, "sw_gold", self.t_auto, self.t_man, GOLD),
                ("arm", self.i_swa, self.i_swa_th, self.SW_ARM, "sw_red", self.t_arm, self.t_dis, "#ff6b61")):
            v = self._sw_anim[name]
            self.move_to(thumb, pos[0] + 10 + 20 * v, pos[1] + 10)
            on = v > 0.5
            self.set_image(track, col if on else "sw_off")
            self.set_fill(on_t, on_col if on else TXT_MUTED)
            self.set_fill(off_t, TXT_MUTED if on else TXT)
        # pots
        for val, (x0, x1, y), line, th, txt, fmt in (
                (self.pot1, self.POT1, self.l_pot1, self.i_pot1, self.t_pot1,
                 lambda v: f"{int(round(v)):3d}  {100 * (0.3 + 0.7 * v / 255):3.0f} %"),
                (self.pot2, self.POT2, self.l_pot2, self.i_pot2, self.t_pot2,
                 lambda v: f"{int(round(v)):3d}  {app.cfg.stance.height_min_mm + (app.cfg.stance.height_max_mm - app.cfg.stance.height_min_mm) * v / 255:3.0f} mm")):
            xx = x0 + (x1 - x0) * val / 255
            key = ("pot", line)
            if self._cache.get(key) != round(xx, 2):
                self._cache[key] = round(xx, 2)
                self.cv.coords(line, P(x0 + 2), P(y), P(max(x0 + 2.5, xx)), P(y))
            self.move_to(th, xx, y)
            self.set_text(txt, fmt(val))
        # LED / buzzer / link
        fb = app.feedback
        now = app.millis()
        self.set_image(self.i_led, "led_on" if fb.led else "led_off")
        buzzing = fb.buzzing(now)
        self.set_image(self.i_buz, "buz_on" if buzzing else "buz_off")
        self.set_text(self.t_buz, (fb.reason if buzzing else "BUZZER"), GOLD if buzzing else TXT_DIM)
        for i, it in enumerate(self.i_bars):
            col = GREEN if fb.link else (RED if i == 0 else "#3a2422")
            key = ("bar", it)
            if self._cache.get(key) != col:
                self._cache[key] = col
                self.cv.itemconfigure(it, fill=col)
        self.set_text(self.t_link, "LINK" if fb.link else "NO LINK", TXT_DIM if fb.link else RED)
        # buttons
        for k, b in self.buttons.items():
            img = "btn"
            if k == "radio" and app.radio_lost:
                img = "btn_alert"
            elif k == "pause" and app.paused:
                img = "btn_warn"
            elif k == "push" and app.push_flash_until > time.perf_counter():
                img = "btn_warn"
            elif self.pressed == k and self.hover == "btn_" + k:
                img = "btn_down"
            elif self.hover == "btn_" + k:
                img = "btn_hover"
            self.set_image(b["bg"], img)
        self.set_text(self.buttons["radio"]["t"], "RADIO LOST - RESTORE" if app.radio_lost else "SIMULATE RADIO LOSS",
                      "#ffd7d4" if app.radio_lost else TXT)
        self.set_text(self.buttons["pause"]["t"], "RESUME" if app.paused else "PAUSE", GOLD if app.paused else TXT)
        self.set_text(self.buttons["view"]["t"], "VIEW: " + app.view_name())
        pid_on = app.sim.controller.heading_pid_enabled
        b = self.buttons["pid"]
        self.set_image(b["pill"], "pill_on" if pid_on else "pill_off")
        self.set_text(b["pt"], "ON" if pid_on else "OFF")

    def refresh_telemetry(self, app: "TwinApp") -> None:
        tel = app.tel
        if tel is None:
            return
        V = self.t_vals
        st = tel.state
        st_col = {"ACTIVE": GREEN, "STAND_UP": GOLD, "SIT_DOWN": GOLD, "LOWBATT": RED}.get(st, TXT_DIM)
        if app.sim.controller.blocked:
            st = "POWER-UP"
            st_col = GOLD
        self.set_text(V["STATE"], st, st_col)
        mode = ("AUTO " + tel.auto_state) if tel.mode == "AUTO" else "MANUAL"
        self.set_text(V["MODE"], mode, GOLD if tel.mode == "AUTO" else TXT)
        self.set_text(V["YAW"], f"{tel.yaw_est:+7.1f} deg")
        self.set_text(V["TARGET"], f"{tel.target:+7.1f} deg", SKY)
        err = tel.target - tel.yaw_est
        self.set_text(V["ERROR"], f"{err:+7.1f} deg", RED if abs(err) > 10 else (GOLD if abs(err) > 3 else TXT))
        self.set_text(V["HDG PID"], "ON" if tel.pid_enabled else "OFF (drift!)", GREEN if tel.pid_enabled else RED)
        self.set_text(V["BATTERY"], f"{tel.vbat:5.2f} V {100 * tel.soc:3.0f}%",
                      RED if tel.vbat < app.cfg.power.cutoff_v_per_cell * app.cfg.power.cells + 0.3 else TXT)
        self.set_text(V["SERVO I"], f"{tel.servo_current_a:5.1f} A", RED if tel.buck_limited else TXT)
        self.set_text(V["SPEED"], f"{1000 * tel.speed:5.0f} mm/s")
        self.set_text(V["BATT I"], f"{tel.battery_current_a:5.1f} A")
        self.set_text(V["PATH"], f"{tel.path_len:6.2f} m")
        self.set_text(V["MANOEUV."], f"{tel.manoeuvres:d}  (IR)")
        self.set_text(self.t_clock, f"t {tel.t - app.t_sim0:6.1f} s  {app.rtf:4.2f}x RT")
        self.set_image(self.i_irL, "irL_hit" if tel.irL else "irL_clear")
        self.set_image(self.i_irR, "irR_hit" if tel.irR else "irR_clear")
        dl = f"{tel.irL_dist_mm:3.0f}" if tel.irL_raw else "---"
        dr = f"{tel.irR_dist_mm:3.0f}" if tel.irR_raw else "---"
        self.set_text(self.t_irL, f"L {dl}", RED if tel.irL else TXT_DIM)
        self.set_text(self.t_irR, f"R {dr}", RED if tel.irR else TXT_DIM)


# ==========================================================================
# The application
# ==========================================================================
class TwinApp:
    VIEWS = ["TRACK", "CHASE", "CLOSE-UP", "TOP", "ARENA"]

    def __init__(self, args):
        import tkinter as tk
        from .config import RobotConfig
        from .simulation import HexapodSim

        self.args = args
        self.t_start = time.perf_counter()
        cfg_path = None
        if args.config:
            cfg_path = Path(args.config)
            if not cfg_path.exists() and (TWIN_DIR / args.config).exists():
                cfg_path = TWIN_DIR / args.config
        self.cfg = RobotConfig.load(cfg_path)
        self.sim = HexapodSim(self.cfg, args.scenario, seed=args.seed)
        self.dt = self.cfg.control_dt
        self.rate = max(0.05, float(args.rate))
        self.tel = self.sim.last_tel
        self.t_sim0 = self.sim.t
        self.feedback = RemoteFeedback(sound=args.beep)
        self.radio_lost = False
        self.paused = False
        self.view = 0
        self.push_sign = 1
        self.push_flash_until = 0.0
        self.hud_msg: Tuple[str, float] = ("", 0.0)
        self.hist = collections.deque(maxlen=int(22 / self.dt))
        self.trail: List[Tuple[float, float, float]] = []
        self.n_steps = 0
        self.n_sync = 0
        self.errors = 0
        self.rtf = 1.0
        self._rtf_win = collections.deque(maxlen=120)
        self._closing = False
        self._afters: Dict[str, Optional[str]] = {}
        self._last_ui = time.perf_counter()
        self._last_hud = 0.0
        self._events_seen = 0
        self._chase_az = None
        self.active_wall: Optional[float] = None
        self.smoke_info: Dict = {"captures": []}
        self.frame_gaps: List[float] = []
        self._last_sync_wall = None
        self.ir_moment_done = False
        self._save_threads: List[threading.Thread] = []
        self.timer = TimerResolution()
        self.timer.begin()

        # offscreen renderer for screenshots: created before the viewer (main-thread GL)
        self.renderer = None
        if args.screenshot:
            import mujoco
            try:
                self.renderer = mujoco.Renderer(self.sim.model, 1080, 1920)
            except Exception as ex:                                # pragma: no cover
                print(f"[sim_app] offscreen renderer unavailable: {ex}", file=sys.stderr)

        # ---- Tk remote window ----
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("Virtual Remote & Telemetry - Hexapod Digital Twin (simulation)")
        self.root.configure(bg=BG_TOP)
        self.root.resizable(False, False)
        self.dpi = system_dpi()
        wl, wt, wr, wb = work_area()
        self.work = (wl, wt, wr, wb)
        avail_h = (wb - wt) - caption_height(self.dpi) - 2
        self.scale = max(0.6, min(self.dpi / 96.0, avail_h / RemoteUI.H))
        self.ui = RemoteUI(self.root, self.scale, self)
        self.ui.pot1 = float(args.pot1)
        self.ui.pot2 = 128.0
        self.ui.sw_auto = (args.mode == "auto")
        self.ui._sw_anim["mode"] = 1.0 if self.ui.sw_auto else 0.0
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.report_callback_exception = self._tk_exception
        rw, rh = self.ui.P(RemoteUI.W), self.ui.P(RemoteUI.H)
        self.root.geometry(f"{rw}x{rh}+{wr - rw - 16}+{wt}")

        # ---- MuJoCo viewer ----
        self.viewer = None
        self.viewer_hwnd = None
        self._launch_viewer()
        self.root.deiconify()
        self.root.update_idletasks()
        self.root.update()
        self._place_windows()
        self.boot_wall = time.perf_counter()
        self.arm_at = self.boot_wall + args.arm_delay if args.arm_delay >= 0 else None
        self._reanchor()
        try:
            self.root.focus_force()
        except Exception:
            pass

    # ------------------------------------------------------------------ setup
    def _launch_viewer(self):
        import mujoco
        import mujoco.viewer
        self.viewer = mujoco.viewer.launch_passive(self.sim.model, self.sim.data,
                                                   show_left_ui=self.args.viewer_ui,
                                                   show_right_ui=self.args.viewer_ui)
        with self.viewer.lock():
            self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        self._apply_view(initial=True)
        for _ in range(40):
            self.viewer_hwnd = find_viewer_hwnd()
            if self.viewer_hwnd:
                break
            time.sleep(0.025)
        self._sync_viewer()

    def _place_windows(self):
        """Viewer on the left, remote flush right, both full work-area height."""
        if not IS_WIN:
            return
        wl, wt, wr, wb = self.work
        try:
            rh = int(self.root.wm_frame(), 16)
        except Exception:
            rh = None
        if rh:
            fx0, fy0, fx1, fy1 = visible_frame(rh)
            vw = fx1 - fx0
            place_window_visible(rh, wr - vw, wt)
            self.root.update()
            fx0, fy0, fx1, fy1 = visible_frame(rh)
            remote_left = fx0
        else:
            remote_left = wr - self.ui.P(RemoteUI.W)
        if self.viewer_hwnd:
            place_window_visible(self.viewer_hwnd, wl, wt, max(400, remote_left - wl), wb - wt)

    # ---------------------------------------------------------------- views
    def view_name(self) -> str:
        return self.VIEWS[self.view]

    def _apply_view(self, initial=False):
        import mujoco
        v = self.viewer
        if v is None:
            return
        name = self.VIEWS[self.view]
        m = self.sim.model
        hdg = self.tel.heading_world if self.tel is not None else math.degrees(self.sim.info.spawn_yaw)
        with v.lock():
            cam = v.cam
            if name == "ARENA" and "overview" in self.sim.info.camera_names:
                cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                cam.fixedcamid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
                return
            cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            cam.trackbodyid = self.sim.info.torso_body_id
            if name == "TRACK":
                cam.distance, cam.azimuth, cam.elevation = 1.45, hdg + 38.0, -27.0
            elif name == "CHASE":
                cam.distance, cam.azimuth, cam.elevation = 1.25, hdg, -22.0
                self._chase_az = hdg
            elif name == "CLOSE-UP":
                cam.distance, cam.azimuth, cam.elevation = 0.78, hdg + 150.0, -18.0
            elif name == "TOP":
                cam.distance, cam.azimuth, cam.elevation = 2.6, 90.0, -89.0

    def _chase_update(self):
        if self.VIEWS[self.view] != "CHASE" or self.tel is None or self.viewer is None:
            return
        h = self.tel.heading_world
        if self._chase_az is None:
            self._chase_az = h
        d = (h - self._chase_az + 180) % 360 - 180
        self._chase_az += 0.06 * d
        with self.viewer.lock():
            self.viewer.cam.azimuth = self._chase_az

    # --------------------------------------------------------------- inputs
    def millis(self) -> int:
        return int((time.perf_counter() - self.t_start) * 1000)

    def command(self):
        from .controller import Command
        i = self.ui.inputs()
        return Command(lx=i["lx"], ly=i["ly"], rx=i["rx"], ry=i["ry"], pot1=i["pot1"], pot2=i["pot2"],
                       auto=i["auto"], armed=i["armed"], link=not self.radio_lost)

    def toggle_mode(self):
        self.ui.sw_auto = not self.ui.sw_auto

    def toggle_arm(self):
        self.ui.sw_armed = not self.ui.sw_armed
        self.arm_at = None                     # the user took over

    def set_armed(self, on: bool):
        self.ui.sw_armed = bool(on)

    def button(self, name: str):
        if name == "pid":
            on = not self.sim.controller.heading_pid_enabled
            self.sim.set_pid_enabled(on)
            self.flash("HEADING PID " + ("ON - heading hold" if on else "OFF - watch the drift"))
        elif name == "push":
            self.push_robot()
        elif name == "reset":
            self.reset_robot()
        elif name == "radio":
            self.radio_lost = not self.radio_lost
            self.flash("RADIO LOST: stop 0.5 s, sit 5 s" if self.radio_lost else "RADIO LINK RESTORED")
        elif name == "pause":
            self.paused = not self.paused
            self._reanchor()
            self._rtf_win.clear()
        elif name == "view":
            self.view = (self.view + 1) % len(self.VIEWS)
            if self.VIEWS[self.view] == "ARENA" and "overview" not in self.sim.info.camera_names:
                self.view = (self.view + 1) % len(self.VIEWS)
            self._apply_view()

    def flash(self, msg: str, secs: float = 2.5):
        self.hud_msg = (msg, time.perf_counter() + secs)

    def push_robot(self):
        """Side kick + yaw torque on the torso (world frame, relative to heading)."""
        h = math.radians(self.tel.heading_world if self.tel else 0.0)
        sgn = self.push_sign
        self.push_sign = -sgn
        f = 22.0 * sgn * np.array([-math.sin(h), math.cos(h), 0.0])
        self.sim.push(tuple(f), (0.0, 0.0, 3.0 * sgn), 0.25)
        self.push_flash_until = time.perf_counter() + 0.6
        self.flash(f"PUSH {'LEFT' if sgn > 0 else 'RIGHT'}: 22 N side kick + 3 N.m yaw", 2.0)

    def reset_robot(self):
        """Power-cycle the twin: belly down, IMU re-calibration, then auto-ARM again."""
        self.sim.reset()
        self.tel = self.sim.last_tel
        self.t_sim0 = self.sim.t
        self.trail.clear()
        self.hist.clear()
        self.ui.clear_plots()
        self.ui.sw_armed = False
        self.radio_lost = False
        self._events_seen = len(self.sim.controller.events)
        self.boot_wall = time.perf_counter()
        self.arm_at = self.boot_wall + max(0.0, self.args.arm_delay) if self.args.arm_delay >= 0 else None
        self.active_wall = None
        self._reanchor()
        self._rtf_win.clear()
        self.flash("RESET: power-cycled, IMU re-calibrated")

    # --------------------------------------------------------------- timing
    def _reanchor(self):
        self._wall_anchor = time.perf_counter()
        self._sim_anchor = self.sim.t

    def _after(self, name: str, ms: int, fn: Callable):
        if self._closing:
            return
        self._afters[name] = self.root.after(max(1, int(ms)), fn)

    def start(self):
        self._after("phys", 1, self._physics_tick)
        self._after("ui", 5, self._ui_tick)
        self._after("plot", 200, self._plot_tick)
        if self.args.smoke:
            self._after("smoke_end", int(self.args.smoke * 1000), self._smoke_end)
            wd = threading.Timer(self.args.smoke + 45.0, self._watchdog)
            wd.daemon = True
            wd.start()
            self._watchdog_timer = wd

    def _watchdog(self):
        print("[sim_app] smoke watchdog fired - forcing exit", file=sys.stderr)
        os._exit(3)

    # ------------------------------------------------------------ physics
    def _physics_tick(self):
        self._afters["phys"] = None
        if self._closing:
            return
        try:
            if self.viewer is not None and not self.viewer.is_running():
                self.close()
                return
            now = time.perf_counter()
            if self.arm_at is not None and now >= self.arm_at:
                self.arm_at = None
                self.set_armed(True)
            stepped = 0
            if not self.paused:
                target = self._sim_anchor + (now - self._wall_anchor) * self.rate
                while self.sim.t < target - 1e-9 and stepped < 6:
                    self._do_step()
                    stepped += 1
                if self.sim.t < target - 0.15:              # fell behind (window drag etc.): drop time
                    self._reanchor()
            else:
                self._reanchor()
            self._smoke_script()
            if stepped or self.paused:
                self._chase_update()
                self._sync_viewer()
            # Tk after() is only precise for <= 5 ms on Windows (longer waits land on
            # the 15.6 ms system tick), so hop in <= 4 ms steps until the next
            # control period is due: steps then start within ~1 ms of schedule.
            nxt = self._wall_anchor + (self.sim.t + self.dt - self._sim_anchor) / self.rate
            delay = (nxt - time.perf_counter()) * 1000 if not self.paused else 15
            self._after("phys", int(max(1, min(4, delay))) if not self.paused else 15, self._physics_tick)
        except Exception:
            self._report_error()
            self._after("phys", 20, self._physics_tick)

    def _do_step(self):
        cmd = self.command()
        tel = self.sim.step(cmd)
        self.tel = tel
        self.n_steps += 1
        now_ms = self.millis()
        low = tel.state == "LOWBATT" or bool(self.sim.controller.low_batt)
        self.feedback.update(now_ms, cmd.auto, cmd.armed, cmd.link, low)
        self.hist.append((tel.t, tel.yaw_est, tel.target, tel.servo_current_a, tel.battery_current_a))
        if tel.state == "ACTIVE" and self.active_wall is None:
            self.active_wall = time.perf_counter()
        zt = max(0.003, tel.z - tel.body_height_cmd / 1000.0 + 0.003) if self.args.scenario == "terrain" else 0.003
        p = (tel.x, tel.y, zt)
        if not self.trail or (p[0] - self.trail[-1][0]) ** 2 + (p[1] - self.trail[-1][1]) ** 2 > 0.012 ** 2:
            if tel.state != "OFF":
                self.trail.append(p)
                if len(self.trail) > 1500:
                    del self.trail[:100]
        w = time.perf_counter()
        self._rtf_win.append((w, tel.t))
        if len(self._rtf_win) > 10:
            (w0, s0), (w1, s1) = self._rtf_win[0], self._rtf_win[-1]
            if w1 > w0:
                self.rtf = (s1 - s0) / (w1 - w0)
        if self.args.smoke and self.args.screenshot and not self.ir_moment_done and self.args.mode == "auto" \
                and (tel.irL or tel.irR) and tel.state == "ACTIVE":
            self.ir_moment_done = True
            self._after("ir_cap", 450, lambda: self.capture("ir"))

    def _sync_viewer(self):
        v = self.viewer
        if v is None:
            return
        scn = v.user_scn
        if scn is not None:
            with v.lock():
                scn.ngeom = 0
                add_overlay_geoms(scn, self.sim, self.tel, self.trail, line_px=max(2.0, 2.4 * self.dpi / 96))
        now = time.perf_counter()
        if now - self._last_hud > 0.1:
            self._last_hud = now
            try:
                v.set_texts(self.hud_texts())
            except Exception:
                pass
        t_before = self.sim.data.time
        v.sync()
        self.n_sync += 1
        if self._last_sync_wall is not None:
            self.frame_gaps.append(now - self._last_sync_wall)
            if len(self.frame_gaps) > 3000:
                del self.frame_gaps[:1000]
        self._last_sync_wall = now
        if self.sim.data.time + 1e-9 < t_before:          # viewer's own reset (Backspace) wiped mjData
            self.reset_robot()

    # ------------------------------------------------------------------ HUD
    def status_message(self) -> str:
        now = time.perf_counter()
        tel = self.tel
        if self.paused:
            return "PAUSED"
        if self.radio_lost:
            lost = "stop & stand" if tel.state == "ACTIVE" else "sit down"
            return f"RADIO LOST: failsafe {lost}"
        if self.hud_msg[1] > now:
            return self.hud_msg[0]
        ctl = self.sim.controller
        if ctl.blocked:
            n = int(ctl.servo_enable.sum())
            return f"ARMED: staggered servo power-up {n}/{ctl.servo_enable.size}"
        if tel.state == "OFF" and not self.ui.sw_armed:
            if self.arm_at is not None:
                return f"BOOT: IMU calibrated - auto-ARM in {max(0.0, self.arm_at - now):.1f} s"
            return "DISARMED - flip ARM (or press Enter)"
        if tel.state == "STAND_UP":
            return "STANDING UP"
        if tel.state == "SIT_DOWN":
            return "SITTING DOWN"
        if tel.state == "LOWBATT":
            return "LOW BATTERY LOCK"
        return ""

    def hud_lines(self) -> Tuple[List[str], List[str]]:
        tel = self.tel
        ctl = self.sim.controller
        mode = ("AUTO  (" + tel.auto_state + ")") if tel.mode == "AUTO" else "MANUAL"
        st = "POWER-UP" if ctl.blocked else tel.state

        def ir(flag, raw, dist):
            if flag:
                return f"OBSTACLE {dist:.0f} mm"
            if raw:
                return f"({dist:.0f} mm)"
            return "clear"
        labels = ["MODE", "STATE", "YAW / TARGET", "HEADING PID", "BATTERY", "CURRENT", "IR  L / R", "RADIO"]
        values = [mode, st, f"{tel.yaw_est:+.1f} / {tel.target:+.1f} deg",
                  "ON" if tel.pid_enabled else "OFF",
                  f"{tel.vbat:.2f} V  ({100 * tel.soc:.0f} %)",
                  f"{tel.servo_current_a:.1f} A servo  |  {tel.battery_current_a:.1f} A batt",
                  f"{ir(tel.irL, tel.irL_raw, tel.irL_dist_mm)} / {ir(tel.irR, tel.irR_raw, tel.irR_dist_mm)}",
                  "LINK OK" if tel.link else "NO LINK (failsafe)"]
        return labels, values

    def hud_events(self) -> List[str]:
        ev = self.sim.controller.events[self._events_seen:][-4:]
        return [f"{t - self.t_sim0:6.1f} s  {msg}" for t, msg in ev]

    def hud_texts(self):
        import mujoco
        F, G = mujoco.mjtFont, mujoco.mjtGridPos
        labels, values = self.hud_lines()
        # Blocks are kept narrow (two short lines rather than one long one): MuJoCo sizes its
        # font from the monitor's pixel density, so on a small viewer (projector, 1366 px
        # screens) long lines in opposite corners would run into each other.
        out = [(F.mjFONT_NORMAL, G.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values)),
               (F.mjFONT_NORMAL, G.mjGRID_TOPRIGHT, "DIGITAL TWIN | SIMULATION\n"
                f"t {self.tel.t - self.t_sim0:6.1f} s  ({self.rtf:.2f}x real time)", "")]
        ev = self.hud_events()
        if ev:
            out.append((F.mjFONT_NORMAL, G.mjGRID_BOTTOMRIGHT, "firmware events\n" + "\n".join(ev), ""))
        msg = self.status_message()
        if msg:          # big banner bottom-left (the top corners hold the telemetry blocks)
            out.append((F.mjFONT_BIG, G.mjGRID_BOTTOMLEFT, msg, ""))
        else:
            out.append((F.mjFONT_NORMAL, G.mjGRID_BOTTOMLEFT,
                        "Mouse: L-drag orbit | R-drag pan\nwheel zoom | Ctrl+R-drag push", ""))
        return out

    # ------------------------------------------------------------------ UI
    def _ui_tick(self):
        self._afters["ui"] = None
        if self._closing:
            return
        try:
            now = time.perf_counter()
            dt = min(0.1, now - self._last_ui)
            self._last_ui = now
            self.ui.animate(dt)
            if self.paused or self.feedback.last_ack_ms is None:
                # remote still runs its loop when the twin is paused
                self.feedback.update(self.millis(), self.ui.sw_auto, self.ui.sw_armed, not self.radio_lost, False)
            self.ui.refresh(self)
            if int(now * 10) != int((now - dt) * 10):
                self.ui.refresh_telemetry(self)
        except Exception:
            self._report_error()
        self._after("ui", 33, self._ui_tick)

    def _plot_tick(self):
        self._afters["plot"] = None
        if self._closing:
            return
        try:
            if not self.paused:
                self.ui.update_plots(list(self.hist))
        except Exception:
            self._report_error()
        self._after("plot", 250, self._plot_tick)

    # ---------------------------------------------------------------- smoke
    def _smoke_script(self):
        if not self.args.smoke:
            return
        script = self.args.smoke_script or ("drive" if self.args.mode == "manual" else "none")
        if script == "none":
            return
        ui = self.ui
        if script == "drive":
            if self.active_wall is None:
                return
            t = time.perf_counter() - self.active_wall
            done = self.smoke_info.setdefault("done", set())

            def once(tag, at, fn):
                if t >= at and tag not in done:
                    done.add(tag)
                    fn()
            if t < 1.0:
                ui.press_keys(set())
            elif t < 6.5:
                ui.press_keys({"w"})                          # forward
            elif t < 7.0:
                ui.press_keys(set())
            elif t < 10.0:
                ui.press_keys({"q"})                          # turn left on the spot (~55 deg)
            elif t < 10.5:
                ui.press_keys(set())
            elif t < 15.5:
                ui.press_keys({"w"})                          # forward again (push at 12 s)
            else:
                ui.press_keys({"w", "q"})                     # arc left until the end
            once("push", 12.0, lambda: self.button("push"))
            once("radio_on", 13.5, lambda: self.button("radio"))
            once("radio_off", 14.5, lambda: self.button("radio"))
            once("pid_off", 16.5, lambda: self.button("pid"))
            once("pid_on", 17.5, lambda: self.button("pid"))
        elif script == "buttons":
            t = time.perf_counter() - self.t_start
            done = self.smoke_info.setdefault("done", set())
            plan = [(5.0, "view"), (5.6, "view"), (6.2, "view"), (6.8, "view"), (7.4, "view"),
                    (8.0, "pause"), (9.0, "pause"), (9.5, "disarm"), (12.5, "arm"), (17.0, "reset"),
                    (17.5, "mode")]
            for at, what in plan:
                tag = f"{what}@{at}"
                if t >= at and tag not in done:
                    done.add(tag)
                    if what in ("disarm", "arm"):
                        self.set_armed(what == "arm")
                    elif what == "mode":
                        self.toggle_mode()
                    else:
                        self.button(what)

    def _smoke_end(self):
        if self._closing:
            return
        if self.args.screenshot:
            self.capture("final", then=self._finish_smoke)
        else:
            self._finish_smoke()

    def _finish_smoke(self):
        for th in self._save_threads:
            th.join(timeout=15.0)
        gaps = np.array(self.frame_gaps[50:] or [0.0])
        tel = self.tel
        info = {
            "mode": self.args.mode, "scenario": self.args.scenario, "smoke_s": self.args.smoke,
            "wall_s": round(time.perf_counter() - self.t_start, 2),
            "sim_s": round(self.sim.t - self.t_sim0, 2), "steps": self.n_steps, "viewer_syncs": self.n_sync,
            "sync_rate_hz": round(1.0 / max(1e-6, float(np.mean(gaps))), 1) if gaps.size else 0.0,
            "sync_gap_p95_ms": round(float(np.percentile(gaps, 95)) * 1000, 1),
            "sync_gap_max_ms": round(float(gaps.max()) * 1000, 1),
            "rtf_recent": round(self.rtf, 3), "final_state": tel.state, "final_mode": tel.mode,
            "path_m": round(tel.path_len, 3), "manoeuvres": tel.manoeuvres,
            "events": [f"{t - self.t_sim0:.2f} {m}" for t, m in self.sim.controller.events],
            "plot_blit_ms": round(self.ui.plot_ms, 1), "errors": self.errors,
            "captures": self.smoke_info.get("captures", []),
        }
        self.smoke_info["summary"] = info
        print("[sim_app] smoke summary " + json.dumps(info))
        if self.args.screenshot:
            try:
                out = Path(self.args.screenshot) / f"sim_app_{self.args.mode}_smoke.json"
                out.write_text(json.dumps(info, indent=2), encoding="utf-8")
            except Exception:
                pass
        self.close()

    # ------------------------------------------------------------ captures
    def capture(self, tag: str, then: Optional[Callable] = None):
        """Offscreen render + PIL.ImageGrab of both windows (made top-most for
        the grab), then a composite. Physics keeps running meanwhile."""
        out = Path(self.args.screenshot)
        out.mkdir(parents=True, exist_ok=True)
        base = f"sim_app_{self.args.mode}" + ("" if tag == "final" else f"_{tag}")
        caps = self.smoke_info["captures"]
        try:
            view = self.render_view()                      # GL context lives on this (main) thread
        except Exception:
            self._report_error()
            view = None
        try:
            self.root.attributes("-topmost", True)
            set_topmost(self.viewer_hwnd, True)
            self.root.lift()
        except Exception:
            pass

        def grab():
            from PIL import ImageGrab
            remote = viewer_img = None
            try:
                self.ui.refresh(self)
                self.ui.refresh_telemetry(self)
                self.root.update_idletasks()
                x0, y0 = self.root.winfo_rootx(), self.root.winfo_rooty()
                remote = ImageGrab.grab(bbox=(x0, y0, x0 + self.root.winfo_width(), y0 + self.root.winfo_height()),
                                        all_screens=True)
                if self.viewer_hwnd:
                    viewer_img = ImageGrab.grab(bbox=client_box(self.viewer_hwnd), all_screens=True)
            except Exception:
                self._report_error()
            finally:
                try:
                    self.root.attributes("-topmost", False)
                    set_topmost(self.viewer_hwnd, False)
                except Exception:
                    pass

            def save_all():             # PNG encoding off the Tk thread (keeps physics smooth)
                try:
                    vimg = viewer_img
                    if view is not None:
                        view.save(out / f"{base}_view.png")
                        caps.append(f"{base}_view.png")
                    if remote is not None:
                        remote.save(out / f"{base}_remote.png")
                        caps.append(f"{base}_remote.png")
                    if vimg is not None:
                        if np.asarray(vimg.convert("L")).mean() > 6:      # not a black GL grab
                            vimg.save(out / f"{base}_viewer.png")
                            caps.append(f"{base}_viewer.png")
                        else:
                            vimg = None
                    left = vimg if vimg is not None else view
                    if left is not None and remote is not None:
                        comp = compose_side_by_side(left, remote)
                        comp.save(out / f"{base}_composite.png")
                        caps.append(f"{base}_composite.png")
                        # headline composite: auto mode at the first IR avoidance (else the final frame)
                        if self.args.mode == "auto":
                            if tag == "ir" or not self.smoke_info.get("ir_composite"):
                                comp.save(out / "sim_app_composite.png")
                                self.smoke_info["ir_composite"] = (tag == "ir")
                        else:
                            comp.save(out / f"sim_app_composite_{self.args.mode}.png")
                except Exception:
                    self.errors += 1
                    traceback.print_exc()
            th = threading.Thread(target=save_all, name=f"save_{tag}", daemon=True)
            th.start()
            self._save_threads.append(th)
            if then is not None:
                then()
        self._after("grab_" + tag, 350, grab)

    def render_view(self, width: int = 1920, height: int = 1080):
        """Offscreen render from the viewer's current camera with the same
        overlay geoms, plus a PIL-drawn HUD. Returns a PIL image."""
        import mujoco
        from PIL import Image
        from .simulation import default_scene_option
        if self.renderer is None:
            return None
        cam = mujoco.MjvCamera()
        with self.viewer.lock():
            vc = self.viewer.cam
            cam.type, cam.trackbodyid, cam.fixedcamid = vc.type, vc.trackbodyid, vc.fixedcamid
            cam.distance, cam.azimuth, cam.elevation = vc.distance, vc.azimuth, vc.elevation
            cam.lookat[:] = vc.lookat
        r = self.renderer
        r.update_scene(self.sim.data, camera=cam, scene_option=default_scene_option())
        add_overlay_geoms(r.scene, self.sim, self.tel, self.trail, line_px=4.0)
        img = Image.fromarray(r.render())
        draw_hud_pil(img, self)
        return img

    # ---------------------------------------------------------------- misc
    def _report_error(self):
        self.errors += 1
        if self.errors <= 5:
            traceback.print_exc()
        if self.errors > 50:
            print("[sim_app] too many errors - closing", file=sys.stderr)
            self.close()

    def _tk_exception(self, exc, val, tb):
        if issubclass(exc, KeyboardInterrupt):
            self.close()
            return
        self.errors += 1
        traceback.print_exception(exc, val, tb)

    def close(self):
        if self._closing:
            return
        self._closing = True
        for k, a in list(self._afters.items()):
            if a:
                try:
                    self.root.after_cancel(a)
                except Exception:
                    pass
        if self.renderer is not None:           # free the offscreen GL context before GLFW terminates
            try:
                self.renderer.close()
            except Exception:
                pass
            self.renderer = None
        try:
            if self.viewer is not None:
                self.viewer.close()
        except Exception:
            pass
        for th in threading.enumerate():                       # wait for the viewer thread to finish
            if th is not threading.current_thread() and "launch_internal" in repr(getattr(th, "_target", "")):
                th.join(timeout=3.0)
        try:
            self.root.destroy()
        except Exception:
            pass
        self.timer.end()
        wd = getattr(self, "_watchdog_timer", None)
        if wd is not None:
            wd.cancel()

    def run(self) -> int:
        self.start()
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.close()
        return 0 if self.errors == 0 else 1


# ==========================================================================
# Image helpers for screenshots
# ==========================================================================
def _font(size: int, bold: bool = False, mono: bool = False):
    from PIL import ImageFont
    fdir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    names = (["consolab.ttf", "consola.ttf"] if bold else ["consola.ttf"]) if mono else \
        (["seguisb.ttf", "bahnschrift.ttf", "segoeuib.ttf"] if bold else ["bahnschrift.ttf", "segoeui.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(str(fdir / n), size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_hud_pil(img, app: TwinApp) -> None:
    """HUD for offscreen renders, matching the viewer overlay content."""
    from PIL import ImageDraw
    W, H = img.size
    k = H / 1080
    ov = img.convert("RGBA")
    layer = ov.copy()
    layer.putalpha(0)
    d = ImageDraw.Draw(layer)
    fl, fv, ft = _font(int(21 * k)), _font(int(21 * k), mono=True), _font(int(30 * k), bold=True)
    labels, values = app.hud_lines()
    lh = int(30 * k)
    x0, y0 = int(18 * k), int(18 * k)
    wl = max(d.textlength(s, font=fl) for s in labels)
    wv = max(d.textlength(s, font=fv) for s in values)
    bw = int(wl + wv + 56 * k)
    bh = int(lh * len(labels) + 22 * k)
    d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=int(12 * k), fill=(11, 16, 22, 200),
                        outline=(212, 166, 74, 200), width=max(1, int(1.5 * k)))
    for i, (a, b) in enumerate(zip(labels, values)):
        y = y0 + int(12 * k) + i * lh
        d.text((x0 + int(16 * k), y), a, font=fl, fill=(147, 160, 174, 255))
        col = (233, 238, 243, 255)
        if "OBSTACLE" in b or b.startswith("OFF") or "NO LINK" in b:
            col = (255, 90, 80, 255)
        elif a == "MODE" and b.startswith("AUTO"):
            col = (212, 166, 74, 255)
        d.text((x0 + int(wl + 36 * k), y), b, font=fv, fill=col)
    # badge
    badge = "DIGITAL TWIN  -  SIMULATION"
    tb = f"t = {app.tel.t - app.t_sim0:.1f} s"
    fb = _font(int(22 * k), bold=True)
    w1 = d.textlength(badge, font=fb)
    w2 = d.textlength(tb, font=fv)
    bx1 = W - int(18 * k)
    bx0 = bx1 - int(w1 + w2 + 64 * k)
    d.rounded_rectangle([bx0, y0, bx1, y0 + int(44 * k)], radius=int(22 * k), fill=(11, 16, 22, 210),
                        outline=(212, 166, 74, 230), width=max(1, int(1.5 * k)))
    yc = y0 + int(22 * k)
    d.ellipse([bx0 + int(16 * k), yc - int(6 * k), bx0 + int(28 * k), yc + int(6 * k)], fill=(61, 220, 132, 255))
    d.text((bx0 + int(38 * k), yc), badge, font=fb, fill=(233, 238, 243, 255), anchor="lm")
    d.text((bx1 - int(16 * k), yc), tb, font=fv, fill=(147, 160, 174, 255), anchor="rm")
    # status message (bottom centre, above the legend)
    msg = app.status_message()
    if msg:
        wm = d.textlength(msg, font=ft)
        mx0 = (W - wm) / 2 - 24 * k
        my1 = H - int(84 * k)
        d.rounded_rectangle([mx0, my1 - int(54 * k), mx0 + wm + 48 * k, my1], radius=int(14 * k),
                            fill=(11, 16, 22, 215), outline=(212, 166, 74, 230), width=max(1, int(1.5 * k)))
        d.text((mx0 + 24 * k, my1 - int(27 * k)), msg, font=ft, fill=(212, 166, 74, 255), anchor="lm")
    # events
    ev = app.hud_events()
    if ev:
        fe = _font(int(19 * k), mono=True)
        lines = ["firmware events"] + ev
        we = max(d.textlength(s, font=fe) for s in lines)
        eh = int(27 * k) * len(lines) + int(18 * k)
        ex1, ey1 = W - int(18 * k), H - int(18 * k)
        d.rounded_rectangle([ex1 - we - 32 * k, ey1 - eh, ex1, ey1], radius=int(12 * k), fill=(11, 16, 22, 200))
        for i, s in enumerate(lines):
            d.text((ex1 - we - 16 * k, ey1 - eh + int(9 * k) + i * int(27 * k)), s, font=fe,
                   fill=(212, 166, 74, 255) if i == 0 else (233, 238, 243, 255))
    # legend for the overlay
    fl2 = _font(int(19 * k))
    leg = [((212, 166, 74), "heading target"), ((240, 240, 240), "current heading"),
           ((40, 240, 90), "IR beam clear"), ((255, 50, 40), "IR beam hit"), ((212, 166, 74), "trail")]
    lx, ly = int(18 * k), H - int(18 * k) - int(32 * k)
    tw = sum(d.textlength(t, font=fl2) + 50 * k for _, t in leg) + 20 * k
    d.rounded_rectangle([lx, ly - 6 * k, lx + tw, ly + 30 * k], radius=int(10 * k), fill=(11, 16, 22, 190))
    x = lx + 14 * k
    for i, (c, t) in enumerate(leg):
        if i == 4:
            d.line([x, ly + 12 * k, x + 26 * k, ly + 12 * k], fill=c + (160,), width=max(1, int(3 * k)))
        else:
            d.line([x, ly + 12 * k, x + 26 * k, ly + 12 * k], fill=c + (255,), width=max(2, int(5 * k)))
        x += 32 * k
        d.text((x, ly), t, font=fl2, fill=(220, 226, 232, 255))
        x += d.textlength(t, font=fl2) + 18 * k
    ov.alpha_composite(layer)
    img.paste(ov.convert("RGB"))


def compose_side_by_side(left, right, bg=BG_BOT):
    """Viewer (left) + remote (right) at the same height on a dark canvas."""
    from PIL import Image
    H = max(left.height, right.height)
    if left.height != H:
        left = left.resize((int(left.width * H / left.height), H), Image.LANCZOS)
    out = Image.new("RGB", (left.width + right.width, H), bg)
    out.paste(left.convert("RGB"), (0, 0))
    out.paste(right.convert("RGB"), (left.width, 0))
    return out


# ==========================================================================
# CLI
# ==========================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m hexapod_twin.sim_app",
        description="Hexapod digital twin: MuJoCo viewer + Virtual Remote & Telemetry (simulation).")
    p.add_argument("--config", default=None, help="robot JSON (default: configs/hexapod_default.json)")
    p.add_argument("--scenario", default="arena", choices=["arena", "flat", "terrain"])
    p.add_argument("--mode", default="auto", choices=["auto", "manual"], help="initial MODE switch position")
    p.add_argument("--seed", type=int, default=0, help="scenario / sensor-noise seed")
    p.add_argument("--smoke", type=float, default=0.0, metavar="SECONDS",
                   help="run for SECONDS (wall clock), optionally save screenshots, then exit")
    p.add_argument("--screenshot", default=None, metavar="DIR", help="save screenshots into DIR (with --smoke)")
    p.add_argument("--smoke-script", default=None, choices=["none", "drive", "buttons"],
                   help="programmatic driving during --smoke (default: drive in manual, none in auto)")
    p.add_argument("--arm-delay", type=float, default=2.0,
                   help="auto-ARM this many seconds after start (negative = never)")
    p.add_argument("--pot1", type=float, default=255.0, help="initial SPEED pot (0..255)")
    p.add_argument("--rate", type=float, default=1.0, help="simulation speed vs real time (1.0 = real time)")
    p.add_argument("--beep", action="store_true", help="play the remote's buzzer through the PC speaker")
    p.add_argument("--viewer-ui", action="store_true", help="show MuJoCo's own side panels")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.screenshot and not args.smoke:
        print("[sim_app] note: --screenshot is used together with --smoke", file=sys.stderr)
    enable_dpi_awareness()
    try:
        app = TwinApp(args)
    except Exception as ex:
        traceback.print_exc()
        hint = ("Check the --config path / JSON." if isinstance(ex, (FileNotFoundError, ValueError, KeyError))
                else "If the 3-D window failed (OpenGL): run it on the laptop itself, not over Remote "
                     "Desktop, and keep the graphics driver up to date. Fallback: play "
                     "results\\twin_autonomous.mp4.")
        print(f"\n[sim_app] The digital twin could not start: {type(ex).__name__}: {ex}\n          {hint}",
              file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(2)      # a half-started viewer thread must never keep the process alive
    code = app.run()
    return code


if __name__ == "__main__":
    sys.exit(main())
