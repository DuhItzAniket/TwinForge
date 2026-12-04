"""Sensor Lab · TwinForge: drive the twin and watch the simulated Mk2 sensor suite live (pygame).

::

    python -m hexapod_twin.sensors.lab                      # Mk2 config, forest, manual
    python -m hexapod_twin.sensors.lab --world lab --mode auto
    python -m hexapod_twin.sensors.lab --config my_robot.json --world grassland
    python -m hexapod_twin.sensors.lab --world desert --smoke 20 --screenshot results/screens

Left: the 3D view (Filament PBR through ``hexapod_twin.render``, chase camera) with the
lidar points, IR-ring beams and sonar ray projected into the scene. Right: the
:class:`~hexapod_twin.sensors.ui.SensorDashboard` ground station.

Controls (same mapping as the app, see ``hexapod_twin.input``): left stick / WASD walk,
right stick X / Q E turn, A / Space ARM, X / M MODE, B / Backspace E-STOP, Y / C camera,
LB / P heading PID, RB / I sensor overlay, BACK / R reset, LS / H dashboard on/off,
RS / F12 screenshot, F5 CSV logging on/off (``paths.captures_dir()``), PgUp/PgDn dashboard
pages, Esc quit.

Everything shown is SIMULATED: the Mk2 payload (virtual prototype) with typical-datasheet
noise models, observational only (the firmware control loop is unchanged).

Performance (SPEC_FINAL 3, target >= 30 fps at 1920x1080 "high" in the outdoor worlds):
the main view and the sensor views share the decor shadow policy of the app (the terrain and
the grass / flower decor receive but do not cast sun shadows), the camera sensors render
without their own sun shadow pass (one 320x240 view, see ``SENSOR_VIEW_FLAGS``), physics
steps in a worker thread while Filament renders, and the dashboard redraws at 20 Hz.
Sharing one Filament context between the main view and the sensor cameras was evaluated
and rejected: Filament re-allocates its frame graph (~230 ms) whenever consecutive renders
on a context use different viewport sizes (1080p main view vs 320x240 sensors).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger("hexapod_twin.sensors.lab")

try:
    from .. import branding as _brand
    APP_NAME = _brand.APP_NAME
except Exception:  # pragma: no cover - branding.py is created by the brand-menu owner
    _brand = None
    APP_NAME = "TwinForge"

LAB_TITLE = f"Sensor Lab · {APP_NAME}"
HONESTY = "Mk2 payload (virtual prototype) · simulated sensors, typical-datasheet noise models"
DEFAULT_CONFIG = "hexapod_mk2_sensors.json"
SENSOR_VIEW_FLAGS = {"shadows": False}     # camera sensor views: no sun shadow pass (see _tune_vision_views)


def _dpi_aware() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


def default_config_path() -> Path:
    from .. import paths
    return paths.configs_dir() / DEFAULT_CONFIG


# =============================================================================== smoke script
class SmokeDriver:
    """Scripted virtual pad for --smoke runs (manual: stand, walk, turn; auto: MODE + ARM)."""

    def __init__(self, seconds: float, mode: str):
        from ..input import PadState
        self.PadState = PadState
        self.seconds = float(seconds)
        self.mode = mode
        self.t0 = None
        self.events: List[Tuple[float, str, object]] = []
        self.stick = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "lt": 0.0, "rt": 0.0}
        if mode == "auto":                   # the mapper already starts in AUTONOMOUS: just ARM
            self.events += [(0.5, "press", "A")]
        else:
            T = self.seconds
            self.events += [(0.3, "press", "A"), (5.0, "stick", {"ly": 0.85}),
                            (0.45 * T + 2.5, "stick", {"ly": 0.75, "rx": 0.45}),
                            (0.45 * T + 5.0, "stick", {"ly": 0.85, "rx": 0.0})]
        self.events.sort(key=lambda e: e[0])
        self.i = 0
        self.finished = False

    def t(self) -> float:
        return 0.0 if self.t0 is None else time.perf_counter() - self.t0

    def poll(self):
        if self.t0 is None:
            self.t0 = time.perf_counter()
        t = self.t()
        pressed = set()
        while self.i < len(self.events) and self.events[self.i][0] <= t:
            _, kind, arg = self.events[self.i]
            if kind == "press":
                pressed.add(arg)
            else:
                self.stick.update(arg)
            self.i += 1
        if t >= self.seconds:
            self.finished = True
        btns = {b: (b in pressed) for b in ("A", "B", "X", "Y", "LB", "RB", "BACK", "START", "GUIDE", "LS", "RS",
                                            "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT")}
        return self.PadState(connected=True, name="Virtual pad (smoke script)", backend="virtual",
                             lx=self.stick["lx"], ly=self.stick["ly"], rx=self.stick["rx"], ry=self.stick["ry"],
                             lt=self.stick["lt"], rt=self.stick["rt"], buttons=btns, pressed=pressed, kind="virtual")


# =============================================================================== the lab
class SensorLab:
    """The Sensor Lab window (see the module docstring)."""

    DASH_FRAC = 0.585         # share of the window width used by the dashboard
    DASH_HZ = 20.0            # dashboard redraw rate

    def __init__(self, screen, cfg_path: Path, world_id: str, mode: str = "manual", *,
                 quality: str = "high", preheat_min: float = 10.0, smoke: Optional[SmokeDriver] = None,
                 seed: int = 0):
        import pygame as pg
        from ..config import RobotConfig
        from ..input import GamepadManager, InputMapper
        from .ui import SensorDashboard
        from .vision import VisionContext
        self.pg = pg
        self.screen = screen
        self.cfg_path = Path(cfg_path)
        self.cfg = RobotConfig.load(str(cfg_path))
        self.world_id = world_id
        self.mode_auto = mode == "auto"
        self.quality = quality
        self.preheat_min = float(preheat_min)
        self.smoke = smoke
        self.seed = seed
        self.toasts: List[list] = []                   # [text, color, t_end]
        self.overlay = True
        self.show_dash = True
        self.thermal_view = False
        self._th_img = None
        self._th_t = -1.0
        self._th_rng = (0.0, 1.0)
        self.csv_on = False
        self.csv_t0 = None
        self.fps = 0.0
        self.stats = {"frames": 0, "render_ms": [], "dash_ms": [], "vision_ms": [], "physics_ms": []}
        self.gamepad = None
        if smoke is None:
            try:
                self.gamepad = GamepadManager(None)
            except Exception as e:
                log.warning("gamepad unavailable: %s", e)
        self.mapper = InputMapper(None, auto=self.mode_auto)
        from concurrent.futures import ThreadPoolExecutor
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lab-physics")             if os.environ.get("HEXAPOD_SIM_OVERLAP", "1") != "0" else None
        self._tuned_views: set = set()
        self._loading("Building world and sensors…")
        self._build_sim()
        self.vision = VisionContext()
        self.dash = SensorDashboard(self.sim.sensors)
        self._dash_surf = None
        self._dash_t = -1.0
        self._make_view()
        self.toast(HONESTY, (212, 166, 74), 7.0)
        if self.preheat_min > 0:
            self.toast(f"Thermal models preheated: {self.preheat_min:g} min of standing (model estimate)",
                       (150, 170, 190), 6.0)

    # ------------------------------------------------------------------ setup
    def _loading(self, msg: str) -> None:
        pg = self.pg
        from .ui import BG, GOLD, MUTED, text
        self.screen.fill(BG)
        W, H = self.screen.get_size()
        text(self.screen, LAB_TITLE.upper(), (W / 2, H / 2 - 30), 34, GOLD, "bold", anchor="center", tracking=0.15)
        text(self.screen, msg, (W / 2, H / 2 + 14), 16, MUTED, anchor="center")
        text(self.screen, HONESTY, (W / 2, H - 40), 13, MUTED, anchor="center")
        pg.display.flip()
        pg.event.pump()

    def _build_sim(self) -> None:
        from ..simulation import HexapodSim
        from .vision import preheat_thermal
        t0 = time.perf_counter()
        self.sim = HexapodSim(self.cfg, scenario=self.world_id, seed=self.seed)
        self.build_s = time.perf_counter() - t0
        if self.sim.sensors is None:
            raise SystemExit(f"{self.cfg_path} has no sensors (cfg.sensors is empty): nothing to show")
        self.spec = self.sim.world
        self.title = self.world_id.title()
        try:
            from .. import worlds
            if worlds.is_world(self.world_id):
                self.title = worlds.get(self.world_id).INFO.title
        except Exception:
            pass
        if self.preheat_min > 0:
            self.preheat = preheat_thermal(self.sim, self.preheat_min)
        self.acc = 0.0
        self.last_wall = time.perf_counter()

    def _layout(self) -> Tuple["object", "object"]:
        pg = self.pg
        W, H = self.screen.get_size()
        if not self.show_dash:
            return pg.Rect(0, 0, W, H), pg.Rect(W, 0, 0, H)
        dw = int(W * self.DASH_FRAC)
        return pg.Rect(0, 0, W - dw, H), pg.Rect(W - dw, 0, dw, H)

    def _make_view(self) -> None:
        from ..render import CameraRig, make_view
        vr, _ = self._layout()
        gh = getattr(self.spec, "ground_height", None) if self.spec is not None else None
        self.view = make_view(self.sim.model, vr.w, vr.h, quality=self.quality, warmup_data=self.sim.data)
        from ..app.simulator import apply_shadow_policy
        apply_shadow_policy(self.view, self.sim.model)
        import mujoco
        self.rd = mujoco.MjData(self.sim.model)          # render copy: physics steps in a worker meanwhile
        self.rig = CameraRig(self.sim.model, mode="chase", ground_height=gh)
        self.rig.DEFAULTS = dict(self.rig.DEFAULTS)
        self.rig.DEFAULTS["chase"] = dict(distance=1.55, elevation=-21.0, height=0.04, ahead=0.18)

    def _resize(self) -> None:
        vr, _ = self._layout()
        self.view.resize(vr.w, vr.h)
        self._dash_surf = None

    def toast(self, msg: str, color=(232, 237, 242), seconds: float = 3.0) -> None:
        self.toasts = [t for t in self.toasts if t[0] != msg]
        self.toasts.append([msg, color, time.perf_counter() + seconds])

    # ------------------------------------------------------------------ actions
    def _reset(self) -> None:
        from .vision import preheat_thermal
        self.sim.reset()
        if self.preheat_min > 0:
            preheat_thermal(self.sim, self.preheat_min)
        self.mapper.reset(armed=False)
        self.dash.set_suite(self.sim.sensors)
        self.acc = 0.0
        self.toast("Robot reset to spawn", (150, 200, 240))

    def _toggle_csv(self) -> None:
        from .. import paths
        suite = self.sim.sensors
        if not self.csv_on:
            suite.clear_log()
            suite.logging = True
            self.csv_on = True
            self.csv_t0 = self.sim.t
            self.toast("CSV logging ON (F5 to stop and save)", (236, 96, 84))
        else:
            self.csv_on = False
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = paths.captures_dir() / f"sensor_lab_{self.world_id}_{stamp}.csv"
            try:
                n = suite.to_csv(path)
                self.toast(f"Saved {n} rows to {path.name}", (98, 202, 126), 5.0)
                self.last_csv = path
            except Exception as e:
                self.toast(f"CSV export failed: {e}", (236, 96, 84), 5.0)
        self.dash.logging_csv = self.csv_on

    def screenshot(self, path: Optional[Path] = None) -> Path:
        from .. import paths
        pg = self.pg
        if path is None:
            path = paths.captures_dir() / f"sensor_lab_{self.world_id}_{time.strftime('%Y%m%d_%H%M%S')}.png"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pg.image.save(self.screen, str(path))
        return path

    def _handle_actions(self, actions) -> None:
        from ..input import Action
        for a in actions:
            if a == Action.CYCLE_CAMERA:
                self.toast(f"Camera: {self.rig.cycle()}", (150, 200, 240), 1.5)
            elif a == Action.FPV:
                self.rig.set_mode("chase" if self.rig.mode == "fpv" else "fpv")
            elif a == Action.TOGGLE_PID:
                on = not self.sim.controller.heading_pid_enabled
                self.sim.set_pid_enabled(on)
                self.toast(f"Heading PID {'ON' if on else 'OFF'}", (242, 184, 64), 1.8)
            elif a == Action.TOGGLE_IR_OVERLAY:
                self.overlay = not self.overlay
                self.toast(f"Sensor overlay {'ON' if self.overlay else 'OFF'}", (150, 200, 240), 1.5)
            elif a == Action.RESET_ROBOT:
                self._reset()
            elif a == Action.SCREENSHOT:
                p = self.screenshot()
                self.toast(f"Screenshot saved: {p.name}", (98, 202, 126), 3.0)
            elif a == Action.TOGGLE_HUD:
                self.show_dash = not self.show_dash
                self._resize()
            elif a == Action.PAUSE:
                self.running = False
            elif a == Action.ARM:
                self.toast("ARMED: standing up", (98, 202, 126), 1.8)
            elif a == Action.DISARM:
                self.toast("DISARMED", (242, 184, 64), 1.8)
            elif a == Action.MODE_AUTO:
                self.toast("Mode: AUTONOMOUS (IR avoidance, firmware logic)", (96, 168, 236), 2.2)
            elif a == Action.MODE_MANUAL:
                self.toast("Mode: MANUAL", (96, 168, 236), 1.8)
            elif a == Action.ESTOP:
                self.toast("E-STOP", (236, 96, 84), 1.8)

    # ------------------------------------------------------------------ loop pieces
    def _physics(self, cmd) -> None:
        now = time.perf_counter()
        wall_dt = min(0.25, now - self.last_wall)
        self.last_wall = now
        DT = self.cfg.control_dt
        self.acc += wall_dt
        n = 0
        t0 = time.perf_counter()
        while self.acc >= DT and n < 8:
            self.sim.step(cmd)
            self.acc -= DT
            n += 1
        if self.acc >= DT:
            self.acc = DT * 0.999
        if n:
            self.stats["physics_ms"].append((time.perf_counter() - t0) * 1e3 / n)

    def _tune_vision_views(self) -> None:
        """Sensor camera views: same decor shadow policy as the main view, and no sun
        shadow pass of their own (SENSOR_VIEW_FLAGS) - at 320x240 the shadow map costs as
        much as at 1080p, and the 10 Hz sensor images are read for content, not lighting."""
        from ..app.simulator import apply_shadow_policy
        for v in list(getattr(self.vision, "_views", {}).values()):
            if v is None or id(v) in self._tuned_views:
                continue
            self._tuned_views.add(id(v))
            apply_shadow_policy(v, self.sim.model)
            try:
                if SENSOR_VIEW_FLAGS.get("shadows") is False and getattr(v, "preset", None) is not None:
                    v.preset = v.preset.with_(shadows=False)
            except Exception as e:  # pragma: no cover
                log.debug("sensor view tuning failed: %s", e)

    def _thermal_sensor(self):
        for s in self.sim.sensors.sensors:
            if s.TYPE == "thermal_camera" and s.name not in self.sim.sensors.disabled:
                return s
        return None

    def toggle_thermal_view(self) -> None:
        if self._thermal_sensor() is None:
            self.toast("No thermal camera in this configuration", (242, 184, 64), 2.5)
            return
        self.thermal_view = not self.thermal_view
        self._th_t = -1.0
        self.toast("Thermal inspection view ON (model estimates, iron palette)" if self.thermal_view
                   else "Thermal inspection view OFF", (240, 150, 60), 2.5)

    def _draw_thermal_view(self, vr, cam) -> None:
        """The chase view through the thermal scene model (T key), refreshed at ~8 Hz."""
        pg = self.pg
        from ..render import blit_to_surface
        from .ui import BG, DIM, TEXT, alpha_fill, color_bar, text
        from .vision import IRON
        now = time.perf_counter()
        if self._th_img is None or now - self._th_t > 0.12:
            th = self._thermal_sensor()
            tw, thh = max(64, vr.w // 2), max(48, vr.h // 2)
            try:
                img, _, rng = th.inspection_view(self.sim, self.vision, cam, tw, thh, fovy=self.rig.fovy, span_k=14.0)
                self._th_img, self._th_rng = img, rng
            except Exception as e:
                self.toast(f"thermal view failed: {e}", (236, 96, 84), 3.0)
                self.thermal_view = False
                return
            self._th_t = now
        blit_to_surface(self._th_img, self.screen, vr)
        s = max(0.7, min(2.0, self.screen.get_height() / 1080.0))
        lo, hi = self._th_rng
        box = pg.Rect(0, 0, 330 * s, 58 * s)
        box.midbottom = (vr.centerx, vr.bottom - 52 * s)
        alpha_fill(self.screen, BG, box, 200, 9 * s)
        text(self.screen, "THERMAL INSPECTION  ·  model estimate", (box.centerx, box.y + 7 * s), 10.5 * s,
             (240, 150, 60), "bold", anchor="midtop", tracking=0.08)
        br = pg.Rect(box.x + 46 * s, box.y + 28 * s, box.w - 92 * s, 9 * s)
        color_bar(self.screen, br, IRON, "", "", s, vertical=False)
        text(self.screen, f"{lo:.0f} °C", (br.x - 6 * s, br.centery), 10.5 * s, DIM, anchor="midright", mono=True)
        text(self.screen, f"{hi:.0f} °C", (br.right + 6 * s, br.centery), 10.5 * s, TEXT, anchor="midleft", mono=True)

    def _robot_pose(self):
        d, tid = self.sim.data, self.sim.info.torso_body_id
        p = d.xpos[tid].copy()
        R = d.xmat[tid]
        return p, math.atan2(R[3], R[0])

    def _draw_overlays(self, vr) -> None:
        """Project lidar hits, IR-ring beams and the sonar ray into the 3D view."""
        if not self.overlay:
            return
        pg = self.pg
        from ..render import project_points, project_segment
        sim = self.sim
        g = self.view.last_glcam
        if g is None:
            return
        W, H = vr.w, vr.h
        surf = self.screen.subsurface(vr)
        faint = pg.Surface((W, H), pg.SRCALPHA)
        latest = sim.sensors.latest
        for s in sim.sensors.sensors:
            r = latest.get(s.name)
            if r is None:
                continue
            ex = r.extra if isinstance(r.extra, dict) else {}
            if s.TYPE == "lidar2d" and ex.get("points_xy") is not None:
                pts = np.asarray(ex["points_xy"], float)
                ok = np.all(np.isfinite(pts), axis=1)
                if not ok.any():
                    continue
                pos, R = s.world_pose(sim)
                P = pos[None, :] + pts[ok] @ R[:, :2].T
                xy, vis = project_points(sim.model, sim.data, None, W, H, P, glcam=g)
                rng = np.linalg.norm(pts[ok], axis=1)
                for (x, y), v, dd in zip(xy, vis, rng):
                    if v:
                        c = (86, 206, 224) if dd > 1.0 else ((242, 184, 64) if dd > 0.5 else (236, 96, 84))
                        pg.draw.circle(surf, c, (int(x), int(y)), 2)
            elif s.TYPE in ("ir_ring", "ultrasonic"):
                rays = ex.get("rays") if s.TYPE == "ir_ring" else ([ex["ray"]] if ex.get("ray") else [])
                for ray in rays or []:
                    try:
                        a, b, det = ray
                    except (TypeError, ValueError):
                        continue
                    seg = project_segment(sim.model, sim.data, None, W, H, a, b, glcam=g)
                    if seg is None:
                        continue
                    if det:
                        L = float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
                        near = L < (0.5 if s.TYPE == "ir_ring" else 1.0)
                        if s.TYPE == "ir_ring":
                            col = (236, 96, 84, 235) if near else (242, 184, 64, 150)
                        else:
                            col = (190, 140, 250, 220)
                        pg.draw.line(faint, col, seg[0], seg[1], 2 if near else 1)
                        pg.draw.circle(faint, col, (int(seg[1][0]), int(seg[1][1])), 3)
                    else:
                        col = (120, 220, 160, 60) if s.TYPE == "ir_ring" else (190, 140, 250, 90)
                        pg.draw.line(faint, col, seg[0], seg[1], 1)
        surf.blit(faint, (0, 0))

    def _draw_view_hud(self, vr) -> None:
        pg = self.pg
        from .ui import (BG, DIM, ERR, GOLD, INFO, MUTED, OK, PANEL, TEXT, WARN, alpha_fill, chip, rrect, text)
        s = max(0.7, min(2.0, self.screen.get_height() / 1080.0))
        tel = self.sim.last_tel
        # title card
        card = pg.Rect(vr.x + 16 * s, vr.y + 16 * s, 300 * s, 92 * s)
        alpha_fill(self.screen, BG, card, 205, 9 * s)
        pg.draw.rect(self.screen, GOLD, pg.Rect(card.x + 12 * s, card.y + 14 * s, 3 * s, 14 * s))
        text(self.screen, f"SENSOR LAB  ·  {APP_NAME.upper()}", (card.x + 22 * s, card.y + 12 * s), 10.5 * s, GOLD, "bold",
             tracking=0.1)
        text(self.screen, self.title.upper(), (card.x + 22 * s, card.y + 28 * s), 24 * s, TEXT, "bold")
        x = card.x + 22 * s
        y = card.y + 62 * s
        auto = bool(tel and tel.mode != "MAN") if tel is not None else self.mode_auto
        r = chip(self.screen, (x, y), "AUTONOMOUS" if auto else "MANUAL", s, INFO)
        st = tel.state if tel is not None else "OFF"
        r = chip(self.screen, (r.right + 8 * s, y), st, s, OK if st == "ACTIVE" else (WARN if st != "OFF" else MUTED))
        pid = self.sim.controller.heading_pid_enabled
        chip(self.screen, (r.right + 8 * s, y), "PID ON" if pid else "PID OFF", s, OK if pid else ERR)
        # bottom-left status
        bx, by = vr.x + 16 * s, vr.bottom - 16 * s
        speed = tel.speed * 1000 if tel is not None else 0.0
        shade = pg.Rect(vr.x, vr.bottom - 54 * s, vr.w, 54 * s)
        alpha_fill(self.screen, BG, shade, 150)
        info = (f"{self.rig.mode} camera  ·  {self.view.backend} {self.quality}  ·  {self.fps:4.0f} fps  ·  "
                f"t = {self.sim.t:6.1f} s  ·  {speed:3.0f} mm/s")
        text(self.screen, info, (bx, by - 26 * s), 11 * s, DIM, anchor="bottomleft", mono=True)
        hints = ("A/Space arm   X/M mode   WASD/stick walk   Y/C camera   RB/I overlay   T thermal   "
                 "F5 CSV   F12 shot   H dashboard   Esc quit")
        from .ui import fit as _fit
        text(self.screen, _fit(hints, 10.5 * s, vr.w - 32 * s), (bx, by - 6 * s), 10.5 * s, MUTED, anchor="bottomleft")
        # watermark (top-right of the view)
        wm = "SIMULATION  ·  Mk2 payload (virtual prototype)"
        tr = text(self.screen, wm, (-1000, -1000), 11 * s, DIM, "semibold", tracking=0.06)
        box = pg.Rect(0, 0, tr.w + 30 * s, tr.h + 12 * s)
        box.topright = (vr.right - 16 * s, vr.y + 16 * s)
        alpha_fill(self.screen, BG, box, 190, box.h // 2)
        pg.draw.circle(self.screen, GOLD, (int(box.x + 13 * s), box.centery), int(3 * s))
        text(self.screen, wm, (box.x + 22 * s, box.centery), 11 * s, DIM, "semibold", anchor="midleft", tracking=0.06)
        # toasts (top centre of the view)
        now = time.perf_counter()
        self.toasts = [t for t in self.toasts if t[2] > now]
        ty = vr.y + 126 * s
        for msg, col, t_end in self.toasts[-4:]:
            a = max(0.0, min(1.0, (t_end - now) / 0.4))
            tr = text(self.screen, msg, (-1000, -1000), 13 * s, TEXT, "semibold")
            box = pg.Rect(0, 0, tr.w + 34 * s, tr.h + 14 * s)
            box.midtop = (vr.centerx, ty)
            if box.w > vr.w - 24 * s:
                box.w = vr.w - 24 * s
                box.centerx = vr.centerx
            alpha_fill(self.screen, BG, box, int(215 * a), box.h // 2)
            pg.draw.circle(self.screen, col, (int(box.x + 15 * s), box.centery), int(4 * s))
            text(self.screen, msg, (box.x + 26 * s, box.centery), 13 * s, TEXT, "semibold", anchor="midleft")
            ty += box.h + 6 * s

    def frame(self, dt: float) -> None:
        pg = self.pg
        from ..controller import Command
        from ..render import blit_to_surface
        key_events = []
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                self.running = False
            elif ev.type == pg.VIDEORESIZE:
                self.screen = pg.display.set_mode((max(960, ev.w), max(600, ev.h)), pg.RESIZABLE)
                self._resize()
            elif ev.type in (pg.KEYDOWN, pg.KEYUP):
                if ev.type == pg.KEYDOWN and ev.key == pg.K_F5:
                    self._toggle_csv()
                    continue
                if ev.type == pg.KEYDOWN and ev.key == pg.K_t:
                    self.toggle_thermal_view()
                    continue
                if self.dash.handle_event(ev):
                    continue
                key_events.append(ev)
            elif ev.type == pg.MOUSEWHEEL:
                self.dash.handle_event(ev)
            elif ev.type == pg.MOUSEBUTTONDOWN:
                self.dash.handle_event(ev)
            if self.gamepad is not None:
                try:
                    self.gamepad.process_event(ev)
                except Exception:
                    pass
        pad = None
        if self.smoke is not None:
            pad = self.smoke.poll()
        elif self.gamepad is not None:
            try:
                pad = self.gamepad.poll()
            except Exception:
                pad = None
        keys = pg.key.get_pressed() if self.smoke is None else None
        fields, actions = self.mapper.update(dt, pad, keys, key_events)
        self._handle_actions(actions)
        cmd = Command(**fields)
        # 3D view from a render copy of the state, while the physics worker steps sim.data
        import mujoco
        vr, dr = self._layout()
        pos, yaw = self._robot_pose()
        rd = self.rd
        rd.qpos[:] = self.sim.data.qpos
        mujoco.mj_kinematics(self.sim.model, rd)
        mujoco.mj_camlight(self.sim.model, rd)
        cam_in = self.mapper.camera
        cam = self.rig.update(dt, pos, yaw, {"orbit_dy": float(cam_in.get("tilt", 0.0)),
                                             "mouse_drag": (float(cam_in.get("orbit_dx", 0.0)),
                                                            float(cam_in.get("orbit_dy", 0.0))),
                                             "zoom": float(cam_in.get("zoom", 0.0))})
        fut = self._pool.submit(self._physics, cmd) if self._pool is not None else None
        t0 = time.perf_counter()
        try:
            img = self.view.render(rd, cam, fovy=self.rig.fovy)
            self.stats["render_ms"].append((time.perf_counter() - t0) * 1e3)
        finally:
            if fut is not None:
                fut.result()
            else:
                self._physics(cmd)
        # vision sensors (each at its own rate, at most one render per frame; needs sim.data)
        t0 = time.perf_counter()
        n = self.sim.sensors.render_vision(self.vision, max_sensors=1)
        if n:
            self.stats["vision_ms"].append((time.perf_counter() - t0) * 1e3)
            self._tune_vision_views()
        if self.thermal_view and self._thermal_sensor() is not None:
            self._draw_thermal_view(vr, cam)
        else:
            blit_to_surface(img, self.screen, vr)
        self._draw_overlays(vr)
        self._draw_view_hud(vr)
        # dashboard (cached, redrawn at DASH_HZ)
        if self.show_dash and dr.w > 0:
            now = time.perf_counter()
            if self._dash_surf is None or self._dash_surf.get_size() != dr.size:
                self._dash_surf = pg.Surface(dr.size).convert()
                self._dash_t = -1.0
            if now - self._dash_t >= 1.0 / self.DASH_HZ:
                t1 = time.perf_counter()
                self._dash_surf.fill((11, 16, 22))
                self.dash.status_text = f"world: {self.title}"
                self.dash.draw(self._dash_surf, self._dash_surf.get_rect(), now)
                self.stats["dash_ms"].append((time.perf_counter() - t1) * 1e3)
                self._dash_t = now
            self.screen.blit(self._dash_surf, dr.topleft)
            pg.draw.line(self.screen, (212, 166, 74), (dr.x, 0), (dr.x, dr.bottom), 2)

    def run(self, screenshot_dir: Optional[Path] = None) -> dict:
        pg = self.pg
        clock = pg.time.Clock()
        self.running = True
        last = time.perf_counter()
        t_start = last
        fps_n, fps_t = 0, last
        shots = []
        while self.running:
            now = time.perf_counter()
            dt = min(0.1, now - last)
            last = now
            self.frame(dt)
            pg.display.flip()
            self.stats["frames"] += 1
            fps_n += 1
            if now - fps_t >= 0.5:
                self.fps = fps_n / (now - fps_t)
                fps_n, fps_t = 0, now
            if self.smoke is not None and self.smoke.finished:
                if screenshot_dir is not None:
                    shots += self._smoke_shots(Path(screenshot_dir))
                self.running = False
            clock.tick(120)
        wall = time.perf_counter() - t_start
        return self.summary(wall, shots)

    def _smoke_shots(self, out: Path) -> List[str]:
        """Final frame (fully redrawn) + a dashboard close-up."""
        pg = self.pg
        out.mkdir(parents=True, exist_ok=True)
        self.toasts = []
        self.toast(HONESTY, (212, 166, 74), 5.0)
        self._dash_t = -1.0
        self.frame(1 / 60)
        p1 = out / f"sensor_lab_{self.world_id}.png"
        pg.image.save(self.screen, str(p1))
        files = [str(p1)]
        _, dr = self._layout()
        if dr.w > 0:
            # dashboard close-up: the same layout rendered at 2x for print / slides
            big = pg.Surface((dr.w * 2, dr.h * 2)).convert()
            big.fill((11, 16, 22))
            self.dash.draw(big, big.get_rect(), time.perf_counter())
            p2 = out / f"sensor_lab_{self.world_id}_dashboard.png"
            pg.image.save(big, str(p2))
            files.append(str(p2))
        if self._thermal_sensor() is not None:
            self.thermal_view = True
            self._th_t = -1.0
            self.toasts = []
            self.toast(HONESTY, (212, 166, 74), 5.0)
            self.frame(1 / 60)
            p3 = out / f"sensor_lab_{self.world_id}_thermal.png"
            pg.image.save(self.screen, str(p3))
            files.append(str(p3))
            self.thermal_view = False
        return files

    def summary(self, wall: float, shots=None) -> dict:
        def mean(a):
            return round(float(np.mean(a)), 2) if a else None
        suite = self.sim.sensors
        return {
            "world": self.world_id, "config": str(self.cfg_path), "frames": self.stats["frames"],
            "wall_s": round(wall, 2), "fps": round(self.stats["frames"] / wall, 1) if wall > 0 else None,
            "sim_t": round(self.sim.t, 2), "build_s": round(self.build_s, 2), "view_backend": self.view.backend,
            "render_ms": mean(self.stats["render_ms"]), "dash_ms": mean(self.stats["dash_ms"]),
            "vision_ms_per_frame_with_renders": mean(self.stats["vision_ms"]),
            "physics_ms_per_tick": mean(self.stats["physics_ms"]),
            "sensor_update_ms_last": round(suite.update_ms_last, 3),
            "sensor_timing_ms": {k: round(v, 3) for k, v in suite.timing_ms.items()},
            "vision_timing_ms": {k: round(v, 2) for k, v in self.vision.timing_ms.items()},
            "vision_backend": self.vision.aux_backend, "rgb_backend": self.vision.rgb_backend,
            "errors": dict(suite.errors), "warnings": list(suite.warnings), "screenshots": shots or [],
            "state": self.sim.last_tel.state if self.sim.last_tel is not None else "",
        }

    def close(self) -> None:
        if getattr(self, "_pool", None) is not None:
            try:
                self._pool.shutdown(wait=True)
            except Exception:
                pass
        try:
            self.vision.close()
        except Exception:
            pass
        try:
            self.view.close()
        except Exception:
            pass
        try:
            self.sim.sensors.close()
        except Exception:
            pass


# =============================================================================== entry point
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hexapod_twin.sensors.lab",
                                 description=f"{LAB_TITLE}: drive the twin and watch the simulated Mk2 payload.")
    ap.add_argument("--config", default=None, help=f"robot config JSON (default: configs/{DEFAULT_CONFIG})")
    ap.add_argument("--world", default="forest", help="world id (default: forest)")
    ap.add_argument("--mode", choices=["manual", "auto"], default="manual")
    ap.add_argument("--quality", default="high", help="ultra | high | performance | classic")
    ap.add_argument("--size", default=None, help="window size WxH (default 1600x900; 1920x1080 for screenshots)")
    ap.add_argument("--preheat", type=float, default=10.0,
                    help="start the thermal models as if the robot had stood N minutes (0 = cold start)")
    ap.add_argument("--smoke", type=float, default=None, metavar="SEC", help="scripted run for SEC seconds, then exit")
    ap.add_argument("--screenshot", default=None, metavar="DIR", help="with --smoke: save screenshots into DIR")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fullscreen", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg_path = Path(args.config) if args.config else default_config_path()
    if not cfg_path.is_file():
        print(f"config not found: {cfg_path}", file=sys.stderr)
        return 2
    from .. import worlds
    world = args.world
    if not worlds.is_world(world) and world not in ("arena", "flat", "terrain"):
        print(f"unknown world {world!r}; available: {', '.join(worlds.ids())}", file=sys.stderr)
        return 2
    _dpi_aware()
    import hexapod_twin.input  # noqa: F401  (SDL hints before pygame.init)
    import pygame as pg
    pg.init()
    if args.size:
        W, H = (int(v) for v in args.size.lower().split("x"))
    else:
        W, H = (1920, 1080) if args.smoke else (1600, 900)
    flags = pg.FULLSCREEN if args.fullscreen else pg.RESIZABLE
    screen = pg.display.set_mode((0, 0) if args.fullscreen else (W, H), flags)
    try:
        pg.display.set_caption(_brand.full_title("Sensor Lab") if _brand is not None else LAB_TITLE)
    except Exception:
        pg.display.set_caption(LAB_TITLE)
    try:
        from ..app.theme import make_window_icon
        pg.display.set_icon(make_window_icon(64))
    except Exception:
        pass
    smoke = SmokeDriver(args.smoke, args.mode) if args.smoke else None
    lab = SensorLab(screen, cfg_path, world, args.mode, quality=args.quality, preheat_min=args.preheat,
                    smoke=smoke, seed=args.seed)
    try:
        summary = lab.run(Path(args.screenshot) if args.screenshot else None)
    finally:
        lab.close()
        pg.quit()
    if args.smoke:
        print("SENSOR_LAB_SMOKE " + json.dumps(summary, default=str))
        return 0 if not summary["errors"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
