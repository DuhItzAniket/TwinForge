"""TwinForge in-simulation game loop (SPEC_V2 section 4, sim-hud; SPEC_FINAL 3 HUD pages).

    run_simulator(screen, settings, world_id, mode, gamepad, *, config_path=None, smoke=None, clock=None) -> str
    # returns "menu" | "quit"; smoke=dict(seconds, screenshot_dir, script)

Developer entry point (no menu needed)::

    python -m hexapod_twin.app.simulator --world lab --mode auto
    python -m hexapod_twin.app.simulator --world grassland --mode manual --quality ultra --fullscreen
    python -m hexapod_twin.app.simulator --world lab --mode auto --smoke 20 --screenshot DIR --script drive

Core loop (one iteration per displayed frame):

1. events -> GamepadManager (hot-plug), InputMapper (pad + keyboard + mouse) -> Command
   fields + app actions (camera, PID, IR overlay, reset, pause, screenshot, ...).
2. Real-time physics: the wall clock feeds an accumulator; ``HexapodSim.step`` (one 20 ms
   control tick) runs while the accumulator holds a full tick, at most 5 ticks per frame
   (RTF drops below 1 and the HUD shows it if the machine cannot keep up).
3. Interpolated rendering: the joint state before and after the last tick is blended by
   ``alpha = accumulator / tick`` (lerp; slerp for the free joint's quaternion) into a
   render-only MjData, ``mj_kinematics`` places the bodies, and the Filament view renders
   that. Motion is smooth at 60-165 Hz although physics ticks at 50 Hz.
4. Overlays: projected IR beams + path trail, HUD panels, minimap, controller overlay,
   toasts, watermark; then display flip.

HUD pages (SPEC_FINAL 3): **Drive** / **Sensors** (Mk2 ``SensorDashboard``) / **Systems**
(``RobotSystems`` power tree, actuator table, thermal list, events), cycled with a tap on
VIEW/BACK or Tab. Holding VIEW for 1 s resets the robot (also: pause menu › Reset robot, R).

Everything shown is a simulation; buck-converter numbers are model estimates.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import queue
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("hexapod_twin.app.simulator")

try:                                    # brand-menu owns hexapod_twin.branding (SPEC_FINAL 1)
    from .. import branding as _brand
except Exception:  # pragma: no cover - fallback while branding.py does not exist yet
    _brand = SimpleNamespace(APP_NAME="TwinForge", APP_SUBTITLE="Robotics Digital Twin Studio",
                             full_title=lambda section=None: f"TwinForge — {section or 'Robotics Digital Twin Studio'}")


def brand_title(section: Optional[str] = None) -> str:
    try:
        return _brand.full_title(section)
    except Exception:
        return f"TwinForge — {section}" if section else "TwinForge"


APP_NAME = getattr(_brand, "APP_NAME", "TwinForge")
PAGE_NAMES = ("drive", "sensors", "systems")
BACK_HOLD_S = 1.0                      # hold VIEW/BACK this long to reset the robot
MK2_CONFIG = "hexapod_mk2_sensors.json"

MAX_TICKS_PER_FRAME = 5
TIMELAPSE_STEPS = (10, 30, 60, 120)
LEGACY_SCENARIOS = ("flat", "arena", "terrain")

DEFAULT_SETTINGS: Dict[str, Any] = dict(
    quality="high", render_scale=1.0, fullscreen=False, show_hud=True, show_ir_overlay=True,
    show_minimap=True, show_controller_overlay=True, invert_camera_y=False, stick_deadzone=0.12,
    rumble=True, sound=True, enclosure="enclosed", last_world="lab", last_mode="auto", fov=None,
    master_volume=0.8, sfx_volume=1.0, ambient_volume=0.6, ink_outlines=False, camera="chase",
    failure_timelapse=10, ambient_c=30.0, hud_page="drive",
)

QUALITY_CHOICES = (("ultra", "Ultra"), ("high", "High"), ("performance", "Performance"), ("classic", "Classic OpenGL"))
CAMERA_CHOICES = (("chase", "Chase"), ("orbit", "Orbit"), ("top", "Top"), ("cinematic", "Cinematic"), ("fpv", "FPV"))


def default_settings(**over) -> SimpleNamespace:
    d = dict(DEFAULT_SETTINGS)
    d.update({k: v for k, v in over.items() if v is not None})
    return SimpleNamespace(**d)


def _get(settings, name, default=None):
    if default is None:
        default = DEFAULT_SETTINGS.get(name)
    try:
        if isinstance(settings, dict):
            return settings.get(name, default)
        return getattr(settings, name, default)
    except Exception:
        return default


def _set(settings, name, value) -> None:
    try:
        if isinstance(settings, dict):
            settings[name] = value
        else:
            setattr(settings, name, value)
    except Exception:
        pass


def _save(settings) -> None:
    fn = getattr(settings, "save", None)
    if callable(fn):
        try:
            fn()
        except Exception as e:  # pragma: no cover
            log.warning("settings.save failed: %s", e)


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


# =============================================================================== shadow casters
def no_cast_geoms(model) -> List[int]:
    """Geoms that should receive but not *cast* sun shadows (render cost, SPEC_FINAL 3).

    The outdoor worlds' sun shadow pass was dominated by the 1 M-vertex hfield terrain and
    the merged grass / flower / decal chunks (group 1), whose own shadows are invisible at
    the 6-8 degree slopes and grass scale. Tree canopies (``*tree*``, ``*canop*``) keep
    casting: their shadows on the forest floor are a visible part of the look. Obstacles
    (group 0) and the robot (group 2) always cast. Measured with the "high" preset at
    1920x1080: Meadow 17.4 -> 14.5 ms, Forest 16.9 -> 10.8 ms per frame."""
    import mujoco
    out: List[int] = []
    hf = int(mujoco.mjtGeom.mjGEOM_HFIELD)
    for g in range(int(model.ngeom)):
        grp = int(model.geom_group[g])
        if int(model.geom_type[g]) == hf:
            out.append(g)
        elif grp == 1:
            nm = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
            if "tree" in nm or "canop" in nm or "trunk" in nm:
                continue
            out.append(g)
    return out


def apply_shadow_policy(view, model) -> int:
    """``view.set_shadow_casters(no_cast_geoms(model))`` when the view supports it."""
    fn = getattr(view, "set_shadow_casters", None)
    if fn is None:
        return 0
    try:
        ids = no_cast_geoms(model)
        fn(ids)
        return len(ids)
    except Exception as e:  # pragma: no cover - renderer specific
        log.warning("shadow caster policy failed: %s", e)
        return 0


class SegmentProjector:
    """``render.project_segment`` for one camera, precomputed once per frame.

    Same maths (near-plane clip, then the frustum projection of ``render.project``) in
    plain floats: the IR overlay projects ~18 segments per frame, and the numpy version
    cost ~1.2 ms of per-call overhead (np.cross, small arrays)."""

    def __init__(self, g, w: int, h: int):
        self.pos = [float(v) for v in g.pos]
        f = [float(v) for v in g.forward]
        u = [float(v) for v in g.up]
        self.f, self.u = f, u
        self.r = [f[1] * u[2] - f[2] * u[1], f[2] * u[0] - f[0] * u[2], f[0] * u[1] - f[1] * u[0]]
        self.t, self.b = float(g.frustum_top), float(g.frustum_bottom)
        self.hw = 0.5 * float(g.frustum_width) if g.frustum_width > 0 else 0.5 * (self.t - self.b) * (w / float(h))
        self.c = float(g.frustum_center)
        self.n = float(g.frustum_near)
        self.ortho = bool(g.orthographic)
        self.w, self.h = float(w), float(h)

    def _px(self, p):
        v0, v1, v2 = p[0] - self.pos[0], p[1] - self.pos[1], p[2] - self.pos[2]
        z = v0 * self.f[0] + v1 * self.f[1] + v2 * self.f[2]
        xr = v0 * self.r[0] + v1 * self.r[1] + v2 * self.r[2]
        yu = v0 * self.u[0] + v1 * self.u[1] + v2 * self.u[2]
        if not self.ortho:
            zz = z if abs(z) >= 1e-9 else 1e-9
            xr, yu = xr / zz * self.n, yu / zz * self.n
        return ((xr - (self.c - self.hw)) / (2.0 * self.hw) * self.w, (self.t - yu) / (self.t - self.b) * self.h)

    def seg(self, a, b):
        a = (float(a[0]), float(a[1]), float(a[2]))
        b = (float(b[0]), float(b[1]), float(b[2]))
        pos, f = self.pos, self.f
        za = (a[0] - pos[0]) * f[0] + (a[1] - pos[1]) * f[1] + (a[2] - pos[2]) * f[2]
        zb = (b[0] - pos[0]) * f[0] + (b[1] - pos[1]) * f[1] + (b[2] - pos[2]) * f[2]
        zn = self.n * 1.01
        if za < zn and zb < zn:
            return None
        if za < zn:
            k = (zn - za) / (zb - za)
            a = [a[i] + (b[i] - a[i]) * k for i in range(3)]
        elif zb < zn:
            k = (zn - zb) / (za - zb)
            b = [b[i] + (a[i] - b[i]) * k for i in range(3)]
        return self._px(a), self._px(b)


# =============================================================================== interpolation
class PoseInterpolator:
    """Blend two qpos vectors: lerp everything, nlerp quaternions of free/ball joints."""

    def __init__(self, model):
        import mujoco
        self.quat_slices: List[slice] = []
        for j in range(model.njnt):
            t = int(model.jnt_type[j])
            a = int(model.jnt_qposadr[j])
            if t == int(mujoco.mjtJoint.mjJNT_FREE):
                self.quat_slices.append(slice(a + 3, a + 7))
            elif t == int(mujoco.mjtJoint.mjJNT_BALL):
                self.quat_slices.append(slice(a, a + 4))

    def blend(self, q0: np.ndarray, q1: np.ndarray, a: float, out: np.ndarray) -> None:
        a = float(min(max(a, 0.0), 1.0))
        np.multiply(q1 - q0, a, out=out)
        out += q0
        for sl in self.quat_slices:
            p, q = q0[sl], q1[sl]
            if float(np.dot(p, q)) < 0.0:
                q = -q
            v = p * (1.0 - a) + q * a
            n = float(np.linalg.norm(v))
            out[sl] = v / n if n > 1e-12 else q1[sl]


# =============================================================================== sessions
class Session:
    """One loaded world: HexapodSim + WorldSpec + minimap (built in a worker thread)."""

    def __init__(self, cfg, world_id: str, seed: int = 0):
        from ..simulation import HexapodSim
        from .minimap import Minimap
        self.world_id = world_id
        self.sim = HexapodSim(cfg, scenario=world_id, seed=seed)
        self.spec = self.sim.world
        self.model = self.sim.model
        info = None
        title, tagline, desc = world_id.title(), "", ""
        try:
            from .. import worlds
            if worlds.is_world(world_id):
                info = worlds.get(world_id).INFO
                title, tagline, desc = info.title, info.tagline, info.description
        except Exception:
            pass
        self.info = info
        self.title, self.tagline, self.description = title, tagline, desc
        if self.spec is not None:
            self.minimap = Minimap(self.spec)
        else:
            obs = []
            try:
                import mujoco
                m = self.model
                for g in list(self.sim.info.obstacle_geom_ids) + list(self.sim.info.wall_geom_ids):
                    if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                        p = m.geom_pos[g]
                        sz = m.geom_size[g]
                        obs.append(("box", float(p[0]), float(p[1]), float(sz[0]), float(sz[1]), 0.0))
                    else:
                        p = m.geom_pos[g]
                        obs.append(("rock", float(p[0]), float(p[1]), float(m.geom_size[g][0])))
            except Exception:
                pass
            self.minimap = Minimap(None, bounds_radius=2.2 if world_id == "arena" else 4.0, legacy_obstacles=obs)
        self.minimap.prepare()

    def ground_height(self, x: float, y: float) -> float:
        gh = getattr(self.spec, "ground_height", None) if self.spec is not None else None
        if gh is None:
            return 0.0
        try:
            return float(gh(x, y))
        except Exception:
            return 0.0


class Loader:
    """Builds a Session in a worker thread while the main thread animates the loading screen."""

    def __init__(self, cfg, world_id: str):
        self.world_id = world_id
        self.session: Optional[Session] = None
        self.error: Optional[str] = None
        self.t0 = time.perf_counter()
        self.done = threading.Event()
        self.th = threading.Thread(target=self._run, args=(cfg,), name=f"load-{world_id}", daemon=True)
        self.th.start()

    def _run(self, cfg) -> None:
        try:
            self.session = Session(cfg, self.world_id)
        except Exception:
            self.error = traceback.format_exc()
            log.error("world %s failed to load:\n%s", self.world_id, self.error)
        finally:
            self.done.set()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.t0


# =============================================================================== recorder
class Recorder:
    """Window -> MP4 (imageio-ffmpeg, libx264) in a background thread, 30 fps."""

    def __init__(self, path: Path, size: Tuple[int, int], fps: int = 30):
        import imageio_ffmpeg
        self.path = Path(path)
        self.size = (size[0] // 2 * 2, size[1] // 2 * 2)
        self.fps = fps
        self.q: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=8)
        self.frames = 0
        self.dropped = 0
        self.t0 = time.perf_counter()
        self.next_t = self.t0
        self.error: Optional[str] = None
        self.gen = imageio_ffmpeg.write_frames(str(self.path), self.size, fps=fps, quality=7, macro_block_size=2,
                                               output_params=["-preset", "veryfast"])
        self.gen.send(None)
        self.th = threading.Thread(target=self._run, name="recorder", daemon=True)
        self.th.start()

    def _run(self) -> None:
        try:
            while True:
                fr = self.q.get()
                if fr is None:
                    break
                self.gen.send(fr)
        except Exception as e:  # pragma: no cover
            self.error = str(e)
        finally:
            try:
                self.gen.close()
            except Exception:
                pass

    def capture(self, screen) -> None:
        import pygame
        now = time.perf_counter()
        if now < self.next_t:
            return
        self.next_t = max(self.next_t + 1.0 / self.fps, now - 0.5 / self.fps)
        try:
            src = screen
            if screen.get_size() != self.size:
                src = pygame.transform.smoothscale(screen, self.size)
            data = pygame.image.tobytes(src, "RGB")
            self.q.put_nowait(data)
            self.frames += 1
        except queue.Full:
            self.dropped += 1

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.t0

    def close(self) -> None:
        try:
            self.q.put(None, timeout=2.0)
        except Exception:
            pass
        self.th.join(timeout=15.0)


def _save_png_async(screen, path: Path, done: Optional[Callable[[Path], None]] = None) -> threading.Thread:
    import pygame
    size = screen.get_size()
    data = pygame.image.tobytes(screen, "RGB")

    def work():
        try:
            from PIL import Image
            Image.frombytes("RGB", size, data).save(str(path), optimize=False, compress_level=3)
            if done:
                done(path)
        except Exception as e:  # pragma: no cover
            log.error("screenshot failed: %s", e)

    th = threading.Thread(target=work, name="screenshot", daemon=True)
    th.start()
    return th


# =============================================================================== failure scenario
class FailureScenario:
    def __init__(self, enclosure: str, factor: float):
        self.enclosure = enclosure
        self.factor = float(factor)
        self.failed_wall: Optional[float] = None
        self.dialog_shown = False
        self.hist: List[Tuple[float, float]] = []
        self.i_avg = 0.0
        self.ttf_s = math.inf
        self.steady_c: Optional[float] = None
        self.next_pred = 0.0
        self.safe_toast = False
        self.t_start = time.perf_counter()
        self.systems = False                  # True: RobotSystems thermal network drives it


FailureDemo = FailureScenario                 # backwards-compatible name


class SystemsBuck:
    """The servo regulator of ``RobotSystems`` behind the ``BuckThermal`` interface the HUD and
    the failure scenario use (temp_c, status, p_loss_w, t_s, failed, peak_c, ...).

    The thermal network itself is stepped by ``sim.step`` (``RobotSystems.step``) with
    ``time_scale_thermal``; this adapter only reads it, counts model time and predicts the
    time to failure from the recent heating rate (an extrapolation, labelled as such)."""

    def __init__(self, sim, enclosure: str):
        self.sim = sim
        self.enclosure = enclosure
        self.t_s = 0.0
        self.peak_c = self.temp_c
        self.failed_at_s = math.nan
        self._hist: deque = deque(maxlen=400)

    @property
    def _sys(self):
        return self.sim.systems

    def _node(self) -> dict:
        try:
            for n in self._sys.thermal.snapshot():
                if n.get("group") == "regulator":
                    return n
        except Exception:
            pass
        return {}

    @property
    def temp_c(self) -> float:
        try:
            return float(max(self._sys.thermal.regulator_temps()))
        except Exception:
            return float(self._node().get("temp_c", 25.0))

    @property
    def t_fail_c(self) -> float:
        return float(self._node().get("limit_c", 120.0) or 120.0)

    @property
    def status(self) -> str:
        return "FAILED" if self.failed else str(self._node().get("status", "OK"))

    @property
    def failed(self) -> bool:
        try:
            return bool(any(self._sys.thermal.regulator_failed()))
        except Exception:
            return False

    @property
    def p_loss_w(self) -> float:
        try:
            return float(sum(r.loss_w for r in self._sys.power.regulators))
        except Exception:
            return 0.0

    @property
    def regulator_name(self) -> str:
        try:
            return str(self._sys.power.regulators[0].name)
        except Exception:
            return "servo regulator"

    def step(self, current_a, v_out, dt, v_in_v=None) -> None:     # BuckThermal signature
        self.t_s += float(dt)
        T = self.temp_c
        self.peak_c = max(self.peak_c, T)
        self._hist.append((self.t_s, T))
        if self.failed and not math.isfinite(self.failed_at_s):
            self.failed_at_s = self.t_s

    def reset(self, temp_c=None) -> None:
        self.t_s = 0.0
        self.peak_c = self.temp_c
        self.failed_at_s = math.nan
        self._hist.clear()

    def time_to_fail_s(self, *_a) -> float:
        """Linear extrapolation of the last ~2 model minutes (inf when not heating)."""
        h = self._hist
        if len(h) < 20:
            return math.inf
        t1, T1 = h[-1]
        t0, T0 = next(((t, T) for t, T in h if t >= t1 - 120.0), h[0])
        if t1 - t0 < 5.0:
            return math.inf
        rate = (T1 - T0) / (t1 - t0)
        if rate <= 2e-3:                       # < 7 K per model hour: settled, not heading for failure
            return math.inf
        ttf = max(0.0, (self.t_fail_c - T1) / rate)
        return ttf if ttf < 3 * 3600.0 else math.inf

    def steady_state_c(self, *_a):
        return (None,)


# =============================================================================== smoke scripts
class SmokeScript:
    """Automated runs that drive the app through the SAME InputMapper path as a real pad,
    by injecting synthetic PadStates (plus direct app calls for menu-level actions)."""

    def __init__(self, app: "SimulatorApp", name: str, seconds: float, shot_dir: Optional[Path],
                 real_pad: bool = False):
        from ..input import PadState
        self.PadState = PadState
        self.app = app
        self.name = (name or "none").lower()
        self.seconds = float(seconds)
        self.shot_dir = shot_dir
        self.t0: Optional[float] = None
        self.stick = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "lt": 0.0, "rt": 0.0}
        self.held: set = set()
        self.press_now: set = set()
        self.prev_buttons: set = set()
        self.events: List[Tuple[float, Callable]] = []
        self.done_events = 0
        self.finished = False
        self.min_seconds = 0.0
        self.notes: List[str] = []
        self.flags: Dict[str, Any] = {}
        self.real_pad = bool(real_pad)
        self._build()

    # helpers
    def at(self, t, fn) -> None:
        self.events.append((float(t), fn))

    def press(self, *btns):
        return lambda: self.press_now.update(btns)

    def sticks(self, **kw):
        return lambda: self.stick.update(kw)

    def shot(self, tag):
        return lambda: self.app.screenshot(tag=tag, smoke=True)

    def _build(self) -> None:
        n = self.name
        if n == "drive":
            if self.app.mode_auto:
                self.at(0.3, self.press("X"))                  # drive is a MANUAL script
            self.at(0.8, self.shot("boot"))
            self.at(1.2, self.press("A"))
            self.at(4.5, self.sticks(ly=1.0))
            self.at(7.0, self.shot("walk"))
            self.at(8.5, self.sticks(ly=0.0, rx=0.8))
            self.at(10.5, self.sticks(rx=0.0, lx=0.8))
            self.at(12.0, self.sticks(lx=0.0, ly=0.7))
            self.at(12.2, self.press("Y"))                     # orbit
            self.at(13.2, self.press("Y"))                     # top
            self.at(14.6, self.shot("top"))
            self.at(15.0, self.press("Y"))                     # cinematic
            self.at(16.0, self.press("Y"))                     # fpv
            self.at(17.6, self.shot("fpv"))
            self.at(18.0, self.press("Y"))                     # chase
            self.at(18.5, self.press("LB"))                    # PID off -> drift
            self.at(18.6, self.sticks(ly=1.0, lx=0.0, rx=0.0))
            self.at(27.0, self.shot("pid_off"))
            self.at(27.5, self.press("LB"))
            self.at(28.0, self.press("RS"))                    # screenshot through the pad path
            self.at(28.5, self.sticks(ly=0.0))
            self.min_seconds = 29.0
        elif n == "auto":
            if not self.app.mode_auto:
                self.at(0.3, self.press("X"))
                self.at(1.0, self.press("A"))
            self.at(8.0, self.shot("auto"))
            self.flags["ir_shot"] = True
            self.min_seconds = 12.0
        elif n == "tour":
            from .. import worlds
            ids = [w.id for w in worlds.list_worlds()]
            cur = self.app.world_id
            order = [cur] + [w for w in ("grassland", "forest", "beach", "desert", "mountain", "mars", "lab")
                             if w in ids and w != cur] + [w for w in ids if w != cur]
            seen: List[str] = []
            for w in order:
                if w not in seen:
                    seen.append(w)
            self.tour = seen[:3]
            self.flags["tour_idx"] = 0
            self.flags["tour_next"] = 7.0
            self.at(0.5, lambda: None)
            self.min_seconds = 30.0
        elif n == "none":
            if self.app.mode_auto is False:
                self.at(1.0, self.press("A"))
            self.at(max(1.5, self.seconds - 0.6), self.shot("end"))
        elif n == "ui":                                    # developer: menus + dialogs screenshots
            self.at(1.0, self.press("A"))
            self.at(1.5, lambda: self.app.toggle_record())
            self.at(14.2, lambda: self.app.toggle_record())
            self.at(4.0, self.press("START"))
            self.at(5.0, self.shot("pause"))
            self.at(5.3, self.press("DPAD_DOWN"))
            self.at(5.6, self.press("A"))                      # Change world
            self.at(6.4, self.shot("pause_worlds"))
            self.at(6.7, self.press("B"))
            for i, t in enumerate((6.9, 7.1, 7.3, 7.5, 7.7)):   # past "HUD page"
                self.at(t, self.press("DPAD_DOWN"))
            self.at(8.1, self.press("A"))                      # Display & overlays
            self.at(8.9, self.shot("pause_display"))
            self.at(9.2, self.press("B"))
            self.at(9.5, self.press("DPAD_DOWN"))
            self.at(9.8, self.press("A"))                      # Sound
            self.at(10.6, self.shot("pause_sound"))
            self.at(10.9, self.press("B"))
            def to_help():                                     # focus "Controls & help" whatever the extras
                pg_ = self.app.menu.page
                if pg_ is not None:
                    for k, it in enumerate(pg_.items):
                        if it.key == "help":
                            pg_.focus = k
            self.at(11.5, to_help)
            self.at(12.0, self.press("A"))                     # Controls & help
            self.at(12.8, self.shot("pause_help"))
            self.at(13.1, self.press("B"))
            self.at(13.4, self.press("START"))                 # resume
            self.at(14.5, self.shot("resumed"))
            self.min_seconds = 15.0
        elif n == "pages":                                 # HUD pages: VIEW taps, then hold VIEW = reset
            if not self.app.mode_auto:
                self.at(0.8, self.press("A"))
                self.at(3.5, self.sticks(ly=0.7))
            self.at(4.0, self.shot("page_drive"))
            self.at(5.0, self.press("BACK"))                   # -> Sensors
            self.at(8.5, self.shot("page_sensors"))
            self.at(9.0, self.press("BACK"))                   # -> Systems
            self.at(12.5, self.shot("page_systems"))
            self.at(13.0, self.press("BACK"))                  # -> Drive
            self.at(13.5, self.sticks(ly=0.0))
            self.at(14.0, lambda: self.held.add("BACK"))       # hold 1.4 s -> reset
            self.at(14.6, self.shot("hold_reset"))
            self.at(15.4, lambda: self.held.discard("BACK"))
            self.min_seconds = 17.0
        elif n == "failure":
            self.at(0.5, lambda: self.app.start_failure_demo("enclosed", factor=TIMELAPSE_STEPS[-1]))
            self.flags["failure"] = "wait"
            self.min_seconds = 75.0
        self.events.sort(key=lambda e: e[0])

    @property
    def total_seconds(self) -> float:
        return max(self.seconds, self.min_seconds) if self.name in ("tour", "failure", "ui", "pages") else self.seconds

    def t(self) -> float:
        return 0.0 if self.t0 is None else time.perf_counter() - self.t0

    def update(self):
        """Returns a synthetic PadState for this frame (or None)."""
        if self.t0 is None:
            if self.app.session is None or self.app.loader is not None:     # script clock starts when loaded
                return self.PadState(connected=True, name="Virtual pad (scripted run)", backend="virtual",
                                     kind="")
            self.t0 = time.perf_counter()
        t = self.t()
        while self.done_events < len(self.events) and self.events[self.done_events][0] <= t:
            try:
                self.events[self.done_events][1]()
            except Exception as e:
                self.app.error(f"smoke event failed: {e}")
            self.done_events += 1
        self._script_logic(t)
        if t >= self.total_seconds:
            self.finished = True
        btns = {b: False for b in ("A", "B", "X", "Y", "LB", "RB", "BACK", "START", "GUIDE", "LS", "RS",
                                   "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT")}
        for b in self.held | self.press_now:
            btns[b] = True
        pressed = set(self.press_now) - self.prev_buttons
        self.prev_buttons = set(self.press_now) | set(self.held)
        self.press_now.clear()
        return self.PadState(connected=True, name="Virtual pad (scripted run)", backend="virtual",
                             lx=self.stick["lx"], ly=self.stick["ly"], rx=self.stick["rx"], ry=self.stick["ry"],
                             lt=self.stick["lt"], rt=self.stick["rt"], buttons=btns, pressed=pressed, kind="")

    def _script_logic(self, t: float) -> None:
        app = self.app
        if self.flags.get("ir_shot") and app.tel is not None and (app.tel.irL or app.tel.irR) \
                and app.tel.state == "ACTIVE":
            self.flags["ir_shot"] = False
            self.at(t + 0.35, self.shot("auto_ir"))
            self.events.sort(key=lambda e: e[0])
        if self.name == "tour":
            i = self.flags["tour_idx"]
            if t >= self.flags["tour_next"] and app.loader is None:
                app.screenshot(tag=f"tour{i + 1}", smoke=True)
                i += 1
                self.flags["tour_idx"] = i
                if i < len(self.tour):
                    if self.tour[i] != app.world_id:
                        app.change_world(self.tour[i])
                        if i == 1:
                            self.at(t + 0.45, self.shot("loading"))
                            self.events.sort(key=lambda e: e[0])
                    self.flags["tour_next"] = 1e9
                else:
                    self.finished = True
            if self.flags["tour_next"] == 1e9 and app.loader is None and app.loaded_at is not None:
                self.flags["tour_next"] = t + 7.0
        if self.name == "failure":
            st = self.flags.get("failure")
            if st == "wait" and app.dialog is not None:
                self.flags["failure"] = "alert"
                self.at(t + 1.2, self.shot("failure_alert"))
                self.at(t + 2.0, lambda: app.dialog_action("fan"))
                self.at(t + 20.0, self.shot("fan_safe"))
                self.at(t + 21.0, lambda: setattr(self, "finished", True))
                self.min_seconds = max(self.min_seconds, t + 22.0)
                self.events.sort(key=lambda e: e[0])
            elif st == "wait" and app.fail is not None and app.fail.failed_wall is not None \
                    and not self.flags.get("collapse_shot"):
                self.flags["collapse_shot"] = True
                self.at(t + 1.4, self.shot("collapse"))
                self.events.sort(key=lambda e: e[0])


# =============================================================================== the app
class SimulatorApp:
    def __init__(self, screen, settings, world_id: str, mode: str, gamepad, *, config_path=None,
                 smoke: Optional[dict] = None, clock=None):
        import pygame
        from ..config import RobotConfig
        from ..input import InputMapper, MenuNav
        from .hud import Fonts, Hud
        from .overlay import ControllerOverlay, Menu, Toasts
        from .sound import SimSound
        self.pg = pygame
        self.screen = screen if screen is not None else pygame.display.get_surface()
        self.settings = settings if settings is not None else default_settings()
        self.gamepad = gamepad
        self.clock = clock or pygame.time.Clock()
        try:
            self.cfg = RobotConfig.load(config_path) if config_path else RobotConfig.default()
        except Exception as e:
            log.error("config %s failed (%s); using the default robot", config_path, e)
            self.cfg = RobotConfig.default()
        self.world_id = self._valid_world(world_id)
        self.mode_auto = str(mode or "manual").lower().startswith("auto")
        self.mapper = InputMapper(self.settings, auto=self.mode_auto)
        self.nav = MenuNav()
        self.fonts = Fonts()
        self.hud = Hud(self.fonts)
        self.tc = self.hud.tc
        self.toasts = Toasts()
        self.ctl_overlay = ControllerOverlay()
        self.sound = SimSound(self.settings, audio=_get(self.settings, "audio", None) or None)
        self.menu = Menu(self._menu_action, self._menu_change, sound=self.sound)
        self.dialog = None
        self.loader: Optional[Loader] = None
        self.loaded_at: Optional[float] = None
        self.session: Optional[Session] = None
        self.view = None
        self.rig = None
        self.rd = None
        self.interp = None
        self.tel = None
        self.errors: List[str] = []
        self._err_seen: Dict[str, int] = {}
        self.result: Optional[str] = None
        self.frame_ms: List[float] = []
        self.timing: Dict[str, deque] = {k: deque(maxlen=600) for k in ("physics", "render", "overlay", "hud", "flip",
                                                                         "frame", "vision", "side")}
        self.recorder: Optional[Recorder] = None
        self.fail: Optional[FailureDemo] = None
        self.pending_resize: Optional[Tuple[float, Tuple[int, int]]] = None
        self.windowed_size = self.screen.get_size()
        self.shots: List[str] = []
        self._shot_threads: List[threading.Thread] = []
        self.smoke = None
        self.visited: List[str] = []
        self.peak_tilt = 0.0
        if smoke:
            sd = smoke.get("screenshot_dir")
            sd = Path(sd) if sd else None
            if sd is not None:
                sd.mkdir(parents=True, exist_ok=True)
            self.smoke = SmokeScript(self, smoke.get("script", "none"), float(smoke.get("seconds", 20)), sd,
                                     real_pad=bool(smoke.get("real_pad", False)))
        self._reset_run_state()
        self._deferred: Optional[List[Callable]] = None
        from concurrent.futures import ThreadPoolExecutor
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="physics")
        self.overlap = os.environ.get("HEXAPOD_SIM_OVERLAP", "1") != "0"
        # HUD pages (SPEC_FINAL 3)
        from .hud import SystemsPanel
        hp = str(_get(self.settings, "hud_page", "drive") or "drive").lower()
        self.page = PAGE_NAMES.index(hp) if hp in PAGE_NAMES else 0
        self.pages_seen: List[str] = [PAGE_NAMES[self.page]]
        self.sys_panel = SystemsPanel(self.tc)
        self.dash = None
        self._side_surf = None
        self._side_t = -1.0
        self._side_key = None
        self._shift = 1.0 if self.page else 0.0
        self._back_t0: Optional[float] = None
        self._back_fired = False
        self._offer_rect = None
        self._offer_kind: Optional[str] = None
        self.vision = None
        self._vision_views: set = set()
        self._pending_toast: Optional[str] = None
        self.resets = 0

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _valid_world(world_id: str) -> str:
        from .. import worlds
        if world_id in LEGACY_SCENARIOS:
            return world_id
        try:
            if world_id and worlds.is_world(world_id):
                return world_id
            ids = worlds.ids()
            if world_id:
                log.warning("unknown world %r; registered: %s", world_id, ids)
            return "lab" if "lab" in ids else (ids[0] if ids else "arena")
        except Exception:
            return "arena"

    def error(self, msg: str) -> None:
        n = self._err_seen.get(msg, 0)
        self._err_seen[msg] = n + 1
        if n == 0:
            log.error(msg)
            self.errors.append(msg)

    def _reset_run_state(self) -> None:
        self.acc = 0.0
        self.last_wall = time.perf_counter()
        self.err_hist: deque = deque(maxlen=600)
        self.trail: List[Tuple[float, float, float]] = []
        self.trail_xy: List[Tuple[float, float]] = []
        self.arm_at: Optional[float] = None
        self.prev_auto_state = "FWD"
        self.prev_state = "OFF"
        self.prev_ir = False
        self.prev_episodes = 0
        self.rtf_win: deque = deque(maxlen=120)
        self.rtf = 1.0
        self.behind = False
        self.buck_warned = ""

    def _make_thermal(self, enclosure: Optional[str] = None):
        """The HUD's buck model: RobotSystems' servo regulator when the robot has a systems
        profile (SystemsBuck adapter), else the lumped BuckThermal estimate."""
        from ..power import BuckThermal
        enc = enclosure or _get(self.settings, "enclosure", "enclosed")
        sim = self.sim
        if sim is not None and getattr(sim, "systems", None) is not None:
            try:
                return SystemsBuck(sim, str(sim.systems.hw.get("enclosure", enc)))
            except Exception as e:
                self.error(f"systems buck view failed: {e}")
        try:
            return BuckThermal(enclosure=enc, ambient_c=float(_get(self.settings, "ambient_c", 30.0)))
        except Exception:
            return BuckThermal(enclosure="enclosed", ambient_c=30.0)

    @property
    def sim(self):
        return self.session.sim if self.session is not None else None

    # ------------------------------------------------------------------ world loading
    def change_world(self, world_id: str) -> None:
        if self.loader is not None:
            return
        self.menu.close()
        self.sound.pause()
        self._stop_failure_demo(quiet=True)
        self.loader = Loader(self.cfg, world_id)
        self._load_bg = self._loading_background(world_id)

    def _loading_background(self, world_id: str):
        pg = self.pg
        w, h = self.screen.get_size()
        try:
            from ..paths import asset_path
            for ext in (".jpg", ".png"):
                p = asset_path("thumbs", world_id + ext)
                if p.is_file():
                    img = pg.image.load(str(p)).convert()
                    iw, ih = img.get_size()
                    k = max(w / iw, h / ih)
                    img = pg.transform.smoothscale(img, (int(iw * k) + 1, int(ih * k) + 1))
                    bg = pg.Surface((w, h))
                    bg.blit(img, ((w - img.get_width()) // 2, (h - img.get_height()) // 2))
                    shade = pg.Surface((w, h), pg.SRCALPHA)
                    for y in range(0, h, 4):
                        t = y / h
                        a = int(60 + 180 * max(0.0, (t - 0.35) / 0.65) ** 1.2)
                        pg.draw.rect(shade, (12, 17, 23, min(235, a)), (0, y, w, 4))
                    bg.blit(shade, (0, 0))
                    return bg
        except Exception as e:
            log.debug("no loading thumbnail: %s", e)
        try:
            if self.session is not None and self.view is not None:
                from .overlay import make_backdrop
                return make_backdrop(self.screen, darken=170)
        except Exception:
            pass
        return None

    def _loading_frame(self) -> bool:
        """Draw one loading-screen frame; finish the switch when the worker is done.
        Returns True while loading."""
        from .overlay import draw_loading
        L = self.loader
        if L is None:
            return False
        s = self.hud.layout(*self.screen.get_size())
        title, tag, desc = L.world_id.title(), "", ""
        try:
            from .. import worlds
            if worlds.is_world(L.world_id):
                inf = worlds.get(L.world_id).INFO
                title, tag, desc = inf.title, inf.tagline, inf.description
        except Exception:
            pass
        el = L.elapsed
        if L.done.is_set():
            stage, prog = "Uploading to the GPU", 0.96
        elif el < 0.5:
            stage, prog = "Building world", 0.1 + 0.4 * el
        elif el < 2.5:
            stage, prog = "Compiling physics model · settling the robot", 0.3 + 0.25 * (el - 0.5)
        else:
            stage = "Generating terrain, textures and props (first launch only, cached afterwards)"
            prog = 0.8 + 0.15 * (1 - math.exp(-(el - 2.5) / 8.0))
        draw_loading(self.screen, self.tc, s, title=title, tagline=tag, description=desc, stage=stage, progress=prog,
                     t=el, background=getattr(self, "_load_bg", None))
        if not L.done.is_set():
            return True
        # finish on the main thread (GPU objects live here)
        self.loader = None
        if L.error or L.session is None:
            self.error(f"world {L.world_id} failed to load")
            self.toasts.push(f"Could not load {title} - staying here", (232, 84, 76), 5.0)
            if self.session is None:
                self.result = "menu"
            else:
                self.sound.resume()
            return False
        self._install_session(L.session)
        return False

    def _install_session(self, sess: Session) -> None:
        import mujoco
        from ..render import CameraRig, make_view
        old = self.session
        self.session = sess
        self.world_id = sess.world_id
        self.visited.append(sess.world_id)
        model = sess.model
        w, h = self.screen.get_size()
        ink = bool(_get(self.settings, "ink_outlines", False))
        if self.view is None:
            self.view = make_view(model, w, h, self._quality_preset(), outline=ink, warmup_data=sess.sim.data)
            if getattr(self.view, "fallback_reason", None):
                self.toasts.push("Classic renderer (Filament unavailable)", (242, 182, 64), 5.0)
        else:
            self.view.set_model(model)
        apply_shadow_policy(self.view, model)
        cam_mode = self.rig.mode if self.rig is not None else _get(self.settings, "camera", "chase")
        fov = _get(self.settings, "fov", None)
        try:
            fov = float(fov) if fov else None
        except (TypeError, ValueError):
            fov = None
        gh = sess.spec.ground_height if sess.spec is not None else None
        self.rig = CameraRig(model, mode=cam_mode if cam_mode in dict(CAMERA_CHOICES) else "chase",
                             ground_height=gh, base_fovy=fov)
        # game framing: a little further back than the rig's close-up default, so the viewer
        # sees the robot AND the world around it (HUD columns sit at the sides)
        self.rig.DEFAULTS = {k: dict(v) for k, v in CameraRig.DEFAULTS.items()}
        self.rig.DEFAULTS["chase"].update(distance=1.45, elevation=-14.0, height=0.07, ahead=0.20)
        self.rig.DEFAULTS["orbit"].update(distance=1.45)
        if sess.spec is None or sess.world_id == "lab":
            self.rig.DEFAULTS["top"].update(distance=3.6)
            # verifier: in the 4 x 4 m arena the 1.45 m chase camera sits outside the west wall at
            # spawn (x = -1.25), so the wall top hid the robot in the opening shot; stay inside
            self.rig.DEFAULTS["chase"].update(distance=1.2, elevation=-24.0)
        self.rd = mujoco.MjData(model)
        self.interp = PoseInterpolator(model)
        self.q_prev = sess.sim.data.qpos.copy()
        self.q_cur = sess.sim.data.qpos.copy()
        self.rd.qpos[:] = self.q_cur
        mujoco.mj_kinematics(model, self.rd)
        mujoco.mj_camlight(model, self.rd)          # light_xdir/xpos: without it the sun has no direction
        self.tel = sess.sim.last_tel
        self.thermal = self._make_thermal()
        self.mapper.reset(armed=False, auto=self.mode_auto)
        self._reset_run_state()
        self.sound.set_world(sess.spec)
        self.sound.resume()
        self.loaded_at = time.perf_counter()
        self._boot_prompt()
        self.toasts.push(f"{sess.title} · simulated test environment", (212, 166, 74), 3.5, key="world")
        if self._pending_toast:
            self.toasts.push(self._pending_toast, (76, 205, 138), 4.5, key="robot")
            self._pending_toast = None
        self.dash = None                       # the sensor suite belongs to the new sim
        self._side_t = -1.0
        if self.vision is not None:
            try:
                self.vision.close()
            except Exception:
                pass
            self.vision = None
            self._vision_views = set()
        if old is not None:
            del old

    def _boot_prompt(self) -> None:
        if self.mode_auto:
            self.arm_at = time.perf_counter() + 2.0
            self.toasts.push("AUTONOMOUS mode · arming in 2 s", (88, 186, 236), 2.5, key="boot")
        else:
            self.arm_at = None
            pad_ok = self._pad_connected()
            self.toasts.push("Press [A] to stand up" if pad_ok else "Press [Space] to stand up", (212, 166, 74), 600.0,
                             key="armhint")

    def _pad_connected(self) -> bool:
        try:
            return bool(self.gamepad is not None and self.gamepad.connected) or self.smoke is not None
        except Exception:
            return False

    # ------------------------------------------------------------------ input
    def _poll_pad(self):
        if self.smoke is not None and not self.smoke.real_pad:
            return self.smoke.update()
        if self.smoke is not None:
            self.smoke.update()                     # keep the script clock running (screenshots, end)
        if self.gamepad is None:
            return None
        try:
            return self.gamepad.poll()
        except Exception as e:
            self.error(f"gamepad poll failed: {e}")
            return None

    def _rumble(self, name: str) -> None:
        if self.gamepad is None or (self.smoke is not None and not self.smoke.real_pad):
            return
        if self._deferred is not None:               # called from the physics worker thread
            self._deferred.append(lambda: self._rumble(name))
            return
        try:
            self.gamepad.rumble_preset(name)
        except Exception:
            pass

    def _handle_actions(self, actions) -> None:
        from ..input import Action
        from ..render import MODE_LABELS
        sim = self.sim
        for a in actions:
            if a == Action.ARM:
                self.toasts.clear("armhint")
                self.toasts.push("Armed · standing up", (76, 205, 138), 2.2, key="arm")
                self.sound.event("arm")
                self._rumble("arm")
                if sim is not None and not sim.servo_power and self.fail is None:
                    sim.set_servo_power(True)
            elif a == Action.DISARM:
                self.toasts.push("Disarmed · sitting down", (150, 164, 178), 2.2, key="arm")
                self.sound.event("disarm")
            elif a == Action.ESTOP:
                self.arm_at = None
                self.toasts.push("E-STOP · servos released", (232, 84, 76), 3.0, key="arm")
                self.sound.event("estop")
                self._rumble("estop")
            elif a in (Action.MODE_AUTO, Action.MODE_MANUAL):
                self.mode_auto = a == Action.MODE_AUTO
                if self.mode_auto:
                    self.toasts.push("AUTONOMOUS · IR obstacle avoidance", (88, 186, 236), 2.6, key="mode")
                    self.sound.event("mode_auto")
                else:
                    self.toasts.push("MANUAL · you drive", (212, 166, 74), 2.6, key="mode")
                    self.sound.event("mode_manual")
                self._rumble("mode")
            elif a == Action.CYCLE_CAMERA:
                self.rig.cycle()
                self.toasts.push(MODE_LABELS.get(self.rig.mode, self.rig.mode), (240, 244, 248), 1.6, key="cam")
            elif a == Action.FPV:
                self.rig.set_mode("chase" if self.rig.mode == "fpv" else "fpv")
                self.toasts.push(MODE_LABELS.get(self.rig.mode, self.rig.mode), (240, 244, 248), 1.6, key="cam")
            elif a == Action.TOGGLE_PID:
                if sim is not None:
                    on = not sim.controller.heading_pid_enabled
                    sim.set_pid_enabled(on)
                    if on:
                        self.toasts.push("Heading PID ON · heading hold restored", (76, 205, 138), 2.8, key="pid")
                        self.sound.event("pid_on")
                    else:
                        self.toasts.push("Heading PID OFF · watch the drift", (242, 182, 64), 3.5, key="pid")
                        self.sound.event("pid_off")
            elif a == Action.TOGGLE_IR_OVERLAY:
                v = not bool(_get(self.settings, "show_ir_overlay", True))
                _set(self.settings, "show_ir_overlay", v)
                self.toasts.push(f"IR beam overlay {'on' if v else 'off'}", (240, 244, 248), 1.6, key="ir")
            elif a == Action.TOGGLE_HUD:
                _set(self.settings, "show_hud", not bool(_get(self.settings, "show_hud", True)))
            elif a == Action.RESET_ROBOT:
                self.reset_robot()
            elif a == Action.PAUSE:
                self.open_menu()
            elif a == Action.SCREENSHOT:
                self.screenshot()
            elif a == Action.TOGGLE_RECORD:
                self.toggle_record()
            elif a == Action.TOGGLE_FULLSCREEN:
                self.toggle_fullscreen()
            elif a == Action.SPEED_CHANGED:
                if self.fail is not None:
                    self._timelapse_step(+1 if self.mapper.speed_level > self._speed_before else -1)
                    self.mapper.set_speed_level(self._speed_before)
                else:
                    self.toasts.push(f"Speed level {self.mapper.speed_level}/5", (240, 244, 248), 1.4, key="speed")
            elif a == Action.HEIGHT_CHANGED:
                self.toasts.push(f"Body height {self.mapper.pot2}/255", (240, 244, 248), 1.4, key="height")
            elif a == Action.PAD_CONNECTED:
                name = getattr(self._last_pad, "label", "") or "Controller"
                self.toasts.push(f"{name} connected", (76, 205, 138), 2.5, key="pad")
                self.ctl_overlay.show_hints()
            elif a == Action.PAD_DISCONNECTED:
                self.toasts.push("Controller disconnected · keyboard active", (242, 182, 64), 3.0, key="pad")

    def reset_robot(self) -> None:
        if self.sim is None:
            return
        self._stop_failure_demo(quiet=True)
        self.sim.reset()
        self._reset_systems()
        self.q_prev = self.sim.data.qpos.copy()
        self.q_cur = self.sim.data.qpos.copy()
        self.tel = self.sim.last_tel
        self.mapper.reset(armed=False, auto=self.mode_auto)
        self.thermal = self._make_thermal()
        self._reset_run_state()
        self.sound.reset_robot()
        self.rig.reset()
        self.toasts.push("Robot reset to spawn", (240, 244, 248), 2.0, key="reset")
        self.resets += 1
        self._boot_prompt()

    # ------------------------------------------------------------------ HUD pages
    def set_page(self, idx: int, toast: bool = True) -> None:
        idx = int(idx) % len(PAGE_NAMES)
        if idx == self.page:
            return
        self.page = idx
        _set(self.settings, "hud_page", PAGE_NAMES[idx])
        if PAGE_NAMES[idx] not in self.pages_seen:
            self.pages_seen.append(PAGE_NAMES[idx])
        self._side_t = -1.0
        self.sound.ui("move")

    def cycle_page(self, d: int = 1) -> None:
        self.set_page(self.page + d)

    def _page_input(self, pad, actions, key_events):
        """VIEW/BACK tap = next page, hold 1 s = reset robot; Tab / Shift+Tab; Enter = offer."""
        from ..input import Action
        pg = self.pg
        now = time.perf_counter()
        held = bool(((getattr(pad, "buttons", None) or {}).get("BACK"))) if pad is not None else False
        if held and self._back_t0 is None:
            self._back_t0, self._back_fired = now, False
        elif held and not self._back_fired and self._back_t0 is not None and now - self._back_t0 >= BACK_HOLD_S:
            self._back_fired = True
            self._rumble("mode")
            self.reset_robot()
        elif not held and self._back_t0 is not None:
            if not self._back_fired:
                self.cycle_page(+1)
            self._back_t0 = None
        if pad is not None and "BACK" in (getattr(pad, "pressed", None) or ()):
            actions = [a for a in actions if a != Action.RESET_ROBOT]     # BACK is the page button now
        for ev in key_events:
            if ev.type != pg.KEYDOWN:
                continue
            if ev.key == pg.K_TAB:
                self.cycle_page(-1 if (ev.mod & pg.KMOD_SHIFT) else +1)
            elif ev.key in (pg.K_RETURN, pg.K_KP_ENTER) and self._offer_kind:
                self._accept_offer()
        return actions

    def back_hold_frac(self) -> float:
        if self._back_t0 is None or self._back_fired:
            return 0.0
        el = time.perf_counter() - self._back_t0
        return 0.0 if el < 0.25 else min(1.0, el / BACK_HOLD_S)

    def _accept_offer(self) -> None:
        kind, self._offer_kind = self._offer_kind, None
        self.sound.ui("select")
        if kind == "systems":
            self.enable_systems()
        elif kind == "mk2":
            self.load_mk2()

    def _reload_robot(self, cfg, message: str) -> None:
        """Reload the current world with another robot config (keeps world, page, camera)."""
        if self.loader is not None:
            return
        self.cfg = cfg
        self._pending_toast = message
        self.change_world(self.world_id)

    def enable_systems(self) -> None:
        """Reload with ``hardware.systems = true`` (actuators, power tree, thermal network),
        keeping the MG995 actuator."""
        if self.sim is None or self.sim.systems is not None:
            return
        cfg = self.cfg.copy()
        hw = dict(getattr(cfg, "hardware", None) or {})
        hw["systems"] = True
        hw.setdefault("couple_physics", True)
        hw.setdefault("actuator", "MG995")
        hw.setdefault("enclosure", _get(self.settings, "enclosure", "enclosed"))
        cfg.hardware = hw
        self._reload_robot(cfg, "Systems model enabled · MG995 actuators, power tree, thermal network")

    def load_mk2(self) -> None:
        """Reload with the Hexapod Mk2 payload (virtual prototype, simulated sensor suite)."""
        from ..config import RobotConfig
        from ..paths import configs_dir
        try:
            cfg = RobotConfig.load(str(configs_dir() / MK2_CONFIG))
        except Exception as e:
            self.error(f"Mk2 config failed: {e}")
            self.toasts.push("Mk2 payload unavailable (config missing)", (232, 84, 76), 3.5)
            return
        if self.sim is not None and self.sim.systems is not None:      # keep the systems model on
            hw = dict(getattr(cfg, "hardware", None) or {})
            for k, v in (getattr(self.cfg, "hardware", None) or {}).items():
                if k in ("systems", "couple_physics", "actuator", "pwm_hz", "enclosure", "time_scale_thermal"):
                    hw[k] = v
            cfg.hardware = hw
        self._reload_robot(cfg, "Mk2 payload loaded · virtual prototype, simulated sensors")

    def _render_vision(self) -> None:
        """Camera sensors of the Mk2 payload, only while the Sensors page shows them."""
        sim = self.sim
        if sim is None or sim.sensors is None or PAGE_NAMES[self.page] != "sensors":
            return
        if not any(getattr(sn, "VISION", False) for sn in sim.sensors.sensors):
            return
        t0 = time.perf_counter()
        try:
            if self.vision is None:
                from ..sensors.vision import VisionContext
                self.vision = VisionContext()
            n = sim.sensors.render_vision(self.vision, max_sensors=1)
            if n:
                for v in list(getattr(self.vision, "_views", {}).values()):
                    if v is not None and id(v) not in self._vision_views:
                        apply_shadow_policy(v, sim.model)
                        self._vision_views.add(id(v))
                self.timing["vision"].append((time.perf_counter() - t0) * 1e3)
        except Exception as e:
            self.error(f"vision sensors failed: {e}")

    # ------------------------------------------------------------------ failure scenario
    def _systems_enclosure(self, enclosure: str) -> None:
        """Rebuild the RobotSystems thermal network for another enclosure (fan re-run)."""
        sy = self.sim.systems if self.sim is not None else None
        if sy is None:
            return
        from ..systems.robot_systems import make_thermal
        sy.hw["enclosure"] = enclosure
        try:
            sy.thermal, _ = make_thermal(sy.thermal_spec())
        except Exception as e:
            self.error(f"systems thermal rebuild failed: {e}")

    def _reset_systems(self) -> None:
        sy = self.sim.systems if self.sim is not None else None
        if sy is None:
            return
        try:
            sy.reset()
        except Exception as e:
            self.error(f"systems reset failed: {e}")

    def start_failure_demo(self, enclosure: str = "enclosed", factor: Optional[float] = None) -> None:
        """Failure scenario: walk in AUTO with accelerated thermal time until the servo
        regulator fails. Uses the RobotSystems thermal network when the robot has a systems
        profile, otherwise the lumped BuckThermal model."""
        from ..thermal import BUCK_ENCLOSURES
        if self.sim is None:
            return
        self.menu.close()
        self.dialog = None
        self.sound.resume()
        f = float(factor or _get(self.settings, "failure_timelapse", 10) or 10)
        self.sim.reset()
        sy = self.sim.systems
        if sy is not None:
            # the 44-node network heats the buck more slowly than the lumped estimate (~110
            # model minutes in the closed shell): start at x60 or faster so it fits a walkthrough
            f = max(f, 60.0) if factor is None else f
            if not hasattr(self, "_sys_time_scale0"):
                self._sys_time_scale0 = float(sy.time_scale_thermal)
            self._systems_enclosure(enclosure)
            self._reset_systems()
            sy.time_scale_thermal = f
        self.sim.set_servo_power(True)
        self.q_prev = self.sim.data.qpos.copy()
        self.q_cur = self.sim.data.qpos.copy()
        self.tel = self.sim.last_tel
        self.mode_auto = True
        self.mapper.reset(armed=False, auto=True)
        self._reset_run_state()
        self.sound.reset_robot()
        self.thermal = self._make_thermal(enclosure)
        self.fail = FailureScenario(enclosure, f)
        self.fail.systems = sy is not None
        self.fail.hist.append((0.0, self.thermal.temp_c))
        self.arm_at = time.perf_counter() + 1.5
        lab = BUCK_ENCLOSURES.get(enclosure, {}).get("label", enclosure)
        model = "RobotSystems thermal network" if sy is not None else "buck thermal model"
        self.toasts.clear("armhint")
        self.toasts.push(f"Failure scenario · {lab} · ×{f:.0f} accelerated time ({model}, estimate)", (232, 84, 76),
                         4.5, key="fail")
        if self.rig is not None and self.rig.mode in ("fpv", "top"):
            self.rig.set_mode("chase")

    def _stop_failure_demo(self, quiet: bool = False) -> None:
        if self.fail is None:
            return
        self.fail = None
        self.dialog = None
        sy = self.sim.systems if self.sim is not None else None
        if sy is not None:
            sy.time_scale_thermal = float(getattr(self, "_sys_time_scale0", 1.0))
            self._systems_enclosure(_get(self.settings, "enclosure", "enclosed"))
            self._reset_systems()
        if self.sim is not None:
            self.sim.set_servo_power(True)
        self.thermal = self._make_thermal()
        if not quiet:
            self.toasts.push("Failure scenario ended", (240, 244, 248), 2.0, key="fail")

    def _timelapse_step(self, d: int) -> None:
        if self.fail is None:
            return
        steps = list(TIMELAPSE_STEPS)
        cur = min(range(len(steps)), key=lambda i: abs(steps[i] - self.fail.factor))
        nxt = max(0, min(len(steps) - 1, cur + d))
        self.fail.factor = float(steps[nxt])
        if self.fail.systems and self.sim is not None and self.sim.systems is not None:
            self.sim.systems.time_scale_thermal = self.fail.factor
        self.toasts.push(f"Thermal time ×{self.fail.factor:.0f} (accelerated)", (240, 244, 248), 1.6, key="tl")

    def _failure_tick(self, tel) -> None:
        fd = self.fail
        bt = self.thermal
        if tel.state == "ACTIVE" and self.sim.servo_power:   # running means while walking (tau 4 s sim time)
            k = self.cfg.control_dt / 4.0
            if fd.i_avg < 1e-6:
                fd.i_avg, fd.p_avg = float(tel.servo_current_a), float(bt.p_loss_w)
            fd.i_avg += (float(tel.servo_current_a) - fd.i_avg) * k
            fd.p_avg = getattr(fd, "p_avg", bt.p_loss_w) + (float(bt.p_loss_w) - getattr(fd, "p_avg", bt.p_loss_w)) * k
        if not fd.hist or bt.t_s - fd.hist[-1][0] >= max(1.0, 0.02 * fd.factor):
            fd.hist.append((bt.t_s, bt.temp_c))
        now = time.perf_counter()
        if now >= fd.next_pred and fd.failed_wall is None and tel.state == "ACTIVE":
            fd.next_pred = now + 0.5
            try:
                i = max(fd.i_avg, 0.1)
                fd.ttf_s = bt.time_to_fail_s(i, 6.0)
                fd.steady_c = bt.steady_state_c(i, 6.0)[0]
            except Exception:
                pass
            if not math.isfinite(fd.ttf_s) and not fd.safe_toast and bt.t_s > 600 and fd.steady_c is not None:
                fd.safe_toast = True
                self.toasts.push(f"Stays safe · steady ≈ {fd.steady_c:.0f} °C (model estimate)", (76, 205, 138), 4.0)
        if bt.failed and fd.failed_wall is None:
            fd.failed_wall = now
            fd.i_fail = fd.i_avg
            fd.p_fail = getattr(fd, "p_avg", bt.p_loss_w)
            fd.peak_c = bt.peak_c
            fd.z_before = float(tel.z) if getattr(tel, "z", None) is not None else None
            if self.sim.servo_power:                # RobotSystems with couple_physics already cut the rail
                self.sim.set_servo_power(False)
            self.sound.event("failure")
            self._rumble("estop")
            name = getattr(bt, "regulator_name", "BUCK CONVERTER")
            self.toasts.push(f"{str(name).upper()} FAILED · servo rail lost", (232, 84, 76), 4.0, key="fail")
        if fd.failed_wall is not None and not fd.dialog_shown and now - fd.failed_wall > 2.2:
            fd.dialog_shown = True
            fd.z_after = float(getattr(self.tel, "z", 0.0)) if self.tel is not None else None
            self._show_failure_dialog()

    def _show_failure_dialog(self) -> None:
        from .overlay import AlertDialog, draw_temp_chart
        fd, bt = self.fail, self.thermal
        peak = getattr(fd, "peak_c", bt.peak_c)
        i_w = getattr(fd, "i_fail", fd.i_avg)
        p_w = getattr(fd, "p_fail", bt.p_loss_w)
        t_fail = float(getattr(bt, "t_fail_c", 120.0))
        z0, z1 = getattr(fd, "z_before", None), getattr(fd, "z_after", None)
        sag = ""
        if z0 is not None and z1 is not None and z0 > 0.02:
            sag = f" (body {z0 * 1000:.0f} → {z1 * 1000:.0f} mm in about 2 s)"
        model = ("RobotSystems thermal network: 44 lumped nodes, typical parameters" if fd.systems
                 else "lumped 2-node RC model, typical parameters")
        lines = [
            f"The SZBK 20 A buck converter reached {peak:.0f} °C inside the closed 3D-printed shell "
            f"(failure threshold {t_fail:.0f} °C) after {bt.failed_at_s / 60:.0f} min of walking (model time).",
            f"Walking draws about {i_w:.1f} A from the 6 V servo rail. The converter turns ~{p_w:.1f} W into heat, "
            "and the logic and coxa servos add more, but with no airflow the heat stays inside the shell.",
            "When the buck fails the servo rail collapses: all 18 MG995 servos lose torque and the robot sags "
            f"onto its splayed legs{sag}. This is what happened to the real hexapod.",
            "",
            "**Fixes: vents + 30 mm fan · buck outside the shell · two bucks · CC limit ~12 A · NTC + firmware derate",
        ]
        self.dialog = AlertDialog("Buck converter failed · servo rail lost (simulated)", lines,
                                  [("fan", "Re-run with vents + 30 mm fan"), ("continue", "Keep watching"),
                                   ("end", "End scenario")],
                                  footer=f"MODEL ESTIMATE ({model}), not a measurement. "
                                         f"Accelerated thermal time ×{fd.factor:.0f}.")
        hist = list(fd.hist)
        self._dialog_extra = lambda r: draw_temp_chart(self.screen, self.tc, r, self.hud.s, hist, t_fail=t_fail)
        self.sound.event("warning")

    def dialog_action(self, key: Optional[str]) -> None:
        if key is None:
            return
        self.sound.ui("select")
        if key == "fan":
            self.start_failure_demo("fan", factor=self.fail.factor if self.fail else None)
        elif key == "continue":
            self.dialog = None
        elif key == "end":
            self.dialog = None
            self._stop_failure_demo()
            self.reset_robot()

    # ------------------------------------------------------------------ menu
    def open_menu(self) -> None:
        from .overlay import MenuPage, make_backdrop
        self.menu.close()
        self.menu.backdrop = make_backdrop(self.screen)
        self.menu.t_open = time.perf_counter()
        self.menu.push(self._page_main())
        self.sound.pause()
        self.sound.ui("select")
        self.sim_paused_at = time.perf_counter()

    def close_menu(self) -> None:
        self.menu.close()
        self.sound.resume()
        self.last_wall = time.perf_counter()
        self.acc = 0.0

    def _page_main(self):
        from .overlay import MenuItem, MenuPage
        S = self.settings
        rec = self.recorder is not None
        items = [
            MenuItem("Resume", key="resume"),
            MenuItem("Change world", "page", key="worlds", hint="Load another simulated test environment"),
            MenuItem("Mode", "choice", key="mode", get=lambda: "auto" if self.mode_auto else "manual",
                     options=(("manual", "Manual"), ("auto", "Autonomous")), hint="Same as the MODE switch (X)"),
            MenuItem("Camera", "choice", key="camera", get=lambda: self.rig.mode, options=CAMERA_CHOICES),
            MenuItem("Quality", "choice", key="quality", get=lambda: _get(S, "quality", "high"),
                     options=QUALITY_CHOICES, hint="Ultra = native resolution + all effects"),
            MenuItem("HUD page", "choice", key="hud_page", get=lambda: PAGE_NAMES[self.page],
                     options=(("drive", "Drive"), ("sensors", "Sensors"), ("systems", "Systems")),
                     hint="Tap VIEW / BACK or press Tab in the simulation"),
            MenuItem("Display & overlays", "page", key="display"),
            MenuItem("Sound", "page", key="sound"),
            MenuItem("Failure scenario: buck overheating", key="failure",
                     hint=("RobotSystems thermal network, accelerated time (model estimate) until the servo rail is lost"
                           if self.sim is not None and self.sim.systems is not None else
                           "Accelerated buck thermal model (estimate) until the servo rail is lost")),
            MenuItem("Stop recording" if rec else "Record video", key="record",
                     hint=f"MP4 into {self._captures_dir()}"),
            MenuItem("Reset robot", key="restart", hint="Back to the spawn point · also: hold VIEW / BACK for 1 s, or R"),
            MenuItem("Controls & help", "page", key="help"),
            MenuItem("Main menu", key="menu"),
            MenuItem("Quit", key="quit", danger=True),
        ]
        extra = []
        if self.sim is not None and self.sim.systems is None:
            extra.append(MenuItem("Enable systems model", key="enable_systems",
                                  hint="Reload this robot with actuators, power tree and thermal network (MG995 kept)"))
        if self.sim is not None and self.sim.sensors is None:
            extra.append(MenuItem("Load Mk2 payload (virtual prototype)", key="load_mk2",
                                  hint="Hexapod Mk2: the as-built robot plus the simulated sensor suite"))
        at = 9
        for it in extra:
            items.insert(at, it)
            at += 1
        if self.fail is not None:
            items.insert(at, MenuItem("End failure scenario", key="end_failure"))
        return MenuPage("Paused", items, subtitle=f"{self.session.title if self.session else ''} · "
                                                 f"{'Autonomous' if self.mode_auto else 'Manual'} · simulation")

    def _page_worlds(self):
        from .. import worlds
        from .overlay import MenuItem, MenuPage
        items = []
        for w in worlds.list_worlds():
            items.append(MenuItem(w.title + ("   (current)" if w.id == self.world_id else ""), key="world:" + w.id,
                                  hint=w.tagline))
        errs = worlds.errors()
        if errs:
            items.append(MenuItem(f"{len(errs)} world module(s) failed to load", "info", enabled=False))
        return MenuPage("Change world", items, subtitle="Simulated test environments")

    def _page_display(self):
        from .overlay import MenuItem, MenuPage
        S = self.settings
        g = lambda k: (lambda: bool(_get(S, k, True)))  # noqa: E731
        return MenuPage("Display", [
            MenuItem("HUD", "toggle", key="show_hud", get=g("show_hud"), hint="LS click / H"),
            MenuItem("IR beams + trail", "toggle", key="show_ir_overlay", get=g("show_ir_overlay"), hint="RB / I"),
            MenuItem("Minimap", "toggle", key="show_minimap", get=g("show_minimap")),
            MenuItem("Controller overlay", "toggle", key="show_controller_overlay", get=g("show_controller_overlay")),
            MenuItem("Anime ink outlines", "toggle", key="ink_outlines",
                     get=lambda: bool(_get(S, "ink_outlines", False)), hint="Depth-based silhouette lines (costs ~6-15 ms)"),
            MenuItem("Fullscreen", "toggle", key="fullscreen", get=lambda: self._is_fullscreen(), hint="F11"),
            MenuItem("Buck enclosure", "choice", key="enclosure", get=lambda: _get(S, "enclosure", "enclosed"),
                     options=(("enclosed", "Closed shell (as built)"), ("vented", "Vents"), ("fan", "Vents + 30 mm fan")),
                     hint="Thermal model used by the HUD (model estimate)"),
        ], subtitle="Overlays and graphics")

    def _page_sound(self):
        from .overlay import MenuItem, MenuPage
        S = self.settings
        return MenuPage("Sound", [
            MenuItem("Sound", "toggle", key="sound", get=lambda: bool(_get(S, "sound", True))),
            MenuItem("Master volume", "slider", key="master_volume", get=lambda: float(_get(S, "master_volume", 0.8))),
            MenuItem("Effects", "slider", key="sfx_volume", get=lambda: float(_get(S, "sfx_volume", 1.0))),
            MenuItem("Ambience", "slider", key="ambient_volume", get=lambda: float(_get(S, "ambient_volume", 0.6))),
            MenuItem(f"Audio: {self.sound.status}", "info", enabled=False),
        ], subtitle="Procedurally synthesised sound effects")

    def _page_help(self):
        from .overlay import MenuItem, MenuPage
        return MenuPage("Controls", [MenuItem("Back", key="back")],
                        subtitle="The gamepad maps 1:1 onto the robot's NRF24 remote")

    def _menu_action(self, key: str) -> None:
        if key == "resume":
            self.close_menu()
        elif key == "back":
            self.menu.pop()
        elif key == "worlds":
            self.menu.push(self._page_worlds())
        elif key == "display":
            self.menu.push(self._page_display())
        elif key == "sound":
            self.menu.push(self._page_sound())
        elif key == "help":
            self.menu.push(self._page_help())
        elif key.startswith("world:"):
            wid = key.split(":", 1)[1]
            if wid == self.world_id:
                self.close_menu()
            else:
                _set(self.settings, "last_world", wid)
                self.change_world(wid)
        elif key == "failure":
            self.close_menu()
            self.start_failure_demo("enclosed")
        elif key == "enable_systems":
            self.close_menu()
            self.enable_systems()
        elif key == "load_mk2":
            self.close_menu()
            self.load_mk2()
        elif key == "end_failure":
            self.close_menu()
            self._stop_failure_demo()
        elif key == "record":
            self.close_menu()
            self.toggle_record()
        elif key == "restart":
            self.close_menu()
            self.reset_robot()
        elif key == "menu":
            self.result = "menu"
        elif key == "quit":
            self.result = "quit"

    def _menu_change(self, key: str, value) -> None:
        S = self.settings
        if key == "mode":
            want = value == "auto"
            if want != self.mode_auto:
                self.mapper.set_auto(want)
                from ..input import Action
                self._handle_actions([Action.MODE_AUTO if want else Action.MODE_MANUAL])
            _set(S, "last_mode", value)
        elif key == "camera":
            self.rig.set_mode(value)
            _set(S, "camera", value)
        elif key == "hud_page":
            if value in PAGE_NAMES:
                self.set_page(PAGE_NAMES.index(value), toast=False)
            return
        elif key == "quality":
            _set(S, "quality", value)
            self._apply_quality()
        elif key == "fullscreen":
            if bool(value) != self._is_fullscreen():
                self.toggle_fullscreen()
                from .overlay import make_backdrop
                self.menu.backdrop = make_backdrop(self.screen)
        elif key == "ink_outlines":
            _set(S, key, bool(value))
            if self.view is not None:
                self.view.outline = bool(value)
        elif key == "enclosure":
            _set(S, key, value)
            if self.fail is None and self.sim is not None and self.sim.systems is not None:
                self._systems_enclosure(value)
            if self.fail is None:
                t = self.thermal.temp_c
                self.thermal = self._make_thermal(value)
                try:
                    self.thermal.reset(t)
                except Exception:
                    pass
        elif key == "sound":
            _set(S, key, bool(value))
            self.sound.enabled = True
        else:
            _set(S, key, value)
        _save(S)

    def _quality_preset(self):
        """The quality preset from settings, with ``render_scale`` (0.5..1) applied on top."""
        from ..render import get_preset
        p = get_preset(_get(self.settings, "quality", "high"))
        try:
            rs = float(_get(self.settings, "render_scale", 1.0) or 1.0)
        except (TypeError, ValueError):
            rs = 1.0
        rs = max(0.5, min(1.0, rs))
        return p.with_(scale=p.scale * rs) if rs < 0.999 else p

    def _apply_quality(self) -> None:
        from ..render import make_view
        q = _get(self.settings, "quality", "high")
        v = self.view
        if v is None or self.session is None:
            return
        want_classic = q == "classic"
        if (v.backend == "classic") != want_classic:
            w, h = self.screen.get_size()
            try:
                v.close()
            except Exception:
                pass
            self.view = make_view(self.session.model, w, h, self._quality_preset(),
                                  outline=bool(_get(self.settings, "ink_outlines", False)), warmup_data=self.rd)
        else:
            v.set_quality(self._quality_preset())
        apply_shadow_policy(self.view, self.session.model)
        self.toasts.push(f"Quality: {dict(QUALITY_CHOICES).get(q, q)} · {self.view.backend}", (240, 244, 248), 2.0, key="q")

    def _captures_dir(self) -> Path:
        try:
            from ..paths import captures_dir
            return captures_dir()
        except Exception:
            p = Path.cwd() / "captures"
            p.mkdir(exist_ok=True)
            return p

    # ------------------------------------------------------------------ captures
    def screenshot(self, tag: str = "", smoke: bool = False) -> Optional[Path]:
        cam = self.rig.mode if self.rig else "cam"
        if smoke and self.smoke is not None and self.smoke.shot_dir is not None:
            d = self.smoke.shot_dir
            name = f"{self.world_id}_{cam}_{tag or 'shot'}.png"
        else:
            d = self._captures_dir()
            name = f"twinforge_{self.world_id}_{cam}_{time.strftime('%Y%m%d_%H%M%S')}.png"
        path = d / name
        self._shot_threads.append(_save_png_async(self.screen, path))
        self.shots.append(str(path))
        if not smoke:
            self.sound.ui("screenshot")
            self.toasts.push(f"Screenshot saved · {name}", (240, 244, 248), 2.5, key="shot")
        return path

    def toggle_record(self) -> None:
        if self.recorder is not None:
            r = self.recorder
            self.recorder = None
            r.close()
            self.sound.ui("record_stop")
            self.toasts.push(f"Recording saved · {r.path.name} ({r.seconds:.0f} s)", (240, 244, 248), 3.0, key="rec")
            self.shots.append(str(r.path))
            return
        try:
            w, h = self.screen.get_size()
            k = min(1.0, 1920.0 / w)
            size = (int(w * k) // 2 * 2, int(h * k) // 2 * 2)
            path = self._captures_dir() / f"twinforge_{self.world_id}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
            self.recorder = Recorder(path, size)
            self.sound.ui("record_start")
            self.toasts.push("Recording started (F9 to stop)", (232, 84, 76), 2.5, key="rec")
        except Exception as e:
            self.error(f"recording failed: {e}")
            self.toasts.push("Recording unavailable (ffmpeg)", (232, 84, 76), 3.0, key="rec")

    # ------------------------------------------------------------------ window
    def _is_fullscreen(self) -> bool:
        try:
            return bool(self.screen.get_flags() & self.pg.FULLSCREEN)
        except Exception:
            return False

    def toggle_fullscreen(self) -> None:
        pg = self.pg
        if self._is_fullscreen():
            self.screen = pg.display.set_mode(self.windowed_size, pg.RESIZABLE)
            _set(self.settings, "fullscreen", False)
        else:
            self.windowed_size = self.screen.get_size()
            self.screen = pg.display.set_mode((0, 0), pg.FULLSCREEN)
            _set(self.settings, "fullscreen", True)
        self._apply_size(self.screen.get_size())

    def _apply_size(self, size) -> None:
        if self.view is not None and tuple(size) != tuple(self.view.size):
            self.view.resize(*size)

    # ------------------------------------------------------------------ physics
    def _physics(self, cmd) -> int:
        now = time.perf_counter()
        wall_dt = min(0.25, now - self.last_wall)
        self.last_wall = now
        DT = self.cfg.control_dt
        self.acc += wall_dt
        n = 0
        sim = self.sim
        while self.acc >= DT and n < MAX_TICKS_PER_FRAME:
            self.q_prev[:] = self.q_cur
            tel = sim.step(cmd)
            self.q_cur[:] = sim.data.qpos
            self.acc -= DT
            n += 1
            self._after_tick(tel)
        self.behind = False
        if self.acc >= DT:                        # could not keep up: drop the backlog
            self.behind = True
            self.acc = DT * 0.999
        self.rtf_win.append((now, sim.t))
        while len(self.rtf_win) > 2 and now - self.rtf_win[0][0] > 1.5:
            self.rtf_win.popleft()
        if len(self.rtf_win) > 10:
            (w0, s0), (w1, s1) = self.rtf_win[0], self.rtf_win[-1]
            if w1 - w0 > 0.3:
                self.rtf = (s1 - s0) / (w1 - w0)
        return n

    def _after_tick(self, tel) -> None:
        sim = self.sim
        self.tel = tel
        DT = self.cfg.control_dt
        factor = self.fail.factor if self.fail is not None else 1.0
        cur = tel.servo_current_a if sim.servo_power else 0.0
        try:
            self.thermal.step(cur, 6.0, DT * factor, v_in_v=max(9.0, float(tel.vbat)) if tel.vbat > 1 else None)
        except Exception as e:
            self.error(f"thermal step failed: {e}")
        if self.fail is not None:
            self._failure_tick(tel)
        elif self.thermal.status in ("CRITICAL", "FAILED") and self.buck_warned != self.thermal.status:
            self.buck_warned = self.thermal.status
            self.toasts.push(f"Buck converter {self.thermal.status} ({self.thermal.temp_c:.0f} °C, model estimate)",
                             (232, 84, 76), 4.0, key="buck")
            self.sound.event("warning")
        self.err_hist.append((tel.t, float(tel.err)))
        # trail
        if tel.state != "OFF" or self.trail:
            x, y = float(tel.x), float(tel.y)
            if not self.trail_xy or (x - self.trail_xy[-1][0]) ** 2 + (y - self.trail_xy[-1][1]) ** 2 > 0.02 ** 2:
                z = self.session.ground_height(x, y) + 0.006
                self.trail.append((x, y, z))
                self.trail_xy.append((x, y))
                if len(self.trail) > 4000:
                    del self.trail[:500]
                    del self.trail_xy[:500]
        # sound: footsteps + bumps
        try:
            feet = sim.data.site_xpos[sim.info.foot_site_id]
        except Exception:
            feet = None
        self.sound.on_tick(tel, sim, feet)
        # IR events
        ir = bool(tel.irL or tel.irR)
        if ir and not self.prev_ir and tel.state == "ACTIVE":
            self.sound.ir(True)
            self._rumble("ir_detect")
        elif not ir:
            self.sound.ir(False)
        self.prev_ir = ir
        # AUTO manoeuvre toasts
        if tel.auto_state != self.prev_auto_state and self.mode_auto and tel.state == "ACTIVE":
            d = abs(_wrap180(float(tel.target) - float(tel.yaw_est)))
            if tel.auto_state == "TURN" and self.prev_auto_state == "FWD":
                if tel.irL and not tel.irR:
                    self.toasts.push(f"Obstacle LEFT → turning right {d:.0f}°", (242, 182, 64), 2.6, key="auto")
                elif tel.irR and not tel.irL:
                    self.toasts.push(f"Obstacle RIGHT → turning left {d:.0f}°", (242, 182, 64), 2.6, key="auto")
                else:
                    self.toasts.push(f"Obstacle → turning {d:.0f}°", (242, 182, 64), 2.6, key="auto")
            elif tel.auto_state == "BACKUP":
                self.toasts.push("Obstacle on BOTH sides → backing up", (240, 132, 60), 2.6, key="auto")
        self.prev_auto_state = tel.auto_state
        # contact episodes -> rumble
        if tel.contact_episodes > self.prev_episodes:
            self._rumble("contact")
        self.prev_episodes = tel.contact_episodes
        if tel.state == "ACTIVE" and self.prev_state != "ACTIVE":
            self.toasts.clear("armhint")
        self.prev_state = tel.state
        self.peak_tilt = max(self.peak_tilt, abs(float(tel.roll_true)), abs(float(tel.pitch_true))) \
            if sim.servo_power else self.peak_tilt

    # ------------------------------------------------------------------ rendering
    def _robot_pose(self):
        rd = self.rd
        tid = self.sim.info.torso_body_id
        p = rd.xpos[tid].copy()
        R = rd.xmat[tid]
        yaw = math.atan2(R[3], R[0])
        return p, yaw

    def _prepare_pose(self) -> None:
        """Blend the last two physics states into the render-only MjData (main thread)."""
        import mujoco
        DT = self.cfg.control_dt
        self.interp.blend(self.q_prev, self.q_cur, self.acc / DT, self.rd.qpos)
        mujoco.mj_kinematics(self.sim.model, self.rd)
        mujoco.mj_camlight(self.sim.model, self.rd)  # mj_kinematics does not place lights (sun direction)

    def _render_3d(self, dt: float) -> None:
        """Camera rig + Filament render + blit. Touches only the render MjData, so the
        physics worker can step ``sim.data`` at the same time (Filament releases the GIL)."""
        from ..render import blit_to_surface
        t0 = time.perf_counter()
        pos, yaw = self._robot_pose()
        cam_in = self.mapper.camera
        inputs = {"orbit_dy": float(cam_in.get("tilt", 0.0)),
                  "mouse_drag": (float(cam_in.get("orbit_dx", 0.0)), float(cam_in.get("orbit_dy", 0.0))),
                  "zoom": float(cam_in.get("zoom", 0.0))}
        cam = self.rig.update(dt, pos, yaw, inputs)
        # side pages: shift the lens so the robot sits in the middle of the free left area
        target = 1.0 if self.page else 0.0
        self._shift += (target - self._shift) * min(1.0, dt * 9.0)
        if abs(self._shift - target) < 1e-3:
            self._shift = target
        g = None
        if self._shift > 1e-3 and getattr(self.view, "backend", "") == "filament":
            from ..render.project import gl_camera
            from .hud import side_layout
            W, H = self.screen.get_size()
            x0 = side_layout(W, H, self.hud.s)["view"].w
            g = gl_camera(self.sim.model, self.rd, cam, fovy=self.rig.fovy, far_min=self.view.far_min)
            hw = 0.5 * g.frustum_width if g.frustum_width > 0 else 0.5 * (g.frustum_top - g.frustum_bottom) * W / H
            g.frustum_center += (W / 2.0 - x0 / 2.0) * self._shift * 2.0 * hw / W
        img = self.view.render(self.rd, cam, fovy=self.rig.fovy, glcam=g)
        blit_to_surface(img, self.screen, self.screen.get_rect())
        self._pan_glcam = self.view.last_glcam
        self._last_pos, self._last_yaw = pos, yaw
        self.timing["render"].append((time.perf_counter() - t0) * 1e3)

    def _draw_world_overlays(self) -> None:
        """Projected path trail + IR beams/cones (after the physics worker joined)."""
        from ..render import project_points, project_segment
        t1 = time.perf_counter()
        sim = self.sim
        cam = self.rig.camera
        g = self._pan_glcam
        pos = self._last_pos
        W, H = self.screen.get_size()
        if bool(_get(self.settings, "show_ir_overlay", True)) and g is not None:
            from .overlay import draw_ir_beams, draw_trail
            s = self.hud.layout(W, H)
            # trail (skip the last 15 cm so it does not draw over the robot)
            if len(self.trail) > 1:
                pts = np.asarray(self.trail[-1500:], float)
                d = np.hypot(pts[:, 0] - pos[0], pts[:, 1] - pos[1])
                tail = np.nonzero(d > 0.15)[0]
                keep = int(tail[-1]) + 1 if len(tail) else 0
                if keep > 1:
                    xy, vis = project_points(sim.model, self.rd, cam, W, H, pts[:keep], glcam=g)
                    draw_trail(self.screen, (0, 0), xy, vis, s)
            # IR beams from the interpolated sensor sites
            beams, cones = [], []
            info = sim.info
            fpv = self.rig.mode == "fpv"
            eye = np.asarray(g.pos, float)
            occl = self._shell_occluder()
            sp = SegmentProjector(g, W, H)
            for k, rays in enumerate(info.ir_ray_site_ids):
                rng = info.ir_range_m[k]
                hits = sim.ir_hits[k] if k < len(sim.ir_hits) else [-1] * len(rays)
                segs = []
                any_det = False
                for sid, hdist in zip(rays, hits):
                    p0 = self.rd.site_xpos[sid]
                    v = self.rd.site_xmat[sid].reshape(3, 3)[:, 2]
                    det = 0 <= hdist < rng
                    any_det |= det
                    L = hdist if det else rng
                    start = min(0.006, 0.8 * L)
                    # the part of the beam hidden behind the robot's own shell is drawn as
                    # an "x-ray" dotted line, the visible part solid
                    t_vis = occl(eye, p0, v, start, L) if (occl is not None and not fpv) else start
                    if t_vis > start + 1e-4:
                        sh = sp.seg(p0 + v * start, p0 + v * min(t_vis, L))
                        if sh is not None:
                            beams.append((sh[0], sh[1], "hidden-det" if det else "hidden"))
                    seg = None
                    if t_vis < L - 1e-4:
                        seg = sp.seg(p0 + v * t_vis, p0 + v * L)
                        if seg is not None:
                            beams.append((seg[0], seg[1], bool(det)))
                    full = sp.seg(p0 + v * max(start, t_vis), p0 + v * L)
                    segs.append(full)
                if len(segs) >= 2 and all(sg is not None for sg in segs) and not fpv:
                    poly = [segs[0][0]] + [sg[1] for sg in segs] + [segs[-1][0]]
                    cones.append((poly, any_det))
            draw_ir_beams(self.screen, (0, 0), beams, s, cones=cones)
        self.timing["overlay"].append((time.perf_counter() - t1) * 1e3)

    def _shell_occluder(self):
        """Occlusion test against the robot's shell (vertical cylinder in the torso frame).

        Returns ``f(eye, p0, v, t0, t1) -> t``: the ray parameter from which the IR beam
        ``p0 + v*t`` is visible from ``eye`` (beams start at the shell edge, so the hidden
        part is always the first stretch)."""
        sim = self.sim
        tb = sim.info.torso_body_id
        R = self.rd.xmat[tb].reshape(3, 3)
        c = self.rd.xpos[tb]
        r_sh, z0, z1 = 0.118, -0.024, 0.032
        ns = np.linspace(0.02, 0.98, 24)

        def hidden(eye, pts):
            # pts (N,3) world: is the sight line eye->pt blocked by the shell cylinder?
            e = R.T @ (eye - c)
            q = (pts - c) @ R
            seg = e[None, None, :] + (q[:, None, :] - e[None, None, :]) * ns[None, :, None]
            inside = (np.hypot(seg[..., 0], seg[..., 1]) < r_sh) & (seg[..., 2] > z0) & (seg[..., 2] < z1)
            return inside.any(axis=1)

        def f(eye, p0, v, t0, t1):
            ts = np.linspace(t0, t1, 14)
            h = hidden(eye, p0[None, :] + v[None, :] * ts[:, None])
            if not h.any():
                return t0
            vis = np.nonzero(~h)[0]
            if len(vis) == 0:
                return t1
            first = int(vis[0])
            return float(ts[first]) if first > 0 else t0
        return f

    def _pan_of(self, p) -> float:
        g = getattr(self, "_pan_glcam", None)
        if g is None:
            return 0.0
        from ..render import project_points
        W, H = self.screen.get_size()
        xy, vis = project_points(self.sim.model, self.rd, self.rig.camera, W, H, [p], glcam=g)
        x = xy[0, 0]
        if not np.isfinite(x):
            return 0.0
        return float(max(-1.0, min(1.0, (x / W) * 2.0 - 1.0))) * 0.8

    def _draw_hud(self, dt: float, fps: float) -> None:
        from .hud import HudState
        from ..thermal import BUCK_ENCLOSURES
        S = self.settings
        tel = self.tel
        sim = self.sim
        W, H = self.screen.get_size()
        s = self.hud.layout(W, H)
        bt = self.thermal
        page = PAGE_NAMES[self.page]
        show = bool(_get(S, "show_hud", True))
        lay = None
        if page != "drive":
            from .hud import side_layout
            lay = side_layout(W, H, s)
        if show:
            st = HudState(
                world_title=self.session.title, world_tag=self.session.tagline, mode_auto=self.mode_auto, tel=tel,
                err_hist=self.err_hist, pid_enabled=bool(sim.controller.heading_pid_enabled),
                buck_temp_c=bt.temp_c, buck_status=bt.status,
                buck_label=BUCK_ENCLOSURES.get(bt.enclosure, {}).get("short", bt.enclosure),
                buck_loss_w=bt.p_loss_w, buck_timelapse=self.fail.factor if self.fail else 1.0,
                servo_power=sim.servo_power, fps=fps, rtf=self.rtf, behind=self.behind, sim_time=sim.t - sim.boot_time,
                camera_label=self.rig.label, backend_label=self._backend_label(), speed_level=self.mapper.speed_level,
                pot2=self.mapper.pot2, ir_range_mm=float(sim.info.ir_range_m[0] * 1000) if sim.info.ir_range_m else 200.0,
            )
            if page == "drive":
                mm = self.session.minimap if bool(_get(S, "show_minimap", True)) else None
                if mm is not None:
                    pos = getattr(self, "_last_pos", (tel.x, tel.y, 0))
                    yaw = getattr(self, "_last_yaw", 0.0)
                    mm.update((pos[0], pos[1]), yaw, self.trail_xy, cam_az=self.rig.camera.azimuth + 0.0,
                              ir_hot=bool(tel.irL or tel.irR))
                self.hud.draw(self.screen, st, dt, minimap=mm, show_minimap=mm is not None)
            else:
                self.hud.draw_title(self.screen, st, s)
                self.hud.draw_stats(self.screen, st, s)
                self._draw_side_panel(lay["panel"], s)
        if page == "drive":
            self._offer_kind = None
            self._offer_rect = None
        # failure-scenario card
        bottom = H - int(22 * s)
        if self.fail is not None:
            from .overlay import draw_failure_card
            fd = self.fail
            lab = BUCK_ENCLOSURES.get(bt.enclosure, {}).get("label", bt.enclosure)
            ttl = ("FAILURE SCENARIO  ·  ROBOTSYSTEMS THERMAL NETWORK" if fd.systems
                   else "FAILURE SCENARIO  ·  BUCK CONVERTER THERMAL MODEL")
            cx = None
            if lay is not None:
                cx = lay["view"].centerx
                bottom = H - int(22 * s) - int(64 * s) - int(34 * s)
            r = draw_failure_card(self.screen, self.tc, s, temp_c=bt.temp_c, status=bt.status, enclosure_label=lab,
                                  factor=fd.factor, model_t=bt.t_s, ttf_s=fd.ttf_s, hist=fd.hist, steady_c=fd.steady_c,
                                  p_loss_w=bt.p_loss_w, failed=bt.failed, bottom=bottom, peak_c=bt.peak_c, title=ttl,
                                  t_fail=float(getattr(bt, "t_fail_c", 120.0)), cx=cx)
        elif page == "drive" and bool(_get(S, "show_controller_overlay", True)):
            pad = self._last_pad
            chip_txt = self._pad_chip(pad)
            self.ctl_overlay.draw(self.screen, self.tc, s, pad, chip_txt, self.mapper.source,
                                  keyboard_hint=self.mapper.source == "keyboard")
        self.hud.draw_watermark(self.screen, s)
        tabs_bottom = int(22 * s) + int(36 * s)
        if show:
            from .hud import draw_page_tabs
            tcx = lay["panel"].centerx if lay is not None else None
            draw_page_tabs(self.tc, self.screen, s, self.page, cx=tcx, hold=self.back_hold_frac(),
                           sensors_ok=self.sim.sensors is not None, systems_ok=self.sim.systems is not None)
        elif self.back_hold_frac() > 0:
            from .hud import draw_page_tabs
            draw_page_tabs(self.tc, self.screen, s, self.page, hold=self.back_hold_frac())
        top = tabs_bottom + int(14 * s) if (show or self.recorder is None) else int(54 * s)
        if self.recorder is not None:
            top = max(top, int(54 * s))
        if self.back_hold_frac() > 0 and lay is None:
            top += int(52 * s)
        if lay is not None and show:
            top = max(top, self.hud.rects["title"].bottom + int(14 * s))
        self.toasts.draw(self.screen, self.tc, s, top, cx=lay["view"].centerx if lay is not None else None)
        if self.recorder is not None:
            from .hud import HudState
            self.hud.draw_rec(self.screen, HudState(recording=True, rec_time=self.recorder.seconds), s, time.perf_counter())

    def _side_event(self, ev) -> bool:
        """Mouse on the side panel: offer button click, dashboard wheel paging. True = used."""
        pg = self.pg
        if PAGE_NAMES[self.page] == "drive" or not bool(_get(self.settings, "show_hud", True)):
            return False
        if ev.type == pg.MOUSEBUTTONDOWN and getattr(ev, "button", 0) == 1 and self._offer_rect is not None \
                and self._offer_rect.collidepoint(ev.pos):
            self._accept_offer()
            return True
        if self.dash is not None and PAGE_NAMES[self.page] == "sensors" and ev.type in (pg.MOUSEWHEEL,
                                                                                         pg.MOUSEBUTTONDOWN):
            from .hud import side_layout
            r = side_layout(*self.screen.get_size(), self.hud.s)["panel"]
            if r.collidepoint(pg.mouse.get_pos()):
                if ev.type == pg.MOUSEWHEEL and self.dash.pages > 1:
                    self.dash.page = (self.dash.page - (1 if ev.y > 0 else -1)) % self.dash.pages
                    self._side_t = -1.0
                return True
        return False

    def _draw_side_panel(self, r, s: float) -> None:
        """Sensors / Systems panel, redrawn into a cached surface at 20 / 8 Hz."""
        from .hud import SIDE_BG, draw_offer_card
        pg = self.pg
        page = PAGE_NAMES[self.page]
        sim = self.sim
        now = time.perf_counter()
        key = (page, r.size, id(sim))
        hz = 20.0 if page == "sensors" else 8.0
        if self._side_surf is None or self._side_surf.get_size() != r.size:
            self._side_surf = pg.Surface(r.size).convert()
            self._side_t = -1.0
        if key != self._side_key:
            self._side_t = -1.0
            self._side_key = key
        surf = self._side_surf
        offer = (page == "sensors" and sim.sensors is None) or (page == "systems" and sim.systems is None)
        if offer:                       # call-to-action card straight over a translucent panel
            from .hud import draw_panel
            draw_panel(self.screen, r, s, fill=(11, 16, 22, 150), border=(255, 255, 255, 26), radius=14)
            hint = "[Enter] or click  ·  or pause menu [START]"
            if page == "sensors":
                br = draw_offer_card(self.tc, self.screen, r, s, kicker="SENSORS  ·  NO PAYLOAD ON THIS ROBOT",
                                     title="No simulated sensor suite",
                                     lines=["The as-built hexapod carries two FC-51 IR sensors and an MPU6050 IMU; "
                                            "both are on the Drive page.",
                                            "Hexapod Mk2 is the virtual prototype with a 16-sensor payload: lidar, "
                                            "RGB, depth and thermal cameras, GNSS, 9-axis IMU, foot-force sensors "
                                            "and more."],
                                     button="Load Mk2 payload (virtual prototype)", hint=hint, icon="sensors")
                self._offer_kind, self._offer_rect = "mk2", br
            else:
                br = draw_offer_card(self.tc, self.screen, r, s, kicker="SYSTEMS  ·  NO SYSTEMS PROFILE",
                                     title="The systems model is off for this robot",
                                     lines=["Switch on the engineering-physics layer: actuator latency and torque "
                                            "limits, battery, regulators and rails, and a whole-robot thermal "
                                            "network.",
                                            "The robot reloads at its spawn point with the same MG995 servos. "
                                            "Values are typical datasheet numbers and model estimates."],
                                     button="Enable systems model", hint=hint, icon="gear")
                self._offer_kind, self._offer_rect = "systems", br
            return
        if now - self._side_t >= 1.0 / hz:
            t0 = time.perf_counter()
            self._side_t = now
            surf.fill(SIDE_BG)
            local = surf.get_rect()
            self._offer_kind, self._offer_rect = None, None
            if page == "sensors":
                if self.dash is None or self.dash.suite is not sim.sensors:
                    from ..sensors.ui import SensorDashboard
                    self.dash = SensorDashboard(sim.sensors)
                self.dash.status_text = f"world: {self.session.title}"
                self.dash.draw(surf, local, now)
            else:
                try:
                    snap = sim.systems.snapshot()
                except Exception as e:
                    snap = None
                    self.error(f"systems snapshot failed: {e}")
                from ..thermal import BUCK_ENCLOSURES
                enc = str(sim.systems.hw.get("enclosure", "enclosed"))
                self.sys_panel.draw(surf, local, snap, s, info=dict(
                    enclosure=BUCK_ENCLOSURES.get(enc, {}).get("label", enc), rail_lost=not sim.servo_power))
            self.timing["side"].append((time.perf_counter() - t0) * 1e3)
        self.screen.blit(surf, r.topleft)
        pg.draw.rect(self.screen, (52, 66, 80), r.inflate(2, 2), 1)

    def _pad_chip(self, pad) -> str:
        if pad is not None and getattr(pad, "connected", False):
            lab = getattr(pad, "label", "") or getattr(pad, "name", "Controller")
            return f"{lab} connected"
        return "No controller · keyboard active"

    def _backend_label(self) -> str:
        v = self.view
        if v is None:
            return ""
        q = dict(QUALITY_CHOICES).get(getattr(v, "quality", ""), getattr(v, "quality", ""))
        return f"{'Filament PBR' if v.backend == 'filament' else 'Classic OpenGL'} · {q}" + \
               (" · ink" if getattr(v, "outline", False) else "")

    # ------------------------------------------------------------------ main loop
    def run(self) -> str:
        pg = self.pg
        self.change_world(self.world_id)
        self._last_pad = None
        fail_frames = 0
        cap = 0
        try:
            rate = pg.display.get_current_refresh_rate() if hasattr(pg.display, "get_current_refresh_rate") else 0
            cap = int(max(60, min(240, rate or 144)))
        except Exception:
            cap = 144
        self.fps_cap = cap
        t_prev = time.perf_counter()
        self._t_start = t_prev
        prev_normal = False
        self.work_ms: List[float] = []
        self._profile = [] if os.environ.get("HEXAPOD_PROFILE") else None
        fps_ema = 60.0
        while self.result is None:
            tf0 = time.perf_counter()
            dt = min(0.1, tf0 - t_prev)
            t_prev = tf0
            try:
                self._frame(dt, fps_ema)
                fail_frames = 0
            except Exception:
                fail_frames += 1
                tb = traceback.format_exc()
                self.error("frame failed: " + tb.strip().splitlines()[-1])
                log.error(tb)
                if fail_frames > 120:
                    self.result = "menu"
            tfl = time.perf_counter()
            pg.display.flip()
            tf1 = time.perf_counter()
            self.timing["flip"].append((tf1 - tfl) * 1e3)
            if self._profile is not None:
                self._profile.append([round(tf0 - self._t_start, 4)] + [
                    round(self.timing[k][-1], 2) if self.timing[k] else 0.0
                    for k in ("physics", "render", "overlay", "hud", "flip")] + [round((tf1 - tf0) * 1e3, 2),
                                                                                round(dt * 1e3, 2)])
            normal = (self.loader is None and self.loaded_at is not None and tf0 - self.loaded_at > 1.0
                      and not self.menu.open)
            if normal and prev_normal:
                self.frame_ms.append(dt * 1e3)          # real frame interval (includes the frame-cap wait)
                self.work_ms.append((tf1 - tf0) * 1e3)
            prev_normal = normal
            if dt > 0:
                fps_ema += (1.0 / max(dt, 1e-4) - fps_ema) * 0.08
            self.timing["frame"].append((tf1 - tf0) * 1e3)
            if self.recorder is not None:
                self.recorder.capture(self.screen)
            if self.smoke is not None and self.smoke.finished:
                self.result = "quit"
            self.clock.tick(cap)
        return self.result

    def _frame(self, dt: float, fps: float) -> None:
        pg = self.pg
        events = pg.event.get()
        key_events = []
        for ev in events:
            if ev.type == pg.QUIT:
                self.result = "quit"
                return
            if self.gamepad is not None:
                try:
                    self.gamepad.process_event(ev)
                except Exception:
                    pass
            if ev.type in (pg.KEYDOWN, pg.KEYUP):
                key_events.append(ev)
                if ev.type == pg.KEYDOWN and ev.key == pg.K_F1:
                    self.ctl_overlay.show_hints()
            elif ev.type in (pg.VIDEORESIZE, getattr(pg, "WINDOWSIZECHANGED", -1)):
                self.pending_resize = (time.perf_counter(), pg.display.get_surface().get_size())
            elif not self.menu.open and self.dialog is None:
                if self._side_event(ev):
                    continue
                self.mapper.feed_mouse(ev)
        if self.pending_resize and time.perf_counter() - self.pending_resize[0] > 0.2:
            self.screen = pg.display.get_surface()
            self._apply_size(self.screen.get_size())
            self.pending_resize = None
            self.menu.backdrop = None if not self.menu.open else self.menu.backdrop
        pad = self._poll_pad()
        self._last_pad = pad
        if pad is not None and "GUIDE" in getattr(pad, "pressed", ()):
            self.ctl_overlay.show_hints()
        # ---------------- loading screen
        if self.loader is not None:
            self._loading_frame()
            self.nav.update(dt, pad, key_events)
            return
        if self.session is None:
            self.result = self.result or "menu"
            return
        # ---------------- pause menu
        if self.menu.open:
            self._back_t0 = None
            cmds = self.nav.update(dt, pad, key_events)
            self.menu.handle(cmds, events)
            if self.menu.open:
                s = self.hud.layout(*self.screen.get_size())
                self.menu.draw(self.screen, self.tc, s, header=f"{APP_NAME.upper()}  ·  SIMULATION",
                               subheader="", side=self._menu_side)
                self.hud.draw_watermark(self.screen, s)
                self.sound.update(dt, self.sim.t, self.tel, servo_power=False)
            else:
                self.close_menu() if not self.menu.stack and self.result is None and self.loader is None else None
            self.last_wall = time.perf_counter()
            return
        # ---------------- input
        if self.dialog is not None:
            self._back_t0 = None                 # a VIEW press under a dialog is not a page tap
            cmds = self.nav.update(dt, pad, key_events)
            self.dialog_action(self.dialog.handle(cmds, events))
            fields = dict(self.mapper.last_fields, lx=0, ly=0, rx=0, ry=0)
            actions = []
        else:
            self._speed_before = self.mapper.speed_level
            keys = pg.key.get_pressed()
            fields, actions = self.mapper.update(dt, pad, keys, key_events)
            actions = self._page_input(pad, actions, key_events)
            self._handle_actions(actions)
            if self.menu.open or self.loader is not None or self.result is not None:
                return
        # auto-arm (AUTONOMOUS boot, like sim_app: 2 s after start)
        if self.arm_at is not None and time.perf_counter() >= self.arm_at:
            self.arm_at = None
            if not self.mapper.armed:
                self.mapper.set_armed(True)
                self._handle_actions_arm()
        fields["armed"] = bool(self.mapper.armed)
        fields["auto"] = bool(self.mapper.auto)
        self.mode_auto = bool(self.mapper.auto)
        from ..controller import Command
        cmd = Command(lx=fields["lx"], ly=fields["ly"], rx=fields["rx"], ry=fields["ry"], pot1=fields["pot1"],
                      pot2=fields["pot2"], auto=fields["auto"], armed=fields["armed"], link=True)
        # ---------------- physics (worker thread) || render (main thread)
        self._prepare_pose()
        if self.overlap:
            self._deferred = []
            self.sound.begin_defer()
            fut = self._pool.submit(self._timed_physics, cmd)
            try:
                self._render_3d(dt)
            finally:
                try:
                    fut.result()
                finally:
                    dq, self._deferred = self._deferred, None
                    self.sound.flush()
                    for fn in dq:
                        try:
                            fn()
                        except Exception as e:
                            self.error(f"deferred effect failed: {e}")
        else:
            self._timed_physics(cmd)
            self._render_3d(dt)
        self._render_vision()
        # ---------------- overlays + HUD
        self._draw_world_overlays()
        th = time.perf_counter()
        self._draw_hud(dt, fps)
        if self.dialog is not None:
            s = self.hud.s
            dim = getattr(self, "_dim", None)
            if dim is None or dim.get_size() != self.screen.get_size():
                dim = self.pg.Surface(self.screen.get_size())
                dim.fill((8, 12, 18))
                dim.set_alpha(120)
                self._dim = dim
            self.screen.blit(dim, (0, 0))
            self.dialog.draw(self.screen, self.tc, s, extra=getattr(self, "_dialog_extra", None))
        self.timing["hud"].append((time.perf_counter() - th) * 1e3)
        # ---------------- sound
        self.sound.update(dt, self.sim.t, self.tel, servo_power=self.sim.servo_power, pan_of=self._pan_of)

    def _timed_physics(self, cmd) -> None:
        tp = time.perf_counter()
        self._physics(cmd)
        self.timing["physics"].append((time.perf_counter() - tp) * 1e3)

    def _handle_actions_arm(self) -> None:
        from ..input import Action
        self._handle_actions([Action.ARM])

    def _thumb(self, world_id: str, w: int, h: int):
        """World thumbnail scaled to cover w x h (cached), or None."""
        pg = self.pg
        key = (world_id, w, h)
        cache = self.__dict__.setdefault("_thumbs", {})
        if key in cache:
            return cache[key]
        img = None
        try:
            from ..paths import asset_path, results_dir
            cands = [asset_path("thumbs", world_id + ".jpg"), asset_path("thumbs", world_id + ".png"),
                     results_dir() / "worlds" / (world_id + ".png")]
            for p in cands:
                if p.is_file():
                    src = pg.image.load(str(p)).convert()
                    iw, ih = src.get_size()
                    k = max(w / iw, h / ih)
                    sc = pg.transform.smoothscale(src, (max(w, int(iw * k) + 1), max(h, int(ih * k) + 1)))
                    img = pg.Surface((w, h))
                    img.blit(sc, ((w - sc.get_width()) // 2, (h - sc.get_height()) // 2))
                    break
        except Exception:
            img = None
        cache[key] = img
        return img

    def _menu_side(self, r) -> None:
        """Right side of the pause menu: world card (with thumbnail) / controls tables."""
        from .hud import DIM, GOLD_SOFT, MUTED, TEXT, WHITE, draw_panel, pad_glyph, rounded_surface
        pg = self.pg
        s = self.hud.s
        tc = self.tc
        page = self.menu.page
        if page is None or r.w < 260 * s:
            return
        if page.title == "Controls":
            from ..input import KEY_BINDINGS, PAD_BINDINGS
            PAD_BINDINGS = tuple((p, "HUD page · hold 1 s: reset robot", r) if p.startswith("BACK") else (p, w, r)
                                 for p, w, r in PAD_BINDINGS)
            KEY_BINDINGS = tuple(KEY_BINDINGS) + (("Tab / Shift+Tab", "HUD page (Drive · Sensors · Systems)"),
                                                  ("Enter", "Accept the offer on a HUD page"))
            lh = int(27 * s)
            colw = int(min(r.w / 2 - 10 * s, 560 * s))
            rows = max(len(PAD_BINDINGS), len(KEY_BINDINGS))
            rr = pg.Rect(r.x, r.y, min(r.w, 2 * colw + int(30 * s)), int(70 * s + rows * lh))
            rr.h = min(rr.h, r.h)
            draw_panel(self.screen, rr, s, fill=(16, 23, 30, 214))
            x = rr.x + int(24 * s)
            y0 = rr.y + int(20 * s)
            tc.blit(self.screen, "GAMEPAD · TWIN · REAL NRF24 REMOTE", "label", 12.5 * s, GOLD_SOFT, (x, y0),
                    tracking=int(round(1.2 * s)))
            y = y0 + int(32 * s)
            for pad_name, what, real in PAD_BINDINGS:
                if pad_name in ("A", "B", "X", "Y", "LB", "RB", "RT", "LT"):
                    pad_glyph(tc, self.screen, (x + 12 * s, y + 10 * s), pad_name, s)
                else:
                    tc.blit(self.screen, pad_name, "label", 13.5 * s, WHITE, (x, y))
                tc.blit(self.screen, what, "body", 13.5 * s, TEXT, (x + int(150 * s), y))
                tc.blit(self.screen, real, "body", 12 * s, MUTED, (x + colw - int(36 * s), y + 1 * s), "topright")
                y += lh
            x2 = rr.x + colw + int(6 * s)
            pg.draw.line(self.screen, (60, 72, 86), (x2 - 14 * s, y0), (x2 - 14 * s, rr.bottom - 20 * s), 1)
            tc.blit(self.screen, "KEYBOARD + MOUSE", "label", 12.5 * s, GOLD_SOFT, (x2, y0), tracking=int(round(1.2 * s)))
            y = y0 + int(32 * s)
            from ..input import MOUSE_BINDINGS
            for k, what in tuple(KEY_BINDINGS) + tuple(MOUSE_BINDINGS):
                if y > rr.bottom - lh:
                    break
                tc.blit(self.screen, k, "label", 13.5 * s, WHITE, (x2, y))
                tc.blit(self.screen, what, "body", 13.5 * s, TEXT, (x2 + int(190 * s), y))
                y += int(lh * 0.93)
            return
        sess = self.session
        if sess is None:
            return
        wid, title, tag, desc = sess.world_id, sess.title, sess.tagline, sess.description
        head = "CURRENT WORLD"
        if page.title == "Change world" and page.items:
            key = page.items[page.focus].key
            if key.startswith("world:"):
                wid = key.split(":", 1)[1]
                try:
                    from .. import worlds
                    inf = worlds.get(wid).INFO
                    title, tag, desc = inf.title, inf.tagline, inf.description
                    head = "CURRENT WORLD" if wid == sess.world_id else "LOAD WORLD"
                except Exception:
                    pass
        cw = int(min(r.w, 640 * s))
        th = int(cw * 9 / 16)
        img = self._thumb(wid, cw, th)
        font = tc.fonts.get("body", 14 * s)
        words, cur, lines = (desc or "").split(), "", []
        for wd in words:
            t = (cur + " " + wd).strip()
            if font.size(t)[0] > cw - 44 * s and cur:
                lines.append(cur)
                cur = wd
            else:
                cur = t
        if cur:
            lines.append(cur)
        lines = lines[:5]
        text_h = int(110 * s + len(lines) * 21 * s + 40 * s)
        rr = pg.Rect(r.x, r.y, cw, (th if img is not None else 0) + text_h)
        draw_panel(self.screen, rr, s, fill=(16, 23, 30, 220))
        y = rr.y
        if img is not None:
            pic = img.copy()
            mask = rounded_surface(cw, th + int(14 * s), int(12 * s), (255, 255, 255, 255))
            pic = pic.convert_alpha()
            pic.blit(mask, (0, 0), area=pg.Rect(0, 0, cw, th), special_flags=pg.BLEND_RGBA_MIN)
            self.screen.blit(pic, (rr.x, rr.y))
            y += th
        x = rr.x + int(22 * s)
        y += int(16 * s)
        tc.blit(self.screen, head + " · SIMULATED", "label", 12 * s, GOLD_SOFT, (x, y), tracking=int(round(1.2 * s)))
        tc.blit(self.screen, title, "black", 30 * s, WHITE, (x, y + 18 * s))
        tc.blit(self.screen, tag or "", "label", 15 * s, TEXT, (x, y + 62 * s))
        yy = y + int(92 * s)
        for ln in lines:
            tc.blit(self.screen, ln, "body", 14 * s, MUTED, (x, yy))
            yy += int(21 * s)
        tel = self.tel
        if tel is not None and head == "CURRENT WORLD":
            tc.blit(self.screen, f"distance {tel.path_len:.2f} m · sim time {sim_time_str(self.sim)} · "
                                 f"contacts {tel.contact_episodes} · {self._backend_label()}", "body", 12.5 * s, DIM,
                    (x, rr.bottom - int(30 * s)))

    # ------------------------------------------------------------------ teardown
    def summary(self) -> dict:
        ft = np.asarray(self.frame_ms, float)
        out: Dict[str, Any] = {"ok": True, "world": self.world_id, "visited": self.visited,
                               "script": self.smoke.name if self.smoke else None,
                               "window": list(self.screen.get_size()), "fps_cap": getattr(self, "fps_cap", 0)}
        if ft.size:
            out["frames"] = int(ft.size)
            out["fps_p50"] = round(1000.0 / float(np.percentile(ft, 50)), 1)
            out["fps_p5"] = round(1000.0 / float(np.percentile(ft, 95)), 1)
            out["fps_mean"] = round(1000.0 * ft.size / float(ft.sum()), 1)
            out["frame_ms_p50"] = round(float(np.percentile(ft, 50)), 2)
            out["frame_ms_p95"] = round(float(np.percentile(ft, 95)), 2)
            wk = np.asarray(getattr(self, "work_ms", []) or [0.0], float)
            out["work_ms_p50"] = round(float(np.percentile(wk, 50)), 2)
            out["work_ms_p95"] = round(float(np.percentile(wk, 95)), 2)
        out["timing_ms_p50"] = {k: round(float(np.median(v)), 2) for k, v in self.timing.items() if len(v)}
        out["timing_ms_p95"] = {k: round(float(np.percentile(v, 95)), 2) for k, v in self.timing.items() if len(v)}
        out["rtf"] = round(float(self.rtf), 3)
        if self.view is not None:
            out["renderer"] = {"backend": self.view.backend, "quality": getattr(self.view, "quality", ""),
                               "render_size": list(self.view.render_size), "outline": bool(getattr(self.view, "outline", False)),
                               "fallback_reason": getattr(self.view, "fallback_reason", None),
                               "last_timing_ms": {k: round(float(v), 2) for k, v in getattr(self.view, "last_timing", {}).items()}}
        tel = self.tel
        if tel is not None:
            out["telemetry"] = {k: (round(float(getattr(tel, k)), 4) if isinstance(getattr(tel, k), (float, np.floating))
                                    else getattr(tel, k))
                                for k in ("t", "state", "mode", "auto_state", "x", "y", "z", "yaw_est", "path_len", "speed",
                                          "servo_current_a", "vbat", "soc", "irL", "irR", "contact_episodes",
                                          "manoeuvres", "pid_enabled", "armed")}
            out["telemetry"]["peak_tilt_deg"] = round(float(self.peak_tilt), 2)
        bt = getattr(self, "thermal", None)
        if bt is not None:
            out["buck"] = {"enclosure": bt.enclosure, "temp_c": round(bt.temp_c, 1), "status": bt.status,
                           "failed": bool(bt.failed), "model_time_s": round(bt.t_s, 1), "label": "MODEL ESTIMATE"}
        if self.sim is not None:
            out["servo_power"] = bool(self.sim.servo_power)
        out["sound"] = {"status": self.sound.status, "steps_played": self.sound.steps_played,
                        "bumps_played": self.sound.bumps_played,
                        "step_surfaces": dict(getattr(self.sound, "surfaces_played", {}))}
        pad = self._last_pad if hasattr(self, "_last_pad") else None
        out["pad"] = {"backend": getattr(pad, "backend", None), "name": getattr(pad, "name", None)}
        try:
            out["real_pad"] = self.gamepad.status_text() if self.gamepad is not None else None
        except Exception:
            out["real_pad"] = None
        out["hud"] = {"page": PAGE_NAMES[self.page], "pages_seen": list(self.pages_seen), "resets": self.resets,
                      "systems": bool(self.sim is not None and self.sim.systems is not None),
                      "sensors": bool(self.sim is not None and self.sim.sensors is not None)}
        out["toasts"] = [t for _, t in self.toasts.log][-40:]
        out["screenshots"] = self.shots
        out["errors"] = self.errors
        if self.smoke is not None:
            sc = self.smoke
            if sc.name == "failure":
                out["failure_reached"] = bool(sc.flags.get("failure") == "alert")
                if not out["failure_reached"]:
                    out["ok"] = False
            if sc.name == "pages":
                out["pages_ok"] = len(set(self.pages_seen)) == 3 and self.resets >= 1 and self.page == 0
                if not out["pages_ok"]:
                    out["ok"] = False
            if sc.name == "tour":
                out["tour_planned"] = getattr(sc, "tour", [])
                if len(set(self.visited)) < min(3, len(getattr(sc, "tour", []))):
                    out["ok"] = False
        if self.errors:
            out["ok"] = False
        if getattr(self, "_profile", None):
            out["profile_cols"] = ["t", "physics", "render", "overlay", "hud", "flip", "work_ms", "dt_ms"]
            out["profile"] = self._profile
        return out

    def close(self) -> None:
        for th in self._shot_threads:
            th.join(timeout=10)
        if self.recorder is not None:
            try:
                self.recorder.close()
            except Exception:
                pass
            self.recorder = None
        try:
            self._pool.shutdown(wait=True)
        except Exception:
            pass
        try:
            self.sound.close()
        except Exception:
            pass
        if self.vision is not None:
            try:
                self.vision.close()
            except Exception:
                pass
            self.vision = None
        if self.view is not None:
            try:
                self.view.close()
            except Exception:
                pass
            self.view = None


def sim_time_str(sim) -> str:
    from .hud import fmt_time
    try:
        return fmt_time(sim.t - sim.boot_time)
    except Exception:
        return "--:--"


# =============================================================================== public API
def run_simulator(screen, settings, world_id, mode, gamepad, *, config_path=None, smoke=None, clock=None) -> str:
    """Run the in-simulation loop until the user leaves. Returns ``"menu"`` or ``"quit"``.

    ``settings`` is read with getattr (see DEFAULT_SETTINGS); the pause menu writes changed
    fields back and calls ``settings.save()`` if it exists. ``smoke=dict(seconds,
    screenshot_dir, script)`` runs an automated script (none/drive/auto/tour/failure) and
    writes ``smoke_summary.json`` into ``screenshot_dir``; the summary is also available as
    ``run_simulator.last_summary``.

    The simulator may call ``pygame.display.set_mode`` (fullscreen toggle, resizes); callers
    should re-fetch ``pygame.display.get_surface()`` afterwards.
    """
    app = SimulatorApp(screen, settings, world_id, mode, gamepad, config_path=config_path, smoke=smoke, clock=clock)
    result = "menu"
    try:
        result = app.run()
    except Exception:
        tb = traceback.format_exc()
        log.error("simulator crashed:\n%s", tb)
        app.errors.append("crash: " + tb.strip().splitlines()[-1])
        result = "menu"
    finally:
        try:
            summ = app.summary()
        except Exception as e:
            summ = {"ok": False, "errors": app.errors + [f"summary failed: {e}"]}
        run_simulator.last_summary = summ
        app.close()
        if smoke and smoke.get("screenshot_dir"):
            try:
                p = Path(smoke["screenshot_dir"]) / "smoke_summary.json"
                p.write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
            except Exception as e:
                log.error("could not write smoke summary: %s", e)
    return result


run_simulator.last_summary = None


# =============================================================================== dev entry point
def enable_dpi_awareness() -> None:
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=f"{APP_NAME} simulator (developer entry point; simulation only)")
    ap.add_argument("--world", default="lab")
    ap.add_argument("--mode", default="auto", choices=("auto", "manual"))
    ap.add_argument("--quality", default=None, choices=("ultra", "high", "performance", "classic"))
    ap.add_argument("--size", default="1600x900", help="WxH window size, or 'native'")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--borderless", action="store_true", help="borderless window at --size (0,0)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", type=float, default=None, metavar="SECONDS")
    ap.add_argument("--screenshot", default=None, metavar="DIR")
    ap.add_argument("--script", default="none", choices=("none", "drive", "auto", "tour", "failure", "ui", "pages"))
    ap.add_argument("--page", default=None, choices=PAGE_NAMES, help="start on this HUD page")
    ap.add_argument("--ink", action="store_true", help="anime ink outlines")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--camera", default=None, choices=[c for c, _ in CAMERA_CHOICES])
    ap.add_argument("--real-pad", action="store_true", help="smoke: read the real gamepad instead of the script pad")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    enable_dpi_awareness()
    from ..input import GamepadManager  # sets the SDL hints before pygame.init()
    try:
        from ..audio import pre_init
        pre_init()
    except Exception:
        pass
    import pygame
    pygame.init()
    settings = default_settings(quality=args.quality, ink_outlines=True if args.ink else None,
                                sound=False if args.no_sound else None, camera=args.camera)
    flags = 0
    if args.size == "native" or args.fullscreen:
        info = pygame.display.Info()
        size = (info.current_w, info.current_h)
    else:
        size = tuple(int(v) for v in args.size.lower().split("x"))
    if args.fullscreen:
        flags = pygame.FULLSCREEN
        settings.fullscreen = True
    elif args.borderless:
        os.environ["SDL_VIDEO_WINDOW_POS"] = "0,0"
        flags = pygame.NOFRAME
    else:
        flags = pygame.RESIZABLE
    screen = pygame.display.set_mode(size, flags)
    pygame.display.set_caption(brand_title("Simulation"))
    gm = GamepadManager(settings)
    smoke = None
    if args.smoke is not None:
        smoke = dict(seconds=args.smoke, screenshot_dir=args.screenshot, script=args.script, real_pad=args.real_pad)
    if args.page:
        settings.hud_page = args.page
    res = run_simulator(screen, settings, args.world, args.mode, gm, config_path=args.config, smoke=smoke)
    summ = run_simulator.last_summary or {}
    try:
        gm.close()
    except Exception:
        pass
    pygame.quit()
    if smoke is not None:
        print(json.dumps({k: summ.get(k) for k in ("ok", "world", "visited", "fps_p50", "fps_p5", "rtf", "errors",
                                                   "timing_ms_p50", "screenshots")}, indent=1, default=str))
        return 0 if summ.get("ok") else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
