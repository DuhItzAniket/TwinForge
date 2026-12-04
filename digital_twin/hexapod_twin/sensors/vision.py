"""Vision helpers for the simulated camera sensors ("Mk2 virtual prototype", SIMULATED).

* :class:`VisionContext` owns the offscreen renderers used by the camera sensors:
  one classic ``mujoco.Renderer`` per image size (depth and segmentation modes) and one
  ``hexapod_twin.render`` view per image size for RGB (Filament if it works, else
  classic). Renderers are created lazily, rebuilt when the model changes (world
  switch) and released by :meth:`VisionContext.close`.
* :class:`CameraSensor` is the shared base of ``rgb_camera``, ``depth_camera`` and
  ``thermal_camera``: it emits a MuJoCo ``<camera>`` (plus a small visual housing, no
  mass, no contacts) under the torso at the sensor mount, and renders on demand at its
  rate (<= 10 Hz by default).
* :class:`ThermalScene` maps segmentation ids to surface temperatures from the
  WorldSpec (``ambient``, ``surface_at``) and the robot's parts (servo cases warm, the
  buck heatsink hot from :class:`hexapod_twin.thermal.BuckThermal`).
* Colour maps: :data:`IRON` (thermal) and :data:`TURBO` (depth), as 256x3 uint8 LUTs.

Everything here is a SIMULATED, approximate model with typical-datasheet values;
camera images never feed the firmware control loop.
"""
from __future__ import annotations

import hashlib
import logging
import math
import time
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

from .base import Sensor, fmt, mat_to_quat, sanitize

log = logging.getLogger("hexapod_twin.sensors")

# camera frame (x right, y up, looking along -z) expressed in the sensor frame
# (x boresight, y left, z up)
_CAM_IN_SENSOR = np.array([[0.0, 0.0, -1.0],
                           [-1.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0]])


# =============================================================================== colour maps
def _lut_from_stops(stops) -> np.ndarray:
    xs = np.array([s[0] for s in stops], float)
    cs = np.array([s[1] for s in stops], float)
    x = np.linspace(0.0, 1.0, 256)
    out = np.stack([np.interp(x, xs, cs[:, k]) for k in range(3)], axis=1)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


#: "Iron" / ironbow thermal palette (black -> indigo -> magenta -> orange -> yellow -> white)
IRON = _lut_from_stops([
    (0.00, (2, 0, 12)), (0.12, (30, 0, 92)), (0.27, (104, 4, 148)), (0.42, (176, 22, 128)),
    (0.56, (222, 62, 60)), (0.70, (246, 124, 14)), (0.84, (253, 194, 38)), (0.94, (255, 238, 140)),
    (1.00, (255, 255, 236)),
])


def _turbo_lut() -> np.ndarray:
    # Polynomial approximation of Google's Turbo colour map (Apache-2.0, A. Mikhailov 2019)
    x = np.linspace(0.0, 1.0, 256)
    r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
    g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
    b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
    return np.clip(np.round(np.stack([r, g, b], 1) * 255), 0, 255).astype(np.uint8)


#: Turbo colour map (dark blue -> cyan -> green -> yellow -> red)
TURBO = _turbo_lut()


def colorize(values: np.ndarray, lut: np.ndarray, vmin: float, vmax: float,
             invalid: Optional[np.ndarray] = None, invalid_rgb=(0, 0, 0)) -> np.ndarray:
    """Map a float array to RGB through a 256-entry LUT (NaN / ``invalid`` -> ``invalid_rgb``)."""
    v = np.asarray(values, dtype=np.float32)
    span = max(1e-6, float(vmax) - float(vmin))
    idx = np.nan_to_num((v - vmin) * (255.0 / span), nan=0.0, posinf=255.0, neginf=0.0)
    idx = np.clip(idx, 0, 255).astype(np.uint8)
    out = lut[idx]
    bad = ~np.isfinite(v)
    if invalid is not None:
        bad = bad | invalid
    if bad.any():
        out[bad] = invalid_rgb
    return out


def resize_nearest(img: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    ys = (np.arange(h) * ih // h).clip(0, ih - 1)
    xs = (np.arange(w) * iw // w).clip(0, iw - 1)
    return img[ys][:, xs]


def resize_bilinear(a: np.ndarray, w: int, h: int) -> np.ndarray:
    """Bilinear resize of a 2-D float array (pixel-centre aligned, edge clamped)."""
    ih, iw = a.shape[:2]
    y = (np.arange(h) + 0.5) * ih / h - 0.5
    x = (np.arange(w) + 0.5) * iw / w - 0.5
    y0 = np.clip(np.floor(y).astype(int), 0, ih - 1)
    x0 = np.clip(np.floor(x).astype(int), 0, iw - 1)
    y1 = np.clip(y0 + 1, 0, ih - 1)
    x1 = np.clip(x0 + 1, 0, iw - 1)
    wy = np.clip(y - y0, 0, 1)[:, None]
    wx = np.clip(x - x0, 0, 1)[None, :]
    a00 = a[y0][:, x0]
    a01 = a[y0][:, x1]
    a10 = a[y1][:, x0]
    a11 = a[y1][:, x1]
    return (a00 * (1 - wx) + a01 * wx) * (1 - wy) + (a10 * (1 - wx) + a11 * wx) * wy


def gaussian_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of a 2-D array (reflect edges)."""
    if sigma <= 0.05:
        return a
    r = max(1, int(math.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(a, ((r, r), (r, r)), mode="reflect")
    tmp = np.zeros((p.shape[0], a.shape[1]), dtype=np.float64)
    for i, kv in enumerate(k):
        tmp += kv * p[:, i:i + a.shape[1]]
    out = np.zeros(a.shape, dtype=np.float64)
    for i, kv in enumerate(k):
        out += kv * tmp[i:i + a.shape[0], :]
    return out


def block_mean(a: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Average-pool a 2-D array to (out_h, out_w) (sizes must divide)."""
    h, w = a.shape
    return a.reshape(out_h, h // out_h, out_w, w // out_w).mean(axis=(1, 3))


# =============================================================================== cameras
def fixed_camera(model: mujoco.MjModel, cam) -> mujoco.MjvCamera:
    """``mujoco.MjvCamera`` of type FIXED for a model camera name or id."""
    cid = cam if isinstance(cam, (int, np.integer)) else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, str(cam))
    if cid < 0:
        raise KeyError(f"camera {cam!r} not found in the model")
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FIXED
    c.fixedcamid = int(cid)
    return c


def _sensor_option() -> mujoco.MjvOption:
    """Scene option for sensor renders: no sites, no rangefinder rays, robot collision proxies hidden."""
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    for i in range(len(opt.sitegroup)):
        opt.sitegroup[i] = 0
    return opt


class VisionContext:
    """Owns the offscreen renderers of the camera sensors (created lazily, sized per sensor).

    ::

        ctx = VisionContext()                  # backend "auto": Filament if it works, else classic
        sim.sensors.render_vision(ctx)         # ~10 Hz from the app / Sensor Lab
        ctx.close()

    Three render modes, all through the same camera / frustum:

    * ``rgb``: colour via ``hexapod_twin.render`` (Filament PBR, 100 % scale, no AO/bloom);
    * ``depth``: linear depth along the optical axis (metres);
    * ``segmentation``: geom id per pixel (-1 = background).

    Depth and segmentation use the classic renderer's depth / segmentation modes when
    ``backend="classic"`` (or Filament is unavailable). With Filament available they use
    Filament's ``DRAW_MODE_DEPTH`` / ``DRAW_MODE_SEGMENTATION_BY_ID`` passes on the same
    sensor view instead: identical geom ids (99.8 % of pixels; edges differ) but ~8 ms
    instead of 50-110 ms in the hfield worlds, where the classic OpenGL path has to draw
    the ~4 M triangles of terrain and vegetation.

    One Filament view (one context) per render size; 4:3 requests up to 320 x 240 share
    a single 320 x 240 view and are downsampled, because Filament re-allocates its frame
    graph (~230 ms) whenever the viewport size changes. Methods take the ``sim`` so the
    context follows world switches: a new ``sim.model`` closes and rebuilds everything.
    """

    CANVAS = (320, 240)

    def __init__(self, rgb_quality="sensor", *, allow_filament: bool = True, backend: str = "auto"):
        self.rgb_quality = rgb_quality
        self.allow_filament = bool(allow_filament) and backend != "classic"
        self._model: Optional[mujoco.MjModel] = None
        self._classic: Dict[Tuple[int, int], mujoco.Renderer] = {}
        self._classic_mode: Dict[Tuple[int, int], str] = {}
        self._views: Dict[Tuple[int, int], object] = {}
        self._opt = _sensor_option()
        self.timing_ms: Dict[str, float] = {}
        self.frames = 0
        self.rgb_backend = "none"
        self.aux_backend = "none"      # backend used for depth / segmentation
        self.last_far = 60.0
        self.closed = False

    # ------------------------------------------------------------------ plumbing
    def _bind(self, model: mujoco.MjModel) -> None:
        if model is not self._model:
            self._release()
            self._model = model
            self.closed = False

    def _note(self, key: str, ms: float) -> None:
        old = self.timing_ms.get(key)
        self.timing_ms[key] = ms if old is None else 0.8 * old + 0.2 * ms

    def _renderer(self, w: int, h: int) -> mujoco.Renderer:
        key = (int(w), int(h))
        r = self._classic.get(key)
        if r is None:
            m = self._model
            # mujoco.Renderer refuses sizes above the offscreen buffer; visual-only fields
            if m.vis.global_.offwidth < w:
                m.vis.global_.offwidth = int(w)
            if m.vis.global_.offheight < h:
                m.vis.global_.offheight = int(h)
            # no MSAA for sensor renders: multisampling blends segmentation ids at edges
            # (invalid ids) and depth; restored right after the context is created
            old = int(m.vis.quality.offsamples)
            m.vis.quality.offsamples = 0
            try:
                r = mujoco.Renderer(m, int(h), int(w))
            finally:
                m.vis.quality.offsamples = old
            self._classic[key] = r
            self._classic_mode[key] = "rgb"
        return r

    def _mode(self, w: int, h: int, mode: str) -> mujoco.Renderer:
        r = self._renderer(w, h)
        key = (int(w), int(h))
        cur = self._classic_mode.get(key, "rgb")
        if cur != mode:
            if cur == "depth":
                r.disable_depth_rendering()
            elif cur == "seg":
                r.disable_segmentation_rendering()
            if mode == "depth":
                r.enable_depth_rendering()
            elif mode == "seg":
                r.enable_segmentation_rendering()
            self._classic_mode[key] = mode
        return r

    def _view_key(self, w: int, h: int) -> Tuple[int, int]:
        cw, ch = self.CANVAS
        if w * ch == h * cw and w <= cw:
            return cw, ch
        return int(w), int(h)

    def _view(self, w: int, h: int):
        """Filament sensor view for this size (None -> classic fallback)."""
        if not self.allow_filament:
            return None
        key = self._view_key(w, h)
        if key in self._views:
            return self._views[key]
        try:
            v = _make_sensor_view(self._model, key[0], key[1], self.rgb_quality)
        except Exception as e:  # pragma: no cover - depends on the GPU
            log.warning("Filament sensor view unavailable (%s); using the classic renderer", e)
            v = None
        if v is None:
            self.allow_filament = False          # do not retry every frame
        self._views[key] = v
        return v

    # ------------------------------------------------------------------ renders
    def depth(self, sim, cam, w: int, h: int, data: Optional[mujoco.MjData] = None, fovy=None) -> np.ndarray:
        """Linear depth along the optical axis (metres, float32, HxW). Pixels without
        geometry hold the far-plane distance (:meth:`far_m`)."""
        self._bind(sim.model)
        t0 = time.perf_counter()
        d = data if data is not None else sim.data
        v = self._view(w, h)
        if v is not None:
            out, far = v.depth_linear(d, cam, self._opt, fovy)
            if out.shape != (h, w):
                out = resize_nearest(out, w, h)
            self.last_far = far
            self.aux_backend = "filament"
        else:
            r = self._mode(w, h, "depth")
            r.update_scene(d, camera=cam, scene_option=self._opt)
            out = np.asarray(r.render(), dtype=np.float32).copy()
            self.last_far = float(self._model.vis.map.zfar * self._model.stat.extent)
            self.aux_backend = "classic"
        self._note("depth", (time.perf_counter() - t0) * 1e3)
        return out

    def segmentation(self, sim, cam, w: int, h: int, data: Optional[mujoco.MjData] = None,
                     fovy=None) -> np.ndarray:
        """Geom id per pixel (int32, HxW); -1 where there is no geom (sky / background)."""
        self._bind(sim.model)
        t0 = time.perf_counter()
        d = data if data is not None else sim.data
        v = self._view(w, h)
        if v is not None:
            ids = v.segmentation(d, cam, self._opt, fovy)
            if ids.shape != (h, w):
                ids = resize_nearest(ids, w, h)
            ids = np.where(ids < sim.model.ngeom, ids, -1).astype(np.int32)
            self.aux_backend = "filament"
        else:
            r = self._mode(w, h, "seg")
            r.update_scene(d, camera=cam, scene_option=self._opt)
            seg = r.render()
            ids = seg[..., 0].astype(np.int32)
            ids[seg[..., 1] != int(mujoco.mjtObj.mjOBJ_GEOM)] = -1
            self.aux_backend = "classic"
        self._note("seg", (time.perf_counter() - t0) * 1e3)
        return ids

    def classic_rgb(self, sim, cam, w: int, h: int, data: Optional[mujoco.MjData] = None) -> np.ndarray:
        self._bind(sim.model)
        r = self._mode(w, h, "rgb")
        r.update_scene(data if data is not None else sim.data, camera=cam, scene_option=self._opt)
        return r.render().copy()

    def rgb(self, sim, cam, w: int, h: int, data: Optional[mujoco.MjData] = None) -> np.ndarray:
        """Colour image (uint8 HxWx3) through ``hexapod_twin.render`` (Filament if possible)."""
        self._bind(sim.model)
        t0 = time.perf_counter()
        d = data if data is not None else sim.data
        v = self._view(w, h)
        if v is None:
            img = self.classic_rgb(sim, cam, w, h, d)
            self.rgb_backend = "classic"
        else:
            img = v.render(d, cam, self._opt, full_size=True)
            if img.shape[:2] != (h, w):
                from PIL import Image
                img = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
            else:
                img = img.copy()
            self.rgb_backend = v.backend
        self._note("rgb", (time.perf_counter() - t0) * 1e3)
        self.frames += 1
        return img

    def far_m(self) -> float:
        return float(self.last_far)

    # ------------------------------------------------------------------ cleanup
    def _release(self) -> None:
        for r in self._classic.values():
            try:
                r.close()
            except Exception:
                pass
        for v in self._views.values():
            if v is not None:
                try:
                    v.close()
                except Exception:
                    pass
        self._classic.clear()
        self._classic_mode.clear()
        self._views.clear()

    def close(self) -> None:
        self._release()
        self._model = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):  # pragma: no cover - best effort
        try:
            self._release()
        except Exception:
            pass


def _make_sensor_view(model, w: int, h: int, quality="sensor"):
    """A FilamentView subclass that also renders segmentation ids and linear depth.

    Returns None when Filament is unavailable (missing assets, HEXAPOD_RENDER=classic)."""
    import os
    from ..render import get_preset
    from ..render.view import FilamentView, _option_key, gl_camera, missing_filament_assets
    if os.environ.get("HEXAPOD_RENDER", "").strip().lower() == "classic" or missing_filament_assets():
        return None
    preset = get_preset("performance").with_(name="sensor", scale=1.0) if quality == "sensor" else get_preset(quality)
    if preset.backend != "filament":
        return None

    class FilamentSensorView(FilamentView):
        def _prepare(self, data, cam, opt, fovy=None):
            rf = self._rf
            key = _option_key(opt)
            if key != self._opt_key:
                self._renderables.set_options(opt)
                self._opt_key = key
            self._lights.update(data)
            self._renderables.update(data)
            g = gl_camera(self.model, data, cam, fovy=fovy, far_min=self.far_min)
            self.last_glcam = g
            mc = rf.Camera(pos=g.pos, forward=g.forward, up=g.up, frustum_center=g.frustum_center,
                           frustum_width=g.frustum_width, frustum_bottom=g.frustum_bottom,
                           frustum_top=g.frustum_top, frustum_near=g.frustum_near, frustum_far=g.frustum_far)
            return g, mc

        def segmentation(self, data, cam, opt, fovy=None) -> np.ndarray:
            rf = self._rf
            g, mc = self._prepare(data, cam, opt, fovy)
            target, read, buf = self._color
            rh, rw = buf.shape[:2]
            self._ctx.set_clear_color([0.0, 0.0, 0.0])
            try:
                frame = self._ctx.render([self._request(target, rw, rh, mc, rf.DrawMode.DRAW_MODE_SEGMENTATION_BY_ID,
                                                        False)], [read])
                self._ctx.wait_for_frame(frame)
            finally:
                self._ctx.set_clear_color(list(self._clear))
            # id + 1 packed little-endian into RGB; 0 = background (clear colour)
            ids = buf[..., 0].astype(np.int32) | (buf[..., 1].astype(np.int32) << 8) | (buf[..., 2].astype(np.int32) << 16)
            return ids - 1

        def depth_linear(self, data, cam, opt, fovy=None):
            g, mc = self._prepare(data, cam, opt, fovy)
            d = self._depth_pass(mc).copy()
            n, f = float(g.frustum_near), float(g.frustum_far)
            with np.errstate(divide="ignore"):
                z = (n * f) / (d * (f - n) + n)          # reversed-Z -> linear (d = 0 -> far)
            return z.astype(np.float32), f

    v = FilamentSensorView(model, int(w), int(h), preset, outline=False)
    d0 = mujoco.MjData(model)
    mujoco.mj_forward(model, d0)
    c0 = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, c0)
    v.render(d0, c0)                    # warm-up (shaders): raises here rather than later
    return v


# =============================================================================== camera sensor base
class CameraSensor(Sensor):
    """Shared base of the simulated camera sensors (not registered itself)."""

    ABSTRACT = True
    VISION = True
    CATEGORY = "vision"
    DEFAULT_RATE_HZ = 10.0
    WIDTH, HEIGHT, FOVY = 320, 240, 48.8
    HOUSING = (0.010, 0.025, 0.024)        # visual housing size (depth, width, height) in m
    HOUSING_MAT = "servo"
    LENS_MAT = "ir_dark"
    DEFAULT_MOUNT = {"x_mm": 96.0, "y_mm": 0.0, "z_mm": 40.0, "pitch_deg": 8.0}

    PARAMS = {
        "width": dict(default=320, min=16, max=1280, unit="px", help="image width"),
        "height": dict(default=240, min=12, max=960, unit="px", help="image height"),
        "fovy_deg": dict(default=48.8, min=10.0, max=120.0, unit="deg", help="vertical field of view"),
        "housing": dict(default=True, unit="", help="draw the camera body on the robot (visual only, no mass)"),
    }

    def __init__(self, name, params=None, mount=None, cfg=None):
        super().__init__(name, params, mount, cfg)
        self.cam_name = f"cam_{sanitize(self.name)}"
        self.cam_id = -1
        self._last_render_wall = None
        self._next_frame_t: Optional[float] = None
        self.sim_t = 0.0
        self.render_ms = 0.0
        self.frames = 0

    # ------------------------------------------------------------------ geometry
    def size(self) -> Tuple[int, int]:
        return int(self.p("width", self.WIDTH)), int(self.p("height", self.HEIGHT))

    def fovy(self) -> float:
        return float(self.p("fovy_deg", self.FOVY))

    def hfov(self) -> float:
        w, h = self.size()
        return math.degrees(2 * math.atan(math.tan(math.radians(self.fovy()) / 2) * w / h))

    def mjcf(self, ctx) -> dict:
        R = self.mount_R()
        pos = self.mount_pos_m()
        Rc = R @ _CAM_IN_SENSOR
        q = mat_to_quat(Rc)
        xml = [f'<camera name="{self.cam_name}" pos="{fmt(*pos)}" quat="{fmt(*q)}" fovy="{self.fovy():.4g}"/>']
        if self.p("housing", True):
            xml += self.housing_xml(pos, R)
        xml.append(self.site_xml())
        return {"torso_xml": "\n    ".join(xml)}

    def housing_xml(self, pos: np.ndarray, R: np.ndarray) -> list:
        """Visual-only camera body behind the lens (group 2, no contacts, no mass)."""
        d, w, h = self.HOUSING
        qb = mat_to_quat(R)
        bx = R[:, 0]
        nm = sanitize(self.name)
        vis = 'contype="0" conaffinity="0" group="2" mass="0"'
        c = pos - bx * (d / 2 + 0.0015)
        out = [f'<geom name="{nm}_body" type="box" pos="{fmt(*c)}" quat="{fmt(*qb)}" '
               f'size="{fmt(d / 2, w / 2, h / 2)}" material="{self.HOUSING_MAT}" {vis}/>']
        for k, (dy, r) in enumerate(self.lens_layout()):
            lp = pos - bx * 0.0012 + R[:, 1] * dy
            out.append(f'<geom name="{nm}_lens{k}" type="cylinder" pos="{fmt(*lp)}" size="{r:.4f} 0.0012" '
                       f'zaxis="{fmt(*bx)}" material="{self.LENS_MAT}" {vis}/>')
        # a short stand down to the shell top
        zt = -pos[2] + 0.028
        if zt < -0.004:
            sp = c - np.array([0, 0, h / 2]) + np.array([0, 0, zt / 2])
            out.append(f'<geom name="{nm}_stand" type="box" pos="{fmt(*sp)}" size="{fmt(0.004, 0.006, abs(zt) / 2)}" '
                       f'material="link" {vis}/>')
        return out

    def lens_layout(self):
        """[(offset along the sensor y axis (m), lens radius (m))]."""
        return [(0.0, 0.0045)]

    # ------------------------------------------------------------------ runtime
    def attach(self, sim) -> None:
        super().attach(sim)
        self.cam_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, self.cam_name)

    def camera(self, sim) -> mujoco.MjvCamera:
        if self.cam_id < 0:
            self.attach(sim)
        return fixed_camera(sim.model, self.cam_id)

    def update(self, sim, t: float):
        self.sim_t = float(t)
        return None

    def wants_render(self) -> bool:
        if self.rate_hz <= 0:
            return False
        if self._next_frame_t is None:
            return True
        return self.sim_t + 1e-9 >= self._next_frame_t

    def _mark_rendered(self, t: float, ms: float) -> None:
        period = 1.0 / max(1e-6, self.rate_hz)
        if self._next_frame_t is None or t > self._next_frame_t + period:
            self._next_frame_t = t + period
        else:
            self._next_frame_t += period
        self.render_ms = ms if self.frames == 0 else 0.8 * self.render_ms + 0.2 * ms
        self.frames += 1

    def render(self, sim, vision_ctx):
        if self.cam_id < 0:
            self.attach(sim)
            if self.cam_id < 0:
                return None
        t0 = time.perf_counter()
        r = self._render(sim, vision_ctx, self.camera(sim))
        ms = (time.perf_counter() - t0) * 1e3
        self._mark_rendered(float(sim.t), ms)
        if r is not None:
            r.values.setdefault("render_ms", round(ms, 2))
            r.units.setdefault("render_ms", "ms")
            self.last = r
        return r

    def _render(self, sim, ctx: VisionContext, cam: mujoco.MjvCamera):  # pragma: no cover - abstract
        raise NotImplementedError


# =============================================================================== thermal scene
#: approximate ambient air temperature per world ambient (degC); same table as the
#: temperature sensor, typical values for the setting, tunable per sensor
AMBIENT_C = {"lab": 26.0, "meadow": 28.0, "forest": 24.0, "alpine": 9.0, "beach": 31.0,
             "desert": 41.0, "mars": -55.0, "menu": 25.0}
#: solar heating factor of the setting (0 = indoors / shade)
SUN_FACTOR = {"lab": 0.12, "meadow": 1.0, "forest": 0.45, "alpine": 0.85, "beach": 1.0,
              "desert": 1.45, "mars": 1.0, "menu": 0.5}
#: effective clear-sky temperature below the air temperature (K); indoors the "sky" is the ceiling
SKY_DROP_K = {"lab": 0.0, "meadow": 32.0, "forest": 22.0, "alpine": 38.0, "beach": 30.0,
              "desert": 36.0, "mars": 50.0, "menu": 25.0}
#: sunlit surface temperature above the air (K) at sun factor 1 (typical midday values)
SURFACE_DT = {"grass": 2.0, "leaves": 0.5, "moss": -0.5, "dirt": 9.0, "sand": 13.0, "wet_sand": -1.5,
              "gravel": 10.0, "rock": 11.0, "snow": -6.0, "concrete": 4.0, "wood": 4.0, "metal": 6.0,
              "regolith": 28.0, "water": -3.0, "cactus": -1.0, "foliage": -1.0, "flower": 0.0,
              "far": 3.0, "paint": 1.5, "glass": -1.0, "lamp": 12.0, "vent": 45.0}

_MATERIAL_CLASSES = (
    # (substring of the material / geom name, surface class); first match wins
    ("vent", "vent"), ("snow", "snow"), ("moss", "moss"), ("wet", "wet_sand"), ("foam", "water"),
    ("water", "water"), ("sea", "water"), ("cactus", "cactus"), ("flower", "flower"), ("bloom", "flower"),
    ("leaf", "foliage"), ("pine", "foliage"), ("bush", "foliage"), ("fern", "foliage"), ("frond", "foliage"),
    ("jungle", "foliage"), ("blade", "grass"), ("grass", "grass"), ("turf", "grass"), ("shrub", "foliage"),
    ("mush", "leaves"), ("dry", "grass"), ("bark", "wood"), ("drift", "wood"), ("log", "wood"),
    ("stick", "wood"), ("fence", "wood"), ("crate", "wood"), ("bench", "wood"), ("shelf", "wood"),
    ("dirt", "dirt"), ("trail", "dirt"), ("sand", "sand"), ("dune", "far"), ("hill", "far"), ("far", "far"),
    ("mesa", "rock"), ("butte", "rock"), ("cliff", "rock"), ("isle", "rock"), ("slab", "rock"), ("sst", "rock"),
    ("basalt", "rock"), ("bed", "rock"), ("rock", "rock"), ("stone", "rock"), ("pebble", "rock"),
    ("outcrop", "rock"), ("shell", "sand"), ("metal", "metal"), ("post", "metal"), ("window", "glass"),
    ("panel", "lamp"), ("ceiling", "paint"), ("hall", "paint"), ("block", "concrete"), ("wall", "concrete"),
    ("floor", "concrete"), ("tape", "paint"), ("pad", "paint"), ("cap", "paint"), ("band", "paint"),
    ("cone", "paint"), ("bin", "paint"), ("orange", "paint"), ("teal", "paint"), ("slate", "paint"),
)


def surface_class(name: str) -> Optional[str]:
    n = (name or "").lower()
    for key, cls in _MATERIAL_CLASSES:
        if key in n:
            return cls
    return None


def _jitter(name: str, amp: float) -> float:
    h = int(hashlib.md5(name.encode()).hexdigest()[:6], 16) / float(0xFFFFFF)
    return (h * 2.0 - 1.0) * amp


class _SharedThermal:
    """Adapter over the shared ``ThermalEstimator`` of :mod:`.s_temperature` (servo windings +
    BuckThermal), so the thermal camera and the temperature tile show the same numbers."""

    source = "shared estimator (s_temperature)"

    def __init__(self, sim):
        from .s_temperature import thermal_state
        self._get = thermal_state
        self.est = thermal_state(sim)
        if self.est is None:
            raise RuntimeError("no shared thermal estimator")

    def advance(self, sim) -> None:
        self.est = self._get(sim)

    @property
    def ambient_c(self) -> float:
        return float(self.est.ambient_c)

    @property
    def servo_c(self) -> np.ndarray:
        return np.asarray(self.est.T, float)

    @property
    def buck_c(self) -> float:
        b = self.est.buck_c
        return float(b) if np.isfinite(b) else self.ambient_c

    @property
    def shell_c(self) -> float:
        return float(self.est.shell_c)


class RobotThermalState:
    """Fallback lumped temperatures of the robot parts (MODEL ESTIMATE), used only when the
    shared estimator of the temperature sensor is unavailable.

    * servo windings: first-order RC per servo, P = I^2 R (R ~ V / I_stall), R_th ~ 22 K/W,
      C ~ 12 J/K (same constants as ``s_temperature``);
    * buck converter: :class:`hexapod_twin.thermal.BuckThermal` driven by the servo-rail current.
    """

    R_TH, C_TH = 22.0, 12.0
    source = "camera fallback model"

    def __init__(self, sim, ambient_c: float):
        from ..thermal import BuckThermal
        hw = getattr(sim.cfg, "hardware", None) or {}
        self.ambient_c = float(ambient_c)
        self.buck = BuckThermal(hw.get("enclosure") or "enclosed", ambient_c=self.ambient_c)
        self.servo_c = np.full(int(sim.info.act_flat.size), self.ambient_c)
        self.r_w = sim.cfg.servo.supply_v / max(0.1, sim.cfg.servo.stall_current_a)
        self.v = float(sim.cfg.servo.supply_v)
        self._t = None

    def advance(self, sim) -> None:
        t = float(sim.t)
        if self._t is None or t <= self._t:
            self._t = t if self._t is None else self._t
            return
        dt, self._t = t - self._t, t
        tel = getattr(sim, "last_tel", None)
        cur = np.asarray(getattr(tel, "servo_currents", np.zeros(0)), float)
        if cur.size != self.servo_c.size:
            cur = np.zeros(self.servo_c.size)
        rail = float(getattr(tel, "servo_current_a", 0.0) or 0.0)
        if not getattr(sim, "servo_power", True):
            cur, rail = cur * 0.0, 0.0
        self.step_dt(dt, cur, rail)

    def step_dt(self, dt: float, cur, rail: float) -> None:
        ss = self.ambient_c + np.asarray(cur, float) ** 2 * self.r_w * self.R_TH
        self.servo_c = ss + (self.servo_c - ss) * math.exp(-dt / (self.R_TH * self.C_TH))
        self.buck.step(max(0.0, rail), self.v, dt)

    @property
    def buck_c(self) -> float:
        return float(self.buck.temp_c)

    @property
    def shell_c(self) -> float:
        return float(self.buck.shell_c)


def robot_thermal(sim, ambient_c: float):
    """Robot temperature source for the thermal camera: the shared estimator when available."""
    try:
        return _SharedThermal(sim)
    except Exception:
        return RobotThermalState(sim, ambient_c)


def preheat_thermal(sim, minutes: float = 10.0, rail_a: Optional[float] = None) -> dict:
    """Advance the robot's thermal models by ``minutes`` at a constant load (MODEL ESTIMATE).

    Starts a fresh run "as if the robot had already been standing / working for N minutes", so
    the thermal views show a realistic warm robot instead of a uniform-ambient one. The load is
    the current servo currents (or ``rail_a`` spread evenly, default 4 A, a typical standing
    rail current of this robot). Acts on the shared estimator (so the temperature sensor agrees)
    and on every thermal camera's fallback model. Returns a small summary.
    """
    dt = max(0.0, float(minutes)) * 60.0
    tel = getattr(sim, "last_tel", None)
    cur = np.asarray(getattr(tel, "servo_currents", np.zeros(0)), float)
    n = int(sim.info.act_flat.size)
    if rail_a is None:
        rail_a = float(cur.sum()) if cur.size == n and cur.sum() > 0.5 else 4.0
        if cur.size != n or cur.sum() <= 0.5:
            cur = np.full(n, rail_a / n)
    else:
        cur = np.full(n, float(rail_a) / n)
    out = {"minutes": float(minutes), "rail_a": float(rail_a)}
    if dt <= 0:
        return out
    est = None
    try:
        from .s_temperature import SERVO_C_J_PER_K, SERVO_RTH_K_PER_W, thermal_state
        est = thermal_state(sim)
    except Exception:
        est = None
    if est is not None:
        try:
            if est.buck is not None:
                est.buck.step(rail_a, float(sim.cfg.servo.supply_v), dt)
            shell = est.shell_c
            amb = np.where(est.inside, shell, est.ambient_c)
            ss = amb + cur * cur * est.r_w * SERVO_RTH_K_PER_W
            est.T = ss + (est.T - ss) * math.exp(-dt / (SERVO_C_J_PER_K * SERVO_RTH_K_PER_W))
            out.update(buck_c=est.buck_c, servo_max_c=float(np.max(est.T)))
        except Exception as e:  # pragma: no cover - estimator internals changed
            log.warning("preheat of the shared thermal estimator failed: %s", e)
    suite = getattr(sim, "sensors", None)
    for s in (getattr(suite, "sensors", None) or []):
        rob = getattr(s, "robot", None)
        if isinstance(rob, RobotThermalState):
            rob.step_dt(dt, cur, rail_a)
    return out


class ThermalScene:
    """Per-geom surface temperatures of one compiled model (world + robot).

    ``temps = scene.pixel_temps(sim, ids, points_xy, robot)``: degC per pixel from the
    segmentation ids; terrain pixels use ``WorldSpec.surface_at`` at their world xy.
    All values are approximate, typical-midday estimates labelled as such in the UI.
    """

    def __init__(self, sim, ambient_c: Optional[float] = None):
        m = sim.model
        self.model = m
        spec = getattr(sim, "world", None)
        self.spec = spec
        amb_key = getattr(spec, "ambient", None) if spec is not None else None
        if amb_key is None:
            amb_key = "lab" if sim.scenario in ("arena", "flat", "terrain") else "meadow"
        self.ambient_key = amb_key
        if ambient_c is None:
            ambient_c = AMBIENT_C.get(amb_key, 25.0)
            try:
                from .geo import sim_environment          # same air temperature as the other sensors
                ambient_c = float(sim_environment(sim).get("temp_c", ambient_c))
            except Exception:
                pass
        self.ambient_c = float(ambient_c)
        self.sun = float(SUN_FACTOR.get(amb_key, 1.0))
        self.sky_c = self.ambient_c - SKY_DROP_K.get(amb_key, 25.0)
        if amb_key == "lab":
            self.sky_c = self.ambient_c + 0.5
        ng = m.ngeom
        self.base = np.full(ng + 1, self.ambient_c, dtype=np.float64)    # last slot = background
        self.base[ng] = self.sky_c
        self.is_floor = np.zeros(ng + 1, dtype=bool)
        self.servo_index = np.full(ng + 1, -1, dtype=np.int32)
        self.kind = np.zeros(ng + 1, dtype=np.int8)     # 0 world, 1 servo, 2 shell, 3 buck, 4 robot misc, 5 electronics
        robot = set(int(g) for g in sim.info.robot_geom_ids)
        torso = sim.info.torso_body_id
        floor_ids = set(int(g) for g in (getattr(sim.info, "floor_geom_ids", None) or []))
        if not floor_ids and getattr(sim.info, "floor_geom_id", -1) >= 0:
            floor_ids = {int(sim.info.floor_geom_id)}
        leg_names = list(sim.info.leg_names)
        joint_tag = {"c": 0, "f": 1, "t": 2}
        dof = int(sim.info.dof)
        self.default_surface = getattr(spec, "default_surface", "concrete") if spec is not None else "concrete"
        for g in range(ng):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
            body = int(m.geom_bodyid[g])
            in_robot = g in robot or self._descends(m, body, torso)
            if in_robot:
                self._robot_geom(g, name, leg_names, joint_tag, dof)
                continue
            if g in floor_ids or name == "floor" or name.startswith(("floor_", "terrain")):
                self.is_floor[g] = True
                self.base[g] = self.surface_temp(self.default_surface)
                continue
            mat = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, int(m.geom_matid[g])) if m.geom_matid[g] >= 0 else ""
            cls = surface_class(name if "vent" in name else (mat or "")) or surface_class(name)
            if cls is None and spec is not None and int(m.geom_group[g]) == 0:
                try:
                    cls = spec.geom_surface(name)
                except Exception:
                    cls = None
            if cls is None:
                cls = self.default_surface
            if cls == "concrete" and amb_key != "lab":
                cls = "rock"
            self.base[g] = self.surface_temp(cls) + _jitter(name, 0.8)
        self._terrain_cache: Dict[Tuple[int, int], float] = {}

    @staticmethod
    def _descends(m, body: int, root: int) -> bool:
        b = body
        while b > 0:
            if b == root:
                return True
            b = int(m.body_parentid[b])
        return root == 0 and body == 0

    def _robot_geom(self, g, name, leg_names, joint_tag, dof):
        n = name
        if "_servo_" in n:
            leg, _, rest = n.partition("_servo_")
            j = joint_tag.get(rest[:1], -1)
            if leg in leg_names and 0 <= j < dof:
                self.servo_index[g] = leg_names.index(leg) * dof + j
                self.kind[g] = 1
                return
        if n.endswith("_buck_hs") or "buck" in n:
            self.kind[g] = 3
            return
        if n.startswith("shell") or n in ("top_badge",):
            self.kind[g] = 2
            return
        if any(k in n for k in ("_pcb", "_led", "top_led", "_body", "_lens", "ant_base", "switch")):
            self.kind[g] = 5
            return
        self.kind[g] = 4

    def surface_temp(self, cls: str) -> float:
        if cls == "snow":
            return min(0.0, self.ambient_c + SURFACE_DT["snow"] * self.sun)
        if cls == "water":
            return self.ambient_c - 3.0
        if cls == "lamp":
            return self.ambient_c + SURFACE_DT["lamp"]
        if cls == "vent":
            return self.ambient_c + SURFACE_DT["vent"]
        return self.ambient_c + SURFACE_DT.get(cls, 2.0) * self.sun

    def terrain_temp(self, x: float, y: float) -> float:
        return self._cell_temp(int(math.floor(x * 4.0)), int(math.floor(y * 4.0)))     # 0.25 m cells

    def _cell_temp(self, i: int, j: int) -> float:
        key = (i, j)
        v = self._terrain_cache.get(key)
        if v is None:
            cls = self.default_surface
            if self.spec is not None:
                try:
                    cls = self.spec.surface_at((key[0] + 0.5) / 4.0, (key[1] + 0.5) / 4.0) or cls
                except Exception:
                    pass
            v = self.surface_temp(cls) + _jitter(f"{key}", 0.6)
            if len(self._terrain_cache) > 200000:
                self._terrain_cache.clear()
            self._terrain_cache[key] = v
        return v

    def geom_temps(self, robot) -> np.ndarray:
        """Per-geom temperature array (index ngeom = background) for the current robot state."""
        t = self.base.copy()
        amb = robot.ambient_c
        k = self.kind
        si = self.servo_index
        servo = k == 1
        if servo.any():
            t[servo] = robot.servo_c[np.clip(si[servo], 0, robot.servo_c.size - 1)]
        shell = robot.shell_c
        t[k == 2] = amb + 0.55 * (shell - amb)
        t[k == 3] = amb + 0.92 * (robot.buck_c - amb)              # heatsink fins, just below the hot-spot
        t[k == 4] = amb + 0.25 * (float(np.mean(robot.servo_c)) - amb)   # links / horns: conduction from servos
        t[k == 5] = amb + 0.6 * (shell - amb) + 1.5                 # boards / camera bodies: self-heating
        return t

    def pixel_temps(self, ids: np.ndarray, robot,
                    world_xy: Optional[np.ndarray] = None) -> np.ndarray:
        ng = self.model.ngeom
        idx = np.where((ids >= 0) & (ids < ng), ids, ng)
        gt = self.geom_temps(robot)
        out = gt[idx]
        if world_xy is not None:
            fl = self.is_floor[idx]
            if fl.any():
                cells = np.floor(world_xy[fl] * 4.0).astype(np.int64)
                uniq, inv = np.unique(cells, axis=0, return_inverse=True)
                vals = np.array([self._cell_temp(int(a), int(b)) for a, b in uniq])
                out[fl] = vals[inv.reshape(-1)]
        return out


def glcam_rays(g, w: int, h: int):
    """(origin[3], dirs[h, w, 3]) of a ``mujoco.MjvGLCamera`` (e.g. from ``render.gl_camera``):
    ``origin + dirs * z`` is the world point at linear depth z (dirs have unit forward part)."""
    pos = np.asarray(g.pos, float)
    f = np.asarray(g.forward, float)
    up = np.asarray(g.up, float)
    right = np.cross(f, up)
    n = float(g.frustum_near)
    t, b = float(g.frustum_top), float(g.frustum_bottom)
    hw = 0.5 * float(g.frustum_width) if g.frustum_width > 0 else 0.5 * (t - b) * w / float(h)
    c = float(g.frustum_center)
    xn = (c - hw) + (np.arange(w) + 0.5) / w * 2 * hw
    yn = t - (np.arange(h) + 0.5) / h * (t - b)
    X, Y = np.meshgrid(xn / n, yn / n)
    dirs = f[None, None, :] + X[..., None] * right[None, None, :] + Y[..., None] * up[None, None, :]
    return pos, dirs


def camera_rays(model: mujoco.MjModel, data: mujoco.MjData, cam_id: int, w: int, h: int):
    """(origin[3], dirs[h, w, 3]) of a fixed model camera; ``dirs`` have unit optical-axis
    component, so ``origin + dirs * depth`` gives the world point of a linear depth."""
    fovy = float(model.cam_fovy[cam_id])
    f = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    xs = (np.arange(w) + 0.5 - w / 2.0) / f
    ys = -(np.arange(h) + 0.5 - h / 2.0) / f
    X, Y = np.meshgrid(xs, ys)
    d_cam = np.stack([X, Y, -np.ones_like(X)], axis=-1)
    R = data.cam_xmat[cam_id].reshape(3, 3)
    return data.cam_xpos[cam_id].copy(), d_cam @ R.T
