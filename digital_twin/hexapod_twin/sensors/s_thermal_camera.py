"""Thermal camera (Melexis MLX90640, 32 x 24 px), SIMULATED.

Pipeline per frame (on demand, 4 Hz default):

1. Segmentation render of the robot camera (classic renderer, ``enable_segmentation_rendering``)
   at 4x the sensor resolution, plus a depth render to find where terrain pixels land.
2. Geom id -> surface temperature (:class:`~hexapod_twin.sensors.vision.ThermalScene`):
   sky cold, sunlit ground by world and surface type (``WorldSpec.surface_at``), rocks warm
   (very warm in the desert), water cool, trees mild; robot servo cases warm (I^2R model
   per servo), the buck converter hot (``hexapod_twin.thermal.BuckThermal``).
3. Optics blur, 4x4 average to 32 x 24, NETD noise (~0.1 K at 1 Hz, grows with the frame
   rate), fixed-pattern offsets after calibration and a global accuracy offset.
4. Bilinear upscaling and the iron palette for display.

All temperatures are approximate, typical-midday estimates; observational only.
"""
from __future__ import annotations

import math
from typing import Optional

import mujoco
import numpy as np

from .base import fmt, sanitize
from .vision import (IRON, CameraSensor, ThermalScene, block_mean, camera_rays, colorize, gaussian_blur,
                     preheat_thermal, resize_bilinear, robot_thermal)


class ThermalCamera(CameraSensor):
    TYPE = "thermal_camera"
    LABEL = "Thermal camera"
    EXAMPLE_PART = "Melexis MLX90640-BAB (32x24)"
    INTERFACE = "I2C 0x33 (1 MHz FM+)"
    MASS_G = 4.0
    CURRENT_MA = 23.0
    DEFAULT_RATE_HZ = 4.0
    DESCRIPTION = ("32 x 24 px thermopile array: sees people/animals, hot motors and the buck "
                   "converter overheating. Scene temperatures are approximate estimates.")
    WIDTH, HEIGHT, FOVY = 32, 24, 35.0
    HOUSING = (0.006, 0.016, 0.016)
    HOUSING_MAT = "pcb"
    LENS_MAT = "gold"
    DEFAULT_MOUNT = {"x_mm": 92.0, "y_mm": -24.0, "z_mm": 47.0, "pitch_deg": 10.0}
    PARAMS = {
        "fovy_deg": dict(default=35.0, min=10.0, max=120.0, unit="deg",
                         help="vertical FOV (BAB: 55 x 35 deg, BAA: 110 x 75 deg)"),
        "oversample": dict(default=4, min=1, max=8, unit="x", help="render oversampling per thermal pixel"),
        "netd_k": dict(default=0.10, min=0.0, max=2.0, unit="K", help="NETD at 1 Hz (grows with sqrt(rate))"),
        "fpn_k": dict(default=0.15, min=0.0, max=2.0, unit="K", help="fixed-pattern offset after calibration (1 sigma)"),
        "accuracy_k": dict(default=0.6, min=0.0, max=5.0, unit="K", help="global absolute offset (1 sigma)"),
        "blur_px": dict(default=0.55, min=0.0, max=3.0, unit="px", help="optics blur (sensor pixels, 1 sigma)"),
        "display_w": dict(default=320, min=32, max=960, unit="px", help="upscaled display width"),
        "range_mode": dict(default="auto", choices=["auto", "fixed"], unit="", help="colour-scale range"),
        "fixed_min_c": dict(default=10.0, min=-120.0, max=200.0, unit="degC", help="fixed range minimum"),
        "fixed_max_c": dict(default=60.0, min=-120.0, max=300.0, unit="degC", help="fixed range maximum"),
        "ambient_c": dict(default=None, min=-120.0, max=80.0, unit="degC", help="override the world air temperature"),
        "preheat_min": dict(default=0.0, min=0.0, max=120.0, unit="min",
                            help="start the shared thermal model as if the robot had stood this long (0 = cold)"),
        "buck_heatsink": dict(default=True, unit="",
                              help="Mk2 virtual prototype: buck heatsink visible through an inspection vent in the lid "
                                   "(visual only)"),
        "housing": dict(default=True, unit="", help="draw the sensor board on the robot (visual only, no mass)"),
    }

    def __init__(self, name, params=None, mount=None, cfg=None):
        super().__init__(name, params, mount, cfg)
        self.scene: Optional[ThermalScene] = None
        self.robot = None
        self._preheated = False
        self._fpn: Optional[np.ndarray] = None
        self._offset = float(self.rng.normal(0.0, float(self.p("accuracy_k", 0.6))))
        self._range = None

    # ------------------------------------------------------------------ model
    def size(self):
        return 32, 24

    def mjcf(self, ctx) -> dict:
        out = super().mjcf(ctx)
        if self.p("buck_heatsink", True):
            # Mk2 virtual prototype: a vent in the rear of the lid exposes the buck converter's heatsink
            # (the lesson of the failure analysis). Visual only: no mass, no contacts.
            top = float(getattr(ctx, "shell_top_mm", 27.8)) * 0.001
            vis = 'contype="0" conaffinity="0" group="2" mass="0"'
            nm = sanitize(self.name)
            xs = [-0.066, -0.060, -0.054, -0.048, -0.042]
            parts = [f'<geom name="{nm}_buck_hs_base" type="box" pos="{fmt(-0.054, 0.0, top + 0.0004)}" '
                     f'size="0.0155 0.0175 0.0006" material="seam" {vis}/>']
            for k, x in enumerate(xs):
                parts.append(f'<geom name="{nm}_buck_hs_fin{k}" type="box" pos="{fmt(x, 0.0, top + 0.0030)}" '
                             f'size="0.0011 0.0150 0.0024" material="servo" {vis}/>')
            out["torso_xml"] = out.get("torso_xml", "") + "\n    " + "\n    ".join(parts)
        return out

    def _ensure_model(self, sim):
        if self.scene is None or self.scene.model is not sim.model:
            self.scene = ThermalScene(sim, ambient_c=self.p("ambient_c", None))
            self.robot = robot_thermal(sim, self.scene.ambient_c)
            self._preheated = False

    def update(self, sim, t: float):
        super().update(sim, t)
        self._ensure_model(sim)
        if not self._preheated:
            self._preheated = True
            m = float(self.p("preheat_min", 0.0))
            if m > 0:
                preheat_thermal(sim, m)
        self.robot.advance(sim)
        return None

    # ------------------------------------------------------------------ rendering
    def scene_temperatures(self, sim, ctx, cam_id: int, w: int, h: int) -> np.ndarray:
        """True (noise-free) surface temperature per pixel of a w x h render of model camera ``cam_id``."""
        self._ensure_model(sim)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = int(cam_id)
        ids = ctx.segmentation(sim, cam, w, h)
        xy = None
        if self.scene.is_floor.any():
            ng = sim.model.ngeom
            fl = self.scene.is_floor[np.where((ids >= 0) & (ids < ng), ids, ng)]
            if fl.any():
                z = ctx.depth(sim, cam, w, h)
                o, dirs = camera_rays(sim.model, sim.data, int(cam_id), w, h)
                pts = o + dirs * z[..., None]
                xy = pts[..., :2]
        return self.scene.pixel_temps(ids, self.robot, xy)

    def _render(self, sim, ctx, cam):
        ov = int(self.p("oversample", 4))
        W, H = 32, 24
        T = self.scene_temperatures(sim, ctx, self.cam_id, W * ov, H * ov)
        blur = float(self.p("blur_px", 0.55)) * ov
        T = gaussian_blur(T, blur)
        frame = block_mean(T, H, W)
        netd = float(self.p("netd_k", 0.10)) * math.sqrt(max(1.0, self.rate_hz))
        if self._fpn is None:
            self._fpn = self.rng.normal(0.0, float(self.p("fpn_k", 0.15)), (H, W))
        frame = frame + self._fpn + self._offset + self.rng.normal(0.0, netd, (H, W))
        frame = np.round(frame, 2)
        lo, hi = self._display_range(frame)
        dw = int(self.p("display_w", 320))
        dh = int(round(dw * H / W))
        up = resize_bilinear(frame, dw, dh)
        img = colorize(up, IRON, lo, hi)
        r, c = np.unravel_index(int(np.argmax(frame)), frame.shape)
        cy, cx = H // 2, W // 2
        vals = {"t_min_c": round(float(frame.min()), 1), "t_max_c": round(float(frame.max()), 1),
                "t_center_c": round(float(frame[cy - 1:cy + 1, cx - 1:cx + 1].mean()), 1),
                "t_mean_c": round(float(frame.mean()), 1),
                "ambient_c": round(self.scene.ambient_c, 1), "buck_model_c": round(self.robot.buck_c, 1)}
        units = {k: "degC" for k in vals}
        return self.reading(sim.t, vals, units, image=img,
                            extra={"frame_c": frame, "range_c": (lo, hi), "hot_rc": (int(r), int(c)),
                                   "servo_c": np.array(self.robot.servo_c, float), "palette": "iron",
                                   "thermal_source": self.robot.source})

    def _display_range(self, frame):
        if self.p("range_mode", "auto") == "fixed":
            return float(self.p("fixed_min_c", 10.0)), float(self.p("fixed_max_c", 60.0))
        lo = float(np.percentile(frame, 1)) - 0.5
        hi = float(frame.max()) + 0.5
        if hi - lo < 6.0:
            mid = 0.5 * (hi + lo)
            lo, hi = mid - 3.0, mid + 3.0
        if self._range is None:
            self._range = (lo, hi)
        else:
            a = 0.35
            self._range = (self._range[0] + a * (lo - self._range[0]), self._range[1] + a * (hi - self._range[1]))
        return self._range

    def inspection_view(self, sim, ctx, cam, w: int, h: int, fovy=None, data=None, span_k: float = 0.0):
        """Thermal rendering of any ``MjvCamera`` (e.g. the Sensor Lab chase camera): the scene
        temperature model at w x h, noise-free, iron palette. Returns (rgb, temps, (lo, hi)).
        The "inspection" view is a visualisation of the model, not an MLX90640 image."""
        from ..render import gl_camera
        from .vision import glcam_rays
        self._ensure_model(sim)
        d = data if data is not None else sim.data
        ids = ctx.segmentation(sim, cam, w, h, d, fovy=fovy)
        xy = None
        ng = sim.model.ngeom
        fl = self.scene.is_floor[np.where((ids >= 0) & (ids < ng), ids, ng)]
        if fl.any():
            z = ctx.depth(sim, cam, w, h, d, fovy=fovy)
            g = gl_camera(sim.model, d, cam, fovy=fovy)
            o, dirs = glcam_rays(g, w, h)
            xy = (o + dirs * z[..., None])[..., :2]
        T = gaussian_blur(self.scene.pixel_temps(ids, self.robot, xy), 0.8)
        lo = float(np.percentile(T, 2)) - 0.5
        hi = float(T.max()) + 0.5
        if span_k and hi - lo < span_k:
            lo = hi - span_k
        return colorize(T, IRON, lo, hi), T, (lo, hi)

    def inspection_image(self, sim, ctx, cam_name: str = "track", w: int = 320, h: int = 240):
        """Thermal view through any model camera (e.g. the third-person ``track`` camera) at full
        render resolution, noise-free, with the iron palette. Returns (rgb uint8, temps, (lo, hi))."""
        self._ensure_model(sim)
        cid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid < 0:
            raise KeyError(cam_name)
        T = gaussian_blur(self.scene_temperatures(sim, ctx, cid, w, h), 1.0)
        lo = float(np.percentile(T, 1)) - 0.5
        hi = float(T.max()) + 0.5
        return colorize(T, IRON, lo, hi), T, (lo, hi)
