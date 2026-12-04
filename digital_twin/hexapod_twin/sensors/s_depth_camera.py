"""Depth camera (Intel RealSense D435 class), SIMULATED.

Depth comes from the classic renderer's depth mode (``mujoco.Renderer`` with
``enable_depth_rendering``): linear depth along the optical axis. The stereo error model
is the usual one for active-stereo cameras, sigma_z = k * z^2 (k ~ 0.004 /m for the
D435's 50 mm baseline at 848 px, subpixel 0.08: about 1.6 cm at 2 m), plus the valid
range (0.2-10 m), 1 mm quantisation, random dropouts and invalid pixels at depth edges
(stereo occlusion shadow). Typical values, approximate. Observational only.
"""
from __future__ import annotations

import numpy as np

from .vision import TURBO, CameraSensor, colorize


class DepthCamera(CameraSensor):
    TYPE = "depth_camera"
    LABEL = "Depth camera"
    EXAMPLE_PART = "Intel RealSense D435"
    INTERFACE = "USB 3.1 (needs a co-processor: RPi / Jetson)"
    MASS_G = 72.0
    CURRENT_MA = 700.0
    DEFAULT_RATE_HZ = 6.0
    DESCRIPTION = ("Active-stereo depth for obstacle mapping and terrain sensing; far richer than "
                   "the two FC-51 IR switches. Noise grows with z^2 (typical D435 values, approximate).")
    WIDTH, HEIGHT, FOVY = 160, 120, 58.0
    HOUSING = (0.025, 0.090, 0.025)
    HOUSING_MAT = "link"
    DEFAULT_MOUNT = {"x_mm": 100.0, "y_mm": 0.0, "z_mm": 18.0, "pitch_deg": 12.0}
    PARAMS = {
        **CameraSensor.PARAMS,
        "width": dict(default=160, min=16, max=848, unit="px", help="depth image width (4:3 shares the sensor view)"),
        "height": dict(default=120, min=12, max=480, unit="px", help="depth image height"),
        "fovy_deg": dict(default=58.0, min=10.0, max=120.0, unit="deg", help="vertical FOV (D435 depth: 87 x 58 deg)"),
        "min_m": dict(default=0.2, min=0.05, max=2.0, unit="m", help="minimum range"),
        "max_m": dict(default=10.0, min=0.5, max=30.0, unit="m", help="maximum range"),
        "noise_k": dict(default=0.004, min=0.0, max=0.05, unit="1/m", help="sigma_z = k * z^2"),
        "dropout": dict(default=0.01, min=0.0, max=0.5, unit="", help="random invalid-pixel fraction"),
        "edge_m": dict(default=0.25, min=0.0, max=5.0, unit="m",
                       help="depth jump that invalidates a pixel (stereo occlusion); 0 = off"),
        "quant_m": dict(default=0.001, min=0.0, max=0.05, unit="m", help="depth unit (quantisation)"),
    }

    def lens_layout(self):
        # left/right IR imagers, IR projector, RGB module of a D435 face
        return [(0.025, 0.0035), (0.008, 0.0028), (-0.008, 0.0030), (-0.025, 0.0035)]

    def _render(self, sim, ctx, cam):
        w, h = self.size()
        z = ctx.depth(sim, cam, w, h)
        far = ctx.far_m()
        zmin, zmax = float(self.p("min_m", 0.2)), float(self.p("max_m", 10.0))
        invalid = (z >= 0.98 * far) | (z < zmin) | (z > zmax) | ~np.isfinite(z)
        k = float(self.p("noise_k", 0.004))
        if k > 0:
            z = z + self.rng.standard_normal(z.shape).astype(np.float32) * (k * z * z)
        q = float(self.p("quant_m", 0.001))
        if q > 0:
            z = np.round(z / q) * q
        em = float(self.p("edge_m", 0.25))
        if em > 0:
            gx = np.zeros_like(z, dtype=bool)
            gx[:, 1:] = np.abs(np.diff(z, axis=1)) > em
            gy = np.zeros_like(z, dtype=bool)
            gy[1:, :] = np.abs(np.diff(z, axis=0)) > em
            invalid |= gx | gy
        p = float(self.p("dropout", 0.01))
        if p > 0:
            invalid |= self.rng.random(z.shape) < p
        depth = np.where(invalid, np.nan, z).astype(np.float32)
        valid0 = ~invalid
        far_seen = float(np.percentile(z[valid0], 97)) if valid0.any() else zmax
        target = float(np.clip(far_seen, 1.5, min(zmax, 8.0)))
        self._vis_max = target if getattr(self, "_vis_max", None) is None else self._vis_max + 0.3 * (target - self._vis_max)
        vis_max = self._vis_max
        # near = warm (red), far = cool (blue): reversed turbo
        img = colorize(vis_max - depth, TURBO, 0.0, vis_max - zmin, invalid=invalid, invalid_rgb=(8, 10, 14))
        valid = ~invalid
        n_valid = int(valid.sum())
        cy, cx = h // 2, w // 2
        win = depth[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3]
        center = float(np.nanmedian(win)) if np.isfinite(win).any() else float("nan")
        vals = {
            "center_m": round(center, 3) if np.isfinite(center) else float("nan"),
            "min_m": round(float(np.nanmin(depth)), 3) if n_valid else float("nan"),
            "mean_m": round(float(np.nanmean(depth)), 3) if n_valid else float("nan"),
            "valid_pct": round(100.0 * n_valid / depth.size, 1),
        }
        units = {"center_m": "m", "min_m": "m", "mean_m": "m", "valid_pct": "%"}
        return self.reading(sim.t, vals, units, image=img, valid=n_valid > 0,
                            extra={"depth_m": depth, "range_m": (zmin, vis_max)})
