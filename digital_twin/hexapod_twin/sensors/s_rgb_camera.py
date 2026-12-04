"""RGB camera (Raspberry Pi Camera v2 / OV7670 class), SIMULATED.

A MuJoCo camera on the torso, rendered through ``hexapod_twin.render`` (Filament PBR when
it works, else the classic OpenGL renderer) at a low resolution and on demand
(<= 10 Hz). A light sensor-noise model (shot + read noise, typical small-sensor values)
is added so the feed does not look synthetic. Observational only.
"""
from __future__ import annotations

import numpy as np

from .vision import CameraSensor


class RGBCamera(CameraSensor):
    TYPE = "rgb_camera"
    LABEL = "RGB camera"
    EXAMPLE_PART = "Raspberry Pi Camera v2 (IMX219) / OV7670"
    INTERFACE = "CSI-2 (Pi) / DVP parallel (OV7670)"
    MASS_G = 3.0
    CURRENT_MA = 250.0
    DEFAULT_RATE_HZ = 10.0
    DESCRIPTION = ("Forward colour camera for teleoperation video, logging and future vision "
                   "(line/marker following). Rendered by the twin's PBR renderer; values approximate.")
    WIDTH, HEIGHT, FOVY = 320, 240, 48.8
    HOUSING = (0.006, 0.025, 0.024)
    HOUSING_MAT = "pcb"
    DEFAULT_MOUNT = {"x_mm": 92.0, "y_mm": 0.0, "z_mm": 47.0, "pitch_deg": 10.0}
    PARAMS = {
        **CameraSensor.PARAMS,
        "fovy_deg": dict(default=48.8, min=10.0, max=120.0, unit="deg",
                         help="vertical field of view (Pi Cam v2: 62.2 x 48.8 deg)"),
        "noise_dn": dict(default=2.0, min=0.0, max=20.0, unit="DN", help="read noise (8-bit counts, 1 sigma)"),
        "shot_noise": dict(default=0.35, min=0.0, max=3.0, unit="", help="shot-noise scale (sqrt(DN) units)"),
    }

    def _render(self, sim, ctx, cam):
        w, h = self.size()
        img = ctx.rgb(sim, cam, w, h)
        rn = float(self.p("noise_dn", 2.0))
        sn = float(self.p("shot_noise", 0.35))
        if rn > 0 or sn > 0:
            f = img.astype(np.float32)
            sigma = np.sqrt(rn * rn + (sn * sn) * f)
            f += self.rng.standard_normal(f.shape, dtype=np.float32) * sigma
            img = np.clip(f, 0, 255).astype(np.uint8)
        luma = float((img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114).mean())
        return self.reading(sim.t, {"mean_luma": round(luma, 1), "width": w, "height": h,
                                    "fovy_deg": self.fovy(), "frames": self.frames + 1},
                            {"mean_luma": "DN", "width": "px", "height": "px", "fovy_deg": "deg", "frames": ""},
                            image=img, extra={"backend": ctx.rgb_backend})
