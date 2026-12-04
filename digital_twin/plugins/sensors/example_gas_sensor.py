"""EXAMPLE PLUGIN: an MQ-135 air-quality (CO2 / VOC) sensor in ONE Python file.

This file shows how anyone adds a brand-new sensor to Hexapod Twin without touching the core:

1. drop a ``.py`` file into ``digital_twin/plugins/sensors/`` (or
   ``%LOCALAPPDATA%/HexapodTwin/plugins/sensors/``);
2. subclass ``hexapod_twin.sensors.Sensor``, give it a unique ``TYPE`` and its catalogue data;
3. implement ``update(sim, t)`` (rate-limit with ``self.due(t)``) and return ``self.reading(...)``;
4. reference the type in a robot config: ``{"type": "gas_sensor", "name": "air", "params": {...}}``.

It is discovered automatically (``hexapod_twin.sensors.SENSOR_TYPES["gas_sensor"]``), shows up in
the Sensor Lab dashboard as a generic tile, is logged to CSV, and the hardware tab lists it.

The model (SIMULATED, approximate):
* a synthetic gas plume: one ground-level source per world (default 2.5 m ahead and 1 m left of
  the spawn), steady 3-D advection-diffusion solution for a point source in a uniform wind
  (Roberts):  C = C_bg + A / r * exp(-U (r - x_down) / (2 K)),  with a slowly meandering wind;
* the MQ-135 response curve Rs/R0 = (ppm / 116.6) ^ (-1 / 2.769) (the commonly used CO2 fit to the
  datasheet chart), a 10 kOhm load resistor, 5 V supply and 10-bit ADC; the "firmware" inverts it
  to estimate ppm, exactly as a real sketch would;
* the slow metal-oxide response (first-order lag, ~6 s) and a heater warm-up period.
"""
from __future__ import annotations

import math

import numpy as np

from hexapod_twin.sensors import Sensor

A_CO2, B_CO2 = 116.6020682, -2.769034857      # ppm = A * (Rs/R0)^B   (MQ-135, CO2 curve fit)

# where the plume source sits, relative to the spawn (forward, left) in metres, per world ambient
SOURCE_OFFSETS = {"lab": (2.0, 1.2), "forest": (3.0, -1.0), "desert": (2.5, 1.5), "mars": (3.0, 0.0)}


class GasSensor(Sensor):
    TYPE = "gas_sensor"
    LABEL = "Gas / air quality (plugin)"
    CATEGORY = "custom"
    EXAMPLE_PART = "Winsen MQ-135"
    INTERFACE = "analog (A-pin) + 5 V heater"
    MASS_G = 8.0
    CURRENT_MA = 150.0                 # heater ~ 800 mW
    DEFAULT_RATE_HZ = 5.0
    DESCRIPTION = ("EXAMPLE PLUGIN (one file): MQ-135 CO2/VOC sensor in a synthetic gas plume with "
                   "diffusion-like falloff and the slow MOS response. Simulated, approximate.")
    DEFAULT_MOUNT = {"x_mm": 100.0, "y_mm": -40.0, "z_mm": 30.0}
    PARAMS = {
        "background_ppm": dict(default=420.0, min=0.0, max=5000.0, unit="ppm", help="clean-air CO2"),
        "source_ppm_1m": dict(default=900.0, min=0.0, max=1e5, unit="ppm", help="excess concentration 1 m from the source"),
        "source_x": dict(default=None, min=-200.0, max=200.0, unit="m", help="source x (default: per world)"),
        "source_y": dict(default=None, min=-200.0, max=200.0, unit="m", help="source y (default: per world)"),
        "wind_m_s": dict(default=0.3, min=0.0, max=10.0, unit="m/s", help="mean wind speed"),
        "wind_dir_deg": dict(default=None, min=-180.0, max=180.0, unit="deg",
                             help="wind blows TOWARD this direction, CCW from +X (default: from the source toward the spawn)"),
        "diffusivity": dict(default=0.08, min=0.001, max=5.0, unit="m2/s", help="turbulent (eddy) diffusivity"),
        "tau_s": dict(default=6.0, min=0.1, max=120.0, unit="s", help="sensor response time constant"),
        "warmup_s": dict(default=15.0, min=0.0, max=600.0, unit="s", help="heater warm-up (readings invalid)"),
        "r0_kohm": dict(default=76.63, min=1.0, max=1000.0, unit="kOhm", help="sensor resistance in clean air (calibrated)"),
        "rl_kohm": dict(default=10.0, min=0.5, max=100.0, unit="kOhm", help="load resistor"),
    }

    def attach(self, sim):
        super().attach(sim)
        info = sim.info
        sx, sy, _ = info.spawn_pos
        yaw = info.spawn_yaw
        amb = getattr(getattr(sim, "world", None), "ambient", "") or ""
        fwd, left = SOURCE_OFFSETS.get(amb, (2.5, 1.0))
        x = self.p("source_x", None)
        y = self.p("source_y", None)
        self.src = np.array([sx + fwd * math.cos(yaw) - left * math.sin(yaw) if x is None else float(x),
                             sy + fwd * math.sin(yaw) + left * math.cos(yaw) if y is None else float(y),
                             0.05])
        wd = self.p("wind_dir_deg", None)
        self.wind0 = math.radians(float(wd)) if wd is not None else math.atan2(sy - self.src[1], sx - self.src[0]) + math.radians(15.0)
        self.wind_phase = 0.0
        self.y = None
        self.t0 = None
        self.t_prev = None

    def concentration(self, p, wind_dir_rad: float) -> float:
        """Plume concentration (ppm) at world point p for a given wind direction."""
        bg = float(self.p("background_ppm", 420.0))
        A = float(self.p("source_ppm_1m", 900.0))
        U = float(self.p("wind_m_s", 0.3))
        K = float(self.p("diffusivity", 0.08))
        d = np.asarray(p, float) - self.src
        r = max(0.15, float(np.linalg.norm(d)))
        x_down = d[0] * math.cos(wind_dir_rad) + d[1] * math.sin(wind_dir_rad)
        return bg + A / r * math.exp(-U * (r - x_down) / (2.0 * K))

    def update(self, sim, t):
        if not self.due(t):
            return None
        if self.t0 is None:
            self.t0 = t
        dt = (t - self.t_prev) if self.t_prev is not None else 1.0 / self.rate_hz
        self.t_prev = t
        # slowly meandering wind (+-25 deg), so the plume flickers like a real one
        self.wind_phase += dt
        wd = self.wind0 + math.radians(25.0) * math.sin(0.13 * self.wind_phase) \
            * math.sin(0.051 * self.wind_phase + 1.0)
        pos, _ = self.world_pose(sim)
        c_true = self.concentration(pos, wd)
        # MOS response: first-order lag on the gas concentration seen by the sensing layer
        a = 1.0 - math.exp(-dt / float(self.p("tau_s", 6.0)))
        self.y = c_true if self.y is None else self.y + a * (c_true - self.y)
        warm = t - self.t0
        warmup = float(self.p("warmup_s", 15.0))
        bias = 1.0 + (1.5 * math.exp(-3.0 * warm / warmup) if warmup > 0 else 0.0)   # cold heater reads high
        ratio = (max(self.y, 1.0) / A_CO2) ** (1.0 / B_CO2) / bias                     # Rs / R0
        r0 = float(self.p("r0_kohm", 76.63))
        rl = float(self.p("rl_kohm", 10.0))
        rs = ratio * r0
        v = 5.0 * rl / (rs + rl) + self.rng.normal(0, 0.004)
        adc = int(np.clip(round(v / 5.0 * 1023), 1, 1022))
        # what the firmware would compute from the ADC count
        v_adc = adc * 5.0 / 1023
        rs_est = rl * (5.0 - v_adc) / v_adc
        ppm_est = A_CO2 * (rs_est / r0) ** B_CO2
        return self.reading(t, {"co2_ppm": ppm_est, "true_ppm": c_true, "v_out": v_adc, "adc": adc,
                                "rs_r0": rs_est / r0, "source_dist_m": float(np.linalg.norm(pos[:2] - self.src[:2]))},
                            {"co2_ppm": "ppm", "true_ppm": "ppm", "v_out": "V", "adc": "counts", "rs_r0": "",
                             "source_dist_m": "m"},
                            valid=warm >= warmup,
                            extra={"source_xyz": self.src.copy(), "wind_dir_deg": math.degrees(wd),
                                   "status": "warming up" if warm < warmup else "ok",
                                   "note": "example plugin; synthetic plume, approximate MQ-135 curve"})
