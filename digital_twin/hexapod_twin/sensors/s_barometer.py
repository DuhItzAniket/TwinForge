"""Barometric pressure / temperature / humidity sensor (Bosch BME280, I2C 0x76), SIMULATED.

Pressure = ISA troposphere (ICAO standard atmosphere) at the site altitude + the sensor's
world z:  p = p0 (1 - L h / T0)^(g0 M / (R L)),  p0 = 1013.25 hPa, T0 = 288.15 K,
L = 6.5 K/km (exponent 5.2559). Mars uses an isothermal exponential (610 Pa, H = 11.1 km),
approximate. Typical datasheet behaviour (approximate):

* RMS noise 1.3 Pa at standard oversampling (x4), ~0.2 Pa with x16 + IIR; we use ``noise_pa``;
* relative accuracy +-0.12 hPa: modelled as a slow Gauss-Markov offset (sigma 0.12 hPa, ~10 min);
* temperature +-0.5 degC (+ self-heating inside the shell), humidity +-3 %RH;
* relative altitude: pressure altitude minus the altitude at the first sample (boot), the way a
  firmware would zero it. 1 m of height ~ 12 Pa near sea level.
"""
from __future__ import annotations

import math

import numpy as np

from .base import Sensor
from .geo import ISA_P0, isa_altitude_m, pressure_pa, sim_environment
from .noise import FirstOrderLag, GaussMarkov


class Barometer(Sensor):
    TYPE = "barometer"
    LABEL = "Barometer + temp + humidity"
    CATEGORY = "environment"
    EXAMPLE_PART = "Bosch BME280"
    INTERFACE = "I2C 0x76"
    MASS_G = 1.0
    CURRENT_MA = 0.7
    DEFAULT_RATE_HZ = 25.0
    DESCRIPTION = ("ISA pressure at the site altitude + robot height, temperature and humidity; relative "
                   "altitude from pressure. Simulated, typical BME280 noise.")
    DEFAULT_MOUNT = {"x_mm": -20.0, "y_mm": 40.0, "z_mm": 10.0}
    PARAMS = {
        "noise_pa": dict(default=1.3, min=0.0, max=50.0, unit="Pa", help="RMS pressure noise (oversampling dependent)"),
        "offset_pa": dict(default=12.0, min=0.0, max=200.0, unit="Pa", help="slow offset drift, 1 sigma (rel. accuracy)"),
        "offset_tau_s": dict(default=600.0, min=1.0, max=86400.0, unit="s", help="offset drift correlation time"),
        "iir_tau_s": dict(default=0.0, min=0.0, max=5.0, unit="s", help="IIR filter time constant (0 = off)"),
        "qnh_hpa": dict(default=1013.25, min=900.0, max=1080.0, unit="hPa", help="sea-level pressure (weather)"),
        "site_alt_m": dict(default=None, min=-500.0, max=9000.0, unit="m", help="site altitude (default: per world)"),
        "temp_c": dict(default=None, min=-90.0, max=70.0, unit="degC", help="ambient (default: per world)"),
        "self_heat_c": dict(default=1.5, min=0.0, max=20.0, unit="degC", help="board warmer than ambient (inside shell)"),
        "rh_pct": dict(default=None, min=0.0, max=100.0, unit="%", help="relative humidity (default: per world)"),
    }

    def attach(self, sim):
        super().attach(sim)
        env = sim_environment(sim)
        self.env = env
        self.site_alt = float(self.p("site_alt_m", env.get("origin", (0, 0, 920.0))[2]))
        self.temp = float(self.p("temp_c", env.get("temp_c", 25.0)))
        self.rh = float(self.p("rh_pct", env.get("rh", 50.0)))
        self.qnh = float(self.p("qnh_hpa", 1013.25)) * 100.0
        self.off = GaussMarkov(float(self.p("offset_pa", 12.0)), float(self.p("offset_tau_s", 600.0)), self.rng)
        self.t_off = self.rng.normal(0, 0.25)
        self.h_off = self.rng.normal(0, 1.5)
        tau = float(self.p("iir_tau_s", 0.0))
        self.iir = FirstOrderLag(tau) if tau > 0 else None
        self.alt0 = None
        self._t_prev = None

    def update(self, sim, t):
        if not self.due(t):
            return None
        dt = (t - self._t_prev) if self._t_prev is not None else 1.0 / self.rate_hz
        self._t_prev = t
        p_w, _ = self.world_pose(sim)
        h = self.site_alt + float(p_w[2])
        p_true = pressure_pa(h, self.env, self.qnh)
        p = p_true + float(self.off.step(dt)[0]) + self.rng.normal(0, float(self.p("noise_pa", 1.3)))
        if self.iir is not None:
            p = float(self.iir.step(p, dt))
        p = round(p / 0.18) * 0.18                              # 20-bit output, ~0.18 Pa LSB
        mars = self.env.get("planet") == "mars"
        alt = isa_altitude_m(p, self.qnh) if not mars else -11100.0 * math.log(max(p, 1e-3) / 610.0)
        if self.alt0 is None:
            self.alt0 = alt
        temp = self.temp + float(self.p("self_heat_c", 1.5)) + self.t_off + self.rng.normal(0, 0.01)
        rh = float(np.clip(self.rh + self.h_off + self.rng.normal(0, 0.05), 0, 100))
        in_range = 30000.0 <= p <= 110000.0                   # BME280 operating range 300-1100 hPa
        return self.reading(t, {"pressure_hpa": p / 100.0, "temp_c": round(temp, 2), "humidity_pct": round(rh, 2),
                                "alt_m": alt, "rel_alt_m": alt - self.alt0, "true_pressure_hpa": p_true / 100.0,
                                "true_alt_m": h},
                            {"pressure_hpa": "hPa", "temp_c": "degC", "humidity_pct": "%RH", "alt_m": "m",
                             "rel_alt_m": "m", "true_pressure_hpa": "hPa", "true_alt_m": "m"},
                            valid=in_range,
                            extra={"qnh_hpa": self.qnh / 100.0, "model": "Mars exponential" if mars else "ISA",
                                   "status": "ok" if in_range else "outside the 300-1100 hPa range (not specified)"})
