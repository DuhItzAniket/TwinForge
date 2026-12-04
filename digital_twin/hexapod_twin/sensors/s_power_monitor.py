"""Servo-rail power monitor (TI INA219 current / voltage monitor), SIMULATED.

Bus voltage, shunt current and power of the 6 V servo rail from the twin's PowerModel and
servo-current model, plus battery voltage/SOC and energy used (coulomb counting, the way the
firmware would do it). Typical INA219 values (approximate):

* bus voltage 0-26 V, 4 mV LSB; shunt +-320 mV, 10 uV LSB. The stock breakout has a 100 mOhm
  shunt (3.2 A full scale: it CLIPS on the 10-14 A servo rail); fit 10 mOhm (32 A, 1 mA LSB),
* gain error +-0.5 % (a fixed per-part error), offset +-10 uV,
* DEFAULT I2C ADDRESS 0x40, which collides with the left PCA9685 servo driver (also 0x40):
  0x41 (A0 = VS) is taken by the right PCA9685 too, so strap A1 = VS, A0 = GND -> 0x44
  (the hardware validator flags this).
"""
from __future__ import annotations

import numpy as np

from .base import Sensor


class PowerMonitor(Sensor):
    TYPE = "power_monitor"
    LABEL = "Power monitor (servo rail)"
    CATEGORY = "power"
    EXAMPLE_PART = "TI INA219 breakout"
    INTERFACE = "I2C 0x40 (default; straps 0x40-0x4F)"
    MASS_G = 3.0
    CURRENT_MA = 1.0
    DEFAULT_RATE_HZ = 20.0
    DESCRIPTION = ("Servo-rail voltage, current and power, battery SOC and energy used, with INA219 "
                   "quantisation and gain error. Simulated from the twin's power model.")
    PARAMS = {
        "address": dict(default="0x40", choices=["0x40", "0x41", "0x44", "0x45"], unit="",
                        help="I2C address (0x40 default collides with the left PCA9685!)"),
        "shunt_mohm": dict(default=None, min=0.5, max=100.0, unit="mOhm",
                           help="shunt resistor (default: hardware.shunt_mohm, else the stock board's 100 mOhm = 3.2 A full scale)"),
        "gain_err_pct": dict(default=0.5, min=0.0, max=5.0, unit="%", help="gain error, 1 sigma (per part)"),
        "noise_lsb": dict(default=1.0, min=0.0, max=20.0, unit="LSB", help="read noise, 1 sigma"),
    }

    def __init__(self, name, params=None, mount=None, cfg=None):
        super().__init__(name, params, mount, cfg)
        hw = (getattr(cfg, "hardware", None) or {}) if cfg is not None else {}
        addrs = hw.get("i2c_addresses") or {}
        self.address = str(addrs.get(self.name) or addrs.get(self.TYPE) or self.p("address", "0x40"))
        sh = self.params.get("shunt_mohm") or hw.get("shunt_mohm") or 100.0
        self.shunt_mohm = float(sh)

    def info(self):
        d = super().info()
        d["interface"] = f"I2C {self.address}"
        d["shunt_mohm"] = self.shunt_mohm
        return d

    def attach(self, sim):
        super().attach(sim)
        self.gain_i = 1.0 + self.rng.normal(0, float(self.p("gain_err_pct", 0.5)) / 100.0)
        self.gain_v = 1.0 + self.rng.normal(0, 0.002)
        self.lsb_a = 10e-6 / (self.shunt_mohm / 1000.0)
        self.fs_a = 0.32 / (self.shunt_mohm / 1000.0)
        self.e_wh = 0.0
        self.ah = 0.0
        self._t_prev = None

    def update(self, sim, t):
        if not self.due(t):
            return None
        dt = (t - self._t_prev) if self._t_prev is not None else 0.0
        self._t_prev = t
        ps = sim.power.state
        nl = float(self.p("noise_lsb", 1.0))
        i_true = float(min(ps.i_rail, sim.cfg.power.buck_limit_a) if ps.buck_limited else ps.i_rail)
        v_true = float(ps.v_rail)
        i = i_true * self.gain_i + self.rng.normal(0, nl) * self.lsb_a
        i = float(np.clip(round(i / self.lsb_a) * self.lsb_a, -self.fs_a, self.fs_a))
        v = v_true * self.gain_v - i * self.shunt_mohm / 1000.0 + self.rng.normal(0, nl) * 0.004
        v = round(v / 0.004) * 0.004
        p = v * i
        self.e_wh += p * dt / 3600.0
        self.ah += i * dt / 3600.0
        return self.reading(t, {"bus_v": v, "current_a": i, "power_w": p, "energy_wh": self.e_wh, "charge_ah": self.ah,
                                "vbat_v": float(ps.v_batt), "soc_pct": 100.0 * float(sim.power.soc),
                                "batt_current_a": float(ps.i_batt), "buck_limited": bool(ps.buck_limited)},
                            {"bus_v": "V", "current_a": "A", "power_w": "W", "energy_wh": "Wh", "charge_ah": "Ah",
                             "vbat_v": "V", "soc_pct": "%", "batt_current_a": "A", "buck_limited": ""},
                            extra={"address": self.address, "full_scale_a": self.fs_a, "shunt_mohm": self.shunt_mohm,
                                   "clipping": bool(abs(i) >= self.fs_a * 0.999),
                                   "true_current_a": i_true, "battery_energy_wh": float(sim.power.energy_wh)})
