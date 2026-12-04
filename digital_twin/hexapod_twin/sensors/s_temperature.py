"""Temperatures: ambient probe, buck-converter NTC and per-servo winding estimates, SIMULATED.

* Ambient: DS18B20 1-Wire probe (0.0625 degC resolution, +-0.5 degC accuracy, 750 ms
  conversion, ~30 s air time constant). Ambient per world (lab 26, meadow 28, forest 24,
  highlands 9, beach 31, desert 41, Mars -55 degC; approximate, tunable).
* Buck converter: ``hexapod_twin.power.BuckThermal`` (the twin's 2-node RC model of the SZBK
  module, MODEL ESTIMATE) driven by the live servo-rail current, read through a 10 k NTC on the
  heatsink (8 s lag, 10-bit ADC). This is the sensor that would have warned before the real
  buck failed inside the closed shell.
* Servo windings: one thermal RC per servo, P = I^2 R (R ~ V / I_stall ~ 2.4 Ohm for an MG995
  at 6 V), C ~ 12 J/K, R_th ~ 22 K/W to its local air (estimates). Coxa servos sit inside the
  shell, so their local air is BuckThermal's shell-air temperature; femur/tibia servos see
  ambient. Currents come from the twin's servo model (``Telemetry.servo_currents``).

``thermal_state(sim)`` exposes the shared estimator (used by the thermal camera too).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .base import Sensor
from .geo import sim_environment
from .noise import FirstOrderLag

SERVO_C_J_PER_K = 12.0
SERVO_RTH_K_PER_W = 22.0


class ThermalEstimator:
    """Shared buck + servo-winding thermal state of one sim (exact RC steps at <= 10 Hz)."""

    DT_MIN = 0.099

    def __init__(self, sim, enclosure: Optional[str] = None, ambient_c: Optional[float] = None):
        env = sim_environment(sim)
        self.ambient_c = float(env.get("temp_c", 25.0) if ambient_c is None else ambient_c)
        hw = getattr(sim.cfg, "hardware", None) or {}
        self.enclosure = enclosure or hw.get("enclosure") or "enclosed"
        self.buck = None
        try:
            from ..power import BuckThermal
            self.buck = BuckThermal(self.enclosure, ambient_c=self.ambient_c)
        except Exception:
            self.buck = None
        cfg = sim.cfg
        n = int(sim.info.act_flat.size)
        self.names = [f"{leg}_{j}" for leg, row in zip(sim.info.leg_names, sim.info.joint_names) for j in
                      [x.split("_", 1)[1] for x in row]]
        self.inside = np.array(["coxa" in nm for nm in self.names], dtype=bool)
        self.r_w = cfg.servo.supply_v / max(0.1, cfg.servo.stall_current_a)
        self.T = np.full(n, self.ambient_c)
        self.tau = SERVO_C_J_PER_K * SERVO_RTH_K_PER_W
        self.t = None
        self.v_rail = cfg.servo.supply_v

    def update(self, sim) -> "ThermalEstimator":
        t = float(sim.t)
        if self.t is None:
            self.t = t
            return self
        dt = t - self.t
        if dt < self.DT_MIN:          # thermal time constants are seconds: integrate at <= 10 Hz
            return self
        self.t = t
        tel = sim.last_tel
        i_rail = float(getattr(tel, "servo_current_a", 0.0) or 0.0)
        cur = np.asarray(getattr(tel, "servo_currents", None) if tel is not None else None, dtype=float)
        if cur is None or cur.size != self.T.size:
            cur = np.zeros(self.T.size)
        if self.buck is not None:
            self.buck.step(i_rail, self.cfg_v(sim), dt, v_in_v=float(getattr(sim.power.state, "v_batt", 11.1)))
            shell = self.buck.shell_c
        else:
            shell = self.ambient_c
        amb = np.where(self.inside, shell, self.ambient_c)
        t_ss = amb + cur * cur * self.r_w * SERVO_RTH_K_PER_W
        self.T += (t_ss - self.T) * (1.0 - math.exp(-dt / self.tau))
        return self

    @staticmethod
    def cfg_v(sim) -> float:
        return float(sim.cfg.servo.supply_v)

    @property
    def buck_c(self) -> float:
        return float(self.buck.temp_c) if self.buck is not None else float("nan")

    @property
    def shell_c(self) -> float:
        return float(self.buck.shell_c) if self.buck is not None else self.ambient_c


def thermal_state(sim) -> Optional[ThermalEstimator]:
    """The sim's shared ThermalEstimator (created lazily, advanced to sim.t)."""
    suite = getattr(sim, "sensors", None)
    store = getattr(suite, "shared", None)
    if store is None:
        store = sim.__dict__.setdefault("_sensor_shared", {})
    est = store.get("thermal")
    if est is None:
        est = ThermalEstimator(sim)
        store["thermal"] = est
    return est.update(sim)


class Temperature(Sensor):
    TYPE = "temperature"
    LABEL = "Temperatures (ambient, buck, servos)"
    CATEGORY = "environment"
    EXAMPLE_PART = "DS18B20 (1-Wire) + 10k NTC on the buck"
    INTERFACE = "1-Wire (D-pin) + analog (A-pin)"
    MASS_G = 4.0
    CURRENT_MA = 1.5
    DEFAULT_RATE_HZ = 1.0
    DESCRIPTION = ("Ambient probe, buck-converter heatsink NTC (BuckThermal model) and an 18-servo winding "
                   "temperature estimate (I^2R thermal RC). Simulated, model estimates.")
    DEFAULT_MOUNT = {"x_mm": -40.0, "y_mm": 0.0, "z_mm": 0.0}
    PARAMS = {
        "ambient_c": dict(default=None, min=-90.0, max=70.0, unit="degC", help="ambient (default: per world)"),
        "enclosure": dict(default=None, choices=[None, "enclosed", "vented", "fan"], unit="",
                          help="buck cooling (default: hardware.enclosure or 'enclosed', as built)"),
        "probe_tau_s": dict(default=30.0, min=0.1, max=600.0, unit="s", help="DS18B20 time constant in air"),
        "ntc_tau_s": dict(default=8.0, min=0.1, max=120.0, unit="s", help="NTC lag on the heatsink"),
        "noise_c": dict(default=0.1, min=0.0, max=5.0, unit="degC", help="read noise, 1 sigma"),
    }

    def attach(self, sim):
        super().attach(sim)
        self.ambient = float(self.p("ambient_c", sim_environment(sim).get("temp_c", 25.0)))
        self.offset = self.rng.normal(0.0, 0.25)
        self.probe = FirstOrderLag(float(self.p("probe_tau_s", 30.0)), self.ambient)
        self.ntc = FirstOrderLag(float(self.p("ntc_tau_s", 8.0)))
        self._t_prev = None
        self._est = None

    def update(self, sim, t):
        # the thermal model advances every tick (cheap) even between published samples
        suite = getattr(sim, "sensors", None)
        if self._est is None:
            store = getattr(suite, "shared", None)
            enc, amb = self.p("enclosure", None), self.p("ambient_c", None)
            cur = store.get("thermal") if store is not None else None
            # this sensor's enclosure/ambient params win, even if another sensor (servo feedback,
            # thermal camera) created the shared estimator earlier in the tick order
            if store is not None and (cur is None or (enc and cur.enclosure != enc)
                                      or (amb is not None and cur.ambient_c != float(amb))):
                store["thermal"] = ThermalEstimator(sim, enc, amb)
            self._est = thermal_state(sim)
        est = self._est.update(sim)
        if not self.due(t):
            return None
        dt = (t - self._t_prev) if self._t_prev is not None else 1.0 / self.rate_hz
        self._t_prev = t
        amb = float(self.probe.step(self.ambient, dt)) + self.offset + self.rng.normal(0, 0.02)
        amb = round(amb / 0.0625) * 0.0625
        buck_true = est.buck_c
        buck = float(self.ntc.step(buck_true, dt)) + self.rng.normal(0, float(self.p("noise_c", 0.1)))
        buck = round(buck / 0.25) * 0.25                     # ~0.25 degC per ADC step around 60-100 degC
        servo = est.T + self.rng.normal(0, float(self.p("noise_c", 0.1)), est.T.size)
        k = int(np.argmax(servo))
        status = est.buck.status if est.buck is not None else "n/a"
        return self.reading(t, {"ambient_c": amb, "buck_c": buck, "buck_true_c": buck_true, "shell_air_c": est.shell_c,
                                "servo_max_c": float(servo[k]), "servo_mean_c": float(servo.mean()),
                                "buck_loss_w": float(getattr(est.buck, "p_loss_w", 0.0) or 0.0)},
                            {"ambient_c": "degC", "buck_c": "degC", "buck_true_c": "degC", "shell_air_c": "degC",
                             "servo_max_c": "degC", "servo_mean_c": "degC", "buck_loss_w": "W"},
                            extra={"servo_c": servo.copy(), "servo_names": list(est.names), "hottest": est.names[k],
                                   "buck_status": status, "enclosure": est.enclosure,
                                   "buck_failed": bool(getattr(est.buck, "failed", False)),
                                   "note": "model estimates (BuckThermal + I^2R servo RC), not measurements"})
