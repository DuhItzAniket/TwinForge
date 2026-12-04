"""Smart-servo feedback (e.g. Robotis Dynamixel XL430-W250), SIMULATED.

"What if the robot had smart servos?": per joint present position, velocity, load and
temperature, read from the twin's existing arrays (MuJoCo joint state, actuator torque, servo
current model, ``s_temperature.thermal_state`` winding estimate), quantised like the XL430
registers (typical values, approximate):

* position: 4096 counts/rev (0.088 deg), velocity 0.229 rpm/LSB, load 0.1 % of stall torque,
  temperature 1 degC, input voltage 0.1 V; Protocol 2.0 sync-read at 1 Mbps (~100 Hz for 18).

The real robot's MG995s give no feedback at all; this sensor shows what the twin could log.
"""
from __future__ import annotations

import numpy as np

from .base import Sensor


class ServoFeedback(Sensor):
    TYPE = "servo_feedback"
    LABEL = "Smart-servo feedback"
    CATEGORY = "contact"
    EXAMPLE_PART = "Dynamixel XL430-W250 (x18)"
    INTERFACE = "TTL half-duplex UART 1 Mbps (Protocol 2.0)"
    MASS_G = 0.0                    # the servos replace the MG995s (mass is a servo choice)
    CURRENT_MA = 0.0
    DEFAULT_RATE_HZ = 50.0
    DESCRIPTION = ("Per-joint position, velocity, load (% stall) and winding temperature, as a smart servo "
                   "bus would report. Simulated from the twin's joint state and servo model.")
    PARAMS = {
        "pos_lsb_deg": dict(default=360.0 / 4096, min=0.0, max=5.0, unit="deg", help="position resolution"),
        "pos_noise_deg": dict(default=0.05, min=0.0, max=5.0, unit="deg", help="encoder noise, 1 sigma"),
        "vel_lsb_rpm": dict(default=0.229, min=0.0, max=10.0, unit="rpm", help="velocity resolution"),
        "load_noise_pct": dict(default=1.0, min=0.0, max=20.0, unit="%", help="load (current-sense) noise, 1 sigma"),
    }

    def attach(self, sim):
        super().attach(sim)
        info = sim.info
        self.names = [x for row in info.joint_names for x in row]
        self.stall = float(sim.cfg.servo.stall_torque_nm())
        self._temp = None

    def update(self, sim, t):
        try:                                   # keep the shared thermal model advancing every tick
            from .s_temperature import thermal_state
            self._temp = thermal_state(sim)
        except Exception:
            self._temp = None
        if not self.due(t):
            return None
        d, info = sim.data, sim.info
        q = np.degrees(d.qpos[info.qpos_flat])
        q = q + self.rng.normal(0, float(self.p("pos_noise_deg", 0.05)), q.size)
        lsb = float(self.p("pos_lsb_deg", 360.0 / 4096))
        if lsb > 0:
            q = np.round(q / lsb) * lsb
        rpm = d.qvel[info.qvel_flat] * 60.0 / (2 * np.pi)
        vl = float(self.p("vel_lsb_rpm", 0.229))
        if vl > 0:
            rpm = np.round(rpm / vl) * vl
        tel = sim.last_tel
        tau = np.asarray(getattr(tel, "joint_torques", np.zeros(q.size)), float)
        if tau.size != q.size:
            tau = np.zeros(q.size)
        load = 100.0 * tau / max(1e-6, self.stall)
        load = np.round((load + self.rng.normal(0, float(self.p("load_noise_pct", 1.0)), q.size)) * 10) / 10
        cur = np.asarray(getattr(tel, "servo_currents", np.zeros(q.size)), float)
        if cur.size != q.size:
            cur = np.zeros(q.size)
        temp = np.round(self._temp.T) if self._temp is not None else np.full(q.size, np.nan)
        v_in = round(float(getattr(sim.power.state, "v_rail", sim.cfg.servo.supply_v)), 1)
        k = int(np.argmax(np.abs(load)))
        return self.reading(t, {"max_load_pct": float(np.abs(load).max()), "mean_load_pct": float(np.abs(load).mean()),
                                "max_temp_c": float(np.nanmax(temp)) if np.isfinite(temp).any() else float("nan"),
                                "bus_v": v_in, "total_current_a": float(cur.sum())},
                            {"max_load_pct": "%", "mean_load_pct": "%", "max_temp_c": "degC", "bus_v": "V",
                             "total_current_a": "A"},
                            extra={"names": list(self.names), "position_deg": q, "velocity_rpm": rpm,
                                   "load_pct": load, "temp_c": temp, "current_a": cur,
                                   "target_deg": np.asarray(getattr(tel, "joint_target_deg", np.zeros(q.size))),
                                   "most_loaded": self.names[k]})
