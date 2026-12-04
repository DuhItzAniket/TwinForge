"""ActuatorModel: per-joint actuator physics on top of the MuJoCo position servos.

Only active when ``cfg.hardware["systems"]`` is on (see ``RobotSystems``).

Command latency (always on with systems)
----------------------------------------
The real signal chain is Mega -> I2C -> PCA9685 -> PWM pulse -> servo electronics -> motor.
A new pulse width written over I2C appears at the start of the PCA9685's next PWM frame;
the servo measures the pulse (it is ~1.5 ms long) and refreshes its drive. Modelled as::

    command at t_c  -> latched at the next frame boundary b >= t_c   (zero-order hold, frame T_f)
                    -> applied at b + T_e                            (electronics latency)
    latency = (b - t_c) + T_e,  mean T_f/2 + T_e for a free-running PWM clock

``T_f`` is ``1000 / hardware["pwm_hz"]`` if given (PCA9685 at 50 Hz on the robot as built), else the
actuator's own command frame (analog 20 ms, digital ~3.3 ms). Smart (bus) servos are not behind the
PCA9685, so ``pwm_hz`` does not apply to them: their own bus/loop period (~1 ms) or
``hardware["bus_frame_ms"]`` is used. The PWM clock phase
relative to the control loop is ``hardware["pwm_phase_ms"]`` (default T_f/2, the average case).
The line is advanced on the physics substep grid (2 ms), so the applied time is rounded up to it.

Dead band: a latched target that moves by less than the dead-band half-width is ignored (the servo
holds its previous target), as the servo's comparator does.

Coupling (only with ``couple_physics``)
---------------------------------------
* Voltage: the torque limit (MuJoCo ``forcerange``) follows the stall torque at the actual servo
  voltage, and the slew speed follows the no-load speed at that voltage.
* Temperature: torque falls as the winding heats (copper resistance +0.393 %/K, magnet flux
  -0.19 %/K ferrite or -0.12 %/K NdFeB): ``k_T = (1 - beta (T - 25)) / (1 + alpha (T - 25))``,
  capped at 1. A burnt winding (thermal FAILED) makes the joint limp (facade).

Heat split per servo (input to the thermal network)
---------------------------------------------------
``P_elec = V * I`` (I from ``ServoBank.currents``), ``P_cu = (I - I_idle)^2 * R_w(T)`` into the winding,
the rest minus the positive mechanical output ``tau * omega`` into the case (electronics, gear losses);
mechanical work absorbed by a back-driven joint (``tau * omega < 0``) is also released in the case.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

from . import couple_enabled
from .actuator_db import ActuatorProfile

ALPHA_CU = 0.00393          # 1/K copper resistance tempco
BETA_FERRITE = 0.0019       # 1/K remanence loss, ferrite magnets (hobby servo motors)
BETA_NDFEB = 0.0012         # 1/K NdFeB (Dynamixel motors)


class LatencyLine:
    """Delay line + zero-order hold on a vector of targets (see the module doc).

    ``push(values)`` registers a new command at the line's clock; ``advance(dt)`` moves the clock
    and returns the targets the servo electronics act on. ``latency_s`` is the age of the applied
    command when it was applied (per element)."""

    def __init__(self, n: int, frame_s: float, delay_s: float, phase_s: Optional[float] = None,
                 deadband_rad: float = 0.0, init: Optional[np.ndarray] = None):
        self.n = int(n)
        self.frame_s = max(1e-4, float(frame_s))
        self.delay_s = max(0.0, float(delay_s))
        self.phase_s = (0.5 * self.frame_s if phase_s is None else float(phase_s)) % self.frame_s
        self.deadband = float(deadband_rad)
        self.held = np.zeros(self.n) if init is None else np.array(init, float).reshape(-1).copy()
        self.reset_clock()

    def reset_clock(self) -> None:
        self.clock = 0.0
        self.next_frame = self.phase_s if self.phase_s > 0 else self.frame_s
        self._cmd = self.held.copy()
        self._cmd_t = -1.0                    # time of the newest command (-1: none yet)
        self._latched_t = -2.0                # time of the newest latched command
        self._pending: List[tuple] = []       # (apply_time, values, cmd_time)
        self.latency_s = np.zeros(self.n)
        self.last_latency_s = 0.0
        self.n_applied = 0

    @property
    def expected_latency_s(self) -> float:
        """Mean command latency for a free-running PWM clock: T_f / 2 + T_e."""
        return 0.5 * self.frame_s + self.delay_s

    def push(self, values) -> None:
        self._cmd = np.asarray(values, float).reshape(-1).copy()
        self._cmd_t = self.clock

    def advance(self, dt: float) -> np.ndarray:
        self.clock += float(dt)
        eps = 1e-9
        while self.next_frame <= self.clock + eps:
            b = self.next_frame
            if self._cmd_t >= 0 and self._cmd_t <= b + eps and self._cmd_t != self._latched_t:
                self._pending.append((b + self.delay_s, self._cmd, self._cmd_t))
                self._latched_t = self._cmd_t
            self.next_frame = b + self.frame_s
        while self._pending and self._pending[0][0] <= self.clock + eps:
            _, v, tc = self._pending.pop(0)
            if self.deadband > 0:
                move = np.abs(v - self.held) > self.deadband
                self.held = np.where(move, v, self.held)
            else:
                self.held = v.copy()
            self.last_latency_s = self.clock - tc
            self.latency_s[:] = self.last_latency_s
            self.n_applied += 1
        return self.held


class ActuatorModel:
    """Per-joint actuator extras for ``sim`` with actuator ``profile`` (see the module doc)."""

    def __init__(self, sim, profile: ActuatorProfile, hw: dict, names: Sequence[str]):
        self.sim = sim
        self.profile = profile
        self.hw = hw
        self.names = list(names)
        self.n = len(self.names)
        cfg = sim.cfg
        self.couple = couple_enabled(cfg)
        self.v_nom = float(cfg.servo.supply_v)
        # PWM servos are refreshed by the PCA9685 frame (hardware["pwm_hz"]); bus (smart) servos are not
        # behind the PCA9685: a packet is executed on arrival, so their own bus/loop period applies
        # (hardware["bus_frame_ms"] overrides it).
        pwm_hz = hw.get("pwm_hz")
        if profile.type == "smart servo":
            self.frame_ms = float(hw.get("bus_frame_ms", profile.pwm_frame_ms))
        else:
            self.frame_ms = 1000.0 / float(pwm_hz) if pwm_hz else float(profile.pwm_frame_ms)
        self.delay_ms = float(hw.get("electronics_latency_ms", profile.electronics_latency_ms))
        phase = hw.get("pwm_phase_ms")
        self.deadband_rad = profile.deadband_rad(cfg.servo.us_per_deg) if hw.get("deadband", True) else 0.0
        self.line = LatencyLine(self.n, self.frame_ms / 1000.0, self.delay_ms / 1000.0,
                                None if phase is None else float(phase) / 1000.0, self.deadband_rad,
                                init=sim.data.qpos[sim.info.qpos_flat])
        sim.servos.cmd_filter = self.line            # servo.py hook (None = ideal servo)
        self.stall_nom = float(cfg.servo.stall_torque_nm(self.v_nom))
        self.speed_nom = float(cfg.servo.max_speed_rad_s(self.v_nom))
        self.forcerange0 = np.array(sim.info.forcerange, float).copy()
        ids = sim.info.act_flat                       # a previous coupled run may have changed the model
        sim.model.actuator_forcerange[ids, 0] = -self.forcerange0
        sim.model.actuator_forcerange[ids, 1] = self.forcerange0
        self.idle_a = float(cfg.servo.idle_current_a)
        self.r_w = float(profile.winding_resistance_ohm)
        self.beta = BETA_NDFEB if profile.type == "smart servo" else BETA_FERRITE
        self.gear_eff = float(profile.gear_efficiency)
        self._applied_scale = np.ones(self.n)
        self.torque_scale = np.ones(self.n)       # available / nominal torque (voltage x temperature)
        self.reset()

    def reset(self) -> None:
        self.line.reset_clock()
        z = np.zeros(self.n)
        self.current_a, self.power_w, self.mech_w = z.copy(), z.copy(), z.copy()
        self.winding_w, self.case_w = z.copy(), z.copy()
        self.torque_nm, self.avail_nm = z.copy(), np.full(self.n, self.stall_nom)
        self.v_servo = np.full(self.n, self.v_nom)
        self.cmd_deg, self.pos_deg, self.err_deg = z.copy(), z.copy(), z.copy()
        self.energy_j = dict(electrical=0.0, mechanical_out=0.0, absorbed=0.0, heat=0.0, copper=0.0)
        self.peak_pct = 0.0

    # ------------------------------------------------------------------
    @staticmethod
    def temp_derate(temp_c, beta: float = BETA_FERRITE) -> np.ndarray:
        dT = np.asarray(temp_c, float) - 25.0
        k = (1.0 - beta * dT) / (1.0 + ALPHA_CU * dT)
        return np.clip(k, 0.05, 1.0)

    def voltage_scale(self, v) -> np.ndarray:
        """Stall torque at voltage v relative to the nominal supply."""
        v = np.asarray(v, float)
        sc = self.sim.cfg.servo
        t = (sc.stall_torque_kgcm_4v8 + (sc.stall_torque_kgcm_6v - sc.stall_torque_kgcm_4v8) * (v - 4.8) / 1.2)
        return np.clip(t / max(1e-9, sc.stall_torque_kgcm(self.v_nom)), 0.0, 2.0)

    def update(self, tel, dt: float, v_joint: np.ndarray, temp_w: np.ndarray, i_scale=None) -> dict:
        """Per-joint outputs + heat split for one tick. Returns {winding_w, case_w, current_a}.
        ``i_scale``: delivered / demanded current per joint (the rail's current limit), default 1."""
        sim = self.sim
        d, info = sim.data, sim.info
        I = np.asarray(tel.servo_currents, float)
        if I.size != self.n:
            I = np.zeros(self.n)
        if i_scale is not None:
            I = I * np.asarray(i_scale, float)
        tau = np.asarray(tel.joint_torques, float) if np.size(tel.joint_torques) == self.n else np.zeros(self.n)
        omega = d.qvel[info.qvel_flat]
        v = np.asarray(v_joint, float)
        p_el = v * I
        en = I > 0
        i_m = np.where(en, np.maximum(I - self.idle_a, 0.0), 0.0)
        r_t = self.r_w * (1.0 + ALPHA_CU * (np.asarray(temp_w, float) - 25.0))
        p_cu = np.minimum(i_m * i_m * r_t, p_el)
        p_mech = tau * omega
        p_out = np.clip(p_mech, 0.0, None)
        p_out = np.minimum(p_out, np.maximum(p_el - p_cu, 0.0))     # cannot deliver more than it draws
        absorbed = np.where(en, np.clip(-p_mech, 0.0, None), 0.0)
        case = np.maximum(p_el - p_cu - p_out, 0.0) + absorbed
        self.current_a, self.power_w, self.mech_w = I, p_el, p_out
        self.winding_w, self.case_w = p_cu, case
        self.torque_nm = tau
        self.v_servo = v
        k_v = self.voltage_scale(v) if self.couple else np.ones(self.n)
        k_t = self.temp_derate(temp_w, self.beta) if self.couple else np.ones(self.n)
        self.avail_nm = self.stall_nom * k_v * k_t
        self.cmd_deg = np.asarray(tel.joint_target_deg, float)
        self.pos_deg = np.asarray(tel.joint_pos_deg, float)
        self.err_deg = np.degrees(sim.servos.desired_rad) - self.pos_deg
        e = self.energy_j
        e["electrical"] += float(p_el.sum()) * dt
        e["mechanical_out"] += float(p_out.sum()) * dt
        e["absorbed"] += float(absorbed.sum()) * dt
        e["copper"] += float(p_cu.sum()) * dt
        e["heat"] += float((p_cu + case).sum()) * dt
        return {"winding_w": p_cu, "case_w": case, "current_a": I}

    def apply_coupling(self, v_joint: np.ndarray, temp_w: np.ndarray) -> None:
        """couple_physics: torque limit and slew speed follow rail voltage and winding temperature."""
        k = self.voltage_scale(v_joint) * self.temp_derate(temp_w, self.beta)
        self.torque_scale = k
        if np.max(np.abs(k - self._applied_scale)) > 0.003:
            self._applied_scale = k.copy()
            self.write_forcerange()
        sc = self.sim.cfg.servo
        vv = np.asarray(v_joint, float)
        w48 = math.radians(60.0) / sc.speed_s60_4v8
        w6 = math.radians(60.0) / sc.speed_s60_6v
        self.sim.servos.max_speed = np.maximum(0.1, w48 + (w6 - w48) * (vv - 4.8) / 1.2)

    def write_forcerange(self) -> None:
        """Write the torque limits this model has applied into the MuJoCo model (also after a restore)."""
        m, ids = self.sim.model, self.sim.info.act_flat
        fr = self.forcerange0 * self._applied_scale
        m.actuator_forcerange[ids, 0] = -fr
        m.actuator_forcerange[ids, 1] = fr

    # ------------------------------------------------------------------
    def profile_summary(self) -> dict:
        s = self.profile.summary(self.v_nom)
        s.update(frame_ms=round(self.frame_ms, 3), electronics_ms=self.delay_ms,
                 expected_latency_ms=round(1000 * self.line.expected_latency_s, 3),
                 deadband_deg=round(math.degrees(2 * self.deadband_rad), 4))
        return s

    def joints_snapshot(self, temp_w) -> List[dict]:
        tw = np.asarray(temp_w, float)
        pct = 100.0 * np.abs(self.torque_nm) / np.maximum(self.avail_nm, 1e-9)
        lat = 1000.0 * self.line.latency_s
        en = self.sim.servos.enabled
        out = []
        for i, nm in enumerate(self.names):
            out.append(dict(name=nm, cmd_deg=round(float(self.cmd_deg[i]), 3) if self.cmd_deg.size == self.n else 0.0,
                            pos_deg=round(float(self.pos_deg[i]), 3), err_deg=round(float(self.err_deg[i]), 3),
                            torque_nm=round(float(self.torque_nm[i]), 4),
                            torque_available_nm=round(float(self.avail_nm[i]), 4),
                            torque_pct_available=round(float(pct[i]), 2), current_a=round(float(self.current_a[i]), 4),
                            voltage_v=round(float(self.v_servo[i]), 3), power_w=round(float(self.power_w[i]), 3),
                            heat_w=round(float(self.winding_w[i] + self.case_w[i]), 3), temp_c=round(float(tw[i]), 2),
                            saturated=bool(pct[i] >= 98.0), latency_ms=round(float(lat[i]), 3),
                            enabled=bool(en[i])))
        return out

    def totals(self) -> dict:
        pct = 100.0 * np.abs(self.torque_nm) / np.maximum(self.avail_nm, 1e-9)
        return dict(current_a=round(float(self.current_a.sum()), 4), power_w=round(float(self.power_w.sum()), 3),
                    mech_w=round(float(self.mech_w.sum()), 3),
                    heat_w=round(float((self.winding_w + self.case_w).sum()), 3),
                    max_torque_pct=round(float(pct.max()) if pct.size else 0.0, 2),
                    saturated=int((pct >= 98.0).sum()),
                    latency_ms=round(1000.0 * self.line.last_latency_s, 3),
                    expected_latency_ms=round(1000.0 * self.line.expected_latency_s, 3),
                    energy_wh={k: round(v / 3600.0, 6) for k, v in self.energy_j.items()})
