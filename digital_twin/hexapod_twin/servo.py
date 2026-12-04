"""MG995 servo bank model.

Per joint, in this order (like the real signal chain):

1. firmware ``writeJoint()``: clamp to JOINT_MIN/MAX, convert to a pulse
   width ``NEUTRAL_US + (int)(deg * US_PER_DEG)`` (1 us quantisation, 500..2500 us);
2. the physical servo: actual angle = pulse_deg * gain + offset, where the
   gain/offset are this servo's calibration error (imperfection model);
3. servo slew: the internal target moves at most ``max_speed_rad_s(supply_v)``;
4. MuJoCo position actuator (kp sized for stall torque at ``stall_error_deg``,
   force limited to +-stall torque; joint damping = back-EMF).

Current per servo: ``I = idle + |tau|/tau_stall * (I_stall - idle)``.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .config import RobotConfig
from .kinematics import LegGeom

DEG = math.pi / 180.0


class ServoBank:
    def __init__(self, cfg: RobotConfig, legs: Sequence[LegGeom],
                 rng: Optional[np.random.Generator] = None):
        self.cfg = cfg
        self.legs = list(legs)
        self.n, self.dof = len(self.legs), cfg.dof_per_leg
        self.size = self.n * self.dof
        lim = np.array(cfg.joint_limits_deg.as_list(self.dof))
        self.lim_lo = np.tile(lim[:, 0], self.n)
        self.lim_hi = np.tile(lim[:, 1], self.n)
        self.offset_deg = np.zeros(self.size)
        self.gain = np.ones(self.size)
        imp = cfg.imperfection
        if imp.enabled:
            r = np.random.default_rng(imp.seed)
            self.offset_deg = r.normal(0.0, imp.servo_offset_std_deg, self.size)
            self.gain = 1.0 + r.normal(0.0, imp.servo_gain_std, self.size)
            for i, L in enumerate(self.legs):     # left/right coxa gain mismatch
                self.gain[i * self.dof] *= 1.0 + (0.5 if L.side == "L" else -0.5) * imp.stride_asymmetry
        self.supply_v = cfg.servo.supply_v
        self.max_speed = cfg.servo.max_speed_rad_s(self.supply_v)
        self.stall_nm = cfg.servo.stall_torque_nm(self.supply_v)
        self.desired_rad = np.zeros(self.size)   # physical target from the last command
        self.slewed_rad = np.zeros(self.size)    # internal (rate-limited) target
        self.enabled = np.zeros(self.size, dtype=bool)
        self.pulse_us = np.full(self.size, 1500, dtype=int)
        # systems hook (hexapod_twin.systems.actuators.LatencyLine): command latency + PWM-frame hold.
        # None (default) = ideal servo, unchanged behaviour.
        self.cmd_filter = None

    # ------------------------------------------------------------------
    def command(self, targets_deg: np.ndarray) -> np.ndarray:
        """Firmware writeJoint() for all joints. targets_deg: (n, dof) firmware
        degrees. Returns the physical target angles (rad, flat)."""
        a = np.asarray(targets_deg, dtype=float).reshape(-1)
        a = np.clip(a, self.lim_lo, self.lim_hi)                       # constrain()
        us_off = np.trunc(a * self.cfg.servo.us_per_deg).astype(int)    # (int) cast
        us = np.clip(1500 + us_off, 500, 2500)
        self.pulse_us = us
        pulse_deg = (us - 1500) / self.cfg.servo.us_per_deg
        self.desired_rad = (pulse_deg * self.gain + self.offset_deg) * DEG
        if self.cmd_filter is not None:
            self.cmd_filter.push(self.desired_rad)
        return self.desired_rad

    def ideal_angle_rad(self, firmware_deg: np.ndarray) -> np.ndarray:
        """Physical angle that a firmware angle produces on this servo (static map)."""
        a = np.clip(np.asarray(firmware_deg, dtype=float).reshape(-1), self.lim_lo, self.lim_hi)
        return (a * self.gain + self.offset_deg) * DEG

    def substep(self, dt: float) -> np.ndarray:
        """Advance the servo slew by dt; returns the ctrl vector (rad)."""
        step = self.max_speed * dt
        target = self.desired_rad if self.cmd_filter is None else self.cmd_filter.advance(dt)
        d = np.clip(target - self.slewed_rad, -step, step)
        self.slewed_rad = self.slewed_rad + d
        return self.slewed_rad

    def enable(self, idx: int, current_pos_rad: float) -> None:
        """Power on one servo; its internal target starts at its present position."""
        if not self.enabled[idx]:
            self.enabled[idx] = True
            self.slewed_rad[idx] = current_pos_rad

    def disable_all(self) -> None:
        self.enabled[:] = False

    def sync_positions(self, qpos_rad: np.ndarray) -> None:
        """Set the internal targets of the disabled servos to the measured positions."""
        q = np.asarray(qpos_rad, dtype=float).reshape(-1)
        self.slewed_rad = np.where(self.enabled, self.slewed_rad, q)

    # ------------------------------------------------------------------
    def currents(self, torques_nm: np.ndarray) -> np.ndarray:
        """Per-servo current (A) from the actuator torques (N*m)."""
        sc = self.cfg.servo
        u = np.minimum(np.abs(np.asarray(torques_nm).reshape(-1)) / self.stall_nm, 1.0)
        i = sc.idle_current_a + u * (sc.stall_current_a - sc.idle_current_a)
        return np.where(self.enabled, i, 0.0)

    def utilisation(self, torques_nm: np.ndarray) -> np.ndarray:
        """|tau| / tau_stall per servo (0..1)."""
        return np.minimum(np.abs(np.asarray(torques_nm).reshape(-1)) / self.stall_nm, 1.0)
