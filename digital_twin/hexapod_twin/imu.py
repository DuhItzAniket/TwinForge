"""Simulated MPU6050 + the firmware's complementary filter.

The physics engine gives the true angular velocity (rad/s) and the specific
force (m/s^2) in the IMU frame (X forward, Y left, Z up). This module adds a
constant random gyro bias (uniform in +-gyro_bias_dps), white noise,
16-bit quantisation (65.5 LSB/(deg/s), 16384 LSB/g) and then runs exactly the
firmware's ``imuInit()`` bias calibration and ``imuUpdate()`` filter:

    roll  = a*(roll  + gx*dt) + (1-a)*atan2(ay, az)
    pitch = a*(pitch - gy*dt) + (1-a)*atan2(ax, sqrt(ay^2 + az^2))
    if |gz| > 0.3: yaw += gz*dt                 (deg, continuous)
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

from .config import G, RobotConfig

RAD2DEG = 180.0 / math.pi


class SimIMU:
    def __init__(self, cfg: RobotConfig, rng: Optional[np.random.Generator] = None):
        self.cfg = cfg
        self.rng = rng if rng is not None else np.random.default_rng(0)
        ic = cfg.imu
        # constant (turn-on) bias of this particular chip, deg/s
        self.true_bias_dps = self.rng.uniform(-ic.gyro_bias_dps, ic.gyro_bias_dps, 3)
        self.bias_est_dps = np.zeros(3)
        self.roll = self.pitch = self.yaw = 0.0
        self.ok = True
        self.calibrated = False
        self.gz_dps = 0.0          # last bias-corrected rates (telemetry)
        self.gx_dps = self.gy_dps = 0.0

    # -------------------- raw sensor model --------------------
    def raw_gyro_dps(self, gyro_rad_s) -> np.ndarray:
        """True rate (rad/s) -> what the chip reports, in deg/s (biased, noisy, quantised)."""
        ic = self.cfg.imu
        g = np.asarray(gyro_rad_s, dtype=float) * RAD2DEG + self.true_bias_dps
        if ic.gyro_noise_dps > 0:
            g = g + self.rng.normal(0.0, ic.gyro_noise_dps, 3)
        lsb = ic.gyro_lsb_per_dps
        return np.clip(np.round(g * lsb), -32768, 32767) / lsb

    def raw_accel_g(self, accel_m_s2) -> np.ndarray:
        ic = self.cfg.imu
        a = np.asarray(accel_m_s2, dtype=float) / G
        if ic.accel_noise_g > 0:
            a = a + self.rng.normal(0.0, ic.accel_noise_g, 3)
        lsb = ic.accel_lsb_per_g
        return np.clip(np.round(a * lsb), -32768, 32767) / lsb

    # -------------------- firmware imuInit() --------------------
    def calibrate(self, gyro_samples_rad_s: Iterable, accel_m_s2=None) -> None:
        """Average the gyro over the still period (the robot must not move),
        then set the initial roll/pitch from the accelerometer, yaw = 0."""
        raw = np.array([self.raw_gyro_dps(s) for s in gyro_samples_rad_s])
        self.bias_est_dps = raw.mean(axis=0) if len(raw) else np.zeros(3)
        if accel_m_s2 is not None:
            a = self.raw_accel_g(accel_m_s2)
            self.roll = math.atan2(a[1], a[2]) * RAD2DEG
            self.pitch = math.atan2(a[0], math.sqrt(a[1] ** 2 + a[2] ** 2)) * RAD2DEG
        self.yaw = 0.0
        self.calibrated = True

    # -------------------- firmware imuUpdate() --------------------
    def update(self, gyro_rad_s, accel_m_s2, dt: float) -> None:
        if not self.ok:
            return
        ic = self.cfg.imu
        g = self.raw_gyro_dps(gyro_rad_s) - self.bias_est_dps
        a = self.raw_accel_g(accel_m_s2)
        gx, gy, gz = float(g[0]), float(g[1]), float(g[2])
        self.gx_dps, self.gy_dps, self.gz_dps = gx, gy, gz
        acc_roll = math.atan2(a[1], a[2]) * RAD2DEG
        acc_pitch = math.atan2(a[0], math.sqrt(a[1] ** 2 + a[2] ** 2)) * RAD2DEG
        al = ic.comp_alpha
        self.roll = al * (self.roll + gx * dt) + (1 - al) * acc_roll
        self.pitch = al * (self.pitch - gy * dt) + (1 - al) * acc_pitch
        if abs(gz) > ic.yaw_deadband_dps:
            self.yaw += gz * dt

    @property
    def residual_bias_dps(self) -> np.ndarray:
        """Bias left after calibration (true - estimated), deg/s."""
        return self.true_bias_dps - self.bias_est_dps
