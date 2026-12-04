"""9-axis absolute-orientation IMU with on-chip fusion (Bosch BNO055, I2C 0x28), SIMULATED.

Truth from MuJoCo: the mount site's orientation and a MuJoCo ``<accelerometer>`` + ``<gyro>``
on that site (added only when this sensor is configured; sensors never change the dynamics).
The BNO055 NDOF fusion output is modelled as the true orientation composed with a small error
rotation (typical values, approximate):

* roll/pitch error: Gauss-Markov, sigma ~ 0.5 deg (accelerometer-aided);
* heading error: Gauss-Markov, sigma ~ 1.5 deg once the magnetometer is calibrated, ~10 deg
  before (BNO055 heading accuracy is +-2.5 deg typical in NDOF);
* calibration status 0-3 per subsystem: gyro after ~2 s still, accel after a few tilts
  (modelled: 6 s armed), magnetometer after >= 270 deg of accumulated yaw (the figure-8 dance),
  system = min of the three;
* gravity vector (m/s^2) and linear acceleration = accel - gravity, both in the sensor frame;
  BNO055 heading convention: clockwise from magnetic north, 0-360 deg.
"""
from __future__ import annotations

import math

import numpy as np

from .base import Sensor
from .geo import DEFAULT_FIELD, sim_environment
from .noise import GaussMarkov

G = 9.80665


def _rot(axis: int, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class IMU9(Sensor):
    TYPE = "imu9"
    LABEL = "9-axis IMU (fused)"
    CATEGORY = "navigation"
    EXAMPLE_PART = "Bosch BNO055"
    INTERFACE = "I2C 0x28"
    MASS_G = 3.0
    CURRENT_MA = 12.3
    DEFAULT_RATE_HZ = 50.0
    DESCRIPTION = ("Fused absolute orientation (quaternion/Euler), gravity vector, linear acceleration and "
                   "calibration status. Simulated: true state + typical fusion error.")
    DEFAULT_MOUNT = {"x_mm": 20.0, "y_mm": 0.0, "z_mm": 5.0}
    PARAMS = {
        "tilt_err_deg": dict(default=0.5, min=0.0, max=10.0, unit="deg", help="roll/pitch error, 1 sigma"),
        "heading_err_deg": dict(default=1.5, min=0.0, max=30.0, unit="deg", help="heading error (mag calibrated)"),
        "uncal_heading_err_deg": dict(default=10.0, min=0.0, max=90.0, unit="deg", help="heading error before mag cal"),
        "err_tau_s": dict(default=20.0, min=0.1, max=600.0, unit="s", help="error correlation time"),
        "accel_noise_mg": dict(default=4.0, min=0.0, max=100.0, unit="mg", help="accelerometer noise, 1 sigma"),
        "mag_cal_yaw_deg": dict(default=270.0, min=0.0, max=2000.0, unit="deg", help="yaw travel to calibrate the mag"),
    }

    def __init__(self, name, params=None, mount=None, cfg=None):
        super().__init__(name, params, mount, cfg)
        tau = float(self.p("err_tau_s", 20.0))
        self.tilt = GaussMarkov(math.radians(float(self.p("tilt_err_deg", 0.5))), tau, self.rng, dim=2)
        self.head = GaussMarkov(1.0, tau, self.rng, dim=1)
        self.acc_adr = self.gyro_adr = -1
        self._yaw_prev = None
        self.yaw_travel = 0.0
        self._t0 = None
        self._t_prev = None

    def mjcf(self, ctx):
        n = self.site_name
        return {"torso_xml": self.site_xml(rgba="0.2 0.9 0.3 0"),
                "sensor_xml": f'<accelerometer name="{n}_acc" site="{n}"/>  <gyro name="{n}_gyro" site="{n}"/>'}

    def attach(self, sim):
        import mujoco
        super().attach(sim)
        m = sim.model
        for nm, attr in (("_acc", "acc_adr"), ("_gyro", "gyro_adr")):
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, self.site_name + nm)
            setattr(self, attr, int(m.sensor_adr[sid]) if sid >= 0 else -1)
        self.decl = float(sim_environment(sim).get("field", DEFAULT_FIELD)[2])
        self.mars = sim_environment(sim).get("planet") == "mars"

    def update(self, sim, t):
        if not self.due(t):
            return None
        import mujoco
        d, info = sim.data, sim.info
        if self._t0 is None:
            self._t0 = t
        dt = (t - self._t_prev) if self._t_prev is not None else 1.0 / self.rate_hz
        self._t_prev = t
        _, R = self.world_pose(sim)
        if self.acc_adr >= 0:
            acc = np.array(d.sensordata[self.acc_adr:self.acc_adr + 3])
            gyr = np.array(d.sensordata[self.gyro_adr:self.gyro_adr + 3])
        else:                                          # fall back to the robot's IMU site (torso frame)
            Rm = self.mount_R()
            acc = Rm.T @ np.array(d.sensordata[info.accel_adr:info.accel_adr + 3])
            gyr = Rm.T @ np.array(d.sensordata[info.gyro_adr:info.gyro_adr + 3])
        acc = acc + self.rng.normal(0, float(self.p("accel_noise_mg", 4.0)) * 1e-3 * G, 3)
        # calibration status
        yaw = math.atan2(R[1, 0], R[0, 0])
        if self._yaw_prev is not None:
            self.yaw_travel += abs((yaw - self._yaw_prev + math.pi) % (2 * math.pi) - math.pi)
        self._yaw_prev = yaw
        el = t - self._t0
        armed = bool(getattr(sim.last_tel, "armed", False))
        cal_g = 3 if el > 2.0 else (1 if el > 0.5 else 0)
        self._acc_t = getattr(self, "_acc_t", 0.0) + (dt if armed else 0.0)
        cal_a = 3 if self._acc_t > 6.0 else (2 if self._acc_t > 2.0 else 1)
        need = math.radians(float(self.p("mag_cal_yaw_deg", 270.0)))
        cal_m = 0 if self.mars else (3 if self.yaw_travel >= need else (2 if self.yaw_travel >= need * 0.6
                                                                       else (1 if self.yaw_travel >= need * 0.25 else 0)))
        cal_s = min(cal_g, cal_a, cal_m) if not self.mars else min(cal_g, cal_a)
        # fusion error rotation
        tr, tp = self.tilt.step(dt)
        hs = math.radians(float(self.p("heading_err_deg", 1.5) if cal_m >= 3 else self.p("uncal_heading_err_deg", 10.0)))
        th = float(self.head.step(dt)[0]) * hs
        Re = _rot(2, th) @ _rot(1, tp) @ _rot(0, tr)
        Rf = Re @ R                                       # fused sensor orientation in the world (ENU)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(Rf).reshape(-1))
        hdg_true = math.degrees(math.atan2(Rf[0, 0], Rf[1, 0])) % 360.0
        heading = (hdg_true - self.decl) % 360.0          # BNO055: relative to magnetic north
        roll = math.degrees(math.atan2(Rf[2, 1], Rf[2, 2]))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, Rf[2, 0]))))   # nose up = + (twin convention)
        grav = Rf.T @ np.array([0.0, 0.0, G])             # +g "up" component, like the BNO055 gravity vector
        lin = acc - grav
        true_h = math.degrees(math.atan2(R[0, 0], R[1, 0])) % 360.0
        return self.reading(t, {"heading_deg": heading, "roll_deg": roll, "pitch_deg": pitch,
                                "qw": float(q[0]), "qx": float(q[1]), "qy": float(q[2]), "qz": float(q[3]),
                                "lin_ax": float(lin[0]), "lin_ay": float(lin[1]), "lin_az": float(lin[2]),
                                "grav_x": float(grav[0]), "grav_y": float(grav[1]), "grav_z": float(grav[2]),
                                "gyro_z_dps": float(math.degrees(gyr[2])),
                                "cal_sys": cal_s, "cal_gyro": cal_g, "cal_accel": cal_a, "cal_mag": cal_m,
                                "true_heading_deg": true_h},
                            {"heading_deg": "deg", "roll_deg": "deg", "pitch_deg": "deg", "qw": "", "qx": "", "qy": "",
                             "qz": "", "lin_ax": "m/s2", "lin_ay": "m/s2", "lin_az": "m/s2", "grav_x": "m/s2",
                             "grav_y": "m/s2", "grav_z": "m/s2", "gyro_z_dps": "deg/s", "cal_sys": "0-3",
                             "cal_gyro": "0-3", "cal_accel": "0-3", "cal_mag": "0-3", "true_heading_deg": "deg"},
                            extra={"quat": q.copy(), "R": Rf.copy(), "yaw_travel_deg": math.degrees(self.yaw_travel),
                                   "accel_ms2": acc.copy(), "gyro_dps": np.degrees(gyr)})
