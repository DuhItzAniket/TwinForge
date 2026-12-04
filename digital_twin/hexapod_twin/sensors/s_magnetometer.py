"""3-axis magnetometer / tilt-compensated compass (QMC5883L, I2C 0x0D), SIMULATED.

Physics: a MuJoCo ``<magnetometer>`` sensor on a site at the mount. MuJoCo returns the global
field ``<option magnetic>`` expressed in the SITE frame (b_site = R_site^T b_world). The
option is written into the model only when a magnetometer is configured, so the default model
is untouched. World frame = local ENU (+X east, +Y north, +Z up), so the field vector is
(H sin D, H cos D, -F sin I) with H = F cos I. Field values per world are APPROXIMATE
(e.g. Bengaluru-like: 41 uT, inclination +11 deg, declination -1.5 deg). Units in the model:
tesla; readings are reported in uT.

Measurement model (typical values, approximate):
    m = S (b_site + b_servo) + h + n
* hard-iron offset h (uT) and soft-iron matrix S = I + E (symmetric, |E| ~ soft_iron),
* servo-current interference b_servo = k * I_rail along a fixed direction (the 6 V rail
  wiring and the servo motors' magnets are ~10 cm away; k ~ 0.1 uT/A, approximate),
* white noise n (QMC5883L ~ 0.2 uT RMS at 2 G range), 12000 LSB/G quantisation.

Heading: the firmware-style tilt compensation uses the accelerometer's gravity direction
(low-pass filtered MuJoCo accelerometer at the IMU) to project m onto the horizontal plane,
heading = atan2(x.E, x.N) clockwise from magnetic north, + declination = true heading.
With ``calibrated`` the hard/soft-iron terms are removed except a residual fraction
``cal_residual`` (what a figure-8 ellipsoid fit typically achieves).
"""
from __future__ import annotations

import math

import numpy as np

from .base import Sensor
from .geo import DEFAULT_FIELD, environment, field_enu, sim_environment, wrap180

UT = 1e-6


class Magnetometer(Sensor):
    TYPE = "magnetometer"
    LABEL = "Magnetometer / compass"
    CATEGORY = "navigation"
    EXAMPLE_PART = "QMC5883L (GY-271)"
    INTERFACE = "I2C 0x0D"
    MASS_G = 2.0
    CURRENT_MA = 0.1
    DEFAULT_RATE_HZ = 50.0
    DESCRIPTION = ("3-axis magnetometer with hard/soft-iron distortion and servo-current interference; "
                   "tilt-compensated heading vs the true heading. Simulated, approximate field.")
    DEFAULT_MOUNT = {"x_mm": -60.0, "y_mm": -40.0, "z_mm": 20.0}
    PARAMS = {
        "field_ut": dict(default=None, min=0.0, max=100.0, unit="uT", help="total field (default: per world, approx.)"),
        "inclination_deg": dict(default=None, min=-90.0, max=90.0, unit="deg", help="dip angle, + = down"),
        "declination_deg": dict(default=None, min=-30.0, max=30.0, unit="deg", help="+ = east of true north"),
        "hard_iron_ut": dict(default=6.0, min=0.0, max=200.0, unit="uT", help="hard-iron offset magnitude"),
        "soft_iron": dict(default=0.04, min=0.0, max=0.5, unit="", help="soft-iron distortion (fraction)"),
        "interference_ut_per_a": dict(default=0.10, min=0.0, max=5.0, unit="uT/A", help="servo-rail current coupling"),
        "noise_ut": dict(default=0.2, min=0.0, max=10.0, unit="uT", help="white noise, 1 sigma per axis"),
        "calibrated": dict(default=True, unit="", help="apply a hard/soft-iron calibration"),
        "cal_residual": dict(default=0.05, min=0.0, max=1.0, unit="", help="fraction of the distortion left after calibration"),
        "accel_lpf_s": dict(default=0.25, min=0.0, max=5.0, unit="s", help="tilt-compensation accel low-pass"),
    }

    def __init__(self, name, params=None, mount=None, cfg=None):
        super().__init__(name, params, mount, cfg)
        r = np.random.default_rng(self.rng.integers(2**31))
        hi = float(self.p("hard_iron_ut", 6.0))
        v = r.standard_normal(3)
        self.h = hi * v / max(1e-9, np.linalg.norm(v))
        si = float(self.p("soft_iron", 0.04))
        A = r.standard_normal((3, 3))
        E = (A + A.T) / 2
        E *= si / max(1e-9, np.abs(np.linalg.eigvalsh(E)).max())
        self.S = np.eye(3) + E
        u = r.standard_normal(3)
        self.k_dir = u / np.linalg.norm(u)
        self._acc = None
        self.mag_adr = -1

    # field for a scenario/world (params override the per-world defaults)
    def field(self, env: dict):
        F, I, D = env.get("field", DEFAULT_FIELD)
        F = float(self.p("field_ut", F))
        I = float(self.p("inclination_deg", I))
        D = float(self.p("declination_deg", D))
        return F, I, D

    def mjcf(self, ctx):
        env = environment(ctx.scenario, ctx.world)
        b = field_enu(*self.field(env)) * UT        # tesla in the MuJoCo world (ENU)
        return {"torso_xml": self.site_xml(rgba="0.9 0.2 0.9 0"),
                "sensor_xml": f'<magnetometer name="{self.site_name}_mag" site="{self.site_name}"/>',
                "option_attrs": {"magnetic": " ".join(f"{x:.6g}" for x in b)}}

    def attach(self, sim):
        import mujoco
        super().attach(sim)
        sid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SENSOR, f"{self.site_name}_mag")
        self.mag_adr = int(sim.model.sensor_adr[sid]) if sid >= 0 else -1
        env = sim_environment(sim)
        self.F, self.I, self.D = self.field(env)
        self.b_world = field_enu(self.F, self.I, self.D)     # uT
        self.planet = env.get("planet", "earth")
        res = float(self.p("cal_residual", 0.05))
        S_c = np.eye(3) + res * (self.S - np.eye(3))
        self.cal_M = S_c @ np.linalg.inv(self.S)          # residual soft iron after calibration
        self.cal_c = self.cal_M @ (self.h * (1.0 - res))   # removes all but `res` of the hard iron
        self.R_rel = self.mount_R()
        self.k_int = float(self.p("interference_ut_per_a", 0.1)) * self.k_dir
        self.noise = float(self.p("noise_ut", 0.2))
        self.cal = bool(self.p("calibrated", True))
        self.a_lpf = 1 - math.exp(-(1.0 / self.rate_hz) / max(1e-6, float(self.p("accel_lpf_s", 0.25))))

    def _b_site(self, sim, R):
        if self.mag_adr >= 0:
            return np.array(sim.data.sensordata[self.mag_adr:self.mag_adr + 3]) / UT
        return R.T @ self.b_world          # same semantics as MuJoCo's sensor, if the model has none

    def update(self, sim, t):
        if not self.due(t):
            return None
        p, R = self.world_pose(sim)
        b = self._b_site(sim, R)
        i_rail = float(getattr(sim.last_tel, "servo_current_a", 0.0) or 0.0)
        b_int = self.k_int * i_rail
        raw = self.S @ (b + b_int) + self.h + self.rng.standard_normal(3) * self.noise
        raw = np.round(raw / 0.00833) * 0.00833          # 12000 LSB/G at +-2 G -> 0.0083 uT/LSB
        m = self.cal_M @ raw - self.cal_c if self.cal else raw
        # gravity direction from the (filtered) accelerometer, rotated into the magnetometer frame
        a_imu = sim.data.sensordata[sim.info.accel_adr:sim.info.accel_adr + 3]
        if self._acc is None or self.a_lpf >= 1.0:
            self._acc = np.array(a_imu)
        else:
            self._acc += self.a_lpf * (a_imu - self._acc)
        up = self.R_rel.T @ self._acc
        up = up / max(1e-9, math.sqrt(float(up @ up)))
        mh = m - np.dot(m, up) * up
        nh = math.sqrt(float(mh @ mh))
        valid = bool(nh > 1.0 and self.planet == "earth")
        if nh > 1e-9:
            N = mh / nh
            e0 = float(N[1] * up[2] - N[2] * up[1])             # E = N x up, x-component (boresight = +X)
            hdg_mag = math.degrees(math.atan2(e0, float(N[0]))) % 360.0
        else:
            hdg_mag = float("nan")
        hdg = (hdg_mag + self.D) % 360.0
        true = math.degrees(math.atan2(R[0, 0], R[1, 0])) % 360.0       # boresight (E, N) components
        err = wrap180(hdg - true) if valid else float("nan")
        return self.reading(t, {"mx_ut": float(raw[0]), "my_ut": float(raw[1]), "mz_ut": float(raw[2]),
                                "field_ut": float(np.linalg.norm(raw)), "heading_deg": hdg,
                                "heading_mag_deg": hdg_mag, "true_heading_deg": true, "heading_err_deg": err,
                                "interference_ut": abs(float(self.k_int @ self.k_dir)) * i_rail},
                            {"mx_ut": "uT", "my_ut": "uT", "mz_ut": "uT", "field_ut": "uT", "heading_deg": "deg",
                             "heading_mag_deg": "deg", "true_heading_deg": "deg", "heading_err_deg": "deg",
                             "interference_ut": "uT"},
                            valid=valid,
                            extra={"calibrated_ut": m.copy(), "declination_deg": self.D, "inclination_deg": self.I,
                                   "field_model_ut": self.F,
                                   "note": "" if self.planet == "earth" else "no global magnetic field on Mars"})
