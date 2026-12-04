"""2D scanning lidar (Slamtec RPLIDAR A1), SIMULATED.

A rotating range finder on the top plate: ``beams`` samples per revolution at ``scan_hz``.
The head really sweeps: each control tick only the beams the head passed since the last tick
are cast (one ``mujoco.mj_multiRay`` call from the current lidar position), so a scan taken
while walking shows the same motion skew as a real spinning lidar. A full scan is published
once per revolution.

Typical datasheet values (approximate): 0.15-12 m, 5.5 Hz, ~1 deg resolution, accuracy
~1 % of range; low-reflectance targets beyond ~6 m drop out. Geom group 0 (obstacles) only by
default, like the firmware IR; ``see_terrain`` adds group 2 (the torso is excluded).
"""
from __future__ import annotations

import math

import numpy as np

from .base import MM, RayCaster, Sensor, SurfaceLookup, housing_geom, sanitize


class Lidar2D(Sensor):
    TYPE = "lidar2d"
    LABEL = "2D lidar"
    CATEGORY = "navigation"
    EXAMPLE_PART = "Slamtec RPLIDAR A1M8"
    INTERFACE = "UART 115200 (3.3 V TTL) + 5 V motor"
    MASS_G = 170.0
    CURRENT_MA = 300.0
    DEFAULT_RATE_HZ = 5.5
    DESCRIPTION = ("360 deg laser scanner for mapping/SLAM. Sweeping-head ray model on group 0, "
                   "1 % range noise, reflectance dropouts. Simulated, typical values.")
    DEFAULT_MOUNT = {"x_mm": 10.0, "y_mm": 0.0, "z_mm": 62.0}
    PARAMS = {
        "beams": dict(default=360, min=8, max=2048, unit="", help="samples per revolution"),
        "min_m": dict(default=0.15, min=0.0, max=2.0, unit="m", help="minimum range"),
        "max_m": dict(default=12.0, min=0.5, max=40.0, unit="m", help="maximum range (white target)"),
        "noise_pct": dict(default=1.0, min=0.0, max=10.0, unit="%", help="range noise, 1 sigma, % of range"),
        "dropout": dict(default=0.005, min=0.0, max=0.5, unit="", help="random invalid-sample probability"),
        "sweep": dict(default=True, unit="", help="cast beams as the head sweeps (motion skew); False = snapshot"),
        "see_terrain": dict(default=False, unit="", help="also hit the ground (group 2)"),
        "reflectance": dict(default=True, unit="", help="dark targets drop out at long range"),
        "housing": dict(default=True, unit="", help="draw the lidar on the robot (visual only, no mass)"),
    }

    def mjcf(self, ctx):
        if not self.p("housing", True):
            return {}
        m = self.mount
        x, y, z = m["x_mm"] * MM, m["y_mm"] * MM, m["z_mm"] * MM
        top = ctx.shell_top_mm * MM
        n = sanitize(self.name)
        base_h = max(0.004, (z - 0.012) - top)
        g = [housing_geom(f"sxv_{n}_base", "cylinder", (0.036, base_h / 2), (x, y, top + base_h / 2), material="servo"),
             housing_geom(f"sxv_{n}_rotor", "cylinder", (0.0335, 0.009), (x, y, z), material="ir_dark"),
             housing_geom(f"sxv_{n}_window", "cylinder", (0.0338, 0.0035), (x, y, z), material="red"),
             housing_geom(f"sxv_{n}_cap", "cylinder", (0.020, 0.0015), (x, y, z + 0.0095), material="servo")]
        return {"torso_xml": "\n    ".join(g)}

    def __init__(self, name, params=None, mount=None, cfg=None):
        super().__init__(name, params, mount, cfg)
        self.n = int(self.p("beams", 360))
        self.angles = np.arange(self.n) * (2 * math.pi / self.n)       # CCW from the sensor +X
        self.ranges = np.full(self.n, np.nan)
        self._work = np.full(self.n, np.nan)
        self.head = 0                 # next beam index to cast
        self._phase = 0.0             # fraction of a revolution accumulated
        self._t_prev = None
        self.scans = 0
        self.last_scan_ms = 0.0

    @property
    def sweep_deg(self) -> float:
        """Current head angle (deg, CCW from the sensor's forward axis) for the UI sweep line."""
        return float(np.degrees(self.angles[self.head % self.n]))

    def attach(self, sim):
        super().attach(sim)
        dirs = np.stack([np.cos(self.angles), np.sin(self.angles), np.zeros(self.n)], axis=1)
        self.caster = RayCaster(dirs, include_terrain=bool(self.p("see_terrain", False)),
                                exclude_body=sim.info.torso_body_id)
        self._surf = SurfaceLookup(sim)
        self._dirs_local = dirs

    def _cast(self, sim, idx: np.ndarray) -> None:
        """Cast beams ``idx`` from the current pose into self._work (noise applied)."""
        if idx.size == 0:
            return
        p, R = self.world_pose(sim)
        rmax = float(self.p("max_m", 12.0))
        c = self.caster
        if idx.size == self.n:
            dist, gid = c.cast(sim.model, sim.data, p, R, rmax)
            dist, gid = dist.copy(), gid.copy()
        else:
            sub = RayCaster(self._dirs_local[idx], exclude_body=c.exclude)
            sub.group = c.group
            dist, gid = sub.cast(sim.model, sim.data, p, R, rmax)
        r = np.where(dist >= 0, dist, np.nan)
        if self.p("reflectance", True):
            hit = np.nonzero(dist >= 0)[0]
            if hit.size:
                refl = np.array([self._surf.props(int(g))["ir"] for g in gid[hit]])
                lim = rmax * np.sqrt(np.minimum(1.0, refl / 0.7))
                far = r[hit] > lim
                r[hit[far]] = np.nan
        r = r * (1.0 + float(self.p("noise_pct", 1.0)) / 100.0 * self.rng.standard_normal(idx.size))
        r[(r < float(self.p("min_m", 0.15))) | (self.rng.random(idx.size) < float(self.p("dropout", 0.005)))] = np.nan
        self._work[idx] = r

    def scan_now(self, sim) -> np.ndarray:
        """Cast a full revolution instantly (benchmarks, snapshot mode). Returns ranges (m, NaN = none)."""
        import time
        t0 = time.perf_counter()
        self._cast(sim, np.arange(self.n))
        self.last_scan_ms = (time.perf_counter() - t0) * 1000.0
        return self._work.copy()

    def update(self, sim, t):
        hz = self.rate_hz
        if not self.p("sweep", True):
            if not self.due(t):
                return None
            self.ranges = self.scan_now(sim)
            self.scans += 1
            return self._publish(t)
        if self._t_prev is None:
            self._t_prev = t
            self.head = 0
            return None
        dt = max(0.0, t - self._t_prev)
        self._t_prev = t
        nb = self.n * hz * dt + self._phase
        k = min(int(nb), self.n)          # never more than one revolution per tick
        self._phase = nb - k
        out = None
        while k > 0:
            take = min(k, self.n - self.head)
            self._cast(sim, np.arange(self.head, self.head + take))
            self.head += take
            k -= take
            if self.head >= self.n:
                self.head = 0
                self.ranges = self._work.copy()
                self._work[:] = np.nan
                self.scans += 1
                out = self._publish(t)
        return out

    def _publish(self, t):
        r = self.ranges
        ok = np.isfinite(r)
        ang = np.degrees(self.angles)
        if ok.any():
            i = int(np.nanargmin(np.where(ok, r, np.nan)))
            rmin, bmin = float(r[i]), float((ang[i] + 180) % 360 - 180)
        else:
            rmin, bmin = float("nan"), float("nan")
        def at(deg):
            j = int(round(deg / 360.0 * self.n)) % self.n
            return float(r[j])
        pts = np.stack([r * np.cos(self.angles), r * np.sin(self.angles)], axis=1)
        return self.reading(t, {"valid_pct": 100.0 * ok.mean(), "min_m": rmin, "min_bearing_deg": bmin,
                                "front_m": at(0), "left_m": at(90), "back_m": at(180), "right_m": at(270),
                                "scans": self.scans},
                            {"valid_pct": "%", "min_m": "m", "min_bearing_deg": "deg", "front_m": "m", "left_m": "m",
                             "back_m": "m", "right_m": "m", "scans": ""},
                            extra={"angles_deg": ang, "ranges_m": r.copy(), "points_xy": pts,
                                   "max_m": float(self.p("max_m", 12.0)), "sweep_deg": self.sweep_deg})
