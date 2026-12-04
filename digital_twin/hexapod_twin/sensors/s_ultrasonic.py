"""Ultrasonic rangefinder (HC-SR04), SIMULATED.

A 15 deg (full angle) cone of rays (``mj_multiRay``, group-0 obstacles) with hit normals.
The first echo is the nearest ray whose surface returns sound to the transducer:

* specular reflection: a ray striking a hard surface at more than ``max_incidence_deg``
  from the normal bounces away (no echo), the classic "angled wall is invisible" effect;
* soft / porous materials (grass, foliage, moss) absorb the ping with a probability
  (``SURFACE_PROPS[...]['us_soft']``);
* speed of sound: the firmware assumes 343 m/s (20 degC); the true speed is
  331.3 + 0.606 T m/s at the world's ambient temperature, so hot deserts read short and
  cold highlands read long, exactly like the real part;
* 2-400 cm, ~3 mm resolution (58 us/cm echo timing), echo jitter sigma ~ 2 mm + 0.3 %,
  40 ms measurement cycle (25 Hz), out-of-range -> no echo (timeout).
"""
from __future__ import annotations

import math

import numpy as np

from .base import MM, RayCaster, Sensor, SurfaceLookup, cone_dirs, housing_geom, rpy_to_mat, sanitize
from .geo import sim_environment

C_ASSUMED = 343.0


def speed_of_sound(temp_c: float) -> float:
    """Dry air, m/s (linearised: 331.3 + 0.606 T)."""
    return 331.3 + 0.606 * temp_c


class Ultrasonic(Sensor):
    TYPE = "ultrasonic"
    LABEL = "Ultrasonic rangefinder"
    CATEGORY = "proximity"
    EXAMPLE_PART = "HC-SR04"
    INTERFACE = "digital (TRIG + ECHO, 5 V)"
    MASS_G = 8.5
    CURRENT_MA = 15.0
    DEFAULT_RATE_HZ = 25.0          # 40 ms cycle
    DESCRIPTION = ("Forward sonar with a 15 deg cone: specular misses on angled walls, absorption by soft "
                   "surfaces and temperature-dependent speed of sound. Simulated, typical values.")
    DEFAULT_MOUNT = {"x_mm": 127.0, "y_mm": 0.0, "z_mm": 9.0}
    PARAMS = {
        "cone_deg": dict(default=15.0, min=1.0, max=60.0, unit="deg", help="full beam angle"),
        "rings": dict(default=2, min=0, max=4, unit="", help="rings of rays inside the cone"),
        "rays_per_ring": dict(default=8, min=3, max=24, unit="", help="rays per ring"),
        "min_mm": dict(default=20.0, min=0.0, max=500.0, unit="mm", help="blind zone"),
        "max_mm": dict(default=4000.0, min=200.0, max=10000.0, unit="mm", help="max range"),
        "noise_mm": dict(default=2.0, min=0.0, max=50.0, unit="mm", help="echo jitter (1 sigma), constant part"),
        "noise_pct": dict(default=0.3, min=0.0, max=10.0, unit="%", help="echo jitter (1 sigma), % of range"),
        "resolution_mm": dict(default=3.0, min=0.0, max=20.0, unit="mm", help="timing resolution"),
        "max_incidence_deg": dict(default=40.0, min=5.0, max=90.0, unit="deg",
                                  help="beyond this angle a hard surface reflects the ping away"),
        "miss_prob": dict(default=0.02, min=0.0, max=0.5, unit="", help="random lost-echo probability"),
        "soft_miss": dict(default=True, unit="", help="soft materials absorb the ping"),
        "temp_comp": dict(default=False, unit="", help="firmware compensates speed of sound with the ambient temp"),
        "see_terrain": dict(default=False, unit="", help="also echo off the ground (group 2)"),
        "housing": dict(default=True, unit="", help="draw the HC-SR04 board on the robot (visual only, no mass)"),
    }

    def mjcf(self, ctx):
        if not self.p("housing", True):
            return {}
        R = self.mount_R()
        p0 = self.mount_pos_m()
        n = sanitize(self.name)
        ax = R @ rpy_to_mat(0.0, 90.0, 0.0)          # cylinder z-axis along the boresight
        board = p0 - R[:, 0] * 0.0135
        g = [housing_geom(f"sxv_{n}_pcb", "box", (0.0008, 0.0225, 0.010), board, R, material="pcb")]
        for k in (-1, 1):
            c = p0 - R[:, 0] * 0.0065 + R[:, 1] * 0.013 * k
            g.append(housing_geom(f"sxv_{n}_tx{k:+d}", "cylinder", (0.008, 0.006), c, ax, material="ir_clear"))
            g.append(housing_geom(f"sxv_{n}_mesh{k:+d}", "cylinder", (0.0062, 0.0004), c + R[:, 0] * 0.0062, ax,
                                  material="ir_dark"))
        return {"torso_xml": "  ".join(g)}

    def attach(self, sim):
        super().attach(sim)
        h = float(self.p("cone_deg", 15.0)) / 2.0
        dirs = cone_dirs(h, int(self.p("rays_per_ring", 8)), int(self.p("rings", 2)))
        self.caster = RayCaster(dirs, include_terrain=bool(self.p("see_terrain", False)),
                                exclude_body=sim.info.torso_body_id, normals=True)
        self._surf = SurfaceLookup(sim)
        self.cos_inc = math.cos(math.radians(float(self.p("max_incidence_deg", 40.0))))
        self.ray = None

    def update(self, sim, t):
        if not self.due(t):
            return None
        p, R = self.world_pose(sim)
        rmax = float(self.p("max_mm", 4000.0)) / 1000.0
        dist, gid = self.caster.cast(sim.model, sim.data, p, R, rmax * 1.05)
        dirs = self.caster.world_dirs()
        nrm = self.caster.normal.reshape(-1, 3)
        order = np.argsort(np.where(dist >= 0, dist, np.inf))
        echo, reason, mat = -1.0, "no target", ""
        soft = bool(self.p("soft_miss", True))
        for j in order:
            dj = float(dist[j])
            if dj < 0:
                break
            m, props = self._surf.get(int(gid[j]))
            cosang = abs(float(np.dot(dirs[j], nrm[j])))
            if cosang < self.cos_inc:
                reason = "specular miss"
                continue
            if soft and self.rng.random() < props["us_soft"]:
                reason = f"absorbed ({m})"
                continue
            echo, mat, reason = dj, m, "echo"
            break
        env = sim_environment(sim)
        temp = float(env["temp_c"])
        c_true = speed_of_sound(temp)
        c_fw = speed_of_sound(temp) if self.p("temp_comp", False) else C_ASSUMED
        mm = float("nan")
        valid = False
        if env.get("planet") == "mars":
            # ~7 hPa CO2: a 40 kHz air transducer cannot couple enough energy (and c ~ 240 m/s)
            echo, reason = -1.0, "no echo (Mars: air too thin for a 40 kHz sonar)"
        if echo >= 0 and self.rng.random() >= float(self.p("miss_prob", 0.02)):
            d_mm = echo * 1000.0 * c_fw / c_true            # time of flight converted with the assumed c
            d_mm += self.rng.standard_normal() * (float(self.p("noise_mm", 2.0)) + float(self.p("noise_pct", 0.3)) / 100 * d_mm)
            res = float(self.p("resolution_mm", 3.0))
            if res > 0:
                d_mm = round(d_mm / res) * res
            if float(self.p("min_mm", 20.0)) <= d_mm <= float(self.p("max_mm", 4000.0)):
                mm, valid = d_mm, True
            else:
                reason = "out of range"
        elif echo >= 0:
            reason = "lost echo"
        L = echo if valid else rmax
        self.ray = (p.copy(), (p + R[:, 0] * L).copy(), valid)
        return self.reading(t, {"range_mm": mm, "true_mm": echo * 1000.0 if echo >= 0 else float("nan"),
                                "echo": valid, "sound_speed_m_s": c_true, "air_temp_c": temp},
                            {"range_mm": "mm", "true_mm": "mm", "echo": "", "sound_speed_m_s": "m/s", "air_temp_c": "degC"},
                            valid=valid,
                            extra={"status": reason, "material": mat, "cone_deg": float(self.p("cone_deg", 15.0)),
                                   "ray": self.ray, "max_mm": float(self.p("max_mm", 4000.0))})
