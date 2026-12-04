"""IR / ToF proximity ring (8x VL53L0X time-of-flight, or Sharp GP2Y0A21 analog), SIMULATED.

N sensors evenly spaced in bearing around the shell, each a small cone of rays cast with
``mj_multiRay`` on geom group 0 (the same "world obstacles only" group as the firmware's
FC-51 IR model, so terrain never reads as an obstacle).

Noise model (typical datasheet values, approximate):
* VL53L0X: 30-2000 mm, max range scales with sqrt(target reflectance) (2 m on white,
  ~0.8 m on 17 % grey), ranging sigma ~ 3 % of distance + 2 mm, ~1 % invalid samples;
  all units share I2C 0x29, so a ring needs XSHUT re-addressing or a TCA9548A mux.
* GP2Y0A21: 100-800 mm analog, sigma ~ 4 % + 5 mm, 10-bit ADC.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .base import MM, RayCaster, Sensor, SurfaceLookup, cone_dirs, fmt, housing_geom, rpy_to_mat, mat_to_quat

MODELS = {
    "vl53l0x": dict(part="VL53L0X ToF (x N, TCA9548A mux)", iface="I2C 0x29 (+TCA9548A 0x70)", min_mm=30.0,
                    max_mm=2000.0, sigma_pct=3.0, sigma_mm=2.0, fov_deg=25.0, mass_g=1.5, ma=19.0, rate=25.0),
    "gp2y0a21": dict(part="Sharp GP2Y0A21YK0F (x N)", iface="analog (1 ADC pin each)", min_mm=100.0,
                     max_mm=800.0, sigma_pct=4.0, sigma_mm=5.0, fov_deg=10.0, mass_g=3.5, ma=30.0, rate=25.0),
}


def _shell_polygon_mm(cfg) -> Optional[np.ndarray]:
    try:
        from ..kinematics import leg_layout
        from ..model_builder import _polygon
        return np.asarray(_polygon(leg_layout(cfg), 14.0), float)
    except Exception:
        return None


def _boundary_point(poly: np.ndarray, bearing: float) -> float:
    """Distance from the origin to the polygon edge along a bearing (largest hit)."""
    d = np.array([math.cos(bearing), math.sin(bearing)])
    best = 0.0
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = b - a
        M = np.array([[d[0], -e[0]], [d[1], -e[1]]])
        det = np.linalg.det(M)
        if abs(det) < 1e-12:
            continue
        t, s = np.linalg.solve(M, a)
        if t > 0 and -1e-9 <= s <= 1 + 1e-9:
            best = max(best, t)
    return best


class IRRing(Sensor):
    TYPE = "ir_ring"
    LABEL = "IR / ToF proximity ring"
    CATEGORY = "proximity"
    EXAMPLE_PART = "8x VL53L0X ToF / Sharp GP2Y0A21"
    INTERFACE = "I2C 0x29 (+TCA9548A 0x70)"
    MASS_G = 1.5
    CURRENT_MA = 19.0
    DEFAULT_RATE_HZ = 25.0
    DESCRIPTION = ("360 deg short-range obstacle ring: N small ToF/IR sensors around the shell, "
                   "group-0 ray model like the firmware IR. Simulated, typical datasheet noise.")
    PARAMS = {
        "model": dict(default="vl53l0x", choices=list(MODELS), unit="", help="sensor part"),
        "count": dict(default=8, min=1, max=32, unit="", help="number of sensors around the shell"),
        "range_mm": dict(default=None, min=50.0, max=4000.0, unit="mm", help="max range on a white target (default: part)"),
        "cone_deg": dict(default=None, min=0.0, max=60.0, unit="deg", help="full field of view (default: part)"),
        "cone_rays": dict(default=5, min=1, max=17, unit="", help="rays per sensor (1 = centre only)"),
        "noise_pct": dict(default=None, min=0.0, max=20.0, unit="%", help="1-sigma ranging noise, % of distance"),
        "dropout": dict(default=0.01, min=0.0, max=0.5, unit="", help="probability of an invalid sample"),
        "start_bearing_deg": dict(default=0.0, min=-180.0, max=180.0, unit="deg", help="bearing of sensor 0 (0 = forward)"),
        "z_mm": dict(default=-8.0, min=-40.0, max=80.0, unit="mm", help="mounting height (firmware IR: -8 mm)"),
        "inset_mm": dict(default=2.0, min=-20.0, max=40.0, unit="mm", help="distance inside the shell edge"),
        "reflectance": dict(default=True, unit="", help="scale max range with target reflectance (material)"),
        "housing": dict(default=True, unit="", help="draw the sensor boards (visual only, no mass)"),
    }

    def __init__(self, name, params=None, mount=None, cfg=None):
        super().__init__(name, params, mount, cfg)
        self.model = MODELS[self.p("model", "vl53l0x")]
        if self.params.get("rate_hz") is None:
            self.rate_hz = self.model["rate"]
        self.count = int(self.p("count", 8))
        self.range_mm = float(self.p("range_mm", self.model["max_mm"]))
        self.min_mm = self.model["min_mm"]
        self.cone = float(self.p("cone_deg", self.model["fov_deg"]))
        self.sig_pct = float(self.p("noise_pct", self.model["sigma_pct"]))
        b0 = math.radians(float(self.p("start_bearing_deg", 0.0)))
        self.bearings = np.array([b0 + 2 * math.pi * k / self.count for k in range(self.count)])
        poly = _shell_polygon_mm(cfg) if cfg is not None else None
        z = float(self.p("z_mm", -8.0)) + self.mount["z_mm"]
        pts = []
        for b in self.bearings:
            r = (_boundary_point(poly, b) if poly is not None else 120.0) - float(self.p("inset_mm", 2.0))
            pts.append([self.mount["x_mm"] + r * math.cos(b), self.mount["y_mm"] + r * math.sin(b), z])
        self.pos_mm = np.array(pts)
        nr = int(self.p("cone_rays", 5))
        half = self.cone / 2.0
        self.local = cone_dirs(half, nr - 1) if nr > 1 and half > 0 else np.array([[1.0, 0, 0]])
        self.casters = []
        self.site_ids = []
        self._surf = None
        self.ranges_mm = np.full(self.count, np.nan)
        self.hits = []

    def mass_g(self) -> float:
        return self.count * self.model["mass_g"] + (2.0 if self.p("model") == "vl53l0x" else 0.0)

    def current_ma(self) -> float:
        return self.count * self.model["ma"] + (1.0 if self.p("model") == "vl53l0x" else 0.0)

    def info(self):
        d = super().info()
        d.update(part=self.model["part"], interface=self.model["iface"], count=self.count)
        return d

    def _site(self, k):
        return f"{self.site_name}_{k}"

    def mjcf(self, ctx):
        xs = []
        for k, (p, b) in enumerate(zip(self.pos_mm, self.bearings)):
            q = mat_to_quat(rpy_to_mat(0.0, 0.0, math.degrees(b)))
            xs.append(f'<site name="{self._site(k)}" pos="{fmt(*(p * MM))}" quat="{fmt(*q)}" size="0.003" '
                      f'rgba="1 0.3 0.1 0" group="4"/>')
            if self.p("housing", True):
                R = rpy_to_mat(0.0, 0.0, math.degrees(b))
                c = p * MM - R[:, 0] * 0.0012
                xs.append(housing_geom(f"{self._site(k)}_pcb", "box", (0.0008, 0.0065, 0.0055), c, R, material="ir_dark"))
                xs.append(housing_geom(f"{self._site(k)}_win", "box", (0.0003, 0.0022, 0.0012), c + R[:, 0] * 0.001, R,
                                       material="ir_clear"))
        return {"torso_xml": "\n    ".join(xs)}

    def attach(self, sim):
        import mujoco
        m = sim.model
        self.site_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, self._site(k)) for k in range(self.count)]
        self.casters = [RayCaster(self.local) for _ in range(self.count)]
        self._surf = SurfaceLookup(sim)
        self.site_id = self.site_ids[0] if self.site_ids else -1

    def _pose(self, sim, k):
        d = sim.data
        sid = self.site_ids[k] if k < len(self.site_ids) else -1
        if sid >= 0:
            return d.site_xpos[sid], d.site_xmat[sid].reshape(3, 3)
        b = sim.info.torso_body_id
        Rt = d.xmat[b].reshape(3, 3)
        return d.xpos[b] + Rt @ (self.pos_mm[k] * MM), Rt @ rpy_to_mat(0, 0, math.degrees(self.bearings[k]))

    def update(self, sim, t):
        if not self.due(t):
            return None
        m, d = sim.model, sim.data
        rmax_m = self.range_mm * MM
        out = np.full(self.count, np.nan)
        det = np.zeros(self.count, dtype=bool)
        self.hits = []
        drop = self.rng.random(self.count) < float(self.p("dropout", 0.01))
        noise = self.rng.standard_normal(self.count)
        use_refl = bool(self.p("reflectance", True))
        for k in range(self.count):
            p, R = self._pose(sim, k)
            dist, gid = self.casters[k].cast(m, d, p, R, rmax_m * 1.05)
            best, bg = -1.0, -1
            for j in range(dist.size):
                if dist[j] >= 0 and (best < 0 or dist[j] < best):
                    best, bg = float(dist[j]), int(gid[j])
            hit_len = rmax_m
            if best >= 0:
                lim = rmax_m
                if use_refl and bg >= 0:
                    lim = rmax_m * math.sqrt(min(1.0, self._surf.props(bg)["ir"] / 0.88))
                mm = best / MM
                if self.min_mm <= mm <= lim / MM and not drop[k]:
                    mm += noise[k] * (self.sig_pct / 100.0 * mm + self.model["sigma_mm"])
                    out[k] = max(0.0, mm)
                    det[k] = True
                    hit_len = best
            self.hits.append((p.copy(), (p + R[:, 0] * hit_len).copy(), bool(det[k])))
        self.ranges_mm = out
        valid = np.where(det)[0]
        kmin = int(valid[np.argmin(out[valid])]) if valid.size else -1
        bdeg = np.degrees(self.bearings)
        vals = {"n_detect": int(det.sum()), "min_mm": float(out[kmin]) if kmin >= 0 else float("nan"),
                "min_bearing_deg": float(((bdeg[kmin] + 180) % 360) - 180) if kmin >= 0 else float("nan")}
        units = {"n_detect": "", "min_mm": "mm", "min_bearing_deg": "deg"}
        for k in range(self.count):
            vals[f"s{k}_mm"] = float(out[k])
            units[f"s{k}_mm"] = "mm"
        return self.reading(t, vals, units, extra={
            "bearings_deg": bdeg.copy(), "ranges_mm": out.copy(), "detect": det.copy(),
            "range_max_mm": self.range_mm, "range_min_mm": self.min_mm, "rays": list(self.hits)})
