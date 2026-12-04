"""Foot force sensors (6x FSR-402 under the feet, or load cells in the shanks), SIMULATED.

Physics: for every active contact involving a foot geom, ``mujoco.mj_contactForce`` returns the
6D force/torque *in the contact frame* (normal, tangent1, tangent2) for the force that geom1
exerts on geom2. ``d.contact.frame`` holds the frame axes as ROWS in world coordinates, so the
world force on geom2 is ``frame.T @ f_contact`` and the force on the foot is that vector, with
the sign flipped when the foot is geom1. Summed per foot this is the ground-reaction force.

The sensor measures the component along its sensing axis:
* ``axis="tibia"`` (default): a pad/load cell on the shank axis (the tibia's +z in its body frame),
* ``axis="vertical"``: the world vertical (an ideal force plate).

Sensor model (typical values, approximate): FSR-402 usable 0.2-20 N, repeatability +-2 %,
part-to-part +-6 % (calibrated out except ``cal_residual``), 10-bit ADC over the range, ~10 ms
RC filter. Load-cell option (``model="loadcell"``, HX711): 0-50 N, 0.02 N noise.
Centre of pressure (CoP) = force-weighted mean of the contact points, in the torso frame.
"""
from __future__ import annotations

import math

import numpy as np

from .base import Sensor

MODELS = {
    "fsr402": dict(part="6x Interlink FSR-402 (voltage divider)", iface="analog (6 ADC pins)", min_n=0.2, max_n=20.0,
                   rel=0.02, abs_n=0.05, spread=0.06, mass=1.0, ma=0.5, adc=1023),
    "loadcell": dict(part="6x 5 kg load cell + HX711", iface="digital (2-wire HX711 each)", min_n=0.02, max_n=50.0,
                     rel=0.002, abs_n=0.02, spread=0.01, mass=12.0, ma=1.6, adc=2 ** 23),
}


class FootForce(Sensor):
    TYPE = "foot_force"
    LABEL = "Foot force / contact"
    CATEGORY = "contact"
    EXAMPLE_PART = "6x FSR-402 / load cells"
    INTERFACE = "analog (6 ADC pins)"
    MASS_G = 6.0
    CURRENT_MA = 3.0
    DEFAULT_RATE_HZ = 50.0
    DESCRIPTION = ("Per-foot ground-reaction force from MuJoCo contacts (mj_contactForce, rotated from the contact "
                   "frame), contact flags and centre of pressure. Simulated, typical FSR noise/saturation.")
    PARAMS = {
        "model": dict(default="fsr402", choices=list(MODELS), unit="", help="sensing element"),
        "axis": dict(default="tibia", choices=["tibia", "vertical"], unit="", help="measured force component"),
        "max_n": dict(default=None, min=1.0, max=500.0, unit="N", help="saturation (default: part)"),
        "threshold_n": dict(default=None, min=0.0, max=10.0, unit="N", help="contact threshold (default: part min)"),
        "cal_residual": dict(default=0.25, min=0.0, max=1.0, unit="", help="fraction of the part-to-part gain spread left"),
        "lpf_s": dict(default=0.01, min=0.0, max=1.0, unit="s", help="analog RC filter time constant"),
    }

    def __init__(self, name, params=None, mount=None, cfg=None):
        super().__init__(name, params, mount, cfg)
        self.model = MODELS[self.p("model", "fsr402")]
        self.max_n = float(self.p("max_n", self.model["max_n"]))
        self.thr = float(self.p("threshold_n", self.model["min_n"]))
        self._res = np.zeros(6)
        self._y = None

    def mass_g(self):
        return 6 * self.model["mass"]

    def current_ma(self):
        return 6 * self.model["ma"]

    def info(self):
        d = super().info()
        d.update(part=self.model["part"], interface=self.model["iface"])
        return d

    def attach(self, sim):
        super().attach(sim)
        info = sim.info
        self.nfeet = len(info.leg_names)
        self.foot_geom = np.asarray(info.foot_geom_id, dtype=int)
        self.foot_body = np.array([sim.model.geom_bodyid[g] for g in self.foot_geom], dtype=int)
        self.gmap = np.full(sim.model.ngeom, -1, dtype=int)
        self.gmap[self.foot_geom] = np.arange(self.nfeet)
        self.gain = 1.0 + self.rng.normal(0, self.model["spread"], self.nfeet) * float(self.p("cal_residual", 0.25))
        self.foot_site = np.asarray(info.foot_site_id, dtype=int)
        self.leg_names = list(info.leg_names)
        self.keys = [f"{nm}_n" for nm in self.leg_names]
        self.units = {"sum_n": "N", "sum_fz_true_n": "N", "n_contact": "", "cop_x_mm": "mm", "cop_y_mm": "mm"}
        self.units.update({k: "N" for k in self.keys})
        self.tibia = self.p("axis", "tibia") == "tibia"
        tau = float(self.p("lpf_s", 0.01))
        self.a_lpf = 1.0 - math.exp(-(1.0 / self.rate_hz) / tau) if tau > 0 else 1.0

    def ground_reaction(self, sim):
        """True per-foot ground-reaction force (world, N), force-weighted contact points and weights."""
        import mujoco
        m, d = sim.model, sim.data
        F = np.zeros((self.nfeet, 3))
        P = np.zeros((self.nfeet, 3))
        W = np.zeros(self.nfeet)
        nc = d.ncon
        if nc:
            con = d.contact
            g = con.geom[:nc]
            k1, k2 = self.gmap[g[:, 0]], self.gmap[g[:, 1]]
            idx = np.nonzero((k1 >= 0) | (k2 >= 0))[0]
            if idx.size:
                frames, cpos = con.frame, con.pos
                res = self._res
                fc = np.empty((idx.size, 3))
                for j, i in enumerate(idx.tolist()):
                    mujoco.mj_contactForce(m, d, i, res)
                    fc[j] = res[:3]
                fr = frames[idx].reshape(-1, 3, 3)
                f_on_g2 = np.einsum("nij,ni->nj", fr, fc)              # frame rows = axes: f_w = frame^T f_c
                foot_is_g2 = k2[idx] >= 0
                k = np.where(foot_is_g2, k2[idx], k1[idx])
                f_foot = np.where(foot_is_g2[:, None], f_on_g2, -f_on_g2)
                fn = np.abs(fc[:, 0])
                np.add.at(F, k, f_foot)
                np.add.at(P, k, cpos[idx] * fn[:, None])
                np.add.at(W, k, fn)
                P[W > 0] /= W[W > 0, None]
        return F, P, W

    def update(self, sim, t):
        if not self.due(t):
            return None
        d = sim.data
        F, P, W = self.ground_reaction(sim)
        if self.tibia:
            ax = d.xmat[self.foot_body][:, [2, 5, 8]]                   # shank +z (foot -> knee) in world
            f_true = np.maximum((F * ax).sum(axis=1), 0.0)
        else:
            f_true = np.maximum(F[:, 2], 0.0)
        mdl = self.model
        y = f_true * self.gain
        y += self.rng.standard_normal(self.nfeet) * (mdl["rel"] * y + mdl["abs_n"])
        if self._y is None or self.a_lpf >= 1.0:
            self._y = y
        else:
            self._y += self.a_lpf * (y - self._y)
        q = self.max_n / mdl["adc"]
        y = np.round(np.clip(self._y, 0.0, self.max_n) / q) * q
        contact = y >= self.thr
        y[~contact] = 0.0
        # CoP and feet in the torso frame
        b = sim.info.torso_body_id
        Rt = d.xmat[b].reshape(3, 3)
        pt = d.xpos[b]
        feet_w = d.site_xpos[self.foot_site]
        feet_b = (feet_w - pt) @ Rt
        tot = float(y.sum())
        if tot > 1e-6:
            Pc = np.where(W[:, None] > 0, P, feet_w)
            cop_b = ((Pc * y[:, None]).sum(axis=0) / tot - pt) @ Rt
        else:
            cop_b = np.full(3, np.nan)
        yl = y.tolist()
        vals = {"sum_n": tot, "sum_fz_true_n": float(F[:, 2].sum()), "n_contact": int(contact.sum()),
                "cop_x_mm": float(cop_b[0] * 1000), "cop_y_mm": float(cop_b[1] * 1000)}
        vals.update(zip(self.keys, yl))
        return self.reading(t, vals, self.units, extra={
            "forces_n": y, "contact": contact, "saturated": y >= self.max_n * 0.999, "true_n": f_true,
            "grf_world_n": F, "feet_xy_body_mm": feet_b[:, :2] * 1000.0, "cop_xy_body_mm": cop_b[:2] * 1000.0,
            "leg_names": self.leg_names, "max_n": self.max_n})
