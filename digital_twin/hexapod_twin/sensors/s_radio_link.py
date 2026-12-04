"""2.4 GHz radio link budget (NRF24L01+PA+LNA, the robot's remote link), SIMULATED.

Log-distance path-loss model with shadowing (typical values, approximate):

    PL(d) = FSPL(d0) + 10 n log10(d / d0) + X_sigma + sum(obstacle losses)
    FSPL(1 m) = 20 log10(4 pi d0 / lambda) = 40.0 dB at 2.44 GHz

* n: path-loss exponent per world (open field ~2.0-2.2, forest ~3.2, indoor lab ~3.0);
* X_sigma: log-normal shadowing, Gauss-Markov in time (sigma 4 dB, ~1.5 s);
* obstacles: the line of sight from the operator's remote (spawn + 1 m behind, held at 1 m)
  to the robot's antenna is ray-cast against group-0 geoms; every geom crossed adds a
  material loss (wood ~6 dB, rock ~12 dB, concrete ~10 dB ... see ``SURFACE_PROPS``);
* link budget: Tx +20 dBm (PA at MAX), 2 dBi antennas each side; receiver sensitivity from the
  nRF24L01+ datasheet (-94 / -85 / -82 dBm at 250 k / 1 M / 2 Mbps) improved by the LNA
  (``lna_db``, ~6 dB assumed);
* packet error rate: logistic in the fade margin (50 % at 0 dB margin, 2 dB slope) plus a
  residual loss; ``link_quality_pct`` = received fraction of the last 50 packets (1 s at the
  firmware's 50 Hz).

The real NRF24 reports no RSSI, only RPD (received power > -64 dBm); the RSSI here is the model
value. OBSERVATIONAL ONLY: the twin's Command link is not affected.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .base import GROUP_OBSTACLES, Sensor, SurfaceLookup
from .geo import sim_environment
from .noise import GaussMarkov

C = 299792458.0
SENS = {"250k": -94.0, "1M": -85.0, "2M": -82.0}
PA = {"MIN": -18.0, "LOW": -12.0, "HIGH": -6.0, "MAX": 0.0}


class RadioLink(Sensor):
    TYPE = "radio_link"
    LABEL = "Radio link (2.4 GHz)"
    CATEGORY = "comms"
    EXAMPLE_PART = "NRF24L01+PA+LNA"
    INTERFACE = "SPI (+CE, CSN), 3.3 V only"
    MASS_G = 8.0
    CURRENT_MA = 115.0
    DEFAULT_RATE_HZ = 10.0
    DESCRIPTION = ("Link budget to the operator's remote: log-distance path loss, shadowing and per-obstacle "
                   "attenuation along the line of sight; packet loss and link quality. Observational only.")
    DEFAULT_MOUNT = {"x_mm": -99.0, "y_mm": 30.0, "z_mm": 118.0}      # tip of the real robot's antenna
    PARAMS = {
        "data_rate": dict(default="1M", choices=list(SENS), unit="bps", help="air data rate"),
        "pa_level": dict(default="MAX", choices=list(PA), unit="", help="nRF24 PA level (module PA adds ~+20 dB at MAX)"),
        "pa_gain_db": dict(default=20.0, min=0.0, max=30.0, unit="dB", help="external PA gain"),
        "lna_db": dict(default=6.0, min=0.0, max=20.0, unit="dB", help="sensitivity improvement by the LNA"),
        "antenna_dbi": dict(default=2.0, min=-5.0, max=12.0, unit="dBi", help="antenna gain (each side)"),
        "freq_ghz": dict(default=2.44, min=2.4, max=2.525, unit="GHz", help="channel frequency"),
        "path_loss_n": dict(default=None, min=1.5, max=6.0, unit="", help="path-loss exponent (default: per world)"),
        "shadow_db": dict(default=4.0, min=0.0, max=15.0, unit="dB", help="log-normal shadowing, 1 sigma"),
        "operator_x": dict(default=None, min=-200.0, max=200.0, unit="m", help="remote position x (default: spawn - 1 m)"),
        "operator_y": dict(default=None, min=-200.0, max=200.0, unit="m", help="remote position y"),
        "operator_z": dict(default=1.0, min=0.0, max=5.0, unit="m", help="remote height above the spawn ground"),
        "packet_hz": dict(default=50.0, min=1.0, max=1000.0, unit="Hz", help="control packet rate"),
    }

    def attach(self, sim):
        super().attach(sim)
        env = sim_environment(sim)
        self.n = float(self.p("path_loss_n", env.get("n_pl", 2.2)))
        info = sim.info
        sx, sy, sz = info.spawn_pos
        yaw = info.spawn_yaw
        gz = 0.0
        w = getattr(sim, "world", None)
        if w is not None and getattr(w, "ground_height", None) is not None:
            try:
                gz = float(w.ground_height(sx - math.cos(yaw), sy - math.sin(yaw)))
            except Exception:
                gz = 0.0
        ox = self.p("operator_x", None)
        oy = self.p("operator_y", None)
        self.op = np.array([sx - math.cos(yaw) if ox is None else float(ox),
                            sy - math.sin(yaw) if oy is None else float(oy),
                            gz + float(self.p("operator_z", 1.0))])
        lam = C / (float(self.p("freq_ghz", 2.44)) * 1e9)
        self.pl0 = 20.0 * math.log10(4 * math.pi * 1.0 / lam)
        self.tx = PA[self.p("pa_level", "MAX")] + float(self.p("pa_gain_db", 20.0))
        self.tx = min(self.tx, 20.0)                         # module output caps at ~+20 dBm
        self.sens = SENS[self.p("data_rate", "1M")] - float(self.p("lna_db", 6.0))
        self.shadow = GaussMarkov(float(self.p("shadow_db", 4.0)), 1.5, self.rng)
        self._surf = SurfaceLookup(sim)
        self.hist = deque(maxlen=50)
        self._t_prev = None
        self._pkt_phase = 0.0
        self._gid = np.zeros(1, dtype=np.int32)
        self.sent = self.lost = 0

    def _obstacles(self, sim, a, b):
        """(total dB, list of (geom id, material)) of group-0 geoms crossed by the segment a->b."""
        import mujoco
        m, d = sim.model, sim.data
        v = b - a
        L = float(np.linalg.norm(v))
        if L < 1e-6:
            return 0.0, []
        u = v / L
        p = a.copy()
        travelled = 0.0
        seen = []
        db = 0.0
        for _ in range(12):
            dist = mujoco.mj_ray(m, d, p, u, GROUP_OBSTACLES, 1, -1, self._gid)
            if dist < 0 or travelled + dist >= L:
                break
            g = int(self._gid[0])
            if g not in [s[0] for s in seen]:
                mat, props = self._surf.get(g)
                seen.append((g, mat))
                db += props["rf_db"]
            step = dist + 1e-3
            p = p + u * step
            travelled += step
        return db, seen

    def update(self, sim, t):
        if not self.due(t):
            return None
        dt = (t - self._t_prev) if self._t_prev is not None else 1.0 / self.rate_hz
        self._t_prev = t
        ant, _ = self.world_pose(sim)
        dvec = ant - self.op
        dist = max(0.05, float(np.linalg.norm(dvec)))
        obst_db, seen = self._obstacles(sim, self.op, ant)
        pl = self.pl0 + 10.0 * self.n * math.log10(max(dist, 0.1) / 1.0)
        sh = float(self.shadow.step(dt)[0])
        g = 2 * float(self.p("antenna_dbi", 2.0))
        rssi = self.tx + g - pl - obst_db - sh
        margin = rssi - self.sens
        per = 0.003 + (1.0 - 0.003) / (1.0 + math.exp(margin / 2.0))
        # packets since the last sample
        n_new = float(self.p("packet_hz", 50.0)) * dt + self._pkt_phase
        k = int(n_new)
        self._pkt_phase = n_new - k
        lost = self.rng.random(k) < per
        self.hist.extend((~lost).tolist())
        self.sent += k
        self.lost += int(lost.sum())
        lq = 100.0 * (sum(self.hist) / len(self.hist)) if self.hist else 100.0
        return self.reading(t, {"rssi_dbm": rssi, "distance_m": dist, "path_loss_db": pl, "obstacle_db": obst_db,
                                "n_obstacles": len(seen), "margin_db": margin, "packet_loss_pct": 100.0 * per,
                                "link_quality_pct": lq, "rpd": bool(rssi > -64.0)},
                            {"rssi_dbm": "dBm", "distance_m": "m", "path_loss_db": "dB", "obstacle_db": "dB",
                             "n_obstacles": "", "margin_db": "dB", "packet_loss_pct": "%", "link_quality_pct": "%",
                             "rpd": ""},
                            valid=margin > 0,
                            extra={"operator_xyz": self.op.copy(), "antenna_xyz": ant.copy(),
                                   "obstacles": [m for _, m in seen], "sensitivity_dbm": self.sens, "tx_dbm": self.tx,
                                   "path_loss_n": self.n, "packets_sent": self.sent, "packets_lost": self.lost,
                                   "note": "model RSSI (the NRF24 itself only reports RPD > -64 dBm); observational"})
