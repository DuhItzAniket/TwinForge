"""GNSS receiver (u-blox NEO-6M, UART 9600; optional RTK like a ZED-F9P), SIMULATED.

* Truth: the antenna position (mount on the torso) in the MuJoCo world, a local ENU tangent
  plane at the world's geodetic origin, converted to WGS84 latitude/longitude/ellipsoidal
  height with the exact ENU -> ECEF -> geodetic transform (``geo.LocalTangentPlane``).
  Default origin Bengaluru (approx.; 12.92 N, 77.50 E, 920 m), APPROXIMATE.
* Error: first-order Gauss-Markov (correlated) noise per axis, the standard GNSS error model:
  sigma_h = CEP / 1.1774 (CEP 2.5 m typical for the NEO-6M, open sky), sigma_v = 1.7 sigma_h,
  correlation time ~ 30 s. Scaled with HDOP. ``rtk`` = 2 cm CEP.
* Sky view per world: indoor lab -> no fix; forest canopy -> fewer satellites, higher HDOP;
  Mars -> no GNSS constellation at all. Time to first fix ``ttff_s``.
* Also: speed over ground / course from the true velocity + noise, and an NMEA GGA sentence.
"""
from __future__ import annotations

import math

import numpy as np

from .base import MM, Sensor, housing_geom, sanitize
from .geo import LocalTangentPlane, environment, sim_environment
from .noise import GaussMarkov

CEP_TO_SIGMA = 1.0 / 1.1774      # CEP (50 % circle) of a circular 2D Gaussian = 1.1774 sigma


def _nmea_checksum(body: str) -> str:
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"{c:02X}"


def _nmea_deg(v: float, lat: bool) -> str:
    a = abs(v)
    d = int(a)
    m = (a - d) * 60.0
    return (f"{d:02d}{m:07.4f}" if lat else f"{d:03d}{m:07.4f}") + ("," + ("N" if v >= 0 else "S") if lat
                                                                     else "," + ("E" if v >= 0 else "W"))


class GPS(Sensor):
    TYPE = "gps"
    LABEL = "GNSS / GPS"
    CATEGORY = "navigation"
    EXAMPLE_PART = "u-blox NEO-6M (GY-NEO6MV2)"
    INTERFACE = "UART 9600 (3.3 V)"
    MASS_G = 12.0
    CURRENT_MA = 45.0
    DEFAULT_RATE_HZ = 1.0
    DESCRIPTION = ("Latitude/longitude/altitude with correlated (Gauss-Markov) error, fix/satellites/HDOP "
                   "by sky view, NMEA output; optional RTK. Simulated, approximate origin.")
    DEFAULT_MOUNT = {"x_mm": -55.0, "y_mm": -58.0, "z_mm": 32.0}
    PARAMS = {
        "rate_hz": dict(default=1.0, min=0.1, max=10.0, unit="Hz", help="navigation rate (NEO-6M: 1-5 Hz)"),
        "lat0": dict(default=None, min=-90.0, max=90.0, unit="deg", help="origin latitude (default: per world, approx.)"),
        "lon0": dict(default=None, min=-180.0, max=180.0, unit="deg", help="origin longitude"),
        "alt0": dict(default=None, min=-500.0, max=9000.0, unit="m", help="origin ellipsoidal altitude"),
        "cep_m": dict(default=2.5, min=0.005, max=50.0, unit="m", help="horizontal CEP, open sky"),
        "tau_s": dict(default=30.0, min=0.5, max=3600.0, unit="s", help="error correlation time"),
        "rtk": dict(default=False, unit="", help="RTK fixed solution (2 cm CEP), e.g. u-blox ZED-F9P"),
        "ttff_s": dict(default=3.0, min=0.0, max=60.0, unit="s", help="time to first fix after boot"),
        "sky_view": dict(default=None, min=0.0, max=1.0, unit="", help="open-sky fraction (default: per world)"),
        "hdop0": dict(default=0.9, min=0.5, max=10.0, unit="", help="HDOP with an open sky"),
        "housing": dict(default=True, unit="", help="draw the patch antenna (visual only, no mass)"),
    }

    def __init__(self, name, params=None, mount=None, cfg=None):
        super().__init__(name, params, mount, cfg)
        self.rtk = bool(self.p("rtk", False))
        cep = 0.02 if self.rtk else float(self.p("cep_m", 2.5))
        self.sig_h = cep * CEP_TO_SIGMA
        tau = 5.0 if self.rtk else float(self.p("tau_s", 30.0))
        self.err = GaussMarkov([self.sig_h, self.sig_h, 1.7 * self.sig_h], tau, self.rng, dim=3)
        self._t_prev = None
        self._t0 = None
        self.track = []

    def info(self):
        d = super().info()
        if self.rtk:
            d.update(part="u-blox ZED-F9P (RTK)", interface="UART 38400 / I2C 0x42")
        return d

    def mjcf(self, ctx):
        if not self.p("housing", True):
            return {}
        p = self.mount_pos_m()
        top = ctx.shell_top_mm * MM
        n = sanitize(self.name)
        z = max(top + 0.002, p[2] - 0.003)
        return {"torso_xml": "  ".join([
            housing_geom(f"sxv_{n}_gnd", "box", (0.0125, 0.0125, 0.0008), (p[0], p[1], z - 0.0028), material="pcb"),
            housing_geom(f"sxv_{n}_patch", "box", (0.0090, 0.0090, 0.0020), (p[0], p[1], z), material="horn"),
            housing_geom(f"sxv_{n}_pin", "cylinder", (0.0012, 0.0006), (p[0], p[1], z + 0.0022), material="gold")])}

    def attach(self, sim):
        super().attach(sim)
        env = sim_environment(sim)
        lat, lon, alt = env.get("origin", (12.92, 77.50, 920.0))
        self.ltp = LocalTangentPlane(float(self.p("lat0", lat)), float(self.p("lon0", lon)), float(self.p("alt0", alt)))
        sky = self.p("sky_view", None)
        self.sky = float(env.get("sky", 1.0) if sky is None else sky)
        self.gnss = env.get("planet", "earth") == "earth"
        self.env_title = env.get("title", "")

    def update(self, sim, t):
        if not self.due(t):
            return None
        if self._t0 is None:
            self._t0 = t
        dt = (t - self._t_prev) if self._t_prev is not None else 1.0 / self.rate_hz
        self._t_prev = t
        p, R = self.world_pose(sim)
        sky = self.sky
        # satellites in view / used and HDOP vs sky view (heuristic, typical)
        sats = int(np.clip(round(4 + 8 * sky + self.rng.normal(0, 0.7)), 0, 14)) if sky > 0.15 else int(self.rng.integers(0, 3))
        if not self.gnss:
            sats = 0
        hdop = float(self.p("hdop0", 0.9)) * (1.0 + 2.5 * (1.0 - sky)) * (1 + 0.05 * self.rng.standard_normal())
        fixed = self.gnss and sats >= 4 and (t - self._t0) >= float(self.p("ttff_s", 3.0))
        e = self.err.step(dt) * max(1.0, hdop / float(self.p("hdop0", 0.9)))
        ent = p + e
        lat, lon, h = self.ltp.enu_to_geodetic(*ent)
        tlat, tlon, th = self.ltp.enu_to_geodetic(*p)
        v = np.zeros(3)
        if sim.info.root_qvel_adr >= 0:
            a = sim.info.root_qvel_adr
            v = np.array(sim.data.qvel[a:a + 3])
        vn = v[:2] + self.rng.standard_normal(2) * (0.02 if self.rtk else 0.1)
        sog = float(np.hypot(*vn))
        cog = float(math.degrees(math.atan2(vn[0], vn[1])) % 360.0)
        herr = float(np.hypot(e[0], e[1]))
        fixq = (4 if self.rtk else 1) if fixed else 0
        gga = ""
        if fixed:
            hh = int(t // 3600) % 24
            mm = int(t // 60) % 60
            ss = t % 60
            body = (f"GPGGA,{hh:02d}{mm:02d}{ss:05.2f},{_nmea_deg(lat, True)},{_nmea_deg(lon, False)},{fixq},"
                    f"{sats:02d},{hdop:.1f},{h:.1f},M,0.0,M,,")   # origin altitude used as MSL (no geoid model)
            gga = f"${body}*{_nmea_checksum(body)}"
        if fixed:
            self.track.append((float(t), float(ent[0]), float(ent[1]), float(p[0]), float(p[1])))
            if len(self.track) > 3600:
                del self.track[:600]
        nan = float("nan")
        vals = {"lat": lat if fixed else nan, "lon": lon if fixed else nan, "alt_m": h if fixed else nan,
                "fix": fixq, "sats": sats, "hdop": round(hdop, 2) if fixed else 99.99,
                "sog_m_s": sog if fixed else nan, "cog_deg": cog if fixed else nan,
                "err_m": herr if fixed else nan, "true_lat": tlat, "true_lon": tlon}
        units = {"lat": "deg", "lon": "deg", "alt_m": "m", "fix": "", "sats": "", "hdop": "", "sog_m_s": "m/s",
                 "cog_deg": "deg", "err_m": "m", "true_lat": "deg", "true_lon": "deg"}
        status = ("RTK fixed" if self.rtk else "3D fix") if fixed else (
            "no GNSS (Mars)" if not self.gnss else "no fix (indoor)" if sky <= 0.15 else "acquiring")
        return self.reading(t, vals, units, valid=fixed, extra={
            "status": status, "nmea_gga": gga, "enu_m": ent.copy(), "true_enu_m": p.copy(),
            "cep_m": self.sig_h / CEP_TO_SIGMA * max(1.0, hdop / float(self.p("hdop0", 0.9))),
            "origin": (self.ltp.lat0, self.ltp.lon0, self.ltp.h0), "site": self.env_title,
            "track": self.track[-300:]})
