"""Geodesy and atmosphere helpers for the navigation / environment sensors.

World frame convention used by all sensors: the MuJoCo world is a local
**ENU tangent plane** at a geodetic origin: +X = East, +Y = North, +Z = Up.
So the compass (true) heading of the robot is ``90 deg - yaw_world`` where
``yaw_world`` is measured CCW from +X.

* WGS84 ellipsoid: geodetic <-> ECEF <-> local ENU (exact, not a flat-earth
  approximation; the ECEF -> geodetic inverse uses Bowring's method with a few
  fixed-point refinements, sub-millimetre at these scales).
* ISA (International Standard Atmosphere, troposphere, ICAO Doc 7488):
  ``p = p0 (1 - L h / T0) ^ (g0 M / (R L))``.
* Geomagnetic field vector from total intensity F, inclination I (dip, positive
  = pointing down) and declination D (positive = east of true north).

The default origin (lat 12.92, lon 77.50, alt 920 m, "Bengaluru (approx.)") and the default field (41 uT, I +11 deg, D -1.5 deg) are
APPROXIMATE values for a showcase, not surveyed data.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

# ---------------------------------------------------------------- WGS84
WGS84_A = 6378137.0                     # semi-major axis (m)
WGS84_F = 1.0 / 298.257223563           # flattening
WGS84_B = WGS84_A * (1.0 - WGS84_F)     # semi-minor axis
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)    # first eccentricity squared
WGS84_EP2 = WGS84_E2 / (1.0 - WGS84_E2)  # second eccentricity squared

DEFAULT_ORIGIN = (12.92, 77.50, 920.0)  # lat deg, lon deg, ellipsoidal alt m (approximate)
DEFAULT_FIELD = (41.0, 11.0, -1.5)      # total uT, inclination deg, declination deg (approximate)


def geodetic_to_ecef(lat_deg: float, lon_deg: float, h_m: float) -> np.ndarray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)     # prime-vertical radius of curvature
    return np.array([(N + h_m) * cl * math.cos(lon),
                     (N + h_m) * cl * math.sin(lon),
                     (N * (1.0 - WGS84_E2) + h_m) * sl])


def ecef_to_geodetic(x: float, y: float, z: float) -> Tuple[float, float, float]:
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    # Bowring's initial parametric latitude, then refine
    th = math.atan2(z * WGS84_A, p * WGS84_B)
    lat = math.atan2(z + WGS84_EP2 * WGS84_B * math.sin(th) ** 3,
                     p - WGS84_E2 * WGS84_A * math.cos(th) ** 3)
    for _ in range(3):
        sl = math.sin(lat)
        N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)
        h = p / math.cos(lat) - N if abs(lat) < math.radians(89.0) else z / sl - N * (1 - WGS84_E2)
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * N / (N + h)))
    sl = math.sin(lat)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)
    h = p / math.cos(lat) - N if abs(lat) < math.radians(89.0) else z / sl - N * (1 - WGS84_E2)
    return math.degrees(lat), math.degrees(lon), h


def enu_rotation(lat_deg: float, lon_deg: float) -> np.ndarray:
    """R such that ECEF_delta = R @ [e, n, u]; columns are the E, N, U unit vectors in ECEF."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sl, cl, so, co = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    return np.array([[-so, -sl * co, cl * co],
                     [co, -sl * so, cl * so],
                     [0.0, cl, sl]])


class LocalTangentPlane:
    """ENU <-> geodetic around a fixed origin (cached ECEF origin and rotation)."""

    def __init__(self, lat0_deg: float = DEFAULT_ORIGIN[0], lon0_deg: float = DEFAULT_ORIGIN[1],
                 h0_m: float = DEFAULT_ORIGIN[2]):
        self.lat0, self.lon0, self.h0 = float(lat0_deg), float(lon0_deg), float(h0_m)
        self.o = geodetic_to_ecef(self.lat0, self.lon0, self.h0)
        self.R = enu_rotation(self.lat0, self.lon0)

    def enu_to_geodetic(self, e: float, n: float, u: float) -> Tuple[float, float, float]:
        x = self.o + self.R @ np.array([e, n, u], float)
        return ecef_to_geodetic(*x)

    def geodetic_to_enu(self, lat_deg: float, lon_deg: float, h_m: float) -> np.ndarray:
        x = geodetic_to_ecef(lat_deg, lon_deg, h_m)
        return self.R.T @ (x - self.o)

    def meters_per_deg(self) -> Tuple[float, float]:
        """(m per deg latitude, m per deg longitude) at the origin (meridian / parallel radii)."""
        lat = math.radians(self.lat0)
        s2 = math.sin(lat) ** 2
        M = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * s2) ** 1.5
        N = WGS84_A / math.sqrt(1 - WGS84_E2 * s2)
        return math.radians(1.0) * M, math.radians(1.0) * N * math.cos(lat)


def enu_to_geodetic(e, n, u, lat0=DEFAULT_ORIGIN[0], lon0=DEFAULT_ORIGIN[1], h0=DEFAULT_ORIGIN[2]):
    return LocalTangentPlane(lat0, lon0, h0).enu_to_geodetic(e, n, u)


def haversine_m(lat1, lon1, lat2, lon2, r=6371008.8) -> float:
    """Great-circle distance on the mean sphere (for quick error checks)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


# ---------------------------------------------------------------- ISA atmosphere
ISA_P0 = 101325.0      # Pa, sea level
ISA_T0 = 288.15        # K
ISA_L = 0.0065         # K/m, tropospheric lapse rate
ISA_G0 = 9.80665       # m/s^2
ISA_M = 0.0289644      # kg/mol, dry air
ISA_R = 8.3144598      # J/(mol K)
ISA_EXP = ISA_G0 * ISA_M / (ISA_R * ISA_L)    # 5.25588


def isa_pressure_pa(h_m: float, p0_pa: float = ISA_P0, t0_k: float = ISA_T0) -> float:
    """Static pressure at geopotential altitude h (troposphere, h < 11 km)."""
    return p0_pa * (1.0 - ISA_L * h_m / t0_k) ** ISA_EXP


def isa_altitude_m(p_pa: float, p0_pa: float = ISA_P0, t0_k: float = ISA_T0) -> float:
    """Inverse of :func:`isa_pressure_pa` (pressure altitude for a given QNH p0)."""
    return t0_k / ISA_L * (1.0 - (p_pa / p0_pa) ** (1.0 / ISA_EXP))


def isa_temperature_c(h_m: float, t0_k: float = ISA_T0) -> float:
    return t0_k - ISA_L * h_m - 273.15


# ---------------------------------------------------------------- geomagnetism
def field_enu(total_ut: float = DEFAULT_FIELD[0], incl_deg: float = DEFAULT_FIELD[1],
              decl_deg: float = DEFAULT_FIELD[2]) -> np.ndarray:
    """Field vector (E, N, U) in uT. Inclination positive = field dips below the horizon."""
    I, D = math.radians(incl_deg), math.radians(decl_deg)
    H = total_ut * math.cos(I)
    return np.array([H * math.sin(D), H * math.cos(D), -total_ut * math.sin(I)])


def compass_heading_deg(yaw_world_rad: float) -> float:
    """True heading (deg, clockwise from north, 0..360) of a body whose +X points at yaw_world (CCW from East)."""
    return (90.0 - math.degrees(yaw_world_rad)) % 360.0


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------- per-world site environment
# APPROXIMATE showcase values. Each simulated world is given a plausible (fictional) site so
# that altitude-, latitude- and climate-dependent sensors read sensibly. Geomagnetic numbers are
# rounded WMM-style values for the region (not computed from a model), labelled approximate.
#   origin: (lat, lon, altitude m; used as GNSS height AND barometric elevation, geoid separation ignored); field: (total uT, inclination deg, declination deg)
#   sky: fraction of open sky for GNSS (0 = indoor); n_pl: radio path-loss exponent; rh: % humidity
ENVIRONMENTS = {
    "lab":    dict(title="Indoor lab, Bengaluru (approx.)", origin=(12.92, 77.50, 920.0), field=(41.0, 11.0, -1.5),
                   temp_c=26.0, rh=50.0, sky=0.0, n_pl=3.0, planet="earth"),
    "meadow": dict(title="Bengaluru outskirts (approx.)", origin=(12.92, 77.50, 920.0), field=(41.0, 11.0, -1.5),
                   temp_c=28.0, rh=60.0, sky=1.0, n_pl=2.2, planet="earth"),
    "forest": dict(title="Western Ghats, Kodagu (approx.)", origin=(12.42, 75.74, 1150.0), field=(41.0, 10.0, -1.6),
                   temp_c=24.0, rh=82.0, sky=0.55, n_pl=3.2, planet="earth"),
    "alpine": dict(title="Ladakh plateau (approx.)", origin=(34.15, 77.58, 3500.0), field=(49.0, 48.0, 2.0),
                   temp_c=9.0, rh=40.0, sky=1.0, n_pl=2.1, planet="earth"),
    "beach":  dict(title="Goa coast (approx.)", origin=(15.50, 73.75, 5.0), field=(41.5, 19.0, -1.0),
                   temp_c=31.0, rh=78.0, sky=1.0, n_pl=2.1, planet="earth"),
    "desert": dict(title="Thar desert, Jaisalmer (approx.)", origin=(26.91, 70.90, 230.0), field=(47.0, 40.0, 1.0),
                   temp_c=41.0, rh=12.0, sky=1.0, n_pl=2.0, planet="earth"),
    # Mars: no GNSS constellation, no global dipole field (crustal remnants only, ~0.1 uT here),
    # ~6 hPa surface pressure (Jezero crater area, approx.), mean -55 degC.
    "mars":   dict(title="Mars, Jezero crater (approx.)", origin=(18.44, 77.45, -2600.0), field=(0.1, 0.0, 0.0),
                   temp_c=-55.0, rh=0.0, sky=1.0, n_pl=2.0, planet="mars"),
}
_LEGACY_AMBIENT = {"arena": "lab", "flat": "meadow", "terrain": "meadow"}

MARS_P0_PA = 610.0          # mean surface pressure at the areoid datum (approx.)
MARS_SCALE_H_M = 11100.0    # atmospheric scale height (approx.)


def ambient_key(scenario: str, world=None) -> str:
    if world is not None and getattr(world, "ambient", None) in ENVIRONMENTS:
        return world.ambient
    return _LEGACY_AMBIENT.get(scenario, "meadow" if scenario not in ENVIRONMENTS else scenario)


def environment(scenario: str = "flat", world=None) -> dict:
    """The site environment of a scenario / world (a copy; tweak freely)."""
    k = ambient_key(scenario, world)
    e = dict(ENVIRONMENTS.get(k, ENVIRONMENTS["meadow"]))
    e["key"] = k
    return e


def sim_environment(sim) -> dict:
    """environment() for a running HexapodSim (cached on the sim)."""
    e = getattr(sim, "_sensor_env", None)
    if e is None:
        e = environment(getattr(sim, "scenario", "flat"), getattr(sim, "world", None))
        try:
            sim._sensor_env = e
        except Exception:
            pass
    return e


def pressure_pa(alt_m: float, env: dict, qnh_pa: float = ISA_P0) -> float:
    """Static pressure at an altitude for the planet of ``env`` (ISA on Earth, isothermal exp on Mars)."""
    if env.get("planet") == "mars":
        return MARS_P0_PA * math.exp(-alt_m / MARS_SCALE_H_M)
    return isa_pressure_pa(alt_m, qnh_pa)
