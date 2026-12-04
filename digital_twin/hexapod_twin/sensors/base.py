"""Sensor framework: the :class:`Reading` record and the :class:`Sensor` base class.

Every simulated sensor (the "Mk2 virtual prototype") is a subclass of
:class:`Sensor` that declares its catalogue data as class attributes (part,
interface, mass, current, rate, parameters) and implements a few hooks:

* ``mjcf(ctx)`` (optional) returns MJCF fragments to splice into the model:
  ``{"torso_xml": str, "sensor_xml": str, "option_attrs": dict}``.
  ``torso_xml`` goes inside ``<body name="torso">`` (sites, cameras; never
  geoms with mass or contacts), ``sensor_xml`` inside ``<sensor>``, and
  ``option_attrs`` onto ``<option>`` (e.g. ``magnetic``). None of these change
  the dynamics.
* ``attach(sim)`` resolves ids after compilation.
* ``update(sim, t)`` is called every control tick (50 Hz) and is internally
  rate-limited to ``rate_hz`` via :meth:`due`. It returns a :class:`Reading`
  when a new sample was produced, else ``None``.
* ``wants_render()`` / ``render(sim, vision_ctx)``: vision sensors only.

Mount convention (``mount`` dict, torso body frame, X forward, Y left, Z up):
``x_mm, y_mm, z_mm`` and intrinsic Z-Y-X angles ``yaw_deg, pitch_deg, roll_deg``
(yaw about +Z, then pitch about the new +Y, positive = nose DOWN as in the
right-hand rule, then roll about +X). The sensor's boresight is its +X axis.

All values produced here are SIMULATED with typical-datasheet noise models;
they are observational and never feed the firmware control loop.
"""
from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

CATEGORIES = ("proximity", "navigation", "environment", "vision", "contact", "power", "comms", "custom")
MOUNT_KEYS = ("x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg")
MM = 0.001


@dataclass
class Reading:
    """One sample of one sensor."""
    name: str
    type: str
    t: float
    values: dict                       # scalar values, e.g. {"lat": 12.92, "lon": 77.50, "hdop": 0.9}
    units: dict                        # e.g. {"lat": "deg", "lon": "deg", "hdop": ""}
    image: Optional[np.ndarray] = None  # HxWx3 uint8 for cameras / visualisation-ready images
    valid: bool = True
    extra: dict = field(default_factory=dict)   # arrays: scan ranges, per-foot forces, per-servo temps ...

    def scalars(self) -> Dict[str, float]:
        """Flat numeric values only (for logs and generic tiles)."""
        out = {}
        for k, v in self.values.items():
            if isinstance(v, (bool, np.bool_)):
                out[k] = float(v)
            elif isinstance(v, (int, float, np.integer, np.floating)):
                out[k] = float(v)
        return out


@dataclass
class MjcfContext:
    """What a sensor may need to know when it emits MJCF (before compilation)."""
    cfg: Any                          # RobotConfig
    scenario: str = "arena"
    world: Any = None                 # WorldSpec for world scenarios, else None
    torso_half_extent_mm: tuple = (130.0, 110.0, 23.0)   # rough shell half-size (x, y, z)
    shell_top_mm: float = 27.8        # top surface of the dome above the torso origin


def sanitize(name: str) -> str:
    """A string usable as an MJCF name fragment."""
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(name))
    return s or "sensor"


def rpy_to_mat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll); columns are the sensor axes in the parent frame."""
    r, p, y = (math.radians(a) for a in (roll_deg, pitch_deg, yaw_deg))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    Ry = np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
    Rx = np.array([[1.0, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), MuJoCo order."""
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).reshape(-1))
    return q


def fmt(*v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


class Sensor:
    """Base class of every simulated sensor. Subclasses override the class attributes
    and the hooks they need; see the module docstring for the contract."""

    TYPE: str = "base"
    LABEL: str = "Sensor"
    CATEGORY: str = "custom"        # proximity | navigation | environment | vision | contact | power | comms | custom
    EXAMPLE_PART: str = ""
    INTERFACE: str = ""             # "I2C 0x0D", "UART 9600", "SPI", "analog", "digital"
    MASS_G: float = 0.0
    CURRENT_MA: float = 0.0
    DEFAULT_RATE_HZ: float = 10.0
    DESCRIPTION: str = ""
    # name -> dict(default=, min=, max=, unit=, help=, choices=)   (drives the Studio forms)
    PARAMS: Dict[str, dict] = {}
    DEFAULT_MOUNT: Dict[str, float] = {}
    VISION: bool = False            # True for sensors that need render()

    # common parameters every sensor understands (merged under PARAMS)
    COMMON_PARAMS: Dict[str, dict] = {
        "rate_hz": dict(default=None, min=0.1, max=1000.0, unit="Hz", help="sample rate (default: the part's typical rate)"),
        "seed": dict(default=None, min=0, max=2**31 - 1, unit="", help="noise seed (default: derived from the name)"),
    }

    def __init__(self, name: str, params: Optional[dict] = None, mount: Optional[dict] = None, cfg=None):
        self.name = str(name)
        self.cfg = cfg
        self.warnings: List[str] = []
        self.params: Dict[str, Any] = self._resolve_params(params or {})
        m = {k: 0.0 for k in MOUNT_KEYS}
        m.update({k: float(v) for k, v in (self.DEFAULT_MOUNT or {}).items() if k in MOUNT_KEYS})
        for k, v in (mount or {}).items():
            if k in MOUNT_KEYS:
                try:
                    m[k] = float(v)
                except (TypeError, ValueError):
                    self.warnings.append(f"mount.{k}={v!r} is not a number; using {m[k]}")
            else:
                self.warnings.append(f"unknown mount key {k!r} ignored")
        self.mount = m
        rate = self.params.get("rate_hz")
        self.rate_hz: float = float(rate) if rate else float(self.DEFAULT_RATE_HZ)
        seed = self.params.get("seed")
        if seed is None:
            seed = zlib.crc32(f"{self.TYPE}:{self.name}".encode()) & 0x7FFFFFFF
        self.rng = np.random.default_rng(int(seed))
        self._next_t: Optional[float] = None
        self.last: Optional[Reading] = None
        self.n_samples = 0
        self.site_id = -1

    # ------------------------------------------------------------------ params
    @classmethod
    def all_params(cls) -> Dict[str, dict]:
        out = dict(cls.COMMON_PARAMS)
        out.update(cls.PARAMS or {})
        return out

    def _resolve_params(self, given: dict) -> Dict[str, Any]:
        spec = self.all_params()
        out = {k: v.get("default") for k, v in spec.items()}
        for k, v in given.items():
            if k not in spec:
                out[k] = v                      # keep it (plugins may read extra keys), but warn
                self.warnings.append(f"unknown param {k!r} for {self.TYPE}")
                continue
            s = spec[k]
            d = s.get("default")
            if v is None:
                out[k] = d
                continue
            if "choices" in s and s["choices"] and v not in s["choices"]:
                self.warnings.append(f"{k}={v!r} not in {s['choices']}; using {d!r}")
                out[k] = d
                continue
            if isinstance(d, bool):
                out[k] = bool(v)
                continue
            if isinstance(d, (int, float)) or s.get("min") is not None or s.get("max") is not None:
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    self.warnings.append(f"{k}={v!r} is not a number; using {d!r}")
                    out[k] = d
                    continue
                lo, hi = s.get("min"), s.get("max")
                if lo is not None and x < lo:
                    self.warnings.append(f"{k}={x} below min {lo}; clamped")
                    x = lo
                if hi is not None and x > hi:
                    self.warnings.append(f"{k}={x} above max {hi}; clamped")
                    x = hi
                out[k] = int(round(x)) if isinstance(d, int) and not isinstance(d, bool) else x
                continue
            out[k] = v
        return out

    def p(self, key: str, default=None):
        v = self.params.get(key, default)
        return default if v is None else v

    # ------------------------------------------------------------------ mount helpers
    @property
    def site_name(self) -> str:
        return f"sx_{sanitize(self.name)}"

    def mount_pos_m(self) -> np.ndarray:
        m = self.mount
        return np.array([m["x_mm"], m["y_mm"], m["z_mm"]]) * MM

    def mount_R(self) -> np.ndarray:
        m = self.mount
        return rpy_to_mat(m["roll_deg"], m["pitch_deg"], m["yaw_deg"])

    def mount_quat(self) -> np.ndarray:
        return mat_to_quat(self.mount_R())

    def site_xml(self, suffix: str = "", pos_m=None, R=None, size: float = 0.004,
                 rgba: str = "0.2 0.7 1 0") -> str:
        """A (invisible by default) site under the torso at the mount (or a custom pose)."""
        pos = self.mount_pos_m() if pos_m is None else np.asarray(pos_m, float)
        q = mat_to_quat(self.mount_R() if R is None else R)
        return (f'<site name="{self.site_name}{suffix}" pos="{fmt(*pos)}" quat="{fmt(*q)}" '
                f'size="{size:.4f}" rgba="{rgba}" group="4"/>')

    def world_pose(self, sim):
        """(pos[3], R[3x3]) of the mount in the world, from the site if we made one, else from the torso."""
        d = sim.data
        if self.site_id >= 0:
            return d.site_xpos[self.site_id].copy(), d.site_xmat[self.site_id].reshape(3, 3).copy()
        b = sim.info.torso_body_id
        Rt = d.xmat[b].reshape(3, 3)
        return d.xpos[b] + Rt @ self.mount_pos_m(), Rt @ self.mount_R()

    # ------------------------------------------------------------------ rate limiting
    def due(self, t: float) -> bool:
        """True when a new sample is due at time t (keeps the long-run average at rate_hz)."""
        if self.rate_hz <= 0:
            return False
        period = 1.0 / self.rate_hz
        if self._next_t is None:
            self._next_t = t + period
            return True
        if t + 1e-9 >= self._next_t:
            self._next_t += period
            if self._next_t <= t:              # fell behind (e.g. rate > tick rate): resync
                self._next_t = t + period
            return True
        return False

    def reading(self, t: float, values: dict, units: dict, **kw) -> Reading:
        r = Reading(name=self.name, type=self.TYPE, t=float(t), values=values, units=units, **kw)
        self.last = r
        self.n_samples += 1
        return r

    # ------------------------------------------------------------------ hooks
    def mjcf(self, ctx: MjcfContext) -> dict:
        """Optional MJCF fragments: {"torso_xml": str, "sensor_xml": str, "option_attrs": dict}."""
        return {}

    def attach(self, sim) -> None:
        """Resolve ids after compilation (default: our mount site if it exists)."""
        import mujoco
        self.site_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, self.site_name)

    def update(self, sim, t: float) -> Optional[Reading]:
        return None

    def wants_render(self) -> bool:
        return False

    def render(self, sim, vision_ctx) -> Optional[Reading]:
        return None

    def close(self) -> None:
        """Release resources (renderers etc.). Called by SensorSuite.close()."""

    # ------------------------------------------------------------------ catalogue
    @classmethod
    def class_info(cls) -> dict:
        return dict(type=cls.TYPE, label=cls.LABEL, category=cls.CATEGORY, part=cls.EXAMPLE_PART,
                    interface=cls.INTERFACE, mass_g=cls.MASS_G, current_ma=cls.CURRENT_MA,
                    rate_hz=cls.DEFAULT_RATE_HZ, description=cls.DESCRIPTION, vision=cls.VISION,
                    params={k: dict(v) for k, v in cls.all_params().items()},
                    default_mount=dict(cls.DEFAULT_MOUNT or {}))

    def mass_g(self) -> float:
        """Mass of this instance (multi-unit sensors such as an IR ring override this)."""
        return float(self.MASS_G)

    def current_ma(self) -> float:
        return float(self.CURRENT_MA)

    def info(self) -> dict:
        d = self.class_info()
        d.update(name=self.name, rate_hz=self.rate_hz, mass_g=self.mass_g(), current_ma=self.current_ma(),
                 values=dict(self.params), mount=dict(self.mount), warnings=list(self.warnings),
                 simulated=True)
        return d

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r} ({self.TYPE}) {self.rate_hz:g} Hz>"


# ======================================================================
# Shared helpers for sensor authors (ray casting, surface properties)
# ======================================================================
GROUP_OBSTACLES = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)            # IR-visible world obstacles
GROUP_OBSTACLES_TERRAIN = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)    # + walkable terrain (group 2)

# Approximate surface properties by world material (hexapod_twin.worlds.base.SURFACES):
#   ir: diffuse reflectance at ~940 nm (ToF / IR range scales with sqrt(reflectance))
#   us_soft: probability that an ultrasonic echo is absorbed (soft / porous surfaces)
#   rf_db: extra 2.4 GHz attenuation when a link ray crosses one such obstacle
SURFACE_PROPS = {
    "grass": dict(ir=0.45, us_soft=0.55, rf_db=3.0), "leaves": dict(ir=0.40, us_soft=0.60, rf_db=4.0),
    "moss": dict(ir=0.30, us_soft=0.60, rf_db=4.0), "dirt": dict(ir=0.25, us_soft=0.20, rf_db=8.0),
    "sand": dict(ir=0.45, us_soft=0.25, rf_db=8.0), "wet_sand": dict(ir=0.25, us_soft=0.15, rf_db=10.0),
    "gravel": dict(ir=0.30, us_soft=0.30, rf_db=8.0), "rock": dict(ir=0.30, us_soft=0.02, rf_db=12.0),
    "snow": dict(ir=0.80, us_soft=0.50, rf_db=6.0), "concrete": dict(ir=0.55, us_soft=0.01, rf_db=10.0),
    "wood": dict(ir=0.50, us_soft=0.05, rf_db=6.0), "metal": dict(ir=0.70, us_soft=0.00, rf_db=20.0),
    "regolith": dict(ir=0.25, us_soft=0.20, rf_db=8.0), "water": dict(ir=0.05, us_soft=0.00, rf_db=15.0),
    "cactus": dict(ir=0.40, us_soft=0.20, rf_db=6.0),
}
_DEFAULT_SURFACE = dict(ir=0.50, us_soft=0.05, rf_db=8.0)


class RayCaster:
    """Batch of rays from one point with fixed directions in a sensor frame (``mujoco.mj_multiRay``).

    local_dirs: (n, 3) unit vectors in the sensor frame. ``cast`` rotates them by the sensor's
    world rotation R and returns (dist[n], geomid[n]) views (-1 = no hit within ``cutoff``).
    By default only group-0 obstacles are seen (exactly like the firmware IR model); with
    ``include_terrain`` group 2 too, and then the torso body is excluded (its shell is group 2).
    """

    def __init__(self, local_dirs, include_terrain: bool = False, exclude_body: int = -1, normals: bool = False):
        import mujoco  # noqa: F401  (fail early if unavailable)
        self.local = np.ascontiguousarray(np.asarray(local_dirs, float).reshape(-1, 3))
        self.local /= np.linalg.norm(self.local, axis=1, keepdims=True)
        self.n = self.local.shape[0]
        self.group = (GROUP_OBSTACLES_TERRAIN if include_terrain else GROUP_OBSTACLES).copy()
        self.exclude = int(exclude_body)
        self.vec = np.zeros(3 * self.n)
        self.dist = np.zeros(self.n)
        self.gid = np.zeros(self.n, dtype=np.int32)
        self.normal = np.zeros(3 * self.n) if normals else None

    def cast(self, m, d, pnt, R, cutoff: float = 1e6):
        import mujoco
        np.dot(self.local, np.asarray(R).T, out=self.vec.reshape(self.n, 3))
        mujoco.mj_multiRay(m, d, np.ascontiguousarray(pnt, dtype=float), self.vec, self.group, 1, self.exclude,
                           self.gid, self.dist, self.normal, self.n, float(cutoff))
        return self.dist, self.gid

    def world_dirs(self) -> np.ndarray:
        return self.vec.reshape(self.n, 3)


class SurfaceLookup:
    """geom id -> world material name and SURFACE_PROPS (cached per model)."""

    def __init__(self, sim):
        self._m = sim.model
        self._world = getattr(sim, "world", None)
        self._cache: Dict[int, tuple] = {}

    def material(self, gid: int) -> str:
        return self.get(gid)[0]

    def props(self, gid: int) -> dict:
        return self.get(gid)[1]

    def get(self, gid: int):
        gid = int(gid)
        hit = self._cache.get(gid)
        if hit is not None:
            return hit
        import mujoco
        name = mujoco.mj_id2name(self._m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        mat = None
        fn = getattr(self._world, "geom_surface", None) if self._world is not None else None
        if fn is not None:
            try:
                mat = fn(name)
            except Exception:
                mat = None
        if not mat:
            n = name.lower()
            mat = ("wood" if any(k in n for k in ("crate", "trunk", "log", "tree", "palm", "drift")) else
                   "concrete" if any(k in n for k in ("wall", "pillar", "block")) else
                   "metal" if any(k in n for k in ("cyl", "barrel", "metal")) else
                   "cactus" if "cact" in n else "rock")
        out = (mat, SURFACE_PROPS.get(mat, _DEFAULT_SURFACE))
        self._cache[gid] = out
        return out


def cone_dirs(half_angle_deg: float, n_ring: int, rings: int = 1, center: bool = True) -> np.ndarray:
    """Unit vectors filling a cone around +X: optional centre ray + ``rings`` rings of ``n_ring`` rays."""
    out = [[1.0, 0.0, 0.0]] if center else []
    for r in range(1, rings + 1):
        a = math.radians(half_angle_deg) * r / rings
        for k in range(n_ring):
            phi = 2 * math.pi * k / n_ring + (math.pi / n_ring if r % 2 == 0 else 0.0)
            out.append([math.cos(a), math.sin(a) * math.cos(phi), math.sin(a) * math.sin(phi)])
    return np.array(out, float)


VIS_GEOM = 'contype="0" conaffinity="0" group="2" mass="0"'   # visual-only robot geom (no mass, no contacts)


def housing_geom(name: str, gtype: str, size, pos_m, R=None, material: str = "servo", rgba: str = "") -> str:
    """A visual-only part body on the torso (no mass, no contacts, invisible to the IR group 0).
    ``material`` must be one of the robot materials (servo, pcb, gold, link, ir_dark, ir_clear, led, ...)."""
    q = mat_to_quat(np.eye(3) if R is None else R)
    col = f' rgba="{rgba}"' if rgba else ""
    return (f'<geom name="{name}" type="{gtype}" size="{fmt(*size)}" pos="{fmt(*pos_m)}" quat="{fmt(*q)}" '
            f'material="{material}"{col} {VIS_GEOM}/>')
