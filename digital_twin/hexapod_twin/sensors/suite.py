"""SensorSuite: instantiates the configured sensors, updates them every control tick,
renders the vision sensors on demand, and keeps a flat scalar log.

Integration (both hooks are a few lines in the core files):

* ``model_builder``: :func:`sensor_mjcf` collects every sensor's MJCF fragments
  (sites/cameras under the torso, ``<sensor>`` entries, ``<option>`` attributes)
  and the optional payload masses (``cfg.hardware["apply_sensor_mass"]``).
* ``HexapodSim.reset``: ``self.sensors = SensorSuite(self, cfg.sensors) if cfg.sensors else None``;
  ``HexapodSim.step`` calls ``self.sensors.update(self.t)`` at the end of each tick.

Everything is SIMULATED and observational: no reading feeds the firmware loop.
"""
from __future__ import annotations

import csv
import logging
import math
import time
import weakref
from array import array
from collections import deque
from typing import Dict, List, Optional

import numpy as np

from . import registry
from .base import MjcfContext, Reading, Sensor, fmt, sanitize

log = logging.getLogger("hexapod_twin.sensors")


def _enabled_specs(specs) -> List[dict]:
    out = []
    for i, s in enumerate(specs or []):
        if not isinstance(s, dict):
            continue
        if not s.get("enabled", True):
            continue
        s = dict(s)
        s.setdefault("name", f"{s.get('type', 'sensor')}_{i}")
        out.append(s)
    return out


def instantiate(specs, cfg=None, warnings: Optional[list] = None) -> List[Sensor]:
    """Create Sensor objects for the enabled specs; unknown types / bad params -> warning, skipped."""
    warnings = warnings if warnings is not None else []
    out: List[Sensor] = []
    names = set()
    for s in _enabled_specs(specs):
        t = s.get("type", "")
        cls = registry.get_type(t)
        if cls is None:
            msg = f"sensor {s.get('name')!r}: unknown type {t!r}, skipped"
            warnings.append(msg)
            log.warning(msg)
            continue
        name = str(s["name"])
        if sanitize(name) in names:
            k = 2
            while sanitize(f"{name}_{k}") in names:
                k += 1
            warnings.append(f"duplicate sensor name {name!r} renamed to {name}_{k}")
            name = f"{name}_{k}"
        try:
            sen = cls(name, dict(s.get("params") or {}), dict(s.get("mount") or {}), cfg)
        except Exception as e:  # a broken plugin must never crash the twin
            msg = f"sensor {name!r} ({t}) failed to initialise: {type(e).__name__}: {e}; skipped"
            warnings.append(msg)
            log.warning(msg)
            continue
        names.add(sanitize(name))
        out.append(sen)
    return out


def _shell_ctx(cfg, scenario, world) -> MjcfContext:
    ctx = MjcfContext(cfg=cfg, scenario=scenario, world=world)
    try:
        from ..kinematics import leg_layout
        from ..model_builder import _polygon
        poly = _polygon(leg_layout(cfg), 14.0)
        hx = float(max(abs(poly[:, 0]).max(), 1.0))
        hy = float(max(abs(poly[:, 1]).max(), 1.0))
        ctx.torso_half_extent_mm = (hx, hy, cfg.body_thickness_mm / 2.0)
        ctx.shell_top_mm = cfg.body_thickness_mm * 0.30 + 14.0
    except Exception:
        pass
    return ctx


_BUILTIN_MJCF_ONLY = False


class builtin_mjcf_only:
    """Context manager: while active, :func:`sensor_mjcf` skips the MJCF of plugin sensors.
    ``model_builder.build_model`` uses it to retry once when a plugin's fragment (e.g. an
    unknown material or a duplicate name) makes the model fail to compile; the plugin sensor
    still runs, from the torso pose instead of its own site."""

    def __enter__(self):
        global _BUILTIN_MJCF_ONLY
        self._old, _BUILTIN_MJCF_ONLY = _BUILTIN_MJCF_ONLY, True
        return self

    def __exit__(self, *exc):
        global _BUILTIN_MJCF_ONLY
        _BUILTIN_MJCF_ONLY = self._old
        return False


_TORSO_TAGS = {"site", "camera", "geom", "light", "frame"}
_OPTION_KEYS = {"magnetic"}       # density/viscosity/wind/gravity... would change the dynamics


def check_fragment(frag: dict) -> List[str]:
    """Problems with one sensor's MJCF fragment (empty list = OK).

    Guards the "sensors never change the dynamics" rule and keeps a broken plugin from
    making the whole model fail to compile: the fragments must be well-formed XML, the torso
    part may only hold sites/cameras/lights and massless, non-colliding geoms, and the only
    ``<option>`` attribute a sensor may set is ``magnetic`` (three numbers)."""
    import xml.etree.ElementTree as ET
    probs: List[str] = []
    for key in ("torso_xml", "sensor_xml"):
        s = frag.get(key) or ""
        if not s:
            continue
        if not isinstance(s, str):
            probs.append(f"{key} is not a string")
            continue
        try:
            root = ET.fromstring(f"<r>{s}</r>")
        except ET.ParseError as e:
            probs.append(f"{key} is not well-formed XML ({e})")
            continue
        if key == "torso_xml":
            for el in root:
                if el.tag not in _TORSO_TAGS:
                    probs.append(f"torso_xml may not contain <{el.tag}> (only {sorted(_TORSO_TAGS)})")
                elif el.tag == "geom":
                    a = el.attrib
                    if a.get("contype") != "0" or a.get("conaffinity") != "0" or \
                            (a.get("mass") != "0" and a.get("density") != "0"):
                        probs.append(f"geom {a.get('name', '?')!r} must be visual-only "
                                     f'(contype="0" conaffinity="0" mass="0"; see base.housing_geom)')
    for k, v in (frag.get("option_attrs") or {}).items():
        if k not in _OPTION_KEYS:
            probs.append(f"option {k!r} is not allowed (it could change the dynamics)")
            continue
        try:
            vals = [float(x) for x in str(v).split()]
            if len(vals) != 3:
                raise ValueError
        except ValueError:
            probs.append(f"option {k}={v!r} must be three numbers")
    return probs


def sensor_mjcf(cfg, scenario: str = "arena", world=None) -> dict:
    """MJCF fragments for all enabled sensors in ``cfg.sensors``.

    Returns {"torso_xml": str, "sensor_xml": str, "option_attrs": dict, "payload_kg": float, "warnings": list}.
    ``torso_xml`` also carries the opt-in payload bodies (each sensor's mass welded to the
    torso at its mount) when ``cfg.hardware["apply_sensor_mass"]`` is true; otherwise no
    mass is added and the dynamics are unchanged.
    """
    out = {"torso_xml": "", "sensor_xml": "", "option_attrs": {}, "payload_kg": 0.0, "warnings": []}
    specs = getattr(cfg, "sensors", None) or []
    if not specs:
        return out
    sensors = instantiate(specs, cfg, out["warnings"])
    ctx = _shell_ctx(cfg, scenario, world)
    torso, sens, bodies = [], [], []
    for s in sensors:
        if _BUILTIN_MJCF_ONLY and not registry.SOURCES.get(s.TYPE, "").startswith("builtin:"):
            out["warnings"].append(f"sensor {s.name!r}: plugin MJCF dropped (the model did not compile with it)")
            continue
        try:
            frag = s.mjcf(ctx) or {}
        except Exception as e:
            out["warnings"].append(f"sensor {s.name!r}: mjcf() failed: {type(e).__name__}: {e}")
            continue
        if not isinstance(frag, dict):
            out["warnings"].append(f"sensor {s.name!r}: mjcf() returned {type(frag).__name__}, not a dict; ignored")
            continue
        probs = check_fragment(frag)
        if probs:
            out["warnings"].append(f"sensor {s.name!r}: MJCF fragment ignored: {'; '.join(probs)}")
            continue
        if frag.get("torso_xml"):
            torso.append(frag["torso_xml"])
        if frag.get("sensor_xml"):
            sens.append(frag["sensor_xml"])
        for k, v in (frag.get("option_attrs") or {}).items():
            if k in ("timestep", "integrator", "cone", "gravity"):
                out["warnings"].append(f"sensor {s.name!r} may not set option {k!r}")
                continue
            if k in out["option_attrs"] and out["option_attrs"][k] != str(v):
                out["warnings"].append(f"option {k!r} already set by another sensor; {s.name!r} ignored")
                continue
            out["option_attrs"][k] = str(v)
    hw = getattr(cfg, "hardware", None) or {}
    if hw.get("apply_sensor_mass"):
        for s in sensors:
            m = s.mass_g() / 1000.0
            if m <= 0:
                continue
            # a point-like payload (10 mm cube inertia) welded to the torso at the mount
            I = m * (0.01 ** 2) / 6.0
            out["payload_kg"] += m
            bodies.append(f'<body name="sxm_{sanitize(s.name)}" pos="{fmt(*s.mount_pos_m())}">'
                          f'<inertial pos="0 0 0" mass="{m:.6f}" diaginertia="{I:.3e} {I:.3e} {I:.3e}"/></body>')
    out["torso_xml"] = "\n    ".join(torso + bodies)
    out["sensor_xml"] = "\n    ".join(sens)
    for w in out["warnings"]:
        log.warning(w)
    try:                       # surfaced later in SensorSuite.warnings (not a config field; never saved)
        cfg._sensor_mjcf_warnings = list(out["warnings"])
    except Exception:
        pass
    return out


class SensorSuite:
    """All configured sensors of one HexapodSim.

    ``sensors``: list of Sensor; ``latest``: name -> last Reading;
    ``timing_ms``: name -> mean update cost (ms); ``warnings``: build-time notes.
    """

    LOG_HZ = 10.0
    LOG_MAXLEN = 36000          # 1 h at 10 Hz (~30 MB worst case)

    def __init__(self, sim, specs: list, log_hz: Optional[float] = None):
        self._sim = weakref.ref(sim)
        self.warnings: List[str] = []
        self.sensors: List[Sensor] = instantiate(specs, sim.cfg, self.warnings)
        for w in getattr(sim.cfg, "_sensor_mjcf_warnings", None) or []:
            if w not in self.warnings:
                self.warnings.append(w)
        self.latest: Dict[str, Reading] = {}
        self.shared: Dict[str, object] = {}     # per-sim state shared by sensors (e.g. "thermal")
        self.errors: Dict[str, str] = {}
        self._err_count: Dict[str, int] = {}
        self.disabled: set = set()
        self._t_cost = {s.name: 0.0 for s in self.sensors}
        self._n_cost = {s.name: 0 for s in self.sensors}
        self.update_ms_last = 0.0
        self.logging = True
        self.log_hz = float(log_hz or self.LOG_HZ)
        self._next_log_t = None
        self._cols: Dict[str, int] = {"t": 0}
        self._rows: deque = deque(maxlen=self.LOG_MAXLEN)
        self._rr = 0
        for s in self.sensors:
            try:
                s.attach(sim)
            except Exception as e:
                self._fail(s, f"attach failed: {type(e).__name__}: {e}", fatal=True)
        for s in self.sensors:
            for w in s.warnings:
                self.warnings.append(f"{s.name}: {w}")

    # ------------------------------------------------------------------
    @property
    def sim(self):
        return self._sim()

    def __deepcopy__(self, memo):
        # HexapodSim.snapshot() deep-copies its __dict__; sensors may own renderers and are
        # observational, so a snapshot shares the live suite instead of cloning it.
        return self

    def __iter__(self):
        return iter(self.sensors)

    def __len__(self):
        return len(self.sensors)

    def get(self, name: str) -> Optional[Sensor]:
        for s in self.sensors:
            if s.name == name:
                return s
        return None

    def by_type(self, type_name: str) -> List[Sensor]:
        return [s for s in self.sensors if s.TYPE == type_name]

    def _fail(self, s: Sensor, msg: str, fatal: bool = False) -> None:
        """Record a sensor error; a sensor that fails 25 times (or fatally) is disabled."""
        self.errors[s.name] = msg
        n = self._err_count.get(s.name, 0) + 1
        self._err_count[s.name] = n
        if n == 1:
            log.warning("sensor %s: %s", s.name, msg)
        if fatal or n >= 25:
            self.disabled.add(s.name)

    # ------------------------------------------------------------------
    def update(self, t: float) -> None:
        """Called by HexapodSim.step at the end of every control tick."""
        sim = self._sim()
        if sim is None:
            return
        pc = time.perf_counter
        t_all = t0 = pc()
        latest, cost, ncost, disabled = self.latest, self._t_cost, self._n_cost, self.disabled
        for s in self.sensors:
            if disabled and s.name in disabled:
                continue
            try:
                r = s.update(sim, t)
                if r is not None:
                    if not isinstance(r, Reading):     # a plugin returned the wrong thing
                        raise TypeError(f"update() returned {type(r).__name__}, expected Reading or None")
                    latest[s.name] = r
            except Exception as e:
                self._fail(s, f"update: {type(e).__name__}: {e}")
            t1 = pc()
            cost[s.name] += t1 - t0
            ncost[s.name] += 1
            t0 = t1
        if self.logging:
            if self._next_log_t is None or t + 1e-9 >= self._next_log_t:
                self._next_log_t = (t if self._next_log_t is None else self._next_log_t) + 1.0 / self.log_hz
                if self._next_log_t <= t:
                    self._next_log_t = t + 1.0 / self.log_hz
                self._append_row(t)
        self.update_ms_last = (pc() - t_all) * 1000.0

    def render_vision(self, vision_ctx, max_sensors: Optional[int] = None) -> int:
        """Render the vision sensors whose frame is due (the app calls this at ~10 Hz).
        Returns the number rendered. Round-robin when ``max_sensors`` limits the work."""
        sim = self._sim()
        if sim is None:
            return 0
        vis = [s for s in self.sensors if s.name not in self.disabled and getattr(s, "VISION", False)]
        if not vis:
            return 0
        n = len(vis)
        order = [vis[(self._rr + k) % n] for k in range(n)]
        done = 0
        for s in order:
            if max_sensors is not None and done >= max_sensors:
                break
            try:
                if not s.wants_render():
                    continue
                r = s.render(sim, vision_ctx)
                if r is not None:
                    if not isinstance(r, Reading):
                        raise TypeError(f"render() returned {type(r).__name__}, expected Reading or None")
                    self.latest[s.name] = r
                done += 1
            except Exception as e:
                self._fail(s, f"render: {type(e).__name__}: {e}")
        self._rr = (self._rr + max(1, done)) % n
        return done

    def close(self) -> None:
        for s in self.sensors:
            try:
                s.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ logging
    def log_row(self) -> Dict[str, float]:
        """Flat scalar snapshot of all latest readings: {"t", "<name>.<key>": value, "<name>.valid"}."""
        sim = self._sim()
        row: Dict[str, float] = {"t": float(sim.t) if sim is not None else float("nan")}
        for name, r in self.latest.items():
            for k, v in r.scalars().items():
                row[f"{name}.{k}"] = v
            row[f"{name}.valid"] = 1.0 if r.valid else 0.0
        return row

    def _append_row(self, t: float) -> None:
        row = self.log_row()
        row["t"] = float(t)
        cols = self._cols
        for k in row:
            if k not in cols:
                cols[k] = len(cols)
        a = array("d", [math.nan]) * len(cols)
        for k, v in row.items():
            a[cols[k]] = v
        self._rows.append(a)

    def clear_log(self) -> None:
        self._rows.clear()

    def log_columns(self) -> List[str]:
        return sorted(self._cols, key=self._cols.get)

    def log_array(self) -> np.ndarray:
        """(rows, cols) float array of the scalar log (NaN = not yet available)."""
        nc = len(self._cols)
        out = np.full((len(self._rows), nc), np.nan)
        for i, a in enumerate(self._rows):
            out[i, :len(a)] = a
        return out

    def to_csv(self, path) -> int:
        """Write the scalar log as CSV (header = log_columns()). Returns the number of rows."""
        cols = self.log_columns()
        nc = len(cols)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            fh.write("# SIMULATED Mk2 sensor suite (virtual prototype, typical-datasheet noise models; not measured)\r\n")
            w = csv.writer(fh)
            w.writerow(cols)
            for a in self._rows:
                vals = list(a) + [math.nan] * (nc - len(a))
                w.writerow(["" if math.isnan(v) else f"{v:.7g}" for v in vals])
        return len(self._rows)

    # ------------------------------------------------------------------ budgets / info
    def info(self) -> List[dict]:
        return [s.info() for s in self.sensors]

    def total_mass_g(self) -> float:
        return float(sum(s.mass_g() for s in self.sensors))

    def total_current_ma(self) -> float:
        return float(sum(s.current_ma() for s in self.sensors))

    @property
    def timing_ms(self) -> Dict[str, float]:
        return {k: (1000.0 * self._t_cost[k] / self._n_cost[k]) if self._n_cost.get(k) else 0.0
                for k in self._t_cost}

    def reset_timing(self) -> None:
        for k in self._t_cost:
            self._t_cost[k] = 0.0
            self._n_cost[k] = 0

    def __repr__(self) -> str:
        return f"<SensorSuite {len(self.sensors)} sensors: {[s.name for s in self.sensors]}>"


def validate_sensor_specs(cfg) -> List[tuple]:
    """Static checks of ``cfg.sensors`` / ``cfg.hardware`` -> [(level, field, message)].
    (Electrical/bus checks such as I2C conflicts live in hexapod_twin.hardware.validate.)"""
    out: List[tuple] = []
    seen = set()
    for i, s in enumerate(getattr(cfg, "sensors", None) or []):
        f = f"sensors[{i}]"
        if not isinstance(s, dict):
            out.append(("error", f, "expected an object"))
            continue
        t = s.get("type", "")
        nm = s.get("name") or t
        cls = registry.get_type(t)
        if cls is None:
            out.append(("warning", f, f"unknown sensor type {t!r} (not built in, no plugin found); it will be skipped"))
            continue
        if sanitize(nm) in seen:
            out.append(("warning", f, f"duplicate sensor name {nm!r}; it will be renamed"))
        seen.add(sanitize(nm))
        for k in (s.get("mount") or {}):
            if k not in ("x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg"):
                out.append(("warning", f"{f}.mount", f"unknown mount key {k!r}"))
        try:
            sen = cls(nm, dict(s.get("params") or {}), dict(s.get("mount") or {}), cfg)
            for w in sen.warnings:
                out.append(("warning", f"{f}.params", f"{nm}: {w}"))
        except Exception as e:
            out.append(("error", f, f"{nm}: cannot be created ({type(e).__name__}: {e})"))
    hw = getattr(cfg, "hardware", None) or {}
    if "apply_sensor_mass" in hw and not isinstance(hw["apply_sensor_mass"], bool):
        out.append(("warning", "hardware.apply_sensor_mass", "should be true or false"))
    if (getattr(cfg, "sensors", None) or []) and not hw.get("apply_sensor_mass"):
        out.append(("info", "hardware.apply_sensor_mass",
                    "sensor masses are NOT added to the torso (dynamics unchanged); set true to include them"))
    return out
