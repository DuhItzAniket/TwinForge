"""Sensor type registry with auto-discovery.

Sources, in order (a later definition of the same TYPE replaces an earlier one,
with a note in :data:`DISCOVERY_LOG`):

1. built-in modules ``hexapod_twin/sensors/s_*.py``;
2. ``digital_twin/plugins/sensors/*.py`` (shipped examples, e.g. the MQ-135 gas sensor);
3. ``paths.user_data_dir()/plugins/sensors/*.py`` (the user's own drop-in plugins);
4. any directory listed in the ``HEXAPOD_TWIN_SENSOR_PLUGINS`` environment variable
   (``os.pathsep``-separated), and any ``extra_dirs`` passed to :func:`discover`.

Each module may define any number of :class:`~hexapod_twin.sensors.base.Sensor`
subclasses with a unique ``TYPE``. An import error in a plugin is logged in
:data:`DISCOVERY_ERRORS` and never breaks the app.
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import pkgutil
import sys
import traceback
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Type

from .base import Sensor

log = logging.getLogger("hexapod_twin.sensors")

SENSOR_TYPES: Dict[str, Type[Sensor]] = {}
SOURCES: Dict[str, str] = {}            # type -> "builtin:<module>" | "plugin:<path>"
DISCOVERY_ERRORS: List[str] = []
DISCOVERY_LOG: List[str] = []
_done = False


def register(cls: Type[Sensor], source: str = "manual") -> Type[Sensor]:
    """Register a Sensor subclass (also usable as a class decorator)."""
    if not (isinstance(cls, type) and issubclass(cls, Sensor)):
        raise TypeError(f"{cls!r} is not a Sensor subclass")
    t = getattr(cls, "TYPE", "") or ""
    if not t or t == "base":
        raise ValueError(f"{cls.__name__} has no TYPE")
    if t in SENSOR_TYPES and SENSOR_TYPES[t] is not cls:
        DISCOVERY_LOG.append(f"type {t!r} from {source} replaces {SOURCES.get(t)}")
    SENSOR_TYPES[t] = cls
    SOURCES[t] = source
    return cls


def _classes_in(mod) -> List[Type[Sensor]]:
    out = []
    for v in vars(mod).values():
        if (isinstance(v, type) and issubclass(v, Sensor) and v is not Sensor
                and v.__module__ == mod.__name__ and getattr(v, "TYPE", "base") not in ("", "base")
                and not v.__dict__.get("ABSTRACT", False)):
            out.append(v)
    return out


def _builtin_modules() -> List[str]:
    pkg_dir = Path(__file__).resolve().parent
    names = sorted(m.name for m in pkgutil.iter_modules([str(pkg_dir)]) if m.name.startswith("s_"))
    return names


def plugin_dirs(extra_dirs: Optional[Iterable] = None) -> List[Path]:
    dirs: List[Path] = []
    try:
        from .. import paths
        dirs.append(paths.resource_dir() / "plugins" / "sensors")
        dirs.append(paths.user_data_dir() / "plugins" / "sensors")
    except Exception:  # pragma: no cover
        pass
    env = os.environ.get("HEXAPOD_TWIN_SENSOR_PLUGINS", "")
    dirs += [Path(p) for p in env.split(os.pathsep) if p.strip()]
    dirs += [Path(p) for p in (extra_dirs or [])]
    seen, out = set(), []
    for d in dirs:
        k = str(d.resolve()) if d.exists() else str(d)
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out


def load_plugin_file(path) -> List[Type[Sensor]]:
    """Import one plugin file and register its Sensor classes. Errors are logged, not raised."""
    path = Path(path)
    modname = f"hexapod_twin_sensor_plugin_{path.stem}_{abs(hash(str(path.resolve()))) % 10**8}"
    try:
        spec = importlib.util.spec_from_file_location(modname, str(path))
        if spec is None or spec.loader is None:
            raise ImportError("cannot create an import spec")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
        classes = _classes_in(mod)
        for c in classes:
            register(c, f"plugin:{path}")
        DISCOVERY_LOG.append(f"plugin {path.name}: {[c.TYPE for c in classes]}")
        return classes
    except Exception as e:
        msg = f"sensor plugin {path} failed to load: {type(e).__name__}: {e}"
        DISCOVERY_ERRORS.append(msg + "\n" + traceback.format_exc(limit=3))
        log.warning(msg)
        sys.modules.pop(modname, None)
        return []


def discover(extra_dirs: Optional[Iterable] = None, reload: bool = False) -> Dict[str, Type[Sensor]]:
    """Populate :data:`SENSOR_TYPES` (idempotent unless ``reload`` or ``extra_dirs``)."""
    global _done
    if _done and not reload and not extra_dirs:
        return SENSOR_TYPES
    if reload:
        SENSOR_TYPES.clear()
        SOURCES.clear()
        DISCOVERY_ERRORS.clear()
    if not _done or reload:
        for name in _builtin_modules():
            full = f"{__package__}.{name}"
            try:
                mod = importlib.import_module(full)
                if reload:
                    mod = importlib.reload(mod)
                for c in _classes_in(mod):
                    register(c, f"builtin:{name}")
            except Exception as e:
                msg = f"built-in sensor module {name} failed to import: {type(e).__name__}: {e}"
                DISCOVERY_ERRORS.append(msg + "\n" + traceback.format_exc(limit=3))
                log.warning(msg)
        dirs = plugin_dirs(extra_dirs)
    else:
        dirs = [Path(p) for p in extra_dirs]
    for d in dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.py")):
            if f.name.startswith("_"):
                continue
            load_plugin_file(f)
    _done = True
    return SENSOR_TYPES


def get_type(type_name: str) -> Optional[Type[Sensor]]:
    discover()
    return SENSOR_TYPES.get(type_name)


def catalogue() -> List[dict]:
    """class_info() of every registered type, sorted by category then label."""
    discover()
    order = {c: i for i, c in enumerate(("proximity", "navigation", "environment", "vision",
                                          "contact", "power", "comms", "custom"))}
    infos = [dict(c.class_info(), source=SOURCES.get(t, "")) for t, c in SENSOR_TYPES.items()]
    return sorted(infos, key=lambda d: (order.get(d["category"], 99), d["label"]))


def create(spec: dict, cfg=None) -> Sensor:
    """Instantiate a sensor from a config spec {"type","name","params","mount"}. Raises KeyError for unknown types."""
    cls = get_type(spec.get("type", ""))
    if cls is None:
        raise KeyError(f"unknown sensor type {spec.get('type')!r}")
    return cls(spec.get("name") or cls.TYPE, dict(spec.get("params") or {}), dict(spec.get("mount") or {}), cfg)
