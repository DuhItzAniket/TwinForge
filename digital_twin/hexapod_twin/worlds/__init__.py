"""Sandbox worlds for TwinForge (simulated test environments).

Registry with auto-discovery: every module ``hexapod_twin/worlds/w_<id>.py`` that defines
``INFO`` (a :class:`WorldInfo`) and ``build(cfg, seed=0) -> WorldSpec`` is registered under
``INFO.id``. A module that fails to import is skipped (and reported by :func:`errors`), so a
broken world never takes the app down.

::

    from hexapod_twin import worlds
    for w in worlds.list_worlds():          # sorted by .order
        print(w.id, w.title)
    spec = worlds.build("meadow", cfg)      # WorldSpec (memoised per process)
    worlds.get("meadow").INFO

Any registered id is a valid ``scenario`` for ``model_builder.build_model`` / ``HexapodSim``.
The legacy scenarios ``flat``, ``arena`` and ``terrain`` are not worlds (they stay bit-identical).
See ``AUTHORING.md`` in this folder for how to write a world.
"""
from __future__ import annotations

import importlib
import pkgutil
import threading
import traceback
from typing import Dict, List, Optional

from .base import AMBIENTS, SURFACES, WorldInfo, WorldSpec

__all__ = ["WorldInfo", "WorldSpec", "SURFACES", "AMBIENTS", "list_worlds", "ids", "get", "is_world",
           "build", "errors", "refresh"]

_modules: Optional[Dict[str, object]] = None
_errors: Dict[str, str] = {}
_memo: Dict[tuple, WorldSpec] = {}
_lock = threading.RLock()


def _discover() -> Dict[str, object]:
    global _modules
    with _lock:
        if _modules is not None:
            return _modules
        mods: Dict[str, object] = {}
        for mi in pkgutil.iter_modules(__path__):
            if not mi.name.startswith("w_"):
                continue
            try:
                mod = importlib.import_module(f"{__name__}.{mi.name}")
                info = getattr(mod, "INFO")
                if not isinstance(info, WorldInfo) or not callable(getattr(mod, "build", None)):
                    raise TypeError(f"{mi.name}: needs INFO: WorldInfo and build(cfg, seed=0)")
                if info.id in mods:
                    raise ValueError(f"duplicate world id {info.id!r} in {mi.name}")
                mods[info.id] = mod
            except Exception:
                _errors[mi.name] = traceback.format_exc()
        _modules = mods
        return mods


def refresh() -> None:
    """Forget discovered modules and memoised specs (e.g. after adding a world file)."""
    global _modules
    with _lock:
        _modules = None
        _errors.clear()
        _memo.clear()


def errors() -> Dict[str, str]:
    """{module name: traceback} for world modules that failed to load."""
    _discover()
    return dict(_errors)


def list_worlds() -> List[WorldInfo]:
    """All registered worlds, sorted by (order, id)."""
    return sorted((m.INFO for m in _discover().values()), key=lambda i: (i.order, i.id))


def ids() -> List[str]:
    return [w.id for w in list_worlds()]


def is_world(world_id: str) -> bool:
    return world_id in _discover()


def get(world_id: str):
    """The world module (``.INFO``, ``.build``)."""
    mods = _discover()
    if world_id not in mods:
        raise ValueError(f"unknown world {world_id!r}; registered: {sorted(mods)}")
    return mods[world_id]


def _cfg_key(cfg) -> tuple:
    if cfg is None:
        return ()
    s = cfg.sim
    return (float(s.floor_friction), tuple(float(x) for x in s.contact_solref),
            tuple(float(x) for x in s.contact_solimp))


def build(world_id: str, cfg=None, seed: int = 0) -> WorldSpec:
    """Build (or fetch the memoised) WorldSpec. ``cfg`` defaults to the real robot config.

    Generated files are cached on disk (``cache.WorldCache``); the in-process memo makes the
    second call (model_builder + make_info + HexapodSim) free."""
    if cfg is None:
        from ..config import RobotConfig
        cfg = RobotConfig.default()
    key = (world_id, int(seed), _cfg_key(cfg))
    with _lock:
        spec = _memo.get(key)
        if spec is None:
            spec = get(world_id).build(cfg, seed=seed)
            if spec.id != world_id:
                raise ValueError(f"world module {world_id!r} returned spec.id={spec.id!r}")
            _memo[key] = spec
        return spec
