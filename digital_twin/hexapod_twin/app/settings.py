"""User settings of TwinForge (``user_data_dir()/settings.json``).

::

    from hexapod_twin.app.settings import Settings
    s = Settings.load()            # never raises: corrupt/missing file -> defaults
    s.quality = "ultra"
    s.save()                       # atomic write; never raises (returns False on failure)

Contract with the simulator (sim-hud): ``run_simulator`` reads every field with
``getattr(settings, name, default)``. Fields not declared here but set at runtime
(e.g. a new HUD toggle) are kept and saved too, as long as they are plain JSON
values and their name does not start with ``_``.

Runtime-only attributes (never written to JSON):

* ``settings.audio``   - the one :class:`hexapod_twin.audio.AudioEngine` created by
  ``app/main.py`` (or ``None``). The simulator should use it instead of creating its
  own engine: ``audio = getattr(settings, "audio", None)``.
* ``settings.gamepad`` - the shared :class:`hexapod_twin.input.GamepadManager`
  (also passed explicitly to ``run_simulator``).
* ``settings.path``    - where the settings were loaded from / will be saved to.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger("hexapod_twin.app.settings")

QUALITIES = ("ultra", "high", "performance", "classic")
QUALITY_LABELS = {"ultra": "Ultra", "high": "High", "performance": "Performance", "classic": "Classic (OpenGL)"}
MODES = ("manual", "auto")
MODE_LABELS = {"manual": "Manual", "auto": "Autonomous"}
ENCLOSURES = ("enclosed", "vented", "fan")
ENCLOSURE_LABELS = {"enclosed": "Closed shell (as built)", "vented": "Vented shell", "fan": "Vents + 30 mm fan"}

# names that live on the object at runtime but are never persisted
RUNTIME_ATTRS = frozenset({"audio", "gamepad", "path", "screen", "clock"})
SCHEMA_VERSION = 1


@dataclass
class Settings:
    # --- graphics ---
    quality: str = "high"                 # ultra | high | performance | classic
    render_scale: float = 1.0             # extra multiplier on the preset's render scale (0.5..1)
    fullscreen: bool = False
    ink_outlines: bool = False            # anime ink outlines (render-engine post effect)
    fov: float = 45.0                     # vertical field of view, degrees
    # --- HUD / overlays ---
    show_hud: bool = True
    show_ir_overlay: bool = True
    show_minimap: bool = True
    show_controller_overlay: bool = True
    # --- controls ---
    invert_camera_y: bool = False
    stick_deadzone: float = 0.12
    stick_expo: float = 0.25
    rumble: bool = True
    # --- sound (SPEC_V2 9.3) ---
    sound: bool = True
    master_volume: float = 0.8
    sfx_volume: float = 1.0
    ambient_volume: float = 0.6
    # --- simulation ---
    enclosure: str = "enclosed"           # buck converter enclosure for the thermal model
    last_world: str = "lab"
    last_mode: str = "auto"
    project: str = "hexapod_h1"           # Robot Library selection (app/projects.py)
    # --- window ---
    window_w: int = 0                     # 0 = automatic (about 80 % of the desktop)
    window_h: int = 0

    # runtime only (excluded from JSON, see RUNTIME_ATTRS)
    audio: Any = field(default=None, repr=False, compare=False)
    gamepad: Any = field(default=None, repr=False, compare=False)
    path: Optional[Path] = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------------ validation
    def sanitize(self) -> "Settings":
        """Clamp ranges and fix invalid enum values in place (never raises)."""
        def _f(name, lo, hi, default):
            v = getattr(self, name, default)
            try:
                v = float(v)
                if not math.isfinite(v):
                    raise ValueError
            except (TypeError, ValueError):
                v = default
            setattr(self, name, min(hi, max(lo, v)))

        def _b(name, default):
            v = getattr(self, name, default)
            if isinstance(v, str):
                v = v.strip().lower() in ("1", "true", "yes", "on")
            setattr(self, name, bool(v))

        def _e(name, allowed, default):
            v = str(getattr(self, name, default) or "").strip().lower()
            setattr(self, name, v if v in allowed else default)

        _e("quality", QUALITIES, "high")
        _e("last_mode", MODES, "auto")
        _e("enclosure", ENCLOSURES, "enclosed")
        _f("render_scale", 0.5, 1.0, 1.0)
        _f("fov", 30.0, 90.0, 45.0)
        _f("stick_deadzone", 0.0, 0.5, 0.12)
        _f("stick_expo", 0.0, 1.0, 0.25)
        for n, d in (("master_volume", 0.8), ("sfx_volume", 1.0), ("ambient_volume", 0.6)):
            _f(n, 0.0, 1.0, d)
        for n, d in (("fullscreen", False), ("ink_outlines", False), ("show_hud", True),
                     ("show_ir_overlay", True), ("show_minimap", True), ("show_controller_overlay", True),
                     ("invert_camera_y", False), ("rumble", True), ("sound", True)):
            _b(n, d)
        if not isinstance(self.last_world, str) or not self.last_world:
            self.last_world = "lab"
        if not isinstance(getattr(self, "project", None), str) or not self.project:
            self.project = "hexapod_h1"
        for n in ("window_w", "window_h"):
            try:
                setattr(self, n, max(0, min(16384, int(getattr(self, n) or 0))))
            except (TypeError, ValueError):
                setattr(self, n, 0)
        return self

    # ------------------------------------------------------------------ dict / json
    def to_dict(self) -> Dict[str, Any]:
        """Persistent fields plus extra runtime-added JSON-safe attributes."""
        out: Dict[str, Any] = {"version": SCHEMA_VERSION}
        for f in fields(self):
            if f.name in RUNTIME_ATTRS:
                continue
            out[f.name] = getattr(self, f.name)
        declared = {f.name for f in fields(self)}
        for k, v in vars(self).items():
            if k in declared or k in RUNTIME_ATTRS or k.startswith("_"):
                continue
            if _json_safe(v):
                out[k] = v
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Settings":
        s = cls()
        if not isinstance(d, dict):
            return s
        declared = {f.name for f in fields(cls)}
        for k, v in d.items():
            if k == "version" or k in RUNTIME_ATTRS or not isinstance(k, str) or k.startswith("_"):
                continue
            if k in declared or _json_safe(v):
                setattr(s, k, v)            # unknown keys are kept (forward compatible)
        return s.sanitize()

    # ------------------------------------------------------------------ file I/O
    @staticmethod
    def default_path() -> Path:
        from .. import paths
        return paths.user_data_dir() / "settings.json"

    @classmethod
    def load(cls, path: Optional[os.PathLike] = None) -> "Settings":
        """Load settings; a missing file gives defaults, a corrupt one is backed up and replaced
        by defaults. Never raises."""
        p = Path(path) if path else None
        try:
            p = p or cls.default_path()
        except Exception as e:      # pragma: no cover - paths import failure
            log.warning("settings path unavailable: %s", e)
            s = cls()
            return s
        s = cls()
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("settings.json is not a JSON object")
                s = cls.from_dict(data)
            except Exception as e:
                bad = p.with_name(f"settings.corrupt-{time.strftime('%Y%m%d-%H%M%S')}.json")
                try:
                    os.replace(p, bad)
                    log.warning("settings file was corrupt (%s); moved to %s, using defaults", e, bad)
                except OSError:
                    log.warning("settings file was corrupt (%s); using defaults", e)
                s = cls()
        s.path = p
        return s.sanitize()

    def save(self, path: Optional[os.PathLike] = None) -> bool:
        """Atomic write (temp file + replace). Returns False on failure, never raises."""
        try:
            p = Path(path) if path else (self.path or self.default_path())
            self.sanitize()
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=False), encoding="utf-8")
            os.replace(tmp, p)
            self.path = p
            return True
        except Exception as e:
            log.warning("could not save settings: %s", e)
            return False

    # convenience used by the menu
    def get(self, name: str, default: Any = None) -> Any:
        return getattr(self, name, default)


def _json_safe(v: Any) -> bool:
    if v is None or isinstance(v, (bool, int, str)):
        return True
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, (list, tuple)):
        return len(v) < 64 and all(_json_safe(x) for x in v)
    if isinstance(v, dict):
        return len(v) < 64 and all(isinstance(k, str) and _json_safe(x) for k, x in v.items())
    return False
