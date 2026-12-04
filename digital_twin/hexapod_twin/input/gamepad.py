"""Gamepad abstraction for TwinForge (simulation front-end).

One object, :class:`GamepadManager`, hides three backends behind a single
normalised :class:`PadState`:

``sdl-gamecontroller``
    pygame-ce / SDL2 GameController API. SDL's built-in controller database
    maps the pad to the standard Xbox layout. The RedGear dongle in
    **X-input mode** ("Xbox 360 Controller for Windows", VID_045E PID_028E)
    lands here, and so do most known D-input pads.
``sdl-joystick``
    Raw SDL joystick for pads that SDL's database does not know (typical
    generic **D-input** / DirectInput HID mode). A generic layout is guessed
    from the axis/button counts and resting axis values, and the user can
    override it with the learn-mapping wizard (:class:`LearnWizard`). Saved
    overrides live in ``paths.user_data_dir()/gamepad_map.json``.
``xinput``
    Direct ``xinput1_4`` via ctypes (:mod:`hexapod_twin.input.xinput`). Used
    when pygame is not available, or SDL sees no pad while XInput does.

Init order (important)
----------------------
SDL reads its joystick hints when the joystick subsystem starts, so they must
be in the environment **before** ``pygame.init()``. Importing
:mod:`hexapod_twin.input` calls :func:`configure_sdl_hints` for you, so in
the app entry point simply do::

    from hexapod_twin.input import GamepadManager   # sets SDL hints (env)
    import pygame
    pygame.init()                                   # SDL reads the hints here
    gm = GamepadManager(settings)                   # opens pads, hot-plug ready
    ...
    for ev in pygame.event.get():
        gm.process_event(ev)                        # hot-plug + quick taps
    pad = gm.poll()                                 # once per frame

If pygame was initialised before the hints were set, ``GamepadManager``
re-applies the background-events hint at runtime through ``SDL_SetHint``
(SDL watches that hint), so pads still work while the window is unfocused.

Conventions of :class:`PadState`: sticks -1..1 with the deadzone and response
curve applied, ``+lx`` = right, ``+ly`` = stick **up**; triggers 0..1;
``buttons`` holds the 15 standard names; ``pressed`` / ``released`` are the
edges since the previous :meth:`GamepadManager.poll`.

Everything here is importable without a display and makes no network calls.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from . import xinput as _xinput

log = logging.getLogger("hexapod_twin.input")

# ----------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------
BUTTONS: Tuple[str, ...] = ("A", "B", "X", "Y", "LB", "RB", "BACK", "START", "GUIDE", "LS", "RS",
                            "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT")
STICK_AXES: Tuple[str, ...] = ("lx", "ly", "rx", "ry")
TRIGGERS: Tuple[str, ...] = ("lt", "rt")
BACKENDS: Tuple[str, ...] = ("sdl-gamecontroller", "sdl-joystick", "xinput", "none")
DPAD_DIRS = {"DPAD_UP": (0, 1), "DPAD_DOWN": (0, -1), "DPAD_LEFT": (-1, 0), "DPAD_RIGHT": (1, 0)}

DEFAULT_DEADZONE = 0.12        # radial, settings.stick_deadzone
DEFAULT_EXPO = 0.25            # 0 = linear, 1 = cubic (settings.stick_expo)
DEFAULT_TRIGGER_DEADZONE = 0.06
OUTER_DEADZONE = 0.96          # cheap pads rarely reach a full 1.0

# SDL hints. Keys are SDL hint names; values are what we want (set with setdefault, so an
# explicit environment variable always wins).
SDL_HINTS: Dict[str, str] = {
    # deliver joystick/controller events while the window is NOT focused (presentations: someone
    # clicks on another window and the pad must keep driving the twin)
    "SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS": "1",
    # XInput for Xbox-protocol pads (RedGear in X-input mode) - SDL default, made explicit
    "SDL_XINPUT_ENABLED": "1",
    # RawInput driver for Xbox pads, correlated with XInput for separate triggers + rumble
    "SDL_JOYSTICK_RAWINPUT": "1",
    "SDL_JOYSTICK_RAWINPUT_CORRELATE_XINPUT": "1",
    # DirectInput for generic HID pads (RedGear D-input mode)
    "SDL_DIRECTINPUT_ENABLED": "1",
    "SDL_JOYSTICK_HIDAPI": "1",
    # Windows.Gaming.Input: off. With RawInput+XInput it adds nothing for these pads, only
    # delivers input to the foreground window and roughly doubles SDL init time here
    # (measured 0.50 s -> 0.24 s for pygame.init() on the development laptop).
    "SDL_JOYSTICK_WGI": "0",
    "PYGAME_HIDE_SUPPORT_PROMPT": "1",
}

# SDL GameController button ids (SDL_GameControllerButton) -> our names
_SDL_BUTTON_NAMES = {0: "A", 1: "B", 2: "X", 3: "Y", 4: "BACK", 5: "GUIDE", 6: "START", 7: "LS", 8: "RS",
                     9: "LB", 10: "RB", 11: "DPAD_UP", 12: "DPAD_DOWN", 13: "DPAD_LEFT", 14: "DPAD_RIGHT"}
_SDL_NAME_TO_BUTTON = {v: k for k, v in _SDL_BUTTON_NAMES.items()}

# rumble presets used by the simulator (low = big motor, high = small motor, ms)
RUMBLE_PRESETS: Dict[str, List[Tuple[float, float, int]]] = {
    "ir_detect": [(0.10, 0.35, 90)],                                  # short soft pulse
    "contact": [(1.00, 0.80, 280)],                                   # strong pulse
    "mode": [(0.45, 0.55, 90), (0.0, 0.0, 90), (0.45, 0.55, 90)],     # double pulse
    "arm": [(0.30, 0.15, 140)],
    "estop": [(1.00, 1.00, 420)],
    "test": [(0.0, 0.8, 250), (0.0, 0.0, 120), (0.9, 0.0, 300)],     # controller test screen
}


def configure_sdl_hints(background: bool = True) -> Dict[str, str]:
    """Put the SDL joystick hints in ``os.environ`` (setdefault). Call before ``pygame.init()``.

    Returns the effective values. Safe to call many times.
    """
    for k, v in SDL_HINTS.items():
        if k == "SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS" and not background:
            v = "0"
        os.environ.setdefault(k, v)
    return {k: os.environ.get(k, "") for k in SDL_HINTS}


_SDL_DLL: Any = None
_SDL_DLL_TRIED = False


def _sdl_dll():
    """ctypes handle on the SDL2.dll pygame-ce loaded (same module instance), or None.

    Loading the DLL by the full path pygame used returns the already-loaded module, so
    calls act on pygame's SDL state (virtual joysticks, hints, SDL_JoystickUpdate).
    """
    global _SDL_DLL, _SDL_DLL_TRIED
    if _SDL_DLL_TRIED:
        return _SDL_DLL
    _SDL_DLL_TRIED = True
    try:
        import ctypes
        import pygame
        base = os.path.dirname(pygame.__file__)
        for name in ("SDL2.dll", "libSDL2-2.0.so.0", "libSDL2.dylib"):
            p = os.path.join(base, name)
            if os.path.exists(p):
                _SDL_DLL = ctypes.CDLL(p)
                break
    except Exception:
        _SDL_DLL = None
    return _SDL_DLL


def set_runtime_hint(name: str, value: str) -> bool:
    """SDL_SetHint through ctypes (for hints SDL watches at runtime). Never raises."""
    dll = _sdl_dll()
    if dll is None:
        return False
    try:
        import ctypes
        dll.SDL_SetHint.restype = ctypes.c_int
        dll.SDL_SetHint.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        return bool(dll.SDL_SetHint(name.encode(), value.encode()))
    except Exception:
        return False


# ----------------------------------------------------------------------------
# PadState and response shaping
# ----------------------------------------------------------------------------
def _neutral_buttons() -> Dict[str, bool]:
    return {b: False for b in BUTTONS}


@dataclass
class PadState:
    """Normalised gamepad state for one frame (see module doc for conventions)."""
    connected: bool = False
    name: str = ""
    backend: str = "none"            # one of BACKENDS
    lx: float = 0.0
    ly: float = 0.0                  # +ly = stick UP
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: Dict[str, bool] = field(default_factory=_neutral_buttons)
    pressed: Set[str] = field(default_factory=set)     # rising edges since last poll
    released: Set[str] = field(default_factory=set)    # falling edges since last poll
    # --- extras (optional for consumers) ---
    raw: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)   # sticks before deadzone
    guid: str = ""
    kind: str = ""                   # "XInput" | "D-input" | "HIDAPI" | "virtual" | ""
    mapping: str = ""                # "sdl-db" | "generic:<layout>" | "user" | "xinput"
    hotplug: str = ""                # "connected" | "disconnected" | "" (this poll only)
    device_count: int = 0
    battery: Optional[str] = None

    def held(self, name: str) -> bool:
        return bool(self.buttons.get(name, False))

    @property
    def label(self) -> str:
        """Display name, e.g. 'Xbox 360 Controller (XInput)'."""
        if not self.connected:
            return ""
        return f"{self.name} ({self.kind})" if self.kind else self.name

    def any_input(self, threshold: float = 0.3) -> bool:
        return (any(self.buttons.values()) or max(abs(self.lx), abs(self.ly), abs(self.rx), abs(self.ry))
                > threshold or max(self.lt, self.rt) > threshold)


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def radial_deadzone(x: float, y: float, deadzone: float = DEFAULT_DEADZONE, expo: float = 0.0,
                    outer: float = OUTER_DEADZONE) -> Tuple[float, float]:
    """Radial (circular) deadzone with rescaling and an expo response curve.

    Inside ``deadzone`` -> (0, 0). Beyond it the magnitude is rescaled to 0..1 (so there is
    no jump at the edge), shaped with ``(1-e)*t + e*t^3`` and the direction is preserved
    (a radial deadzone does not snap diagonals to the axes like a per-axis one does).
    """
    m = math.hypot(x, y)
    if m <= deadzone or m <= 1e-9:
        return 0.0, 0.0
    t = min(1.0, (m - deadzone) / max(1e-6, outer - deadzone))
    e = _clamp(expo, 0.0, 1.0)
    t = (1.0 - e) * t + e * t * t * t
    s = t / m
    return _clamp(x * s), _clamp(y * s)


def trigger_curve(v: float, deadzone: float = DEFAULT_TRIGGER_DEADZONE) -> float:
    """Trigger 0..1 with a small deadzone at rest and a little headroom at full pull."""
    if v <= deadzone:
        return 0.0
    return _clamp((v - deadzone) / max(1e-6, 0.98 - deadzone), 0.0, 1.0)


def describe_guid(guid: str) -> Dict[str, Any]:
    """Decode an SDL2 joystick GUID: bus, vendor, product, driver signature and a friendly kind."""
    out = {"bus": None, "vendor": None, "product": None, "driver": "", "kind": "D-input"}
    try:
        b = bytes.fromhex(guid)
    except (ValueError, TypeError):
        return out
    if len(b) != 16:
        return out
    out["bus"] = b[0] | (b[1] << 8)
    out["vendor"] = b[4] | (b[5] << 8)
    out["product"] = b[8] | (b[9] << 8)
    sig = chr(b[14]) if 32 < b[14] < 127 else ""
    out["driver"] = {"x": "xinput", "r": "rawinput", "w": "wgi", "h": "hidapi", "v": "virtual"}.get(sig, "dinput")
    if out["driver"] in ("xinput", "rawinput", "wgi") or out["vendor"] == 0x045E:
        out["kind"] = "XInput"
    elif out["driver"] == "hidapi":
        out["kind"] = "HIDAPI"
    elif out["driver"] == "virtual":
        out["kind"] = "virtual"
    return out


# ----------------------------------------------------------------------------
# raw joystick layouts (generic D-input + user overrides)
# ----------------------------------------------------------------------------
@dataclass
class RawLayout:
    """How raw joystick inputs map onto PadState.

    ``axes``:     lx/ly/rx/ry -> {"axis": i, "invert": bool}   (invert makes +ly = UP)
    ``triggers``: lt/rt -> {"axis": i, "rest": r, "sign": +-1} or {"button": i}
    ``buttons``:  name -> {"button": i} | {"hat": h, "dir": "up"|"down"|"left"|"right"}
                  | {"axis": i, "sign": +-1, "rest": r, "threshold": 0.5}
    """
    name: str = "generic"
    axes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    triggers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    buttons: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    source: str = "generic"          # "generic" | "user"

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "axes": self.axes, "triggers": self.triggers, "buttons": self.buttons}

    @classmethod
    def from_dict(cls, d: Dict[str, Any], source: str = "user") -> "RawLayout":
        return cls(name=str(d.get("name", "user")), axes=dict(d.get("axes", {})),
                   triggers=dict(d.get("triggers", {})), buttons=dict(d.get("buttons", {})), source=source)

    # -- evaluation on raw values --
    @staticmethod
    def _hat_dir(hat: Tuple[int, int], d: str) -> bool:
        hx, hy = hat
        return {"up": hy > 0, "down": hy < 0, "left": hx < 0, "right": hx > 0}.get(d, False)

    def evaluate(self, axes: Sequence[float], buttons: Sequence[bool], hats: Sequence[Tuple[int, int]]):
        """-> (lx, ly, rx, ry, lt, rt, buttons dict) with +ly = UP."""
        def ax(i):
            return float(axes[i]) if 0 <= i < len(axes) else 0.0

        def btn(i):
            return bool(buttons[i]) if 0 <= i < len(buttons) else False

        st = {}
        for k in STICK_AXES:
            b = self.axes.get(k)
            v = 0.0
            if b and "axis" in b:
                v = ax(int(b["axis"]))
                if b.get("invert"):
                    v = -v
            st[k] = _clamp(v)
        tr = {}
        for k in TRIGGERS:
            b = self.triggers.get(k)
            v = 0.0
            if b:
                if "button" in b:
                    v = 1.0 if btn(int(b["button"])) else 0.0
                elif "axis" in b:
                    s = 1.0 if float(b.get("sign", 1)) >= 0 else -1.0
                    rest = float(b.get("rest", -1.0))
                    span = 1.0 - rest * s
                    v = (ax(int(b["axis"])) * s - rest * s) / span if span > 1e-6 else 0.0
            tr[k] = _clamp(v, 0.0, 1.0)
        bs = {}
        for name in BUTTONS:
            b = self.buttons.get(name)
            v = False
            if b:
                if "button" in b:
                    v = btn(int(b["button"]))
                elif "hat" in b:
                    h = int(b["hat"])
                    v = self._hat_dir(hats[h], str(b.get("dir"))) if 0 <= h < len(hats) else False
                elif "axis" in b:
                    s = 1.0 if float(b.get("sign", 1)) >= 0 else -1.0
                    v = (ax(int(b["axis"])) - float(b.get("rest", 0.0))) * s > float(b.get("threshold", 0.5))
            bs[name] = bool(v)
        return st["lx"], st["ly"], st["rx"], st["ry"], tr["lt"], tr["rt"], bs

    def button_for_raw(self, raw_index: int) -> Optional[str]:
        for name, b in self.buttons.items():
            if b.get("button") == raw_index and "hat" not in b and "axis" not in b:
                return name
        return None


# Button orders for generic pads ("X A B Y" is the very common DirectInput order of
# Logitech-style / RedGear-style pads in D-input mode; "A B X Y" is the Xbox 360 order seen
# through DirectInput).
_XABY = ["X", "A", "B", "Y", "LB", "RB", None, None, "BACK", "START", "LS", "RS", "GUIDE"]   # 6/7 = LT/RT
_ABXY = ["A", "B", "X", "Y", "LB", "RB", "BACK", "START", "LS", "RS", "GUIDE"]


def generic_layout(naxes: int, nbuttons: int, nhats: int,
                   rest: Optional[Sequence[float]] = None) -> RawLayout:
    """Best-guess layout for an unknown pad.

    Axes 0/1 are the left stick. Axes resting near -1 are analog triggers; the remaining
    centred axes after 0/1 are the right stick (so 2/3 on 4-axis pads, 3/4 on Xbox-like
    6-axis pads with triggers on 2/5). A 5-axis pad with three centred extra axes has the
    DirectInput-Xbox combined trigger axis on 2 (LT +, RT -) and the right stick on 3/4.
    Buttons: >= 12 buttons -> X A B Y LB RB LT RT BACK START LS RS (GUIDE); otherwise
    A B X Y LB RB BACK START LS RS (GUIDE). D-pad = hat 0, or buttons 12-15 / 13-16 if no hat.
    """
    rest = list(rest or [])
    rest += [0.0] * max(0, naxes - len(rest))
    lay = RawLayout(name="generic")
    if naxes >= 2:
        lay.axes["lx"] = {"axis": 0, "invert": False}
        lay.axes["ly"] = {"axis": 1, "invert": True}
    centred = [i for i in range(2, naxes) if rest[i] > -0.5]
    trig = [i for i in range(2, naxes) if rest[i] <= -0.5]
    tag = f"{naxes}ax"
    if len(centred) == 3 and naxes == 5 and not trig:
        z = centred[0]
        lay.triggers["lt"] = {"axis": z, "rest": 0.0, "sign": 1}
        lay.triggers["rt"] = {"axis": z, "rest": 0.0, "sign": -1}
        centred = centred[1:]
        tag += "-zcombined"
    if len(centred) >= 2:
        lay.axes["rx"] = {"axis": centred[0], "invert": False}
        lay.axes["ry"] = {"axis": centred[1], "invert": True}
    for k, i in zip(TRIGGERS, trig):
        lay.triggers[k] = {"axis": i, "rest": -1.0, "sign": 1}
    order = _XABY if nbuttons >= 12 else _ABXY
    tag += "-xaby" if order is _XABY else "-abxy"
    for i, name in enumerate(order):
        if name and i < nbuttons:
            lay.buttons[name] = {"button": i}
    if order is _XABY:
        for k, i in (("lt", 6), ("rt", 7)):
            if k not in lay.triggers and i < nbuttons:
                lay.triggers[k] = {"button": i}
    if nhats >= 1:
        for name, d in (("DPAD_UP", "up"), ("DPAD_DOWN", "down"), ("DPAD_LEFT", "left"), ("DPAD_RIGHT", "right")):
            lay.buttons[name] = {"hat": 0, "dir": d}
    else:
        first = 13 if order is _XABY else 11
        if nbuttons >= first + 4:
            for k, name in enumerate(("DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT")):
                lay.buttons[name] = {"button": first + k}
    lay.name = "generic:" + tag
    return lay


# ----------------------------------------------------------------------------
# user overrides file
# ----------------------------------------------------------------------------
def map_path() -> Path:
    """``user_data_dir()/gamepad_map.json``."""
    try:
        from .. import paths
        return Path(paths.user_data_dir()) / "gamepad_map.json"
    except Exception:          # pragma: no cover - paths.py is owned by worlds-core
        # TODO: remove once hexapod_twin.paths is guaranteed everywhere
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        p = Path(base) / "TwinForge"
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return p / "gamepad_map.json"


def load_overrides(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """{guid: {"name":..., "layout": {...}}}. Missing or corrupt file -> {} (never raises)."""
    p = Path(path) if path else map_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        devs = data.get("devices", {})
        return {str(k): v for k, v in devs.items() if isinstance(v, dict) and isinstance(v.get("layout"), dict)}
    except (OSError, ValueError, AttributeError):
        return {}


def save_override(guid: str, name: str, layout: RawLayout, path: Optional[Path] = None) -> Path:
    p = Path(path) if path else map_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    data.setdefault("version", 1)
    data.setdefault("devices", {})
    data["devices"][guid] = {"name": name, "layout": layout.to_dict(),
                             "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


def remove_override(guid: str, path: Optional[Path] = None) -> bool:
    p = Path(path) if path else map_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if guid in data.get("devices", {}):
            del data["devices"][guid]
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return True
    except (OSError, ValueError, AttributeError):
        pass
    return False


# ----------------------------------------------------------------------------
# device wrappers
# ----------------------------------------------------------------------------
class _Device:
    backend = "none"
    key: Any = None
    name = ""
    guid = ""
    kind = ""
    mapping = ""

    def read(self):                          # -> lx, ly, rx, ry, lt, rt, buttons (raw, +ly up)
        raise NotImplementedError

    def raw(self) -> Optional[Dict[str, list]]:
        return None

    def rumble(self, low: float, high: float, ms: int) -> bool:
        return False

    def stop_rumble(self) -> None:
        pass

    def battery(self) -> Optional[str]:
        return None

    def close(self) -> None:
        pass


def _norm16(v: int) -> float:
    return _clamp(v / 32767.0)


class _SDLControllerDevice(_Device):
    backend = "sdl-gamecontroller"
    mapping = "sdl-db"

    def __init__(self, pg, ctl_mod, index: int):
        self.pg = pg
        self.ctl = ctl_mod.Controller(index)
        self.joy = self.ctl.as_joystick()
        self.key = self.joy.get_instance_id()
        self.name = self.ctl.name or self.joy.get_name()
        self.guid = self.joy.get_guid()
        self.kind = describe_guid(self.guid)["kind"]
        c = pg
        self._axes = (c.CONTROLLER_AXIS_LEFTX, c.CONTROLLER_AXIS_LEFTY, c.CONTROLLER_AXIS_RIGHTX,
                      c.CONTROLLER_AXIS_RIGHTY, c.CONTROLLER_AXIS_TRIGGERLEFT, c.CONTROLLER_AXIS_TRIGGERRIGHT)

    def read(self):
        g = self.ctl
        a = [g.get_axis(i) for i in self._axes]
        btn = {name: bool(g.get_button(i)) for i, name in _SDL_BUTTON_NAMES.items()}
        # SDL GameController: +y = DOWN -> flip so +ly = UP
        return (_norm16(a[0]), 0.0 - _norm16(a[1]), _norm16(a[2]), 0.0 - _norm16(a[3]),
                _clamp(a[4] / 32767.0, 0.0, 1.0), _clamp(a[5] / 32767.0, 0.0, 1.0), btn)

    def raw(self):
        return _joy_raw(self.joy)

    def attached(self) -> bool:
        try:
            return bool(self.ctl.attached())
        except Exception:
            return False

    def rumble(self, low, high, ms):
        try:
            return bool(self.ctl.rumble(_clamp(low, 0, 1), _clamp(high, 0, 1), int(ms)))
        except Exception:
            return False

    def stop_rumble(self):
        try:
            self.ctl.stop_rumble()
        except Exception:
            pass

    def battery(self):
        try:
            p = self.joy.get_power_level()
            return None if p in ("unknown", None) else str(p)
        except Exception:
            return None

    def close(self):
        try:
            self.ctl.quit()
        except Exception:
            pass


def _joy_raw(joy) -> Optional[Dict[str, list]]:
    try:
        return {"axes": [float(joy.get_axis(i)) for i in range(joy.get_numaxes())],
                "buttons": [bool(joy.get_button(i)) for i in range(joy.get_numbuttons())],
                "hats": [tuple(joy.get_hat(i)) for i in range(joy.get_numhats())]}
    except Exception:
        return None


class _SDLJoystickDevice(_Device):
    backend = "sdl-joystick"

    def __init__(self, pg, index: int, layout: Optional[RawLayout] = None):
        self.joy = pg.joystick.Joystick(index)
        self.key = self.joy.get_instance_id()
        self.name = self.joy.get_name()
        self.guid = self.joy.get_guid()
        self.kind = describe_guid(self.guid)["kind"]
        if layout is None:
            r = _joy_raw(self.joy) or {"axes": []}
            layout = generic_layout(self.joy.get_numaxes(), self.joy.get_numbuttons(),
                                    self.joy.get_numhats(), r["axes"])
        self.layout = layout
        self.mapping = "user" if layout.source == "user" else layout.name

    def read(self):
        r = _joy_raw(self.joy)
        if r is None:
            raise RuntimeError("joystick read failed")
        return self.layout.evaluate(r["axes"], r["buttons"], r["hats"])

    def raw(self):
        return _joy_raw(self.joy)

    def attached(self) -> bool:
        try:
            return bool(self.joy.get_init())
        except Exception:
            return False

    def rumble(self, low, high, ms):
        try:
            return bool(self.joy.rumble(_clamp(low, 0, 1), _clamp(high, 0, 1), int(ms)))
        except Exception:
            return False

    def stop_rumble(self):
        try:
            self.joy.stop_rumble()
        except Exception:
            pass

    def battery(self):
        try:
            p = self.joy.get_power_level()
            return None if p in ("unknown", None) else str(p)
        except Exception:
            return None


class _XInputDevice(_Device):
    backend = "xinput"
    mapping = "xinput"
    kind = "XInput"

    def __init__(self, xi: "_xinput.XInput", slot: int):
        self.xi = xi
        self.slot = slot
        self.key = f"xinput{slot}"
        self.name = f"Xbox-compatible controller (XInput slot {slot})"
        self.guid = f"xinput-slot-{slot}"
        self._last = None
        self.packet = -1

    def read(self):
        st = self.xi.get_state(self.slot)
        if st is None:
            raise RuntimeError("xinput slot disconnected")
        self.packet = st.packet
        return st.lx, st.ly, st.rx, st.ry, st.lt, st.rt, dict(st.buttons)

    def rumble(self, low, high, ms):
        return self.xi.set_vibration(self.slot, low, high)

    def stop_rumble(self):
        self.xi.set_vibration(self.slot, 0.0, 0.0)

    def battery(self):
        return self.xi.battery(self.slot)

    def close(self):
        self.stop_rumble()


# ----------------------------------------------------------------------------
# the manager
# ----------------------------------------------------------------------------
class GamepadManager:
    """Find, open and read gamepads; hot-plug, deadzone/expo, edges and rumble.

    Parameters (all optional):
      settings       object read with getattr: stick_deadzone (0.12), stick_expo (0.25),
                     trigger_deadzone (0.06), rumble (True). Read live on every poll, so
                     a settings screen can change them at runtime.
      use_sdl        use pygame/SDL (default True; falls back automatically if pygame fails)
      use_xinput     allow the direct XInput backend (default True on Windows)
      device_filter  callable(name, guid) -> bool to restrict which SDL devices are used
      map_file       path of the overrides JSON (default user_data_dir()/gamepad_map.json)
    """

    XINPUT_RESCAN_S = 1.5         # polling empty XInput slots is slow-ish; throttle it

    def __init__(self, settings: Any = None, *, use_sdl: bool = True, use_xinput: bool = True,
                 device_filter: Optional[Callable[[str, str], bool]] = None,
                 map_file: Optional[os.PathLike] = None, deadzone: Optional[float] = None,
                 expo: Optional[float] = None) -> None:
        configure_sdl_hints()
        self.settings = settings
        self._deadzone = deadzone
        self._expo = expo
        self.device_filter = device_filter
        self.map_file = Path(map_file) if map_file else None
        self.overrides = load_overrides(self.map_file)
        self.errors: List[str] = []
        self._pg = None
        self._ctl = None
        self._devices: Dict[Any, _Device] = {}
        self._order: List[Any] = []              # open order
        self._active: Any = None
        self._prev: Dict[Any, Dict[str, bool]] = {}
        self._pending: Dict[Any, Set[str]] = {}
        self._was_connected = False
        self._last_active_key: Any = None
        self._last_xi_scan = -1e9
        self._rumble_queue: List[Tuple[float, float, int]] = []
        self._rumble_next_t = 0.0
        self._rumble_stop_t: Optional[float] = None
        self._rumble_dev: Optional[_Device] = None
        self._xi_rumble_slot: Optional[int] = None
        self._seen: Set[Any] = set()             # SDL instance ids seen (opened, filtered or failed)
        self.last_state = PadState()
        self._xi = None
        if use_xinput and sys.platform == "win32":
            try:
                xi = _xinput.shared()
                self._xi = xi if xi.available else None
            except Exception as e:   # pragma: no cover
                self.errors.append(f"xinput: {e}")
        if use_sdl:
            self._init_sdl()
        self._sync_sdl()

    # -------------------------------------------------------------- SDL setup
    def _init_sdl(self) -> None:
        try:
            import pygame
            pygame.joystick.init()
            self._pg = pygame
        except Exception as e:
            self.errors.append(f"pygame joystick unavailable: {e}")
            self._pg = None
            return
        try:
            import pygame._sdl2.controller as ctl
            ctl.init()
            self._ctl = ctl
        except Exception as e:
            self.errors.append(f"SDL GameController API unavailable: {e}")
            self._ctl = None
        # SDL watches this hint at runtime: makes background input work even if pygame.init()
        # ran before configure_sdl_hints().
        if os.environ.get("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1") == "1":
            set_runtime_hint("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")

    @property
    def sdl_available(self) -> bool:
        return self._pg is not None

    @property
    def xinput_available(self) -> bool:
        return self._xi is not None

    def _accept(self, name: str, guid: str) -> bool:
        if self.device_filter is None:
            return True
        try:
            return bool(self.device_filter(name, guid))
        except Exception:
            return False

    def _open_index(self, index: int) -> Optional[_Device]:
        pg = self._pg
        if pg is None:
            return None
        try:
            j = pg.joystick.Joystick(index)
            iid, name, guid = j.get_instance_id(), j.get_name(), j.get_guid()
        except Exception as e:
            self.errors.append(f"open joystick {index}: {e}")
            return None
        self._seen.add(iid)
        if iid in self._devices or not self._accept(name, guid):
            return self._devices.get(iid)
        dev: Optional[_Device] = None
        ov = self.overrides.get(guid)
        try:
            if ov is not None:
                dev = _SDLJoystickDevice(pg, index, RawLayout.from_dict(ov["layout"], "user"))
            elif self._ctl is not None and self._ctl.is_controller(index):
                dev = _SDLControllerDevice(pg, self._ctl, index)
            else:
                dev = _SDLJoystickDevice(pg, index)
        except Exception as e:
            self.errors.append(f"open {name!r}: {e}")
            try:
                dev = _SDLJoystickDevice(pg, index)
            except Exception:
                return None
        self._add(dev)
        log.info("gamepad connected: %s [%s, %s, %s]", dev.name, dev.backend, dev.mapping, dev.guid)
        # SDL now owns a pad: drop a parallel XInput device
        for k in [k for k, d in self._devices.items() if d.backend == "xinput"]:
            self._remove(k)
        return dev

    def _add(self, dev: _Device) -> None:
        self._devices[dev.key] = dev
        self._order.append(dev.key)
        try:
            *_, b = dev.read()
            self._prev[dev.key] = dict(b)        # buttons held at connect never fire an edge
        except Exception:
            self._prev[dev.key] = _neutral_buttons()
        self._pending[dev.key] = set()
        if self._active is None or self._active not in self._devices:
            self._active = dev.key
        elif self._devices[self._active].backend == "sdl-joystick" and dev.backend == "sdl-gamecontroller":
            self._active = dev.key             # a mapped controller beats a raw guess

    def _remove(self, key: Any) -> None:
        dev = self._devices.pop(key, None)
        if key in self._order:
            self._order.remove(key)
        self._prev.pop(key, None)
        self._pending.pop(key, None)
        if dev is not None:
            log.info("gamepad disconnected: %s", dev.name)
            if dev is self._rumble_dev:
                self._rumble_dev = None
                self._rumble_queue.clear()
                self._rumble_stop_t = None
            try:
                dev.close()
            except Exception:
                pass
        if self._active == key:
            self._active = self._order[0] if self._order else None

    def _sync_sdl(self) -> None:
        """Make the open SDL device set match SDL's device list (cheap; safe every frame)."""
        pg = self._pg
        if pg is None:
            return
        try:
            n = pg.joystick.get_count()
        except Exception:
            return
        sdl_keys = [k for k, d in self._devices.items() if d.backend.startswith("sdl")]
        if n == len(self._seen) and all(self._attached(self._devices[k]) for k in sdl_keys):
            return
        present = {}
        for i in range(n):
            try:
                present[pg.joystick.Joystick(i).get_instance_id()] = i
            except Exception:
                continue
        for k in sdl_keys:
            if k not in present or not self._attached(self._devices[k]):
                self._remove(k)
        self._seen &= set(present)
        for iid, idx in present.items():
            if iid not in self._seen:
                self._open_index(idx)
        self._seen |= set(present)

    @staticmethod
    def _attached(dev: _Device) -> bool:
        fn = getattr(dev, "attached", None)
        return True if fn is None else bool(fn())

    def _sync_xinput(self, now: float) -> None:
        if self._xi is None:
            return
        if any(d.backend.startswith("sdl") for d in self._devices.values()):
            return
        if any(d.backend == "xinput" for d in self._devices.values()):
            return
        if now - self._last_xi_scan < self.XINPUT_RESCAN_S:
            return
        self._last_xi_scan = now
        for slot in range(_xinput.MAX_SLOTS):
            if self._xi.get_state(slot) is not None:
                dev = _XInputDevice(self._xi, slot)
                if self._accept(dev.name, dev.guid):
                    self._add(dev)
                    log.info("gamepad connected via direct XInput: slot %d", slot)
                    break

    def _pump_if_headless(self) -> None:
        """Without a display nobody pumps SDL events, so update joystick state directly."""
        pg = self._pg
        if pg is None:
            return
        try:
            if not pg.display.get_init():
                dll = _sdl_dll()
                if dll is not None:
                    dll.SDL_JoystickUpdate()
                    if self._ctl is not None:
                        dll.SDL_GameControllerUpdate()
        except Exception:
            pass

    # -------------------------------------------------------------- events
    def process_event(self, ev: Any) -> bool:
        """Feed every pygame event. Returns True if it was a gamepad event."""
        pg = self._pg
        if pg is None or ev is None:
            return False
        t = getattr(ev, "type", None)
        try:
            if t in (pg.JOYDEVICEADDED, pg.CONTROLLERDEVICEADDED):
                self._open_index(int(ev.device_index))
                return True
            if t in (pg.JOYDEVICEREMOVED, pg.CONTROLLERDEVICEREMOVED):
                iid = getattr(ev, "instance_id", None)
                if iid in self._devices:
                    self._remove(iid)
                return True
            if t == pg.CONTROLLERDEVICEREMAPPED:
                return True
            if t == pg.CONTROLLERBUTTONDOWN:
                dev = self._devices.get(getattr(ev, "instance_id", None))
                if dev is not None and dev.backend == "sdl-gamecontroller":
                    self._note_press(dev.key, _SDL_BUTTON_NAMES.get(int(ev.button)))
                return True
            if t == pg.JOYBUTTONDOWN:
                dev = self._devices.get(getattr(ev, "instance_id", None))
                if isinstance(dev, _SDLJoystickDevice):
                    self._note_press(dev.key, dev.layout.button_for_raw(int(ev.button)))
                return True
            if t == pg.JOYHATMOTION:
                dev = self._devices.get(getattr(ev, "instance_id", None))
                if isinstance(dev, _SDLJoystickDevice):
                    hx, hy = ev.value
                    for name, d in (("DPAD_UP", hy > 0), ("DPAD_DOWN", hy < 0),
                                    ("DPAD_LEFT", hx < 0), ("DPAD_RIGHT", hx > 0)):
                        b = dev.layout.buttons.get(name, {})
                        if d and b.get("hat") == ev.hat:
                            self._note_press(dev.key, name)
                return True
            if t in (pg.JOYAXISMOTION, pg.CONTROLLERAXISMOTION, pg.JOYBUTTONUP, pg.CONTROLLERBUTTONUP,
                     pg.JOYBALLMOTION):
                return True
        except Exception as e:   # never let an odd event kill the app
            self.errors.append(f"event {t}: {e}")
        return False

    def _note_press(self, key: Any, name: Optional[str]) -> None:
        """A press seen as an event: report it on the next poll even if already released
        (quick taps between frames), unless the state diff already reported it."""
        if name is None or key not in self._devices:
            return
        if not self._prev.get(key, {}).get(name, False):
            self._pending.setdefault(key, set()).add(name)
        if key != self._active:
            self._active = key                     # the pad the user touches becomes active

    # -------------------------------------------------------------- polling
    def _param(self, name: str, default: float) -> float:
        own = {"stick_deadzone": self._deadzone, "stick_expo": self._expo}.get(name)
        if own is not None:
            return float(own)
        try:
            return float(getattr(self.settings, name, default))
        except (TypeError, ValueError):
            return default

    def poll(self) -> PadState:
        """Read the active pad (call once per frame, after the event loop)."""
        now = time.monotonic()
        self._pump_if_headless()
        self._sync_sdl()
        self._sync_xinput(now)
        self._service_rumble(now)
        st = self._read_active()
        if st.connected and not self._was_connected:
            st.hotplug = "connected"
        elif not st.connected and self._was_connected:
            st.hotplug = "disconnected"
        self._was_connected = st.connected
        self.last_state = st
        return st

    def _check_inactive(self) -> None:
        """A button press on a non-active pad makes it the active one (also without events)."""
        if len(self._devices) < 2:
            return
        for key, dev in list(self._devices.items()):
            if key == self._active:
                continue
            try:
                *_, btn = dev.read()
            except Exception:
                continue
            prev = self._prev.get(key) or _neutral_buttons()
            new = {b for b in BUTTONS if btn.get(b, False) and not prev.get(b, False)}
            self._prev[key] = {b: bool(btn.get(b, False)) for b in BUTTONS}
            if new:
                self._pending.setdefault(key, set()).update(new)
                self._active = key

    def _read_active(self) -> PadState:
        self._check_inactive()
        n = len(self._devices)
        for _ in range(3):                         # retry if the active device vanished mid-read
            key = self._active
            dev = self._devices.get(key)
            if dev is None:
                return PadState(device_count=n)
            try:
                lx, ly, rx, ry, lt, rt, btn = dev.read()
            except Exception:
                self._remove(key)
                n = len(self._devices)
                continue
            dz = _clamp(self._param("stick_deadzone", DEFAULT_DEADZONE), 0.0, 0.6)
            ex = _clamp(self._param("stick_expo", DEFAULT_EXPO), 0.0, 1.0)
            tdz = _clamp(self._param("trigger_deadzone", DEFAULT_TRIGGER_DEADZONE), 0.0, 0.5)
            slx, sly = radial_deadzone(lx, ly, dz, ex)
            srx, sry = radial_deadzone(rx, ry, dz, ex)
            buttons = {b: bool(btn.get(b, False)) for b in BUTTONS}
            prev = self._prev.get(key) or _neutral_buttons()
            pending = self._pending.get(key) or set()
            pressed = {b for b in BUTTONS if buttons[b] and not prev.get(b, False)} | pending
            released = {b for b in BUTTONS if prev.get(b, False) and not buttons[b]}
            if key != self._last_active_key and self._last_active_key is not None and not pending:
                pressed = set()                    # switching pads: no stale edges
            self._last_active_key = key
            self._prev[key] = buttons
            self._pending[key] = set()
            battery = None
            try:
                battery = dev.battery()
            except Exception:
                pass
            return PadState(connected=True, name=dev.name, backend=dev.backend,
                            lx=slx, ly=sly, rx=srx, ry=sry,
                            lt=trigger_curve(lt, tdz), rt=trigger_curve(rt, tdz),
                            buttons=buttons, pressed=pressed, released=released,
                            raw=(lx, ly, rx, ry), guid=dev.guid, kind=dev.kind, mapping=dev.mapping,
                            device_count=n, battery=battery)
        return PadState(device_count=len(self._devices))

    # -------------------------------------------------------------- rumble
    def _rumble_enabled(self) -> bool:
        return bool(getattr(self.settings, "rumble", True)) if self.settings is not None else True

    def rumble(self, low: float = 0.5, high: float = 0.5, ms: int = 200) -> bool:
        """Rumble the active pad (low = big motor, high = small motor, 0..1). No-op -> False."""
        if not self._rumble_enabled():
            return False
        self._rumble_queue.clear()
        return self._start_rumble(low, high, ms, time.monotonic())

    def rumble_pattern(self, steps: Sequence[Tuple[float, float, int]]) -> bool:
        """Play a sequence of (low, high, ms) segments (serviced by poll())."""
        if not self._rumble_enabled() or not steps:
            return False
        steps = list(steps)
        first = steps.pop(0)
        self._rumble_queue = steps
        return self._start_rumble(first[0], first[1], first[2], time.monotonic())

    def rumble_preset(self, name: str) -> bool:
        """One of RUMBLE_PRESETS: ir_detect, contact, mode, arm, estop, test."""
        steps = RUMBLE_PRESETS.get(name)
        return self.rumble_pattern(steps) if steps else False

    def _start_rumble(self, low, high, ms, now) -> bool:
        dev = self._devices.get(self._active)
        ms = int(max(0, ms))
        self._rumble_next_t = now + ms / 1000.0
        if dev is None:
            return False
        ok = False
        if low <= 0 and high <= 0:
            dev.stop_rumble()
            ok = True
        else:
            ok = dev.rumble(low, high, ms)
        self._rumble_dev = dev
        if dev.backend == "xinput":
            self._rumble_stop_t = now + ms / 1000.0     # XInput has no duration: stop in poll()
        elif not ok and self._xi is not None and dev.kind == "XInput":
            # SDL refused (driver without rumble support): drive XInput directly
            for slot in range(_xinput.MAX_SLOTS):
                if self._xi.get_state(slot) is not None:
                    ok = self._xi.set_vibration(slot, low, high)
                    self._rumble_stop_t = now + ms / 1000.0
                    self._xi_rumble_slot = slot
                    break
        return ok

    def _service_rumble(self, now: float) -> None:
        if self._rumble_queue and now >= self._rumble_next_t:
            low, high, ms = self._rumble_queue.pop(0)
            self._start_rumble(low, high, ms, now)
            return
        if self._rumble_stop_t is not None and now >= self._rumble_stop_t:
            self._rumble_stop_t = None
            dev = self._rumble_dev
            if dev is not None and dev.backend == "xinput":
                dev.stop_rumble()
            slot = getattr(self, "_xi_rumble_slot", None)
            if slot is not None and self._xi is not None:
                self._xi.set_vibration(slot, 0.0, 0.0)
                self._xi_rumble_slot = None

    def stop_rumble(self) -> None:
        self._rumble_queue.clear()
        for d in self._devices.values():
            try:
                d.stop_rumble()
            except Exception:
                pass

    # -------------------------------------------------------------- info / control
    @property
    def connected(self) -> bool:
        return self._active in self._devices

    @property
    def active(self) -> Optional[_Device]:
        return self._devices.get(self._active)

    def devices(self) -> List[Dict[str, Any]]:
        """Open devices for UI lists."""
        out = []
        for k in self._order:
            d = self._devices[k]
            out.append({"key": k, "name": d.name, "backend": d.backend, "guid": d.guid, "kind": d.kind,
                        "mapping": d.mapping, "active": k == self._active})
        return out

    def sdl_devices(self) -> List[Dict[str, Any]]:
        """Everything SDL enumerates (for the doctor; call from the main thread only)."""
        out = []
        pg = self._pg
        if pg is None:
            return out
        try:
            for i in range(pg.joystick.get_count()):
                j = pg.joystick.Joystick(i)
                out.append({"index": i, "name": j.get_name(), "guid": j.get_guid(),
                            "is_controller": bool(self._ctl.is_controller(i)) if self._ctl else False,
                            "axes": j.get_numaxes(), "buttons": j.get_numbuttons(), "hats": j.get_numhats()})
        except Exception as e:
            self.errors.append(f"sdl_devices: {e}")
        return out

    def select(self, key: Any) -> bool:
        if key in self._devices:
            self._active = key
            return True
        return False

    def status_text(self) -> str:
        """Short chip text, e.g. 'Xbox 360 Controller (XInput) connected'."""
        d = self.active
        if d is None:
            return "No controller - keyboard active"
        return f"{d.name} ({d.kind}) connected" if d.kind else f"{d.name} connected"

    def raw_state(self) -> Optional[Dict[str, Any]]:
        """Raw axes/buttons/hats of the active SDL device (learn wizard, test screen)."""
        d = self.active
        if d is None:
            return None
        r = d.raw()
        if r is not None:
            r = dict(r, name=d.name, guid=d.guid, backend=d.backend)
        return r

    def reload_overrides(self) -> None:
        """Re-read gamepad_map.json and reopen SDL devices so new mappings apply."""
        self.overrides = load_overrides(self.map_file)
        for k in [k for k, d in self._devices.items() if d.backend.startswith("sdl")]:
            self._remove(k)
        self._seen.clear()
        self._sync_sdl()

    def close(self) -> None:
        self.stop_rumble()
        for k in list(self._devices):
            self._remove(k)


# ----------------------------------------------------------------------------
# learn-mapping wizard (UI-agnostic; the controller test screen draws it)
# ----------------------------------------------------------------------------
WIZARD_STEPS: Tuple[Tuple[str, str], ...] = (
    ("A", "Press A (bottom face button)"),
    ("B", "Press B (right face button)"),
    ("X", "Press X (left face button)"),
    ("Y", "Press Y (top face button)"),
    ("LB", "Press LB (left bumper)"),
    ("RB", "Press RB (right bumper)"),
    ("BACK", "Press BACK / SELECT / VIEW"),
    ("START", "Press START / MENU"),
    ("LS", "Click the LEFT stick down"),
    ("RS", "Click the RIGHT stick down"),
    ("DPAD_UP", "Press D-pad UP"),
    ("DPAD_DOWN", "Press D-pad DOWN"),
    ("DPAD_LEFT", "Press D-pad LEFT"),
    ("DPAD_RIGHT", "Press D-pad RIGHT"),
    ("lx", "Push the LEFT stick fully RIGHT"),
    ("ly", "Push the LEFT stick fully UP"),
    ("rx", "Push the RIGHT stick fully RIGHT"),
    ("ry", "Push the RIGHT stick fully UP"),
    ("lt", "Pull LT (left trigger) fully"),
    ("rt", "Pull RT (right trigger) fully"),
)


class LearnWizard:
    """Step-by-step capture of a raw-joystick mapping.

    Usage (once per frame)::

        wiz = LearnWizard(gm)            # uses the active SDL device
        wiz.update()                     # after gm.poll(); returns the current prompt
        wiz.skip(); wiz.cancel()         # e.g. on keyboard Space / Esc
        if wiz.done: wiz.save()          # writes gamepad_map.json and reloads the pad

    Each step waits for one input (button / hat / axis beyond 0.6 from its resting value),
    records it, then waits until everything is released before the next step.
    """

    AXIS_THRESHOLD = 0.6
    RELEASE_TOL = 0.3

    def __init__(self, gm: GamepadManager, steps: Sequence[Tuple[str, str]] = WIZARD_STEPS) -> None:
        self.gm = gm
        self.steps = list(steps)
        self.index = 0
        self.learned: Dict[str, Dict[str, Any]] = {}
        self.cancelled = False
        self.error = ""
        self.waiting_release = False
        self.last_capture = ""
        r = gm.raw_state()
        if r is None or gm.active is None or gm.active.backend == "xinput":
            self.error = ("No SDL pad to learn. XInput pads already use the standard Xbox layout."
                          if gm.active is not None else "No controller connected.")
            self.base = None
            return
        self.dev_name = r["name"]
        self.guid = r["guid"]
        self.base = r
        self.used_axes: Set[int] = set()

    @property
    def done(self) -> bool:
        return self.base is not None and not self.cancelled and self.index >= len(self.steps)

    @property
    def active(self) -> bool:
        return self.base is not None and not self.cancelled and self.index < len(self.steps)

    @property
    def target(self) -> Optional[str]:
        return self.steps[self.index][0] if self.active else None

    @property
    def prompt(self) -> str:
        if self.error:
            return self.error
        if self.cancelled:
            return "Cancelled - nothing saved."
        if self.done:
            return "Done - press A to save, or Esc to discard."
        p = self.steps[self.index][1]
        return f"{self.index + 1}/{len(self.steps)}  {p}" + ("   (release...)" if self.waiting_release else "")

    def skip(self) -> None:
        if self.active:
            self.index += 1
            self.waiting_release = False

    def cancel(self) -> None:
        self.cancelled = True

    def _is_released(self, r) -> bool:
        b = self.base
        if any(r["buttons"]):
            return False
        if any(tuple(h) != (0, 0) for h in r["hats"]):
            return False
        for i, v in enumerate(r["axes"]):
            if i < len(b["axes"]) and abs(v - b["axes"][i]) > self.RELEASE_TOL:
                return False
        return True

    def update(self) -> str:
        if not self.active:
            return self.prompt
        r = self.gm.raw_state()
        if r is None or r.get("guid") != self.guid:
            self.error = "Controller disconnected - wizard stopped."
            self.cancelled = True
            return self.prompt
        if self.waiting_release:
            if self._is_released(r):
                self.waiting_release = False
                self.index += 1
            return self.prompt
        tgt = self.target
        cap = self._capture(tgt, r)
        if cap is not None:
            self.learned[tgt] = cap
            self.last_capture = f"{tgt} <- {cap}"
            if "axis" in cap and tgt in STICK_AXES + TRIGGERS:
                self.used_axes.add(int(cap["axis"]))
            self.waiting_release = True
        return self.prompt

    def _capture(self, tgt: str, r) -> Optional[Dict[str, Any]]:
        b = self.base
        # biggest axis deflection from rest
        best, best_d = None, 0.0
        for i, v in enumerate(r["axes"]):
            rest = b["axes"][i] if i < len(b["axes"]) else 0.0
            d = v - rest
            if abs(d) > abs(best_d) and (tgt not in STICK_AXES or i not in self.used_axes):
                best, best_d = i, d
        if tgt in STICK_AXES:
            if best is not None and abs(best_d) > self.AXIS_THRESHOLD:
                return {"axis": best, "invert": best_d < 0}      # right / up must read positive
            return None
        for i, v in enumerate(r["buttons"]):
            if v and not (i < len(b["buttons"]) and b["buttons"][i]):
                return {"button": i}
        if tgt in TRIGGERS:
            if best is not None and abs(best_d) > self.AXIS_THRESHOLD - 0.1:
                rest = b["axes"][best]
                return {"axis": best, "rest": round(-1.0 if rest < -0.5 else 0.0, 3),
                        "sign": 1 if best_d > 0 else -1}
            return None
        for h, hv in enumerate(r["hats"]):
            hx, hy = hv
            if (hx, hy) != (0, 0):
                d = "up" if hy > 0 else "down" if hy < 0 else "left" if hx < 0 else "right"
                return {"hat": h, "dir": d}
        if best is not None and abs(best_d) > self.AXIS_THRESHOLD and best not in self.used_axes:
            return {"axis": best, "sign": 1 if best_d > 0 else -1,
                    "rest": round(b["axes"][best], 3), "threshold": 0.5}
        return None

    def layout(self) -> RawLayout:
        """Learned layout merged over the generic guess for this device."""
        b = self.base or {"axes": [], "buttons": [], "hats": []}
        lay = generic_layout(len(b["axes"]), len(b["buttons"]), len(b["hats"]), b["axes"])
        for k, v in self.learned.items():
            if k in STICK_AXES:
                lay.axes[k] = v
            elif k in TRIGGERS:
                lay.triggers[k] = v
            else:
                lay.buttons[k] = v
        lay.name = "user"
        lay.source = "user"
        return lay

    def save(self, reload: bool = True) -> Optional[Path]:
        if self.base is None or self.cancelled:
            return None
        p = save_override(self.guid, self.dev_name, self.layout(), self.gm.map_file)
        if reload:
            self.gm.reload_overrides()
        return p


# ----------------------------------------------------------------------------
# SDL virtual pad (tests, previews, smoke runs) - drives pygame's own SDL through ctypes
# ----------------------------------------------------------------------------
class VirtualPad:
    """An SDL2 virtual joystick (``SDL_JoystickAttachVirtualEx``) on pygame-ce's bundled SDL.

    ``kind="gamecontroller"`` creates a pad that SDL maps to the standard controller layout
    automatically (axes = SDL_GameControllerAxis order, buttons = SDL_GameControllerButton
    order), so it exercises the real ``sdl-gamecontroller`` code path end to end.
    ``kind="generic"`` creates an unmapped joystick (D-input-like) with the given counts.

    Call after ``pygame.joystick.init()``. ``VirtualPad.available()`` tells whether the SDL
    build supports it. Values: axes -1..1 (or raw ints), buttons bool, hats (x, y) like pygame.
    """

    GC_AXES = {"lx": 0, "ly": 1, "rx": 2, "ry": 3, "lt": 4, "rt": 5}

    def __init__(self, name: str = "Hexapod Virtual Pad", kind: str = "gamecontroller", naxes: int = 6,
                 nbuttons: int = 15, nhats: int = 0, vendor: int = 0x1209, product: int = 0x4858) -> None:
        import ctypes
        self._ct = ctypes
        dll = _sdl_dll()
        if dll is None:
            raise RuntimeError("SDL2 library not found")
        self.dll = dll

        class _Desc(ctypes.Structure):
            _fields_ = [("version", ctypes.c_uint16), ("type", ctypes.c_uint16), ("naxes", ctypes.c_uint16),
                        ("nbuttons", ctypes.c_uint16), ("nhats", ctypes.c_uint16), ("vendor_id", ctypes.c_uint16),
                        ("product_id", ctypes.c_uint16), ("padding", ctypes.c_uint16),
                        ("button_mask", ctypes.c_uint32), ("axis_mask", ctypes.c_uint32),
                        ("name", ctypes.c_char_p), ("userdata", ctypes.c_void_p), ("Update", ctypes.c_void_p),
                        ("SetPlayerIndex", ctypes.c_void_p), ("Rumble", ctypes.c_void_p),
                        ("RumbleTriggers", ctypes.c_void_p), ("SetLED", ctypes.c_void_p),
                        ("SendEffect", ctypes.c_void_p)]
        self._name_buf = name.encode()
        typ = 1 if kind == "gamecontroller" else 0          # SDL_JOYSTICK_TYPE_GAMECONTROLLER / UNKNOWN
        self.desc = _Desc(version=1, type=typ, naxes=naxes, nbuttons=nbuttons, nhats=nhats,
                          vendor_id=vendor, product_id=product, name=self._name_buf)
        dll.SDL_JoystickAttachVirtualEx.restype = ctypes.c_int
        dll.SDL_JoystickAttachVirtualEx.argtypes = [ctypes.POINTER(_Desc)]
        dll.SDL_JoystickOpen.restype = ctypes.c_void_p
        dll.SDL_JoystickOpen.argtypes = [ctypes.c_int]
        dll.SDL_JoystickInstanceID.restype = ctypes.c_int32
        dll.SDL_JoystickInstanceID.argtypes = [ctypes.c_void_p]
        dll.SDL_JoystickSetVirtualAxis.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int16]
        dll.SDL_JoystickSetVirtualButton.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint8]
        dll.SDL_JoystickSetVirtualHat.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint8]
        dll.SDL_JoystickDetachVirtual.argtypes = [ctypes.c_int]
        dll.SDL_JoystickClose.argtypes = [ctypes.c_void_p]
        dll.SDL_GetError.restype = ctypes.c_char_p
        self.index = dll.SDL_JoystickAttachVirtualEx(ctypes.byref(self.desc))
        if self.index < 0:
            raise RuntimeError("SDL_JoystickAttachVirtualEx failed: " + (dll.SDL_GetError() or b"").decode())
        self.handle = dll.SDL_JoystickOpen(self.index)
        if not self.handle:
            raise RuntimeError("SDL_JoystickOpen failed: " + (dll.SDL_GetError() or b"").decode())
        self.instance_id = int(dll.SDL_JoystickInstanceID(self.handle))
        self.kind = kind
        self.attached = True
        # SDL's virtual gamecontroller triggers rest at -32768 ("not pressed")
        if kind == "gamecontroller":
            for k in ("lt", "rt"):
                self.set_axis(self.GC_AXES[k], -1.0)

    @staticmethod
    def available() -> bool:
        dll = _sdl_dll()
        return dll is not None and hasattr(dll, "SDL_JoystickAttachVirtualEx")

    def set_axis(self, axis: int, value: float) -> None:
        v = int(value) if isinstance(value, int) and not isinstance(value, bool) and abs(value) > 1 else \
            int(round(_clamp(float(value)) * (32767 if value >= 0 else 32768)))
        self.dll.SDL_JoystickSetVirtualAxis(self.handle, int(axis), max(-32768, min(32767, v)))

    def set_button(self, button: int, down: bool) -> None:
        self.dll.SDL_JoystickSetVirtualButton(self.handle, int(button), 1 if down else 0)

    def set_hat(self, hat: int, value: Tuple[int, int]) -> None:
        hx, hy = value
        bits = (1 if hy > 0 else 0) | (4 if hy < 0 else 0) | (2 if hx > 0 else 0) | (8 if hx < 0 else 0)
        self.dll.SDL_JoystickSetVirtualHat(self.handle, int(hat), bits)

    # gamecontroller-type helpers (PadState conventions: +ly = UP, triggers 0..1)
    def set_stick(self, side: str, x: float, y_up: float) -> None:
        ax = ("lx", "ly") if side.lower().startswith("l") else ("rx", "ry")
        self.set_axis(self.GC_AXES[ax[0]], x)
        self.set_axis(self.GC_AXES[ax[1]], -y_up)          # SDL: +y = down

    def set_trigger(self, name: str, v: float) -> None:
        self.set_axis(self.GC_AXES[name], -1.0 + 2.0 * _clamp(v, 0.0, 1.0))

    def press(self, name: str, down: bool = True) -> None:
        self.set_button(_SDL_NAME_TO_BUTTON[name], down)

    def detach(self) -> None:
        if not self.attached:
            return
        self.attached = False
        try:
            self.dll.SDL_JoystickClose(self.handle)
        finally:
            self.dll.SDL_JoystickDetachVirtual(self.index_now())

    def index_now(self) -> int:
        """Current device index of this virtual pad (indices shift when devices come and go)."""
        try:
            import pygame
            for i in range(pygame.joystick.get_count()):
                if pygame.joystick.Joystick(i).get_instance_id() == self.instance_id:
                    return i
        except Exception:
            pass
        return self.index

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()
