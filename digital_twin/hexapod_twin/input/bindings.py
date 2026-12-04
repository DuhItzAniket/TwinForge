"""Bindings: PadState + keyboard -> robot Command fields and app actions.

The default mapping deliberately mirrors the real NRF24 remote
(``firmware/RemoteController/RemoteController.ino``), so "the gamepad maps 1:1
onto our remote's controls":

====================  ===========================================  ======================
Pad                   Twin                                         Real remote
====================  ===========================================  ======================
Left stick            walk forward/back (ly) + strafe (lx)         left joystick
Right stick X         turn (rx)                                    right joystick X
Right stick Y         camera tilt / zoom (also sent as ry)         (right joystick Y)
A                     ARM toggle: stand up / sit down              ARM switch (D5)
X                     MODE toggle: MANUAL <-> AUTONOMOUS           MODE switch (D4)
B                     E-STOP: disarm immediately                   ARM off
Y                     cycle camera                                 -
D-pad up/down         body height (pot2, steps of 16)              pot2 (A5)
D-pad left/right      speed level 1-5 (pot1, see SPEED_LEVEL_POT1)  pot1 (A4)
RT (analog)           turbo: pot1 -> 255 while held                pot1 turned fully up
LT (analog)           precision: halves stick inputs               -
LB                    toggle heading-hold PID                      firmware gain = 0
RB                    toggle IR beam / sensor overlay              -
BACK/VIEW             reset robot to spawn                         power cycle
START/MENU            pause menu                                   -
LS click              toggle HUD                                   -
RS click              screenshot                                   -
====================  ===========================================  ======================

Speed levels (pot1). The firmware scales gait speed by ``0.3 + 0.7 * pot1 / 255``:

=====  =====  =============
Level  pot1   speed scale
=====  =====  =============
1      0      30 %
2      64     48 %
3      128    65 %
4      191    82 %
5      255    100 % (default)
=====  =====  =============

The default is level 5 (pot1 = 255) because that is the v1 twin's default and
the value used for every AUTO result in ``results/`` (60 mm/s). AUTO speed
depends on pot1 on the real robot too, so a lower level also slows AUTO.
Turbo therefore matters when a lower level is selected.

Height (pot2): 0..255 -> stance height_min..height_max (90-130 mm on the
real robot); default 128, D-pad / PageUp/PageDown change it in steps of 16
(about 2.5 mm), with auto-repeat while held.

Sticks: the pad's radial deadzone (settings.stick_deadzone) replaces the
remote's 8 % per-axis deadband. The command values are integers -100..100,
like the int8 fields of the radio ControlPacket.

Pad disconnect mid-run: sticks, turbo and precision drop to zero at once
(like the robot's link-loss handling: stop, keep standing); ARM/MODE toggle
states are kept, and the keyboard keeps working. A ``PAD_DISCONNECTED`` action
lets the HUD show a toast.
"""
from __future__ import annotations

import enum
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .gamepad import PadState


class Action(str, enum.Enum):
    """App-level actions produced by :meth:`InputMapper.update`."""
    CYCLE_CAMERA = "cycle_camera"
    FPV = "fpv"
    TOGGLE_PID = "toggle_pid"
    TOGGLE_IR_OVERLAY = "toggle_ir_overlay"
    RESET_ROBOT = "reset_robot"
    PAUSE = "pause"
    SCREENSHOT = "screenshot"
    TOGGLE_HUD = "toggle_hud"
    TOGGLE_RECORD = "toggle_record"
    TOGGLE_FULLSCREEN = "toggle_fullscreen"
    ESTOP = "estop"
    # state-change notifications (toasts, sounds, rumble)
    ARM = "arm"
    DISARM = "disarm"
    MODE_AUTO = "mode_auto"
    MODE_MANUAL = "mode_manual"
    SPEED_CHANGED = "speed_changed"
    HEIGHT_CHANGED = "height_changed"
    PAD_CONNECTED = "pad_connected"
    PAD_DISCONNECTED = "pad_disconnected"

    def __str__(self) -> str:      # nicer logs / toasts
        return self.value


SPEED_LEVEL_POT1: Dict[int, int] = {1: 0, 2: 64, 3: 128, 4: 191, 5: 255}
DEFAULT_SPEED_LEVEL = 5
DEFAULT_POT2 = 128
HEIGHT_STEP = 16
REPEAT_DELAY_S = 0.40       # held D-pad / key: first repeat after this
REPEAT_PERIOD_S = 0.12      # then every this


def speed_scale(pot1: float) -> float:
    """Firmware gait speed scale for a pot1 value (controller.py: 0.3 + 0.7 * pot1/255)."""
    return 0.3 + 0.7 * max(0.0, min(255.0, float(pot1))) / 255.0


# ----------------------------------------------------------------------------
# help tables (controls screen, controller overlay, deck)
# ----------------------------------------------------------------------------
PAD_BINDINGS: Tuple[Tuple[str, str, str], ...] = (
    ("Left stick", "Walk forward/back + strafe", "Left joystick"),
    ("Right stick X", "Turn", "Right joystick X"),
    ("Right stick Y", "Camera tilt / zoom", "-"),
    ("A", "ARM: stand up / sit down", "ARM switch (D5)"),
    ("X", "MODE: MANUAL / AUTONOMOUS", "MODE switch (D4)"),
    ("B", "E-STOP (disarm now)", "ARM off"),
    ("Y", "Cycle camera", "-"),
    ("D-pad up/down", "Body height (pot2)", "Pot 2"),
    ("D-pad left/right", "Speed level 1-5 (pot1)", "Pot 1"),
    ("RT", "Turbo (pot1 = 255 while held)", "Pot 1"),
    ("LT", "Precision (halves sticks)", "-"),
    ("LB", "Heading PID on/off", "Firmware gain = 0"),
    ("RB", "IR beam overlay", "-"),
    ("BACK / VIEW", "Reset robot", "Power cycle"),
    ("START / MENU", "Pause menu", "-"),
    ("LS click", "Toggle HUD", "-"),
    ("RS click", "Screenshot", "-"),
)

KEY_BINDINGS: Tuple[Tuple[str, str], ...] = (
    ("W / S  (Up / Down)", "Walk forward / back"),
    ("A / D", "Strafe left / right"),
    ("Q / E  (Left / Right)", "Turn left / right"),
    ("Space", "ARM toggle"),
    ("M", "MODE toggle"),
    ("Backspace", "E-STOP"),
    ("C", "Cycle camera"),
    ("V", "First-person camera"),
    ("P", "Heading PID on/off"),
    ("I", "IR overlay"),
    ("R", "Reset robot"),
    ("Esc", "Pause menu"),
    ("H", "Toggle HUD"),
    ("PageUp / PageDown", "Body height"),
    ("+ / -", "Speed level"),
    ("Shift", "Turbo"),
    ("Ctrl", "Precision"),
    ("F9", "Record video"),
    ("F11", "Fullscreen"),
    ("F12", "Screenshot"),
)

MOUSE_BINDINGS: Tuple[Tuple[str, str], ...] = (
    ("Right-drag", "Orbit camera"),
    ("Wheel", "Zoom"),
)

# Short hints for the in-sim controller overlay (auto-hide after 15 s).
OVERLAY_HINTS: Tuple[Tuple[str, str], ...] = (
    ("A", "Arm"), ("X", "Mode"), ("B", "E-stop"), ("Y", "Camera"), ("LB", "PID"), ("RB", "IR"),
    ("D-pad", "Height / speed"), ("RT", "Turbo"), ("LT", "Precise"), ("START", "Menu"),
)


# ----------------------------------------------------------------------------
# keyboard tables (pygame key codes, built lazily so this module imports without pygame)
# ----------------------------------------------------------------------------
_KEYS: Optional[Dict[str, Any]] = None


def _keytables() -> Dict[str, Any]:
    global _KEYS
    if _KEYS is not None:
        return _KEYS
    try:
        import pygame as pg
    except Exception:          # pragma: no cover - keyboard disabled without pygame
        _KEYS = {"toggle": {}, "repeat": {}, "fwd": (), "back": (), "left": (), "right": (),
                 "turn_l": (), "turn_r": (), "turbo": (), "precise": ()}
        return _KEYS
    _KEYS = {
        "toggle": {
            pg.K_SPACE: "ARM", pg.K_m: "MODE", pg.K_BACKSPACE: "ESTOP",
            pg.K_c: Action.CYCLE_CAMERA, pg.K_v: Action.FPV, pg.K_p: Action.TOGGLE_PID,
            pg.K_i: Action.TOGGLE_IR_OVERLAY, pg.K_r: Action.RESET_ROBOT, pg.K_ESCAPE: Action.PAUSE,
            pg.K_h: Action.TOGGLE_HUD, pg.K_F11: Action.TOGGLE_FULLSCREEN, pg.K_F12: Action.SCREENSHOT,
            pg.K_F9: Action.TOGGLE_RECORD,
        },
        "repeat": {
            pg.K_PAGEUP: "HEIGHT_UP", pg.K_PAGEDOWN: "HEIGHT_DOWN",
            pg.K_PLUS: "SPEED_UP", pg.K_EQUALS: "SPEED_UP", pg.K_KP_PLUS: "SPEED_UP",
            pg.K_MINUS: "SPEED_DOWN", pg.K_KP_MINUS: "SPEED_DOWN",
        },
        "fwd": (pg.K_w, pg.K_UP), "back": (pg.K_s, pg.K_DOWN),
        "left": (pg.K_a,), "right": (pg.K_d,),
        "turn_l": (pg.K_q, pg.K_LEFT), "turn_r": (pg.K_e, pg.K_RIGHT),
        "turbo": (pg.K_LSHIFT, pg.K_RSHIFT), "precise": (pg.K_LCTRL, pg.K_RCTRL),
        "KEYDOWN": pg.KEYDOWN, "KEYUP": pg.KEYUP,
    }
    return _KEYS


def _held(keys: Any, k: int) -> bool:
    """keys may be pygame.key.get_pressed() (a ScancodeWrapper), a set of key codes or None."""
    if keys is None:
        return False
    if isinstance(keys, (set, frozenset, dict)):
        return k in keys
    try:
        return bool(keys[k])
    except (IndexError, KeyError, TypeError):
        return False


class _Repeater:
    """Rising edge fires once; holding fires again after a delay, then periodically."""

    def __init__(self, delay: float = REPEAT_DELAY_S, period: float = REPEAT_PERIOD_S) -> None:
        self.delay, self.period = delay, period
        self.was = False
        self.timer = 0.0

    def update(self, held: bool, edge: bool, dt: float) -> int:
        fires = 0
        if edge or (held and not self.was):
            fires = 1
            self.timer = self.delay
        elif held:
            self.timer -= dt
            while self.timer <= 0.0 and fires < 3:
                fires += 1
                self.timer += self.period
            if self.timer <= 0.0:
                self.timer = self.period
        self.was = held
        return fires

    def reset(self) -> None:
        self.was = False
        self.timer = 0.0


# ----------------------------------------------------------------------------
# the mapper
# ----------------------------------------------------------------------------
class InputMapper:
    """Keeps the remote's toggle states (armed, auto), speed level and height.

    ``cmd_fields, actions = mapper.update(dt, pad, keys_pressed, key_events)``

    * ``pad``: a :class:`PadState` (or None)
    * ``keys_pressed``: ``pygame.key.get_pressed()`` or a set of held key codes (or None)
    * ``key_events``: this frame's pygame KEYDOWN/KEYUP events (others are ignored); plain
      ints are treated as KEYDOWN of that key
    * ``cmd_fields``: ``dict(lx, ly, rx, ry, pot1, pot2, auto, armed)`` -> ``Command(**cmd_fields)``
    * ``actions``: list of :class:`Action`

    The simulator can force states with :meth:`set_armed` / :meth:`set_auto` (e.g. the
    AUTONOMOUS boot auto-arm) and read ``speed_level``, ``pot2``, ``turbo``, ``precision``,
    ``source`` ("pad" | "keyboard" | "none") and ``camera`` (tilt/zoom from the right stick
    Y plus accumulated mouse orbit/zoom, see :meth:`feed_mouse`).
    """

    def __init__(self, settings: Any = None, *, armed: bool = False, auto: bool = False,
                 speed_level: Optional[int] = None, pot2: Optional[int] = None) -> None:
        self.settings = settings
        self.armed = bool(armed)
        self.auto = bool(auto)
        lvl = speed_level if speed_level is not None else getattr(settings, "speed_level", DEFAULT_SPEED_LEVEL)
        try:
            lvl = int(lvl)
        except (TypeError, ValueError):
            lvl = DEFAULT_SPEED_LEVEL
        self.speed_level = max(1, min(5, lvl))
        self.pot2 = int(max(0, min(255, pot2 if pot2 is not None else DEFAULT_POT2)))
        self.turbo = 0.0
        self.precision = 0.0
        self.source = "none"
        self.pad_connected = False
        self.camera: Dict[str, float] = {"tilt": 0.0, "zoom": 0.0, "orbit_dx": 0.0, "orbit_dy": 0.0}
        self._mouse = {"orbit_dx": 0.0, "orbit_dy": 0.0, "zoom": 0.0}
        self._drag = False
        self._rep = {k: _Repeater() for k in ("DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT",
                                              "HEIGHT_UP", "HEIGHT_DOWN", "SPEED_UP", "SPEED_DOWN")}
        self._keys_down: Set[int] = set()
        self.last_fields: Dict[str, Any] = self._fields(0, 0, 0, 0)

    # -------------------------------------------------------------- state helpers
    @property
    def pot1_base(self) -> int:
        return SPEED_LEVEL_POT1[self.speed_level]

    @property
    def pot1(self) -> int:
        """Effective pot1 including turbo."""
        b = self.pot1_base
        return int(round(b + (255 - b) * max(0.0, min(1.0, self.turbo))))

    @property
    def height_frac(self) -> float:
        return self.pot2 / 255.0

    def set_armed(self, armed: bool) -> None:
        self.armed = bool(armed)

    def set_auto(self, auto: bool) -> None:
        self.auto = bool(auto)

    def set_speed_level(self, level: int) -> None:
        self.speed_level = max(1, min(5, int(level)))

    def reset(self, *, armed: bool = False, auto: Optional[bool] = None) -> None:
        """Back to boot state (robot reset). Keeps speed level/height unless told otherwise."""
        self.armed = bool(armed)
        if auto is not None:
            self.auto = bool(auto)
        self.turbo = self.precision = 0.0
        for r in self._rep.values():
            r.reset()

    def estop(self) -> List[Action]:
        acts = [Action.ESTOP]
        if self.armed:
            acts.append(Action.DISARM)
        self.armed = False
        return acts

    def feed_mouse(self, ev: Any) -> bool:
        """Optional: feed pygame mouse events; right-drag orbits, wheel zooms (see ``camera``)."""
        try:
            import pygame as pg
        except Exception:      # pragma: no cover
            return False
        t = getattr(ev, "type", None)
        if t == pg.MOUSEBUTTONDOWN and getattr(ev, "button", 0) == 3:
            self._drag = True
            return True
        if t == pg.MOUSEBUTTONUP and getattr(ev, "button", 0) == 3:
            self._drag = False
            return True
        if t == pg.MOUSEMOTION and self._drag:
            dx, dy = ev.rel
            self._mouse["orbit_dx"] += dx
            self._mouse["orbit_dy"] += dy
            return True
        if t == pg.MOUSEWHEEL:
            self._mouse["zoom"] += float(getattr(ev, "y", 0))
            return True
        return False

    def _fields(self, lx, ly, rx, ry) -> Dict[str, Any]:
        return {"lx": int(lx), "ly": int(ly), "rx": int(rx), "ry": int(ry), "pot1": self.pot1,
                "pot2": int(self.pot2), "auto": bool(self.auto), "armed": bool(self.armed)}

    # -------------------------------------------------------------- main update
    def update(self, dt: float, pad: Optional[PadState] = None, keys_pressed: Any = None,
               key_events: Iterable[Any] = ()) -> Tuple[Dict[str, Any], List[Action]]:
        kt = _keytables()
        dt = max(0.0, min(float(dt or 0.0), 0.25))
        actions: List[Action] = []
        connected = bool(pad is not None and pad.connected)

        # ---------- hot-plug ----------
        if pad is not None and pad.hotplug == "connected":
            actions.append(Action.PAD_CONNECTED)
        if (pad is not None and pad.hotplug == "disconnected") or (self.pad_connected and not connected):
            if Action.PAD_DISCONNECTED not in actions:
                actions.append(Action.PAD_DISCONNECTED)
            for k in ("DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT"):
                self._rep[k].reset()
        self.pad_connected = connected
        pressed: Set[str] = set(pad.pressed) if connected else set()
        held_btn = pad.buttons if connected else {}

        # ---------- keyboard events (rising edges, no OS auto-repeat) ----------
        key_toggles: List[Any] = []
        key_edges: Set[str] = set()
        for ev in key_events or ():
            if isinstance(ev, int):
                etype, key = kt.get("KEYDOWN"), ev
            else:
                etype, key = getattr(ev, "type", None), getattr(ev, "key", None)
            if key is None:
                continue
            if etype == kt.get("KEYDOWN"):
                if key in self._keys_down and not isinstance(ev, int):
                    continue                       # OS key repeat
                self._keys_down.add(key)
                if key in kt["toggle"]:
                    key_toggles.append(kt["toggle"][key])
                if key in kt["repeat"]:
                    key_edges.add(kt["repeat"][key])
            elif etype == kt.get("KEYUP"):
                self._keys_down.discard(key)
        if keys_pressed is not None:              # recover from missed KEYUPs (focus loss)
            self._keys_down = {k for k in self._keys_down if _held(keys_pressed, k)}

        # ---------- toggles: E-STOP wins over ARM in the same frame ----------
        estop = "B" in pressed or "ESTOP" in key_toggles
        if estop:
            actions.extend(self.estop())
        elif "A" in pressed or "ARM" in key_toggles:
            self.armed = not self.armed
            actions.append(Action.ARM if self.armed else Action.DISARM)
        if "X" in pressed or "MODE" in key_toggles:
            self.auto = not self.auto
            actions.append(Action.MODE_AUTO if self.auto else Action.MODE_MANUAL)

        pad_actions = {"Y": Action.CYCLE_CAMERA, "LB": Action.TOGGLE_PID, "RB": Action.TOGGLE_IR_OVERLAY,
                       "BACK": Action.RESET_ROBOT, "START": Action.PAUSE, "LS": Action.TOGGLE_HUD,
                       "RS": Action.SCREENSHOT}
        for b, a in pad_actions.items():
            if b in pressed:
                actions.append(a)
        for t in key_toggles:
            if isinstance(t, Action) and t not in actions:
                actions.append(t)

        # ---------- D-pad / keys with auto-repeat ----------
        def rep(name: str, held: bool, edge: bool) -> int:
            return self._rep[name].update(held, edge, dt)

        dh = (rep("DPAD_UP", bool(held_btn.get("DPAD_UP")), "DPAD_UP" in pressed)
              - rep("DPAD_DOWN", bool(held_btn.get("DPAD_DOWN")), "DPAD_DOWN" in pressed)
              + rep("HEIGHT_UP", self._key_group_held(keys_pressed, "HEIGHT_UP"), "HEIGHT_UP" in key_edges)
              - rep("HEIGHT_DOWN", self._key_group_held(keys_pressed, "HEIGHT_DOWN"), "HEIGHT_DOWN" in key_edges))
        ds = (rep("DPAD_RIGHT", bool(held_btn.get("DPAD_RIGHT")), "DPAD_RIGHT" in pressed)
              - rep("DPAD_LEFT", bool(held_btn.get("DPAD_LEFT")), "DPAD_LEFT" in pressed)
              + rep("SPEED_UP", self._key_group_held(keys_pressed, "SPEED_UP"), "SPEED_UP" in key_edges)
              - rep("SPEED_DOWN", self._key_group_held(keys_pressed, "SPEED_DOWN"), "SPEED_DOWN" in key_edges))
        if dh:
            new = max(0, min(255, self.pot2 + HEIGHT_STEP * dh))
            if new != self.pot2:
                self.pot2 = new
                actions.append(Action.HEIGHT_CHANGED)
        if ds:
            new = max(1, min(5, self.speed_level + ds))
            if new != self.speed_level:
                self.speed_level = new
                actions.append(Action.SPEED_CHANGED)

        # ---------- analog: sticks, turbo, precision ----------
        if connected:
            plx, ply, prx, pry = pad.lx, pad.ly, pad.rx, pad.ry
            plt, prt = pad.lt, pad.rt
        else:                                       # link-loss style: zero everything analog
            plx = ply = prx = pry = plt = prt = 0.0

        def kgrp(name):
            return any(_held(keys_pressed, k) for k in kt.get(name, ()))

        klx = (1.0 if kgrp("right") else 0.0) - (1.0 if kgrp("left") else 0.0)
        kly = (1.0 if kgrp("fwd") else 0.0) - (1.0 if kgrp("back") else 0.0)
        krx = (1.0 if kgrp("turn_r") else 0.0) - (1.0 if kgrp("turn_l") else 0.0)
        self.turbo = max(prt, 1.0 if kgrp("turbo") else 0.0)
        self.precision = max(plt, 1.0 if kgrp("precise") else 0.0)

        def pick(p, k):                             # pad and keyboard combined: larger wins
            return p if abs(p) >= abs(k) else k

        lx, ly, rx = pick(plx, klx), pick(ply, kly), pick(prx, krx)
        scale = 1.0 - 0.5 * max(0.0, min(1.0, self.precision))

        def to_cmd(v):
            return int(round(max(-1.0, min(1.0, v * scale)) * 100))

        ry_cmd = int(round(max(-1.0, min(1.0, pry)) * 100))
        if connected and (pad.any_input(0.2) or pressed):
            self.source = "pad"
        elif klx or kly or krx or key_toggles or key_edges:
            self.source = "keyboard"
        elif not connected and self.source == "pad":
            self.source = "none"

        inv = -1.0 if bool(getattr(self.settings, "invert_camera_y", False)) else 1.0
        self.camera = {"tilt": pry * inv, "zoom": self._mouse["zoom"],
                       "orbit_dx": self._mouse["orbit_dx"], "orbit_dy": self._mouse["orbit_dy"]}
        self._mouse = {"orbit_dx": 0.0, "orbit_dy": 0.0, "zoom": 0.0}

        fields = self._fields(to_cmd(lx), to_cmd(ly), to_cmd(rx), ry_cmd)
        self.last_fields = fields
        return fields, actions

    def _key_group_held(self, keys_pressed: Any, name: str) -> bool:
        kt = _keytables()
        return any(_held(keys_pressed, k) for k, v in kt["repeat"].items() if v == name)

    def command(self, fields: Optional[Dict[str, Any]] = None):
        """Convenience: a controller.Command from the given fields, or from the last sticks plus
        the current toggle/pot state (so set_armed()/reset() are reflected immediately)."""
        from ..controller import Command
        if fields is None:
            fields = dict(self.last_fields, pot1=self.pot1, pot2=int(self.pot2), auto=bool(self.auto),
                          armed=bool(self.armed))
        return Command(**fields)


# ----------------------------------------------------------------------------
# menu navigation helper (menus, pause menu, settings)
# ----------------------------------------------------------------------------
class MenuNav:
    """Turns pad + keyboard into menu navigation with auto-repeat.

    ``nav = MenuNav(); for cmd in nav.update(dt, pad, key_events): ...`` where cmd is one of
    "up", "down", "left", "right", "accept", "back", "start", "prev_tab", "next_tab".
    D-pad and left stick (threshold with hysteresis) both navigate; A accept, B back,
    START start, LB/RB tabs. Keyboard: arrows, Enter/Space, Esc/Backspace, Tab.
    """

    def __init__(self, threshold: float = 0.55, release: float = 0.35,
                 delay: float = 0.38, period: float = 0.11) -> None:
        self.threshold, self.release_th = threshold, release
        self._rep = {d: _Repeater(delay, period) for d in ("up", "down", "left", "right")}
        self._stick = {d: False for d in self._rep}

    def update(self, dt: float, pad: Optional[PadState] = None, key_events: Iterable[Any] = ()) -> List[str]:
        out: List[str] = []
        connected = bool(pad is not None and pad.connected)
        held = {d: False for d in self._rep}
        edge = {d: False for d in self._rep}
        if connected:
            for d, b in (("up", "DPAD_UP"), ("down", "DPAD_DOWN"), ("left", "DPAD_LEFT"), ("right", "DPAD_RIGHT")):
                held[d] = bool(pad.buttons.get(b))
                edge[d] = b in pad.pressed
            vals = {"up": pad.ly, "down": -pad.ly, "right": pad.lx, "left": -pad.lx}
            for d, v in vals.items():
                th = self.release_th if self._stick[d] else self.threshold
                self._stick[d] = v > th
                held[d] = held[d] or self._stick[d]
            for b, cmd in (("A", "accept"), ("B", "back"), ("START", "start"), ("LB", "prev_tab"), ("RB", "next_tab")):
                if b in pad.pressed:
                    out.append(cmd)
        else:
            self._stick = {d: False for d in self._rep}
        try:
            import pygame as pg
            kmap = {pg.K_UP: "up", pg.K_DOWN: "down", pg.K_LEFT: "left", pg.K_RIGHT: "right",
                    pg.K_RETURN: "accept", pg.K_KP_ENTER: "accept", pg.K_SPACE: "accept",
                    pg.K_ESCAPE: "back", pg.K_BACKSPACE: "back", pg.K_TAB: "next_tab"}
            kd = pg.KEYDOWN
        except Exception:      # pragma: no cover
            kmap, kd = {}, None
        for ev in key_events or ():
            if getattr(ev, "type", None) == kd and getattr(ev, "key", None) in kmap:
                c = kmap[ev.key]
                if c in self._rep:
                    out.append(c)                  # OS key repeat drives keyboard repeats
                elif c not in out:
                    out.append(c)
        dirs = []
        for d, r in self._rep.items():
            n = r.update(held[d], edge[d], dt)
            dirs.extend([d] * min(n, 1))
        return dirs + out
