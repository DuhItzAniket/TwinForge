"""Direct XInput backend (ctypes, no pygame needed).

Used by :class:`hexapod_twin.input.gamepad.GamepadManager` when pygame/SDL is
unavailable or SDL sees no pad while XInput does. XInput only knows
"Xbox-compatible" pads (the RedGear dongle in X-input mode enumerates as
"Xbox 360 Controller for Windows", VID_045E PID_028E). Pads in D-input mode are
invisible here; SDL's DirectInput driver handles them.

XInput works without window focus, so this backend also keeps working when
the app is in the background.

Everything is safe to import on any OS; on non-Windows ``XInput().available``
is simply False.
"""
from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

ERROR_SUCCESS = 0
ERROR_DEVICE_NOT_CONNECTED = 1167
MAX_SLOTS = 4

# wButtons bit masks (XInput.h). GUIDE is only reported by XInputGetStateEx (ordinal 100).
BUTTON_BITS: Dict[str, int] = {
    "DPAD_UP": 0x0001, "DPAD_DOWN": 0x0002, "DPAD_LEFT": 0x0004, "DPAD_RIGHT": 0x0008,
    "START": 0x0010, "BACK": 0x0020, "LS": 0x0040, "RS": 0x0080,
    "LB": 0x0100, "RB": 0x0200, "GUIDE": 0x0400,
    "A": 0x1000, "B": 0x2000, "X": 0x4000, "Y": 0x8000,
}

BATTERY_TYPES = {0: "disconnected", 1: "wired", 2: "alkaline", 3: "nimh", 0xFF: "unknown"}
BATTERY_LEVELS = {0: "empty", 1: "low", 2: "medium", 3: "full"}


class XINPUT_GAMEPAD(ctypes.Structure):
    _fields_ = [("wButtons", ctypes.c_ushort), ("bLeftTrigger", ctypes.c_ubyte),
                ("bRightTrigger", ctypes.c_ubyte), ("sThumbLX", ctypes.c_short),
                ("sThumbLY", ctypes.c_short), ("sThumbRX", ctypes.c_short),
                ("sThumbRY", ctypes.c_short)]


class XINPUT_STATE(ctypes.Structure):
    _fields_ = [("dwPacketNumber", ctypes.c_uint32), ("Gamepad", XINPUT_GAMEPAD)]


class XINPUT_VIBRATION(ctypes.Structure):
    _fields_ = [("wLeftMotorSpeed", ctypes.c_ushort), ("wRightMotorSpeed", ctypes.c_ushort)]


class XINPUT_BATTERY_INFORMATION(ctypes.Structure):
    _fields_ = [("BatteryType", ctypes.c_ubyte), ("BatteryLevel", ctypes.c_ubyte)]


@dataclass
class XInputPadState:
    """Normalised state of one XInput slot. Sticks -1..1 (+y = UP, XInput convention), triggers 0..1."""
    slot: int
    packet: int = 0
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: Dict[str, bool] = field(default_factory=dict)
    raw_buttons: int = 0


def _axis(v: int) -> float:
    return max(-1.0, v / 32767.0)


class XInput:
    """Thin ctypes wrapper. Tries xinput1_4 (Win8+), then xinput1_3, then xinput9_1_0."""

    DLL_NAMES = ("xinput1_4", "xinput1_3", "xinput9_1_0")

    def __init__(self) -> None:
        self.dll = None
        self.dll_name = ""
        self._get_state = None
        self._get_state_ex = None
        self._set_state = None
        self._battery = None
        self.error = ""
        if sys.platform != "win32":
            self.error = "XInput is Windows-only"
            return
        for name in self.DLL_NAMES:
            try:
                self.dll = ctypes.WinDLL(name)
                self.dll_name = name
                break
            except OSError as e:          # pragma: no cover - depends on the OS
                self.error = str(e)
        if self.dll is None:
            return
        self.error = ""
        proto_state = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(XINPUT_STATE))
        self._get_state = proto_state(("XInputGetState", self.dll))
        try:      # undocumented ordinal 100 = XInputGetStateEx: same struct, also reports GUIDE
            self._get_state_ex = proto_state((100, self.dll))
        except (AttributeError, OSError):
            self._get_state_ex = None
        proto_vib = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(XINPUT_VIBRATION))
        self._set_state = proto_vib(("XInputSetState", self.dll))
        try:
            proto_bat = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_uint32, ctypes.c_ubyte,
                                           ctypes.POINTER(XINPUT_BATTERY_INFORMATION))
            self._battery = proto_bat(("XInputGetBatteryInformation", self.dll))
        except (AttributeError, OSError):
            self._battery = None

    @property
    def available(self) -> bool:
        return self._get_state is not None

    # ------------------------------------------------------------------
    def get_state(self, slot: int) -> Optional[XInputPadState]:
        """State of one slot (0..3) or None if nothing is connected there. Never raises."""
        if not self.available or not (0 <= slot < MAX_SLOTS):
            return None
        st = XINPUT_STATE()
        fn = self._get_state_ex or self._get_state
        try:
            res = fn(slot, ctypes.byref(st))
            # retry with the documented call only if the undocumented one failed for another
            # reason (an empty slot is the common case and is slow-ish: do not query it twice)
            if res not in (ERROR_SUCCESS, ERROR_DEVICE_NOT_CONNECTED) and fn is self._get_state_ex:
                res = self._get_state(slot, ctypes.byref(st))
        except OSError:
            return None
        if res != ERROR_SUCCESS:
            return None
        g = st.Gamepad
        b = int(g.wButtons)
        return XInputPadState(
            slot=slot, packet=int(st.dwPacketNumber),
            lx=_axis(g.sThumbLX), ly=_axis(g.sThumbLY), rx=_axis(g.sThumbRX), ry=_axis(g.sThumbRY),
            lt=g.bLeftTrigger / 255.0, rt=g.bRightTrigger / 255.0,
            buttons={k: bool(b & m) for k, m in BUTTON_BITS.items()}, raw_buttons=b)

    def connected_slots(self) -> List[int]:
        return [i for i in range(MAX_SLOTS) if self.get_state(i) is not None]

    def set_vibration(self, slot: int, low: float, high: float) -> bool:
        """low = left (big, low-frequency) motor, high = right (small) motor, 0..1."""
        if self._set_state is None:
            return False
        v = XINPUT_VIBRATION(int(max(0.0, min(1.0, low)) * 65535), int(max(0.0, min(1.0, high)) * 65535))
        try:
            return self._set_state(slot, ctypes.byref(v)) == ERROR_SUCCESS
        except OSError:
            return False

    def battery(self, slot: int) -> Optional[str]:
        """'wired', 'alkaline/medium', ... or None if unknown."""
        if self._battery is None:
            return None
        info = XINPUT_BATTERY_INFORMATION()
        try:
            if self._battery(slot, 0, ctypes.byref(info)) != ERROR_SUCCESS:   # 0 = BATTERY_DEVTYPE_GAMEPAD
                return None
        except OSError:
            return None
        t = BATTERY_TYPES.get(info.BatteryType, "unknown")
        if t in ("wired", "disconnected", "unknown"):
            return t
        return f"{t}/{BATTERY_LEVELS.get(info.BatteryLevel, '?')}"


_SHARED: Optional[XInput] = None


def shared() -> XInput:
    """Process-wide XInput instance (loading the DLL once)."""
    global _SHARED
    if _SHARED is None:
        _SHARED = XInput()
    return _SHARED


def scan(timeout_note: bool = False) -> Dict:
    """Quick slot scan for diagnostics: {'available', 'dll', 'slots': [bool]*4, 'elapsed_ms'}."""
    x = shared()
    t0 = time.perf_counter()
    slots = [x.get_state(i) is not None for i in range(MAX_SLOTS)] if x.available else [False] * MAX_SLOTS
    return {"available": x.available, "dll": x.dll_name, "slots": slots,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2), "error": x.error}
