"""Tests for hexapod_twin.input (gamepad abstraction, bindings, XInput, doctor).

None of these depend on a physical controller: mapping tests use synthetic PadState
sequences, the end-to-end tests attach SDL virtual pads (SDL_JoystickAttachVirtualEx on
pygame-ce's own SDL2 through ctypes) and filter by name, so a real pad that happens to
be plugged in is ignored.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hexapod_twin.input import (BUTTONS, Action, GamepadManager, InputMapper, MenuNav, PadState,  # noqa: E402
                                RawLayout, SPEED_LEVEL_POT1, describe_guid, generic_layout, radial_deadzone,
                                trigger_curve)
from hexapod_twin.input import gamepad as gp  # noqa: E402
from hexapod_twin.input import doctor  # noqa: E402
from hexapod_twin.input import xinput  # noqa: E402
from hexapod_twin.controller import Command  # noqa: E402


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
class PadSeq:
    """Builds PadState frames with correct held/pressed/released sets."""

    def __init__(self):
        self.prev = {b: False for b in BUTTONS}

    def frame(self, held=(), connected=True, hotplug="", **axes):
        buttons = {b: (b in held) for b in BUTTONS}
        pressed = {b for b in BUTTONS if buttons[b] and not self.prev[b]}
        released = {b for b in BUTTONS if self.prev[b] and not buttons[b]}
        self.prev = buttons if connected else {b: False for b in BUTTONS}
        if not connected:
            return PadState(connected=False, hotplug=hotplug)
        return PadState(connected=True, name="Synthetic", backend="sdl-gamecontroller", buttons=buttons,
                        pressed=pressed, released=released, hotplug=hotplug, **axes)


def tap(mapper, seq, button, dt=0.02):
    """Press and release a button over two frames; returns actions of the press frame."""
    _, acts = mapper.update(dt, seq.frame(held=(button,)))
    mapper.update(dt, seq.frame())
    return acts


@pytest.fixture
def pg():
    pygame = pytest.importorskip("pygame")
    pygame.joystick.init()
    return pygame


def K(name):
    import pygame
    return getattr(pygame, name)


def keydown(key):
    import pygame
    return pygame.event.Event(pygame.KEYDOWN, key=key, mod=0, unicode="", scancode=0)


def keyup(key):
    import pygame
    return pygame.event.Event(pygame.KEYUP, key=key, mod=0, unicode="", scancode=0)


# ----------------------------------------------------------------------------
# shaping
# ----------------------------------------------------------------------------
def test_radial_deadzone_and_expo():
    assert radial_deadzone(0.1, 0.05, 0.12) == (0.0, 0.0)             # inside the circle
    x, y = radial_deadzone(0.13, 0.0, 0.12)
    assert 0.0 < x < 0.03 and y == 0.0                                 # no jump at the edge
    x, y = radial_deadzone(1.0, 0.0, 0.12)
    assert x == pytest.approx(1.0)
    x, y = radial_deadzone(0.7, 0.7, 0.12)                              # direction preserved
    assert x == pytest.approx(y) and math.hypot(x, y) <= 1.0 + 1e-9
    lin, _ = radial_deadzone(0.5, 0.0, 0.12, expo=0.0)
    ex, _ = radial_deadzone(0.5, 0.0, 0.12, expo=0.5)
    assert ex < lin                                                     # expo softens the centre
    assert radial_deadzone(-1.0, 0.0, 0.12, expo=0.5)[0] == pytest.approx(-1.0)


def test_trigger_curve():
    assert trigger_curve(0.03) == 0.0
    assert trigger_curve(1.0) == 1.0
    assert 0.4 < trigger_curve(0.5) < 0.6


# ----------------------------------------------------------------------------
# mapper: toggles, E-STOP, levels, analog, disconnect
# ----------------------------------------------------------------------------
def test_defaults_match_v1_twin_and_command():
    m = InputMapper()
    f, acts = m.update(0.02, PadState())
    assert f == {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "pot1": 255, "pot2": 128, "auto": False, "armed": False}
    assert acts == []
    cmd = Command(**f)                         # feeds straight into controller.Command
    assert cmd.pot1 == 255 and cmd.link is True


def test_arm_and_mode_toggles():
    m, s = InputMapper(), PadSeq()
    _, acts = m.update(0.02, s.frame(held=("A",)))
    assert acts == [Action.ARM] and m.armed
    for _ in range(20):                               # holding A does not re-toggle
        _, acts = m.update(0.02, s.frame(held=("A",)))
        assert acts == []
    m.update(0.02, s.frame())
    assert m.armed
    assert tap(m, s, "A") == [Action.DISARM] and not m.armed
    assert tap(m, s, "X") == [Action.MODE_AUTO] and m.auto
    assert tap(m, s, "X") == [Action.MODE_MANUAL] and not m.auto
    f, _ = m.update(0.02, s.frame())
    assert f["armed"] is False and f["auto"] is False


def test_estop_disarms_and_beats_arm():
    m, s = InputMapper(), PadSeq()
    tap(m, s, "A")
    tap(m, s, "X")
    assert m.armed and m.auto
    acts = tap(m, s, "B")
    assert Action.ESTOP in acts and Action.DISARM in acts
    assert not m.armed and m.auto                 # like the real remote: MODE switch unchanged
    _, acts = m.update(0.02, s.frame(held=("A", "B")))   # A and B in the same frame
    assert not m.armed and Action.ARM not in acts and Action.ESTOP in acts
    m.update(0.02, s.frame())
    f, _ = m.update(0.02, s.frame())
    assert f["armed"] is False


def test_app_actions_from_pad():
    m, s = InputMapper(), PadSeq()
    expect = {"Y": Action.CYCLE_CAMERA, "LB": Action.TOGGLE_PID, "RB": Action.TOGGLE_IR_OVERLAY,
              "BACK": Action.RESET_ROBOT, "START": Action.PAUSE, "LS": Action.TOGGLE_HUD, "RS": Action.SCREENSHOT}
    for b, a in expect.items():
        assert tap(m, s, b) == [a], b
    assert not m.armed and not m.auto


def test_speed_levels_and_limits():
    m, s = InputMapper(), PadSeq()
    assert m.speed_level == 5 and m.pot1 == 255
    assert tap(m, s, "DPAD_RIGHT") == []           # already at max: no change, no action
    seen = []
    for _ in range(8):
        acts = tap(m, s, "DPAD_LEFT")
        seen.append((m.speed_level, m.pot1, Action.SPEED_CHANGED in acts))
    assert seen[:4] == [(4, 191, True), (3, 128, True), (2, 64, True), (1, 0, True)]
    assert all(x == (1, 0, False) for x in seen[4:])            # clamped at level 1
    for lvl, pot in SPEED_LEVEL_POT1.items():
        m.set_speed_level(lvl)
        f, _ = m.update(0.02, s.frame())
        assert f["pot1"] == pot
    assert SPEED_LEVEL_POT1 == {1: 0, 2: 64, 3: 128, 4: 191, 5: 255}


def test_height_steps_and_limits():
    m, s = InputMapper(), PadSeq()
    assert m.pot2 == 128
    acts = tap(m, s, "DPAD_UP")
    assert m.pot2 == 144 and Action.HEIGHT_CHANGED in acts
    for _ in range(20):
        tap(m, s, "DPAD_UP")
    assert m.pot2 == 255
    assert tap(m, s, "DPAD_UP") == []
    for _ in range(30):
        tap(m, s, "DPAD_DOWN")
    assert m.pot2 == 0
    f, _ = m.update(0.02, s.frame())
    assert f["pot2"] == 0


def test_dpad_auto_repeat():
    m, s = InputMapper(pot2=0), PadSeq()
    t, dt = 0.0, 0.02
    while t < 1.0 - 1e-9:
        m.update(dt, s.frame(held=("DPAD_UP",)))
        t += dt
    steps = m.pot2 // 16
    # first step at once, then after 0.40 s every 0.12 s -> 1 + 5 or 6 in one second
    assert 6 <= steps <= 7, steps
    m.update(dt, s.frame())
    before = m.pot2
    for _ in range(20):
        m.update(dt, s.frame())
    assert m.pot2 == before                         # release stops repeating


def test_sticks_precision_turbo():
    m, s = InputMapper(), PadSeq()
    f, _ = m.update(0.02, s.frame(ly=1.0, lx=-0.5, rx=0.25, ry=-1.0))
    assert (f["ly"], f["lx"], f["rx"], f["ry"]) == (100, -50, 25, -100)
    f, _ = m.update(0.02, s.frame(ly=1.0, lt=1.0))                 # precision halves sticks
    assert f["ly"] == 50
    f, _ = m.update(0.02, s.frame(ly=1.0, lt=0.5))
    assert f["ly"] == 75
    m.set_speed_level(2)
    f, _ = m.update(0.02, s.frame(rt=1.0))                         # turbo -> pot1 255
    assert f["pot1"] == 255
    f, _ = m.update(0.02, s.frame(rt=0.5))
    assert 64 < f["pot1"] < 255
    f, _ = m.update(0.02, s.frame())
    assert f["pot1"] == 64                                          # back to the level


def test_disconnect_zeroes_sticks_keeps_toggles():
    m, s = InputMapper(), PadSeq()
    tap(m, s, "A")
    f, _ = m.update(0.02, s.frame(ly=1.0, rx=0.6, rt=1.0, lt=1.0))
    assert f["ly"] == 50 and f["armed"]
    f, acts = m.update(0.02, s.frame(connected=False, hotplug="disconnected"))
    assert (f["lx"], f["ly"], f["rx"], f["ry"]) == (0, 0, 0, 0)
    assert f["pot1"] == 255 and m.turbo == 0.0 and m.precision == 0.0
    assert acts == [Action.PAD_DISCONNECTED]
    assert f["armed"] is True                     # robot keeps standing (link-loss style stop)
    f, acts = m.update(0.02, s.frame(connected=False))
    assert acts == [] and f["ly"] == 0
    f, acts = m.update(0.02, s.frame(hotplug="connected", ly=0.5))
    assert acts == [Action.PAD_CONNECTED] and f["ly"] == 50
    # disconnect without a hotplug flag (pad=None) is also handled
    f, acts = m.update(0.02, None)
    assert acts == [Action.PAD_DISCONNECTED] and f["ly"] == 0


def test_set_state_from_sim():
    m = InputMapper()
    m.set_armed(True)
    m.set_auto(True)
    f, _ = m.update(0.02, None)
    assert f["armed"] and f["auto"]
    m.reset()
    assert not m.armed and m.auto
    assert m.command().armed is False


# ----------------------------------------------------------------------------
# keyboard fallback
# ----------------------------------------------------------------------------
def test_keyboard_sticks(pg):
    m = InputMapper()
    f, _ = m.update(0.02, None, {K("K_w")})
    assert f["ly"] == 100 and f["lx"] == 0
    f, _ = m.update(0.02, None, {K("K_s"), K("K_d")})
    assert f["ly"] == -100 and f["lx"] == 100
    f, _ = m.update(0.02, None, {K("K_a"), K("K_q")})
    assert f["lx"] == -100 and f["rx"] == -100
    f, _ = m.update(0.02, None, {K("K_e")})
    assert f["rx"] == 100
    f, _ = m.update(0.02, None, {K("K_w"), K("K_LCTRL")})
    assert f["ly"] == 50
    m.set_speed_level(1)
    f, _ = m.update(0.02, None, {K("K_LSHIFT")})
    assert f["pot1"] == 255
    f, _ = m.update(0.02, None, set())
    assert f["ly"] == 0 and f["pot1"] == 0
    assert m.source == "keyboard"


def test_keyboard_toggles_and_actions(pg):
    m = InputMapper()
    table = [("K_SPACE", Action.ARM), ("K_m", Action.MODE_AUTO), ("K_c", Action.CYCLE_CAMERA),
             ("K_v", Action.FPV), ("K_p", Action.TOGGLE_PID), ("K_i", Action.TOGGLE_IR_OVERLAY),
             ("K_r", Action.RESET_ROBOT), ("K_ESCAPE", Action.PAUSE), ("K_h", Action.TOGGLE_HUD),
             ("K_F11", Action.TOGGLE_FULLSCREEN), ("K_F12", Action.SCREENSHOT), ("K_F9", Action.TOGGLE_RECORD)]
    for name, act in table:
        _, acts = m.update(0.02, None, {K(name)}, [keydown(K(name))])
        assert act in acts, name
        m.update(0.02, None, set(), [keyup(K(name))])
    assert m.armed and m.auto
    _, acts = m.update(0.02, None, {K("K_BACKSPACE")}, [keydown(K("K_BACKSPACE"))])
    assert Action.ESTOP in acts and Action.DISARM in acts and not m.armed
    m.update(0.02, None, set(), [keyup(K("K_BACKSPACE"))])


def test_keyboard_os_repeat_ignored(pg):
    m = InputMapper()
    sp = K("K_SPACE")
    m.update(0.02, None, {sp}, [keydown(sp)])
    m.update(0.02, None, {sp}, [keydown(sp)])          # OS auto-repeat KEYDOWN
    m.update(0.02, None, {sp}, [keydown(sp)])
    assert m.armed                                     # toggled once, not three times
    m.update(0.02, None, set(), [keyup(sp)])
    m.update(0.02, None, {sp}, [keydown(sp)])
    assert not m.armed


def test_keyboard_height_speed_with_repeat(pg):
    m = InputMapper()
    pu, minus = K("K_PAGEUP"), K("K_MINUS")
    _, acts = m.update(0.02, None, {pu}, [keydown(pu)])
    assert m.pot2 == 144 and Action.HEIGHT_CHANGED in acts
    for _ in range(50):                                # held 1 s -> auto-repeat
        m.update(0.02, None, {pu}, [])
    assert m.pot2 > 200
    m.update(0.02, None, set(), [keyup(pu)])
    _, acts = m.update(0.02, None, {minus}, [keydown(minus)])
    assert m.speed_level == 4 and Action.SPEED_CHANGED in acts
    m.update(0.02, None, set(), [keyup(minus)])
    m.update(0.02, None, {K("K_KP_PLUS")}, [keydown(K("K_KP_PLUS"))])
    assert m.speed_level == 5


def test_keyboard_and_pad_combined(pg):
    m, s = InputMapper(), PadSeq()
    f, _ = m.update(0.02, s.frame(ly=0.3), {K("K_w")})
    assert f["ly"] == 100                              # larger magnitude wins
    f, _ = m.update(0.02, s.frame(ly=-0.8), {K("K_w")})
    assert f["ly"] == 100
    f, _ = m.update(0.02, s.frame(rx=0.4), set())
    assert f["rx"] == 40 and m.source == "pad"


def test_get_pressed_wrapper_supported(pg):
    """keys_pressed may be pygame.key.get_pressed()-like (indexable by key code)."""
    class FakePressed:
        def __init__(self, held):
            self.held = held

        def __getitem__(self, k):
            return k in self.held
    m = InputMapper()
    f, _ = m.update(0.02, None, FakePressed({K("K_w")}))
    assert f["ly"] == 100


def test_menu_nav(pg):
    nav, s = MenuNav(), PadSeq()
    assert nav.update(0.02, s.frame(held=("DPAD_DOWN",))) == ["down"]
    assert nav.update(0.02, s.frame(held=("DPAD_DOWN",))) == []
    out = []
    for _ in range(40):                               # 0.8 s held -> repeats
        out += nav.update(0.02, s.frame(held=("DPAD_DOWN",)))
    assert out.count("down") >= 3
    nav.update(0.02, s.frame())
    assert nav.update(0.02, s.frame(held=("A",))) == ["accept"]
    assert nav.update(0.02, s.frame(held=("B",))) == ["back"]
    assert nav.update(0.02, s.frame(ly=0.9)) == ["up"]                # stick navigates too
    assert nav.update(0.02, s.frame(ly=0.4)) == []                     # hysteresis: still held
    assert nav.update(0.02, s.frame()) == []
    assert nav.update(0.02, None, [keydown(K("K_RETURN"))]) == ["accept"]


# ----------------------------------------------------------------------------
# generic D-input layouts, overrides
# ----------------------------------------------------------------------------
def test_generic_layout_variants():
    lay = generic_layout(4, 12, 1, [0, 0, 0, 0])            # typical D-input pad
    assert lay.axes["rx"]["axis"] == 2 and lay.axes["ry"]["axis"] == 3
    assert lay.buttons["X"] == {"button": 0} and lay.buttons["A"] == {"button": 1}
    assert lay.triggers["lt"] == {"button": 6} and lay.buttons["DPAD_UP"] == {"hat": 0, "dir": "up"}
    lay = generic_layout(6, 11, 1, [0, 0, -1, 0, 0, -1])     # Xbox-like raw layout
    assert lay.axes["rx"]["axis"] == 3 and lay.axes["ry"]["axis"] == 4
    assert lay.triggers["lt"]["axis"] == 2 and lay.triggers["rt"]["axis"] == 5
    assert lay.buttons["A"] == {"button": 0}                 # A B X Y order
    lay = generic_layout(5, 10, 1, [0, 0, 0, 0, 0])           # DirectInput Xbox: combined Z
    assert "zcombined" in lay.name and lay.axes["rx"]["axis"] == 3
    lx, ly, rx, ry, lt, rt, b = lay.evaluate([0, -1.0, 0.6, 0, 0], [False] * 10, [(0, 0)])
    assert ly == 1.0 and lt == pytest.approx(0.6) and rt == 0.0
    lx, ly, rx, ry, lt, rt, b = lay.evaluate([0, 0, -0.8, 0, 0], [True] + [False] * 9, [(-1, 0)])
    assert rt == pytest.approx(0.8) and lt == 0.0 and b["A"] and b["DPAD_LEFT"]


def test_overrides_roundtrip(tmp_path):
    p = tmp_path / "gamepad_map.json"
    assert gp.load_overrides(p) == {}
    p.write_text("{not json", encoding="utf-8")
    assert gp.load_overrides(p) == {}                         # corrupt file never raises
    lay = generic_layout(4, 12, 1)
    lay.buttons["A"] = {"button": 2}
    gp.save_override("abc123", "Test Pad", lay, p)
    ov = gp.load_overrides(p)
    assert ov["abc123"]["name"] == "Test Pad"
    lay2 = RawLayout.from_dict(ov["abc123"]["layout"])
    assert lay2.buttons["A"] == {"button": 2} and lay2.source == "user"
    assert gp.remove_override("abc123", p) and gp.load_overrides(p) == {}


def test_describe_guid_real_pad():
    d = describe_guid("03008d705e0400008e02000000007200")   # the RedGear dongle in X-input mode
    assert d["vendor"] == 0x045E and d["product"] == 0x028E and d["kind"] == "XInput"
    assert describe_guid("garbage")["vendor"] is None


def test_sdl_hints_set_on_import():
    assert os.environ.get("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS") == "1"
    assert os.environ.get("SDL_XINPUT_ENABLED") == "1"


def test_package_import_is_light():
    """Importing the input package must not import pygame or need a display."""
    code = "import sys; import hexapod_twin.input as i; print('pygame' in sys.modules, i.SDL_HINTS is not None)"
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["False", "True"]


# ----------------------------------------------------------------------------
# backends without hardware
# ----------------------------------------------------------------------------
def test_manager_without_backends():
    gm = GamepadManager(use_sdl=False, use_xinput=False)
    p = gm.poll()
    assert not p.connected and p.backend == "none" and p.pressed == set()
    assert gm.rumble(1, 1, 100) is False and gm.rumble_preset("mode") is False
    assert gm.status_text().startswith("No controller")
    gm.close()


class _FakeDev(gp._Device):
    backend, kind, mapping, key, name, guid = "xinput", "XInput", "xinput", "fake0", "Fake pad", "fake"

    def __init__(self):
        self.calls = []

    def read(self):
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {b: False for b in BUTTONS}

    def rumble(self, low, high, ms):
        self.calls.append((round(time.monotonic(), 3), "on", low, high))
        return True

    def stop_rumble(self):
        self.calls.append((round(time.monotonic(), 3), "off", 0, 0))


def test_rumble_patterns_and_setting():
    settings = SimpleNamespace(rumble=True)
    gm = GamepadManager(settings, use_sdl=False, use_xinput=False)
    dev = _FakeDev()
    gm._add(dev)
    assert gm.poll().connected and gm.poll().name == "Fake pad"
    assert gm.rumble_preset("mode")                            # double pulse: on, off, on
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.45:
        gm.poll()
        time.sleep(0.005)
    kinds = [c[1] for c in dev.calls]
    assert kinds.count("on") == 2 and "off" in kinds
    assert kinds[-1] == "off"                                  # XInput-style: stopped by poll()
    dev.calls.clear()
    settings.rumble = False                                    # settings.rumble is read live
    assert gm.rumble(1, 1, 100) is False and dev.calls == []
    gm.close()


@pytest.mark.skipif(sys.platform != "win32", reason="XInput is Windows-only")
def test_xinput_backend_smoke():
    x = xinput.XInput()
    assert x.available, x.error
    t0 = time.perf_counter()
    states = [x.get_state(i) for i in range(4)]               # must not crash, pad or no pad
    assert time.perf_counter() - t0 < 0.5
    for s in states:
        assert s is None or (isinstance(s, xinput.XInputPadState) and -1.0 <= s.lx <= 1.0
                             and set(s.buttons) == set(BUTTONS))
    assert x.get_state(7) is None
    _ = [x.battery(i) for i in range(4)]
    res = xinput.scan()
    assert len(res["slots"]) == 4
    gm = GamepadManager(use_sdl=False)                         # direct XInput backend
    p = gm.poll()
    assert p.backend in ("xinput", "none") and p.connected == (p.backend == "xinput")
    gm.close()


# ----------------------------------------------------------------------------
# end to end through SDL with virtual pads
# ----------------------------------------------------------------------------
def _pump(pygame, gm):
    if pygame.display.get_init():
        for ev in pygame.event.get():
            gm.process_event(ev)
    return gm.poll()


@pytest.fixture
def vpads(pg):
    if not gp.VirtualPad.available():
        pytest.skip("SDL virtual joystick not available in this SDL build")
    made = []

    def make(**kw):
        vp = gp.VirtualPad(**kw)
        made.append(vp)
        return vp
    yield make
    for vp in made:
        try:
            vp.detach()
        except Exception:
            pass


def test_sdl_virtual_gamecontroller_end_to_end(pg, vpads, tmp_path):
    name = "Hexapod Test Pad GC"
    vp = vpads(name=name)
    settings = SimpleNamespace(stick_deadzone=0.12, stick_expo=0.0, rumble=True)
    gm = GamepadManager(settings, device_filter=lambda n, g: n == name, map_file=tmp_path / "m.json")
    m = InputMapper(settings)
    p = _pump(pg, gm)
    assert p.connected and p.backend == "sdl-gamecontroller" and p.name == name and p.kind == "virtual"
    assert p.hotplug == "connected" and p.mapping == "sdl-db"
    vp.set_stick("l", 0.0, 1.0)
    vp.set_stick("r", 1.0, 0.0)
    vp.set_trigger("rt", 1.0)
    p = _pump(pg, gm)
    assert p.ly == pytest.approx(1.0, abs=1e-3) and p.rx == pytest.approx(1.0, abs=1e-3)
    assert p.rt == pytest.approx(1.0, abs=1e-3) and p.lt == 0.0
    f, _ = m.update(0.02, p)
    assert f["ly"] == 100 and f["rx"] == 100 and f["pot1"] == 255
    vp.set_stick("l", 0.06, 0.06)                              # inside the deadzone
    vp.set_stick("r", 0.0, 0.0)
    vp.set_trigger("rt", 0.0)
    p = _pump(pg, gm)
    assert (p.lx, p.ly) == (0.0, 0.0) and p.raw[0] > 0.05
    vp.press("A")
    p = _pump(pg, gm)
    assert "A" in p.pressed and p.buttons["A"]
    f, acts = m.update(0.02, p)
    assert acts == [Action.ARM] and f["armed"]
    p = _pump(pg, gm)
    assert "A" not in p.pressed and p.buttons["A"]           # held: no second edge
    vp.press("A", False)
    p = _pump(pg, gm)
    assert "A" in p.released and not p.buttons["A"]
    for b in ("X", "DPAD_UP", "LB", "START"):
        vp.press(b)
        p = _pump(pg, gm)
        assert b in p.pressed, b
        vp.press(b, False)
        _pump(pg, gm)
    assert gm.rumble(0.2, 0.2, 50) in (True, False)          # virtual pad: no rumble callback
    # unplug mid-run: zero sticks, PAD_DISCONNECTED
    vp.set_stick("l", 0.0, 1.0)
    p = _pump(pg, gm)
    f, _ = m.update(0.02, p)
    assert f["ly"] == 100
    vp.detach()
    p = _pump(pg, gm)
    assert not p.connected and p.hotplug == "disconnected"
    f, acts = m.update(0.02, p)
    assert f["ly"] == 0 and Action.PAD_DISCONNECTED in acts and f["armed"]
    # hot-plug back in
    vp2 = vpads(name=name)
    p = _pump(pg, gm)
    assert p.connected and p.hotplug == "connected"
    vp2.press("B")
    p = _pump(pg, gm)
    f, acts = m.update(0.02, p)
    assert Action.ESTOP in acts and not f["armed"]
    gm.close()


def test_sdl_virtual_generic_dinput_pad(pg, vpads, tmp_path):
    name = "Hexapod Test Pad DI"
    vp = vpads(name=name, kind="generic", naxes=4, nbuttons=12, nhats=1)
    gm = GamepadManager(SimpleNamespace(stick_deadzone=0.1, stick_expo=0.0), device_filter=lambda n, g: n == name,
                        map_file=tmp_path / "m.json")
    p = _pump(pg, gm)
    assert p.connected and p.backend == "sdl-joystick" and p.mapping == "generic:4ax-xaby"
    vp.set_axis(1, -1.0)                                       # raw joystick: up = negative
    vp.set_axis(2, 1.0)
    vp.set_button(1, True)                                     # X A B Y order -> button 1 = A
    vp.set_hat(0, (1, 0))
    p = _pump(pg, gm)
    assert p.ly == pytest.approx(1.0, abs=1e-3) and p.rx == pytest.approx(1.0, abs=1e-3)
    assert "A" in p.pressed and "DPAD_RIGHT" in p.pressed
    vp.set_button(1, False)
    vp.set_hat(0, (0, 0))
    vp.set_axis(1, 0.0)
    vp.set_axis(2, 0.0)
    _pump(pg, gm)
    # learn-mapping wizard (shortened): A = button 5, lx = axis 3 inverted, lt = button 7
    wiz = gp.LearnWizard(gm, steps=[("A", "press A"), ("lx", "left stick right"), ("lt", "pull LT")])
    assert wiz.active and not wiz.error
    for setter, reset in ((lambda: vp.set_button(5, True), lambda: vp.set_button(5, False)),
                          (lambda: vp.set_axis(3, -1.0), lambda: vp.set_axis(3, 0.0)),
                          (lambda: vp.set_button(7, True), lambda: vp.set_button(7, False))):
        setter()
        _pump(pg, gm)
        wiz.update()
        assert wiz.waiting_release
        reset()
        _pump(pg, gm)
        wiz.update()
    assert wiz.done
    assert wiz.learned == {"A": {"button": 5}, "lx": {"axis": 3, "invert": True}, "lt": {"button": 7}}
    path = wiz.save()
    assert path is not None and path.exists()
    p = _pump(pg, gm)
    assert p.connected and p.mapping == "user"
    vp.set_button(5, True)
    vp.set_axis(3, -1.0)
    p = _pump(pg, gm)
    assert "A" in p.pressed and p.lx == pytest.approx(1.0, abs=1e-3)
    gm.close()


def test_hot_plug_events_and_active_switch(pg, vpads, tmp_path):
    names = ("Hexapod Test Pad 1", "Hexapod Test Pad 2")
    gm = GamepadManager(device_filter=lambda n, g: n in names, map_file=tmp_path / "m.json")
    assert not gm.poll().connected
    v1 = vpads(name=names[0])
    p = _pump(pg, gm)
    assert p.connected and p.name == names[0]
    v2 = vpads(name=names[1])
    p = _pump(pg, gm)
    assert p.name == names[0] and p.device_count == 2         # first pad stays active
    v2.press("Y")                                              # touching pad 2 makes it active
    for _ in range(2):
        p = _pump(pg, gm)
        if p.name == names[1]:
            break
    if not pg.display.get_init():
        gm.select([d["key"] for d in gm.devices() if d["name"] == names[1]][0])
        p = _pump(pg, gm)
    assert p.name == names[1]
    v2.detach()
    p = _pump(pg, gm)
    assert p.connected and p.name == names[0]                 # falls back to the remaining pad
    v1.detach()
    p = _pump(pg, gm)
    assert not p.connected and p.hotplug == "disconnected"
    gm.close()


def test_virtual_pad_drives_the_twin(pg, vpads, tmp_path):
    """Full chain: SDL virtual pad -> GamepadManager -> InputMapper -> Command -> HexapodSim."""
    from hexapod_twin.config import RobotConfig
    from hexapod_twin.simulation import HexapodSim
    name = "Hexapod Test Pad SIM"
    vp = vpads(name=name)
    gm = GamepadManager(device_filter=lambda n, g: n == name, map_file=tmp_path / "m.json")
    m = InputMapper()
    sim = HexapodSim(RobotConfig.load(), scenario="flat", seed=0)
    dt = 0.02
    tel = None
    for k in range(int(8.0 / dt)):
        t = k * dt
        vp.press("A", 0.1 <= t < 0.2)                         # ARM (stand up)
        vp.set_stick("l", 0.0, 1.0 if t >= 3.5 else 0.0)        # then walk forward
        fields, _ = m.update(dt, _pump(pg, gm))
        tel = sim.step(Command(**fields))
        if t < 3.4:
            x0 = tel.x
    assert m.armed and tel.state == "ACTIVE"
    assert tel.x - x0 > 0.10, (x0, tel.x)                    # walked forward > 10 cm in 4.5 s
    gm.close()


# ----------------------------------------------------------------------------
# doctor
# ----------------------------------------------------------------------------
CODE43 = {"kind": "usb_failed", "present": True, "problem": 43,
          "name": "Unknown USB Device (Device Descriptor Request Failed)",
          "instance_id": "USB\\VID_0000&PID_0002\\5&845A96A&0&3", "location": "Port_#0003.Hub_#0001"}
XBOX_GHOST = {"kind": "xinput_pad", "present": False, "problem": None, "name": "Xbox 360 Controller for Windows",
              "instance_id": "USB\\VID_045E&PID_028E\\5&845A96A&0&3", "location": "Port_#0003.Hub_#0001"}
NO_XI = {"available": True, "slots": [False] * 4, "battery": [None] * 4}


def test_doctor_detects_code43_dongle():
    r = doctor.classify([CODE43, XBOX_GHOST], NO_XI)
    assert r["status"] == "usb_error" and not r["ok"]
    assert "Code 43" in r["headline"]
    text = " ".join(r["hints"])
    for must in ("same USB port", "different USB port", "directly on the laptop", "hub", "HOME",
                 "about 5 s", "D-input", "keyboard"):
        assert must in text, must
    assert r["usb_failures"] and r["ghosts"]


def test_doctor_other_states():
    xi0 = {"available": True, "slots": [True, False, False, False], "battery": ["alkaline/low", None, None, None]}
    present = dict(XBOX_GHOST, present=True)
    r = doctor.classify([present, dict(CODE43, present=False)], xi0)
    assert r["status"] == "ready" and r["mode"] == "xinput" and "XInput slot 0" in r["headline"]
    assert any("earlier USB failure" in h for h in r["hints"])
    assert any("Batteries are low" in h for h in r["hints"])
    r = doctor.classify([XBOX_GHOST], NO_XI)
    assert r["status"] == "not_found" and any("remembers" in h for h in r["hints"])
    r = doctor.classify([], NO_XI)
    assert r["status"] == "not_found" and any("batteries" in h for h in r["hints"])
    hid = {"kind": "hid_gamepad", "present": True, "problem": None, "name": "HID-compliant game controller",
           "instance_id": "HID\\VID_2563&PID_0575\\1", "location": ""}
    r = doctor.classify([hid], NO_XI)
    assert r["status"] == "ready" and r["mode"] == "dinput" and any("Learn mapping" in h for h in r["hints"])
    r = doctor.classify([present], NO_XI)
    assert r["status"] == "receiver_no_pad"
    r = doctor.classify([dict(present, problem=28)], NO_XI)
    assert r["status"] == "driver_error"
    r = doctor.classify([], NO_XI, sdl=[{"index": 0, "name": "Generic USB Joystick", "guid": "x"}])
    assert r["status"] == "ready" and r["mode"] == "dinput"


def test_doctor_kind_classifier():
    def k(hwid, bus="USB", desc="", svc=""):
        return doctor._classify_kind({"hwid": hwid, "bus": bus, "desc_raw": desc, "service": svc,
                                      "instance_id": f"{bus}\\{hwid}\\1"})
    assert k("VID_0000&PID_0002") == "usb_failed"
    assert k("VID_045E&PID_028E", svc="xusb22") == "xinput_pad"
    assert k("VID_045E&PID_0719") == "xinput_receiver"
    assert k("VID_045E&PID_028E&IG_00", svc="HidUsb") == "xinput_hid_child"
    assert k("VID_2563&PID_0575", bus="HID", desc="@input.inf,%hid_device_system_game%;HID-compliant game controller") \
        == "hid_gamepad"
    assert k("VID_046D&PID_C52B", desc="USB Composite Device", svc="usbccgp") is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PnP scan")
def test_doctor_live_scan_fast():
    t0 = time.perf_counter()
    r = doctor.diagnose_controllers()
    dt = time.perf_counter() - t0
    assert dt < 3.5, dt
    assert r["status"] in ("ready", "usb_error", "not_found", "receiver_no_pad", "driver_error")
    assert r["headline"] and r["hints"] and isinstance(r["devices"], list)
    assert r["sources"]["registry"] == "ok"
    assert "Controller status" in doctor.format_report(r)
    fut = doctor.diagnose_in_background(use_powershell=False)      # thread-safe, no PowerShell
    r2 = fut.result(timeout=5)
    assert r2["sources"]["powershell"] == "skipped" and r2["status"] in (
        "ready", "usb_error", "not_found", "receiver_no_pad", "driver_error")
