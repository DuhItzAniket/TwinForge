"""Gamepad / keyboard input for TwinForge (simulation front-end).

::

    from hexapod_twin.input import GamepadManager, PadState, InputMapper, Action, diagnose_controllers

Importing this package puts the SDL joystick hints into the environment
(:func:`configure_sdl_hints`), so import it **before** ``pygame.init()``.
See :mod:`hexapod_twin.input.gamepad` for the init order and backends,
:mod:`hexapod_twin.input.bindings` for the default mapping (mirrors the real NRF
remote) and :mod:`hexapod_twin.input.doctor` for the Windows diagnostics.
"""
from .gamepad import (BACKENDS, BUTTONS, RUMBLE_PRESETS, SDL_HINTS, GamepadManager, LearnWizard, PadState,
                      RawLayout, configure_sdl_hints, describe_guid, generic_layout, map_path, radial_deadzone,
                      trigger_curve)
from .bindings import (DEFAULT_SPEED_LEVEL, HEIGHT_STEP, KEY_BINDINGS, MOUSE_BINDINGS, OVERLAY_HINTS,
                       PAD_BINDINGS, SPEED_LEVEL_POT1, Action, InputMapper, MenuNav, speed_scale)
configure_sdl_hints()


# The doctor is imported lazily (keeps package import light, and lets
# ``python -m hexapod_twin.input.doctor`` run without a runpy warning).
def diagnose_controllers(*args, **kwargs):
    """See :func:`hexapod_twin.input.doctor.diagnose_controllers`."""
    from .doctor import diagnose_controllers as _f
    return _f(*args, **kwargs)


def diagnose_in_background(*args, **kwargs):
    """See :func:`hexapod_twin.input.doctor.diagnose_in_background`."""
    from .doctor import diagnose_in_background as _f
    return _f(*args, **kwargs)


def format_report(report):
    """See :func:`hexapod_twin.input.doctor.format_report`."""
    from .doctor import format_report as _f
    return _f(report)

__all__ = [
    "GamepadManager", "PadState", "InputMapper", "Action", "diagnose_controllers",
    "diagnose_in_background", "format_report", "MenuNav", "LearnWizard", "RawLayout",
    "configure_sdl_hints", "describe_guid", "generic_layout", "map_path", "radial_deadzone",
    "trigger_curve", "BUTTONS", "BACKENDS", "SDL_HINTS", "RUMBLE_PRESETS", "SPEED_LEVEL_POT1",
    "DEFAULT_SPEED_LEVEL", "HEIGHT_STEP", "PAD_BINDINGS", "KEY_BINDINGS", "MOUSE_BINDINGS",
    "OVERLAY_HINTS", "speed_scale",
]
