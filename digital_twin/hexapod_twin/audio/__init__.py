"""TwinForge sound: UI sounds, surface-dependent footsteps, servo loop, ambience.

Usage (after ``pygame.init()``)::

    from hexapod_twin.audio import AudioEngine, SURFACES, AMBIENTS
    audio = AudioEngine(settings)         # never raises; silent no-op without a device
    audio.set_ambient("meadow")
    audio.footstep("grass", strength=0.8, pan=-0.2)
    audio.servos(telemetry.servo_current_a, moving=True)
    audio.update(dt)                      # once per frame
    audio.close()

All sounds are procedurally synthesised (``scripts/build_sounds.py``).
See ``hexapod_twin/audio/README.md`` for the API and the sound design notes.
"""
from __future__ import annotations

from .catalog import (AMBIENTS, EVENTS, SERVO_LAYERS, SURFACES, UI_SOUNDS, resolve_ambient,
                      resolve_event, resolve_surface, resolve_ui)

__all__ = ["AudioEngine", "NullAudioEngine", "SURFACES", "AMBIENTS", "UI_SOUNDS", "EVENTS",
           "SERVO_LAYERS", "get_audio", "pre_init", "resolve_surface", "resolve_ambient",
           "resolve_ui", "resolve_event"]


def __getattr__(name):                     # lazy: importing names must not pull in pygame
    if name in ("AudioEngine", "NullAudioEngine", "get_audio", "pre_init"):
        from . import engine
        return getattr(engine, name)
    raise AttributeError(name)
