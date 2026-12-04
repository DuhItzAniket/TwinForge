"""Names, files, levels and fallbacks of the TwinForge sound bank.

Everything here is plain data (no numpy, no pygame) so the menu, the HUD and
the tests can import it cheaply.

Sound keys look like ``"step:grass:3"``, ``"bump:rock:1"``, ``"ui:select"``,
``"event:arm"``, ``"servo:walk"`` and ``"amb:forest"``; the WAV for a key is
``key.replace(":", "_") + ".wav"`` (``step_grass_3.wav``).
"""
from __future__ import annotations

import logging

log = logging.getLogger("hexapod_twin.audio")

#: Bump the version when a recipe changes; it is written to ``manifest.json``.
BANK_VERSION = "2.1.0"
SAMPLE_RATE = 44100

SURFACES = ("grass", "leaves", "moss", "dirt", "sand", "wet_sand", "gravel", "rock",
            "snow", "concrete", "wood", "metal", "regolith", "water", "cactus")
AMBIENTS = ("menu", "lab", "meadow", "forest", "alpine", "beach", "desert", "mars")
UI_SOUNDS = ("move", "select", "back", "toggle_on", "toggle_off", "error", "start",
             "screenshot", "record_start", "record_stop", "slider")
EVENTS = ("arm", "disarm", "mode_auto", "mode_manual", "ir_detect", "estop", "pid_off",
          "pid_on", "warning", "failure", "chirp")
SERVO_LAYERS = ("idle", "walk", "strain")

STEP_VARIANTS = 6      # random variations per footstep surface (spec: >= 4)
BUMP_VARIANTS = 3      # variations per bump surface

FALLBACK_SURFACE = "dirt"     # unknown footstep surface
FALLBACK_BUMP = "rock"        # unknown obstacle material (WorldSpec.geom_surface default)
FALLBACK_UI = "select"
FALLBACK_EVENT = "chirp"
FALLBACK_AMBIENT = "lab"      # quiet room tone: the least intrusive guess
SILENT_AMBIENTS = ("", "none", "off", "silence", "silent", "mute")

SURFACE_ALIASES = {
    "lawn": "grass", "meadow": "grass", "grassland": "grass", "turf": "grass", "flowers": "grass",
    "forest": "leaves", "litter": "leaves", "leaf": "leaves", "leaf_litter": "leaves",
    "fern": "leaves", "ferns": "leaves", "bush": "leaves", "shrub": "leaves", "foliage": "leaves",
    "lichen": "moss", "mossy": "moss",
    "soil": "dirt", "earth": "dirt", "path": "dirt", "trail": "dirt", "mud_dry": "dirt", "ground": "dirt",
    "beach": "sand", "dune": "sand", "dunes": "sand", "desert": "sand", "dry_sand": "sand",
    "sand_wet": "wet_sand", "wetsand": "wet_sand", "mud": "wet_sand", "shore": "wet_sand",
    "scree": "gravel", "pebbles": "gravel", "pebble": "gravel", "shingle": "gravel",
    "stone": "rock", "stones": "rock", "boulder": "rock", "boulders": "rock", "rocks": "rock",
    "cliff": "rock", "sandstone": "rock", "basalt": "rock", "granite": "rock", "mesa": "rock",
    "ice": "snow", "frost": "snow",
    "floor": "concrete", "tile": "concrete", "tiles": "concrete", "asphalt": "concrete",
    "lab": "concrete", "plastic": "concrete", "cone": "concrete", "wall": "concrete",
    "block": "concrete", "cylinder": "concrete", "paint": "concrete",
    "log": "wood", "logs": "wood", "trunk": "wood", "tree": "wood", "crate": "wood",
    "box": "wood", "driftwood": "wood", "bark": "wood", "palm": "wood", "plank": "wood", "fence": "wood",
    "steel": "metal", "iron": "metal", "aluminium": "metal", "aluminum": "metal", "can": "metal",
    "mars": "regolith", "dust": "regolith", "martian": "regolith",
    "sea": "water", "shallow": "water", "puddle": "water", "ocean": "water", "creek": "water",
    "cacti": "cactus", "saguaro": "cactus",
}

AMBIENT_ALIASES = {
    "main_menu": "menu", "launcher": "menu",
    "arena": "lab", "flat": "lab", "indoor": "lab", "robotics_lab": "lab",
    "grassland": "meadow", "grass": "meadow", "terrain": "meadow", "field": "meadow",
    "woods": "forest", "pine": "forest",
    "mountain": "alpine", "highlands": "alpine", "rocky": "alpine", "rocky_highlands": "alpine",
    "coast": "beach", "tropical": "beach", "tropical_beach": "beach", "sea": "beach",
    "dune": "desert", "dunes": "desert", "dune_desert": "desert",
    "mars_analogue": "mars", "mars_analog": "mars", "martian": "mars",
}

# Loudness targets (BS.1770 K-weighted, "LUFS-ish"). One-shots use the loudest
# 200 ms window (energy integration of the ear), loops use gated integrated
# loudness. Peaks are kept below PEAK_CEILING_DB dBFS.
PEAK_CEILING_DB = -1.5
LOUDNESS_TARGETS = {
    "step": -27.0,
    "bump": -22.0,
    "ui": -23.0,
    "ui_soft": -28.0,      # move / slider ticks (very frequent)
    "event": -20.0,
    "event_soft": -25.0,   # ir_detect blip
    "event_loud": -17.0,   # failure, estop
    "servo": -26.0,
    "amb": -26.0,
}
UI_SOFT = ("move", "slider")
EVENT_SOFT = ("ir_detect",)
EVENT_LOUD = ("failure", "estop")

# Per-sound minimum re-trigger interval in seconds (cooldowns).
COOLDOWNS = {
    "ui:move": 0.035, "ui:slider": 0.03, "ui:*": 0.06,
    "event:ir_detect": 0.35, "event:warning": 1.0, "event:estop": 0.4,
    "event:failure": 2.5, "event:chirp": 0.1, "event:*": 0.15,
    "bump:*": 0.12,
}

# Max simultaneous voices per category (oldest voice is faded out first).
VOICE_LIMITS = {"step": 6, "bump": 3, "ui": 3, "event": 4}

# Ambience playback gain trims (after loudness normalisation): quieter beds
# where the scene should be calm.
AMBIENT_TRIM_DB = {"menu": -1.0, "lab": -5.0, "meadow": 0.0, "forest": 0.0, "alpine": -1.0,
                   "beach": 0.0, "desert": -1.5, "mars": -2.0}


def step_key(surface: str, variant: int) -> str:
    return f"step:{surface}:{variant}"


def bump_key(surface: str, variant: int) -> str:
    return f"bump:{surface}:{variant}"


def all_keys() -> list[str]:
    """Every sound in the bank, in build order (short one-shots first)."""
    keys = [f"ui:{n}" for n in UI_SOUNDS] + [f"event:{n}" for n in EVENTS]
    for s in SURFACES:
        keys += [step_key(s, v) for v in range(1, STEP_VARIANTS + 1)]
    for s in SURFACES:
        keys += [bump_key(s, v) for v in range(1, BUMP_VARIANTS + 1)]
    keys += [f"servo:{n}" for n in SERVO_LAYERS]
    keys += [f"amb:{n}" for n in AMBIENTS]
    return keys


def file_name(key: str) -> str:
    return key.replace(":", "_") + ".wav"


def category(key: str) -> str:
    return key.split(":", 1)[0]


def is_loop(key: str) -> bool:
    return category(key) in ("servo", "amb")


def loudness_target(key: str) -> float:
    cat = category(key)
    name = key.split(":")[1]
    if cat == "ui" and name in UI_SOFT:
        return LOUDNESS_TARGETS["ui_soft"]
    if cat == "event" and name in EVENT_SOFT:
        return LOUDNESS_TARGETS["event_soft"]
    if cat == "event" and name in EVENT_LOUD:
        return LOUDNESS_TARGETS["event_loud"]
    return LOUDNESS_TARGETS[cat]


def cooldown(key: str) -> float:
    cat = category(key)
    base = ":".join(key.split(":")[:2])
    return COOLDOWNS.get(base, COOLDOWNS.get(f"{cat}:*", 0.0))


_warned: set[str] = set()


def _warn_once(kind: str, name, fallback: str) -> None:
    tag = f"{kind}:{name!r}"
    if tag not in _warned:
        _warned.add(tag)
        log.warning("audio: unknown %s %r, using %r", kind, name, fallback)


def _norm(name) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def resolve_surface(name, fallback: str = FALLBACK_SURFACE) -> str:
    """Map any surface/material name onto SURFACES (aliases, else ``fallback``, logged once)."""
    if name in SURFACES:
        return name
    n = _norm(name) if name is not None else ""
    if n in SURFACES:
        return n
    if n in SURFACE_ALIASES:
        return SURFACE_ALIASES[n]
    for part in n.split("_"):           # "mossy_rock" -> "moss"/"rock"
        if part in SURFACES:
            return part
        if part in SURFACE_ALIASES:
            return SURFACE_ALIASES[part]
    _warn_once("surface", name, fallback)
    return fallback


def resolve_ambient(name) -> str | None:
    """Map a world/ambient id onto AMBIENTS; None means "silence"."""
    if name in AMBIENTS:
        return name
    n = _norm(name) if name is not None else ""
    if n in SILENT_AMBIENTS:
        return None
    if n in AMBIENTS:
        return n
    if n in AMBIENT_ALIASES:
        return AMBIENT_ALIASES[n]
    for a in AMBIENTS:
        if a in n:
            return a
    _warn_once("ambient", name, FALLBACK_AMBIENT)
    return FALLBACK_AMBIENT


def resolve_ui(name) -> str:
    if name in UI_SOUNDS:
        return name
    n = _norm(name) if name is not None else ""
    alias = {"focus": "move", "hover": "move", "nav": "move", "navigate": "move", "click": "select",
             "confirm": "select", "ok": "select", "accept": "select", "cancel": "back", "close": "back",
             "on": "toggle_on", "off": "toggle_off", "fail": "error", "invalid": "error",
             "launch": "start", "play": "start", "shutter": "screenshot", "capture": "screenshot",
             "rec_start": "record_start", "rec_stop": "record_stop", "tick": "slider"}
    if n in UI_SOUNDS:
        return n
    if n in alias:
        return alias[n]
    _warn_once("ui sound", name, FALLBACK_UI)
    return FALLBACK_UI


def resolve_event(name) -> str:
    if name in EVENTS:
        return name
    n = _norm(name) if name is not None else ""
    alias = {"armed": "arm", "disarmed": "disarm", "auto": "mode_auto", "autonomous": "mode_auto",
             "manual": "mode_manual", "ir": "ir_detect", "obstacle": "ir_detect",
             "e_stop": "estop", "emergency": "estop", "stop": "estop", "pid": "pid_on",
             "low_batt": "warning", "lowbatt": "warning", "hot": "warning", "alert": "warning",
             "buck_failed": "failure", "fail": "failure", "beep": "chirp", "buzzer": "chirp"}
    if n in EVENTS:
        return n
    if n in alias:
        return alias[n]
    _warn_once("event", name, FALLBACK_EVENT)
    return FALLBACK_EVENT
