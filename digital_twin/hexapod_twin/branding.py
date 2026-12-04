"""TwinForge branding: the single source of truth for every user-visible name.

Everything the user sees (window titles, the menu header, About, Studio,
Sensor Lab, installer metadata) reads from here.  The Python package is still
called ``hexapod_twin`` internally; that name is never shown to the user.
"""
from __future__ import annotations

APP_NAME = "TwinForge"
APP_SUBTITLE = "Robotics Digital Twin Studio"
APP_AUTHOR = "Aniket Kumar"
APP_VERSION = "1.0.0"

#: Folder / registry identifier used for per-user data paths.
APP_ID = "TwinForge"

#: Executable names produced by the packager.
EXE_NAME = "TwinForge.exe"
EXE_STEM = "TwinForge"
STUDIO_NAME = "TwinForge Studio"
SENSOR_LAB_NAME = "TwinForge Sensor Lab"

TAGLINE = "Design, simulate and validate robots before you build them"
CREDIT = f"by {APP_AUTHOR}"
COPYRIGHT = f"© 2026 {APP_AUTHOR}"

#: Brand colours (navy + gold).
NAVY = "#232F3A"
GOLD = "#D4A64A"
NAVY_RGB = (0x23, 0x2F, 0x3A)
GOLD_RGB = (0xD4, 0xA6, 0x4A)

#: Legacy identifiers (only used for the one-time data migration).
LEGACY_APP_ID = "HexapodTwin"
LEGACY_NAME = "Hexapod Twin"


def full_title(section: str | None = None) -> str:
    """Window title, e.g. ``"TwinForge - Sensor Lab"``."""
    if section:
        return f"{APP_NAME} — {section}"
    return f"{APP_NAME} — {APP_SUBTITLE}"


def version_string() -> str:
    return f"{APP_NAME} {APP_VERSION}"


__all__ = [
    "APP_NAME", "APP_SUBTITLE", "APP_AUTHOR", "APP_VERSION", "APP_ID",
    "EXE_NAME", "EXE_STEM", "STUDIO_NAME", "SENSOR_LAB_NAME", "TAGLINE",
    "CREDIT", "COPYRIGHT", "NAVY", "GOLD", "NAVY_RGB", "GOLD_RGB",
    "LEGACY_APP_ID", "LEGACY_NAME", "full_title", "version_string",
]
