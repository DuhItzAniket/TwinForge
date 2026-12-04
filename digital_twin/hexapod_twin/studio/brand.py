"""TwinForge branding for the Studio: names (from ``hexapod_twin.branding``), the logo and the icon.

The names come from ``hexapod_twin.branding`` (the single source of truth); the fallback
values below are only used if that module is missing in an old copy of the project.
The logo is the TwinForge monogram: a navy hexagon with a gold rim and a gold "TF"
ligature (the T's bar runs on into the F), drawn procedurally with PIL.
"""
from __future__ import annotations

import re
import math
import sys
import tempfile
from pathlib import Path
from typing import Optional

try:
    from .. import branding as _B
except Exception:                       # pragma: no cover - old checkout without branding.py
    _B = None

APP_NAME = getattr(_B, "APP_NAME", "TwinForge")
APP_SUBTITLE = getattr(_B, "APP_SUBTITLE", "Robotics Digital Twin Studio")
APP_AUTHOR = getattr(_B, "APP_AUTHOR", "Aniket Kumar")
APP_VERSION = getattr(_B, "APP_VERSION", "1.0.0")
TAGLINE = getattr(_B, "TAGLINE", "Design, simulate and validate robots before you build them")
STUDIO_NAME = getattr(_B, "STUDIO_NAME", f"{APP_NAME} Studio")
SENSOR_LAB_NAME = getattr(_B, "SENSOR_LAB_NAME", f"{APP_NAME} Sensor Lab")
CREDIT = getattr(_B, "CREDIT", f"by {APP_AUTHOR}")
NAVY = getattr(_B, "NAVY", "#232F3A")
GOLD = getattr(_B, "GOLD", "#D4A64A")

PROJECT_DIR = Path(__file__).resolve().parents[2]


def _rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def monogram(size: int = 128, navy: str = NAVY, gold: str = GOLD, light: str = "#E8EDF2"):
    """The TwinForge mark as a PIL RGBA image of ``size`` x ``size`` px."""
    from PIL import Image, ImageDraw
    SS = 4
    S = max(16, int(size)) * SS
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = S / 2
    nv, gd, lt = _rgb(navy) + (255,), _rgb(gold) + (255,), _rgb(light) + (255,)

    def hexagon(r, rot=90.0, cx=c, cy=c):
        return [(cx + r * math.cos(math.radians(rot + 60 * i)), cy + r * math.sin(math.radians(rot + 60 * i)))
                for i in range(6)]

    R = 0.485 * S
    d.polygon(hexagon(R), fill=gd)                       # gold rim
    d.polygon(hexagon(R * 0.86), fill=nv)                # navy body
    # the "twin": a thin inner hexagon outline, offset like a second layer
    d.line(hexagon(R * 0.70) + [hexagon(R * 0.70)[0]], fill=_rgb(gold) + (70,), width=max(1, int(S * 0.012)))
    # TF ligature
    u = S / 100.0
    t = 9.0 * u                                          # stroke
    top_y = c - 22 * u
    d.rectangle([c - 25 * u, top_y, c + 25 * u, top_y + t], fill=gd)          # shared top bar (T + F)
    d.rectangle([c - t / 2, top_y, c + t / 2, c + 25 * u], fill=gd)                 # stem
    d.rectangle([c + t / 2, c - 3 * u, c + 17 * u, c - 3 * u + t * 0.92], fill=gd)  # F middle bar
    # spark: a small light square, top right of the F (the "forge" spark)
    sp = 4.2 * u
    d.polygon([(c + 22 * u, c + 4 * u - sp), (c + 22 * u + sp, c + 4 * u), (c + 22 * u, c + 4 * u + sp),
               (c + 22 * u - sp, c + 4 * u)], fill=lt)
    return im.resize((int(size), int(size)), Image.LANCZOS)


def icon_path() -> Optional[str]:
    """TwinForge.ico: the packaged icon if present, else the monogram written once into %TEMP%."""
    cands = []
    base = getattr(sys, "_MEIPASS", None)
    if base:
        cands += [Path(base) / "TwinForge.ico", Path(base) / "packaging" / "TwinForge.ico"]
    cands += [PROJECT_DIR / "packaging" / "TwinForge.ico", PROJECT_DIR / "TwinForge.ico"]
    for p in cands:
        if p.exists():
            return str(p)
    try:
        p = Path(tempfile.gettempdir()) / "twinforge_studio_icon_v1.ico"
        if not p.exists():
            monogram(256).save(p, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
        return str(p)
    except Exception:
        return None


# Older (pre-1.0) configs used a long project-specific default name for the built robot.
_LEGACY_H1 = re.compile(r"^Hexapod \([^)]*\binternship robot\)(, full engineering-physics model)?$")
_NAME_FIXES = (
    ("Hexapod Mk2 concept (full sensor suite)", "Hexapod Mk2 (virtual prototype, full sensor suite)"),
)


def clean_robot_name(name: str) -> str:
    """User-facing robot name: normalises the names used by pre-1.0 configs."""
    s = str(name or "")
    m = _LEGACY_H1.match(s)
    if m:
        return "Hexapod H1 (as built)" + (", full systems model" if m.group(1) else "")
    for old, new in _NAME_FIXES:
        if s == old:
            return new
    for old, new in (("Mk2 concept", "Mk2 (virtual prototype)"),):
        s = s.replace(old, new)
    return " ".join(s.split()).replace("( ", "(").replace(" )", ")").replace("()", "").strip() or "Robot"
