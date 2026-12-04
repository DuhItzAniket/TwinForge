"""Colours and fonts of the Studio (dark theme, navy / gold accents)."""
from __future__ import annotations

# --- surfaces -------------------------------------------------------------
BG = "#0D131A"          # window background
PANEL = "#141C25"       # main panels
CARD = "#1A2430"        # cards / inputs background
CARD_HI = "#212D3B"     # hovered card / header strips
BORDER = "#2A3746"
NAVY = "#232F3A"        # TwinForge navy
NAVY_HI = "#2E3D4C"
GOLD = "#D4A64A"        # TwinForge gold
GOLD_HI = "#E3B961"
GOLD_DARK = "#9C7A33"

# --- text -----------------------------------------------------------------
TEXT = "#E8EDF2"
TEXT_MUTED = "#93A1B0"
TEXT_DIM = "#66788A"

# --- status ---------------------------------------------------------------
OK = "#3FCB7E"
OK_BG = "#15382A"
WARN = "#F2B33D"
WARN_BG = "#43331A"
FAIL = "#F0625A"
FAIL_BG = "#45201F"
INFO = "#7FA7CC"
INFO_BG = "#1E2C3B"
STALE = "#7B8A99"
STALE_BG = "#222C37"

STATUS = {
    "pass": (OK, OK_BG, "PASS"),
    "warn": (WARN, WARN_BG, "WARN"),
    "fail": (FAIL, FAIL_BG, "FAIL"),
    "info": (INFO, INFO_BG, "INFO"),
    "stale": (STALE, STALE_BG, "STALE"),
    "pending": (STALE, STALE_BG, "—"),
    "running": (GOLD, "#3A3020", "RUN"),
}

# --- plots ----------------------------------------------------------------
PLOT_BG = "#101820"
PLOT_FACE = "#141C25"
PLOT_GRID = "#223040"
PLOT_SPINE = "#33465A"
PLOT_TEXT = "#B6C2CE"
GROUP_A = "#D4A64A"     # tripod A (gold)
GROUP_B = "#4FB0E8"     # tripod B (sky blue)
WORKSPACE = "#3FA7D6"
IR_RAY = "#F0625A"
GREEN = "#3FCB7E"

FONT_FAMILY = "Segoe UI"
FONT_FAMILY_SEMI = "Segoe UI Semibold"
MONO = "Consolas"
