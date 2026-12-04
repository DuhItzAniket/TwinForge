"""TwinForge Studio - the main window (customtkinter).

Two views, switched in the header:
* Configurator - left: tabbed parameter forms (units, ranges, tooltips, validation; actuator profile,
  battery / regulators and the systems-model switch); right: live matplotlib previews (debounced) and the
  colour-coded Calibration & Validation report, which includes the hardware catalogue checks.
* Hardware & Sensors - ``hardware_tab.HardwareSensorsTab`` (part pickers, sensors, live validation, BOM).
Long jobs (physics calibration, PID auto-tune, firmware compile check) run in background processes / threads.
Launch: Simulate (the TwinForge app) or the Sensor Lab, see ``studio.launch``.
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog
from typing import Any, Callable, Dict, List, Optional, Tuple

import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ..analysis import static_report  # noqa: E402
from ..config import CONFIG_DIR, PROJECT_DIR, Issue, LegMount, RobotConfig  # noqa: E402
from ..kinematics import leg_layout  # noqa: E402
from . import theme as T  # noqa: E402
from .jobs import AutotuneRunner, CalibrationRunner, CompileRunner, terminate_children  # noqa: E402
from . import launch as L  # noqa: E402
from .brand import (APP_NAME, CREDIT, STUDIO_NAME, clean_robot_name, icon_path, monogram)  # noqa: E402
from .previews import draw_convergence, draw_leg_side, draw_top_view  # noqa: E402
from .report import physics_checks, static_checks, verdict  # noqa: E402
from .schema import (ALL_FIELDS, DEFAULT_PRESET, PRESETS, SECTIONS, FieldSpec,  # noqa: E402
                     get_path, load_preset, set_path)
from .widgets import CheckCard, Chip, MessageDialog, SectionHeader, Tooltip, font, safe_bind  # noqa: E402

EXPORT_DIR = PROJECT_DIR / "exports"
SCREEN_DIR = PROJECT_DIR / "results" / "screens"
SCENARIOS = ["arena", "flat", "terrain"]


def _twin_worlds() -> List[str]:
    """World ids of the TwinForge sandbox worlds (hexapod_twin.worlds), appended to the scenario list."""
    try:
        from .. import worlds
        return [w.id for w in worlds.list_worlds() if w.id not in SCENARIOS]
    except Exception:
        return []
APP_TITLE = STUDIO_NAME


def _slug(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return s[:40] or "robot"


def _fingerprint(cfg: RobotConfig) -> str:
    return json.dumps(cfg.to_dict(), sort_keys=True)


# Client area (logical px at UI scale 1.0) the layout was designed for. On smaller
# screens / higher Windows scaling (e.g. a projector at 1366x768, or 1920x1080 at
# 150 %) the whole UI is scaled down uniformly so that everything stays visible.
DESIGN_W, DESIGN_H = 1440, 830
TASKBAR_H = 48          # Windows 11 taskbar height, logical px
TITLEBAR_H = 32         # window caption, logical px


def simulated_screen() -> Optional[Tuple[int, int, float]]:
    """Testing aid: HEXAPOD_SIMULATE_SCREEN="1366x768@1.25" makes the app lay itself out
    as if the primary screen had that resolution and Windows scaling (window not maximised)."""
    s = os.environ.get("HEXAPOD_SIMULATE_SCREEN", "").strip().lower()
    m = re.fullmatch(r"(\d+)x(\d+)(?:@([\d.]+))?", s)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), float(m.group(3) or 1.0)


def _make_icon() -> Optional[str]:
    """TwinForge.ico (packaged) or the TwinForge monogram, for the title bar."""
    return icon_path()


def _actuator_db():
    try:
        from ..systems import actuator_db
        return actuator_db
    except Exception:
        return None


def _hw_api():
    try:
        from .. import hardware
        return hardware
    except Exception:
        return None


def _norm_key(s) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def _clean_hw(hw: dict) -> dict:
    """The hardware dict without entries that only repeat the defaults (so an untouched robot keeps an
    empty ``hardware`` block and the simulation stays bit-identical)."""
    hwapi = _hw_api()
    defaults = dict(getattr(hwapi, "DEFAULT_HARDWARE", {}) or {}) if hwapi else {}
    defaults.setdefault("systems", False)
    out = {}
    for k, v in dict(hw or {}).items():
        if k in defaults and (v == defaults[k] or (v in (None, {}, []) and defaults[k] in (None, {}, []))):
            continue
        out[k] = v
    return out


def _part_label(p) -> str:
    """Compact picker label: the name without its parenthetical (the short name if long) + '· as built'."""
    nm = p.name.split(" (")[0].split(",")[0]
    if len(nm) > 22:
        nm = " ".join(nm.split()[:4]).rstrip("/ ")
    return nm + ("  · as built" if "as built" in p.name else "")


ENCLOSURE_LABELS = {"enclosed": "Closed shell (as built)", "vented": "Vents at the buck", "fan": "30 mm fan + vents"}
NO_REGULATOR = "None (direct from battery)"


class StudioApp(ctk.CTk):
    def __init__(self, args):
        ctk.set_appearance_mode("dark")
        super().__init__(fg_color=T.BG)
        self.args = args
        self.ui_factor = self._fit_ui_scale()
        self.title(f"{APP_TITLE}  —  configure, validate and simulate robots  ·  {CREDIT}")
        ico = _make_icon()
        self._ico = ico
        if ico:
            try:
                self.iconbitmap(ico)
            except Exception:
                pass
        self.q: "queue.Queue" = queue.Queue()
        self.cal_runner = CalibrationRunner(self.q)
        self.tune_runner = AutotuneRunner(self.q)
        self.compile_runner = CompileRunner(self.q)

        # ---- model state ----
        if args.config:
            self.cfg = self._clean(RobotConfig.load(args.config))
            self.source_label = Path(args.config).name
            start_preset = self._preset_for_path(Path(args.config))
        else:
            self.cfg = self._clean(load_preset(DEFAULT_PRESET))
            self.source_label = Path(PRESETS[DEFAULT_PRESET]).name
            start_preset = DEFAULT_PRESET
        self.rep: Optional[Dict] = None
        self.cal: Optional[Dict] = None
        self.cal_fp: Optional[str] = None
        self.cal_state = "pending"
        self.tune: Optional[Dict] = None
        self.tune_before: Optional[Tuple[float, float, float]] = None
        self.tune_live: List[Tuple[int, float]] = []
        self.entries: Dict[str, Tuple[FieldSpec, Any]] = {}
        self.invalid: Dict[str, str] = {}
        self.derived: Dict[str, ctk.CTkLabel] = {}
        self._loading = False
        self._refresh_after = None
        self._busy_label = ""
        self._busy_t0 = 0.0
        self.launched: List[subprocess.Popen] = []
        self.smoke_log: Dict[str, Any] = {}
        self._closing = False
        self.hw_rep = None                 # hardware catalogue report (hexapod_twin.hardware)
        self.hw_tab = None                 # HardwareSensorsTab, built on first use
        self._hw_sync = False
        self.view = "config"

        # ---- UI ----
        self.preset_var = ctk.StringVar(value=start_preset)
        self.servo_var = ctk.StringVar(value=self._actuator_label(self.cfg))
        self.view_var = ctk.StringVar(value="Configurator")
        self.scenario_var = ctk.StringVar(value="arena")
        self.mode_var = ctk.StringVar(value="AUTO")
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self._build_header()
        self._build_toolbar()
        self._build_body()
        self._build_statusbar()
        self._populate()
        self._refresh_now()

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.bind("<Control-s>", lambda e: self.on_save())
        self.bind("<Control-o>", lambda e: self.on_load())
        self.bind("<F5>", lambda e: self.on_calibrate())
        self.bind("<Control-h>", lambda e: self.toggle_view())
        self.after(120, self._poll)
        self.after(300, self.cal_runner.warm_up)
        self._place_window()

    # ==================================================================
    # layout
    # ==================================================================
    def _work_area_logical(self) -> Tuple[float, float]:
        """Size of the primary monitor's work area (screen minus taskbar) in logical px
        (= physical px / Windows scaling)."""
        sim = simulated_screen()
        if sim:
            w, h, s = sim
            return w / s, h / s - TASKBAR_H
        try:
            dpi = ctk.ScalingTracker.get_window_dpi_scaling(self) or 1.0
        except Exception:
            dpi = 1.0
        if sys.platform == "win32":
            try:
                import ctypes.wintypes as wt
                r = wt.RECT()
                if ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0):   # SPI_GETWORKAREA
                    return (r.right - r.left) / dpi, (r.bottom - r.top) / dpi
            except Exception:
                pass
        return self.winfo_screenwidth() / dpi, self.winfo_screenheight() / dpi - TASKBAR_H

    def _fit_ui_scale(self) -> float:
        """Scale the whole UI down on small screens (projectors, 125-175 % Windows scaling)
        so the window, toolbar and report always fit. --ui-scale overrides it."""
        req = float(getattr(self.args, "ui_scale", 0.0) or 0.0)
        try:
            ww, wh = self._work_area_logical()
        except Exception:
            ww, wh = DESIGN_W, DESIGN_H + TITLEBAR_H
        self._work_logical = (ww, wh)
        if req > 0:
            f = req
        else:
            f = min(1.0, ww / DESIGN_W, (wh - TITLEBAR_H) / DESIGN_H)
            f = max(0.6, math.floor(f * 100) / 100.0)
        if abs(f - 1.0) > 1e-3:
            ctk.set_widget_scaling(f)
            ctk.set_window_scaling(f)
            try:     # matplotlib's TkAgg derives its device pixel ratio from 'tk scaling'
                self.tk.call("tk", "scaling", float(self.tk.call("tk", "scaling")) * f)
            except Exception:
                pass
        print(f"[studio] screen work area {ww:.0f}x{wh:.0f} logical px -> UI scale {f:.2f}", flush=True)
        return f

    def _place_window(self):
        f = self.ui_factor
        ww, wh = self._work_logical
        # sizes passed to geometry()/minsize() are multiplied by the UI scale by customtkinter
        cw, ch = (ww - 8) / f, (wh - TITLEBAR_H - 8) / f
        self.minsize(int(min(1180, cw)), int(min(700, ch)))
        if simulated_screen():
            self.geometry(f"{int(ww / f)}x{int((wh - TITLEBAR_H) / f)}+0+0")
            return
        self.geometry(f"{int(min(1500, cw))}x{int(min(900, ch))}+10+10")
        if not self.args.no_zoom and sys.platform == "win32":
            self.after(50, lambda: self.state("zoomed"))

    def _btn(self, parent, text, cmd, kind="secondary", width=120, **kw):
        styles = {
            "primary": dict(fg_color=T.GOLD, hover_color=T.GOLD_HI, text_color="#17120A", border_width=0),
            "secondary": dict(fg_color=T.CARD_HI, hover_color=T.NAVY_HI, text_color=T.TEXT, border_width=1,
                              border_color=T.BORDER),
            "accent": dict(fg_color=T.NAVY, hover_color=T.NAVY_HI, text_color=T.GOLD, border_width=2,
                           border_color=T.GOLD),
        }
        return ctk.CTkButton(parent, text=text, command=cmd, width=width, height=32, corner_radius=7,
                             font=font(12, "bold" if kind != "secondary" else "normal"), **styles[kind], **kw)

    def _option(self, parent, var, values, cmd=None, width=150):
        return ctk.CTkOptionMenu(parent, variable=var, values=values, command=cmd, width=width, height=30,
                                 fg_color=T.CARD_HI, button_color=T.NAVY_HI, button_hover_color=T.GOLD_DARK,
                                 text_color=T.TEXT, dropdown_fg_color=T.CARD_HI, dropdown_hover_color=T.NAVY_HI,
                                 dropdown_text_color=T.TEXT, font=font(12), dropdown_font=font(12),
                                 corner_radius=7, dynamic_resizing=False)

    def _build_header(self):
        hd = ctk.CTkFrame(self, fg_color=T.PANEL, corner_radius=0, height=60)
        hd.grid(row=0, column=0, sticky="ew")
        hd.grid_columnconfigure(1, weight=1)
        S = 46
        try:
            self._logo_img = ctk.CTkImage(light_image=monogram(192), dark_image=monogram(192), size=(S, S))
            logo = ctk.CTkLabel(hd, text="", image=self._logo_img, width=S, height=S)
        except Exception:
            logo = ctk.CTkLabel(hd, text="TF", font=font(18, "bold"), text_color=T.GOLD, width=S, height=S)
        logo.grid(row=0, column=0, rowspan=2, padx=(16, 10), pady=7)
        ttl = ctk.CTkFrame(hd, fg_color="transparent")
        ttl.grid(row=0, column=1, sticky="sw", pady=(8, 0))
        ctk.CTkLabel(ttl, text=APP_NAME, font=font(20, "bold"), text_color=T.TEXT, anchor="w",
                     height=26).pack(side="left")
        ctk.CTkLabel(ttl, text=" Studio", font=font(20), text_color=T.GOLD, anchor="w", height=26).pack(side="left")
        ctk.CTkLabel(ttl, text=f"   {CREDIT}", font=font(11), text_color=T.TEXT_DIM, anchor="sw",
                     height=22).pack(side="left", pady=(4, 0))
        ctk.CTkLabel(hd, text="Configure  →  calibrate & validate  →  simulate.   MuJoCo physics digital twin with the "
                              "real robot's geometry and firmware algorithms.",
                     font=font(11), text_color=T.TEXT_MUTED, anchor="w", height=16).grid(row=1, column=1, sticky="nw",
                                                                                     pady=(0, 9))
        right = ctk.CTkFrame(hd, fg_color="transparent")
        right.grid(row=0, column=2, rowspan=2, padx=14)
        self.view_seg = ctk.CTkSegmentedButton(right, values=["Configurator", "Hardware & Sensors"],
                                               variable=self.view_var, height=32, font=font(12, "bold"),
                                               selected_color=T.GOLD_DARK, selected_hover_color=T.GOLD,
                                               unselected_color=T.CARD_HI, unselected_hover_color=T.NAVY_HI,
                                               fg_color=T.CARD_HI, text_color=T.TEXT,
                                               command=lambda v: self.show_view("hardware" if v.startswith("Hard")
                                                                                else "config"))
        self.view_seg.pack(side="left", padx=(0, 18))
        Tooltip(self.view_seg, "Configurator: geometry, servos, gait, control and power, with the calibration "
                               "report.  Hardware & Sensors: parts per category, sensors, live hardware validation "
                               "and the bill of materials.  Ctrl+H switches.")
        ctk.CTkLabel(right, text="Robot", font=font(11), text_color=T.TEXT_MUTED).pack(side="left", padx=(0, 8))
        self.preset_menu = self._option(right, self.preset_var, list(PRESETS.keys()), self.on_preset, width=232)
        self.preset_menu.pack(side="left", padx=(0, 10))
        Tooltip(self.preset_menu, "Load a ready-made robot. 'Hexapod H1 (as built)' = the physically built robot "
                                  "(configs/hexapod_default.json); 'Hexapod Mk2 (virtual prototype)' adds the "
                                  "simulated sensor suite. Editing any value switches to 'Custom'.")
        b = self._btn(right, "Load…", self.on_load, width=72)
        b.pack(side="left", padx=4)
        Tooltip(b, "Open a robot configuration (JSON).  Ctrl+O")
        b = self._btn(right, "Save…", self.on_save, width=72)
        b.pack(side="left", padx=4)
        Tooltip(b, "Save the current configuration as JSON.  Ctrl+S")

    def _sep(self, parent):
        f = ctk.CTkFrame(parent, width=1, height=28, fg_color=T.BORDER, corner_radius=0)
        f.pack(side="left", padx=12)
        return f

    def _build_toolbar(self):
        tb = ctk.CTkFrame(self, fg_color=T.BG, corner_radius=0)
        tb.grid(row=1, column=0, sticky="ew", padx=12, pady=(8, 4))
        self.btn_cal = self._btn(tb, "▶  Calibrate & Validate", self.on_calibrate, "primary", width=196)
        self.btn_cal.pack(side="left")
        Tooltip(self.btn_cal, "Static analysis (instant) + a short MuJoCo physics run: arm, stand up, hold 3 s, "
                              "walk 4 s at full speed. Measures body sag, joint tracking, currents and servo load.  F5")
        self.btn_tune = self._btn(tb, "Auto-tune PID", self.on_autotune, width=132)
        self.btn_tune.pack(side="left", padx=(8, 0))
        Tooltip(self.btn_tune, "Search the heading PID gains (Kp, Ki, Kd) with ~60 headless physics runs in parallel "
                               "(grid + Nelder-Mead). The best gains are written into Control > Heading PID.")
        self._sep(tb)
        ctk.CTkLabel(tb, text="World", font=font(11), text_color=T.TEXT_MUTED).pack(side="left", padx=(0, 6))
        om = self._option(tb, self.scenario_var, SCENARIOS + _twin_worlds(), width=118)
        om.pack(side="left")
        Tooltip(om, "arena = 4 x 4 m room with obstacles (autonomous avoidance; opens as the 'lab' world in "
                    f"{APP_NAME}), flat = open floor, terrain = bumps and a 7° ramp (body levelling). The other "
                    "entries are the sandbox worlds (simulated test environments).")
        self.mode_seg = ctk.CTkSegmentedButton(tb, values=["AUTO", "MANUAL"], variable=self.mode_var, height=30,
                                               font=font(11, "bold"), selected_color=T.GOLD_DARK,
                                               selected_hover_color=T.GOLD, unselected_color=T.CARD_HI,
                                               unselected_hover_color=T.NAVY_HI, fg_color=T.CARD_HI,
                                               text_color=T.TEXT)
        self.mode_seg.pack(side="left", padx=8)
        Tooltip(self.mode_seg, "Start mode of the remote: AUTO = IR obstacle avoidance, MANUAL = drive with a "
                               "gamepad or the keyboard (WASD / Q E).")
        self.btn_launch = self._btn(tb, "▶  Simulate", self.on_launch, "accent", width=124)
        self.btn_launch.pack(side="left")
        Tooltip(self.btn_launch, f"Open this configuration in the {APP_NAME} app (Filament graphics, gamepad, HUD "
                                 "with Drive / Sensors / Systems pages; arena opens as the 'lab' world). "
                                 "Shift-click: the classic viewer with the Virtual Remote & Telemetry window.")
        self.btn_launch.bind("<Shift-Button-1>", lambda e: self.on_launch(legacy=True))
        self.btn_lab = self._btn(tb, "Sensor Lab", self.on_sensor_lab, width=104)
        self.btn_lab.pack(side="left", padx=(8, 0))
        Tooltip(self.btn_lab, "Open the Sensor Lab with this robot's sensors in the selected world (the classic "
                              "scenarios open the lab world). A robot without sensors opens the Hexapod Mk2 "
                              "sensor suite (virtual prototype).")
        self._sep(tb)
        b = self._btn(tb, "Export MJCF", self.on_export_mjcf, width=108)
        b.pack(side="left")
        Tooltip(b, "Save the MuJoCo model (XML) of this robot in the selected scenario.")
        self.btn_fw = self._btn(tb, "Export Config.h", self.on_export_fw, width=128)
        self.btn_fw.pack(side="left", padx=(8, 0))
        Tooltip(self.btn_fw, "Write digital_twin/exports/Config.h from the structure of the real "
                             "firmware/HexapodMain/Config.h with these values (6 legs x 3 DOF only), then check that "
                             "the sketch compiles for the Arduino Mega. The real firmware is never modified.")

    def _build_body(self):
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=2, column=0, sticky="nsew", padx=12, pady=(4, 6))
        body.grid_columnconfigure(0, weight=0, minsize=452)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)
        self.body = body
        self._build_left(body)
        self._build_right(body)

    # ------------------------------------------------------------------
    # Hardware & Sensors view
    # ------------------------------------------------------------------
    def _ensure_hw_tab(self) -> bool:
        if self.hw_tab is not None:
            return True
        try:
            from .hardware_tab import HardwareSensorsTab
            self.hw_tab = HardwareSensorsTab(self, get_cfg=lambda: self.cfg, set_cfg=self._on_hw_tab_cfg,
                                             status=lambda m: self._set_status(m),
                                             on_actuator=self.on_actuator, open_lab=self.on_sensor_lab)
        except Exception as e:
            self.hw_tab = None
            self._dialog("Hardware & Sensors unavailable", "The hardware catalogue could not be loaded.", "error",
                         f"{type(e).__name__}: {e}")
            return False
        return True

    def show_view(self, view: str):
        """'config' = the configurator; 'hardware' = the Hardware & Sensors tab."""
        if view == "hardware" and not self._ensure_hw_tab():
            view = "config"
        self.view = view
        self.view_var.set("Hardware & Sensors" if view == "hardware" else "Configurator")
        if view == "hardware":
            self.body.grid_remove()
            self.hw_tab.grid(row=2, column=0, sticky="nsew", padx=2, pady=(0, 0))
            self.hw_tab.reload_from_cfg()
            self._set_status("Hardware & Sensors: pick parts and sensors; every check uses typical datasheet values. "
                             "Changes apply to this robot (validation, Simulate, Sensor Lab).")
        else:
            if self.hw_tab is not None:
                self.hw_tab.grid_remove()
            self.body.grid()
            self._schedule_refresh(30)

    def toggle_view(self):
        self.show_view("config" if self.view == "hardware" else "hardware")

    def _on_hw_tab_cfg(self, new_cfg):
        """The Hardware & Sensors tab changed parts / sensors: copy them into the Studio's config."""
        if self._hw_sync:
            return
        hw_new = _clean_hw(getattr(new_cfg, "hardware", None) or {})
        sens_new = list(getattr(new_cfg, "sensors", None) or [])
        hw_old = _clean_hw(getattr(self.cfg, "hardware", None) or {})
        sens_old = list(getattr(self.cfg, "sensors", None) or [])
        if json.dumps(hw_new, sort_keys=True, default=str) == json.dumps(hw_old, sort_keys=True, default=str)                 and json.dumps(sens_new, sort_keys=True, default=str) == json.dumps(sens_old, sort_keys=True, default=str):
            return
        old_bat = hw_old.get("battery")
        self.cfg.hardware = hw_new
        self.cfg.sensors = sens_new
        if hw_new.get("battery") != old_bat:
            self._battery_to_power(hw_new.get("battery"))
        if hw_new.get("regulator") != hw_old.get("regulator"):
            self._regulator_to_power(hw_new.get("regulator"))
        self._mark_custom()
        self._sync_hw_widgets()
        self._schedule_refresh()
        sm = hw_new.get("servo_model")          # a tab preset picked other servos: apply that actuator profile
        db = _actuator_db()
        if sm and db is not None:
            try:
                want = db.get_profile(sm).id
            except Exception:
                want = None
            cur = self._actuator_of(self.cfg)
            if want and (cur is None or cur.id != want):
                self.after(1, lambda: self.on_actuator(want))

    # ------------------------------------------------------------------
    # actuator profile / power parts / systems model
    # ------------------------------------------------------------------
    @staticmethod
    def _clean(cfg: RobotConfig) -> RobotConfig:
        """Loaded configs: user-facing robot name (no institution name / 'concept' wording)."""
        try:
            cfg.name = clean_robot_name(cfg.name)
        except Exception:
            pass
        return cfg

    def _profiles(self):
        db = _actuator_db()
        return db.list_profiles() if db else []

    def _actuator_labels(self) -> List[str]:
        return [p.name.replace(" (as built)", "  · as built") for p in self._profiles()] + ["Custom"]

    def _profile_by_label(self, label):
        for p in self._profiles():
            if label in (p.name.replace(" (as built)", "  · as built"), p.name, p.id):
                return p
        return None

    def _actuator_of(self, cfg: RobotConfig):
        """The actuator profile matching cfg.servo (model name + torque at 4.8 / 6.0 V), else None."""
        sv = cfg.servo
        m = _norm_key(sv.model)
        for p in self._profiles():
            names = {_norm_key(a) for a in [p.id, p.name] + list(p.aliases)}
            if m in names and abs(sv.stall_torque_kgcm_6v - p.stall_torque_kgcm_at(6.0)) < 1e-6 \
                    and abs(sv.stall_torque_kgcm_4v8 - p.stall_torque_kgcm_at(4.8)) < 1e-6:
                return p
        return None

    def _actuator_label(self, cfg: RobotConfig) -> str:
        p = self._actuator_of(cfg)
        return p.name.replace(" (as built)", "  · as built") if p else "Custom"

    def on_actuator(self, label: str):
        """Actuator profile chosen (Configurator or Hardware & Sensors): systems.actuator_db.apply_profile."""
        db = _actuator_db()
        if label == "Custom" or db is None:
            self.cfg.servo.model = "Custom servo"
            self.servo_var.set("Custom")
            self._mark_custom()
            self._schedule_refresh()
            return
        p = self._profile_by_label(label)
        if p is None:
            try:
                p = db.get_profile(label)
            except Exception:
                self._set_status(f"Unknown actuator {label!r}", T.FAIL)
                return
        pack_v = self.cfg.power.cells * 3.7
        v_now = float(self.cfg.servo.supply_v)
        if p.type == "smart servo" or not (p.v_min <= v_now <= p.v_max):
            v = db.natural_supply_v(p, pack_v)
        else:
            v = v_now
        new = db.apply_profile(self.cfg, p.id, supply_v=v)
        hw = dict(getattr(new, "hardware", None) or {})
        hw["actuator"] = p.id
        hw["servo_model"] = p.id
        if p.type == "smart servo":
            hw["regulator"] = "none"          # smart servos run straight from the pack
        elif str(hw.get("regulator", "")).lower() == "none":
            hw.pop("regulator", None)
        new.hardware = _clean_hw(hw)
        self.cfg = new
        self._populate()
        self._mark_custom()
        self._set_status(f"Actuator {p.name}: stall {new.servo.stall_torque_kgcm():.1f} kg·cm at "
                         f"{new.servo.supply_v:.1f} V, {p.mass_g:.0f} g each (typical datasheet values; link masses "
                         f"adjusted).", T.OK)
        self._schedule_refresh(50)
        if self.hw_tab is not None:
            self.hw_tab.reload_from_cfg()

    def on_servo_preset(self, name: str):          # old name, kept for scripts
        self.on_actuator(name)

    def _hw(self) -> dict:
        hw = getattr(self.cfg, "hardware", None)
        if not isinstance(hw, dict):
            hw = {}
            self.cfg.hardware = hw
        return hw

    def _part_tip(self, key) -> str:
        names = self.sys_parts.get(key, {})
        p = names.get(self.sys_vars[key].get())
        if p is None:
            return "No regulator: the servos run straight from the battery (smart servos)."
        return f"{p.name}\n{p.short_specs()}\n\n{p.notes}"

    def _battery_to_power(self, key):
        hwapi = _hw_api()
        p = hwapi.catalog.get(key) if hwapi else None
        if p is None or p.category != "battery":
            return
        b = p["battery"]
        self.cfg.power.cells = int(b["cells"])
        self.cfg.power.capacity_mah = float(b["capacity_mah"])

    def _regulator_to_power(self, key):
        hwapi = _hw_api()
        p = hwapi.catalog.get(key) if hwapi else None
        if p is None or p.category != "regulator":
            return
        r = p["regulator"]
        lim = r.get("cc_limit_a") or r.get("peak_a") or r.get("continuous_a")
        if lim:
            self.cfg.power.buck_limit_a = float(lim)

    def on_power_part(self, key: str, label: str):
        if self._loading:
            return
        hw = self._hw()
        p = self.sys_parts.get(key, {}).get(label)
        if p is None:
            hw[key] = "none"
        else:
            hw[key] = p.id
            if key == "battery":
                self._battery_to_power(p.id)
            elif key == "regulator":
                self._regulator_to_power(p.id)
        self.cfg.hardware = _clean_hw(hw)
        self._after_hw_edit(f"{key.replace('_', ' ').capitalize()}: {label.strip()}.")

    def on_enclosure(self, label: str):
        if self._loading:
            return
        inv = {v: k for k, v in ENCLOSURE_LABELS.items()}
        hw = self._hw()
        hw["enclosure"] = inv.get(label, "enclosed")
        self.cfg.hardware = _clean_hw(hw)
        self._after_hw_edit(f"Enclosure: {label}.")

    def on_systems_switch(self, key: str):
        if self._loading:
            return
        hw = self._hw()
        on = bool(self.sys_switches[key].get())
        hw[key] = on
        if key == "systems" and on:
            hw.setdefault("couple_physics", True)
            p = self._actuator_of(self.cfg)
            hw.setdefault("actuator", p.id if p is not None else "mg995")
        self.cfg.hardware = _clean_hw(hw)
        if key == "systems":
            msg = ("Systems model ON: actuators, power tree and thermal network run in the simulation (Systems HUD "
                   "page)." if on else "Systems model OFF: the classic twin.")
        else:
            msg = f"Couple to physics {'ON' if on else 'OFF'}."
        self._after_hw_edit(msg)

    def _after_hw_edit(self, msg: str):
        self._sync_hw_widgets()
        self._populate_power_fields()
        self._mark_custom()
        self._set_status(msg)
        self._schedule_refresh(50)
        if self.hw_tab is not None:
            self.hw_tab.reload_from_cfg()

    def _populate_power_fields(self):
        was = self._loading
        self._loading = True
        try:
            for path in ("power.cells", "power.capacity_mah", "power.buck_limit_a"):
                it = self.entries.get(path)
                if it:
                    spec, w = it
                    w.delete(0, "end")
                    w.insert(0, spec.fmt(get_path(self.cfg, path)))
        finally:
            self._loading = was

    def _sync_hw_widgets(self):
        """Power-hardware pickers / switches and the actuator menu from self.cfg."""
        if not hasattr(self, "sys_vars"):
            return
        was = self._loading
        self._loading = True
        try:
            hw = dict(getattr(self.cfg, "hardware", None) or {})
            hwapi = _hw_api()
            C = getattr(hwapi, "catalog", None)
            for key, var in self.sys_vars.items():
                if key == "enclosure":
                    var.set(ENCLOSURE_LABELS.get(str(hw.get("enclosure", "enclosed")), ENCLOSURE_LABELS["enclosed"]))
                    continue
                names = self.sys_parts.get(key, {})
                v = hw.get(key)
                if key == "battery" and v in (None, ""):
                    try:
                        from ..hardware.validate import _battery_from_cfg
                        v = _battery_from_cfg(self.cfg).id
                    except Exception:
                        v = "lipo_3s_2200"
                if v in (None, ""):
                    v = {"regulator": "szbk_20a", "logic_regulator": "lm2596"}.get(key)
                if isinstance(v, str) and v.lower() in ("none", "direct"):
                    var.set(NO_REGULATOR)
                    continue
                p = C.get(v) if C is not None else None
                lab = next((n for n, q in names.items() if p is not None and q.id == p.id), None)
                var.set(lab or (next(iter(names)) if names else ""))
            for key, sw in self.sys_switches.items():
                on = bool(hw.get(key, bool(hw.get("systems")) if key == "couple_physics" else False))
                (sw.select if on else sw.deselect)()
            self.sys_switches["couple_physics"].configure(state="normal" if hw.get("systems") else "disabled")
            self.servo_var.set(self._actuator_label(self.cfg))
            self._update_sys_info()
        finally:
            self._loading = was

    def _update_sys_info(self):
        hw = dict(getattr(self.cfg, "hardware", None) or {})
        p = self._actuator_of(self.cfg)
        try:
            if p is not None:
                lat = ""
                try:
                    frame = 1.0 if p.type == "smart servo" else 1000.0 / float(hw.get("pwm_hz", 50.0) or 50.0)
                    ms = 0.5 * frame + float(p.electronics_latency_ms)
                    lat = f"  ·  latency ≈ {ms:.0f} ms" if ms >= 1.5 else f"  ·  latency ≈ {ms:.1f} ms"
                except Exception:
                    lat = ""
                self.actuator_info.configure(
                    text=f"{p.type}  ·  {p.v_min:.1f}-{p.v_max:.1f} V  ·  {p.mass_g:.0f} g{lat}  ·  typical "
                         "datasheet values")
            else:
                self.actuator_info.configure(text="Custom servo: edit the datasheet fields below.")
        except Exception:
            pass
        if hw.get("systems"):
            txt = (f"→ systems model ON: {self.cfg.servo.model} actuators, power tree, thermal network"
                   + ("; coupled to the physics" if hw.get("couple_physics", True) else "; observe only"))
            col = T.OK
        else:
            txt = "→ systems model off: the classic twin (switch it on for the Systems HUD page)"
            col = T.TEXT_DIM
        self.sys_info.configure(text=txt, text_color=col)

    # ------------------------------------------------------------------
    # left: parameter forms
    # ------------------------------------------------------------------
    def _build_left(self, body):
        left = ctk.CTkFrame(body, fg_color=T.PANEL, corner_radius=10, width=452)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)
        left.grid_propagate(False)
        self.tabs = ctk.CTkTabview(left, fg_color=T.PANEL, corner_radius=8, border_width=0,
                                   segmented_button_fg_color=T.CARD, segmented_button_selected_color=T.GOLD_DARK,
                                   segmented_button_selected_hover_color=T.GOLD,
                                   segmented_button_unselected_color=T.CARD,
                                   segmented_button_unselected_hover_color=T.NAVY_HI, text_color=T.TEXT,
                                   segmented_button_font=font(11, "bold"), anchor="w")
        self.tabs.grid(row=0, column=0, sticky="nsew", padx=6, pady=(0, 4))
        self.sec_frames: Dict[str, Any] = {}
        for tab, sections in SECTIONS:
            t = self.tabs.add(tab)
            t.grid_columnconfigure(0, weight=1)
            t.grid_rowconfigure(0, weight=1)
            sf = ctk.CTkScrollableFrame(t, fg_color=T.PANEL, scrollbar_button_color=T.BORDER,
                                        scrollbar_button_hover_color=T.GOLD_DARK, corner_radius=0)
            sf.grid(row=0, column=0, sticky="nsew")
            sf.grid_columnconfigure(0, weight=1)
            r = 0
            if tab == "Power":
                r = self._systems_section(sf, r)
            for title, note, fields in sections:
                if tab == "Joints & Servos" and title == "Servo":
                    r = self._servo_preset_row(sf, r)
                sec = self._section(sf, r, title, note, fields)
                self.sec_frames[title] = sec
                r += 1
                if tab == "Morphology" and title == "Robot":
                    self.mount_section = ctk.CTkFrame(sf, fg_color="transparent")
                    self.mount_section.grid(row=r, column=0, sticky="ew", padx=4, pady=(2, 6))
                    self.mount_section.grid_columnconfigure(0, weight=1)
                    r += 1
            self.sec_frames[tab] = sf
        # derived info labels
        self._derived_label("Mass", "mass")
        self._derived_label("Servo", "stall")
        self._derived_label("Gait", "vmax")
        self._derived_label("Battery", "vbat")
        # help panel
        hp = ctk.CTkFrame(left, fg_color=T.CARD, corner_radius=8)
        hp.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        hp.grid_columnconfigure(0, weight=1)
        self.help_title = ctk.CTkLabel(hp, text="", font=font(12, "bold"), text_color=T.GOLD, anchor="w", height=18)
        self.help_title.grid(row=0, column=0, sticky="ew", padx=10, pady=(7, 0))
        self.help_text = ctk.CTkLabel(hp, text="", font=font(11), text_color=T.TEXT_MUTED, anchor="nw",
                                      justify="left", wraplength=410, height=46)
        self.help_text.grid(row=1, column=0, sticky="ew", padx=10, pady=(1, 7))
        self._help_default()

    def _servo_preset_row(self, parent, r):
        fr = ctk.CTkFrame(parent, fg_color="transparent")
        fr.grid(row=r, column=0, sticky="ew", padx=4, pady=(8, 0))
        fr.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(fr, text="Actuator profile", font=font(12), text_color=T.TEXT, anchor="w").grid(
            row=0, column=0, sticky="w", padx=(10, 4))
        om = self._option(fr, self.servo_var, self._actuator_labels(), lambda v: self.on_actuator(v), width=236)
        om.grid(row=0, column=1, sticky="e", padx=(0, 40))
        self.actuator_menu = om
        Tooltip(om, "Actuator library (hexapod_twin.systems.actuator_db): fills torque, speed, current, mass and "
                    "size from typical datasheet values at the supply voltage, and adjusts the link masses. "
                    "MG995 = the real robot. Custom = edit the fields below.")
        self.actuator_info = ctk.CTkLabel(fr, text="", font=font(10), text_color=T.TEXT_DIM, anchor="w",
                                          justify="left", wraplength=370, height=14)
        self.actuator_info.grid(row=1, column=0, columnspan=2, sticky="ew", padx=(10, 4), pady=(2, 0))
        return r + 1

    # ---- power hardware + systems model (Power tab) ----
    def _systems_section(self, parent, r):
        sec = ctk.CTkFrame(parent, fg_color="transparent")
        sec.grid(row=r, column=0, sticky="ew", padx=4, pady=(10, 2))
        sec.grid_columnconfigure(0, weight=1)
        SectionHeader(sec, "Power hardware & systems model",
                      "Catalogue parts (typical values). Validation and Simulate use them.").grid(
            row=0, column=0, columnspan=3, sticky="ew", padx=6, pady=(0, 4))
        hwapi = _hw_api()
        C = getattr(hwapi, "catalog", None)
        self.sys_vars: Dict[str, Any] = {}
        self.sys_parts: Dict[str, Dict[str, Any]] = {}
        rows = []
        if C is not None:
            rows = [("battery", "Battery", C.by_category("battery"), None,
                     "LiPo pack from the catalogue; also sets cells and capacity below."),
                    ("regulator", "Servo regulator", C.regulators("servo"), NO_REGULATOR,
                     "Buck / BEC feeding the servo rail; sets the servo current limit below. None = smart servos "
                     "straight from the pack."),
                    ("logic_regulator", "Logic regulator", C.regulators("logic") + C.regulators("sensor"), None,
                     "Regulator of the MCU / radio / IMU rail.")]
        k = 1
        for key, label, parts, none_label, tip in rows:
            names = {_part_label(p): p for p in parts}
            self.sys_parts[key] = names
            var = ctk.StringVar()
            lab = ctk.CTkLabel(sec, text=label, font=font(12), text_color=T.TEXT, anchor="w", height=26)
            lab.grid(row=k, column=0, sticky="w", padx=(10, 6), pady=2)
            vals = list(names) + ([none_label] if none_label else [])
            om = self._option(sec, var, vals, lambda v, kk=key: self.on_power_part(kk, v), width=236)
            om.grid(row=k, column=1, columnspan=2, sticky="e", padx=(0, 36), pady=2)
            Tooltip(lab, tip)
            Tooltip(om, lambda kk=key: self._part_tip(kk))
            self.sys_vars[key] = var
            k += 1
        var = ctk.StringVar()
        ctk.CTkLabel(sec, text="Enclosure", font=font(12), text_color=T.TEXT, anchor="w", height=26).grid(
            row=k, column=0, sticky="w", padx=(10, 6), pady=2)
        om = self._option(sec, var, list(ENCLOSURE_LABELS.values()), lambda v: self.on_enclosure(v), width=236)
        om.grid(row=k, column=1, columnspan=2, sticky="e", padx=(0, 36), pady=2)
        Tooltip(om, "Shell around the electronics: closed (as built), vents at the buck, or vents + a 30 mm fan. "
                    "Sets the buck / shell-air thermal model (model estimate).")
        self.sys_vars["enclosure"] = var
        k += 1
        self.sys_switches = {}
        for key, label, tip in (
                ("systems", "Systems model",
                 "Engineering-physics layer in the simulation: actuator latency and torque limits, battery + "
                 "regulators + rails, and the whole-robot thermal network (typical values, model estimates). The "
                 "app's Systems HUD page shows it live. Off = the classic twin (bit-identical baseline)."),
                ("couple_physics", "Physics coupling",
                 "With the systems model on: rail sag and winding temperature derate the servo torque, a burnt "
                 "winding goes limp and a failed buck cuts the servo rail.")):
            lab = ctk.CTkLabel(sec, text=label, font=font(12), text_color=T.TEXT, anchor="w", height=26)
            lab.grid(row=k, column=0, sticky="w", padx=(10, 6), pady=2)
            sw = ctk.CTkSwitch(sec, text="", width=46, progress_color=T.GOLD, button_color=T.TEXT,
                               button_hover_color="#FFFFFF", fg_color=T.BORDER,
                               command=lambda kk=key: self.on_systems_switch(kk))
            sw.grid(row=k, column=1, sticky="e", padx=(0, 4), pady=2)
            tag = ctk.CTkLabel(sec, text="SIM", font=font(9, "bold"), text_color=T.TEXT_DIM, width=30, height=26)
            tag.grid(row=k, column=2, sticky="e", padx=(2, 6))
            Tooltip(lab, tip)
            self.sys_switches[key] = sw
            k += 1
        self.sys_info = ctk.CTkLabel(sec, text="", font=font(11), text_color=T.INFO, anchor="w", justify="left",
                                     wraplength=370, height=16)
        self.sys_info.grid(row=k, column=0, columnspan=3, sticky="ew", padx=10, pady=(3, 2))
        return r + 1

    def _section(self, parent, r, title, note, fields):
        sec = ctk.CTkFrame(parent, fg_color="transparent")
        sec.grid(row=r, column=0, sticky="ew", padx=4, pady=(10, 2))
        sec.grid_columnconfigure(0, weight=1)
        SectionHeader(sec, title, note).grid(row=0, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 4))
        for k, spec in enumerate(fields):
            self._field_row(sec, k + 1, spec)
        sec._next_row = len(fields) + 1
        return sec

    def _derived_label(self, section, key):
        sec = self.sec_frames.get(section)
        if sec is None:
            return
        lab = ctk.CTkLabel(sec, text="", font=font(11), text_color=T.INFO, anchor="w", justify="left",
                           wraplength=400, height=16)
        lab.grid(row=sec._next_row, column=0, columnspan=4, sticky="ew", padx=10, pady=(3, 2))
        self.derived[key] = lab

    def _field_row(self, parent, row, spec: FieldSpec):
        lab = ctk.CTkLabel(parent, text=spec.label, font=font(12), text_color=T.TEXT, anchor="w", height=26)
        lab.grid(row=row, column=0, sticky="w", padx=(10, 6), pady=2)
        w = self._make_input(parent, spec)
        if spec.kind in ("choice", "text"):
            w.grid(row=row, column=1, columnspan=2, sticky="e", pady=2)
        else:
            w.grid(row=row, column=1, sticky="e", pady=2)
            ctk.CTkLabel(parent, text=spec.unit, font=font(11), text_color=T.TEXT_MUTED, anchor="w", width=70,
                         height=26).grid(row=row, column=2, sticky="w", padx=(6, 0))
        tag_txt, tag_col = ("FW", T.GOLD) if spec.fw else (("SIM", T.TEXT_DIM) if spec.sim_only else ("", T.TEXT_DIM))
        tag = ctk.CTkLabel(parent, text=tag_txt, font=font(9, "bold"), text_color=tag_col, width=30, height=26)
        tag.grid(row=row, column=3, sticky="e", padx=(2, 6))
        for wd in (lab, tag):
            wd.bind("<Enter>", lambda e, s=spec: self._help(s), add="+")
            Tooltip(wd, lambda s=spec: self._help_tip(s))
        lab._spec = spec

    def _make_input(self, parent, spec: FieldSpec):
        if spec.kind in ("float", "int", "text"):
            e = ctk.CTkEntry(parent, width=200 if spec.kind == "text" else 92, height=26, corner_radius=6,
                             fg_color=T.CARD, border_color=T.BORDER, border_width=1, text_color=T.TEXT,
                             font=font(12), justify="left" if spec.kind == "text" else "right")
            e.bind("<KeyRelease>", lambda ev, s=spec: self._on_entry(s), add="+")
            e.bind("<FocusIn>", lambda ev, s=spec: self._help(s), add="+")
            e.bind("<FocusOut>", lambda ev, s=spec: self._reformat(s), add="+")
            e.bind("<Return>", lambda ev, s=spec: self._reformat(s), add="+")
            e.bind("<Enter>", lambda ev, s=spec: self._help(s), add="+")
            self.entries[spec.path] = (spec, e)
            return e
        if spec.kind == "choice":
            vals = [str(c) for c in spec.choices]
            sb = ctk.CTkSegmentedButton(parent, values=vals, height=26, font=font(11, "bold"),
                                        selected_color=T.GOLD_DARK, selected_hover_color=T.GOLD,
                                        unselected_color=T.CARD, unselected_hover_color=T.NAVY_HI,
                                        fg_color=T.CARD, text_color=T.TEXT,
                                        command=lambda v, s=spec: self._on_choice(s, v))
            safe_bind(sb, "<Enter>", lambda ev, s=spec: self._help(s))
            self.entries[spec.path] = (spec, sb)
            return sb
        if spec.kind == "bool":
            sw = ctk.CTkSwitch(parent, text="", width=46, progress_color=T.GOLD, button_color=T.TEXT,
                               button_hover_color="#FFFFFF", fg_color=T.BORDER,
                               command=lambda s=spec: self._on_bool(s))
            safe_bind(sw, "<Enter>", lambda ev, s=spec: self._help(s))
            self.entries[spec.path] = (spec, sw)
            return sw
        raise ValueError(spec.kind)

    # ---- mount editor (measured layout) ----
    def _rebuild_mounts(self):
        for p in [p for p in self.entries if p.startswith("leg_mounts.")]:
            del self.entries[p]
            self.invalid.pop(p, None)
        for wdg in self.mount_section.winfo_children():
            wdg.destroy()
        if self.cfg.layout != "measured":
            self.mount_section.grid_remove()
            return
        self.mount_section.grid()
        SectionHeader(self.mount_section, "Leg mounts (coxa pivots)",
                      "X forward, Y left, angle = neutral coxa direction, CCW from +X.").grid(
            row=0, column=0, columnspan=5, sticky="ew", padx=6, pady=(4, 4))
        grid = ctk.CTkFrame(self.mount_section, fg_color="transparent")
        grid.grid(row=1, column=0, sticky="ew", padx=6)
        for c, (txt, w) in enumerate((("Leg", 46), ("X  [mm]", 96), ("Y  [mm]", 96), ("Angle  [deg]", 96))):
            ctk.CTkLabel(grid, text=txt, font=font(10, "bold"), text_color=T.TEXT_MUTED, width=w,
                         anchor="e" if c else "w", height=18).grid(row=0, column=c, padx=3, sticky="ew")
        for i, m in enumerate(self.cfg.leg_mounts):
            ctk.CTkLabel(grid, text=m.name, font=font(11, "bold"), text_color=T.GOLD, width=46, anchor="w",
                         height=24).grid(row=i + 1, column=0, padx=3, pady=1, sticky="w")
            specs = [
                FieldSpec(f"leg_mounts.{i}.x_mm", f"{m.name} pivot X", "mm", lo=-600, hi=600, decimals=3, fw="LEG_X",
                          help=f"Coxa pivot of {m.name}: X (forward) position in the body frame."),
                FieldSpec(f"leg_mounts.{i}.y_mm", f"{m.name} pivot Y", "mm", lo=-600, hi=600, decimals=3, fw="LEG_Y",
                          help=f"Coxa pivot of {m.name}: Y (left) position. Left legs have Y > 0."),
                FieldSpec(f"leg_mounts.{i}.angle_deg", f"{m.name} mount angle", "deg", lo=-180, hi=180, decimals=2,
                          fw="LEG_MOUNT_DEG", help=f"Neutral coxa direction of {m.name}, degrees CCW from +X."),
            ]
            for c, sp in enumerate(specs):
                e = self._make_input(grid, sp)
                e.configure(width=96, height=24)
                e.grid(row=i + 1, column=c + 1, padx=3, pady=1)
                e.delete(0, "end")
                e.insert(0, sp.fmt(get_path(self.cfg, sp.path)))

    # ==================================================================
    # right: previews + report
    # ==================================================================
    def _build_right(self, body):
        right = ctk.CTkFrame(body, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1, minsize=260)
        self.rtabs = ctk.CTkTabview(right, fg_color=T.PANEL, corner_radius=10, border_width=0,
                                    segmented_button_fg_color=T.CARD, segmented_button_selected_color=T.GOLD_DARK,
                                    segmented_button_selected_hover_color=T.GOLD,
                                    segmented_button_unselected_color=T.CARD,
                                    segmented_button_unselected_hover_color=T.NAVY_HI, text_color=T.TEXT,
                                    segmented_button_font=font(11, "bold"), anchor="w")
        self.rtabs.grid(row=0, column=0, sticky="nsew")
        g = self.rtabs.add("Geometry preview")
        a = self.rtabs.add("Auto-tune PID")
        # geometry figure
        g.grid_columnconfigure(0, weight=1)
        g.grid_rowconfigure(0, weight=1)
        self.fig = Figure(figsize=(8, 3), dpi=100, facecolor=T.PANEL, layout="constrained")
        self.ax_top = self.fig.add_subplot(1, 2, 1)
        self.ax_side = self.fig.add_subplot(1, 2, 2)
        self.fig.get_layout_engine().set(w_pad=0.06, h_pad=0.04, wspace=0.06)
        self.canvas = FigureCanvasTkAgg(self.fig, master=g)
        self.canvas.get_tk_widget().configure(bg=T.PANEL, highlightthickness=0)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        # auto-tune tab
        a.grid_columnconfigure(0, weight=1)
        a.grid_columnconfigure(1, weight=0, minsize=330)
        a.grid_rowconfigure(0, weight=1)
        self.fig_tune = Figure(figsize=(5, 3), dpi=100, facecolor=T.PANEL, layout="constrained")
        self.ax_tune = self.fig_tune.add_subplot(1, 1, 1)
        self.canvas_tune = FigureCanvasTkAgg(self.fig_tune, master=a)
        self.canvas_tune.get_tk_widget().configure(bg=T.PANEL, highlightthickness=0)
        self.canvas_tune.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self._build_tune_panel(a)
        draw_convergence(self.ax_tune, [])
        # report
        self._build_report(right)

    def _build_tune_panel(self, parent):
        p = ctk.CTkFrame(parent, fg_color=T.CARD, corner_radius=8, width=330)
        p.grid(row=0, column=1, sticky="nsew", padx=(8, 4), pady=4)
        p.grid_columnconfigure(0, weight=1)
        p.grid_columnconfigure((1, 2), weight=0, minsize=80)
        head = ctk.CTkFrame(p, fg_color="transparent")
        head.grid(row=0, column=0, columnspan=3, sticky="ew", padx=(12, 8), pady=(8, 0))
        head.grid_columnconfigure(0, weight=1)
        ttl = ctk.CTkLabel(head, text="HEADING PID AUTO-TUNE", font=font(11, "bold"), text_color=T.GOLD, anchor="w",
                           height=24)
        ttl.grid(row=0, column=0, sticky="w")
        Tooltip(ttl, "Cost = heading IAE of a 10 s straight walk with servo imperfections + a 60\u00b0 autonomous "
                     "turn step (overshoot, settling time) + an oscillation penalty on the turn-rate command. "
                     "Search: coarse grid, then Nelder-Mead, each candidate = 2 headless MuJoCo runs.")
        self.btn_apply_tuned = ctk.CTkButton(head, text="Apply", width=58, height=24, corner_radius=6, font=font(11),
                                             fg_color=T.CARD_HI, hover_color=T.NAVY_HI, text_color=T.TEXT,
                                             border_width=1, border_color=T.BORDER, state="disabled",
                                             command=lambda: self._apply_gains("tuned"))
        self.btn_apply_tuned.grid(row=0, column=1, padx=(4, 0))
        Tooltip(self.btn_apply_tuned, "Write the tuned gains into Control > Heading PID")
        self.btn_revert = ctk.CTkButton(head, text="Revert", width=62, height=24, corner_radius=6, font=font(11),
                                        fg_color=T.CARD_HI, hover_color=T.NAVY_HI, text_color=T.TEXT,
                                        border_width=1, border_color=T.BORDER, state="disabled",
                                        command=lambda: self._apply_gains("before"))
        self.btn_revert.grid(row=0, column=2, padx=(6, 0))
        Tooltip(self.btn_revert, "Restore the gains used before the auto-tune")
        self.tune_info = ctk.CTkLabel(p, text="Press Auto-tune PID to search Kp / Ki / Kd in simulation.",
                                      font=font(10), text_color=T.TEXT_MUTED, anchor="w", justify="left",
                                      wraplength=300, height=16)
        self.tune_info.grid(row=1, column=0, columnspan=3, sticky="ew", padx=12, pady=(0, 2))
        self.tune_summary = ctk.CTkLabel(p, text="", font=font(11, "bold"), text_color=T.OK, anchor="w",
                                         justify="left", wraplength=300, height=18)
        self.tune_summary.grid(row=2, column=0, columnspan=3, sticky="ew", padx=12, pady=(0, 3))
        hdr = [("", "w"), ("Before", "e"), ("Tuned", "e")]
        for c, (t, an) in enumerate(hdr):
            ctk.CTkLabel(p, text=t, font=font(10, "bold"), text_color=T.TEXT_MUTED, anchor=an, height=16).grid(
                row=3, column=c, sticky="ew", padx=(12 if c == 0 else 2, 12 if c == 2 else 2))
        self.tune_rows: Dict[str, Tuple[ctk.CTkLabel, ctk.CTkLabel]] = {}
        rows = [("kp", "Kp"), ("ki", "Ki"), ("kd", "Kd"), ("cost", "Cost (lower = better)"),
                ("iae_walk", "Walk heading IAE [deg\u00b7s]"), ("overshoot_deg", "Turn overshoot [deg]"),
                ("turn_time_s", "60\u00b0 turn time [s]")]
        for k, (key, lab) in enumerate(rows):
            r = 4 + k
            ctk.CTkLabel(p, text=lab, font=font(11), text_color=T.TEXT, anchor="w", height=18).grid(
                row=r, column=0, sticky="w", padx=(12, 2))
            bl = ctk.CTkLabel(p, text="\u2014", font=ctk.CTkFont(family=T.MONO, size=12), text_color=T.TEXT_MUTED,
                              anchor="e", height=18)
            bl.grid(row=r, column=1, sticky="e", padx=2)
            tl = ctk.CTkLabel(p, text="\u2014", font=ctk.CTkFont(family=T.MONO, size=12, weight="bold"),
                              text_color=T.TEXT, anchor="e", height=18)
            tl.grid(row=r, column=2, sticky="e", padx=(2, 12))
            self.tune_rows[key] = (bl, tl)
        p.bind("<Configure>", lambda e: self._wrap_tune(p), add="+")

    def _wrap_tune(self, p):
        scale = ctk.ScalingTracker.get_widget_scaling(self)
        w = max(160, int(p.winfo_width() / scale) - 28)
        self.tune_info.configure(wraplength=w)
        self.tune_summary.configure(wraplength=w)

    def _build_report(self, right):
        rp = ctk.CTkFrame(right, fg_color=T.PANEL, corner_radius=10)
        rp.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        rp.grid_columnconfigure(0, weight=1)
        top = ctk.CTkFrame(rp, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 2))
        top.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(top, text="CALIBRATION & VALIDATION REPORT", font=font(13, "bold"), text_color=T.GOLD,
                     anchor="w", height=20).grid(row=0, column=0, sticky="w")
        self.cfg_summary = ctk.CTkLabel(top, text="", font=font(11), text_color=T.TEXT_MUTED, anchor="w", height=16)
        self.cfg_summary.grid(row=1, column=0, columnspan=3, sticky="w")
        self.verdict = ctk.CTkLabel(top, text="", font=font(12, "bold"), corner_radius=12, height=28)
        self.verdict.grid(row=0, column=2, sticky="e")
        # static cards
        hd = ctk.CTkFrame(rp, fg_color="transparent")
        hd.grid(row=1, column=0, sticky="ew", padx=12)
        ctk.CTkLabel(hd, text="Static analysis + hardware checks  ·  analytic, updates live", font=font(10, "bold"),
                     text_color=T.TEXT_MUTED, anchor="w", height=16).pack(side="left")
        lk = ctk.CTkLabel(hd, text="Open Hardware & Sensors  ▸", font=font(10, "bold"), text_color=T.GOLD,
                          anchor="e", height=16, cursor="hand2")
        lk.pack(side="right")
        lk.bind("<Button-1>", lambda e: self.show_view("hardware"), add="+")
        Tooltip(lk, "Every hardware check with its fix, the part pickers, sensors and the bill of materials.")
        g1 = ctk.CTkFrame(rp, fg_color="transparent")
        g1.grid(row=2, column=0, sticky="ew", padx=8, pady=(2, 4))
        self.static_cards: List[CheckCard] = []
        for k in range(12):
            g1.grid_columnconfigure(k % 6, weight=1, uniform="c")
            c = CheckCard(g1, "")
            c.grid(row=k // 6, column=k % 6, sticky="nsew", padx=4, pady=3)
            self.static_cards.append(c)
        hd2 = ctk.CTkFrame(rp, fg_color="transparent")
        hd2.grid(row=3, column=0, sticky="ew", padx=12, pady=(4, 0))
        hd2.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(hd2, text="Physics calibration  ·  MuJoCo: stand-up, 3 s stand, 4 s full-speed walk",
                     font=font(10, "bold"), text_color=T.TEXT_MUTED, anchor="w", height=16).grid(row=0, column=0,
                                                                                               sticky="w")
        self.phys_info = ctk.CTkLabel(hd2, text="", font=font(10), text_color=T.TEXT_DIM, anchor="e", height=16)
        self.phys_info.grid(row=0, column=1, sticky="e")
        g2 = ctk.CTkFrame(rp, fg_color="transparent")
        g2.grid(row=4, column=0, sticky="ew", padx=8, pady=(2, 4))
        self.phys_cards: List[CheckCard] = []
        for k in range(5):
            g2.grid_columnconfigure(k, weight=1, uniform="c")
            c = CheckCard(g2, "")
            c.grid(row=0, column=k, sticky="nsew", padx=4, pady=3)
            self.phys_cards.append(c)
        self.issues = ctk.CTkTextbox(rp, height=58, fg_color=T.BG, text_color=T.TEXT_MUTED, corner_radius=6,
                                     font=font(10), wrap="word", border_width=0, activate_scrollbars=True)
        self.issues.grid(row=5, column=0, sticky="ew", padx=12, pady=(2, 10))
        for tag, col in (("error", T.FAIL), ("warning", T.WARN), ("info", T.INFO), ("ok", T.OK)):
            self.issues.tag_config(tag, foreground=col)

    def _build_statusbar(self):
        sb = ctk.CTkFrame(self, fg_color=T.PANEL, corner_radius=0, height=30)
        sb.grid(row=3, column=0, sticky="ew")
        sb.grid_columnconfigure(1, weight=1)
        self.progress = ctk.CTkProgressBar(sb, width=220, height=8, progress_color=T.GOLD, fg_color=T.CARD_HI,
                                           corner_radius=4)
        self.progress.grid(row=0, column=0, padx=(14, 10), pady=10)
        self.progress.set(0)
        self.status = ctk.CTkLabel(sb, text="Ready.", font=font(11), text_color=T.TEXT_MUTED, anchor="w", height=18)
        self.status.grid(row=0, column=1, sticky="ew")
        ctk.CTkLabel(sb, text="SIMULATION — digital-twin results, not hardware measurements",
                     font=font(10, "bold"), text_color=T.GOLD_DARK, anchor="e", height=18).grid(row=0, column=2,
                                                                                            padx=14)

    # ==================================================================
    # help panel
    # ==================================================================
    def _help_default(self):
        self.help_title.configure(text="Parameter help", text_color=T.GOLD)
        self.help_text.configure(text="Hover or click a parameter to see what it does. FW = constant of the real "
                                      "firmware (Config.h), SIM = simulation-only parameter. Previews and the static "
                                      "report update as you type.", text_color=T.TEXT_MUTED)

    def _help_tip(self, spec: FieldSpec) -> str:
        parts = [spec.help]
        rt = spec.range_text()
        if rt:
            parts.append(f"Range: {rt}")
        if spec.fw:
            parts.append(f"Firmware constant: {spec.fw}")
        if spec.sim_only:
            parts.append("Simulation-only parameter")
        return "\n".join(p for p in parts if p)

    def _help(self, spec: FieldSpec):
        err = self.invalid.get(spec.path)
        if err:
            self.help_title.configure(text=f"⚠  {spec.label}: invalid value", text_color=T.FAIL)
            self.help_text.configure(text=err + (f"   (allowed: {spec.range_text()})" if spec.range_text() else ""),
                                     text_color=T.FAIL)
            return
        tag = f"   ·   firmware {spec.fw}" if spec.fw else ("   ·   simulation only" if spec.sim_only else "")
        rng = f"   ·   range {spec.range_text()}" if spec.range_text() else ""
        self.help_title.configure(text=spec.label + (f"  [{spec.unit}]" if spec.unit else ""), text_color=T.GOLD)
        self.help_text.configure(text=spec.help + rng + tag, text_color=T.TEXT_MUTED)

    # ==================================================================
    # form <-> config
    # ==================================================================
    def _populate(self):
        self._loading = True
        try:
            for path, (spec, w) in list(self.entries.items()):
                if path.startswith("leg_mounts."):
                    continue
                v = get_path(self.cfg, path)
                if spec.kind in ("float", "int", "text"):
                    w.configure(state="normal")          # a disabled CTkEntry ignores insert/delete
                    w.delete(0, "end")
                    w.insert(0, spec.fmt(v))
                    w.configure(border_color=T.BORDER, border_width=1)
                elif spec.kind == "choice":
                    w.set(str(v))
                elif spec.kind == "bool":
                    (w.select if v else w.deselect)()
            self.invalid = {k: v for k, v in self.invalid.items() if k.startswith("leg_mounts.")}
            self._sync_hw_widgets()
            self._rebuild_mounts()
            self._update_enables()
        finally:
            self._loading = False

    def _update_enables(self):
        dof2 = self.cfg.dof_per_leg == 2
        for p in ("joint_limits_deg.tibia.0", "joint_limits_deg.tibia.1"):
            self._set_enabled(p, not dof2)
        ell = self.cfg.layout == "ellipse"
        for p in ("body_length_mm", "body_width_mm", "corner_splay_deg"):
            self._set_enabled(p, ell)
        lv = self.cfg.leveling.enabled
        for p in ("leveling.kp", "leveling.ki", "leveling.max_deg"):
            self._set_enabled(p, lv)

    def _set_enabled(self, path, on):
        it = self.entries.get(path)
        if not it:
            return
        spec, w = it
        try:
            w.configure(state="normal" if on else "disabled",
                        text_color=T.TEXT if on else T.TEXT_DIM,
                        fg_color=T.CARD if on else T.PANEL)
        except Exception:
            pass

    def _mark_custom(self):
        if not self._loading and self.preset_var.get() != "Custom":
            self.preset_var.set("Custom")

    def _on_entry(self, spec: FieldSpec):
        if self._loading:
            return
        _, w = self.entries[spec.path]
        v, err = spec.parse(w.get())
        if err is None:
            err = self._cross_check(spec, v)
        if err:
            self.invalid[spec.path] = err
            w.configure(border_color=T.FAIL, border_width=2)
            self._help(spec)
            self._set_status(f"Invalid value: {err}", T.FAIL)
            return
        self.invalid.pop(spec.path, None)
        w.configure(border_color=T.GOLD_DARK, border_width=1)
        old = get_path(self.cfg, spec.path)
        self._help(spec)
        if old == v:
            return
        set_path(self.cfg, spec.path, v)
        if spec.servo_field:
            self.cfg.servo.model = "Custom servo"
            self.servo_var.set("Custom")
        self._mark_custom()
        if not self.invalid:
            self._set_status("Edited " + spec.label + " → " + spec.fmt(v) + (" " + spec.unit if spec.unit else ""))
        self._schedule_refresh()

    def _cross_check(self, spec: FieldSpec, v) -> Optional[str]:
        """Friendly checks that involve two fields (min < max etc.)."""
        p = spec.path
        m = re.match(r"joint_limits_deg\.(\w+)\.(\d)", p)
        if m:
            j, idx = m.group(1), int(m.group(2))
            other = getattr(self.cfg.joint_limits_deg, j)[1 - idx]
            if idx == 0 and v >= other:
                return f"{j} min ({v:g}°) must be below {j} max ({other:g}°)"
            if idx == 1 and v <= other:
                return f"{j} max ({v:g}°) must be above {j} min ({other:g}°)"
        pairs = {"stance.height_min_mm": ("stance.height_max_mm", "<"), "stance.height_max_mm": ("stance.height_min_mm", ">")}
        if p in pairs:
            q, op = pairs[p]
            o = get_path(self.cfg, q)
            if (op == "<" and v >= o) or (op == ">" and v <= o):
                return f"height min must be below height max ({'max' if op == '<' else 'min'} is {o:g} mm)"
        if p == "total_mass_kg":
            legs = self.cfg.num_legs * self.cfg.leg_mass_kg
            if v - legs <= 0.1:
                return f"total mass must exceed the legs' mass ({legs:.2f} kg) + 0.1 kg body"
        if p.startswith("link_mass_g."):
            lm = self.cfg.link_mass_g
            vals = {"coxa": lm.coxa, "femur": lm.femur, "tibia": lm.tibia}
            vals[p.split(".")[1]] = v
            legs = self.cfg.num_legs * sum(vals.values()) / 1000.0
            if self.cfg.total_mass_kg - legs <= 0.1:
                return f"legs would weigh {legs:.2f} kg, more than the total mass {self.cfg.total_mass_kg:.2f} kg"
        if p == "safety.stagger_s" and v * 1000 > 255:
            return "stagger must be at most 0.255 s (firmware uint8_t milliseconds)"
        return None

    def _reformat(self, spec: FieldSpec):
        if self._loading or spec.path in self.invalid or spec.path not in self.entries:
            return
        _, w = self.entries[spec.path]
        try:
            txt = spec.fmt(get_path(self.cfg, spec.path))
        except Exception:
            return
        if w.get() != txt:
            w.delete(0, "end")
            w.insert(0, txt)
        w.configure(border_color=T.BORDER, border_width=1)

    def _on_choice(self, spec: FieldSpec, value: str):
        if self._loading:
            return
        v = type(spec.choices[0])(value)
        if get_path(self.cfg, spec.path) == v:
            return
        set_path(self.cfg, spec.path, v)
        note = ""
        if spec.path == "num_legs":
            if self.cfg.layout == "measured" and len(self.cfg.leg_mounts) != v:
                self.cfg.layout = "ellipse"
                self.entries["layout"][1].set("ellipse")
                note = (f"  Measured pivots exist for {len(self.cfg.leg_mounts)} legs, so the layout switched to "
                        f"'ellipse' (set body length / width).")
            self._rebuild_mounts()
        elif spec.path == "layout" and v == "measured":
            if len(self.cfg.leg_mounts) != self.cfg.num_legs:
                tmp = self.cfg.copy()
                tmp.layout = "ellipse"
                self.cfg.leg_mounts = [LegMount(L.name, round(L.x_mm, 3), round(L.y_mm, 3),
                                                round(math.degrees(L.mount_rad), 2)) for L in leg_layout(tmp)]
                note = "  Pivots initialised from the ellipse layout; edit them in the table."
            self._rebuild_mounts()
        elif spec.path == "layout":
            self._rebuild_mounts()
        elif spec.path == "gait.type" and v == "tripod" and self.cfg.num_legs % 2:
            note = "  Tripod needs an even number of legs."
        self._update_enables()
        self._help(spec)
        self._mark_custom()
        self._set_status(f"{spec.label} = {value}.{note}", T.WARN if note else None)
        self._schedule_refresh()

    def _on_bool(self, spec: FieldSpec):
        if self._loading:
            return
        _, w = self.entries[spec.path]
        set_path(self.cfg, spec.path, bool(w.get()))
        self._update_enables()
        self._help(spec)
        self._mark_custom()
        self._set_status(f"{spec.label} {'ON' if w.get() else 'OFF'}")
        self._schedule_refresh()

    # ==================================================================
    # refresh (debounced)
    # ==================================================================
    def _schedule_refresh(self, delay_ms: int = 280):
        if self._refresh_after is not None:
            try:
                self.after_cancel(self._refresh_after)
            except Exception:
                pass
        self._refresh_after = self.after(delay_ms, self._refresh_now)

    def _refresh_now(self):
        self._refresh_after = None
        cfg = self.cfg
        try:
            self.rep = static_report(cfg)
        except Exception as e:
            self.rep = {"issues": list(cfg.validate()) + [Issue("error", "analysis", f"{type(e).__name__}: {e}")],
                        "summary": [], "ok": False}
        try:
            draw_top_view(cfg, self.ax_top, self.rep)
        except Exception as e:
            self.ax_top.clear()
            self.ax_top.text(0.5, 0.5, f"preview error: {e}", ha="center", color=T.FAIL, transform=self.ax_top.transAxes)
        try:
            draw_leg_side(cfg, self.ax_side, self.rep)
        except Exception as e:
            self.ax_side.clear()
            self.ax_side.text(0.5, 0.5, f"preview error: {e}", ha="center", color=T.FAIL,
                              transform=self.ax_side.transAxes)
        self.canvas.draw_idle()
        hwapi = _hw_api()
        try:
            self.hw_rep = hwapi.hardware_report(cfg) if hwapi else None
        except Exception as e:
            self.hw_rep = None
            print(f"[studio] hardware validation failed: {e!r}", flush=True)
        self._sync_hw_widgets()
        self._update_report()
        self._update_derived()

    def _update_derived(self):
        c = self.cfg
        try:
            if "mass" in self.derived:
                self.derived["mass"].configure(
                    text=f"→ body {c.body_mass_kg:.2f} kg + {c.num_legs} legs × {1000 * c.leg_mass_kg:.0f} g"
                         f"  ·  {c.num_servos} servos")
            if "stall" in self.derived:
                sv = c.servo
                self.derived["stall"].configure(
                    text=f"→ at {sv.supply_v:.1f} V: stall {sv.stall_torque_kgcm():.1f} kg·cm = "
                         f"{sv.stall_torque_nm():.2f} N·m, speed {math.degrees(sv.max_speed_rad_s()):.0f}°/s")
            if "vmax" in self.derived:
                self.derived["vmax"].configure(
                    text=f"→ VMAX {c.gait.vmax_mm_s(c.num_legs):.1f} mm/s  ·  duty factor "
                         f"{c.gait.duty_factor(c.num_legs):.2f}")
            if "vbat" in self.derived:
                self.derived["vbat"].configure(
                    text=f"→ VBAT_LOW = {c.power.cells * c.power.cutoff_v_per_cell:.2f} V  ·  full "
                         f"{c.power.cells * 4.2:.1f} V")
        except Exception:
            pass

    def _hw_checks(self) -> list:
        """Two report cards from the hardware layer: the catalogue checks and the actuator / systems model."""
        from .report import Check as RCheck
        out = []
        rep = self.hw_rep
        if rep is not None:
            sm = rep.summary
            nf, nw = int(sm.get("n_fail", 0)), int(sm.get("n_warn", 0))
            bad = [c for c in rep.sorted_checks() if c.level in ("FAIL", "WARN") and c.area != "Catalogue"]
            areas = []
            for c in bad:
                a = c.area.split(" (")[0]
                if a not in areas:
                    areas.append(a)
            if nf:
                val, st = f"{nf} FAIL" + (f" · {nw} WARN" if nw else ""), "fail"
            elif nw:
                val, st = f"{nw} warning{'s' if nw > 1 else ''}", "warn"
            else:
                val, st = "all pass", "pass"
            det = " · ".join(areas[:2]) if areas else f"{sm.get('n_pass', 0)} catalogue checks"
            out.append(RCheck("hardware", "Hardware", val, st, det,
                              "Catalogue checks with typical datasheet values: mass, servo rail, buck thermal "
                              "(model estimate), logic power, I2C / UART / pins, radio, sensors. Details and fixes: "
                              "Hardware & Sensors."))
        p = self._actuator_of(self.cfg)
        hw = dict(getattr(self.cfg, "hardware", None) or {})
        sv = self.cfg.servo
        name = (p.aliases[0] if p is not None and p.aliases else (sv.model or "Custom"))
        det = ("systems model ON" + (" · coupled" if hw.get("couple_physics", True) else "")) if hw.get("systems") \
            else "systems model off"
        out.append(RCheck("actuator", "Actuator", f"{name} · {sv.supply_v:.1f} V", "info", det,
                          "Actuator profile (systems.actuator_db, typical datasheet values) and whether the "
                          "engineering-physics model (actuators, power, thermal) runs in the simulation."))
        return out

    def _cal_state_now(self) -> str:
        if self.cal_runner.busy:
            return "running"
        if self.cal is None:
            return "pending"
        return "done" if self.cal_fp == _fingerprint(self.cfg) else "stale"

    def _update_report(self):
        cfg = self.cfg
        sc = static_checks(cfg, self.rep or {}) + self._hw_checks()
        for k, card in enumerate(self.static_cards):
            if k < len(sc):
                card.update_check(sc[k])
                card.grid()
            else:
                card.grid_remove() if k >= max(1, len(sc)) else None
        state = self._cal_state_now()
        pc = physics_checks(cfg, self.cal, state)
        for k, card in enumerate(self.phys_cards):
            if k < len(pc):
                card.update_check(pc[k])
        considered = sc + (pc if state == "done" else [])
        vd = verdict(considered)
        fg, bg, _ = T.STATUS[vd["status"]]
        suffix = "" if state == "done" else ("  (static only)" if state != "running" else "  (physics running…)")
        self.verdict.configure(text="  ●  " + vd["text"] + suffix + "  ", text_color=fg, fg_color=bg)
        sv = cfg.servo
        self.cfg_summary.configure(
            text=f"{cfg.name}  ·  {cfg.num_legs} legs × {cfg.dof_per_leg} DOF  ·  {cfg.num_servos} servos"
                 f"  ·  {cfg.total_mass_kg:.2f} kg  ·  {sv.model} @ {sv.supply_v:.1f} V  ·  "
                 f"{cfg.gait.type} {cfg.gait.period_s:.2f} s")
        if state == "done" and self.cal:
            self.phys_info.configure(text=f"measured in {self.cal.get('elapsed_s', 0):.1f} s wall time  ·  "
                                          f"{self.cal.get('rtf', 0):.0f}× real time")
        elif state == "stale":
            self.phys_info.configure(text="configuration changed since the last run  ·  press Calibrate & Validate")
        elif state == "running":
            self.phys_info.configure(text="running in a background process…")
        else:
            self.phys_info.configure(text="not run yet  ·  press Calibrate & Validate (F5)")
        # issues list
        iss = list((self.rep or {}).get("issues", []))
        if state == "done" and self.cal:
            iss += [Issue(*i) for i in self.cal.get("issues", [])]
        # checks that have no matching analysis issue (physics thresholds, current, runtime)
        extra = [c for c in (pc if state == "done" else []) + [c for c in sc if c.key in ("i_stand", "runtime")]
                 if c.status in ("warn", "fail")]
        known = " ".join(i.message for i in iss)
        for c in extra:
            msg = f"{c.value} ({c.detail})"
            if c.title.lower() not in known.lower():
                iss.append(Issue("error" if c.status == "fail" else "warning", c.title.lower(), msg))
        if self.hw_rep is not None:
            lv = {"FAIL": "error", "WARN": "warning"}
            for c in self.hw_rep.sorted_checks():
                if c.level in lv:
                    iss.append(Issue(lv[c.level], "hardware · " + c.area.lower(), c.message.rstrip(".")
                                     + (f".  Fix: {c.fix}" if c.fix else "")))
        order = {"error": 0, "warning": 1, "info": 2}
        iss.sort(key=lambda i: order.get(i.level, 3))
        self.issues.configure(state="normal")
        self.issues.delete("1.0", "end")
        shown = [i for i in iss if i.level in ("error", "warning")] or []
        if not shown:
            self.issues.insert("end", "●  No errors or warnings. ", "ok")
            infos = [i for i in iss if i.level == "info"][:2]
            for i in infos:
                self.issues.insert("end", f"   {i.message}.", "info")
        for i in shown:
            lab = "ERROR" if i.level == "error" else "WARN "
            self.issues.insert("end", f"{lab}  ", i.level)
            self.issues.insert("end", f"{i.field}: {i.message}\n")
        self.issues.configure(state="disabled")

    # ==================================================================
    # status / progress
    # ==================================================================
    def _set_status(self, text, color=None):
        self.status.configure(text=text, text_color=color or T.TEXT_MUTED)

    def _busy(self, label: str, determinate: bool = False):
        self._busy_label = label
        self._busy_t0 = time.perf_counter()
        if determinate:
            self.progress.configure(mode="determinate")
            self.progress.set(0)
        else:
            self.progress.configure(mode="indeterminate")
            self.progress.start()
        self._set_status(label, T.GOLD)

    def _idle(self, text: str, color=None, value: float = 1.0):
        try:
            self.progress.stop()
        except Exception:
            pass
        self.progress.configure(mode="determinate")
        self.progress.set(value)
        self._busy_label = ""
        self._set_status(text, color)

    # ==================================================================
    # job queue
    # ==================================================================
    def _poll(self):
        try:
            while True:
                kind, token, res = self.q.get_nowait()
                getattr(self, f"_on_{kind}")(token, res)
        except queue.Empty:
            pass
        except Exception as e:      # never let the poller die
            self._set_status(f"internal error: {e}", T.FAIL)
        if self._busy_label and self.progress.cget("mode") == "indeterminate":
            el = time.perf_counter() - self._busy_t0
            self.status.configure(text=f"{self._busy_label}   {el:4.1f} s")
        if not self._closing:
            self.after(100, self._poll)

    # ---- calibrate ----
    def _blocking_errors(self) -> List[str]:
        errs = [f"{p}: {m}" for p, m in self.invalid.items()]
        struct = [i for i in self.cfg.validate() if i.level == "error"]
        errs += [f"{i.field}: {i.message}" for i in struct]
        return errs

    def on_calibrate(self):
        if self.cal_runner.busy:
            return
        errs = self._blocking_errors()
        if errs:
            self._dialog("Fix the configuration first", "The physics calibration needs a valid configuration.",
                         "error", "\n".join(errs))
            return
        if self._refresh_after is not None:
            self._refresh_now()
        fp = _fingerprint(self.cfg)
        self.cal_runner.start(self.cfg.to_dict(), fp, seconds=4.0)
        self.btn_cal.configure(state="disabled", text="Calibrating…")
        self._busy("Running the MuJoCo calibration (arm → stand up → 3 s stand → 4 s walk) in a "
                   "background process…")
        self._update_report()

    def _on_calibration(self, token, res):
        self.btn_cal.configure(state="normal", text="▶  Calibrate & Validate")
        self.cal = res
        self.cal_fp = token
        self._update_report()
        if res.get("error"):
            self._idle("Physics calibration failed: " + res["error"], T.FAIL, 0)
            self.smoke_log["calibration"] = {"ok": False, "error": res["error"]}
            return
        sc = static_checks(self.cfg, self.rep or {}) + self._hw_checks() + \
            physics_checks(self.cfg, res, self._cal_state_now())
        vd = verdict(sc)
        col = {"pass": T.OK, "warn": T.WARN, "fail": T.FAIL}[vd["status"]]
        pre = "Tuned gains applied and re-validated. " if getattr(self, "_post_tune", False) else ""
        self._post_tune = False
        self._idle(pre + f"Calibration done in {res.get('elapsed_s', 0):.1f} s (MuJoCo {res.get('rtf', 0):.0f}× real time): "
                   f"sag {res['sag_mm']:.1f} mm, tracking {res['joint_rms_err_walk_deg']:.2f}° RMS, walking "
                   f"{res['walking_current_a']:.1f} A.   {vd['text']}.", col)
        self.smoke_log["calibration"] = {"ok": True, "verdict": vd["text"], "sag_mm": res["sag_mm"],
                                         "walk_current_a": res["walking_current_a"], "elapsed_s": res.get("elapsed_s")}

    # ---- auto-tune ----
    def on_autotune(self):
        if self.tune_runner.busy:
            return
        errs = self._blocking_errors()
        if errs:
            self._dialog("Fix the configuration first", "Auto-tuning needs a valid configuration.", "error",
                         "\n".join(errs))
            return
        p = self.cfg.pid_heading
        self.tune_before = (p.kp, p.ki, p.kd)
        self.tune_live = []
        self.tune = None
        self.rtabs.set("Auto-tune PID")
        draw_convergence(self.ax_tune, [], live_best=[])
        self.ax_tune.set_title("Auto-tune running…", color=T.TEXT, fontsize=9.5, loc="left")
        self.canvas_tune.draw_idle()
        for b, t in self.tune_rows.values():
            b.configure(text="—")
            t.configure(text="—")
        self.tune_summary.configure(text="")
        self.btn_tune.configure(state="disabled", text="Tuning…")
        self.btn_apply_tuned.configure(state="disabled")
        self.btn_revert.configure(state="disabled")
        n = self.args.autotune_evals
        self.tune_runner.start(self.cfg.to_dict(), _fingerprint(self.cfg), max_evals=n)
        self._busy(f"Auto-tuning the heading PID: {n} headless MuJoCo runs (10 s walk + 60° turn each) on "
                   f"{max(1, min(12, (os.cpu_count() or 2) - 1))} processes…", determinate=True)

    def _on_autotune_progress(self, token, d):
        i, n, best = d["i"], d["n"], d["best"]
        self.progress.set(min(1.0, i / max(n, 1)))
        el = time.perf_counter() - self._busy_t0
        self._set_status(f"Auto-tune {i}/{n}  ·  best cost {best['cost']:.1f}  (Kp {best['kp']:.2f}  "
                         f"Ki {best['ki']:.2f}  Kd {best['kd']:.3f})   {el:4.1f} s", T.GOLD)
        self.tune_live.append((i, best["cost"]))
        if i % 3 == 0 or i == n:
            draw_convergence(self.ax_tune, [], live_best=self.tune_live)
            self.canvas_tune.draw_idle()

    def _on_autotune(self, token, res):
        self.btn_tune.configure(state="normal", text="Auto-tune PID")
        if res.get("error"):
            self._idle("Auto-tune failed: " + res["error"], T.FAIL, 0)
            self._dialog("Auto-tune failed", res["error"], "error", res.get("traceback", "")[-1500:])
            self.smoke_log["autotune"] = {"ok": False, "error": res["error"]}
            return
        g, hist = res["gains"], res["history"]
        self.tune = res
        draw_convergence(self.ax_tune, hist, g)
        self.canvas_tune.draw_idle()
        base, best = g["baseline"], g["best"]
        fmt = {"kp": "{:.3f}", "ki": "{:.3f}", "kd": "{:.3f}", "cost": "{:.1f}", "iae_walk": "{:.1f}",
               "overshoot_deg": "{:.2f}", "turn_time_s": "{:.2f}"}
        for key, (b, t) in self.tune_rows.items():
            b.configure(text=fmt[key].format(base[key]))
            better = best[key] <= base[key] + 1e-9
            t.configure(text=fmt[key].format(best[key]),
                        text_color=(T.OK if better else T.WARN) if key not in ("kp", "ki", "kd") else T.GOLD)
        imp = g["improvement_pct"]
        self.tune_info.configure(text=f"{g['evals']} headless runs · {g['workers']} processes · "
                                      f"{g['elapsed_s']:.1f} s")
        if imp > 0.5:
            self.tune_summary.configure(text=f"Cost {base['cost']:.1f} → {best['cost']:.1f}  ({imp:.1f} % better), "
                                             "gains applied", text_color=T.OK)
        else:
            self.tune_summary.configure(text=f"Current gains already near-optimal ({imp:.1f} %)", text_color=T.INFO)
        self._apply_gains("tuned")
        self.btn_apply_tuned.configure(state="normal")
        self.btn_revert.configure(state="normal")
        self._idle(f"Auto-tune done in {g['elapsed_s']:.1f} s: Kp {g['kp']:.3f}, Ki {g['ki']:.3f}, Kd {g['kd']:.3f} "
                   f"(cost {base['cost']:.1f} → {best['cost']:.1f}, {imp:.1f} % better). Gains written to the "
                   "Control tab.", T.OK)
        self.smoke_log["autotune"] = {"ok": True, "kp": g["kp"], "ki": g["ki"], "kd": g["kd"],
                                      "improvement_pct": imp, "elapsed_s": g["elapsed_s"]}
        if self.cal is not None and not self.cal_runner.busy:      # re-validate with the new gains
            self.after(400, self._revalidate_after_tune)

    def _revalidate_after_tune(self):
        if self._refresh_after is not None:
            self._refresh_now()
        self._post_tune = True
        self.on_calibrate()
        if self.cal_runner.busy:
            self._busy_label = "Re-validating with the tuned gains (MuJoCo calibration run)\u2026"

    def _apply_gains(self, which):
        if which == "tuned" and self.tune:
            g = self.tune["gains"]
            vals = (g["kp"], g["ki"], g["kd"])
        elif which == "before" and self.tune_before:
            vals = self.tune_before
        else:
            return
        for key, v in zip(("kp", "ki", "kd"), vals):
            setattr(self.cfg.pid_heading, key, float(v))
            spec, w = self.entries[f"pid_heading.{key}"]
            w.configure(state="normal")
            w.delete(0, "end")
            w.insert(0, spec.fmt(v))
            w.configure(border_color=T.GOLD if which == "tuned" else T.BORDER, border_width=2 if which == "tuned" else 1)
        self._mark_custom()
        self._schedule_refresh(50)
        if which == "before":
            self._set_status(f"Heading PID reverted to Kp {vals[0]:g}, Ki {vals[1]:g}, Kd {vals[2]:g}.")

    # ---- launch ----
    def _write_launch_cfg(self, prefix: str = "launch", cfg: Optional[RobotConfig] = None) -> Path:
        d = Path(tempfile.gettempdir()) / "twinforge_studio"
        d.mkdir(parents=True, exist_ok=True)
        cfg = cfg or self.cfg
        path = d / f"{prefix}_{_slug(cfg.name)}_{int(time.time() * 1000) % 10**10}.json"
        cfg.save(path)
        return path

    def _spawn(self, cmd: List[str], log_name: str, what: str):
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        log_path = EXPORT_DIR / log_name
        try:
            log = open(log_path, "w", encoding="utf-8")
            flags = 0x08000000 if sys.platform == "win32" else 0      # CREATE_NO_WINDOW (no console)
            p = subprocess.Popen(cmd, cwd=str(PROJECT_DIR), stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=flags)
        except Exception as e:
            self._dialog(f"Could not start {what}", str(e), "error", " ".join(cmd))
            return None
        p._log = log
        p._log_path = log_path
        p._t0 = time.time()
        p._what = what
        self.launched.append(p)
        return p

    def on_launch(self, legacy: bool = False):
        """Simulate: open this configuration in the TwinForge app (or the classic viewer with Shift)."""
        errs = self._blocking_errors()
        if errs:
            self._dialog("Fix the configuration first", "The simulation needs a valid configuration.", "error",
                         "\n".join(errs))
            return
        new_app = not legacy and L.app_available()
        if not new_app and not (L.frozen() or importlib.util.find_spec("hexapod_twin.sim_app") is not None):
            self._dialog("Simulator not found", f"The {APP_NAME} app is not installed in this copy of the "
                         "project, so the interactive twin cannot be opened. The pre-rendered videos are in "
                         "digital_twin/results.", "warn")
            return
        cfg_path = self._write_launch_cfg("launch")
        sc = self.scenario_var.get()
        mode = self.mode_var.get().lower()
        smoke = self.args.launch_smoke or None
        cmd = (L.simulate_command(str(cfg_path), sc, mode, smoke) if new_app
               else L.legacy_command(str(cfg_path), sc, mode, smoke))
        p = self._spawn(cmd, "sim_app_last.log", f"the {APP_NAME} simulation")
        if p is None:
            return
        busy = ("  Note: the auto-tune is still using the CPU, so the live twin may stutter until it finishes."
                if self.tune_runner.busy else "")
        what = (f"The {APP_NAME} window opens in a few seconds." if new_app else
                "The MuJoCo viewer and the Virtual Remote open in a few seconds.")
        sysm = "  Systems model on." if (getattr(self.cfg, "hardware", None) or {}).get("systems") else ""
        self._set_status(f"Simulate: {L.app_world(sc) if new_app else sc}, {mode.upper()} (PID {p.pid}). "
                         + what + sysm + busy, T.WARN if busy else T.OK)
        self.smoke_log["launch"] = {"cmd": cmd, "pid": p.pid}
        self.after(3500, lambda: self._check_launch(p))

    def _lab_config(self) -> Tuple[RobotConfig, str]:
        """The robot for the Sensor Lab: this one if it has sensors, else the Mk2 virtual prototype."""
        if getattr(self.cfg, "sensors", None):
            return self.cfg, ""
        mk2 = CONFIG_DIR / "hexapod_mk2_sensors.json"
        if mk2.exists():
            try:
                return self._clean(RobotConfig.load(mk2)), ("This robot has no sensors, so the Sensor Lab opens the "
                                                            "Hexapod Mk2 sensor suite (virtual prototype). Add "
                                                            "sensors in Hardware & Sensors to test your own.")
            except Exception:
                pass
        return self.cfg, "This robot has no sensors: add some in Hardware & Sensors."

    def on_sensor_lab(self, world: Optional[str] = None, cfg: Optional[RobotConfig] = None):
        """Sensor Lab: python -m hexapod_twin.sensors.lab (source) / TwinForge.exe --sensor-lab (frozen)."""
        if not L.sensor_lab_available():
            self._dialog("Sensor Lab not available", "hexapod_twin.sensors.lab is not part of this build.", "warn")
            return None
        errs = self._blocking_errors()
        if errs:
            self._dialog("Fix the configuration first", "The Sensor Lab needs a valid configuration.", "error",
                         "\n".join(errs))
            return None
        hint = ""
        if cfg is None:
            cfg, hint = self._lab_config()
        world = L.lab_world(world or self.scenario_var.get())
        cfg_path = self._write_launch_cfg("sensorlab", cfg)
        smoke = getattr(self.args, "launch_lab_smoke", 0.0) or None
        cmd = L.sensor_lab_command(str(cfg_path), world, smoke)
        p = self._spawn(cmd, "sensor_lab_last.log", "the Sensor Lab")
        if p is None:
            return None
        n = len(getattr(cfg, "sensors", None) or [])
        self._set_status(f"Sensor Lab: {world}, {n} simulated sensors (PID {p.pid}); the window opens in a few "
                         "seconds." + (f"  {hint}" if hint else ""), T.WARN if hint else T.OK)
        self.smoke_log["sensor_lab"] = {"cmd": cmd, "pid": p.pid, "sensors": n}
        self.after(3500, lambda: self._check_launch(p))
        return p

    def _check_launch(self, p):
        rc = p.poll()
        key = "sensor_lab" if "Sensor Lab" in getattr(p, "_what", "") else "launch"
        if rc is None:
            if self.args.launch_smoke or getattr(self.args, "launch_lab_smoke", 0.0):
                self.after(1000, lambda: self._check_launch(p))
            return
        try:
            p._log.close()
        except Exception:
            pass
        tail = ""
        try:
            tail = "\n".join(Path(p._log_path).read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
        except Exception:
            pass
        self.smoke_log.setdefault(key, {})["returncode"] = rc
        what = getattr(p, "_what", "the simulation")
        if rc != 0:
            self._dialog(f"{what[0].upper() + what[1:]} stopped", f"It exited with code {rc}. Log: {p._log_path}",
                         "error", tail)
            self._set_status(f"{what[0].upper() + what[1:]} exited with code {rc}", T.FAIL)
        else:
            self._set_status(f"{what[0].upper() + what[1:]} closed (ran {time.time() - p._t0:.0f} s).")

    # ---- exports ----
    def on_export_mjcf(self):
        errs = self._blocking_errors()
        if errs:
            self._dialog("Fix the configuration first", "The MJCF export needs a valid configuration.", "error",
                         "\n".join(errs))
            return
        sc = self.scenario_var.get()
        try:
            from ..model_builder import build_mjcf
            import mujoco
            xml = build_mjcf(self.cfg, sc)
            m = mujoco.MjModel.from_xml_string(xml)
        except Exception as e:
            self._dialog("MJCF export failed", "The model did not compile in MuJoCo.", "error", str(e))
            return
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        name = f"{_slug(self.cfg.name)}_{sc}.xml"
        if self.args.smoke or self.args.screenshot:
            path = str(EXPORT_DIR / name)
        else:
            path = filedialog.asksaveasfilename(parent=self, title="Export MuJoCo model (MJCF)",
                                                initialdir=str(EXPORT_DIR), initialfile=name,
                                                defaultextension=".xml", filetypes=[("MuJoCo MJCF", "*.xml")])
            if not path:
                return
        Path(path).write_text(xml, encoding="utf-8")
        msg = (f"{Path(path).name}: {m.nbody} bodies, {m.njnt} joints, {m.nu} actuators, {m.nsensor} sensors "
               f"({sc} scenario, self-contained XML).")
        self._set_status("Exported MJCF → " + path, T.OK)
        self.smoke_log["mjcf"] = {"path": path, "nbody": m.nbody, "nu": m.nu}
        self._dialog("MJCF exported", msg, "ok",
                     f"{path}\n\nOpen it in MuJoCo's viewer:\n{Path(sys.executable).name} -m mujoco.viewer --mjcf=\"{path}\"",
                     auto=bool(self.args.smoke))

    def on_export_fw(self):
        from ..firmware_export import ExportError, check_exportable, export_config_h, find_arduino_cli
        errs = check_exportable(self.cfg)
        if errs:
            self._dialog("Firmware export needs 6 legs × 3 DOF",
                         "The real firmware (HexapodMain.ino) drives 18 servos with a 3-DOF IK. This configuration "
                         "can be simulated, but it cannot be exported to that firmware.", "warn", "\n".join(errs))
            return
        bad = self._blocking_errors()
        if bad:
            self._dialog("Fix the configuration first", "Config.h export needs a valid configuration.", "error",
                         "\n".join(bad))
            return
        try:
            res = export_config_h(self.cfg, source_label=self.source_label if self.preset_var.get() != "Custom"
                                  else "edited in Studio")
        except ExportError as e:
            self._dialog("Firmware export failed", str(e), "error")
            return
        lines = [f"{n}: {o} → {v}" for n, o, v in res.changes] or ["No value differs from firmware/HexapodMain/Config.h."]
        lines += [f"NOTE: {w}" for w in res.warnings]
        self.smoke_log["config_h"] = {"path": str(res.path), "changes": len(res.changes), "warnings": res.warnings}
        cli = find_arduino_cli()
        if cli is not None:
            self.compile_runner.start(res.path, str(res.path))
            self._busy("Exported Config.h. Checking that the HexapodMain sketch compiles for the Arduino Mega "
                       "(arduino-cli, temporary copy)…")
            extra = "\n\nCompile check running in the background (arduino-cli, Arduino Mega 2560)."
        else:
            extra = "\n\narduino-cli not found: compile check skipped."
            self._set_status(f"Exported {res.path}", T.OK)
        self._dialog("Firmware Config.h exported",
                     f"Wrote {res.path}\n{len(res.changes)} value(s) differ from the real firmware. The real "
                     f"firmware folder was not touched." + extra, "ok", "\n".join(lines), auto=bool(self.args.smoke))

    def _on_compile(self, token, res):
        self.smoke_log.setdefault("config_h", {})["compile_ok"] = res["ok"]
        self.smoke_log["config_h"]["compile_summary"] = res["summary"]
        if res["ok"]:
            self._idle(f"Exported Config.h compiles for the Arduino Mega 2560  ·  {res['summary']}", T.OK)
        else:
            self._idle("Exported Config.h does NOT compile, see the log.", T.FAIL, 0)
            self._dialog("Compile check failed", "arduino-cli could not compile HexapodMain with the exported "
                         "Config.h.", "error", res["log"][-3000:])

    # ---- presets / files ----
    def _preset_for_path(self, p: Path) -> str:
        for name, pp in PRESETS.items():
            if pp is not None and Path(pp).resolve() == p.resolve():
                return name
        return "Custom"

    def on_preset(self, name: str):
        if name == "Custom":
            return
        try:
            self.cfg = self._clean(load_preset(name))
        except Exception as e:
            self._dialog("Could not load the preset", str(e), "error")
            return
        self.source_label = Path(PRESETS[name]).name
        self._after_config_loaded(f"Loaded preset '{name}' ({self.source_label}).")

    def _after_config_loaded(self, msg: str):
        self._populate()
        if self.hw_tab is not None:
            self.hw_tab.reload_from_cfg()
        self._refresh_now()
        self._help_default()
        warn = getattr(self.cfg, "load_warnings", [])
        self._set_status(msg + (f"  ({len(warn)} JSON warning(s): {warn[0]})" if warn else ""),
                         T.WARN if warn else T.OK)

    def on_load(self):
        path = filedialog.askopenfilename(parent=self, title="Open robot configuration",
                                          initialdir=str(CONFIG_DIR), filetypes=[("Robot config", "*.json"),
                                                                                 ("All files", "*.*")])
        if not path:
            return
        try:
            cfg = self._clean(RobotConfig.load(path))
        except Exception as e:
            self._dialog("Could not open the file", f"{Path(path).name} is not a valid robot configuration.",
                         "error", f"{type(e).__name__}: {e}")
            return
        self.cfg = cfg
        self.source_label = Path(path).name
        self.preset_var.set(self._preset_for_path(Path(path)))
        self._after_config_loaded(f"Loaded {path}")

    def on_save(self):
        if self.invalid:
            self._dialog("Fix the highlighted fields first", "Some fields contain invalid values.", "error",
                         "\n".join(self.invalid.values()))
            return
        path = filedialog.asksaveasfilename(parent=self, title="Save robot configuration",
                                            initialdir=str(CONFIG_DIR), initialfile=f"{_slug(self.cfg.name)}.json",
                                            defaultextension=".json", filetypes=[("Robot config", "*.json")])
        if not path:
            return
        if any(pp is not None and Path(pp).resolve() == Path(path).resolve() for pp in PRESETS.values()):
            self._dialog("Built-in presets are read-only", "Please choose another file name: the built-in presets "
                         "(for example the real robot, hexapod_default.json) are used by the tests and the app.",
                         "warn")
            return
        try:
            self.cfg.save(path)
        except Exception as e:
            self._dialog("Could not save", str(e), "error")
            return
        self.source_label = Path(path).name
        self._set_status(f"Saved {path}", T.OK)

    # ==================================================================
    # dialogs / close
    # ==================================================================
    def _dialog(self, title, msg, kind="info", details="", auto=False):
        if self.args.smoke or self.args.screenshot:
            print(f"[dialog:{kind}] {title}: {msg}" + (f"\n    {details[:400]}" if details else ""), flush=True)
            if kind == "error":
                self.smoke_log.setdefault("dialog_errors", []).append(f"{title}: {msg}")
            return None
        return MessageDialog(self, title, msg, kind, details)

    def on_close(self):
        if self.tune_runner.busy and not (self.args.smoke or self.args.screenshot):
            def ans(r):
                if r == "Quit":
                    self._shutdown()
            MessageDialog(self, "Auto-tune is running", "Quit anyway? The background search will be stopped.",
                          "warn", buttons=("Quit", "Cancel"), on_close=ans)
            return
        self._shutdown()

    def _shutdown(self):
        self._closing = True
        try:
            self.cal_runner.shutdown()
        except Exception:
            pass
        terminate_children()
        for p in self.launched:      # launched twins stay open for the user (they are separate apps)
            try:
                if p.poll() is not None:
                    p._log.close()
            except Exception:
                pass
        try:
            self.canvas.get_tk_widget().destroy()
            self.canvas_tune.get_tk_widget().destroy()
        except Exception:
            pass
        try:
            self.quit()
            self.destroy()
        except Exception:
            pass

    # ==================================================================
    # screenshots / scripted runs
    # ==================================================================
    def _window_bounds(self):
        """(hwnd, DWM frame bounds) of the top-level window in physical pixels."""
        import ctypes.wintypes as wt
        hwnd = int(self.wm_frame(), 16)
        rect = wt.RECT()
        hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(wt.HWND(hwnd), ctypes.c_uint(9),     # EXTENDED_FRAME_BOUNDS
                                                        ctypes.byref(rect), ctypes.sizeof(rect))
        if hr != 0:
            raise OSError(hr)
        return hwnd, (rect.left, rect.top, rect.right, rect.bottom)

    def _print_window(self, hwnd, bounds):
        """Render the window itself with PrintWindow(PW_RENDERFULLCONTENT), so other windows or
        taskbar previews on top of it never end up in the image. Returns a PIL image or None."""
        import ctypes.wintypes as wt
        from PIL import Image
        u32, g32 = ctypes.windll.user32, ctypes.windll.gdi32
        wr = wt.RECT()
        u32.GetWindowRect(wt.HWND(hwnd), ctypes.byref(wr))
        W, H = wr.right - wr.left, wr.bottom - wr.top
        hdc_win = u32.GetWindowDC(wt.HWND(hwnd))
        hdc = g32.CreateCompatibleDC(hdc_win)
        bmp = g32.CreateCompatibleBitmap(hdc_win, W, H)
        old = g32.SelectObject(hdc, bmp)
        try:
            ok = u32.PrintWindow(wt.HWND(hwnd), hdc, 2)
            if not ok:
                return None

            class BIH(ctypes.Structure):
                _fields_ = [("biSize", wt.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                            ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                            ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                            ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]
            bih = BIH(ctypes.sizeof(BIH), W, -H, 1, 32, 0, 0, 0, 0, 0, 0)
            buf = ctypes.create_string_buffer(W * H * 4)
            g32.GetDIBits(hdc, bmp, 0, H, buf, ctypes.byref(bih), 0)
            img = Image.frombuffer("RGB", (W, H), buf, "raw", "BGRX", 0, 1)
        finally:
            g32.SelectObject(hdc, old)
            g32.DeleteObject(bmp)
            g32.DeleteDC(hdc)
            u32.ReleaseDC(wt.HWND(hwnd), hdc_win)
        l, t, r, b = bounds
        img = img.crop((l - wr.left, t - wr.top, r - wr.left, b - wr.top))
        if max(img.convert("L").getextrema()) < 10:      # blank -> not supported
            return None
        return img

    def screenshot(self, path) -> Optional[str]:
        """Save the whole window (title bar included). DPI-aware process, so the image has the
        physical resolution. Uses PrintWindow, falling back to PIL.ImageGrab of the window area."""
        from PIL import ImageGrab
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.update_idletasks()
        self.update()
        img, how = None, "ImageGrab"
        try:
            hwnd, bbox = self._window_bounds()
            try:
                img = self._print_window(hwnd, bbox)
                how = "PrintWindow"
            except Exception:
                img = None
        except Exception:
            x, y = self.winfo_rootx(), self.winfo_rooty()
            bbox = (x, y, x + self.winfo_width(), y + self.winfo_height())
        if img is None:
            img, how = ImageGrab.grab(bbox=bbox, all_screens=True), "ImageGrab"
        img.save(path)
        print(f"[screenshot] {path}  {img.size[0]}x{img.size[1]} ({how})", flush=True)
        self.smoke_log.setdefault("screenshots", []).append(str(path))
        return str(path)
