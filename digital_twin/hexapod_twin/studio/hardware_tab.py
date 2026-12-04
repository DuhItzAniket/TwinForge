"""TwinForge Studio "Hardware & Sensors" view: the hardware test bench (a customtkinter frame).

    tab = HardwareSensorsTab(master, get_cfg=lambda: cfg, set_cfg=on_cfg)   # a CTkFrame
    python -m hexapod_twin.studio.hardware_tab [--config PATH] [--preset mk2_on_mega]
          [--screenshot PNG] [--report-shot PNG] [--export-dir DIR]

* Part pickers per category (servos, regulators, battery, MCU, co-processor, radio, enclosure, I2C clock ...).
* The sensor list (add / remove / enable), a parameter form built from ``Sensor.PARAMS``
  (``hexapod_twin.sensors.SENSOR_TYPES``; the catalogue alone if the package is missing), mount fields,
  part / host / I2C-address overrides.
* A live validation report (PASS / WARN / FAIL), budget tiles and the BOM, with Markdown / CSV export.
* "Open in Sensor Lab": ``python -m hexapod_twin.sensors.lab --config <tmp json>`` from source,
  ``TwinForge.exe --sensor-lab ...`` when frozen (see ``studio.launch``), or the host's ``open_lab``.

Every value is a typical / approximate datasheet value; the added sensors are simulated (Mk2 payload,
virtual prototype). ``studio/gui.py`` hosts it as the "Hardware & Sensors" view: ``on_actuator`` routes the
servo picker through ``systems.actuator_db.apply_profile`` and ``reload_from_cfg()`` follows host edits.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any, Callable, Dict, List, Optional

if __package__ in (None, ""):          # run as a plain script: make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import customtkinter as ctk

from hexapod_twin.hardware import catalog as C
from hexapod_twin.hardware import (DEFAULT_HARDWARE, PRESETS, build_bom, hardware_report, preset, sensor_types)
from hexapod_twin.hardware.catalog import fmt_addr, parse_addr
from hexapod_twin.studio import launch as L
from hexapod_twin.studio import theme as T
from hexapod_twin.studio.brand import STUDIO_NAME
from hexapod_twin.studio.widgets import Tooltip, font, safe_bind

PROJECT_DIR = Path(__file__).resolve().parents[2]
SCREEN_DIR = PROJECT_DIR / "results" / "screens"
MOUNT_KEYS = ("x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg")
MOUNT_LABELS = {"x_mm": "x", "y_mm": "y", "z_mm": "z", "roll_deg": "roll", "pitch_deg": "pitch", "yaw_deg": "yaw"}
NONE = "— none —"
LAB_WORLDS = list(L.LAB_WORLDS)
ENCLOSURES = {"enclosed": "Closed shell (as built)", "vented": "Vents at the buck", "fan": "30 mm fan + vents"}
ENC_SHORT = {"enclosed": "closed shell", "vented": "vented shell", "fan": "fan + vents"}


def menu_label(p) -> str:
    """Compact picker label: the name without its parenthetical, the short name if long, '· as built' marker."""
    nm = p.name.split(" (")[0]
    if len(nm) > 24:
        nm = p.short
    return nm + ("  · as built" if "as built" in p.name else "")
LEVEL_KEY = {"PASS": "pass", "WARN": "warn", "FAIL": "fail"}

# fallback parameter forms when hexapod_twin.sensors is not importable
FALLBACK_TYPES = {
    "ir_ring": ("IR / ToF proximity ring", "proximity", {"count": dict(default=8, min=1, max=32, unit=""),
                                                          "rate_hz": dict(default=None, min=0.1, max=100, unit="Hz")}),
    "ultrasonic": ("Ultrasonic rangefinder", "proximity", {"rate_hz": dict(default=None, unit="Hz")}),
    "lidar2d": ("2D lidar", "navigation", {"beams": dict(default=360, min=8, max=2000, unit="")}),
    "magnetometer": ("Magnetometer / compass", "navigation", {}),
    "gps": ("GNSS / GPS", "navigation", {"rate_hz": dict(default=1.0, unit="Hz"), "rtk": dict(default=False)}),
    "barometer": ("Barometer + temp + humidity", "environment", {}),
    "temperature": ("Temperatures (ambient, buck, servos)", "environment", {}),
    "foot_force": ("Foot force / contact", "contact", {}),
    "servo_feedback": ("Servo feedback", "contact", {}),
    "power_monitor": ("Power monitor (servo rail)", "power", {"shunt_mohm": dict(default=None, unit="mOhm")}),
    "imu9": ("9-axis IMU (fused)", "navigation", {}),
    "radio_link": ("Radio link", "comms", {}),
    "rgb_camera": ("RGB camera", "vision", {"width": dict(default=320, unit="px"), "height": dict(default=240, unit="px")}),
    "depth_camera": ("Depth camera", "vision", {}),
    "thermal_camera": ("Thermal camera", "vision", {}),
    "gas_sensor": ("Gas / air quality (plugin)", "custom", {}),
}


def _dpi_aware():
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def _fmt_num(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        if v == int(v) and abs(v) < 1e6:
            return f"{v:.1f}" if abs(v) < 10 else f"{v:.0f}"
        return f"{v:.4g}"
    return str(v)


class HardwareSensorsTab(ctk.CTkFrame):
    """Customtkinter frame: part pickers, sensors, live validation and the BOM."""

    def __init__(self, master, get_cfg: Callable[[], Any], set_cfg: Optional[Callable[[Any], None]] = None,
                 status: Optional[Callable[[str], None]] = None,
                 on_actuator: Optional[Callable[[str], None]] = None,
                 open_lab: Optional[Callable[..., Any]] = None, **kw):
        super().__init__(master, fg_color=T.BG, corner_radius=0, **kw)
        self.get_cfg = get_cfg
        self.set_cfg = set_cfg
        self._status_cb = status
        self._on_actuator = on_actuator          # host applies the actuator profile (servo picker)
        self._open_lab_cb = open_lab             # host opens the Sensor Lab (frozen-aware, smoke logging)
        self.scale = ctk.ScalingTracker.get_widget_scaling(self) if hasattr(ctk, "ScalingTracker") else 1.0
        self.types = self._sensor_types()
        cfg = get_cfg()
        self.hw: Dict[str, Any] = {**DEFAULT_HARDWARE, **dict(getattr(cfg, "hardware", None) or {})}
        for k in ("i2c_addresses", "routing", "sensor_parts"):
            self.hw[k] = dict(self.hw.get(k) or {})
        self.sensors: List[dict] = [copy.deepcopy(s) for s in (getattr(cfg, "sensors", None) or [])]
        self.sel: Optional[int] = 0 if self.sensors else None
        self.report = None
        self.bom = None
        self._after = None
        self._loading = False
        self._view = "editor"
        self.lab_procs: List[subprocess.Popen] = []
        self.vars: Dict[str, tk.Variable] = {}
        self.param_widgets: Dict[str, Any] = {}
        self.grid_columnconfigure(0, weight=0, minsize=int(330))
        self.grid_columnconfigure(1, weight=0, minsize=int(380))
        self.grid_columnconfigure(2, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_platform()
        self._build_sensors()
        self._build_report()
        self._load_hw_into_widgets()
        self._rebuild_sensor_list()
        self._show_editor()
        self._revalidate_now()

    # ==================================================================
    # helpers
    # ==================================================================
    def _sensor_types(self) -> Dict[str, dict]:
        """type -> dict(label, category, params, part, interface, default_mount) from SENSOR_TYPES or the fallback."""
        out = {}
        st = sensor_types()
        for t, cls in st.items():
            try:
                params = cls.all_params() if hasattr(cls, "all_params") else dict(getattr(cls, "PARAMS", {}) or {})
            except Exception:
                params = dict(getattr(cls, "PARAMS", {}) or {})
            out[t] = dict(label=getattr(cls, "LABEL", t), category=getattr(cls, "CATEGORY", "custom"),
                          params=params, part=getattr(cls, "EXAMPLE_PART", ""), interface=getattr(cls, "INTERFACE", ""),
                          default_mount=dict(getattr(cls, "DEFAULT_MOUNT", {}) or {}), source="sensors")
        for t, (label, cat, params) in FALLBACK_TYPES.items():
            if t not in out:
                p = C.part_for_sensor(t)
                out[t] = dict(label=label, category=cat, params=params, part=p.name if p else "",
                              interface=p.interface_label() if p else "", default_mount={}, source="catalogue")
        return out

    def _status(self, msg: str):
        try:
            self.status_lbl.configure(text=msg)
        except Exception:
            pass
        if self._status_cb:
            try:
                self._status_cb(msg)
            except Exception:
                pass

    def _btn(self, parent, text, cmd, kind="secondary", width=120, **kw):
        styles = {
            "primary": dict(fg_color=T.GOLD, hover_color=T.GOLD_HI, text_color="#17120A", border_width=0),
            "secondary": dict(fg_color=T.CARD_HI, hover_color=T.NAVY_HI, text_color=T.TEXT, border_width=1,
                              border_color=T.BORDER),
            "accent": dict(fg_color=T.NAVY, hover_color=T.NAVY_HI, text_color=T.GOLD, border_width=2,
                           border_color=T.GOLD),
        }
        return ctk.CTkButton(parent, text=text, command=cmd, width=width, height=30, corner_radius=7,
                             font=font(12, "bold" if kind != "secondary" else "normal"), **styles[kind], **kw)

    def _option(self, parent, var, values, cmd=None, width=180, height=28):
        return ctk.CTkOptionMenu(parent, variable=var, values=values, command=cmd, width=width, height=height,
                                 fg_color=T.CARD_HI, button_color=T.NAVY_HI, button_hover_color=T.GOLD_DARK,
                                 text_color=T.TEXT, dropdown_fg_color=T.CARD_HI, dropdown_hover_color=T.NAVY_HI,
                                 dropdown_text_color=T.TEXT, font=font(12), dropdown_font=font(12),
                                 corner_radius=6, dynamic_resizing=False)

    def _entry(self, parent, width=70, justify="right"):
        return ctk.CTkEntry(parent, width=width, height=26, corner_radius=6, fg_color=T.CARD, border_color=T.BORDER,
                            border_width=1, text_color=T.TEXT, font=font(12), justify=justify)

    def _switch(self, parent, var, cmd):
        return ctk.CTkSwitch(parent, text="", variable=var, width=40, height=20, progress_color=T.GOLD,
                             button_color=T.TEXT, button_hover_color="#FFFFFF", fg_color=T.BORDER,
                             command=cmd, onvalue=True, offvalue=False)

    def _card(self, parent, title, note=""):
        f = ctk.CTkFrame(parent, fg_color=T.PANEL, corner_radius=10)
        hd = ctk.CTkFrame(f, fg_color="transparent")
        hd.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkFrame(hd, width=3, height=16, corner_radius=1, fg_color=T.GOLD).pack(side="left", padx=(0, 7))
        ctk.CTkLabel(hd, text=title.upper(), font=font(11, "bold"), text_color=T.GOLD, height=18).pack(side="left")
        if note:
            ctk.CTkLabel(hd, text=note, font=font(10), text_color=T.TEXT_DIM, height=18).pack(side="left", padx=(8, 0))
        f._hd = hd
        return f

    # ==================================================================
    # header
    # ==================================================================
    def _build_header(self):
        hd = ctk.CTkFrame(self, fg_color=T.PANEL, corner_radius=10)
        hd.grid(row=0, column=0, columnspan=3, sticky="ew", padx=10, pady=(10, 6))
        hd.grid_columnconfigure(1, weight=1)
        ttl = ctk.CTkFrame(hd, fg_color="transparent")
        ttl.grid(row=0, column=0, sticky="w", padx=(14, 10), pady=8)
        ctk.CTkLabel(ttl, text="Hardware & Sensors", font=font(18, "bold"), text_color=T.TEXT, height=24,
                     anchor="w").pack(anchor="w")
        ctk.CTkLabel(ttl, text="Hardware test bench: try parts and sensors before buying or wiring them. "
                               "Typical datasheet values, approx. INR prices; added sensors are simulated.",
                     font=font(11), text_color=T.TEXT_MUTED, height=16, anchor="w").pack(anchor="w")
        mid = ctk.CTkFrame(hd, fg_color="transparent")
        mid.grid(row=0, column=1, sticky="e", padx=6)
        ctk.CTkLabel(mid, text="Preset", font=font(11), text_color=T.TEXT_MUTED).pack(side="left", padx=(0, 6))
        self.preset_var = tk.StringVar(value="")
        labels = [p["label"] for p in PRESETS.values()]
        self.preset_seg = ctk.CTkSegmentedButton(mid, values=labels, variable=self.preset_var, height=30,
                                                 font=font(11, "bold"), selected_color=T.GOLD_DARK,
                                                 selected_hover_color=T.GOLD, unselected_color=T.CARD_HI,
                                                 unselected_hover_color=T.NAVY_HI, fg_color=T.CARD_HI,
                                                 text_color=T.TEXT, command=self._on_preset)
        self.preset_seg.pack(side="left")
        Tooltip(self.preset_seg, lambda: "\n".join(f"{p['label']}: {p['description']}" for p in PRESETS.values()))
        self.view_btn = self._btn(mid, "Report view", self.toggle_view, width=110)
        self.view_btn.pack(side="left", padx=(10, 0))
        self.verdict = ctk.CTkLabel(hd, text="—", font=font(15, "bold"), width=210, height=40, corner_radius=8,
                                    fg_color=T.STALE_BG, text_color=T.STALE)
        self.verdict.grid(row=0, column=2, sticky="e", padx=(8, 12), pady=8)

    # ==================================================================
    # platform pickers
    # ==================================================================
    def _part_menu_values(self, parts, allow_none=False):
        vals = ([NONE] if allow_none else []) + [menu_label(p) for p in parts]
        return vals

    def _build_platform(self):
        card = self._card(self, "Platform", "parts per category")
        card.grid(row=1, column=0, rowspan=2, sticky="nsew", padx=(10, 5), pady=(0, 10))
        self.platform_card = card
        body = ctk.CTkScrollableFrame(card, fg_color="transparent", width=286, scrollbar_button_color=T.BORDER,
                                      scrollbar_button_hover_color=T.NAVY_HI)
        body.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        body.grid_columnconfigure(0, weight=1)
        self.pickers: Dict[str, tuple] = {}
        rows = [
            ("servo_model", "Servos (x18)", C.by_category("servo"), False),
            ("regulator", "Servo rail", C.regulators("servo"), True),
            ("logic_regulator", "Logic rail", C.regulators("logic") + C.regulators("sensor"), True),
            ("sensor_regulator", "Sensor 5 V rail", C.regulators("sensor") + C.regulators("logic"), True),
            ("battery", "Battery", C.by_category("battery"), False),
            ("mcu", "MCU (firmware)", C.mcus("mcu"), False),
            ("coprocessor", "Co-processor", C.mcus("coprocessor"), True),
            ("radio", "Radio", C.by_category("radio"), True),
        ]
        r = 0
        for key, label, parts, allow_none in rows:
            ctk.CTkLabel(body, text=label, font=font(11), text_color=T.TEXT_MUTED, anchor="w", height=16).grid(
                row=r, column=0, sticky="w", padx=8, pady=(6 if r else 2, 0))
            var = tk.StringVar()
            om = self._option(body, var, self._part_menu_values(parts, allow_none),
                              cmd=lambda v, k=key: self._on_pick(k, v), width=272)
            om.grid(row=r + 1, column=0, sticky="ew", padx=8, pady=(1, 0))
            self.pickers[key] = (var, {menu_label(p): p for p in parts}, om)
            Tooltip(om, lambda k=key: self._pick_tip(k))
            r += 2
        self.part_info = ctk.CTkLabel(body, text="Hover a picker for its specs, notes and approx. price.", font=font(10), text_color=T.TEXT_DIM, anchor="w", justify="left",
                                      wraplength=262, height=30)
        self.part_info.grid(row=r, column=0, sticky="ew", padx=10, pady=(4, 2))
        r += 1
        # enclosure / link / clock / ambient
        grid = ctk.CTkFrame(body, fg_color="transparent")
        grid.grid(row=r, column=0, sticky="ew", padx=4, pady=(4, 0))
        grid.grid_columnconfigure(1, weight=1)
        r += 1
        self.enc_var = tk.StringVar()
        self.link_var = tk.StringVar()
        self.i2c_var = tk.StringVar()
        self.adc_var = tk.StringVar()
        small = [("Enclosure", self.enc_var, list(ENCLOSURES.values()), self._on_misc, 160),
                 ("Co-pro link", self.link_var, ["usb", "uart"], self._on_misc, 160),
                 ("Mega I2C clock", self.i2c_var, ["100 kHz", "400 kHz"], self._on_misc, 160),
                 ("Ext. ADC (ADS1115)", self.adc_var, ["0", "1", "2", "3", "4"], self._on_misc, 160)]
        for k, (lab, var, vals, cmd, w) in enumerate(small):
            ctk.CTkLabel(grid, text=lab, font=font(11), text_color=T.TEXT_MUTED, anchor="w").grid(
                row=k, column=0, sticky="w", padx=4, pady=2)
            self._option(grid, var, vals, cmd=lambda v: self._on_misc(), width=w, height=26).grid(
                row=k, column=1, sticky="e", padx=4, pady=2)
        k = len(small)
        ctk.CTkLabel(grid, text="Ambient (°C)", font=font(11), text_color=T.TEXT_MUTED, anchor="w").grid(
            row=k, column=0, sticky="w", padx=4, pady=2)
        self.amb_entry = self._entry(grid, width=70)
        self.amb_entry.grid(row=k, column=1, sticky="e", padx=4, pady=2)
        self.amb_entry.bind("<KeyRelease>", lambda e: self._on_misc(), add="+")
        # switches
        sw = ctk.CTkFrame(body, fg_color="transparent")
        sw.grid(row=r, column=0, sticky="ew", padx=4, pady=(6, 4))
        sw.grid_columnconfigure(0, weight=1)
        r += 1
        self.flags = {}
        flags = [("radio_adapter", "NRF24 3.3 V adapter board", "5 V -> 3.3 V adapter (AMS1117 + caps) under the NRF24."),
                 ("level_shifters", "Level shifters fitted", "TXS0108E / BSS138 on mixed 3.3 / 5 V signals."),
                 ("pullups_trimmed", "Extra I2C pull-ups removed", "Only one or two breakouts keep their pull-ups."),
                 ("nonblocking_drivers", "Non-blocking drivers", "HC-SR04 / DS18B20 read without blocking loop()."),
                 ("apply_sensor_mass", "Add sensor mass to the twin", "Opt-in: adds the parts' mass to the torso in "
                  "the simulation (changes dynamics). Off keeps the twin bit-identical."),
                 ("systems", "Systems model in the simulation", "Engineering-physics layer: actuator latency and "
                  "torque limits, battery + regulators + rails and the whole-robot thermal network (typical values, "
                  "model estimates). Shown live on the app's Systems HUD page.")]
        for k, (key, lab, tip) in enumerate(flags):
            var = tk.BooleanVar(value=False)
            l = ctk.CTkLabel(sw, text=lab, font=font(11), text_color=T.TEXT, anchor="w")
            l.grid(row=k, column=0, sticky="w", padx=4, pady=2)
            s = self._switch(sw, var, self._on_misc)
            s.grid(row=k, column=1, sticky="e", padx=4, pady=2)
            Tooltip(l, tip)
            self.flags[key] = var

    def _pick_tip(self, key):
        var, by_name, _ = self.pickers[key]
        p = by_name.get(var.get())
        return f"{p.name}\n{p.short_specs()}\n\n{p.notes}" if p else "None selected."

    def _load_hw_into_widgets(self):
        self._loading = True
        try:
            hw = self.hw
            cfg = self.get_cfg()
            defaults = {"servo_model": hw.get("actuator") or getattr(getattr(cfg, "servo", None), "model", "mg995")
                        or "mg995", "battery": "lipo_3s_2200"}
            for key, (var, by_name, om) in self.pickers.items():
                p = C.get(hw.get(key) if hw.get(key) not in (None, "") else defaults.get(key))
                if key in ("regulator", "logic_regulator", "radio") and hw.get(key) in (None, "") and key in DEFAULT_HARDWARE:
                    p = C.get(DEFAULT_HARDWARE[key]) if hw.get(key) is None and DEFAULT_HARDWARE[key] else p
                var.set(menu_label(p) if p is not None and menu_label(p) in by_name else NONE if NONE in om.cget("values")
                        else next(iter(by_name)))
            self.enc_var.set(ENCLOSURES.get(str(hw.get("enclosure", "enclosed")), ENCLOSURES["enclosed"]))
            self.link_var.set(str(hw.get("coprocessor_link", "usb")))
            self.i2c_var.set(f"{int(hw.get('i2c_khz') or 100)} kHz")
            self.adc_var.set(str(int(hw.get("external_adc") or 0)))
            self.amb_entry.delete(0, "end")
            self.amb_entry.insert(0, _fmt_num(float(hw.get("ambient_c", 30.0))))
            for k, v in self.flags.items():
                v.set(bool(hw.get(k, False)))
        finally:
            self._loading = False

    def _on_pick(self, key, value):
        if self._loading:
            return
        var, by_name, _ = self.pickers[key]
        p = by_name.get(value)
        if key == "servo_model" and p is not None and self._on_actuator is not None:
            self._on_actuator(p.id)          # the host applies the profile and calls reload_from_cfg()
            self.part_info.configure(text=f"{p.short}: {p.short_specs()}")
            return
        self.hw[key] = p.id if p is not None else ("none" if value == NONE else None)
        if p is not None:
            self.part_info.configure(text=f"{p.short}: {p.short_specs()}")
        self.preset_var.set("")
        self._changed()

    def _on_misc(self, *_):
        if self._loading:
            return
        inv = {v: k for k, v in ENCLOSURES.items()}
        self.hw["enclosure"] = inv.get(self.enc_var.get(), "enclosed")
        self.hw["coprocessor_link"] = self.link_var.get()
        try:
            self.hw["i2c_khz"] = int(self.i2c_var.get().split()[0])
        except Exception:
            pass
        self.hw["external_adc"] = int(self.adc_var.get() or 0)
        try:
            self.hw["ambient_c"] = float(self.amb_entry.get())
            self.amb_entry.configure(border_color=T.BORDER)
        except ValueError:
            self.amb_entry.configure(border_color=T.FAIL)
        for k, v in self.flags.items():
            self.hw[k] = bool(v.get())
        if self.hw.get("systems"):
            self.hw.setdefault("couple_physics", True)
            self.hw.setdefault("actuator", self.hw.get("servo_model") or self._servo_id())
        self.preset_var.set("")
        self._changed()

    def _servo_id(self) -> str:
        cfg = self.get_cfg()
        p = C.get(getattr(getattr(cfg, "servo", None), "model", None))
        return p.id if p is not None and p.category == "servo" else "mg995"

    def reload_from_cfg(self):
        """Follow the host: re-read hardware + sensors from get_cfg() (after a preset load or an edit there)."""
        cfg = self.get_cfg()
        try:
            self._commit_editor()
        except Exception:
            pass
        hw = {**DEFAULT_HARDWARE, **dict(getattr(cfg, "hardware", None) or {})}
        for k in ("i2c_addresses", "routing", "sensor_parts"):
            hw[k] = dict(hw.get(k) or {})
        sens = [copy.deepcopy(s) for s in (getattr(cfg, "sensors", None) or [])]
        same = (json.dumps(hw, sort_keys=True, default=str) == json.dumps(self.hw, sort_keys=True, default=str)
                and json.dumps(sens, sort_keys=True, default=str) == json.dumps(self.sensors, sort_keys=True,
                                                                               default=str))
        servo_txt = self.pickers["servo_model"][0].get()
        self.hw = hw
        self.sensors = sens
        if not same:
            self.sel = 0 if sens else None
            self.preset_var.set("")
            self._rebuild_sensor_list()
            self._show_editor()
        self._load_hw_into_widgets()
        if not same or self.pickers["servo_model"][0].get() != servo_txt:
            self._changed(now=True)

    def _on_preset(self, label):
        key = next((k for k, p in PRESETS.items() if p["label"] == label), None)
        if key is None:
            return
        hw, sens = preset(key)
        self.hw = {**DEFAULT_HARDWARE, **hw}
        for k in ("i2c_addresses", "routing", "sensor_parts"):
            self.hw[k] = dict(self.hw.get(k) or {})
        self.sensors = sens
        self.sel = 0 if sens else None
        self._load_hw_into_widgets()
        self._rebuild_sensor_list()
        self._show_editor()
        self.preset_var.set(label)
        self._status(f"Preset: {label} ({PRESETS[key]['description']})")
        self._changed(now=True)

    # ==================================================================
    # sensors
    # ==================================================================
    def _build_sensors(self):
        card = self._card(self, "Sensors", "simulated · Mk2 payload (virtual prototype)")
        card.grid(row=1, column=1, rowspan=2, sticky="nsew", padx=5, pady=(0, 10))
        self.sensor_card = card
        bar = ctk.CTkFrame(card, fg_color="transparent")
        bar.pack(fill="x", padx=10, pady=(0, 4))
        tnames = sorted(self.types, key=lambda t: (self.types[t]["category"], self.types[t]["label"]))
        self._type_by_label = {f"{self.types[t]['label']}": t for t in tnames}
        self.add_var = tk.StringVar(value=list(self._type_by_label)[0] if self._type_by_label else "")
        self._option(bar, self.add_var, list(self._type_by_label), width=214).pack(side="left")
        self._btn(bar, "+ Add", self.add_sensor, "primary", width=64).pack(side="left", padx=(6, 0))
        self._btn(bar, "Remove", self.remove_sensor, width=72).pack(side="left", padx=(6, 0))
        self.list_frame = ctk.CTkScrollableFrame(card, fg_color=T.BG, corner_radius=8, height=230,
                                                 scrollbar_button_color=T.BORDER,
                                                 scrollbar_button_hover_color=T.NAVY_HI)
        self.list_frame.pack(fill="x", padx=10, pady=(2, 6))
        self.list_frame.grid_columnconfigure(1, weight=1)
        # editor
        self.editor = ctk.CTkScrollableFrame(card, fg_color="transparent", width=336, scrollbar_button_color=T.BORDER,
                                             scrollbar_button_hover_color=T.NAVY_HI)
        self.editor.pack(fill="both", expand=True, padx=4, pady=(0, 6))
        self.editor.grid_columnconfigure(1, weight=1)
        self.editor.grid_columnconfigure(3, weight=1)

    def _sensor_part(self, s: dict):
        params = s.get("params") or {}
        p = C.get(s.get("part") or params.get("part") or self.hw["sensor_parts"].get(s.get("name")) or
                  self.hw["sensor_parts"].get(s.get("type")))
        if p is None and params.get("model"):
            pm = C.get(params["model"])
            if pm is not None and pm.get("sensor_type") == s.get("type"):
                p = pm
        if p is None and s.get("type") == "servo_feedback":
            sp = C.get(self.hw.get("servo_model"))
            if sp is not None and sp["servo"].get("feedback"):
                p = C.get("smart_servo_bus")
        return p or C.part_for_sensor(str(s.get("type")), params)

    def _host_of(self, s):
        if self.report is None:
            return ""
        for it in self.report.build.items:
            if it.sensor_name == s.get("name") and it.sensor_type == s.get("type"):
                return it.host, it.addrs
        return "", []

    def _rebuild_sensor_list(self):
        for w in self.list_frame.winfo_children():
            w.destroy()
        self.row_widgets = []
        if not self.sensors:
            ctk.CTkLabel(self.list_frame, text="No extra sensors: the robot as built.\nPick a type above and press "
                                               "+ Add, or choose a Mk2 preset.",
                         font=font(11), text_color=T.TEXT_DIM, justify="left").grid(row=0, column=0, padx=10, pady=14,
                                                                                    sticky="w")
            return
        for i, s in enumerate(self.sensors):
            sel = i == self.sel
            row = ctk.CTkFrame(self.list_frame, fg_color=T.CARD_HI if sel else T.CARD, corner_radius=6, height=30,
                               border_width=1 if sel else 0, border_color=T.GOLD_DARK)
            row.grid(row=i, column=0, columnspan=4, sticky="ew", padx=2, pady=1)
            row.grid_columnconfigure(1, weight=1)
            var = tk.BooleanVar(value=s.get("enabled", True) is not False)
            cb = ctk.CTkCheckBox(row, text="", variable=var, width=20, checkbox_width=16, checkbox_height=16,
                                 corner_radius=4, fg_color=T.GOLD, hover_color=T.GOLD_HI, border_color=T.BORDER,
                                 checkmark_color="#17120A", command=lambda i=i, v=var: self._toggle(i, v))
            cb.grid(row=0, column=0, padx=(6, 2), pady=4)
            t = self.types.get(s.get("type"), {})
            name = ctk.CTkLabel(row, text=s.get("name", s.get("type")), font=font(12, "bold"),
                                text_color=T.TEXT if var.get() else T.TEXT_DIM, anchor="w", height=18)
            name.grid(row=0, column=1, sticky="w", padx=(2, 4))
            p = self._sensor_part(s)
            sub = ctk.CTkLabel(row, text=(p.short if p else t.get("part", "")), font=font(11), text_color=T.TEXT_MUTED,
                               anchor="e", height=18, width=96)
            sub.grid(row=0, column=2, sticky="e", padx=4)
            tag = ctk.CTkLabel(row, text="", font=font(9, "bold"), width=46, height=17, corner_radius=8,
                               fg_color=T.INFO_BG, text_color=T.INFO)
            tag.grid(row=0, column=3, sticky="e", padx=(2, 6))
            for w in (row, name, sub, tag):
                w.bind("<Button-1>", lambda e, i=i: self._select(i), add="+")
            Tooltip(name, lambda s=s, p=p: f"{self.types.get(s.get('type'), {}).get('label', s.get('type'))} "
                                           f"({s.get('type')})\n{p.name if p else ''}\n{p.short_specs() if p else ''}")
            self.row_widgets.append((s, tag, sub))
        self._update_row_tags()

    def _update_row_tags(self):
        if self.report is None or not getattr(self, "row_widgets", None):
            return
        names = {"mcu": "MCU", "coprocessor": "CO-PRO", "none": "—"}
        for s, tag, sub in self.row_widgets:
            host, addrs = self._host_of(s) or ("", [])
            if s.get("enabled", True) is False:
                tag.configure(text="OFF", fg_color=T.STALE_BG, text_color=T.STALE)
            elif host == "coprocessor":
                tag.configure(text="CO-PRO", fg_color="#2A2340", text_color="#B79CF2")
            elif host:
                tag.configure(text=names.get(host, host.upper()), fg_color=T.INFO_BG, text_color=T.INFO)
            else:
                tag.configure(text="—", fg_color=T.STALE_BG, text_color=T.STALE)

    def _select(self, i):
        self._commit_editor()
        self.sel = i
        self._rebuild_sensor_list()
        self._show_editor()

    def _toggle(self, i, var):
        self.sensors[i]["enabled"] = bool(var.get())
        self.preset_var.set("")
        self._rebuild_sensor_list()
        self._changed()

    def add_sensor(self, stype: Optional[str] = None):
        stype = stype or self._type_by_label.get(self.add_var.get())
        if not stype:
            return
        self._commit_editor()
        base = stype if stype != "rgb_camera" else "cam_rgb"
        names = {s.get("name") for s in self.sensors}
        name, k = base, 2
        while name in names:
            name, k = f"{base}_{k}", k + 1
        m = {k2: 0.0 for k2 in MOUNT_KEYS}
        m.update(self.types.get(stype, {}).get("default_mount", {}))
        self.sensors.append(dict(type=stype, name=name, params={}, mount=m, enabled=True))
        self.sel = len(self.sensors) - 1
        self.preset_var.set("")
        self._rebuild_sensor_list()
        self._show_editor()
        self._changed()
        self._status(f"Added {name} ({stype}).")

    def remove_sensor(self):
        if self.sel is None or not self.sensors:
            return
        s = self.sensors.pop(self.sel)
        self.sel = min(self.sel, len(self.sensors) - 1) if self.sensors else None
        self.preset_var.set("")
        self._rebuild_sensor_list()
        self._show_editor()
        self._changed()
        self._status(f"Removed {s.get('name')}.")

    # ---- editor -------------------------------------------------------
    def _show_editor(self):
        for w in self.editor.winfo_children():
            w.destroy()
        self.param_widgets = {}
        self.mount_entries = {}
        if self.sel is None or self.sel >= len(self.sensors):
            ctk.CTkLabel(self.editor, text="Select a sensor to edit its part, wiring, parameters and mount.",
                         font=font(11), text_color=T.TEXT_DIM).grid(row=0, column=0, columnspan=4, padx=8, pady=10,
                                                                    sticky="w")
            return
        s = self.sensors[self.sel]
        stype = s.get("type")
        t = self.types.get(stype, {})
        r = 0
        hdr = ctk.CTkFrame(self.editor, fg_color="transparent")
        hdr.grid(row=r, column=0, columnspan=4, sticky="ew", padx=6, pady=(2, 2))
        ctk.CTkLabel(hdr, text=t.get("label", stype), font=font(13, "bold"), text_color=T.TEXT, anchor="w").pack(
            side="left")
        ctk.CTkLabel(hdr, text=f"  {stype} · {t.get('category', '')}", font=font(10), text_color=T.TEXT_DIM).pack(
            side="left")
        r += 1
        # name + part
        def lab(text, row, col):
            ctk.CTkLabel(self.editor, text=text, font=font(11), text_color=T.TEXT_MUTED, anchor="w").grid(
                row=row, column=col, sticky="w", padx=(8, 4), pady=2)
        lab("Name", r, 0)
        self.name_entry = self._entry(self.editor, width=120, justify="left")
        self.name_entry.insert(0, s.get("name", ""))
        self.name_entry.grid(row=r, column=1, sticky="w", padx=4, pady=2)
        self.name_entry.bind("<FocusOut>", lambda e: self._commit_editor(rebuild=True), add="+")
        self.name_entry.bind("<Return>", lambda e: self._commit_editor(rebuild=True), add="+")
        lab("Host", r, 2)
        self.host_var = tk.StringVar(value={"mcu": "MCU", "coprocessor": "Co-processor"}.get(
            self.hw["routing"].get(s.get("name")) or self.hw["routing"].get(stype) or "", "Auto"))
        self._option(self.editor, self.host_var, ["Auto", "MCU", "Co-processor"], cmd=lambda v: self._on_editor(),
                     width=118, height=26).grid(row=r, column=3, sticky="w", padx=4, pady=2)
        r += 1
        lab("Part", r, 0)
        opts = C.parts_for_sensor(stype)
        cur = self._sensor_part(s)
        names = [p.name for p in opts] or ([cur.name] if cur else ["(plugin attributes)"])
        self._part_opts = {p.name: p for p in opts}
        self.part_var = tk.StringVar(value=cur.name if cur and cur.name in names else names[0])
        self._option(self.editor, self.part_var, names, cmd=lambda v: self._on_editor(), width=300, height=26).grid(
            row=r, column=1, columnspan=3, sticky="w", padx=4, pady=2)
        r += 1
        self.addr_entry = None
        if cur is not None and cur.i2c:
            lab("I2C addr", r, 0)
            self.addr_entry = self._entry(self.editor, width=70, justify="left")
            ov = (self.hw["i2c_addresses"].get(s.get("name")) or self.hw["i2c_addresses"].get(stype)
                  or (s.get("params") or {}).get("address"))
            self.addr_entry.insert(0, ov or "")
            self.addr_entry.configure(placeholder_text=fmt_addr(cur.i2c_default))
            self.addr_entry.grid(row=r, column=1, sticky="w", padx=4, pady=2)
            self.addr_entry.bind("<KeyRelease>", lambda e: self._on_editor(), add="+")
            opts_txt = ", ".join(fmt_addr(a) for a in cur.i2c_options)
            ctk.CTkLabel(self.editor, text=f"options {opts_txt}", font=font(10), text_color=T.TEXT_DIM, anchor="w",
                         wraplength=170, justify="left").grid(row=r, column=2, columnspan=2, sticky="w", padx=4)
            r += 1
        if cur is not None:
            ctk.CTkLabel(self.editor, text=cur.short_specs(), font=font(10), text_color=T.TEXT_DIM, anchor="w",
                         justify="left", wraplength=330).grid(row=r, column=0, columnspan=4, sticky="w", padx=8,
                                                              pady=(0, 4))
            r += 1
        # params
        sep = ctk.CTkFrame(self.editor, fg_color=T.BORDER, height=1)
        sep.grid(row=r, column=0, columnspan=4, sticky="ew", padx=8, pady=(4, 2))
        r += 1
        src = "from Sensor.PARAMS" if t.get("source") == "sensors" else "catalogue fallback"
        ctk.CTkLabel(self.editor, text=f"PARAMETERS  ·  {src}", font=font(10, "bold"), text_color=T.GOLD,
                     anchor="w").grid(row=r, column=0, columnspan=4, sticky="w", padx=8, pady=(2, 2))
        r += 1
        spec = dict(t.get("params") or {})
        for k in ("seed", "address", "i2c_addr", "part"):      # handled by the I2C / part fields above
            spec.pop(k, None)
        given = s.get("params") or {}
        col = 0
        for pname, ps in spec.items():
            dv = ps.get("default")
            unit = ps.get("unit") or ""
            txt = pname.replace("_", " ") + (f" ({unit})" if unit and unit not in ("deg", "degC") else
                                             " (°)" if unit == "deg" else " (°C)" if unit == "degC" else "")
            l = ctk.CTkLabel(self.editor, text=txt, font=font(11), text_color=T.TEXT_MUTED, anchor="w")
            l.grid(row=r, column=col * 2, sticky="w", padx=(8, 2), pady=1)
            hl = ps.get("help") or ""
            rng = ""
            if ps.get("min") is not None or ps.get("max") is not None:
                rng = f"range {_fmt_num(ps.get('min'))} .. {_fmt_num(ps.get('max'))}"
            Tooltip(l, f"{pname}: {hl}\ndefault {_fmt_num(dv) or 'auto'}  {rng}".strip())
            val = given.get(pname, None)
            if isinstance(dv, bool):
                var = tk.BooleanVar(value=bool(dv if val is None else val))
                w = self._switch(self.editor, var, self._on_editor)
                w.grid(row=r, column=col * 2 + 1, sticky="w", padx=4, pady=1)
                self.param_widgets[pname] = ("bool", var, ps)
            elif ps.get("choices"):
                var = tk.StringVar(value=str(val if val is not None else dv))
                w = self._option(self.editor, var, [str(c) for c in ps["choices"]], cmd=lambda v: self._on_editor(),
                                 width=92, height=24)
                w.grid(row=r, column=col * 2 + 1, sticky="w", padx=4, pady=1)
                self.param_widgets[pname] = ("choice", var, ps)
            else:
                e = self._entry(self.editor, width=74)
                if val is not None:
                    e.insert(0, _fmt_num(val) if not isinstance(val, str) else val)
                e.configure(placeholder_text=_fmt_num(dv) if dv is not None else "auto")
                e.grid(row=r, column=col * 2 + 1, sticky="w", padx=4, pady=1)
                e.bind("<KeyRelease>", lambda ev: self._on_editor(), add="+")
                self.param_widgets[pname] = ("entry", e, ps)
            col += 1
            if col == 2:
                col = 0
                r += 1
        if col:
            r += 1
        # mount
        sep = ctk.CTkFrame(self.editor, fg_color=T.BORDER, height=1)
        sep.grid(row=r, column=0, columnspan=4, sticky="ew", padx=8, pady=(6, 2))
        r += 1
        ctk.CTkLabel(self.editor, text="MOUNT ON THE TORSO  ·  mm / °, X forward, Y left, Z up", font=font(10, "bold"),
                     text_color=T.GOLD, anchor="w").grid(row=r, column=0, columnspan=4, sticky="w", padx=8, pady=(2, 2))
        r += 1
        mf = ctk.CTkFrame(self.editor, fg_color="transparent")
        mf.grid(row=r, column=0, columnspan=4, sticky="w", padx=4, pady=(0, 6))
        m = {**{k: 0.0 for k in MOUNT_KEYS}, **(t.get("default_mount") or {}), **(s.get("mount") or {})}
        for k, key in enumerate(MOUNT_KEYS):
            ctk.CTkLabel(mf, text=MOUNT_LABELS[key], font=font(11), text_color=T.TEXT_MUTED, width=34, anchor="e").grid(
                row=k // 3, column=(k % 3) * 2, sticky="e", padx=(4, 2), pady=1)
            e = self._entry(mf, width=62)
            e.insert(0, _fmt_num(float(m.get(key, 0.0))))
            e.grid(row=k // 3, column=(k % 3) * 2 + 1, sticky="w", padx=(0, 6), pady=1)
            e.bind("<KeyRelease>", lambda ev: self._on_editor(), add="+")
            self.mount_entries[key] = e

    def _on_editor(self, *_):
        if self._loading:
            return
        self._commit_editor()
        self.preset_var.set("")
        self._changed()

    def _commit_editor(self, rebuild: bool = False):
        """Copy the editor widgets back into self.sensors[self.sel] (invalid numbers are flagged, not stored)."""
        if self.sel is None or self.sel >= len(self.sensors) or not hasattr(self, "name_entry"):
            return
        try:
            if not self.name_entry.winfo_exists():
                return
        except Exception:
            return
        s = self.sensors[self.sel]
        stype = s.get("type")
        old_name = s.get("name")
        nm = self.name_entry.get().strip() or old_name
        if nm != old_name and nm in {x.get("name") for x in self.sensors}:
            self.name_entry.configure(border_color=T.FAIL)
            nm = old_name
        else:
            self.name_entry.configure(border_color=T.BORDER)
        s["name"] = nm
        params = dict(s.get("params") or {})
        for pname, (kind, w, ps) in self.param_widgets.items():
            dv = ps.get("default")
            if kind == "bool":
                v = bool(w.get())
                if v == bool(dv):
                    params.pop(pname, None)
                else:
                    params[pname] = v
            elif kind == "choice":
                v = w.get()
                if str(v) == str(dv):
                    params.pop(pname, None)
                else:
                    params[pname] = v
            else:
                txt = w.get().strip()
                if txt == "":
                    params.pop(pname, None)
                    w.configure(border_color=T.BORDER)
                    continue
                numeric = isinstance(dv, (int, float)) or ps.get("min") is not None or ps.get("max") is not None \
                    or (ps.get("unit") not in (None, ""))
                if numeric:
                    try:
                        x = float(txt)
                        lo, hi = ps.get("min"), ps.get("max")
                        bad = (lo is not None and x < lo) or (hi is not None and x > hi)
                        w.configure(border_color=T.WARN if bad else T.BORDER)
                        params[pname] = int(round(x)) if isinstance(dv, int) and not isinstance(dv, bool) else x
                    except ValueError:
                        if pname in ("address",):
                            params[pname] = txt
                            w.configure(border_color=T.BORDER)
                        else:
                            w.configure(border_color=T.FAIL)
                else:
                    params[pname] = txt
        s["params"] = params
        mount = dict(s.get("mount") or {})
        for key, e in getattr(self, "mount_entries", {}).items():
            try:
                mount[key] = float(e.get())
                e.configure(border_color=T.BORDER)
            except ValueError:
                e.configure(border_color=T.FAIL)
        s["mount"] = mount
        # part / host / address overrides live in the hardware dict (keyed by sensor name)
        pv = self._part_opts.get(self.part_var.get()) if hasattr(self, "part_var") else None
        default_part = C.part_for_sensor(stype, params)
        if old_name != nm:
            for k in ("sensor_parts", "routing", "i2c_addresses"):
                if old_name in self.hw[k]:
                    self.hw[k][nm] = self.hw[k].pop(old_name)
        if pv is not None and (default_part is None or pv.id != default_part.id):
            self.hw["sensor_parts"][nm] = pv.id
            if "model" in params and C.get(params["model"]) is not None:
                params["model"] = pv.id
        else:
            self.hw["sensor_parts"].pop(nm, None)
        hv = {"MCU": "mcu", "Co-processor": "coprocessor"}.get(self.host_var.get()) if hasattr(self, "host_var") else None
        if hv:
            self.hw["routing"][nm] = hv
        else:
            self.hw["routing"].pop(nm, None)
        if self.addr_entry is not None:
            txt = self.addr_entry.get().strip()
            if txt == "":
                self.hw["i2c_addresses"].pop(nm, None)
                self.addr_entry.configure(border_color=T.BORDER)
            elif parse_addr(txt) is None or not (0x03 <= parse_addr(txt) <= 0x77):
                self.addr_entry.configure(border_color=T.FAIL)
            else:
                self.hw["i2c_addresses"][nm] = fmt_addr(parse_addr(txt))
                self.hw["i2c_addresses"].pop(stype, None)
                if "address" in (self.types.get(stype, {}).get("params") or {}):
                    params["address"] = fmt_addr(parse_addr(txt))      # keep the simulated sensor consistent
                self.addr_entry.configure(border_color=T.BORDER)
        if rebuild:
            self._rebuild_sensor_list()
            self._changed()

    # ==================================================================
    # report + BOM
    # ==================================================================
    def _build_report(self):
        card = self._card(self, "Live validation", "static estimates from typical datasheet values")
        card.grid(row=1, column=2, sticky="nsew", padx=(5, 10), pady=(0, 10))
        self.report_card = card
        self.counts = ctk.CTkFrame(card._hd, fg_color="transparent")
        self.counts.pack(side="right")
        self.count_lbls = {}
        for lv in ("FAIL", "WARN", "PASS"):
            fg, bg, _ = T.STATUS[LEVEL_KEY[lv]]
            l = ctk.CTkLabel(self.counts, text=f"0 {lv}", font=font(10, "bold"), height=20, width=62, corner_radius=9,
                             fg_color=bg, text_color=fg)
            l.pack(side="left", padx=2)
            self.count_lbls[lv] = l
        # budget tiles
        tiles = ctk.CTkFrame(card, fg_color="transparent")
        tiles.pack(fill="x", padx=10, pady=(2, 6))
        self.tiles = {}
        specs = [("mass", "Mass"), ("torque", "Gait torque"), ("rail", "Servo rail"), ("buck", "Buck hot-spot"),
                 ("runtime", "Runtime"), ("cost", "Parts cost")]
        for k, (key, title) in enumerate(specs):
            tiles.grid_columnconfigure(k, weight=1, uniform="tile")
            f = ctk.CTkFrame(tiles, fg_color=T.CARD, corner_radius=8)
            f.grid(row=0, column=k, sticky="ew", padx=3)
            strip = ctk.CTkFrame(f, height=3, corner_radius=1, fg_color=T.STALE)
            strip.pack(fill="x", padx=8, pady=(6, 0))
            ctk.CTkLabel(f, text=title, font=font(10), text_color=T.TEXT_MUTED, height=14, anchor="w").pack(
                fill="x", padx=9, pady=(3, 0))
            v = ctk.CTkLabel(f, text="—", font=font(15, "bold"), text_color=T.TEXT, height=20, anchor="w")
            v.pack(fill="x", padx=9)
            d = ctk.CTkLabel(f, text="", font=font(9), text_color=T.TEXT_DIM, height=13, anchor="w")
            d.pack(fill="x", padx=9, pady=(0, 6))
            self.tiles[key] = (strip, v, d)
        # checks list (a tk Text with coloured tags: fast to refresh, wraps cleanly)
        self.checks_box = ctk.CTkTextbox(card, fg_color=T.BG, corner_radius=8, wrap="word", font=font(12),
                                         text_color=T.TEXT, border_width=0, activate_scrollbars=True,
                                         scrollbar_button_color=T.BORDER, scrollbar_button_hover_color=T.NAVY_HI)
        self.checks_box.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        tb = self.checks_box._textbox
        sc = self.scale
        px = lambda n: -max(1, int(round(n * sc)))
        tb.configure(padx=int(10 * sc), pady=int(8 * sc), spacing1=int(2 * sc), spacing3=int(2 * sc),
                     cursor="arrow")
        for lv in ("FAIL", "WARN", "PASS"):
            fg, bg, _ = T.STATUS[LEVEL_KEY[lv]]
            tb.tag_configure(f"chip_{lv}", background=bg, foreground=fg, font=(T.FONT_FAMILY, px(10), "bold"))
            tb.tag_configure(f"bar_{lv}", foreground=fg, font=(T.FONT_FAMILY, px(12), "bold"))
        tb.tag_configure("area", foreground=T.TEXT, font=(T.FONT_FAMILY, px(12), "bold"))
        tb.tag_configure("msg", foreground=T.TEXT, font=(T.FONT_FAMILY, px(11.5)), lmargin1=int(4 * sc),
                         lmargin2=int(62 * sc), spacing1=int(1 * sc))
        tb.tag_configure("fix", foreground=T.GOLD_HI, font=(T.FONT_FAMILY, px(11)), lmargin1=int(62 * sc),
                         lmargin2=int(62 * sc), spacing1=int(2 * sc))
        tb.tag_configure("fixlbl", foreground=T.GOLD, font=(T.FONT_FAMILY, px(11), "bold"))
        tb.tag_configure("detail", foreground=T.TEXT_DIM, font=(T.FONT_FAMILY, px(10.5)), lmargin1=int(62 * sc),
                         lmargin2=int(62 * sc))
        tb.tag_configure("gap", font=(T.FONT_FAMILY, px(5)))
        tb.tag_configure("hl", background="#2A2116")
        for lv in ("FAIL", "WARN", "PASS"):
            tb.tag_raise(f"chip_{lv}", "hl")
        tb.tag_configure("head", foreground=T.TEXT_MUTED, font=(T.FONT_FAMILY, px(10), "bold"), spacing1=int(6 * sc),
                         spacing3=int(3 * sc))
        tb.tag_configure("first", lmargin1=int(4 * sc), lmargin2=int(62 * sc))
        # BOM
        self.bom_card = self._card(self, "Bill of materials", "approx. INR, typical masses")
        self.bom_card.grid(row=2, column=2, sticky="nsew", padx=(5, 10), pady=(0, 10))
        self.bom_tot = ctk.CTkLabel(self.bom_card._hd, text="", font=font(11, "bold"), text_color=T.TEXT)
        self.bom_tot.pack(side="right")
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        rh = int(22 * sc)
        style.configure("HW.Treeview", background=T.CARD, fieldbackground=T.CARD, foreground=T.TEXT,
                        rowheight=rh, borderwidth=0, font=(T.FONT_FAMILY, px(11)))
        style.configure("HW.Treeview.Heading", background=T.CARD_HI, foreground=T.TEXT_MUTED, relief="flat",
                        borderwidth=0, font=(T.FONT_FAMILY, px(10.5), "bold"))
        style.map("HW.Treeview", background=[("selected", T.NAVY_HI)], foreground=[("selected", T.TEXT)])
        style.map("HW.Treeview.Heading", background=[("active", T.NAVY_HI)])
        style.configure("HW.Vertical.TScrollbar", background=T.CARD_HI, troughcolor=T.BG, bordercolor=T.BG,
                        arrowcolor=T.TEXT_MUTED, lightcolor=T.CARD_HI, darkcolor=T.CARD_HI)
        tf = tk.Frame(self.bom_card, bg=T.PANEL)
        tf.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        cols = ("item", "qty", "mass", "ma", "price", "host")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", style="HW.Treeview", height=6)
        heads = {"item": ("Item", 330, "w"), "qty": ("Qty", 44, "e"), "mass": ("Mass g", 70, "e"),
                 "ma": ("mA typ", 66, "e"), "price": ("₹ approx", 90, "e"), "host": ("   Wired to", 120, "w")}
        for c in cols:
            t, w, a = heads[c]
            self.tree.heading(c, text=t, anchor=a)
            self.tree.column(c, width=int(w * sc), anchor=a, stretch=(c == "item"))
        self.tree.tag_configure("sec", background=T.NAVY, foreground=T.GOLD)
        self.tree.tag_configure("odd", background="#17202B")
        self.tree.tag_configure("tot", background=T.CARD_HI, foreground=T.TEXT)
        vs = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview, style="HW.Vertical.TScrollbar")
        self.tree.configure(yscrollcommand=vs.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vs.pack(side="right", fill="y")
        bar = ctk.CTkFrame(self.bom_card, fg_color="transparent")
        bar.pack(fill="x", padx=10, pady=(0, 10))
        self._btn(bar, "Export BOM (.md)", lambda: self.export_bom("md"), width=130).pack(side="left")
        self._btn(bar, "Export BOM (.csv)", lambda: self.export_bom("csv"), width=130).pack(side="left", padx=(6, 0))
        self._btn(bar, "Export report", self.export_report, width=112).pack(side="left", padx=(6, 0))
        self.lab_btn = self._btn(bar, "Open in Sensor Lab  ▸", self.open_lab, "accent", width=170)
        self.lab_btn.pack(side="right")
        Tooltip(self.lab_btn, "Run these sensors in the Sensor Lab (simulated readings, live dashboard) in the "
                              "selected world.")
        self.world_var = tk.StringVar(value="forest")
        self._option(bar, self.world_var, LAB_WORLDS, width=100, height=30).pack(side="right", padx=(0, 6))
        self.status_lbl = ctk.CTkLabel(bar, text="", font=font(10), text_color=T.TEXT_DIM, anchor="w", width=10)
        if self._status_cb is None:          # hosted: the Studio's status bar shows the messages
            self.status_lbl.pack(side="left", padx=(10, 0), fill="x", expand=True)
        self.grid_rowconfigure(2, weight=0)

    # ---- validation -----------------------------------------------------
    def current_cfg(self):
        """A copy of the host's config with this tab's hardware and sensors applied."""
        cfg = self.get_cfg()
        try:
            new = cfg.copy()
        except Exception:
            new = copy.deepcopy(cfg)
        hw = copy.deepcopy(self.hw)
        try:
            new.hardware = hw
            new.sensors = copy.deepcopy(self.sensors)
        except Exception:
            pass
        return new

    def _changed(self, now: bool = False):
        if self._after is not None:
            try:
                self.after_cancel(self._after)
            except Exception:
                pass
        self._after = self.after(10 if now else 220, self._revalidate_now)

    def _revalidate_now(self):
        self._after = None
        cfg = self.get_cfg()
        try:
            self.report = hardware_report(cfg, hardware=copy.deepcopy(self.hw), sensors=copy.deepcopy(self.sensors))
            self.bom = build_bom(self.report.build)
        except Exception as ex:          # never let a bad combination take the Studio down
            self._status(f"validation failed: {ex!r}")
            return
        self._render_report()
        self._render_bom()
        self._update_row_tags()
        if self.set_cfg is not None:
            try:
                self.set_cfg(self.current_cfg())
            except Exception as ex:
                self._status(f"set_cfg failed: {ex!r}")

    def _render_report(self):
        rep = self.report
        s = rep.summary
        fg, bg, _ = T.STATUS[LEVEL_KEY[s["verdict"]]]
        txt = {"FAIL": f"FAIL  ·  {s['n_fail']} blocking", "WARN": f"PASS with {s['n_warn']} warning"
               + ("s" if s["n_warn"] != 1 else ""), "PASS": "PASS  ·  all checks"}[s["verdict"]]
        self.verdict.configure(text=txt, fg_color=bg, text_color=fg)
        for lv, l in self.count_lbls.items():
            l.configure(text=f"{s['n_' + lv.lower()]} {lv}")
        b = s["budget"]
        e = rep.build.est
        def tile(key, value, detail, level):
            strip, v, d = self.tiles[key]
            col = {"PASS": T.OK, "WARN": T.WARN, "FAIL": T.FAIL}.get(level, T.STALE)
            strip.configure(fg_color=col)
            v.configure(text=value)
            d.configure(text=detail)
        lvl_of = lambda area: min((c.level for c in rep.checks if c.area.startswith(area)),
                                  key=lambda x: {"FAIL": 0, "WARN": 1, "PASS": 2}[x], default="PASS")
        tile("mass", f"{b['mass_kg']:.2f} kg", f"{b['added_mass_g']:+.0f} g vs as built", lvl_of("Mass"))
        tile("torque", f"{b['torque_pct']:.0f} %", f"of stall ({rep.build.servo.short})", lvl_of("Mass"))
        tile("rail", f"{b['rail_walk_a']:.1f} A", f"walking, {b['rail_peak_a']:.1f} A peak", lvl_of("Servo rail"))
        bh = b["buck_hotspot_c"]
        tile("buck", f"{bh:.0f} °C" if bh == bh else "—",
             ENC_SHORT.get(str(self.hw.get("enclosure")), "") + f", {rep.build.regulator.short}" if rep.build.regulator
             else "no servo buck",
             lvl_of("Buck thermal"))
        tile("runtime", f"{b['runtime_min']:.0f} min", f"walking, {rep.build.battery.short}", lvl_of("Runtime"))
        tile("cost", f"₹{b['cost_inr'] / 1000:.1f}k", f"+₹{b['cost_added_inr'] / 1000:.1f}k Mk2 (approx)",
             "PASS")
        # checks
        tb = self.checks_box._textbox
        y = tb.yview()[0]
        tb.configure(state="normal")
        tb.delete("1.0", "end")
        cur = None
        for c in rep.sorted_checks():
            if c.level != cur:
                cur = c.level
                head = {"FAIL": "BLOCKING ISSUES", "WARN": "WARNINGS", "PASS": "PASSING CHECKS"}[cur]
                tb.insert("end", head + "\n", ("head",))
            hl = ("hl",) if (c.level == "FAIL" and "INA219" in c.message and "0x40" in c.message) else ()
            tb.insert("end", f" {c.level} ", (f"chip_{c.level}",))
            tb.insert("end", "  ", ("msg",) + hl)
            tb.insert("end", c.area + "   ", ("area",) + hl)
            tb.insert("end", c.message + "\n", ("msg", "first") + hl)
            if c.fix and c.level != "PASS":
                tb.insert("end", "Fix  ", ("fix", "fixlbl") + hl)
                tb.insert("end", c.fix + "\n", ("fix",) + hl)
            if c.detail and c.level != "PASS":
                tb.insert("end", c.detail + "\n", ("detail",) + hl)
            tb.insert("end", "\n", ("gap",))
        tb.insert("end", C.CATALOG_LABEL + "\n", ("detail",))
        tb.configure(state="disabled")
        tb.yview_moveto(y)

    def _render_bom(self):
        bom = self.bom
        self.tree.delete(*self.tree.get_children())
        cur = None
        k = 0
        for r in bom.rows:
            if r.section != cur:
                cur = r.section
                st = bom.section_totals(cur)
                lbl = "AS BUILT (on the real robot)" if cur == "As built" else "MK2 ADDITIONS (virtual prototype)"
                self.tree.insert("", "end", values=(lbl, "", f"{st['mass_g']:.0f}", f"{st['current_typ_ma']:.0f}",
                                                    f"{st['price_inr']:,.0f}", ""), tags=("sec",))
            self.tree.insert("", "end", values=(r.item, r.qty, f"{r.mass_g:.0f}" if r.mass_g >= 1 else f"{r.mass_g:.1f}",
                                                f"{r.current_typ_ma:.0f}" if r.current_typ_ma else "—",
                                                f"{r.price_inr:,.0f}" if r.price_inr else "—", "   " + r.host),
                             tags=("odd",) if k % 2 else ())
            k += 1
        t = bom.totals
        self.bom_tot.configure(text=f"{len(bom.rows)} lines · {t['mass_g'] / 1000:.2f} kg of parts · "
                                    f"~₹{t['price_inr']:,.0f}")

    # ---- view ----------------------------------------------------------
    def toggle_view(self):
        self.set_view("report" if self._view == "editor" else "editor")

    def set_view(self, view: str):
        self._view = view
        if view == "report":
            self.platform_card.grid_remove()
            self.sensor_card.grid_remove()
            self.report_card.grid_configure(column=0, columnspan=3, padx=10, rowspan=2)
            self.bom_card.grid_remove()
            self.view_btn.configure(text="Editor view")
        else:
            self.platform_card.grid()
            self.sensor_card.grid()
            self.report_card.grid_configure(column=2, columnspan=1, padx=(5, 10), rowspan=1)
            self.bom_card.grid()
            self.view_btn.configure(text="Report view")

    # ---- export / lab ----------------------------------------------------
    def _export_dir(self) -> Path:
        d = PROJECT_DIR / "exports"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def export_bom(self, kind="md", path=None) -> Optional[Path]:
        if self.bom is None:
            return None
        if path is None:
            ext = ".md" if kind == "md" else ".csv"
            path = filedialog.asksaveasfilename(parent=self, title="Export BOM", defaultextension=ext,
                                                initialdir=str(self._export_dir()), initialfile=f"bom_mk2{ext}",
                                                filetypes=[("Markdown", "*.md")] if kind == "md" else [("CSV", "*.csv")])
            if not path:
                return None
        p = Path(path)
        if kind == "md":
            self.bom.save_markdown(p)
        else:
            self.bom.to_csv(p)
        self._status(f"BOM saved: {p}")
        return p

    def export_report(self, path=None) -> Optional[Path]:
        if self.report is None:
            return None
        if path is None:
            path = filedialog.asksaveasfilename(parent=self, title="Export validation report", defaultextension=".md",
                                                initialdir=str(self._export_dir()), initialfile="hardware_validation.md",
                                                filetypes=[("Markdown", "*.md")])
            if not path:
                return None
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.report.to_markdown(), encoding="utf-8")
        self._status(f"Report saved: {p}")
        return p

    def write_lab_config(self, path=None) -> Path:
        """The current config (with this tab's sensors + hardware) as JSON for the Sensor Lab."""
        cfg = self.current_cfg()
        try:
            d = cfg.to_dict()
        except Exception:
            d = {}
        d["sensors"] = copy.deepcopy(self.sensors)
        d["hardware"] = copy.deepcopy(self.hw)
        if path is None:
            fd, path = tempfile.mkstemp(prefix="twinforge_sensorlab_", suffix=".json")
            os.close(fd)
        p = Path(path)
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        return p

    def open_lab(self):
        if self._open_lab_cb is not None:          # hosted: the Studio opens it (frozen-aware, logged)
            try:
                self._commit_editor()
            except Exception:
                pass
            return self._open_lab_cb(world=self.world_var.get(), cfg=self.current_cfg())
        if not L.sensor_lab_available():
            self._status("The Sensor Lab is not available in this build.")
            return None
        p = self.write_lab_config()
        cmd = L.sensor_lab_command(str(p), self.world_var.get())
        try:
            proc = subprocess.Popen(cmd, cwd=str(PROJECT_DIR))
        except Exception as ex:
            self._status(f"could not start the Sensor Lab: {ex}")
            return None
        self.lab_procs.append(proc)
        self._status(f"Sensor Lab started ({self.world_var.get()}), config {p.name}")
        return proc


# ======================================================================
# standalone window
# ======================================================================
def _window_bounds(win):
    import ctypes.wintypes as wt
    hwnd = int(win.wm_frame(), 16)
    rect = wt.RECT()
    hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(wt.HWND(hwnd), ctypes.c_uint(9), ctypes.byref(rect),
                                                    ctypes.sizeof(rect))
    if hr != 0:
        raise OSError(hr)
    return hwnd, (rect.left, rect.top, rect.right, rect.bottom)


def _print_window(hwnd, bounds):
    """PrintWindow(PW_RENDERFULLCONTENT) of a window (same method as the Studio's screenshots)."""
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
        if not u32.PrintWindow(wt.HWND(hwnd), hdc, 2):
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
    if max(img.convert("L").getextrema()) < 10:
        return None
    return img


def screenshot(win, path) -> str:
    from PIL import ImageGrab
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    win.update_idletasks()
    win.update()
    img, how = None, "ImageGrab"
    try:
        hwnd, bbox = _window_bounds(win)
        img = _print_window(hwnd, bbox)
        how = "PrintWindow"
    except Exception:
        x, y = win.winfo_rootx(), win.winfo_rooty()
        bbox = (x, y, x + win.winfo_width(), y + win.winfo_height())
    if img is None:
        img, how = ImageGrab.grab(bbox=bbox, all_screens=True), "ImageGrab"
    img.save(path)
    print(f"[hardware_tab] screenshot {path}  {img.size[0]}x{img.size[1]} ({how})", flush=True)
    return str(path)


class _Holder:
    def __init__(self, cfg):
        self.cfg = cfg

    def get(self):
        return self.cfg

    def set(self, cfg):
        self.cfg = cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hexapod_twin.studio.hardware_tab",
                                 description=f"{STUDIO_NAME}: Hardware & Sensors view (standalone)")
    ap.add_argument("--config", help="robot JSON (default: configs/hexapod_mk2_sensors.json if present)")
    ap.add_argument("--preset", choices=list(PRESETS), help="start from a hardware preset")
    ap.add_argument("--select", help="sensor name to select in the list")
    ap.add_argument("--screenshot", metavar="PNG", help="save the editor view and exit")
    ap.add_argument("--report-shot", metavar="PNG", help="save the full-width validation report view and exit")
    ap.add_argument("--export-dir", metavar="DIR", help="also export BOM (.md/.csv) and the report there, then exit")
    ap.add_argument("--size", default="", help="window size WxH in logical px (default: maximised)")
    a = ap.parse_args(argv)
    _dpi_aware()
    from hexapod_twin.config import RobotConfig
    path = a.config
    if path is None:
        mk2 = PROJECT_DIR / "configs" / "hexapod_mk2_sensors.json"
        path = str(mk2) if mk2.exists() and not a.preset else None
    cfg = RobotConfig.load(path) if path else RobotConfig.default()
    holder = _Holder(cfg)
    ctk.set_appearance_mode("dark")
    root = ctk.CTk(fg_color=T.BG)
    root.title(f"{STUDIO_NAME}  —  Hardware & Sensors")
    tab = HardwareSensorsTab(root, holder.get, holder.set)
    tab.pack(fill="both", expand=True)
    if a.preset:
        tab._on_preset(PRESETS[a.preset]["label"])
    if a.select:
        for i, s in enumerate(tab.sensors):
            if s.get("name") == a.select:
                tab._select(i)
    if a.size:
        w, h = (int(x) for x in a.size.lower().split("x"))
        root.geometry(f"{w}x{h}+10+10")
    else:
        root.geometry("1400x860+10+10")
        if sys.platform == "win32":
            root.after(30, lambda: root.state("zoomed"))
    scripted = bool(a.screenshot or a.report_shot or a.export_dir)

    def run_script():
        tab._revalidate_now()
        root.update()
        if a.export_dir:
            d = Path(a.export_dir)
            tab.export_bom("md", d / "bom_mk2.md")
            tab.export_bom("csv", d / "bom_mk2.csv")
            tab.export_report(d / "hardware_validation.md")
        if a.screenshot:
            screenshot(root, a.screenshot)
        if a.report_shot:
            tab.set_view("report")
            root.update()
            root.after(400, lambda: (screenshot(root, a.report_shot), root.destroy()))
            return
        root.destroy()

    if scripted:
        root.after(1600, run_script)
    root.mainloop()
    for p in tab.lab_procs:
        pass                     # the Sensor Lab keeps running on its own
    return 0


if __name__ == "__main__":
    sys.exit(main())
