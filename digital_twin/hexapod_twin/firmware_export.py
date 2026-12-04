"""Export a RobotConfig to the real firmware's ``Config.h`` (6 legs x 3 DOF only).

The exported file is produced from the *structure* of the real
``firmware/HexapodMain/Config.h``: every line, comment, pin definition and
per-robot calibration array (NEUTRAL_US, DIR_SIGN, IMU signs, VBAT divider) is
kept, and only the constants that the digital twin models are substituted with
the configured values. The real firmware is never modified.

    from hexapod_twin.firmware_export import export_config_h, verify_compile
    res = export_config_h(cfg)                 # -> digital_twin/exports/Config.h
    print(res.path, res.changes, res.warnings)
    ok, log = verify_compile(res.path)         # arduino-cli compile -b arduino:avr:mega

Command line::

    python -m hexapod_twin.firmware_export [--config cfg.json] [--out exports/Config.h] [--verify]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .config import PROJECT_DIR, RobotConfig
from .kinematics import leg_layout

ROOT_DIR = PROJECT_DIR.parent                                   # C:\...\Hexapod
FIRMWARE_DIR = ROOT_DIR / "firmware" / "HexapodMain"
FIRMWARE_CONFIG_H = FIRMWARE_DIR / "Config.h"
EXPORT_DIR = PROJECT_DIR / "exports"
DEFAULT_EXPORT_PATH = EXPORT_DIR / "Config.h"

ARDUINO_CLI_CANDIDATES = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Arduino IDE" / "resources" / "app" / "lib"
    / "backend" / "resources" / "arduino-cli.exe",
    Path(r"C:\Program Files\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"),
]
FIRMWARE_LEG_ORDER = ["LF", "LM", "LR", "RF", "RM", "RR"]

# Values hard-coded in HexapodMain.ino (not in Config.h). If the twin's config
# differs, the export warns that the firmware will not follow it.
_HARDCODED = [
    ("imu.yaw_deadband_dps", lambda c: c.imu.yaw_deadband_dps, 0.3, "yaw deadband 0.3 deg/s (imuUpdate)"),
    ("gait.lift_fade_s", lambda c: c.gait.lift_fade_s, 0.25, "lift fade 0.25 s (gaitUpdate)"),
    ("autonomy.backup_speed_frac", lambda c: c.autonomy.backup_speed_frac, 0.6, "back-up speed 0.6 x AUTO_SPEED"),
    ("safety.link_sit_s", lambda c: c.safety.link_sit_s, 5.0, "link-loss sit-down after 5000 ms"),
]


class ExportError(ValueError):
    """The configuration cannot be expressed in the 6x3 firmware."""


@dataclass
class ExportResult:
    path: Path
    text: str
    changes: List[Tuple[str, str, str]] = field(default_factory=list)   # (name, old, new)
    warnings: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------
def c_float(v: float, decimals: int = 4) -> str:
    """C float literal: 56.752 -> '56.752f', 35 -> '35.0f', -0.0 -> '0.0f'."""
    v = float(v)
    if not math.isfinite(v):
        raise ExportError(f"non-finite value {v}")
    if abs(v) < 0.5 * 10 ** -decimals:
        v = 0.0
    s = f"{v:.{decimals}f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    if s in ("-0.0",):
        s = "0.0"
    return s + "f"


def c_int(v: float, lo: Optional[int] = None, hi: Optional[int] = None, name: str = "") -> str:
    i = int(round(float(v)))
    if (lo is not None and i < lo) or (hi is not None and i > hi):
        raise ExportError(f"{name} = {i} does not fit the firmware type range [{lo}, {hi}]")
    return str(i)


def _num(s: str) -> Optional[float]:
    s = s.strip().rstrip("fFuUlL")
    try:
        return float(s)
    except ValueError:
        return None


def _same(old: str, new: str) -> bool:
    if old.strip() == new.strip():
        return True
    a, b = _num(old), _num(new)
    return a is not None and b is not None and abs(a - b) < 1e-6


# --------------------------------------------------------------------------
# substitution engine
# --------------------------------------------------------------------------
class _Sub:
    def __init__(self, text: str):
        self.text = text
        self.changes: List[Tuple[str, str, str]] = []

    def scalar(self, name: str, new: str) -> None:
        """Replace the initialiser of ``NAME = value`` inside a ``const`` declaration."""
        pat = re.compile(r"(\bconst\b[^;\n]*?\b" + re.escape(name) + r"\s*=\s*)([^,;\n]+?)(\s*[,;])")
        found = list(pat.finditer(self.text))
        if len(found) != 1:
            raise ExportError(f"Config.h template: expected exactly one constant {name}, found {len(found)}")
        m = found[0]
        old = m.group(2)
        if _same(old, new):
            new = old                      # keep the original spelling (e.g. 0.30f)
        else:
            self.changes.append((name, old.strip(), new))
        self.text = self.text[:m.start(2)] + new + self.text[m.end(2):]

    def array(self, name: str, values: Sequence[str]) -> None:
        """Replace ``NAME[N] = { a, b, ... };`` keeping each element's column width."""
        pat = re.compile(r"(\bconst\b[^;\n]*?\b" + re.escape(name) + r"\s*\[\s*(\d+)\s*\]\s*=\s*\{)([^}]*)(\})")
        found = list(pat.finditer(self.text))
        if len(found) != 1:
            raise ExportError(f"Config.h template: expected exactly one array {name}, found {len(found)}")
        m = found[0]
        n = int(m.group(2))
        if n != len(values):
            raise ExportError(f"{name}[{n}] needs {n} values, got {len(values)}")
        old_items = [x for x in m.group(3).split(",")]
        if len(old_items) != n:
            raise ExportError(f"Config.h template: cannot parse {name}")
        new_items = []
        for old, new in zip(old_items, values):
            if _same(old, new):
                new_items.append(old)      # unchanged: keep the original text
                continue
            width = len(old.strip())
            lead = old[: len(old) - len(old.lstrip())]
            trail = old[len(old.rstrip()):]
            new_items.append(lead + new.rjust(width) + trail)
        body = ",".join(new_items)
        olds = [o.strip() for o in old_items]
        if not all(_same(o, v) for o, v in zip(olds, values)):
            self.changes.append((name, "{" + ", ".join(olds) + "}", "{" + ", ".join(values) + "}"))
        self.text = self.text[:m.start(3)] + body + self.text[m.end(3):]


def _leg_arrays(cfg: RobotConfig) -> Tuple[List[str], List[str], List[str], List[str]]:
    legs = leg_layout(cfg)
    if len(legs) != 6:
        raise ExportError("the firmware supports exactly 6 legs")
    xs = [c_float(L.x_mm, 3) for L in legs]
    ys = [c_float(L.y_mm, 3) for L in legs]
    ang = []
    for L in legs:
        a = math.degrees(L.mount_rad)
        a = (a + 180.0) % 360.0 - 180.0
        ang.append(c_float(a, 2))
    return xs, ys, ang, [L.name for L in legs]


def check_exportable(cfg: RobotConfig) -> List[str]:
    """Errors that make a firmware export impossible (empty list = exportable)."""
    errs = []
    if cfg.num_legs != 6:
        errs.append(f"the firmware drives 6 legs (18 servos); this config has {cfg.num_legs} legs")
    if cfg.dof_per_leg != 3:
        errs.append(f"the firmware IK (legIK) is 3-DOF; this config has {cfg.dof_per_leg} DOF per leg")
    return errs


def render_config_h(cfg: RobotConfig, template_text: Optional[str] = None,
                    source_label: str = "") -> ExportResult:
    """Return the exported Config.h text (no file written)."""
    errs = check_exportable(cfg)
    if errs:
        raise ExportError("; ".join(errs))
    if template_text is None:
        template_text = FIRMWARE_CONFIG_H.read_text(encoding="utf-8")
    s = _Sub(template_text)
    warnings: List[str] = []

    # ---- geometry ----
    s.scalar("L_COXA", c_float(cfg.coxa_mm, 3))
    s.scalar("L_FEMUR", c_float(cfg.femur_mm, 3))
    s.scalar("L_TIBIA", c_float(cfg.tibia_mm, 3))
    xs, ys, ang, names = _leg_arrays(cfg)
    if names != FIRMWARE_LEG_ORDER:
        warnings.append(f"leg names {names} are mapped to the firmware order {FIRMWARE_LEG_ORDER}")
    s.array("LEG_X", xs)
    s.array("LEG_Y", ys)
    s.array("LEG_MOUNT_DEG", ang)

    # ---- poses ----
    st = cfg.stance
    s.scalar("STAND_REACH", c_float(st.reach_mm, 2))
    s.scalar("STAND_HEIGHT", c_float(st.height_mm, 2))
    s.scalar("SIT_REACH", c_float(st.sit_reach_mm, 2))
    s.scalar("SIT_HEIGHT", c_float(st.sit_height_mm, 2))
    s.scalar("HEIGHT_MIN", c_float(st.height_min_mm, 2))
    s.scalar("HEIGHT_MAX", c_float(st.height_max_mm, 2))
    s.scalar("POSE_TIME_S", c_float(st.pose_time_s, 3))

    # ---- gait ----
    g = cfg.gait
    if g.type != "tripod":
        warnings.append(f"gait type '{g.type}' is simulation-only: HexapodMain.ino implements the tripod gait")
    s.scalar("GAIT_PERIOD_S", c_float(g.period_s, 3))
    s.scalar("STEP_HEIGHT", c_float(g.step_height_mm, 2))
    s.scalar("MAX_STRIDE", c_float(g.max_stride_mm, 2))
    s.scalar("WZ_MAX_DPS", c_float(g.wz_max_dps, 2))
    s.scalar("CMD_SMOOTH_S", c_float(g.cmd_smooth_s, 3))

    # ---- servo calibration constants + joint limits ----
    s.scalar("US_PER_DEG", c_float(cfg.servo.us_per_deg, 3))
    jl = cfg.joint_limits_deg
    s.array("JOINT_MIN", [c_float(jl.coxa[0], 1), c_float(jl.femur[0], 1), c_float(jl.tibia[0], 1)])
    s.array("JOINT_MAX", [c_float(jl.coxa[1], 1), c_float(jl.femur[1], 1), c_float(jl.tibia[1], 1)])

    # ---- IMU / PID ----
    s.scalar("COMP_ALPHA", c_float(cfg.imu.comp_alpha, 4))
    p = cfg.pid_heading
    s.scalar("HDG_KP", c_float(p.kp, 4))
    s.scalar("HDG_KI", c_float(p.ki, 4))
    s.scalar("HDG_KD", c_float(p.kd, 4))
    s.scalar("HDG_I_MAX", c_float(p.i_max, 3))
    lv = cfg.leveling
    s.scalar("ENABLE_LEVELING", "true" if lv.enabled else "false")
    s.scalar("LVL_KP", c_float(lv.kp, 4))
    s.scalar("LVL_KI", c_float(lv.ki, 4))
    s.scalar("LVL_KD", c_float(lv.kd, 4))
    s.scalar("LVL_MAX_DEG", c_float(lv.max_deg, 2))

    # ---- autonomy ----
    au = cfg.autonomy
    s.scalar("AUTO_SPEED_MM_S", c_float(au.speed_mm_s, 2))
    s.scalar("TURN_ANGLE_DEG", c_float(au.turn_angle_deg, 2))
    s.scalar("BACKUP_TURN_DEG", c_float(au.backup_turn_deg, 2))
    s.scalar("BACKUP_MS", c_int(au.backup_s * 1000, 0, 2 ** 32 - 1, "BACKUP_MS"))
    s.scalar("TURN_TOL_DEG", c_float(au.turn_tol_deg, 2))
    s.scalar("TURN_SETTLE_MS", c_int(au.settle_s * 1000, 0, 2 ** 32 - 1, "TURN_SETTLE_MS"))
    s.scalar("TURN_TIMEOUT_MS", c_int(au.timeout_s * 1000, 0, 2 ** 32 - 1, "TURN_TIMEOUT_MS"))
    s.scalar("IR_DEBOUNCE", c_int(cfg.ir.debounce, 1, 255, "IR_DEBOUNCE"))

    # ---- safety ----
    pw = cfg.power
    s.scalar("RADIO_TIMEOUT_MS", c_int(cfg.safety.radio_timeout_s * 1000, 1, 2 ** 32 - 1, "RADIO_TIMEOUT_MS"))
    s.scalar("VBAT_LOW", c_float(pw.cells * pw.cutoff_v_per_cell, 2))
    s.scalar("VBAT_PRESENT", c_float(pw.present_v, 2))
    s.scalar("VBAT_LOW_MS", c_int(pw.low_batt_s * 1000, 0, 2 ** 32 - 1, "VBAT_LOW_MS"))
    if pw.cells * 4.2 / 3.0 > 5.0:
        warnings.append(f"{pw.cells}S pack: {pw.cells * 4.2:.1f} V / VBAT_DIVIDER 3.0 = "
                        f"{pw.cells * 4.2 / 3.0:.2f} V exceeds the 5 V ADC range; change the divider")

    # ---- timing ----
    s.scalar("LOOP_US", c_int(1e6 / cfg.control_hz, 1000, 2 ** 32 - 1, "LOOP_US"))
    s.scalar("STAGGER_MS", c_int(cfg.safety.stagger_s * 1000, 0, 255, "STAGGER_MS"))

    for key, get, fw, desc in _HARDCODED:
        try:
            v = float(get(cfg))
        except Exception:
            continue
        if abs(v - fw) > 1e-6:
            warnings.append(f"{key} = {v:g} is not exported: HexapodMain.ino hard-codes the {desc}")

    # ---- keep the explanatory comments consistent with the new values ----
    def recomment(pattern: str, new: str) -> None:
        s.text = re.sub(pattern, new, s.text, count=1, flags=re.M)
    vmax = 2.0 * g.max_stride_mm / g.period_s
    recomment(r"(VMAX_MM_S\s*=.*//\s*)~\d+(\.\d+)? mm/s", rf"\g<1>~{vmax:.0f} mm/s")
    recomment(r"(\bVBAT_LOW\s*=.*//\s*)\d+(\.\d+)? V/cell", rf"\g<1>{pw.cutoff_v_per_cell:g} V/cell")
    recomment(r"(\bLOOP_US\s*=.*//\s*)\d+(\.\d+)? Hz", rf"\g<1>{cfg.control_hz:g} Hz")

    # ---- banner ----
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "// ======================================================================",
        "// GENERATED by Hexapod Digital Twin Studio (firmware_export.py)",
        f"// Robot config : {cfg.name}" + (f"  [{source_label}]" if source_label else ""),
        f"// Generated    : {now}",
        "// Template     : firmware/HexapodMain/Config.h (structure, pins and per-servo",
        "//                calibration arrays NEUTRAL_US / DIR_SIGN are kept unchanged)",
        "// Values come from the digital twin configuration. They were validated in",
        "// SIMULATION only; re-check on the hardware before running the robot.",
    ]
    if s.changes:
        lines.append("// Changed vs the original firmware Config.h:")
        for nm, old, new in s.changes:
            lines.append(f"//   {nm}: {old} -> {new}")
    else:
        lines.append("// No value differs from the original firmware Config.h.")
    for w in warnings:
        lines.append(f"// NOTE: {w}")
    lines.append("// ======================================================================")
    text = "\n".join(lines) + "\n" + s.text
    return ExportResult(path=DEFAULT_EXPORT_PATH, text=text, changes=s.changes, warnings=warnings)


def export_config_h(cfg: RobotConfig, out_path=None, source_label: str = "") -> ExportResult:
    """Write the exported Config.h (default ``digital_twin/exports/Config.h``).
    Refuses to write into the firmware folder."""
    out = Path(out_path) if out_path is not None else DEFAULT_EXPORT_PATH
    out = out.resolve()
    if out.is_dir():
        out = out / "Config.h"
    fw = FIRMWARE_DIR.resolve()
    if out == FIRMWARE_CONFIG_H.resolve() or fw in out.parents or out.parent == fw:
        raise ExportError("refusing to write into firmware/HexapodMain: the real firmware is never overwritten")
    res = render_config_h(cfg, source_label=source_label)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res.text, encoding="utf-8", newline="\n")
    res.path = out
    return res


# --------------------------------------------------------------------------
# compile check
# --------------------------------------------------------------------------
def find_arduino_cli() -> Optional[Path]:
    for p in ARDUINO_CLI_CANDIDATES:
        if p.is_file():
            return p
    w = shutil.which("arduino-cli")
    return Path(w) if w else None


def verify_compile(config_h_path, fqbn: str = "arduino:avr:mega", timeout_s: float = 240.0) -> Tuple[bool, str]:
    """Copy the HexapodMain sketch into a temporary folder with the exported
    Config.h and compile it with arduino-cli. Returns (ok, output)."""
    cli = find_arduino_cli()
    if cli is None:
        return False, "arduino-cli not found (install the Arduino IDE 2.x)"
    tmp = Path(tempfile.mkdtemp(prefix="hexapod_fw_check_"))
    try:
        sk = tmp / "HexapodMain"
        sk.mkdir()
        for f in FIRMWARE_DIR.iterdir():
            if f.is_file():
                shutil.copy2(f, sk / f.name)
        shutil.copy2(config_h_path, sk / "Config.h")
        flags = 0x08000000 if sys.platform == "win32" else 0     # CREATE_NO_WINDOW
        try:
            p = subprocess.run([str(cli), "compile", "-b", fqbn, str(sk)], capture_output=True, text=True,
                               timeout=timeout_s, creationflags=flags)
        except subprocess.TimeoutExpired:
            return False, f"arduino-cli timed out after {timeout_s:.0f} s"
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode == 0, out.strip()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def summarize_compile(output: str) -> str:
    """One line such as 'Sketch uses 22218 bytes (8%) of program storage'."""
    for line in output.splitlines():
        if line.startswith("Sketch uses"):
            return line.strip()
    lines = [l for l in output.splitlines() if l.strip()]
    return lines[-1] if lines else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export a twin config to firmware Config.h (6 legs x 3 DOF)")
    ap.add_argument("--config", default=None, help="robot JSON (default: configs/hexapod_default.json)")
    ap.add_argument("--out", default=str(DEFAULT_EXPORT_PATH))
    ap.add_argument("--verify", action="store_true", help="compile the sketch with the exported Config.h")
    a = ap.parse_args(argv)
    cfg = RobotConfig.load(a.config) if a.config else RobotConfig.default()
    try:
        res = export_config_h(cfg, a.out, source_label=Path(a.config).name if a.config else "hexapod_default.json")
    except ExportError as e:
        print("EXPORT FAILED:", e)
        return 2
    print(f"wrote {res.path}")
    for nm, old, new in res.changes:
        print(f"  changed {nm}: {old} -> {new}")
    for w in res.warnings:
        print("  note:", w)
    if a.verify:
        ok, out = verify_compile(res.path)
        print("compile:", "OK" if ok else "FAILED", "-", summarize_compile(out))
        if not ok:
            print(out)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
