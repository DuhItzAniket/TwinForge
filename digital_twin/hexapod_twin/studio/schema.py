"""Editable parameters of the Studio: field specs (label, unit, range, help),
the tab/section layout, robot presets and servo presets.

A field ``path`` addresses a value inside RobotConfig:
``"gait.period_s"``, ``"joint_limits_deg.femur.0"`` (list index) or
``"ir.sensors.*.range_mm"`` (``*`` = every element; read from the first).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..config import CONFIG_DIR, RobotConfig


# --------------------------------------------------------------------------
# path helpers
# --------------------------------------------------------------------------
def get_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if part == "*":
            cur = cur[0] if len(cur) else None
        elif part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
        if cur is None:
            return None
    return cur


def set_path(obj: Any, path: str, value: Any) -> None:
    parts = path.split(".")

    def rec(cur, i):
        part = parts[i]
        last = i == len(parts) - 1
        if part == "*":
            for el in cur:
                if last:
                    raise ValueError("'*' cannot be the last path element")
                rec(el, i + 1)
            return
        if part.isdigit():
            if last:
                cur[int(part)] = value
            else:
                rec(cur[int(part)], i + 1)
            return
        if last:
            setattr(cur, part, value)
        else:
            rec(getattr(cur, part), i + 1)
    rec(obj, 0)


# --------------------------------------------------------------------------
# field specs
# --------------------------------------------------------------------------
@dataclass
class FieldSpec:
    path: str
    label: str
    unit: str = ""
    kind: str = "float"            # float | int | choice | bool | text
    lo: Optional[float] = None
    hi: Optional[float] = None
    help: str = ""
    fw: str = ""                   # firmware constant name (Config.h), if any
    choices: Sequence[Any] = ()
    decimals: int = 3
    sim_only: bool = False         # simulation-only parameter (no firmware equivalent)
    servo_field: bool = False      # editing it turns the servo preset into "Custom"

    def fmt(self, v: Any) -> str:
        if v is None:
            return ""
        if self.kind == "float":
            s = f"{float(v):.{self.decimals}f}"
            if "." in s:                       # never strip the zeros of an integer ("2200" stays 2200)
                s = s.rstrip("0").rstrip(".")
            return s if s not in ("", "-0") else "0"
        if self.kind == "int":
            return str(int(round(float(v))))
        return str(v)

    def parse(self, text: str) -> Tuple[Any, Optional[str]]:
        """Return (value, error message or None)."""
        t = text.strip().replace(",", ".")
        if self.kind == "text":
            if not t:
                return None, f"{self.label} must not be empty"
            return t, None
        if self.kind in ("float", "int"):
            if t == "":
                return None, f"{self.label}: please enter a number"
            try:
                v = float(t)
            except ValueError:
                return None, f"{self.label}: '{text.strip()}' is not a number"
            if not math.isfinite(v):
                return None, f"{self.label}: value must be finite"
            if self.kind == "int":
                if abs(v - round(v)) > 1e-9:
                    return None, f"{self.label} must be a whole number"
                v = int(round(v))
            if self.lo is not None and v < self.lo:
                return None, f"{self.label} must be at least {self.fmt(self.lo)} {self.unit}".rstrip()
            if self.hi is not None and v > self.hi:
                return None, f"{self.label} must be at most {self.fmt(self.hi)} {self.unit}".rstrip()
            return v, None
        return text, None

    def range_text(self) -> str:
        if self.kind in ("float", "int") and self.lo is not None and self.hi is not None:
            return f"{self.fmt(self.lo)} – {self.fmt(self.hi)} {self.unit}".strip()
        if self.kind == "choice":
            return " / ".join(str(c) for c in self.choices)
        return ""


F = FieldSpec

# (tab, [(section title, section note, [FieldSpec...]), ...])
SECTIONS: List[Tuple[str, List[Tuple[str, str, List[FieldSpec]]]]] = [
    ("Morphology", [
        ("Robot", "", [
            F("name", "Robot name", kind="text", help="Free text shown in reports and in the exported files."),
            F("num_legs", "Number of legs", kind="choice", choices=(4, 6, 8),
              help="4, 6 or 8 legs, half on each side. The real robot is a hexapod (6 legs = 18 servos)."),
            F("dof_per_leg", "DOF per leg", kind="choice", choices=(2, 3),
              help="3 DOF = coxa yaw + femur pitch + tibia pitch (real robot). 2 DOF = coxa + femur, with the "
                   "tibia rigidly perpendicular to the femur (cheaper, but reach is tied to height)."),
            F("layout", "Leg layout", kind="choice", choices=("measured", "ellipse"),
              help="measured = explicit coxa pivot positions (the real robot's CAD values). ellipse = legs spread "
                   "evenly on an ellipse of body length x width, mount angle splayed by the corner angle."),
        ]),
        ("Body", "Length / width / splay apply to the ellipse layout.", [
            F("body_length_mm", "Body length", "mm", lo=80, hi=800, decimals=1,
              help="Ellipse layout: distance between the front and rear coxa rows (ellipse major axis)."),
            F("body_width_mm", "Body width", "mm", lo=60, hi=600, decimals=1,
              help="Ellipse layout: body width at the middle legs (ellipse minor axis)."),
            F("corner_splay_deg", "Corner splay", "deg", lo=0, hi=80, decimals=1,
              help="Ellipse layout: mount angle of the front legs from the forward axis (rear = 180 - splay)."),
            F("body_thickness_mm", "Body thickness", "mm", lo=10, hi=150, decimals=1,
              help="Height of the body shell. Sets the ground clearance (stand height - thickness/2)."),
        ]),
        ("Leg links (joint-to-joint distances)", "", [
            F("coxa_mm", "Coxa length", "mm", lo=10, hi=200, fw="L_COXA",
              help="Coxa pivot -> femur joint, horizontal. Real robot: 56.752 mm."),
            F("femur_mm", "Femur length", "mm", lo=20, hi=400, fw="L_FEMUR",
              help="Femur joint -> knee (tibia joint). Real robot: 87.632 mm."),
            F("tibia_mm", "Tibia length", "mm", lo=20, hi=500, fw="L_TIBIA",
              help="Knee -> foot tip. Real robot: 163.691 mm."),
        ]),
        ("Mass", "Link masses include the servo they carry.", [
            F("total_mass_kg", "Total mass", "kg", lo=0.3, hi=20, decimals=3,
              help="Everything: frame, servos, battery, electronics. Real robot: 2.75 kg. Body mass = total - legs."),
            F("link_mass_g.coxa", "Coxa link mass", "g", lo=5, hi=1000, decimals=1,
              help="Coxa bracket + the femur servo it carries (coxa servos count as body mass)."),
            F("link_mass_g.femur", "Femur link mass", "g", lo=5, hi=1000, decimals=1,
              help="Femur brackets + the tibia servo."),
            F("link_mass_g.tibia", "Tibia link mass", "g", lo=5, hi=1000, decimals=1,
              help="Tibia link + rubber foot."),
        ]),
    ]),
    ("Joints & Servos", [
        ("Joint limits (how far each joint may turn)",
         "Firmware degrees, 0 = reference pose (coxa straight out, femur level, tibia vertical).", [
            F("joint_limits_deg.coxa.0", "Coxa min", "deg", lo=-150, hi=0, decimals=1, fw="JOINT_MIN[0]",
              help="Most backward coxa angle (+ = leg forward)."),
            F("joint_limits_deg.coxa.1", "Coxa max", "deg", lo=0, hi=150, decimals=1, fw="JOINT_MAX[0]",
              help="Most forward coxa angle."),
            F("joint_limits_deg.femur.0", "Femur min", "deg", lo=-150, hi=0, decimals=1, fw="JOINT_MIN[1]",
              help="Lowest femur angle (+ = up)."),
            F("joint_limits_deg.femur.1", "Femur max", "deg", lo=0, hi=150, decimals=1, fw="JOINT_MAX[1]",
              help="Highest femur angle."),
            F("joint_limits_deg.tibia.0", "Tibia min", "deg", lo=-150, hi=0, decimals=1, fw="JOINT_MIN[2]",
              help="Tibia angle with the knee most closed (+ = foot outward). Unused for 2-DOF legs."),
            F("joint_limits_deg.tibia.1", "Tibia max", "deg", lo=0, hi=150, decimals=1, fw="JOINT_MAX[2]",
              help="Tibia angle with the knee most open."),
        ]),
        ("Servo", "Datasheet values; torque and speed are interpolated linearly in voltage.", [
            F("servo.supply_v", "Servo supply", "V", lo=4.0, hi=8.4, decimals=2,
              help="Servo rail voltage. Real robot: SZBK buck set to 6.0 V (MG995: 11 kg-cm instead of 9.4)."),
            F("servo.stall_torque_kgcm_4v8", "Stall torque @ 4.8 V", "kg-cm", lo=1, hi=80, decimals=2, servo_field=True,
              help="Datasheet stall torque at 4.8 V."),
            F("servo.stall_torque_kgcm_6v", "Stall torque @ 6.0 V", "kg-cm", lo=1, hi=80, decimals=2, servo_field=True,
              help="Datasheet stall torque at 6.0 V."),
            F("servo.speed_s60_4v8", "Speed @ 4.8 V", "s/60°", lo=0.03, hi=1.0, decimals=3, servo_field=True,
              help="No-load time for 60 degrees at 4.8 V."),
            F("servo.speed_s60_6v", "Speed @ 6.0 V", "s/60°", lo=0.03, hi=1.0, decimals=3, servo_field=True,
              help="No-load time for 60 degrees at 6.0 V."),
            F("servo.stall_current_a", "Stall current", "A", lo=0.2, hi=10, decimals=2, servo_field=True,
              help="Current at stall torque. Current model: I = idle + |tau|/tau_stall x (stall - idle)."),
            F("servo.idle_current_a", "Idle current", "A", lo=0.0, hi=2, decimals=3, servo_field=True,
              help="Current of a servo holding position with no load."),
            F("servo.mass_g", "Servo mass", "g", lo=5, hi=300, decimals=1, servo_field=True,
              help="Mass of one servo (already included in the link masses)."),
            F("servo.us_per_deg", "Pulse per degree", "µs/deg", lo=5, hi=20, decimals=3, fw="US_PER_DEG",
              help="PWM pulse change per degree (measured with ServoCalibration 't'). Sets the command resolution."),
            F("servo.stall_error_deg", "Stall at error", "deg", lo=2, hi=20, decimals=1, sim_only=True,
              help="Simulation: position error at which the servo reaches full stall torque (servo stiffness)."),
        ]),
    ]),
    ("Gait & Stance", [
        ("Gait", "", [
            F("gait.type", "Gait type", kind="choice", choices=("tripod", "ripple", "wave"),
              help="tripod = two alternating leg groups (real robot, fastest). ripple = statically stable, >= 3 feet "
                   "down for 6+ legs. wave = one leg at a time (most stable, slowest)."),
            F("gait.period_s", "Gait period", "s", lo=0.3, hi=5, decimals=3, fw="GAIT_PERIOD_S",
              help="One full gait cycle (every leg steps once). Real robot: 1.2 s."),
            F("gait.step_height_mm", "Step height", "mm", lo=5, hi=120, decimals=1, fw="STEP_HEIGHT",
              help="Foot lift during the swing phase."),
            F("gait.max_stride_mm", "Max stride", "mm", lo=5, hi=200, decimals=1, fw="MAX_STRIDE",
              help="Maximum foot travel per stance phase. VMAX = stride / (period x duty factor)."),
            F("gait.cmd_smooth_s", "Command smoothing", "s", lo=0.01, hi=2, decimals=3, fw="CMD_SMOOTH_S",
              help="Low-pass time constant on the velocity commands (smooth starts and stops)."),
            F("gait.wz_max_dps", "Max turn rate", "deg/s", lo=1, hi=120, decimals=1, fw="WZ_MAX_DPS",
              help="Maximum yaw rate; also the heading-PID output limit."),
        ]),
        ("Stance (feet relative to the coxa joint)", "", [
            F("stance.reach_mm", "Stand reach", "mm", lo=0, hi=300, decimals=1, fw="STAND_REACH",
              help="Horizontal femur joint -> foot distance when standing. Small reach = less femur torque."),
            F("stance.height_mm", "Stand height", "mm", lo=20, hi=300, decimals=1, fw="STAND_HEIGHT",
              help="Foot depth below the coxa joint when standing (pot2 centre)."),
            F("stance.sit_reach_mm", "Sit reach", "mm", lo=0, hi=300, decimals=1, fw="SIT_REACH",
              help="Reach in the sitting pose."),
            F("stance.sit_height_mm", "Sit height", "mm", lo=10, hi=300, decimals=1, fw="SIT_HEIGHT",
              help="Foot depth in the sitting pose (body rests on the ground)."),
            F("stance.height_min_mm", "Height min (pot2)", "mm", lo=10, hi=300, decimals=1, fw="HEIGHT_MIN",
              help="Body height with pot2 fully down."),
            F("stance.height_max_mm", "Height max (pot2)", "mm", lo=10, hi=300, decimals=1, fw="HEIGHT_MAX",
              help="Body height with pot2 fully up."),
            F("stance.pose_time_s", "Sit <-> stand time", "s", lo=0.2, hi=10, decimals=2, fw="POSE_TIME_S",
              help="Duration of the stand-up / sit-down transition."),
        ]),
    ]),
    ("Control", [
        ("Heading PID (IMU yaw -> turn rate)", "Derivative on measurement, integral clamp, output clamped to the max turn rate.", [
            F("pid_heading.kp", "Kp", "(deg/s)/deg", lo=0, hi=20, decimals=4, fw="HDG_KP",
              help="Proportional gain: heading error (deg) -> turn rate (deg/s). Firmware: 1.2."),
            F("pid_heading.ki", "Ki", "1/s", lo=0, hi=10, decimals=4, fw="HDG_KI",
              help="Integral gain: removes the steady drift caused by servo mismatch. Firmware: 0.15."),
            F("pid_heading.kd", "Kd", "s", lo=0, hi=5, decimals=4, fw="HDG_KD",
              help="Derivative gain on the measured yaw (no kick on target changes). Firmware: 0.05."),
            F("pid_heading.i_max", "Integral limit", "deg/s", lo=0, hi=40, decimals=2, fw="HDG_I_MAX",
              help="Anti-windup clamp of the integral term."),
        ]),
        ("Body levelling PI (optional)", "", [
            F("leveling.enabled", "Levelling", kind="bool", fw="ENABLE_LEVELING",
              help="Tilt the body plane against the IMU roll/pitch (terrain levelling). Firmware default: off."),
            F("leveling.kp", "Level Kp", "", lo=0, hi=10, decimals=4, fw="LVL_KP", help="Levelling proportional gain."),
            F("leveling.ki", "Level Ki", "1/s", lo=0, hi=10, decimals=4, fw="LVL_KI", help="Levelling integral gain."),
            F("leveling.max_deg", "Level max", "deg", lo=0, hi=30, decimals=2, fw="LVL_MAX_DEG",
              help="Maximum body correction angle."),
        ]),
        ("Autonomous mode (IR obstacle avoidance)", "", [
            F("autonomy.speed_mm_s", "Cruise speed", "mm/s", lo=5, hi=200, decimals=1, fw="AUTO_SPEED_MM_S",
              help="Forward speed in AUTO mode."),
            F("autonomy.turn_angle_deg", "Turn angle", "deg", lo=5, hi=180, decimals=1, fw="TURN_ANGLE_DEG",
              help="Heading change away from a one-sided obstacle (left IR -> turn right)."),
            F("autonomy.backup_turn_deg", "Back-up turn", "deg", lo=5, hi=180, decimals=1, fw="BACKUP_TURN_DEG",
              help="Turn after backing up (both IR sensors triggered)."),
            F("autonomy.backup_s", "Back-up time", "s", lo=0, hi=10, decimals=2, fw="BACKUP_MS",
              help="How long to walk backwards when both sensors see an obstacle."),
            F("autonomy.turn_tol_deg", "Turn tolerance", "deg", lo=0.5, hi=30, decimals=2, fw="TURN_TOL_DEG",
              help="Turn is done when |error| < tolerance for the settle time."),
            F("autonomy.settle_s", "Turn settle time", "s", lo=0, hi=5, decimals=2, fw="TURN_SETTLE_MS",
              help="Time the error must stay inside the tolerance."),
            F("autonomy.timeout_s", "Turn timeout", "s", lo=1, hi=60, decimals=1, fw="TURN_TIMEOUT_MS",
              help="Give up a turn after this long."),
            F("ir.debounce", "IR debounce", "ticks", kind="int", lo=1, hi=20, fw="IR_DEBOUNCE",
              help="Consecutive 20 ms reads before an IR detection counts."),
            F("ir.sensors.*.range_mm", "IR detection range", "mm", lo=20, hi=800, decimals=0,
              help="FC-51 detection distance (set with the module's trimmer; real robot ~150-200 mm)."),
        ]),
        ("Sensors & imperfections", "", [
            F("imu.comp_alpha", "Complementary alpha", "", lo=0.5, hi=0.999, decimals=4, fw="COMP_ALPHA",
              help="Gyro weight of the roll/pitch complementary filter (0.98)."),
            F("imu.gyro_bias_dps", "Gyro bias (max)", "deg/s", lo=0, hi=5, decimals=3, sim_only=True,
              help="Simulation: constant random gyro bias in +-this range (removed by the start-up calibration)."),
            F("imperfection.enabled", "Imperfections", kind="bool", sim_only=True,
              help="Simulation: servo calibration offsets + left/right gain mismatch, which make the real robot "
                   "drift without the heading PID. Turn off for an ideal robot."),
            F("imperfection.servo_offset_std_deg", "Servo offset (std)", "deg", lo=0, hi=10, decimals=2, sim_only=True,
              help="Residual calibration error per servo (MG995 spline tooth = 14.4 deg, trimmed in software)."),
            F("imperfection.stride_asymmetry", "L/R stride asymmetry", "", lo=-0.5, hi=0.5, decimals=3, sim_only=True,
              help="Systematic left/right coxa gain mismatch (+ = left strides longer). Model assumption, not measured."),
            F("imperfection.seed", "Imperfection seed", "", kind="int", lo=0, hi=99999, sim_only=True,
              help="Random seed for the per-servo errors."),
        ]),
    ]),
    ("Power", [
        ("Battery", "", [
            F("power.cells", "LiPo cells (S)", "cells", kind="int", lo=1, hi=6,
              help="Series cells. Real robot: 3S 2200 mAh 80C."),
            F("power.capacity_mah", "Capacity", "mAh", lo=200, hi=20000, decimals=0,
              help="Battery capacity (runtime estimate)."),
            F("power.internal_resistance_ohm", "Pack + wiring resistance", "Ω", lo=0.001, hi=1, decimals=4,
              help="Pack internal resistance + wiring + fuse + switch (voltage sag under load)."),
            F("power.cutoff_v_per_cell", "Low-battery cutoff", "V/cell", lo=3.0, hi=3.9, decimals=3, fw="VBAT_LOW",
              help="Below cells x cutoff for the low-battery time the robot sits down and locks. 3S: 10.5 V."),
            F("power.low_batt_s", "Low-battery time", "s", lo=0.1, hi=30, decimals=2, fw="VBAT_LOW_MS",
              help="Voltage must stay low this long before the lock."),
            F("power.initial_soc", "Initial charge", "0-1", lo=0.05, hi=1.0, decimals=3, sim_only=True,
              help="Simulation: state of charge at the start of a run."),
        ]),
        ("Regulators", "", [
            F("power.buck_limit_a", "Servo buck limit", "A", lo=1, hi=60, decimals=1,
              help="Constant-current limit of the servo buck converter (SZBK 20 A module set to ~15 A)."),
            F("power.buck_efficiency", "Buck efficiency", "0-1", lo=0.5, hi=1.0, decimals=3,
              help="Efficiency of the buck converters."),
            F("power.logic_current_a", "Logic current", "A", lo=0, hi=3, decimals=3,
              help="Mega + NRF24 PA/LNA + IMU + IR on the 7.5 V LM2596 rail."),
        ]),
        ("Safety", "", [
            F("safety.radio_timeout_s", "Radio timeout", "s", lo=0.05, hi=5, decimals=3, fw="RADIO_TIMEOUT_MS",
              help="No packet for this long -> stop and stand."),
            F("safety.stagger_s", "Servo power-up stagger", "s", lo=0, hi=0.255, decimals=3, fw="STAGGER_MS",
              help="Delay between enabling consecutive servos (limits the inrush current)."),
            F("control_hz", "Control loop rate", "Hz", lo=10, hi=500, decimals=1, fw="LOOP_US",
              help="Firmware loop frequency (50 Hz = 20 ms)."),
        ]),
    ]),
]

ALL_FIELDS: Dict[str, FieldSpec] = {f.path: f for _, secs in SECTIONS for _, _, fl in secs for f in fl}

# --------------------------------------------------------------------------
# presets
# --------------------------------------------------------------------------
PRESETS: Dict[str, Optional[Path]] = {
    "Hexapod H1 (as built)": CONFIG_DIR / "hexapod_default.json",
    "Hexapod H1 + systems model": CONFIG_DIR / "hexapod_full_systems.json",
    "Hexapod Mk2 (virtual prototype)": CONFIG_DIR / "hexapod_mk2_sensors.json",
    "Quadruped": CONFIG_DIR / "quadruped_example.json",
    "Octopod": CONFIG_DIR / "octopod_example.json",
    "Custom": None,
}
PRESETS = {k: v for k, v in PRESETS.items() if v is None or Path(v).exists()}   # skip missing example files
DEFAULT_PRESET = "Hexapod H1 (as built)"

# Nominal datasheet values. DS3218 values at 4.8/6 V are interpolated from
# the 5 V / 6.8 V datasheet points (approximate).
SERVO_PRESETS: Dict[str, Optional[Dict[str, Any]]] = {
    "MG995": dict(model="MG995", stall_torque_kgcm_4v8=9.4, stall_torque_kgcm_6v=11.0, speed_s60_4v8=0.17,
                  speed_s60_6v=0.13, stall_current_a=2.5, idle_current_a=0.12, mass_g=55.0,
                  dims_mm=[40.7, 19.7, 42.9]),
    "MG996R": dict(model="MG996R", stall_torque_kgcm_4v8=9.4, stall_torque_kgcm_6v=11.0, speed_s60_4v8=0.17,
                   speed_s60_6v=0.14, stall_current_a=2.5, idle_current_a=0.12, mass_g=55.0,
                   dims_mm=[40.7, 19.7, 42.9]),
    "DS3218": dict(model="DS3218", stall_torque_kgcm_4v8=18.7, stall_torque_kgcm_6v=20.4, speed_s60_4v8=0.163,
                   speed_s60_6v=0.148, stall_current_a=2.8, idle_current_a=0.15, mass_g=60.0,
                   dims_mm=[40.0, 20.0, 40.5]),
    "Custom": None,
}
SERVO_KEYS = ["stall_torque_kgcm_4v8", "stall_torque_kgcm_6v", "speed_s60_4v8", "speed_s60_6v",
              "stall_current_a", "idle_current_a", "mass_g"]


def servo_preset_of(cfg: RobotConfig) -> str:
    """Name of the servo preset matching cfg.servo, else 'Custom'."""
    for name, vals in SERVO_PRESETS.items():
        if vals is None:
            continue
        if all(abs(float(getattr(cfg.servo, k)) - float(vals[k])) < 1e-6 for k in SERVO_KEYS):
            return name
    return "Custom"


def apply_servo_preset(cfg: RobotConfig, name: str) -> bool:
    vals = SERVO_PRESETS.get(name)
    if not vals:
        return False
    for k, v in vals.items():
        setattr(cfg.servo, k, list(v) if isinstance(v, list) else v)
    return True


def load_preset(name: str) -> RobotConfig:
    p = PRESETS.get(name)
    if p is None or not Path(p).exists():
        return RobotConfig.default()
    return RobotConfig.load(p)
