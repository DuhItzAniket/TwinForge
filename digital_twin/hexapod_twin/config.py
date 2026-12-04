"""Robot configuration: nested dataclasses, JSON load/save and validation.

The defaults reproduce the REAL hexapod (firmware/HexapodMain/Config.h):
coxa 56.752 mm, femur 87.632 mm, tibia 163.691 mm, 18x MG995 at 6.0 V,
tripod gait (1.2 s period, 35 mm step, 50 mm max stride), heading PID
Kp 1.2 / Ki 0.15 / Kd 0.05, and so on.

Typical use::

    from hexapod_twin.config import RobotConfig
    cfg = RobotConfig.load("configs/hexapod_default.json")
    for issue in cfg.validate():
        print(issue.level, issue.field, issue.message)
    cfg.gait.period_s = 1.0
    cfg.save("my_robot.json")

Unknown JSON keys are ignored (with a warning collected in ``cfg.load_warnings``),
missing keys take the defaults below, so older JSON files keep loading.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, List, NamedTuple, Optional

G = 9.80665
KGCM_TO_NM = G / 100.0  # 1 kg*cm = 0.0980665 N*m

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent              # digital_twin/
CONFIG_DIR = PROJECT_DIR / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "hexapod_default.json"


class Issue(NamedTuple):
    """One validation finding. level is 'error', 'warning' or 'info'."""
    level: str
    field: str
    message: str


# --------------------------------------------------------------------------
# Sub-configs
# --------------------------------------------------------------------------
@dataclass
class LegMount:
    """A coxa pivot in the body frame (X forward, Y left), mm, and the neutral
    coxa direction in degrees CCW from +X seen from above."""
    name: str = "L"
    x_mm: float = 0.0
    y_mm: float = 0.0
    angle_deg: float = 90.0


@dataclass
class JointLimits:
    """Joint limits in firmware degrees (reference pose = 0)."""
    coxa: List[float] = field(default_factory=lambda: [-50.0, 50.0])
    femur: List[float] = field(default_factory=lambda: [-60.0, 85.0])
    tibia: List[float] = field(default_factory=lambda: [-80.0, 50.0])

    def as_list(self, dof: int = 3) -> List[List[float]]:
        out = [list(self.coxa), list(self.femur), list(self.tibia)]
        return out[:dof]


@dataclass
class LinkMass:
    """Link masses in grams, servo mass included.
    coxa = coxa bracket + femur servo, femur = femur brackets + tibia servo,
    tibia = tibia link + foot. The coxa servos are part of the body mass."""
    coxa: float = 75.0
    femur: float = 85.0
    tibia: float = 45.0


@dataclass
class ServoConfig:
    """Servo datasheet values. Torque/speed are interpolated linearly in voltage."""
    model: str = "MG995"
    supply_v: float = 6.0
    stall_torque_kgcm_4v8: float = 9.4
    stall_torque_kgcm_6v: float = 11.0
    speed_s60_4v8: float = 0.17
    speed_s60_6v: float = 0.13
    stall_current_a: float = 2.5
    idle_current_a: float = 0.12
    mass_g: float = 55.0
    us_per_deg: float = 10.5          # firmware US_PER_DEG (pulse quantisation)
    # --- simulation-only actuator tuning (not in the firmware) ---
    stall_error_deg: float = 7.0      # position error at which full stall torque is reached
    armature_kgm2: float = 0.0025     # reflected rotor inertia (gearbox) per joint
    damping_nms: float = 0.0          # 0 = auto: stall_torque / no-load speed (back-EMF)
    frictionloss_nm: float = 0.02     # gear-train friction
    dims_mm: List[float] = field(default_factory=lambda: [40.7, 19.7, 42.9])

    def stall_torque_kgcm(self, v: Optional[float] = None) -> float:
        v = self.supply_v if v is None else v
        t48, t6 = self.stall_torque_kgcm_4v8, self.stall_torque_kgcm_6v
        return t48 + (t6 - t48) * (v - 4.8) / (6.0 - 4.8)

    def stall_torque_nm(self, v: Optional[float] = None) -> float:
        """Stall torque in N*m at supply voltage v (default: supply_v)."""
        return max(0.0, self.stall_torque_kgcm(v)) * KGCM_TO_NM

    def max_speed_rad_s(self, v: Optional[float] = None) -> float:
        """No-load speed in rad/s at supply voltage v (default: supply_v).
        Interpolates the *angular speed* (60 deg / t) linearly in voltage."""
        v = self.supply_v if v is None else v
        w48 = math.radians(60.0) / self.speed_s60_4v8
        w6 = math.radians(60.0) / self.speed_s60_6v
        return max(0.1, w48 + (w6 - w48) * (v - 4.8) / (6.0 - 4.8))

    def damping(self, v: Optional[float] = None) -> float:
        """Joint damping in N*m*s/rad (back-EMF model unless overridden)."""
        if self.damping_nms > 0:
            return self.damping_nms
        return self.stall_torque_nm(v) / self.max_speed_rad_s(v)

    def kp(self, v: Optional[float] = None) -> float:
        """Position gain (N*m/rad) so stall torque is reached at stall_error_deg."""
        return self.stall_torque_nm(v) / math.radians(self.stall_error_deg)


@dataclass
class PowerConfig:
    cells: int = 3
    capacity_mah: float = 2200.0
    internal_resistance_ohm: float = 0.035   # pack + wiring + fuse + switch
    buck_efficiency: float = 0.90
    buck_limit_a: float = 15.0               # SZBK constant-current limit
    logic_v: float = 7.5                     # LM2596 -> Mega VIN
    logic_current_a: float = 0.25            # Mega + NRF24 PA/LNA + IMU + IR
    cutoff_v_per_cell: float = 3.5           # firmware VBAT_LOW = 10.5 V for 3S
    low_batt_s: float = 3.0                  # VBAT_LOW_MS
    present_v: float = 7.0                   # VBAT_PRESENT
    initial_soc: float = 0.95


@dataclass
class StanceConfig:
    reach_mm: float = 60.0
    height_mm: float = 110.0
    sit_reach_mm: float = 130.0
    sit_height_mm: float = 60.0
    height_min_mm: float = 90.0
    height_max_mm: float = 130.0
    pose_time_s: float = 2.0


@dataclass
class GaitConfig:
    type: str = "tripod"          # tripod | ripple | wave
    period_s: float = 1.2
    step_height_mm: float = 35.0
    max_stride_mm: float = 50.0
    cmd_smooth_s: float = 0.30
    wz_max_dps: float = 20.0
    lift_fade_s: float = 0.25

    def duty_factor(self, num_legs: int) -> float:
        """Fraction of the cycle each foot is on the ground."""
        if self.type == "tripod":
            return 0.5
        if self.type == "wave":
            return 1.0 - 1.0 / num_legs
        if self.type == "ripple":
            m = max(1, num_legs // 2)
            return 1.0 - 1.0 / m if m > 1 else 0.5
        raise ValueError(f"unknown gait type {self.type!r}")

    def vmax_mm_s(self, num_legs: int = 6) -> float:
        """Firmware VMAX_MM_S = 2 * MAX_STRIDE / PERIOD for tripod. General form:
        max_stride / (period * duty)."""
        return self.max_stride_mm / (self.period_s * self.duty_factor(num_legs))


@dataclass
class PIDGains:
    kp: float = 1.2
    ki: float = 0.15
    kd: float = 0.05
    i_max: float = 8.0


@dataclass
class LevelingConfig:
    enabled: bool = False
    kp: float = 0.0
    ki: float = 1.5
    kd: float = 0.0
    max_deg: float = 10.0


@dataclass
class IMUConfig:
    comp_alpha: float = 0.98
    gyro_noise_dps: float = 0.05     # white noise std per 50 Hz sample (after DLPF)
    gyro_bias_dps: float = 0.5       # constant bias drawn uniformly in +-this
    accel_noise_g: float = 0.004
    yaw_deadband_dps: float = 0.3
    calib_s: float = 1.5             # 500 samples x 3 ms in imuInit()
    gyro_lsb_per_dps: float = 65.5   # +-500 dps range
    accel_lsb_per_g: float = 16384.0


@dataclass
class IRSensor:
    name: str = "IR_L"
    x_mm: float = 118.0
    y_mm: float = 32.0
    z_mm: float = -8.0
    yaw_deg: float = 18.0            # outward splay
    range_mm: float = 200.0          # detection distance set on the module pot


@dataclass
class IRConfig:
    sensors: List[IRSensor] = field(default_factory=lambda: [
        IRSensor("IR_L", 118.0, 32.0, -8.0, 18.0, 200.0),
        IRSensor("IR_R", 118.0, -32.0, -8.0, -18.0, 200.0),
    ])
    debounce: int = 3
    cone_deg: float = 12.0           # sim: half-angle of the IR beam (side rays)
    cone_rays: int = 3               # sim: rays per sensor (1 = single centre ray)


@dataclass
class AutonomyConfig:
    speed_mm_s: float = 60.0
    turn_angle_deg: float = 60.0
    backup_turn_deg: float = 90.0
    backup_s: float = 1.5
    backup_speed_frac: float = 0.6
    turn_tol_deg: float = 5.0
    settle_s: float = 0.3
    timeout_s: float = 8.0


@dataclass
class ImperfectionConfig:
    """Real-world imperfections that make the robot drift without PID.

    servo_offset_std_deg: residual calibration error per joint (MG995 spline
        tooth = 14.4 deg; after software trim a 1-2 deg residual is typical).
    stride_asymmetry: systematic coxa gain mismatch between the left and right
        PCA9685 sides (US_PER_DEG is measured once and used for all 18 servos,
        but real servos differ by several percent). +a = left strides longer.
    servo_gain_std: random per-servo gain spread on top of that.
    """
    enabled: bool = True
    servo_offset_std_deg: float = 1.5
    stride_asymmetry: float = 0.12
    servo_gain_std: float = 0.02
    seed: int = 7


@dataclass
class SafetyConfig:
    radio_timeout_s: float = 0.5
    link_sit_s: float = 5.0
    stagger_s: float = 0.060
    # Firmware quirk, faithfully reproduced: powerUpServos() blocks for
    # 18 x STAGGER_MS, so the next loop() sees dt ~= 1.08 s and poseBlend jumps.
    replicate_powerup_dt: bool = True


@dataclass
class SimConfig:
    """Simulation-only parameters (no firmware equivalent)."""
    foot_radius_mm: float = 11.0
    foot_friction: float = 1.1
    floor_friction: float = 1.0
    contact_solref: List[float] = field(default_factory=lambda: [0.015, 1.0])
    contact_solimp: List[float] = field(default_factory=lambda: [0.9, 0.95, 0.002])
    settle_s: float = 0.4            # settle time at reset before the IMU calibration
    gyro_average: bool = True        # average the gyro over the control period (DLPF)
    imu_sample_jitter: bool = False


@dataclass
class RobotConfig:
    """Complete description of a legged robot for the twin."""
    name: str = "Hexapod H1 (as built)"
    num_legs: int = 6
    dof_per_leg: int = 3
    layout: str = "measured"                  # measured | ellipse
    leg_mounts: List[LegMount] = field(default_factory=lambda: [
        LegMount("LF", 100.94, 57.112, 45.0),
        LegMount("LM", 0.0, 105.722, 90.0),
        LegMount("LR", -100.94, 57.112, 135.0),
        LegMount("RF", 100.94, -57.112, -45.0),
        LegMount("RM", 0.0, -105.722, -90.0),
        LegMount("RR", -100.94, -57.112, -135.0),
    ])
    body_length_mm: float = 240.0
    body_width_mm: float = 220.0
    corner_splay_deg: float = 45.0
    body_thickness_mm: float = 46.0
    coxa_mm: float = 56.752
    femur_mm: float = 87.632
    tibia_mm: float = 163.691
    total_mass_kg: float = 2.75
    link_mass_g: LinkMass = field(default_factory=LinkMass)
    joint_limits_deg: JointLimits = field(default_factory=JointLimits)
    servo: ServoConfig = field(default_factory=ServoConfig)
    power: PowerConfig = field(default_factory=PowerConfig)
    stance: StanceConfig = field(default_factory=StanceConfig)
    gait: GaitConfig = field(default_factory=GaitConfig)
    pid_heading: PIDGains = field(default_factory=PIDGains)
    leveling: LevelingConfig = field(default_factory=LevelingConfig)
    imu: IMUConfig = field(default_factory=IMUConfig)
    ir: IRConfig = field(default_factory=IRConfig)
    autonomy: AutonomyConfig = field(default_factory=AutonomyConfig)
    imperfection: ImperfectionConfig = field(default_factory=ImperfectionConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    control_hz: float = 50.0
    physics_dt: float = 0.002
    # Mk2 virtual prototype (simulated, observational; empty by default = model bit-identical):
    # sensors: [{"type", "name", "params": {...}, "mount": {x_mm..yaw_deg}, "enabled": true}], see hexapod_twin.sensors
    # hardware: part choices (servo_model, regulator, battery, mcu, radio, apply_sensor_mass), see hexapod_twin.hardware
    sensors: List[dict] = field(default_factory=list)
    hardware: dict = field(default_factory=dict)
    load_warnings: List[str] = field(default_factory=list, repr=False, compare=False)

    # ---------------- derived helpers ----------------
    @property
    def legs_per_side(self) -> int:
        return self.num_legs // 2

    @property
    def leg_mass_kg(self) -> float:
        lm = self.link_mass_g
        return (lm.coxa + lm.femur + lm.tibia) / 1000.0

    @property
    def body_mass_kg(self) -> float:
        """Total minus all legs (the coxa servos sit in the body)."""
        return self.total_mass_kg - self.num_legs * self.leg_mass_kg

    @property
    def num_servos(self) -> int:
        return self.num_legs * self.dof_per_leg

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def substeps(self) -> int:
        return max(1, int(round(self.control_dt / self.physics_dt)))

    def copy(self) -> "RobotConfig":
        return copy.deepcopy(self)

    # ---------------- (de)serialisation ----------------
    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("load_warnings", None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RobotConfig":
        warnings: List[str] = []
        obj = _from_dict(cls, d, warnings, "")
        _sanitize_sensor_fields(obj, warnings)
        obj.load_warnings = warnings
        return obj

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path=None) -> "RobotConfig":
        """Load a JSON config (default: configs/hexapod_default.json)."""
        path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def default(cls) -> "RobotConfig":
        """The real robot, from the JSON file if present, else from code defaults."""
        if DEFAULT_CONFIG_PATH.exists():
            return cls.load(DEFAULT_CONFIG_PATH)
        return cls()

    # ---------------- validation ----------------
    def validate(self) -> List[Issue]:
        """Static sanity checks. Deeper (torque, stability) checks live in
        analysis.static_report()."""
        out: List[Issue] = []
        E = lambda f, m: out.append(Issue("error", f, m))
        W = lambda f, m: out.append(Issue("warning", f, m))
        I = lambda f, m: out.append(Issue("info", f, m))

        if self.num_legs not in (4, 6, 8):
            E("num_legs", f"num_legs must be 4, 6 or 8 (got {self.num_legs})")
        if self.dof_per_leg not in (2, 3):
            E("dof_per_leg", f"dof_per_leg must be 2 or 3 (got {self.dof_per_leg})")
        if self.layout not in ("measured", "ellipse"):
            E("layout", f"layout must be 'measured' or 'ellipse' (got {self.layout!r})")
        if self.layout == "measured":
            if len(self.leg_mounts) != self.num_legs:
                E("leg_mounts", f"{len(self.leg_mounts)} leg mounts given for {self.num_legs} legs")
            else:
                left = [m for m in self.leg_mounts if m.y_mm > 0]
                if len(left) != self.num_legs // 2:
                    W("leg_mounts", "expected half of the legs on the left (y > 0)")
        for nm in ("coxa_mm", "femur_mm", "tibia_mm"):
            v = getattr(self, nm)
            if not (5.0 <= v <= 500.0):
                E(nm, f"{nm} = {v} mm is outside 5..500 mm")
        if self.body_thickness_mm <= 5:
            E("body_thickness_mm", "body thickness must be > 5 mm")
        for j, lim in zip(("coxa", "femur", "tibia"), self.joint_limits_deg.as_list(3)):
            if len(lim) != 2 or lim[0] >= lim[1]:
                E(f"joint_limits_deg.{j}", f"invalid limits {lim}")
            elif not (lim[0] <= 0.0 <= lim[1]):
                W(f"joint_limits_deg.{j}", "the reference pose (0 deg) is outside the limits")
        if self.body_mass_kg <= 0.1:
            E("total_mass_kg", f"body mass would be {self.body_mass_kg:.2f} kg; total mass too low for the legs")
        if self.servo.supply_v < 4.0 or self.servo.supply_v > 8.4:
            W("servo.supply_v", f"supply {self.servo.supply_v} V is outside the usual 4.8-7.4 V servo range")
        if self.servo.supply_v > 7.2 and self.servo.model.upper().startswith("MG99"):
            W("servo.supply_v", "MG995/MG996R are rated up to 7.2 V")
        if self.gait.type not in ("tripod", "ripple", "wave"):
            E("gait.type", f"unknown gait type {self.gait.type!r}")
        if self.gait.period_s <= 0.2:
            E("gait.period_s", "gait period must be > 0.2 s")
        if self.gait.type == "tripod" and self.num_legs % 2:
            E("gait.type", "tripod gait needs an even number of legs")
        st = self.stance
        if not (st.height_min_mm <= st.height_mm <= st.height_max_mm):
            W("stance.height_mm", "stand height is outside the pot2 height range")
        d_stand = math.hypot(st.reach_mm, st.height_mm)
        d_max = self.femur_mm + self.tibia_mm
        d_min = abs(self.tibia_mm - self.femur_mm)
        if self.dof_per_leg == 3 and not (d_min + 1 <= d_stand <= d_max - 1):
            E("stance", f"stand foot distance {d_stand:.1f} mm is outside the leg's reach [{d_min:.0f}, {d_max:.0f}]")
        if self.control_hz <= 0 or self.physics_dt <= 0:
            E("control_hz", "control_hz and physics_dt must be > 0")
        elif abs(self.control_dt / self.physics_dt - round(self.control_dt / self.physics_dt)) > 1e-6:
            W("physics_dt", "control period is not an integer multiple of physics_dt")
        if self.physics_dt > 0.004:
            W("physics_dt", "physics_dt > 4 ms may make contacts unstable")
        if self.pid_heading.kp < 0 or self.pid_heading.ki < 0 or self.pid_heading.kd < 0:
            E("pid_heading", "PID gains must be >= 0")
        if len(self.ir.sensors) < 2:
            W("ir.sensors", "the autonomy logic expects a left and a right IR sensor")
        if not self.imperfection.enabled:
            I("imperfection", "imperfections disabled: the robot will walk unrealistically straight without PID")
        out += _validate_sensor_fields(self)
        for w in self.load_warnings:
            I("json", w)
        return out


# --------------------------------------------------------------------------
# Generic nested dataclass loader
# --------------------------------------------------------------------------
def _from_dict(cls, d: Any, warnings: List[str], prefix: str):
    if not dataclasses.is_dataclass(cls):
        return d
    if not isinstance(d, dict):
        warnings.append(f"{prefix or 'config'}: expected an object, got {type(d).__name__}; using defaults")
        return cls()
    kwargs = {}
    known = {f.name: f for f in fields(cls)}
    hints = _type_hints(cls)
    for k, v in d.items():
        if k not in known:
            warnings.append(f"unknown key '{prefix}{k}' ignored")
            continue
        if k == "load_warnings":
            continue
        tp = hints.get(k)
        kwargs[k] = _convert(tp, v, warnings, f"{prefix}{k}.")
    return cls(**kwargs)


def _type_hints(cls):
    import typing
    try:
        return typing.get_type_hints(cls)
    except Exception:  # pragma: no cover
        return {}


def _convert(tp, v, warnings, prefix):
    import typing
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if dataclasses.is_dataclass(tp):
        return _from_dict(tp, v, warnings, prefix)
    if origin in (list, List) and args and dataclasses.is_dataclass(args[0]):
        return [_from_dict(args[0], x, warnings, prefix) for x in (v or [])]
    if tp is float and isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if tp is int and isinstance(v, float) and v.is_integer():
        return int(v)
    return v


# --------------------------------------------------------------------------
# Mk2 sensor suite / hardware fields (additive; logic lives in hexapod_twin.sensors)
# --------------------------------------------------------------------------
def _sanitize_sensor_fields(obj: "RobotConfig", warnings: List[str]) -> None:
    if not isinstance(obj.sensors, list):
        warnings.append(f"sensors: expected a list, got {type(obj.sensors).__name__}; ignored")
        obj.sensors = []
    keep = []
    for i, s in enumerate(obj.sensors):
        if isinstance(s, dict) and isinstance(s.get("type"), str) and s["type"]:
            keep.append(copy.deepcopy(s))
        else:
            warnings.append(f"sensors[{i}]: expected an object with a 'type'; ignored")
    obj.sensors = keep
    if not isinstance(obj.hardware, dict):
        warnings.append(f"hardware: expected an object, got {type(obj.hardware).__name__}; ignored")
        obj.hardware = {}


def _validate_sensor_fields(cfg: "RobotConfig") -> List[Issue]:
    if not cfg.sensors and not cfg.hardware:
        return []
    try:
        from .sensors.suite import validate_sensor_specs
        return [Issue(*x) for x in validate_sensor_specs(cfg)]
    except Exception as e:  # pragma: no cover - never let the optional suite break validation
        return [Issue("warning", "sensors", f"sensor suite not validated ({type(e).__name__}: {e})")]
