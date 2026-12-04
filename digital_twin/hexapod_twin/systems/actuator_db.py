"""Actuator datasheet database: ``ActuatorProfile`` + built-in table + ``apply_profile``.

Every number is a TYPICAL published value (maker datasheet or the usual retailer
datasheet copy) or a documented ESTIMATE. Each profile carries ``sources`` and
``notes`` that say which is which. Nothing here is a measurement of the built robot's
parts, except where it says "twin value" (the numbers the twin was calibrated with).

    from hexapod_twin.systems.actuator_db import get_profile, apply_profile, list_profiles
    p = get_profile("DS3218")
    p.stall_torque_nm(6.0), p.no_load_speed_rad_s(6.0), p.stall_current_a(6.0)
    cfg2 = apply_profile(cfg, "DS3218", supply_v=6.0)     # RobotConfig copy with servo fields set

Conventions
-----------
* Torque / speed tables are ``[[volts, value], ...]``. Values between and beyond the
  points follow the straight line through the first and last point (this is what
  ``ServoConfig`` does with its 4.8 V / 6.0 V anchors, so ``apply_profile`` is exact
  at the chosen supply voltage).
* Stall current scales with voltage (Ohm's law across the winding + driver):
  ``I_stall(V) = I_stall_rated * V / v_stall_ref``.
* Winding resistance ~ ``0.85 * v_stall_ref / I_stall_rated``: about 15 % of the stall
  voltage drops in the H-bridge, wiring and brushes (estimate).
* ``kt_nm_per_a`` is the OUTPUT-shaft torque constant (gear ratio and gear efficiency
  included): stall torque / (stall current - idle current) at the reference voltage.
* Latency: ``pwm_frame_ms`` is the command frame the servo samples (analog hobby servo:
  one 50 Hz PWM frame = 20 ms; digital hobby servo: accepts up to ~300 Hz = 3.3 ms;
  smart servo: the bus command is applied at the next internal control cycle, ~1 ms).
  ``electronics_latency_ms`` is the pulse measurement + driver / MCU processing delay.
  The robot's own PWM generator (PCA9685 at 50 Hz as built) can make the effective frame
  longer: see ``ActuatorModel`` (``hardware["pwm_hz"]``).
* Thermal: two nodes per actuator, winding (copper + armature iron) and case (housing,
  gears, electronics), ``r_th_winding_case`` and ``r_th_case_amb`` (natural convection in
  still air only) in K/W, heat capacities in J/K (estimates from mass and materials).
"""
from __future__ import annotations

import copy
import dataclasses
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ..config import KGCM_TO_NM, RobotConfig

ACTUATOR_TYPES = ("analog hobby servo", "digital hobby servo", "smart servo", "BLDC gearmotor")
PROFILE_LABEL = "TYPICAL datasheet values / documented estimates (not measured on the robot's parts)"


@dataclass
class ActuatorProfile:
    id: str
    name: str
    type: str = "analog hobby servo"
    v_min: float = 4.8
    v_max: float = 7.2
    v_rated: float = 6.0
    stall_torque_kgcm: List[List[float]] = field(default_factory=lambda: [[4.8, 9.4], [6.0, 11.0]])
    speed_s60: List[List[float]] = field(default_factory=lambda: [[4.8, 0.17], [6.0, 0.13]])
    stall_current_a_ref: float = 2.5          # at v_stall_ref
    v_stall_ref: float = 6.0
    idle_current_a: float = 0.12              # powered, holding with no load
    deadband_us: float = 5.0                  # PWM servos: dead band width (total), us
    deadband_deg: float = 0.0                 # bus servos: dead band (deg); 0 = derive from deadband_us
    pwm_frame_ms: float = 20.0
    electronics_latency_ms: float = 3.0
    mech_time_constant_ms: float = 18.0       # motor + gear train (info; MuJoCo armature/damping simulate it)
    backlash_deg: float = 1.5                 # info only (not simulated)
    winding_resistance_ohm: float = 2.0
    gear_efficiency: float = 0.65
    gear: str = "metal"
    feedback: bool = False
    mass_g: float = 55.0
    dims_mm: List[float] = field(default_factory=lambda: [40.7, 19.7, 42.9])
    interface: str = "PWM 50 Hz"
    # thermal (two nodes: winding, case)
    r_th_winding_case: float = 10.0           # K/W
    r_th_case_amb: float = 21.0               # K/W, natural convection only (radiation / brackets: thermal network)
    c_th_winding: float = 5.0                 # J/K
    c_th_case: float = 35.0                   # J/K
    t_max_winding_c: float = 120.0            # insulation / magnet limit -> burnout
    t_shutdown_c: Optional[float] = None      # smart servos: firmware overheat shutdown (internal sensor)
    catalog_id: str = ""
    aliases: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    notes: str = ""

    # ------------------------------------------------------------------
    @staticmethod
    def _line(points: Sequence[Sequence[float]], v: float) -> float:
        pts = sorted((float(a), float(b)) for a, b in points)
        for a, b in pts:                     # exact at a table point (MG995 must reproduce cfg exactly)
            if a == v:
                return b
        if len(pts) == 1:
            return pts[0][1]
        (v0, x0), (v1, x1) = pts[0], pts[-1]
        return x0 + (x1 - x0) * (v - v0) / (v1 - v0)

    def stall_torque_kgcm_at(self, v: float) -> float:
        return max(0.0, self._line(self.stall_torque_kgcm, v))

    def stall_torque_nm(self, v: Optional[float] = None) -> float:
        """Output stall torque (N*m) at supply voltage v (default v_rated)."""
        return self.stall_torque_kgcm_at(self.v_rated if v is None else v) * KGCM_TO_NM

    def no_load_speed_rad_s(self, v: Optional[float] = None) -> float:
        """No-load output speed (rad/s); the angular speed is linear in voltage."""
        v = self.v_rated if v is None else v
        w = [[a, math.radians(60.0) / b] for a, b in self.speed_s60]
        return max(0.1, self._line(w, v))

    def speed_s60_at(self, v: float) -> float:
        for a, b in self.speed_s60:
            if float(a) == v:
                return float(b)
        return math.radians(60.0) / self.no_load_speed_rad_s(v)

    def stall_current_a(self, v: Optional[float] = None) -> float:
        v = self.v_rated if v is None else v
        return self.stall_current_a_ref * max(0.0, v) / self.v_stall_ref

    @property
    def kt_nm_per_a(self) -> float:
        """Output-shaft torque constant at the stall reference voltage."""
        return self.stall_torque_nm(self.v_stall_ref) / max(1e-6, self.stall_current_a_ref - self.idle_current_a)

    def deadband_rad(self, us_per_deg: float = 10.5) -> float:
        """Half-width of the dead band, rad."""
        if self.deadband_deg > 0:
            return math.radians(0.5 * self.deadband_deg)
        return math.radians(0.5 * self.deadband_us / max(1e-6, us_per_deg))

    def thermal_params(self) -> Dict[str, float]:
        return dict(r_th_winding_case=self.r_th_winding_case, r_th_case_amb=self.r_th_case_amb,
                    c_th_winding=self.c_th_winding, c_th_case=self.c_th_case,
                    t_max_winding_c=self.t_max_winding_c, t_shutdown_c=self.t_shutdown_c)

    def summary(self, v: Optional[float] = None) -> dict:
        """JSON-able key specs at supply voltage v."""
        v = self.v_rated if v is None else float(v)
        return dict(id=self.id, name=self.name, type=self.type, supply_v=v, v_range=[self.v_min, self.v_max],
                    stall_torque_nm=round(self.stall_torque_nm(v), 4),
                    stall_torque_kgcm=round(self.stall_torque_kgcm_at(v), 3),
                    no_load_speed_rad_s=round(self.no_load_speed_rad_s(v), 3),
                    speed_s60=round(self.speed_s60_at(v), 4),
                    stall_current_a=round(self.stall_current_a(v), 3), idle_current_a=self.idle_current_a,
                    pwm_frame_ms=self.pwm_frame_ms, electronics_latency_ms=self.electronics_latency_ms,
                    deadband_us=self.deadband_us, deadband_deg=self.deadband_deg, backlash_deg=self.backlash_deg,
                    mass_g=self.mass_g, dims_mm=list(self.dims_mm), feedback=self.feedback,
                    t_max_winding_c=self.t_max_winding_c, label=PROFILE_LABEL)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------
# Built-in table (typical datasheet values)
# --------------------------------------------------------------------------
_SRC_TOWERPRO = "TowerPro MG995 / MG996R datasheet (towerpro.com.tw product page and the common retailer PDF copy)"
_SRC_DS = "DSSERVO DS3218MG / DS3225MG datasheet (dsservo.com product page / Amazon listing copy)"
_SRC_AX = "ROBOTIS e-Manual, AX-12A specifications (emanual.robotis.com/docs/en/dxl/ax/ax-12a/)"
_SRC_XL = "ROBOTIS e-Manual, XL430-W250-T specifications (emanual.robotis.com/docs/en/dxl/x/xl430-w250/)"
_SRC_THERMAL = ("thermal: lumped estimate from mass and materials (130-size DC motor, ~5 J/K copper + armature "
                "iron; housing ~35 J/K); case-to-air = natural convection only, h ~7 W/(m^2 K) over the case "
                "area (MG995: 68 cm^2 -> 21 K/W); radiation and bracket conduction are added by the thermal "
                "network; +-40 %")

BUILTIN: Dict[str, ActuatorProfile] = {}


def _add(p: ActuatorProfile) -> None:
    BUILTIN[p.id] = p


_add(ActuatorProfile(
    id="mg995", name="TowerPro MG995 (as built)", type="analog hobby servo",
    v_min=4.8, v_max=7.2, v_rated=6.0,
    stall_torque_kgcm=[[4.8, 9.4], [6.0, 11.0]], speed_s60=[[4.8, 0.17], [6.0, 0.13]],
    stall_current_a_ref=2.5, v_stall_ref=6.0, idle_current_a=0.12,
    deadband_us=5.0, pwm_frame_ms=20.0, electronics_latency_ms=3.0, mech_time_constant_ms=18.0,
    backlash_deg=1.5, winding_resistance_ohm=2.0, gear_efficiency=0.65, gear="metal", mass_g=55.0,
    dims_mm=[40.7, 19.7, 42.9], interface="PWM 50 Hz (analog)",
    r_th_winding_case=10.0, r_th_case_amb=21.0, c_th_winding=5.0, c_th_case=35.0, t_max_winding_c=120.0,
    catalog_id="mg995", aliases=["MG995", "TowerPro MG995", "MG-995"],
    sources=[_SRC_TOWERPRO + ": 9.4 / 11 kg*cm at 4.8 / 6.0 V, 0.17 / 0.13 s/60deg, 55 g, 40.7x19.7x42.9 mm",
             "stall 2.5 A at 6 V and idle 0.12 A: twin values (config.ServoConfig, typical user measurements "
             "2.2-3.0 A)", "dead band 5 us: datasheet (MG995 copies list 4-5 us)",
             "electronics latency 3 ms: pulse width (~1.5 ms) + analog one-shot comparator and H-bridge (estimate)",
             _SRC_THERMAL],
    notes="As built: 18 of them on a 6.0 V SZBK rail. Analog: the drive is refreshed once per 20 ms PWM frame."))

_add(ActuatorProfile(
    id="mg996r", name="TowerPro MG996R", type="digital hobby servo",
    v_min=4.8, v_max=7.2, v_rated=6.0,
    stall_torque_kgcm=[[4.8, 9.4], [6.0, 11.0]], speed_s60=[[4.8, 0.17], [6.0, 0.14]],
    stall_current_a_ref=2.5, v_stall_ref=6.0, idle_current_a=0.10,
    deadband_us=5.0, pwm_frame_ms=20.0, electronics_latency_ms=2.0, mech_time_constant_ms=18.0,
    backlash_deg=1.2, winding_resistance_ohm=2.0, gear_efficiency=0.65, gear="metal", mass_g=55.0,
    dims_mm=[40.7, 19.7, 42.9], interface="PWM 50 Hz",
    r_th_winding_case=10.0, r_th_case_amb=21.0, c_th_winding=5.0, c_th_case=35.0, t_max_winding_c=120.0,
    catalog_id="mg996r", aliases=["MG996R", "MG996", "TowerPro MG996R"],
    sources=[_SRC_TOWERPRO + ": 9.4 / 11 kg*cm, 0.17 / 0.14 s/60deg, stall 2.5 A at 6 V, 5 us dead band, 55 g",
             "idle 0.10 A: retailer datasheet 'running current (no load) 170 mA', holding idle ~0.1 A (estimate)",
             "TowerPro markets it as digital but it is specified for 50 Hz input; frame 20 ms",
             _SRC_THERMAL],
    notes="Drop-in for the MG995 (same footprint and torque class), slightly slower at 6 V."))

_add(ActuatorProfile(
    id="ds3218", name="DSSERVO DS3218MG (20 kg)", type="digital hobby servo",
    v_min=4.8, v_max=6.8, v_rated=6.0,
    stall_torque_kgcm=[[5.0, 19.0], [6.8, 21.5]], speed_s60=[[5.0, 0.16], [6.8, 0.14]],
    stall_current_a_ref=2.5, v_stall_ref=6.8, idle_current_a=0.08,
    deadband_us=3.0, pwm_frame_ms=3.3, electronics_latency_ms=1.5, mech_time_constant_ms=15.0,
    backlash_deg=0.8, winding_resistance_ohm=0.85 * 6.8 / 2.5, gear_efficiency=0.70, gear="metal (copper/aluminium)",
    mass_g=60.0, dims_mm=[40.0, 20.0, 40.5], interface="PWM 50-330 Hz (digital)",
    r_th_winding_case=9.0, r_th_case_amb=18.0, c_th_winding=6.0, c_th_case=40.0, t_max_winding_c=120.0,
    catalog_id="ds3218", aliases=["DS3218", "DS3218MG", "DSSERVO DS3218"],
    sources=[_SRC_DS + ": 19 / 21.5 kg*cm at 5 / 6.8 V, 0.16 / 0.14 s/60deg, 3 us dead band, 60 g, "
             "40x20x40.5 mm, 500-2500 us, up to 330 Hz",
             "stall current: not published by the maker; ~2.5 A at 6.8 V is a typical user measurement (approximate)",
             "aluminium middle case: lower case-to-air resistance than the MG995 (estimate)", _SRC_THERMAL],
    notes="Same footprint as the MG995 with ~1.9x the stall torque. Digital: can be driven at up to ~330 Hz."))

_add(ActuatorProfile(
    id="ds3225", name="DSSERVO DS3225MG (25 kg)", type="digital hobby servo",
    v_min=4.8, v_max=6.8, v_rated=6.0,
    stall_torque_kgcm=[[5.0, 21.0], [6.8, 25.0]], speed_s60=[[5.0, 0.15], [6.8, 0.13]],
    stall_current_a_ref=3.0, v_stall_ref=6.8, idle_current_a=0.08,
    deadband_us=3.0, pwm_frame_ms=3.3, electronics_latency_ms=1.5, mech_time_constant_ms=15.0,
    backlash_deg=0.8, winding_resistance_ohm=0.85 * 6.8 / 3.0, gear_efficiency=0.70, gear="metal (copper/aluminium)",
    mass_g=60.0, dims_mm=[40.0, 20.0, 40.5], interface="PWM 50-330 Hz (digital)",
    r_th_winding_case=9.0, r_th_case_amb=18.0, c_th_winding=6.0, c_th_case=40.0, t_max_winding_c=120.0,
    catalog_id="ds3225", aliases=["DS3225", "DS3225MG", "DSSERVO DS3225"],
    sources=[_SRC_DS + ": 21 / 25 kg*cm at 5 / 6.8 V, 0.15 / 0.13 s/60deg, 3 us dead band, 60 g",
             "stall current ~3 A at 6.8 V: typical user measurement (not on the datasheet; approximate)",
             _SRC_THERMAL],
    notes="Highest-torque option in the MG995 footprint; 18 of them at stall would need a ~50 A rail."))

_add(ActuatorProfile(
    id="ax12a", name="ROBOTIS Dynamixel AX-12A", type="smart servo",
    v_min=9.0, v_max=12.0, v_rated=11.1,
    stall_torque_kgcm=[[9.0, 12.2], [12.0, 15.3]], speed_s60=[[9.0, 0.22], [12.0, 0.169]],
    stall_current_a_ref=1.5, v_stall_ref=12.0, idle_current_a=0.05,
    deadband_us=0.0, deadband_deg=0.58, pwm_frame_ms=1.0, electronics_latency_ms=1.0, mech_time_constant_ms=20.0,
    backlash_deg=0.5, winding_resistance_ohm=0.85 * 12.0 / 1.5, gear_efficiency=0.60, gear="engineering plastic",
    feedback=True, mass_g=54.6, dims_mm=[32.0, 50.0, 40.0], interface="TTL half-duplex, Dynamixel 1.0, 1 Mbps",
    r_th_winding_case=12.0, r_th_case_amb=15.0, c_th_winding=4.0, c_th_case=32.0, t_max_winding_c=120.0,
    t_shutdown_c=70.0, catalog_id="ax12a", aliases=["AX-12A", "AX12A", "AX-12", "Dynamixel AX-12A"],
    sources=[_SRC_AX + ": stall 1.5 N*m at 12 V / 1.5 A, 59 rpm no-load at 12 V (0.169 s/60deg), 9-12 V "
             "(11.1 V recommended), 54.6 g, 32x50x40 mm, 0.29 deg resolution, 254:1",
             "9 V point: 1.2 N*m and 45 rpm scaled from the 12 V point (approximate)",
             "dead band 0.58 deg: default compliance margin 1 unit each side (0.29 deg)",
             "latency 1 ms: return-delay + packet at 1 Mbps + internal loop (estimate); overheat shutdown 70 degC "
             "(internal temperature limit, default)", _SRC_THERMAL],
    notes="Smart bus servo with position/load/voltage/temperature feedback; runs directly from a 3S pack."))

_add(ActuatorProfile(
    id="xl430_w250", name="ROBOTIS Dynamixel XL430-W250-T", type="smart servo",
    v_min=6.5, v_max=12.0, v_rated=11.1,
    stall_torque_kgcm=[[11.1, 14.28], [12.0, 15.3]], speed_s60=[[11.1, 0.175], [12.0, 0.164]],
    stall_current_a_ref=1.3, v_stall_ref=11.1, idle_current_a=0.052,
    deadband_us=0.0, deadband_deg=0.18, pwm_frame_ms=1.0, electronics_latency_ms=0.8, mech_time_constant_ms=16.0,
    backlash_deg=0.25, winding_resistance_ohm=0.85 * 11.1 / 1.3, gear_efficiency=0.62, gear="engineering plastic",
    feedback=True, mass_g=57.2, dims_mm=[28.5, 46.5, 34.0], interface="TTL half-duplex, Dynamixel 2.0, up to 4.5 Mbps",
    r_th_winding_case=11.0, r_th_case_amb=19.0, c_th_winding=4.5, c_th_case=34.0, t_max_winding_c=120.0,
    t_shutdown_c=72.0, catalog_id="xl430_w250",
    aliases=["XL430", "XL430-W250", "XL430-W250-T", "Dynamixel XL430"],
    sources=[_SRC_XL + ": stall 1.4 N*m at 11.1 V / 1.3 A and 1.5 N*m at 12 V / 1.4 A, 57 / 61 rpm no-load, "
             "6.5-12 V, 57.2 g, 28.5x46.5x34 mm, 12-bit magnetic encoder (0.088 deg), 258.5:1, idle 52 mA",
             "dead band 0.18 deg: about 2 encoder counts with the default PID (estimate)",
             "overheat shutdown 72 degC (temperature limit, default)", _SRC_THERMAL],
    notes="Smart bus servo with encoder, current, voltage and temperature feedback. Needs a half-duplex adapter."))

BUILTIN_IDS = tuple(BUILTIN)


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


_ALIAS: Dict[str, str] = {}
for _p in BUILTIN.values():
    for _a in [_p.id, _p.name] + _p.aliases:
        _ALIAS.setdefault(_norm(_a), _p.id)


def _generic_for_type(t: str) -> dict:
    """Latency / thermal defaults for a catalogue part that has no built-in profile."""
    if t == "smart servo":
        return dict(pwm_frame_ms=1.0, electronics_latency_ms=1.0, deadband_us=0.0, deadband_deg=0.3, feedback=True,
                    t_shutdown_c=70.0)
    if t == "digital hobby servo":
        return dict(pwm_frame_ms=3.3, electronics_latency_ms=1.5, deadband_us=3.0)
    return dict(pwm_frame_ms=20.0, electronics_latency_ms=3.0, deadband_us=5.0)


def _from_catalog(key) -> Optional[ActuatorProfile]:
    try:
        from ..hardware import catalog
        part = catalog.get(key)
    except Exception:
        return None
    if part is None or part.category != "servo":
        return None
    s = part["servo"]
    ctrl = str(s.get("control", ""))
    t = "smart servo" if s.get("feedback") and "PWM" not in ctrl else (
        "digital hobby servo" if "330" in ctrl or "digital" in part.notes.lower() else "analog hobby servo")
    tq = [list(map(float, x)) for x in s["stall_torque_kgcm"]]
    sup = part.supply or {}
    kw = dict(id=part.id, name=part.name, type=t, v_min=float(sup.get("min", 4.8)), v_max=float(sup.get("max", 7.2)),
              v_rated=float(sup.get("nom", 6.0)), stall_torque_kgcm=tq,
              speed_s60=[list(map(float, x)) for x in s["speed_s60"]],
              stall_current_a_ref=float(s["stall_current_a"]), v_stall_ref=float(max(a for a, _ in tq)),
              idle_current_a=float(s.get("idle_current_a", 0.1)), mass_g=part.mass_g,
              dims_mm=list(s.get("dims_mm", [40.0, 20.0, 40.0])), gear=str(s.get("gear", "")),
              catalog_id=part.id, aliases=list(part.get("aliases", [])),
              sources=["hardware catalogue (typical / approximate): " + part.notes,
                       "latency / thermal: generic values for a " + t + " (estimate)"],
              notes=part.notes)
    kw.update(_generic_for_type(t))
    if s.get("deadband_us") is not None and t != "smart servo":
        kw["deadband_us"] = float(s["deadband_us"])
    kw["winding_resistance_ohm"] = 0.85 * kw["v_stall_ref"] / max(0.1, kw["stall_current_a_ref"])
    return ActuatorProfile(**kw)


def custom_profile(**kw) -> ActuatorProfile:
    """A user-defined actuator ("custom"): any ActuatorProfile field; the rest are MG995-like defaults.

    Convenience keys: ``stall_torque_nm`` (+ ``v``), ``speed_s60`` as a float, ``stall_current_a``."""
    kw = dict(kw)
    v = float(kw.pop("v", kw.get("v_rated", 6.0)))
    if "stall_torque_nm" in kw:
        kw["stall_torque_kgcm"] = [[v, float(kw.pop("stall_torque_nm")) / KGCM_TO_NM]]
    if isinstance(kw.get("speed_s60"), (int, float)):
        kw["speed_s60"] = [[v, float(kw["speed_s60"])]]
    if "stall_current_a" in kw:
        kw["stall_current_a_ref"] = float(kw.pop("stall_current_a"))
        kw.setdefault("v_stall_ref", v)
    kw.setdefault("v_rated", v)
    kw.setdefault("id", "custom")
    kw.setdefault("name", "Custom actuator (user numbers)")
    kw.setdefault("sources", ["user-entered numbers"])
    known = {f.name for f in dataclasses.fields(ActuatorProfile)}
    prof = ActuatorProfile(**{k: v_ for k, v_ in kw.items() if k in known})
    if "winding_resistance_ohm" not in kw:
        prof.winding_resistance_ohm = 0.85 * prof.v_stall_ref / max(0.1, prof.stall_current_a_ref)
    return prof


def get_profile(key) -> ActuatorProfile:
    """Profile by id / alias (built-in first, then the hardware catalogue), a dict (custom), or a profile."""
    if isinstance(key, ActuatorProfile):
        return key
    if isinstance(key, dict):
        base = key.get("base") or key.get("id")
        if base and _norm(base) in _ALIAS and len(key) > 1:
            p = copy.deepcopy(BUILTIN[_ALIAS[_norm(base)]])
            known = {f.name for f in dataclasses.fields(ActuatorProfile)}
            for k, v in key.items():
                if k in known and k != "id":
                    setattr(p, k, v)
            return p
        if base and len(key) == 1:
            return get_profile(base)
        return custom_profile(**key)
    k = _norm(key)
    if k in _ALIAS:
        return copy.deepcopy(BUILTIN[_ALIAS[k]])
    if k == "custom":
        return custom_profile()
    p = _from_catalog(key)
    if p is not None:
        return p
    raise KeyError(f"unknown actuator {key!r}; built-ins: {', '.join(BUILTIN_IDS)}")


def list_profiles() -> List[ActuatorProfile]:
    return [copy.deepcopy(p) for p in BUILTIN.values()]


def natural_supply_v(profile: ActuatorProfile, battery_v: float = 11.1) -> float:
    """Hobby servos: 6.0 V buck rail (inside the rating). Smart servos: straight from the pack."""
    if profile.type == "smart servo":
        return float(min(max(battery_v, profile.v_min), profile.v_max))
    return float(min(max(6.0, profile.v_min), profile.v_max))


def apply_profile(cfg: RobotConfig, profile_id, supply_v: Optional[float] = None,
                  adjust_mass: bool = True) -> RobotConfig:
    """RobotConfig copy with the servo fields (torque / speed / current / mass / dims) of an actuator.

    The ServoConfig 4.8 V / 6.0 V anchors are placed on the datasheet line, so torque and
    speed are exact at ``supply_v`` (default: the profile's natural supply). Simulation-only
    tuning (stall error, armature, friction) is kept. With ``adjust_mass`` the link masses and
    the total mass change by the servo mass difference (one servo per coxa/femur link, the
    coxa servos in the body). The MG995 at 6.0 V reproduces the default config exactly.
    """
    p = get_profile(profile_id)
    out = cfg.copy()
    sc = out.servo
    v = float(natural_supply_v(p) if supply_v is None else supply_v)
    sc.model = (p.aliases[0] if p.aliases else p.id)
    sc.supply_v = v
    sc.stall_torque_kgcm_4v8 = p.stall_torque_kgcm_at(4.8)
    sc.stall_torque_kgcm_6v = p.stall_torque_kgcm_at(6.0)
    sc.speed_s60_4v8 = p.speed_s60_at(4.8)
    sc.speed_s60_6v = p.speed_s60_at(6.0)
    sc.stall_current_a = float(p.stall_current_a(v))
    sc.idle_current_a = float(p.idle_current_a)
    old_mass = float(cfg.servo.mass_g)
    sc.mass_g = float(p.mass_g)
    sc.dims_mm = [float(x) for x in p.dims_mm]
    if adjust_mass and abs(sc.mass_g - old_mass) > 1e-9:
        dm = sc.mass_g - old_mass
        out.link_mass_g.coxa += dm
        if out.dof_per_leg >= 3:
            out.link_mass_g.femur += dm
        out.total_mass_kg += out.num_servos * dm / 1000.0
    return out


def configure_actuator(cfg: RobotConfig) -> RobotConfig:
    """HexapodSim hook: apply ``hardware["actuator"]`` when the systems layer is on (else cfg unchanged).

    Supply voltage: ``hardware["actuator_supply_v"]`` if given; else ``cfg.servo.supply_v`` when it lies in
    the actuator's range; else the actuator's natural supply (6.0 V buck rail / the 3S pack for smart servos)."""
    hw = getattr(cfg, "hardware", None) or {}
    if not (isinstance(hw, dict) and hw.get("systems") and hw.get("actuator")):
        return cfg
    p = get_profile(hw["actuator"])
    v = hw.get("actuator_supply_v")
    if v is None:
        v = cfg.servo.supply_v if p.v_min <= cfg.servo.supply_v <= p.v_max else natural_supply_v(p)
    return apply_profile(cfg, p, float(v))
