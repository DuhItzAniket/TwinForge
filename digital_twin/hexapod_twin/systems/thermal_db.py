"""Thermal parameter database for the whole-robot thermal network (``thermal.py``).

Every number is a TYPICAL or ESTIMATED value (no thermal datasheets exist for
hobby servos or cheap converter modules). Each entry carries a ``source``
note: a datasheet value, a hand calculation from geometry and materials, or
an explicit assumption with a plausible range. The *comparisons* (enclosure
A vs B, servo X vs Y) are much more robust than the absolute temperatures:
treat those as +-15-20 °C.

Units: R in K/W, C in J/K, temperatures in °C, powers in W.

Hand-calculation basics used below
----------------------------------
* Natural convection + radiation from a small body in still room air:
  h ~ 8-12 W/m²K (convection ~4-6, radiation ~5-6 for dark plastic, emissivity ~0.9).
* Specific heats: copper 0.385, steel 0.46, aluminium 0.90, nylon/ABS/PLA ~1.3-1.5,
  FR4 ~1.1, LiPo cell ~0.9-1.1 J/(g·K).
"""
from __future__ import annotations

from typing import Dict, Optional

# --------------------------------------------------------------------------
# Status levels per component type:
#   (WARM above, HOT above, CRITICAL above, FAILED at or above (None = never latches))
# --------------------------------------------------------------------------
STATUS_LIMITS: Dict[str, dict] = {
    "servo_winding": dict(levels=(70.0, 100.0, 115.0), fail=130.0,
                          source="Enamelled copper of small DC motors is class B/F (130/155 °C) but the brush gear, "
                                 "plastic end-bell and ferrite magnets of hobby-servo motors limit it to ~110-130 °C. "
                                 "FAILED = t_max_winding_c of the actuator profile (130 °C default): burnt winding "
                                 "or melted brush holder, the servo stops (joint limp)."),
    "servo_case": dict(levels=(55.0, 70.0, 85.0), fail=None,
                       source="Servo cases are nylon/ABS; they soften from ~85-95 °C and the potentiometer drifts "
                              "above ~70 °C. Status only, no failure latch."),
    "regulator": dict(levels=(70.0, 90.0, 110.0), fail=120.0,
                      source="Same levels and failure threshold as BuckThermal (hexapod_twin/thermal.py, "
                             "STATUS_LEVELS / T_FAIL_C): 105 °C capacitors next to the heatsinks; no thermal shutdown."),
    "battery": dict(levels=(45.0, 60.0, 70.0), fail=80.0,
                    source="LiPo: discharge rated up to 60 °C (typical datasheets), warn at 60 °C, critical at 70 °C "
                           "(accelerated ageing, swelling); 80 °C = cell damage, stop using the pack."),
    "mcu": dict(levels=(60.0, 75.0, 85.0), fail=105.0,
                source="ATmega2560 and most MCUs: industrial range -40..85 °C. Above ~105 °C brown-outs, "
                       "flash/EEPROM errors and resets are expected (assumption)."),
    "logic_regulator": dict(levels=(85.0, 105.0, 125.0), fail=150.0,
                            source="LM2596: junction rated 125 °C, thermal shutdown ~150 °C (TI datasheet)."),
    "electronics": dict(levels=(60.0, 75.0, 85.0), fail=None,
                        source="nRF24L01+ / MPU-6050: rated -40..85 °C (datasheets). Status only."),
    "wiring": dict(levels=(60.0, 80.0, 100.0), fail=None,
                   source="PVC hook-up wire 80-105 °C, silicone wire 200 °C, XT60 housing (PA) ~120 °C. Status only."),
    "shell_air": dict(levels=(45.0, 55.0, 60.0), fail=None,
                      source="PLA glass transition ~55-60 °C: above it the printed shell creeps and the mounts sag. "
                             "Status only."),
}
STATUS_NAMES = ("OK", "WARM", "HOT", "CRITICAL", "FAILED")

# --------------------------------------------------------------------------
# Servos (hobby servos with a small brushed DC motor; per-profile overrides from actuator_db)
# --------------------------------------------------------------------------
SERVO_THERMAL_DEFAULT = dict(
    r_th_winding_case=10.0,  # K/W motor winding -> servo case (armature -> can -> air gap -> case)
    r_th_case_amb=28.0,      # K/W case -> still air, CONVECTION only (as in actuator_db profiles)
    c_th_winding=5.0,        # J/K armature copper + iron of a 130-size motor
    c_th_case=35.0,          # J/K 55 g servo: gears (steel/brass), case (nylon), PCB
    t_max_winding_c=120.0,
    emissivity=0.9,          # dark nylon / ABS case
    t_rad_ref_c=50.0,        # linearisation temperature of the radiation term
    g_bracket_w_per_k=0.010, # conduction into the aluminium leg brackets (R ~100 K/W through screws + contact)
    dims_mm=(40.7, 19.7, 42.9),
    source=("No thermal datasheet exists for hobby servos. The profile values (actuator_db: R_winding-case, "
            "R_case-amb still-air CONVECTION, C_winding, C_case, t_max) are used as given. The network adds the two "
            "paths the profile leaves out: RADIATION from the case, h_rad = 4·eps·sigma·T_m³ = 6.9 W/m²K at eps 0.9 "
            "and T_m 50 °C over the case area from dims_mm (MG995: 0.0068 m² -> 0.047 W/K), and CONDUCTION into the "
            "aluminium brackets (~0.01 W/K, estimate). MG995 total: 1/28 + 0.047 + 0.010 = 0.093 W/K -> 10.7 K/W "
            "case -> room (plausible range 8-16 K/W)."),
)

SERVO_LOSS_DEFAULT = dict(
    gear_efficiency=0.65,       # metal spur gear train, 4-5 stages (0.55-0.75)
    work_export_frac=0.25,      # of the gear OUTPUT work, the share that leaves the servo
    source=("Electrical input per servo P = V_rail·I. Winding (copper) loss I_m²·R_w with I_m = I - I_idle and "
            "R_w = V_rated / I_stall (the stall current is set by the winding + driver resistance). The idle current "
            "V·I_idle is the servo PCB (case node). The rest is shaft power: the gear loss (1 - eta_gear) heats the case; "
            "of the eta_gear·P_shaft delivered to the leg, walking returns most as negative work that back-drives "
            "the servos again (heat in the servos). Only work_export_frac = 25 % (10-40 %, assumption) leaves the "
            "servo as foot slip, impacts and structure damping."),
)

# Where each joint of a leg sits (index in the leg, 0 = coxa). Coxa servos sit in the body: their body
# straddles the shell, ~50 % of their surface faces the shell air (same assumption as BuckThermal SHELL_SOURCES).
SERVO_PLACEMENT = dict(
    coxa_inside_frac=0.5,
    source="Coxa servos are mounted in the body plate with ~half of the servo inside the shell: 50 % of their heat "
           "is released into the shell air (the same 50 % as BuckThermal SHELL_SOURCES), the outer half sheds the rest "
           "through half the case area. The reverse flow from hot shell air into the coxa servos is not resolved "
           "(it would cool the shell by a few K). Femur and tibia servos are on the legs, in free air.",
)

# --------------------------------------------------------------------------
# Regulators: SZBK uses BuckThermal's numbers exactly (per enclosure); the others scale them.
# --------------------------------------------------------------------------
REGULATOR_THERMAL = {
    "szbk": dict(model="szbk", r_scale=1.0, c_scale=1.0,
                 source="SZBK 20 A buck: BuckThermal (hexapod_twin/thermal.py) R1/C1/f_room per enclosure, identical numbers."),
    "efficiency": dict(model="efficiency", r_scale=1.3, c_scale=0.5,
                       source="Generic module: BuckThermal's hot-spot R1 x r_scale from the catalogue (smaller heatsink "
                              "-> larger R), C1 x 0.5 (smaller module). Estimate."),
}
REGULATOR_THERMAL_BY_ID = {      # fallback when the catalogue entry carries no thermal block
    "szbk_20a": ("szbk", 1.0), "szbk_20a_x2": ("szbk", 1.0), "szbk": ("szbk", 1.0), "szbk 20a": ("szbk", 1.0),
    "xl4016_8a": ("efficiency", 1.25), "hobbywing_ubec_10a": ("efficiency", 1.6), "castle_bec_20a": ("efficiency", 1.3),
}

# --------------------------------------------------------------------------
# Battery, logic, wiring
# --------------------------------------------------------------------------
BATTERY_THERMAL = dict(
    c_j_per_g_k=1.0,          # LiPo pouch cells ~0.9-1.1 J/(g·K)
    g_per_mah_3s=0.082,       # 3S 2200 mAh ~180 g -> 0.082 g per (mAh x 3 cells)
    r_amb_k_per_w=8.0,        # 105 x 34 x 25 mm pack: 0.0145 m² at ~10 W/m²K = 6.9 K/W; strapped to the plate -> 8
    mount="under_body",
    source=("Battery strapped under the body plate, outside the shell (assumption; the BuckThermal shell heat "
            "does not include the battery either). Heat = I_batt²·R_pack (pack + leads resistance from the power "
            "system). Mass from capacity: 3S 2200 mAh ~180 g; C = m·1.0 J/gK. R_amb 8 K/W (6-11)."),
)

LOGIC_DEFAULT = dict(
    mcu_w=1.4,        # Arduino Mega: ATmega2560 + USB-serial chip + 5 V linear regulator (7.5 V VIN -> 5 V)
    radio_w=0.30,     # NRF24L01+PA+LNA + its AMS1117 adapter, average (TX bursts ~115 mA)
    imu_w=0.015,      # MPU-6050 ~3.9 mA at 3.3 V
    logic_reg_eff=0.85,
    source=("Logic load 7.5 V x 0.25 A = 1.9 W (config.power: logic_v x logic_current_a): Mega board ~1.4 W "
            "(incl. its 5 V linear regulator), radio ~0.3 W, IMU ~0.02 W, IR modules (outside, ~0.15 W, not "
            "modelled). LM2596 loss at 85 % efficiency ~0.33 W. Total inside the shell ~2.0 W, matching "
            "BuckThermal's p_logic_w = 2.0 W."),
)

NODE_RC = {
    # name: (C J/K, R to its environment K/W, source)
    "mcu": (15.0, 12.0, "Mega PCB 101x53 mm FR4 + parts ~35 g -> 15 J/K; two faces 0.0107 m² at ~5 W/m²K in "
                        "confined air plus conduction to standoffs -> 12 K/W (8-20) board-average to shell air."),
    "logic_regulator": (5.0, 30.0, "LM2596 module: TO-263 on a 43x21 mm PCB, junction-to-air ~30 K/W (TI app note "
                                   "for ~1 in² copper; 25-40)."),
    "radio": (3.0, 40.0, "NRF24 PA/LNA module + adapter ~6 g; 40 K/W (30-60) to shell air."),
    "imu": (1.0, 80.0, "GY-521 board ~2 g; 80 K/W. Self-heating is negligible; it follows the shell air."),
    "wiring": (12.0, 15.0, "14 AWG main leads (~0.3 m), XT60, power switch, rail bus to the two PCA9685 boards: "
                           "~40 g copper + insulation -> 12 J/K; 15 K/W to shell air."),
}

WIRING_DEFAULT = dict(
    r_main_ohm=0.004,         # battery leads 14 AWG 2x0.15 m (2.5 mOhm) + XT60 pair (~1 mOhm) + switch
    r_rail_ohm=0.004,         # servo-rail bus: buck output leads + PCA9685 V+ terminals (screw terminals, ~4 mOhm)
    distribution_inside_frac=0.5,   # of the power system's servo-rail distribution loss: share inside the shell
    source=("I²R in the main battery leads + XT60 + switch (~4 mΩ, 2-8) at the battery current, and in the servo-rail "
            "bus (~4 mΩ, 2-10) at the rail current. The buck's own terminals/PCB are already in BuckThermal's "
            "8 mΩ shunt+PCB term, so they are not counted twice. With the power system's distribution loss "
            "(bus + terminals + leg cables), 50 % (30-70) is taken as inside the shell; the leg cables shed the rest "
            "to the room."),
)

# --------------------------------------------------------------------------
# Ambient per world (WorldSpec.ambient) + a convection factor for thin atmospheres
# --------------------------------------------------------------------------
AMBIENT_C = {
    "menu": 30.0, "lab": 26.0, "meadow": 30.0, "grassland": 30.0, "forest": 24.0, "alpine": 9.0, "mountain": 9.0,
    "beach": 32.0, "desert": 41.0, "mars": -40.0, "arena": 30.0, "flat": 30.0, "terrain": 30.0,
}
AMBIENT_DEFAULT_C = 30.0
CONVECTION_FACTOR = {"mars": 0.5}
AMBIENT_SOURCE = ("Ambient by world: default 30 °C (lab in Bengaluru, as BuckThermal), indoor lab 26 °C, forest 24 °C, "
                  "alpine 9 °C, beach 32 °C, desert 41 °C (hot afternoon). Mars: -40 °C (a mild equatorial "
                  "afternoon is -20..+20 °C, nights -80 °C); at ~0.6 kPa convection is ~10x weaker, so every "
                  "conductance to the outside is scaled by 0.5 (radiation, ~half of h on Earth, remains). "
                  "Simple factor, documented as such.")


def ambient_for(world: Optional[str], override: Optional[float] = None) -> float:
    if override is not None:
        return float(override)
    if not world:
        return AMBIENT_DEFAULT_C
    return float(AMBIENT_C.get(str(world).lower(), AMBIENT_DEFAULT_C))


def convection_factor(world: Optional[str]) -> float:
    return float(CONVECTION_FACTOR.get(str(world or "").lower(), 1.0))


def regulator_thermal(reg_id: Optional[str], catalog_entry: Optional[dict] = None):
    """(model, r_scale) for a regulator id or catalogue entry ('szbk' -> BuckThermal numbers)."""
    if catalog_entry:
        th = (catalog_entry.get("regulator") or {}).get("thermal") or {}
        if th.get("model"):
            return str(th["model"]), float(th.get("r_scale", 1.0))
    key = str(reg_id or "szbk").strip().lower()
    if key in REGULATOR_THERMAL_BY_ID:
        return REGULATOR_THERMAL_BY_ID[key]
    if "szbk" in key:
        return "szbk", 1.0
    return "efficiency", 1.3


def assumptions_table():
    """[(parameter, value used, source / range)] for reports."""
    s, d = SERVO_THERMAL_DEFAULT, SERVO_LOSS_DEFAULT
    rows = [
        ("Servo winding -> case / case -> air", f"{s['r_th_winding_case']} / {s['r_th_case_amb']} K/W convection "
                                                  f"+ radiation (eps {s['emissivity']}) + brackets", s["source"]),
        ("Servo heat capacities", f"winding {s['c_th_winding']} J/K, case {s['c_th_case']} J/K", "masses x specific heats"),
        ("Servo losses", f"I²·R_w (R_w = V/I_stall) + gear loss (eta {d['gear_efficiency']}) + "
                         f"{100 * (1 - d['work_export_frac']):.0f} % of output work returned", d["source"]),
        ("Coxa servos", f"{100 * SERVO_PLACEMENT['coxa_inside_frac']:.0f} % of their heat goes into the shell air",
         SERVO_PLACEMENT["source"]),
        ("Battery", f"R_amb {BATTERY_THERMAL['r_amb_k_per_w']} K/W, C from mass", BATTERY_THERMAL["source"]),
        ("Logic heat", f"MCU {LOGIC_DEFAULT['mcu_w']} W, radio {LOGIC_DEFAULT['radio_w']} W, LM2596 eta "
                       f"{LOGIC_DEFAULT['logic_reg_eff']}", LOGIC_DEFAULT["source"]),
        ("Wiring / XT60", f"{1000 * WIRING_DEFAULT['r_main_ohm']:.0f} mΩ main + {1000 * WIRING_DEFAULT['r_rail_ohm']:.0f} mΩ rail",
         WIRING_DEFAULT["source"]),
        ("Ambient", "per world", AMBIENT_SOURCE),
    ]
    for k, (c, r, src) in NODE_RC.items():
        rows.append((f"Node {k}", f"C {c} J/K, R {r} K/W", src))
    return rows
