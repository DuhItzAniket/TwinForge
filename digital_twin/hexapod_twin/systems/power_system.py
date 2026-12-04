"""PowerSystem: battery -> regulators -> rails -> loads, with an energy ledger.

Only active when ``cfg.hardware["systems"]`` is on. The default ``power.PowerModel`` keeps running
unchanged (it drives the firmware's battery ADC); this model adds the engineering detail.

Battery (LiPo)
--------------
``V = cells * OCV(SOC) - I * (R_pack(T) + R_wiring)``, solved exactly for the load power
(``I = (E - sqrt(E^2 - 4 R P)) / 2R``, as ``power.PowerModel``). OCV(SOC) is ``power.ocv_per_cell``.

Internal resistance from the C rating (heuristic, documented estimate)::

    R_cell [mOhm] = (8.8 + 440 / C) / capacity_Ah

C ratings on LiPo labels are marketing numbers that grow faster than the real current capability, so
the resistance falls with C but levels off. The two anchors are typical IR-meter readings of fresh
packs: 2200 mAh 25C ~ 12 mOhm/cell and 2200 mAh 80C ~ 6.5 mOhm/cell (real packs 5-8 mOhm/cell).
5000 mAh 30C gives 4.7 mOhm/cell (real 4-6). Give ``r_cell_mohm`` to override.
Temperature: ``R(T) = R_25 * (1 + 0.025 (25 - T))`` below 25 degC (doubles near -15 degC), and
``R_25 * (1 - 0.006 (T - 25))`` above, floored at 0.7 R_25 (typical LiPo behaviour; estimate).
Continuous current = C x Ah, burst = C_burst x Ah (warnings when exceeded).

**Default path:** without a ``battery`` entry in ``cfg.hardware`` the pack keeps the
``PowerConfig.internal_resistance_ohm`` semantics exactly: R_total = 35 mOhm (pack + wiring + fuse +
switch), no temperature dependence; 8 mOhm of it is booked as wiring heat, the rest as pack heat.

Regulators
----------
* ``szbk``: the SZBK 20 A CC/CV non-synchronous buck. Its loss model IS ``thermal.buck_losses``
  (the same equations and parameters as ``BuckThermal`` and the deck's buck-thermal slide),
  re-implemented as a scalar fast path that is tested against it.
* ``efficiency``: other modules (XL4016, UBEC, Castle BEC, LM2596): ``P_loss = P_q + a I + b I^2``
  fitted so that eta = eta_typ at half the continuous rating, half linear / half quadratic loss.
* ``direct``: no regulator (smart servos on the pack): the rail is the battery terminal voltage.
Above the current limit (SZBK: the CC set-point; others: the peak rating) the output current is
clamped and the output voltage collapses (``V = V_set * I_lim / I_demand``, as ``PowerModel``).
Dropout: ``V_out <= V_in - (0.6 V + 0.03 Ohm * I)``.

Rails: one servo rail per regulator unit. With two units ("2x SZBK split per side") the left legs
(PCA9685 0x40) and the right legs (0x41) have their own rail. Servo distribution wiring
(bus wire, screw terminals, servo leads) ``hardware["servo_wiring_mohm"]`` (default 10 mOhm, estimate).
The logic rail (LM2596 7.5 V -> Mega VIN) carries ``PowerConfig.logic_current_a`` plus
``hardware["logic_extra_ma"]``.

Energy ledger: chemical energy drawn = pack heat + wiring heat + regulator losses + distribution loss
+ energy delivered to the servos + logic. It closes to rounding (tested within 1 %).
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..power import ocv_per_cell
from ..thermal import LOSS_PARAMS

# --------------------------------------------------------------------------
# Battery
# --------------------------------------------------------------------------
R_FLOOR_MOHM_AH = 8.8
R_C_MOHM_AH = 440.0


def r_cell_from_c_rating(capacity_mah: float, c_rating: float) -> float:
    """Per-cell internal resistance (mOhm) of a LiPo from its capacity and C rating (heuristic; module doc)."""
    ah = max(0.05, float(capacity_mah) / 1000.0)
    return (R_FLOOR_MOHM_AH + R_C_MOHM_AH / max(1.0, float(c_rating))) / ah


def r_temp_factor(t_c: float) -> float:
    if t_c < 25.0:
        return 1.0 + 0.025 * (25.0 - t_c)
    return max(0.7, 1.0 - 0.006 * (t_c - 25.0))


class Battery:
    def __init__(self, cfg, spec: Optional[dict]):
        pc = cfg.power
        self.default_path = spec is None
        s = dict(spec or {})
        self.name = s.get("name") or f"LiPo {int(s.get('cells', pc.cells))}S {int(s.get('capacity_mah', pc.capacity_mah))} mAh"
        self.cells = int(s.get("cells", pc.cells))
        self.capacity_mah = float(s.get("capacity_mah", pc.capacity_mah))
        self.c_cont = float(s.get("c_rating_cont", s.get("c_rating", 25.0)))
        self.c_burst = float(s.get("c_rating_burst", 2.0 * self.c_cont))
        self.mass_g = float(s.get("mass_g", 185.0 * self.cells / 3 * self.capacity_mah / 2200.0))
        self.chemistry = s.get("chemistry", "LiPo")
        if self.default_path:
            self.r_wiring = min(0.008, pc.internal_resistance_ohm)
            self.r_pack25 = pc.internal_resistance_ohm - self.r_wiring
            self.r_cell_mohm = 1000.0 * self.r_pack25 / self.cells
            self.temp_dependent = False
            self.r_source = "PowerConfig.internal_resistance_ohm (pack + wiring + fuse + switch)"
        else:
            if s.get("r_cell_mohm") is not None:
                self.r_cell_mohm = float(s["r_cell_mohm"])
                self.r_source = "given r_cell_mohm"
            elif s.get("ir_mohm") is not None:          # catalogue: pack total
                self.r_cell_mohm = float(s["ir_mohm"]) / self.cells
                self.r_source = "catalogue ir_mohm (pack)"
            else:
                self.r_cell_mohm = r_cell_from_c_rating(self.capacity_mah, self.c_cont)
                self.r_source = f"C-rating heuristic: (8.8 + 440/{self.c_cont:g}) / {self.capacity_mah / 1000:g} Ah"
            self.r_pack25 = self.cells * self.r_cell_mohm / 1000.0
            self.r_wiring = float(s.get("r_wiring_mohm", 8.0)) / 1000.0   # XT60 x2 + 14 AWG leads + switch + fuse
            self.temp_dependent = bool(s.get("temp_dependent", True))
        self.cutoff_v_cell = float(pc.cutoff_v_per_cell)
        self.initial_soc = float(s.get("initial_soc", pc.initial_soc))
        self.i_cont = self.c_cont * self.capacity_mah / 1000.0
        self.i_burst = self.c_burst * self.capacity_mah / 1000.0
        self.reset()

    def reset(self) -> None:
        self.soc = self.initial_soc
        self.temp_c = 25.0
        self.v = self.ocv()
        self.i = 0.0
        self.p_out = 0.0
        self.pack_heat_w = 0.0
        self.wiring_heat_w = 0.0

    def ocv(self) -> float:
        return self.cells * ocv_per_cell(self.soc)

    def r_pack(self) -> float:
        return self.r_pack25 * (r_temp_factor(self.temp_c) if self.temp_dependent else 1.0)

    def solve(self, p_load: float):
        """(I, V_terminal_after_wiring) for a load power p_load (W)."""
        E = self.ocv()
        R = self.r_pack() + self.r_wiring
        if p_load <= 0:
            return 0.0, E
        disc = E * E - 4.0 * R * p_load
        if R <= 0:
            i = p_load / E
        elif disc <= 0:
            i = E / (2 * R)
        else:
            i = (E - math.sqrt(disc)) / (2.0 * R)
        return i, E - i * R

    def spec_dict(self) -> dict:
        return dict(name=self.name, cells=self.cells, capacity_mah=self.capacity_mah, mass_g=self.mass_g,
                    c_rating_cont=self.c_cont, c_rating_burst=self.c_burst, r_cell_mohm=round(self.r_cell_mohm, 3),
                    inside_shell=True)


# --------------------------------------------------------------------------
# Regulators
# --------------------------------------------------------------------------
REGULATORS: Dict[str, dict] = {
    "szbk_20a": dict(name="SZBK 20A buck", kind="szbk", units=1, vin=[6.0, 40.0], continuous_a=12.0,
                     continuous_a_cooled=18.0, peak_a=20.0, cc_limit_a=None, efficiency_typ=0.92, p_q_w=0.5,
                     thermal=dict(model="szbk", r_scale=1.0), inside_shell=True,
                     aliases=["SZBK", "SZBK 20A", "SZBK20A", "szbk_20a_300w", "300W buck"],
                     source="as built; loss model = thermal.buck_losses (model estimate)"),
    "szbk_20a_x2": dict(name="SZBK 20A buck", kind="szbk", units=2, vin=[6.0, 40.0], continuous_a=12.0,
                        continuous_a_cooled=18.0, peak_a=20.0, cc_limit_a=None, efficiency_typ=0.93, p_q_w=0.5,
                        thermal=dict(model="szbk", r_scale=1.0), inside_shell=True,
                        aliases=["2x SZBK", "dual SZBK", "SZBK x2", "2x SZBK split per side"],
                        source="two SZBK modules, one per PCA9685 side"),
    "xl4016_8a": dict(name="XL4016 8A buck", kind="efficiency", units=1, vin=[4.0, 40.0], continuous_a=5.0,
                      continuous_a_cooled=8.0, peak_a=8.0, efficiency_typ=0.90, p_q_w=0.15,
                      thermal=dict(model="efficiency", r_scale=1.25), inside_shell=True,
                      aliases=["XL4016", "XL4016E1", "8A buck"], source="seller datasheet (typical)"),
    "hobbywing_ubec_10a": dict(name="Hobbywing 10A UBEC", kind="efficiency", units=1, vin=[6.0, 25.2],
                               continuous_a=10.0, continuous_a_cooled=10.0, peak_a=20.0, efficiency_typ=0.92,
                               p_q_w=0.2, thermal=dict(model="efficiency", r_scale=1.6), inside_shell=True,
                               aliases=["Hobbywing UBEC", "UBEC 10A", "HW 10A UBEC", "UBEC"],
                               source="maker rating 10 A cont / 20 A burst (typical)"),
    "castle_bec_20a": dict(name="Castle CC BEC 2.0", kind="efficiency", units=1, vin=[6.0, 25.2],
                           continuous_a=10.0, continuous_a_cooled=15.0, peak_a=20.0, efficiency_typ=0.93, p_q_w=0.2,
                           thermal=dict(model="efficiency", r_scale=1.3), inside_shell=True,
                           aliases=["Castle BEC", "Castle 20A", "CC BEC 2.0"], source="maker 20 A peak (typical)"),
    "lm2596": dict(name="LM2596 logic buck", kind="efficiency", units=1, vin=[4.5, 40.0], continuous_a=2.0,
                   continuous_a_cooled=3.0, peak_a=3.0, efficiency_typ=0.85, p_q_w=0.05,
                   thermal=dict(model="efficiency", r_scale=3.0), inside_shell=True,
                   aliases=["LM2596", "LM2596S"], source="TI LM2596 datasheet, eta ~85 % at 12 -> 7.5 V (typical)"),
    "direct": dict(name="direct from battery", kind="direct", units=1, vin=[0.0, 60.0], continuous_a=1e9,
                   continuous_a_cooled=1e9, peak_a=1e9, efficiency_typ=1.0, p_q_w=0.0,
                   thermal=dict(model="none", r_scale=1.0), inside_shell=False,
                   aliases=["none", "battery", "direct"], source="no regulator"),
}


def _norm(s) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


_REG_ALIAS = {}
for _k, _v in REGULATORS.items():
    for _a in [_k, _v["name"]] + _v["aliases"]:
        _REG_ALIAS.setdefault(_norm(_a), _k)


def regulator_spec(key) -> dict:
    """Built-in regulator by id / alias, else from the hardware catalogue, else a dict as given."""
    if isinstance(key, dict):
        base = key.get("id") or key.get("part")
        spec = copy.deepcopy(regulator_spec(base)) if base else dict(REGULATORS["szbk_20a"])
        spec.update({k: v for k, v in key.items() if k not in ("id", "part")})
        return spec
    k = _norm(key)
    if k in _REG_ALIAS:
        s = copy.deepcopy(REGULATORS[_REG_ALIAS[k]])
        s["id"] = _REG_ALIAS[k]
        return s
    try:
        from ..hardware import catalog
        p = catalog.get(key)
        if p is not None and p.category == "regulator":
            r = p["regulator"]
            th = r.get("thermal") or {}
            return dict(id=p.id, name=p.name, kind="szbk" if th.get("model") == "szbk" else "efficiency",
                        units=int(r.get("units", 1)), vin=list(r.get("vin", [6.0, 40.0])),
                        continuous_a=float(r["continuous_a"]), continuous_a_cooled=float(r["continuous_a_cooled"]),
                        peak_a=float(r["peak_a"]), cc_limit_a=r.get("cc_limit_a"),
                        efficiency_typ=float(r.get("efficiency_typ", 0.9)),
                        p_q_w=float(p.current_ma("idle")) / 1000.0 * 11.1, thermal=dict(th), inside_shell=True,
                        aliases=list(p.get("aliases", [])), source="hardware catalogue (typical / approximate)")
    except Exception:
        pass
    raise KeyError(f"unknown regulator {key!r}; built-ins: {', '.join(REGULATORS)}")


def szbk_loss(i_out: float, v_in: float, v_out: float, p: dict = LOSS_PARAMS):
    """Scalar fast path of ``thermal.buck_losses`` (identical equations; tested against it).
    Returns (p_loss, p_out, i_eff, v_out_eff, efficiency)."""
    i = max(float(i_out), 0.0)
    if v_in <= 0.0 or v_out <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    lim = float(p["cc_limit_a"])
    if lim > 0 and i > lim:
        vout_e = v_out * lim / max(i, 1e-9)
        i_e = lim
    else:
        vout_e, i_e = v_out, i
    vin_e = max(v_in, vout_e + 0.5)
    vf = p["vf0_v"] + p["r_d_ohm"] * i_e
    r_series = p["r_l_ohm"] + p["r_sh_ohm"]
    d = (vout_e + vf + i_e * r_series) / max(vin_e - i_e * p["r_ds_ohm"] + vf, 1e-6)
    d = min(max(d, 0.0), 0.98)
    p_loss = (i_e * i_e * p["r_ds_ohm"] * d
              + 0.5 * vin_e * i_e * p["t_sw_s"] * p["f_sw_hz"] + p["q_g_c"] * p["v_drive_v"] * p["f_sw_hz"]
              + vf * i_e * (1.0 - d) + i_e * i_e * r_series + p["p_core_w"] + p["p_q_w"])
    p_out = vout_e * i_e
    eff = p_out / (p_out + p_loss) if p_out > 0 else 0.0
    return p_loss, p_out, i_e, vout_e, eff


class Regulator:
    """One regulator unit feeding one rail."""

    def __init__(self, spec: dict, v_set: float, rail: str, joints: np.ndarray, cc_default: float, unit: int = 0):
        self.spec = spec
        self.id = spec.get("id", "")
        self.kind = spec["kind"]
        units = int(spec.get("units", 1))
        self.name = spec["name"] + (f" #{unit + 1} ({'left' if unit == 0 else 'right'})" if units > 1 else "")
        self.rail = rail
        self.joints = np.asarray(joints, bool)
        self.v_set = float(v_set)
        self.continuous_a = float(spec.get("continuous_a", 1e9))
        self.continuous_a_cooled = float(spec.get("continuous_a_cooled", self.continuous_a))
        self.peak_a = float(spec.get("peak_a", 1e9))
        cc = spec.get("cc_limit_a")
        self.limit_a = float(cc if cc is not None else (cc_default if self.kind == "szbk" else self.peak_a))
        self.params = {**LOSS_PARAMS, "cc_limit_a": self.limit_a}
        eta = float(spec.get("efficiency_typ", 0.9))
        self.p_q = float(spec.get("p_q_w", 0.2))
        i_ref = max(0.05, 0.5 * self.continuous_a)
        p_ref = self.v_set * i_ref * (1.0 / max(eta, 0.3) - 1.0)
        rest = max(0.0, p_ref - self.p_q)
        self.k1 = 0.5 * rest / i_ref
        self.k2 = 0.5 * rest / (i_ref * i_ref)
        self.failed = False
        self.reset()

    def reset(self) -> None:
        self.v_in = self.v_out = self.i_out = self.i_in = self.p_out = self.p_in = self.loss_w = 0.0
        self.i_demand = 0.0
        self.eff = 0.0
        self.limited = False

    def operate(self, i_demand: float, v_in: float) -> None:
        """Operating point for a demanded output current at input voltage v_in."""
        self.i_demand = float(i_demand)
        self.v_in = float(v_in)
        if self.failed or v_in <= 0:
            self.v_out = self.i_out = self.p_out = self.loss_w = self.eff = 0.0
            self.limited = False
            return
        if self.kind == "direct":
            self.v_out, self.i_out, self.loss_w, self.limited = v_in, self.i_demand, 0.0, False
            self.p_out = self.v_out * self.i_out
            self.eff = 1.0 if self.p_out > 0 else 0.0
            return
        v_set = min(self.v_set, max(0.0, v_in - (0.6 + 0.03 * i_demand)))      # dropout
        if self.kind == "szbk":
            loss, p_out, i_e, v_e, eff = szbk_loss(i_demand, v_in, v_set, self.params)
        else:
            if i_demand > self.limit_a:
                i_e, v_e = self.limit_a, v_set * self.limit_a / max(i_demand, 1e-9)
            else:
                i_e, v_e = i_demand, v_set
            p_out = v_e * i_e
            loss = self.p_q + self.k1 * i_e + self.k2 * i_e * i_e
            eff = p_out / (p_out + loss) if p_out > 0 else 0.0
        self.loss_w, self.p_out, self.i_out, self.v_out, self.eff = loss, p_out, i_e, v_e, eff
        self.limited = i_demand > self.limit_a

    @property
    def p_in_w(self) -> float:
        return self.p_out + self.loss_w

    def spec_dict(self) -> dict:
        s = self.spec
        return dict(name=self.name, id=self.id, kind=self.kind, rail=self.rail, units=int(s.get("units", 1)),
                    inside_shell=bool(s.get("inside_shell", True)), thermal=dict(s.get("thermal") or {}),
                    cc_limit_a=self.limit_a if self.kind == "szbk" else None, continuous_a=self.continuous_a,
                    continuous_a_cooled=self.continuous_a_cooled, peak_a=self.peak_a, v_set=self.v_set)


# --------------------------------------------------------------------------
class PowerSystem:
    """Battery + servo regulator(s) + logic regulator + rails (see the module doc)."""

    def __init__(self, cfg, hw: dict, legs: Sequence, profile=None):
        self.cfg = cfg
        self.hw = hw
        n = cfg.num_legs * cfg.dof_per_leg
        self.n = n
        bat = hw.get("battery")
        bspec = None
        if isinstance(bat, dict):
            bspec = dict(bat)
            if bat.get("part"):
                bspec = {**_battery_from_catalog(bat["part"]), **{k: v for k, v in bat.items() if k != "part"}}
        elif isinstance(bat, str) and bat:
            bspec = _battery_from_catalog(bat)
        self.battery = Battery(cfg, bspec)
        smart = profile is not None and getattr(profile, "type", "") == "smart servo"
        reg_key = hw.get("regulator") or ("direct" if smart else "szbk_20a")
        rspec = regulator_spec(reg_key)
        units = max(1, int(rspec.get("units", 1)))
        v_set = float(cfg.servo.supply_v)
        side = np.array([L.side for L in legs for _ in range(cfg.dof_per_leg)])
        self.regulators: List[Regulator] = []
        if units == 1:
            self.regulators.append(Regulator(rspec, v_set, "servo", np.ones(n, bool), cfg.power.buck_limit_a))
        else:
            for u, sd in enumerate(("L", "R")[:units]):
                self.regulators.append(Regulator(rspec, v_set, f"servo {sd} (PCA9685 0x{0x40 + u:02X})",
                                                 side == sd, cfg.power.buck_limit_a, unit=u))
        lspec = regulator_spec(hw.get("logic_regulator") or "lm2596")
        self.logic_reg = Regulator(lspec, float(cfg.power.logic_v), "logic", np.zeros(n, bool), 3.0)
        self.logic_a = float(cfg.power.logic_current_a) + float(hw.get("logic_extra_ma", 0.0)) / 1000.0
        self.r_dist = float(hw.get("servo_wiring_mohm", 10.0)) / 1000.0
        self.joint_reg = np.zeros(n, int)
        for k, r in enumerate(self.regulators):
            self.joint_reg[r.joints] = k
        self.reset()

    def reset(self) -> None:
        self.battery.reset()
        for r in self.regulators:
            r.reset()
            r.failed = False
        self.logic_reg.reset()
        self.joint_voltage = np.full(self.n, float(self.cfg.servo.supply_v))
        self.joint_current_scale = np.ones(self.n)     # delivered / demanded current (< 1 in current limit)
        self.rail_i = [0.0] * len(self.regulators)
        self.rail_v = [float(self.cfg.servo.supply_v)] * len(self.regulators)
        self.dist_w = [0.0] * len(self.regulators)
        self.energy_j = {k: 0.0 for k in ("chemical", "pack_heat", "wiring_heat", "regulator_loss", "logic_reg_loss",
                                          "distribution_loss", "servo_delivered", "logic_delivered")}
        self.last: Dict[str, float] = dict(i_batt=0.0, pack_heat_w=0.0, wiring_heat_w=0.0,
                                           distribution_heat_w=0.0, logic_load_w=0.0)
        self._events: List[tuple] = []
        self._flags: Dict[str, float] = {}
        self._clock = 0.0
        self.peak_i_batt = 0.0

    def rail_joints(self, k: int) -> np.ndarray:
        return self.regulators[k].joints.copy()

    def set_regulator_failed(self, k: int, failed: bool = True) -> None:
        self.regulators[k].failed = bool(failed)

    def _flag(self, key: str, on: bool, level: str, msg: str) -> None:
        """Event on a rising condition; re-armed after the condition has been clear for 5 s."""
        last_on = self._flags.get(key)
        if on:
            if last_on is None:
                self._events.append((level, msg))
            self._flags[key] = self._clock
        elif last_on is not None and self._clock - last_on > 5.0:
            del self._flags[key]

    def pop_events(self) -> List[tuple]:
        ev, self._events = self._events, []
        return ev

    # ------------------------------------------------------------------
    def step(self, servo_currents, dt: float, battery_temp_c: Optional[float] = None, fan_on: bool = False) -> dict:
        b = self.battery
        self._clock += float(dt)
        if battery_temp_c is not None:
            b.temp_c = float(battery_temp_c)
        I = np.asarray(servo_currents, float)
        if I.size != self.n:
            I = np.zeros(self.n)
        v_in = b.v if b.v > 0 else b.ocv()
        p_in = 0.0
        for k, r in enumerate(self.regulators):
            i_d = float(I[r.joints].sum())
            r.operate(i_d, v_in)
            # distribution wiring between the regulator and the servos
            i_rail = r.i_out
            self.dist_w[k] = i_rail * i_rail * self.r_dist
            self.rail_i[k], self.rail_v[k] = i_rail, r.v_out
            v_servo = max(0.0, r.v_out - i_rail * self.r_dist)
            self.joint_voltage[r.joints] = v_servo
            self.joint_current_scale[r.joints] = (r.i_out / r.i_demand) if r.i_demand > 1e-12 else 1.0
            p_in += r.p_in_w
            cont = r.continuous_a_cooled if fan_on else r.continuous_a
            self._flag(f"cont{k}", r.i_out > cont, "WARN",
                       f"{r.name}: {r.i_out:.1f} A above its {cont:g} A continuous rating")
            self._flag(f"cc{k}", r.limited, "WARN",
                       f"{r.name} in current limit ({r.i_demand:.1f} A demanded, {r.limit_a:g} A max): {r.rail} rail sags "
                       f"to {r.v_out:.2f} V")
        lr = self.logic_reg
        lr.operate(self.logic_a, v_in)
        p_in += lr.p_in_w
        i_b, v_b = b.solve(p_in)
        b.i, b.v, b.p_out = i_b, v_b, v_b * i_b
        rp = b.r_pack()
        b.pack_heat_w = i_b * i_b * rp
        b.wiring_heat_w = i_b * i_b * b.r_wiring
        e = b.ocv() * i_b
        cap_as = b.capacity_mah / 1000.0 * 3600.0
        b.soc = max(0.0, b.soc - i_b * dt / cap_as)
        self.peak_i_batt = max(self.peak_i_batt, i_b)
        dist = float(sum(self.dist_w))
        servo_w = float(sum(r.p_out for r in self.regulators)) - dist
        reg_loss = float(sum(r.loss_w for r in self.regulators))
        E = self.energy_j
        E["chemical"] += e * dt
        E["pack_heat"] += b.pack_heat_w * dt
        E["wiring_heat"] += b.wiring_heat_w * dt
        E["regulator_loss"] += reg_loss * dt
        E["logic_reg_loss"] += lr.loss_w * dt
        E["distribution_loss"] += dist * dt
        E["servo_delivered"] += servo_w * dt
        E["logic_delivered"] += lr.p_out * dt
        self.last = dict(i_batt=i_b, v_batt=v_b, pack_heat_w=b.pack_heat_w, wiring_heat_w=b.wiring_heat_w,
                         distribution_heat_w=dist, logic_load_w=lr.p_out, servo_load_w=servo_w, regulator_loss_w=reg_loss,
                         chemical_w=e)
        vc = v_b / b.cells
        self._flag("icont", i_b > b.i_cont, "WARN",
                   f"Battery {i_b:.0f} A above its continuous rating {b.i_cont:.0f} A ({b.c_cont:g}C)")
        self._flag("iburst", i_b > b.i_burst, "CRITICAL", f"Battery {i_b:.0f} A above its burst rating {b.i_burst:.0f} A")
        self._flag("lowv", vc < b.cutoff_v_cell, "WARN",
                   f"Battery {v_b:.2f} V ({vc:.2f} V/cell) below the {b.cutoff_v_cell:.2f} V/cell cutoff")
        self._flag("critv", vc < 3.3, "CRITICAL", f"Battery {vc:.2f} V/cell: deep discharge, land now")
        return self.last

    # ------------------------------------------------------------------
    def energy_balance(self) -> dict:
        """Ledger in Wh and the relative closing error (0 = perfect)."""
        E = self.energy_j
        out = sum(E[k] for k in ("pack_heat", "wiring_heat", "regulator_loss", "logic_reg_loss", "distribution_loss",
                                 "servo_delivered", "logic_delivered"))
        err = abs(E["chemical"] - out) / max(E["chemical"], 1e-12)
        d = {k: v / 3600.0 for k, v in E.items()}
        d["rel_error"] = err
        return d

    def tree(self) -> dict:
        b = self.battery
        regs = []
        for k, r in enumerate(self.regulators):
            regs.append(dict(name=r.name, kind=r.kind, rail=r.rail, vin=round(r.v_in, 3), vout=round(r.v_out, 3),
                             iout=round(r.i_out, 3), i_demand=round(r.i_demand, 3),
                             iin=round(r.p_in_w / r.v_in, 3) if r.v_in > 0 else 0.0,
                             pout_w=round(r.p_out, 3), eff=round(r.eff, 4), loss_w=round(r.loss_w, 3),
                             limited=bool(r.limited), failed=bool(r.failed), limit_a=r.limit_a,
                             continuous_a=r.continuous_a, temp_c=None))
        rails = [dict(name=r.rail, v=round(self.rail_v[k], 3),
                      v_servo=round(max(0.0, self.rail_v[k] - self.rail_i[k] * self.r_dist), 3),
                      i=round(self.rail_i[k], 3), p=round(self.rail_v[k] * self.rail_i[k], 3),
                      joints=[int(j) for j in np.nonzero(r.joints)[0]]) for k, r in enumerate(self.regulators)]
        lr = self.logic_reg
        rails.append(dict(name="logic", v=round(lr.v_out, 3), v_servo=None, i=round(lr.i_out, 3),
                          p=round(lr.p_out, 3), joints=[]))
        L = self.last
        return {
            "battery": dict(name=b.name, v=round(b.v, 3), i=round(b.i, 3), p=round(b.p_out, 3), soc=round(b.soc, 5),
                            temp_c=round(b.temp_c, 2), ocv=round(b.ocv(), 3),
                            r_mohm=round(1000 * (b.r_pack() + b.r_wiring), 2), r_source=b.r_source,
                            i_cont_a=round(b.i_cont, 1), i_burst_a=round(b.i_burst, 1),
                            c_rate=round(b.i / max(b.capacity_mah / 1000.0, 1e-9), 2),
                            peak_i=round(self.peak_i_batt, 2)),
            "regulators": regs,
            "logic_regulator": dict(name=lr.name, vin=round(lr.v_in, 3), vout=round(lr.v_out, 3), iout=round(lr.i_out, 3),
                                    eff=round(lr.eff, 4), loss_w=round(lr.loss_w, 3)),
            "rails": rails,
            "loads": dict(servos_w=round(L.get("servo_load_w", 0.0), 3), logic_w=round(L.get("logic_load_w", 0.0), 3)),
            "losses": dict(battery_w=round(L.get("pack_heat_w", 0.0), 3), wiring_w=round(L.get("wiring_heat_w", 0.0), 3),
                           regulators_w=round(L.get("regulator_loss_w", 0.0), 3), logic_reg_w=round(lr.loss_w, 3),
                           distribution_w=round(L.get("distribution_heat_w", 0.0), 3)),
            "energy_wh": {k: round(v, 6) for k, v in self.energy_balance().items()},
        }


def _battery_from_catalog(key) -> dict:
    try:
        from ..hardware import catalog
        p = catalog.get(key)
        if p is not None and p.category == "battery":
            b = p["battery"]
            return dict(name=p.name, cells=int(b["cells"]), capacity_mah=float(b["capacity_mah"]),
                        c_rating=float(b["c_rating"]), ir_mohm=b.get("ir_mohm"), mass_g=p.mass_g)
    except Exception:
        pass
    m = __import__("re").match(r"\s*(\d)\s*s\D*(\d{3,5})\D*(\d+)?\s*c?", str(key).lower())
    if m:
        return dict(cells=int(m.group(1)), capacity_mah=float(m.group(2)),
                    c_rating=float(m.group(3) or 25.0))
    raise KeyError(f"unknown battery {key!r}")
