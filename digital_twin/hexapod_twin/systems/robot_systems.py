"""RobotSystems: the facade over actuators, power system and thermal network.

``HexapodSim.reset`` creates it as ``sim.systems`` when ``cfg.hardware["systems"]`` is
truthy (else ``sim.systems is None`` and nothing below runs: the default robot stays
bit-identical). ``HexapodSim.step`` calls ``sim.systems.step(dt)`` once per control tick,
after the physics and the telemetry.

Public contract (HUD / app / results use only this)::

    sim.systems.actuators            ActuatorModel  (per-joint extras, latency line, coupling)
    sim.systems.power                PowerSystem    (battery + regulators + rails, energy ledger)
    sim.systems.thermal              ThermalNetwork (thermal-network agent) or the built-in fallback
    sim.systems.step(dt)             cheap (<= 0.4 ms per tick with everything on)
    sim.systems.snapshot() -> dict   JSON-able: {"t", "couple_physics", "time_scale_thermal", "ambient_c",
                                     "actuator": profile summary, "joints": [...], "actuator_totals": {...},
                                     "power": power tree, "thermal": [nodes], "events": [...], "perf_ms"}
    sim.systems.events               list[(t, level, msg)], level in INFO | WARN | CRITICAL | FAILED
    sim.systems.time_scale_thermal   float, accelerated thermal time (1.0 = real time)
    sim.systems.couple               bool, cfg.hardware["couple_physics"]

ThermalNetwork plug-in contract (``hexapod_twin/systems/thermal.py``, owned by thermal-network)
--------------------------------------------------------------------------------------------
``ThermalNetwork(spec: dict)``; the facade builds ``spec`` with :meth:`RobotSystems.thermal_spec`::

    spec = {
      "cfg": RobotConfig, "hardware": dict, "ambient_c": float, "enclosure": "enclosed"|"vented"|"fan",
      "world_id": str, "scenario": str,
      "actuator": ActuatorProfile (thermal_params(): r_th_winding_case, r_th_case_amb, c_th_winding,
                                   c_th_case, t_max_winding_c, t_shutdown_c),
      "joint_names": ["LF-coxa", ...] (n), "joint_kind": ["coxa"|"femur"|"tibia", ...] (n),
      "joint_inside_shell": bool ndarray (n)   # coxa servos sit in the body shell
      "regulators": [ {name, id, kind ("szbk"|"efficiency"|"direct"), rail, units, inside_shell,
                       thermal: {model, r_scale}, cc_limit_a, continuous_a, continuous_a_cooled} ],
      "logic_regulator": {name, id, ...},
      "battery": {name, cells, capacity_mah, mass_g, inside_shell},
    }

The facade calls, every tick (``dt_s`` is already multiplied by ``time_scale_thermal``)::

    thermal.step(inputs: dict, dt_s: float) -> None
    inputs = {
      "t_s": float, "ambient_c": float,
      "servo_winding_w": ndarray(n),    # copper loss (I - I_idle)^2 * R_w(T)
      "servo_case_w":    ndarray(n),    # electronics + gear friction + absorbed mechanical work
      "servo_current_a": ndarray(n),
      "regulator_loss_w": [float]*len(spec["regulators"]),
      "regulator_iout_a": [float]*..., "regulator_pout_w": [float]*...,
      "logic_reg_loss_w": float,
      "battery_heat_w": float, "battery_current_a": float,
      "wiring_heat_w": float,           # main leads + XT60 + switch/fuse (battery side)
      "distribution_heat_w": float,     # servo-rail distribution wiring / terminals
      "logic_heat_w": float,            # MCU + radio + IMU + IR (+ sensors) electrical power = heat
      "fan_on": bool,
    }

and reads back::

    thermal.servo_winding_c() -> ndarray(n)        # used for torque derating
    thermal.servo_case_c()    -> ndarray(n)
    thermal.regulator_temps() -> list[float]       # same order as spec["regulators"]
    thermal.battery_c()       -> float
    thermal.servo_failed()    -> ndarray(bool, n)  # latched FAILED (burnt winding)
    thermal.regulator_failed() -> list[bool]       # latched FAILED
    thermal.battery_status()  -> str               # OK | WARM | HOT | CRITICAL | FAILED
    thermal.snapshot()        -> list[{name, group, temp_c, limit_c, status, heat_w}]
    thermal.pop_events()      -> list[(level, msg)]   # the facade timestamps them
    thermal.reset()

If ``thermal.py`` is missing or raises while being built, the facade uses
:class:`FallbackThermal` (same interface, simpler network) and records an INFO event.

Consequences (only with ``couple_physics``): rail voltage sag and winding temperature
derate the torque limit and the slew speed; a FAILED winding makes that joint limp
(``sim.set_servo_enabled(i, False)``); a FAILED servo regulator cuts its rail
(single regulator: ``sim.set_servo_power(False)``; split rails: the joints of that side);
a CRITICAL LiPo raises an event recommending to sit down. Without coupling the same
conditions only produce events ("would ...").
"""
from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Optional

import numpy as np

from ..power import BuckThermal
from . import couple_enabled
from .actuator_db import ActuatorProfile, get_profile
from .actuators import ActuatorModel
from .power_system import PowerSystem

LEVELS = ("INFO", "WARN", "CRITICAL", "FAILED")
MAX_EVENTS = 500

# ambient temperature per world / scenario when the world does not provide one (degC; documented choices)
AMBIENT_BY_WORLD = {"lab": 26.0, "arena": 26.0, "flat": 30.0, "terrain": 30.0, "grassland": 30.0, "forest": 24.0,
                    "mountain": 9.0, "beach": 32.0, "desert": 41.0,
                    # Mars analogue: -20 degC, the upper end of a mild equatorial afternoon (the standalone
                    # ThermalNetwork default in thermal_db is the colder -40 degC). Real Mars air (~0.6 kPa)
                    # convects ~10x worse; the thermal network scales the outside conductances by 0.5
                    # (thermal_db.CONVECTION_FACTOR, radiation remains)
                    "mars": -20.0}


def resolve_ambient(sim, hw: dict) -> float:
    if hw.get("ambient_c") is not None:
        return float(hw["ambient_c"])
    w = getattr(sim, "world", None)
    for attr in ("ambient_c", "air_temp_c", "temp_c"):
        v = getattr(w, attr, None) if w is not None else None
        if isinstance(v, (int, float)):
            return float(v)
    wid = getattr(getattr(sim, "info", None), "world_id", "") or getattr(sim, "scenario", "")
    if wid in AMBIENT_BY_WORLD:
        return AMBIENT_BY_WORLD[wid]
    try:
        from ..sensors.geo import sim_environment
        t = sim_environment(sim).get("temp_c")
        if isinstance(t, (int, float)):
            return float(t)
    except Exception:
        pass
    return 30.0


def joint_names(sim) -> List[str]:
    info = sim.info
    kinds = ("coxa", "femur", "tibia")[: sim.cfg.dof_per_leg]
    names = list(getattr(info, "leg_names", None) or [L.name for L in sim.legs])
    return [f"{ln}-{k}" for ln in names for k in kinds]


# ==========================================================================
# Fallback thermal network (used only when systems/thermal.py is absent)
# ==========================================================================
class FallbackThermal:
    """Minimal thermal network with the ThermalNetwork interface (model estimate).

    Servos: two nodes each (winding, case) to the local air; coxa servos see the shell air.
    Regulators: one ``power.BuckThermal`` per unit (2-node hot-spot + shell air), with the
    deck's shell-heat convention. Battery: one node (LiPo ~1.0 J/(g K), 8 K/W in the shell).
    """

    LABEL = "fallback thermal model (systems/thermal.py not installed); MODEL ESTIMATE"

    def __init__(self, spec: dict):
        self.spec = spec
        self.ambient_c = float(spec["ambient_c"])
        self.names = list(spec["joint_names"])
        self.n = len(self.names)
        self.inside = np.asarray(spec.get("joint_inside_shell", np.zeros(self.n, bool)), bool)
        tp = spec["actuator"].thermal_params()
        self.t_max = float(tp["t_max_winding_c"])
        r1, r2 = float(tp["r_th_winding_case"]), float(tp["r_th_case_amb"])
        c1, c2 = float(tp["c_th_winding"]), float(tp["c_th_case"])
        G = np.array([[1 / r1, -1 / r1], [-1 / r1, 1 / r1 + 1 / r2]])
        self._Ginv = np.linalg.inv(G)
        A = -np.diag([1 / c1, 1 / c2]) @ G
        w, V = np.linalg.eig(A)
        self._w, self._V, self._Vi = w.real, V.real, np.linalg.inv(V.real)
        self._E: Dict[float, np.ndarray] = {}
        enc = spec.get("enclosure", "enclosed")
        self.regs = []
        for r in spec["regulators"]:
            if r.get("kind") == "direct":
                self.regs.append(None)
                continue
            th = r.get("thermal") or {}
            self.regs.append(BuckThermal(enc, ambient_c=self.ambient_c, r_scale=float(th.get("r_scale", 1.0)),
                                         cc_limit_a=r.get("cc_limit_a")))
        b = spec.get("battery", {})
        self.c_batt = max(20.0, float(b.get("mass_g", 185.0)) * 1.0)
        self.r_batt = 8.0
        self.reset()

    def reset(self) -> None:
        self.x = np.zeros((2, self.n))            # rises above local air: [winding; case]
        self.tb = 0.0                             # battery rise
        self._failed = np.zeros(self.n, bool)
        self._reg_failed = [False] * len(self.regs)
        self._status: Dict[str, str] = {}
        self._events: List[tuple] = []
        self._heat_w = np.zeros(self.n)
        self._batt_w = 0.0
        for bt in self.regs:
            if bt is not None:
                bt.reset()

    def _expm(self, dt: float) -> np.ndarray:
        k = round(dt, 9)
        E = self._E.get(k)
        if E is None:
            E = self._V @ np.diag(np.exp(self._w * dt)) @ self._Vi
            if len(self._E) > 32:
                self._E.clear()
            self._E[k] = E
        return E

    def _shell_c(self) -> float:
        for bt in self.regs:
            if bt is not None:
                return bt.shell_c
        return self.ambient_c

    def step(self, inp: dict, dt: float) -> None:
        if dt <= 0:
            return
        self.ambient_c = float(inp.get("ambient_c", self.ambient_c))
        pw = np.asarray(inp["servo_winding_w"], float)
        pc = np.asarray(inp["servo_case_w"], float)
        self._heat_w = pw + pc
        P = np.vstack([pw, pc])
        xs = self._Ginv @ P
        self.x = xs + self._expm(dt) @ (self.x - xs)
        # regulators: deck convention (shell heat = logic 2 W + 9.5 % of the rail power)
        for k, bt in enumerate(self.regs):
            if bt is None:
                continue
            bt.ambient_c = self.ambient_c
            loss = 0.0 if self._reg_failed[k] else float(inp["regulator_loss_w"][k])
            pout = float(inp.get("regulator_pout_w", [0.0] * len(self.regs))[k])
            p_other = (bt.src["p_logic_w"] + bt.src["servo_heat_frac"] * pout) / max(1, sum(r is not None for r in self.regs))
            bt.step_power(loss, p_other, dt)
            if bt.failed:
                self._reg_failed[k] = True
        # battery: one node in the shell air
        self._batt_w = float(inp.get("battery_heat_w", 0.0))
        tb_ss = self._batt_w * self.r_batt + (self._shell_c() - self.ambient_c)
        self.tb = tb_ss + math.exp(-dt / (self.r_batt * self.c_batt)) * (self.tb - tb_ss)
        self._failed |= self.servo_winding_c() >= self.t_max
        self._update_status()

    # ---- read-back -------------------------------------------------------
    def _local_air(self) -> np.ndarray:
        return np.where(self.inside, self._shell_c(), self.ambient_c)

    def servo_winding_c(self) -> np.ndarray:
        return self._local_air() + self.x[0]

    def servo_case_c(self) -> np.ndarray:
        return self._local_air() + self.x[1]

    def regulator_temps(self) -> List[float]:
        return [self.ambient_c if bt is None else bt.temp_c for bt in self.regs]

    def battery_c(self) -> float:
        return self.ambient_c + self.tb

    def servo_failed(self) -> np.ndarray:
        return self._failed.copy()

    def regulator_failed(self) -> List[bool]:
        return list(self._reg_failed)

    def battery_status(self) -> str:
        t = self.battery_c()
        return "CRITICAL" if t >= 70 else "HOT" if t >= 60 else "WARM" if t >= 45 else "OK"

    def _servo_status(self, t: float, failed: bool) -> str:
        if failed:
            return "FAILED"
        m = self.t_max
        return "CRITICAL" if t >= m - 8 else "HOT" if t >= m - 20 else "WARM" if t >= m - 50 else "OK"

    def _update_status(self) -> None:
        order = {"OK": 0, "WARM": 1, "HOT": 2, "CRITICAL": 3, "FAILED": 4}
        lvl = {"WARM": "INFO", "HOT": "WARN", "CRITICAL": "CRITICAL", "FAILED": "FAILED"}
        tw = self.servo_winding_c()
        items = [(f"Servo {nm} winding", tw[i], self._servo_status(tw[i], self._failed[i]))
                 for i, nm in enumerate(self.names)]
        for k, bt in enumerate(self.regs):
            if bt is not None:
                items.append((f"Regulator {self.spec['regulators'][k]['name']}", bt.temp_c, bt.status))
        items.append(("LiPo battery", self.battery_c(), self.battery_status()))
        for name, t, st in items:
            old = self._status.get(name, "OK")
            if order[st] > order[old]:
                self._events.append((lvl[st], f"{name} {t:.0f} °C: {st}"))
            self._status[name] = st if order[st] >= order[old] else (st if st == "OK" and t < 40 else old)

    def snapshot(self) -> List[dict]:
        out = []
        tw, tc = self.servo_winding_c(), self.servo_case_c()
        for i, nm in enumerate(self.names):
            out.append(dict(name=f"{nm} winding", group="servo", temp_c=round(float(tw[i]), 2), limit_c=self.t_max,
                            status=self._servo_status(tw[i], self._failed[i]), heat_w=round(float(self._heat_w[i]), 3)))
        for k, bt in enumerate(self.regs):
            if bt is not None:
                out.append(dict(name=self.spec["regulators"][k]["name"], group="regulator",
                                temp_c=round(bt.temp_c, 2), limit_c=bt.t_fail_c, status=bt.status,
                                heat_w=round(bt.p_loss_w, 3)))
                out.append(dict(name="shell air", group="air", temp_c=round(bt.shell_c, 2), limit_c=None,
                                status="OK", heat_w=0.0))
        out.append(dict(name="LiPo battery", group="battery", temp_c=round(self.battery_c(), 2), limit_c=70.0,
                        status=self.battery_status(), heat_w=round(self._batt_w, 3)))
        return out

    def pop_events(self) -> List[tuple]:
        ev, self._events = self._events, []
        return ev


def make_thermal(spec: dict):
    """ThermalNetwork from systems/thermal.py if present, else the fallback. Returns (network, note)."""
    try:
        from .thermal import ThermalNetwork  # type: ignore
    except ImportError:
        return FallbackThermal(spec), "thermal network not installed: using the fallback thermal model"
    try:
        return ThermalNetwork(spec), ""
    except Exception as e:  # never let an optional model kill the simulation
        return FallbackThermal(spec), f"thermal network failed to build ({type(e).__name__}: {e}); using the fallback"


# ==========================================================================
class RobotSystems:
    """Actuators + power system + thermal network of one simulated robot (see module doc)."""

    def __init__(self, sim):
        self.sim = sim
        cfg = sim.cfg
        self.cfg = cfg
        self.hw = dict(getattr(cfg, "hardware", None) or {})
        if self.hw.get("logic_extra_ma") is None and getattr(sim, "sensors", None) is not None:
            try:    # Mk2 sensor suite: its 5 V current, fed from the logic rail through a 5 V switching stage
                    # (power conserving: I_logic = I_5V * 5 V / V_logic; estimate, documented in systems/README.md)
                self.hw["logic_extra_ma"] = (float(sim.sensors.total_current_ma()) * 5.0
                                             / max(1.0, float(cfg.power.logic_v)))
            except Exception:
                pass
        self.couple = couple_enabled(cfg)
        self.time_scale_thermal = float(self.hw.get("time_scale_thermal", 1.0) or 1.0)
        self.events: List[tuple] = []
        self.ambient_c = resolve_ambient(sim, self.hw)
        act = self.hw.get("actuator") or cfg.servo.model or "MG995"
        try:
            self.profile: ActuatorProfile = get_profile(act)
        except KeyError:
            self.profile = get_profile("MG995")
            self._event("WARN", f"unknown actuator {act!r}: using the MG995 profile")
        self.joint_names = joint_names(sim)
        self.n = len(self.joint_names)
        self.actuators = ActuatorModel(sim, self.profile, self.hw, self.joint_names)
        self.power = PowerSystem(cfg, self.hw, sim.legs, self.profile)
        self.thermal, note = make_thermal(self.thermal_spec())
        if note:
            self._event("INFO", note)
        self.perf_ms = 0.0
        self._perf_acc, self._perf_n = 0.0, 0
        self._reg_cut = [False] * len(self.power.regulators)
        self._servo_cut = np.zeros(self.n, bool)
        self._batt_warned = False
        self.t = float(sim.t)
        self.last_inputs: Optional[dict] = None

    def __deepcopy__(self, memo):
        # HexapodSim.snapshot() deep-copies its __dict__: copy the systems state, but keep the
        # references to the live simulator and its MuJoCo model.
        memo[id(self.sim)] = self.sim
        memo[id(self.sim.model)] = self.sim.model
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            setattr(new, k, copy.deepcopy(v, memo))
        if self.couple:
            new.actuators.write_forcerange()       # the model is shared: sync it to the copied state
        return new

    # ------------------------------------------------------------------
    def thermal_spec(self) -> dict:
        sim = self.sim
        kinds = [nm.split("-")[-1] for nm in self.joint_names]
        regs = [r.spec_dict() for r in self.power.regulators]
        return {
            "cfg": self.cfg, "hardware": self.hw, "ambient_c": self.ambient_c,
            "enclosure": self.hw.get("enclosure", "enclosed"),
            "world_id": getattr(sim.info, "world_id", "") or "", "scenario": sim.scenario,
            "actuator": self.profile, "joint_names": list(self.joint_names), "joint_kind": kinds,
            "joint_inside_shell": np.array([k == "coxa" for k in kinds], bool),
            "regulators": regs, "logic_regulator": self.power.logic_reg.spec_dict(),
            "battery": self.power.battery.spec_dict(),
        }

    def _event(self, level: str, msg: str) -> None:
        self.events.append((round(float(getattr(self.sim, "t", 0.0)), 3), level, msg))
        if len(self.events) > MAX_EVENTS:
            del self.events[: len(self.events) - MAX_EVENTS]

    def reset(self) -> None:
        self.actuators.reset()
        self.power.reset()
        self.thermal.reset()
        self.events.clear()
        self._reg_cut = [False] * len(self.power.regulators)
        self._servo_cut[:] = False
        self._batt_warned = False

    # ------------------------------------------------------------------
    def step(self, dt: float) -> None:
        t0 = time.perf_counter()
        sim = self.sim
        self.t = float(sim.t)
        tel = sim.last_tel
        # 1) power tree at this tick's servo currents
        temps_w = self.thermal.servo_winding_c()
        ps = self.power.step(tel.servo_currents, dt, battery_temp_c=self.thermal.battery_c(),
                             fan_on=self.hw.get("enclosure") == "fan")
        # 2) actuator extras (heat split, per-joint outputs) at the actual servo voltages
        heat = self.actuators.update(tel, dt, self.power.joint_voltage, temps_w, self.power.joint_current_scale)
        # 3) thermal network
        inputs = {
            "t_s": self.t, "ambient_c": self.ambient_c,
            "servo_winding_w": heat["winding_w"], "servo_case_w": heat["case_w"],
            "servo_current_a": heat["current_a"],
            "regulator_loss_w": [r.loss_w for r in self.power.regulators],
            "regulator_iout_a": [r.i_out for r in self.power.regulators],
            "regulator_pout_w": [r.p_out for r in self.power.regulators],
            "logic_reg_loss_w": self.power.logic_reg.loss_w,
            "battery_heat_w": ps["pack_heat_w"], "battery_current_a": ps["i_batt"],
            "wiring_heat_w": ps["wiring_heat_w"], "distribution_heat_w": ps["distribution_heat_w"],
            "logic_heat_w": ps["logic_load_w"], "fan_on": self.hw.get("enclosure") == "fan",
        }
        self.last_inputs = inputs
        self.thermal.step(inputs, dt * self.time_scale_thermal)
        for lvl, msg in self.thermal.pop_events():
            self._event(lvl, msg)
        for lvl, msg in self.power.pop_events():
            self._event(lvl, msg)
        # 4) consequences
        self._consequences()
        dtw = (time.perf_counter() - t0) * 1000.0
        self._perf_acc += dtw
        self._perf_n += 1
        if self._perf_n >= 50:
            self.perf_ms = self._perf_acc / self._perf_n
            self._perf_acc, self._perf_n = 0.0, 0

    def _consequences(self) -> None:
        sim = self.sim
        tw = self.thermal.servo_winding_c()
        if self.couple:
            self.actuators.apply_coupling(self.power.joint_voltage, tw)
        # burnt windings
        failed = np.asarray(self.thermal.servo_failed(), bool)
        new = failed & ~self._servo_cut
        for i in np.nonzero(new)[0]:
            self._servo_cut[i] = True
            nm = self.joint_names[i]
            if self.couple:
                sim.set_servo_enabled(int(i), False)
                self._event("FAILED", f"Servo {nm} winding burnt out ({tw[i]:.0f} °C): joint limp")
            else:
                self._event("WARN", f"Servo {nm} winding {tw[i]:.0f} °C would burn out (couple_physics off)")
        # dead regulators
        rf = list(self.thermal.regulator_failed())
        for k, f in enumerate(rf[: len(self._reg_cut)]):
            if f and not self._reg_cut[k]:
                self._reg_cut[k] = True
                reg = self.power.regulators[k]
                if self.couple:
                    self.power.set_regulator_failed(k, True)
                    lost = np.zeros(self.n, bool)
                    for j, cut in enumerate(self._reg_cut):
                        if cut:
                            lost |= self.power.rail_joints(j)
                    if lost.all():
                        sim.set_servo_power(False)          # the whole servo rail is gone
                    else:
                        for i in np.nonzero(self.power.rail_joints(k))[0]:
                            sim.set_servo_enabled(int(i), False)
                    self._event("FAILED", f"{reg.name} FAILED: {reg.rail} rail lost")
                else:
                    self._event("WARN", f"{reg.name} would fail now (couple_physics off)")
        # LiPo
        bs = self.thermal.battery_status()
        if bs in ("CRITICAL", "FAILED") and not self._batt_warned:
            self._batt_warned = True
            self._event("CRITICAL", f"LiPo {self.thermal.battery_c():.0f} °C: land / sit down and let it cool")

    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        tree = self.power.tree()
        rt = self.thermal.regulator_temps()
        for k, r in enumerate(tree["regulators"]):
            r["temp_c"] = round(float(rt[k]), 2) if k < len(rt) else None
        tree["battery"]["temp_c"] = round(float(self.thermal.battery_c()), 2)
        return {
            "t": round(self.t, 3), "couple_physics": self.couple, "time_scale_thermal": self.time_scale_thermal,
            "ambient_c": self.ambient_c,
            "actuator": self.actuators.profile_summary(),
            "joints": self.actuators.joints_snapshot(self.thermal.servo_winding_c()),
            "actuator_totals": self.actuators.totals(),
            "power": tree,
            "thermal": self.thermal.snapshot(),
            "events": [list(e) for e in self.events[-50:]],
            "perf_ms": round(self.perf_ms, 4),
        }


# ==========================================================================
# Actuator comparison on a robot (used by results / Studio; model estimate)
# ==========================================================================
def actuator_trial(cfg, actuator, *, regulator=None, scenario: str = "flat", stand_s: float = 3.0,
                   walk_s: float = 12.0, seed: int = 0) -> dict:
    """Stand + walk the robot ``cfg`` with ``actuator`` (systems on) and return key numbers.

    Smart servos are fed straight from the pack unless ``regulator`` is given. Returns a JSON-able dict:
    stall torque at the supply, stance holding torque (worst joint, mean over the last second of standing) and
    its margin (1 - holding / available torque), the stance peak, walking current
    (mean / peak), rail and battery power, command latency (expected and last), forward speed, mass."""
    from ..simulation import policies
    from ..simulation import HexapodSim
    c = cfg.copy()
    hw = dict(getattr(c, "hardware", None) or {})
    prof = get_profile(actuator)
    hw.update(systems=True, actuator=actuator)
    if regulator is not None:
        hw["regulator"] = regulator
    elif prof.type == "smart servo":
        hw["regulator"] = "direct"
    hw.pop("actuator_supply_v", None)
    c.hardware = hw
    sim = HexapodSim(c, scenario=scenario, seed=seed)
    sim.stand_up()
    S = sim.systems
    pol = policies.stand()
    taus, pcts = [], []
    for _ in range(max(1, int(round(stand_s / c.control_dt)))):
        tel = sim.step(pol(0.0, sim.last_tel))
        tau = np.abs(tel.joint_torques)
        taus.append(tau)
        pcts.append(tau / np.maximum(S.actuators.avail_nm, 1e-9))
    taus, pcts = np.array(taus), np.array(pcts)
    hold = max(1, int(round(1.0 / c.control_dt)))          # holding torque: mean over the last second
    hold_tau = float(taus[-hold:].mean(0).max())
    hold_pct = float(pcts[-hold:].mean(0).max())
    peak_tau, peak_pct = float(taus.max()), float(pcts.max())
    stand_i = float(sim.last_tel.servo_current_a)
    walk = policies.walk_forward()
    x0 = np.array([sim.last_tel.x, sim.last_tel.y])
    cur, rail_p, batt_p = [], [], []
    n = int(round(walk_s / c.control_dt))
    for k in range(n):
        tel = sim.step(walk(float(k) * c.control_dt, sim.last_tel))
        cur.append(tel.servo_current_a)
        rail_p.append(sum(r.p_out for r in S.power.regulators))
        batt_p.append(S.power.last.get("chemical_w", 0.0))
    dist = float(np.hypot(sim.last_tel.x - x0[0], sim.last_tel.y - x0[1]))
    v = float(sim.cfg.servo.supply_v)
    return dict(id=prof.id, name=prof.name, type=prof.type, supply_v=v,
                stall_torque_nm=round(prof.stall_torque_nm(v), 4),
                stance_hold_torque_nm=round(hold_tau, 4), stance_hold_pct=round(100 * hold_pct, 2),
                stance_torque_margin=round(1.0 - hold_pct, 4),
                stance_peak_torque_nm=round(peak_tau, 4), stance_peak_pct=round(100 * peak_pct, 2),
                stand_current_a=round(stand_i, 3),
                walk_current_a=round(float(np.mean(cur)), 3), walk_peak_current_a=round(float(np.max(cur)), 3),
                rail_power_w=round(float(np.mean(rail_p)), 3), battery_power_w=round(float(np.mean(batt_p)), 3),
                latency_expected_ms=round(1000 * S.actuators.line.expected_latency_s, 3),
                latency_last_ms=round(1000 * S.actuators.line.last_latency_s, 3),
                frame_ms=round(S.actuators.frame_ms, 3), electronics_ms=S.actuators.delay_ms,
                speed_mm_s=round(1000 * dist / walk_s, 2), total_mass_kg=round(float(sim.cfg.total_mass_kg), 4),
                regulator=S.power.regulators[0].name, max_winding_c=round(float(S.thermal.servo_winding_c().max()), 2),
                label="MODEL ESTIMATE (typical datasheet values)")
