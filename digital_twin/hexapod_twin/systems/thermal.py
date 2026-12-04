"""Whole-robot thermal network (MODEL ESTIMATE, lumped RC).

Every component that heats up gets a node with a heat capacity C (J/K), joined
to its neighbours and to the surroundings by thermal conductances G = 1/R::

    servo winding k --R_wc-- servo case k --G_ca-- ambient
        G_ca = profile still-air convection + case radiation + bracket conduction.
        Servos inside the body (the coxa servos) release half of their heat into the
        SHELL AIR, and the outer half of the case sheds the rest (BuckThermal's assumption).
    regulator hot-spot --R1·(1-f_room)-- SHELL AIR --R2-- ambient
                       --R1/f_room------ ambient          (BuckThermal's exact 2-node network)
    MCU board, logic regulator, radio, IMU, wiring/XT60 --R-- SHELL AIR
    battery --R_b-- ambient (strapped under the body) or SHELL AIR (mounted inside)

    C dx/dt = P - K x,   x = T - T_ambient,   K = graph Laplacian + diag(g_ambient)

K is symmetric positive definite, so the linear network is integrated EXACTLY
for any step: x(t+dt) = E x(t) + F P, with E = exp(-C^-1 K dt) and
F = (I - E) K^-1 (eigen-decomposition of C^-1/2 K C^-1/2, done once). Both
matrices are cached per dt, so a control tick costs two small mat-vec
products. It is unconditionally stable for 20 ms ticks, x60 accelerated time or
1 s plot steps.

Heat sources (W) per tick. Inside ``RobotSystems`` they come from the
actuator model and the power system (see ``robot_systems.py`` for the input
contract). Standalone, :meth:`ThermalNetwork.heat_vector` estimates them from
the per-servo currents:

* servo winding: I_m² R_w (1 + alpha (T_w - 25 °C)), I_m = I - I_idle, R_w from the profile
  (else V_rated / I_stall)
* servo case:    V I_idle (servo PCB) + shaft power x (1 - eta_gear x work_export_frac)
* regulator:     the power system's loss (SZBK: BuckThermal's ``buck_losses``, so the numbers match)
* battery:       I_batt² R_pack;  logic: MCU / radio / IMU / LM2596;  wiring: I² R of leads, XT60, rail bus

Statuses per node: OK / WARM / HOT / CRITICAL / FAILED with limits per
component type (``thermal_db.STATUS_LIMITS``). FAILED latches until ``reset``.
The consequences of a failure (rail cut, limp joint, LiPo warning) are applied
by the façade ``RobotSystems`` (only with couple_physics).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import thermal as BT
from . import thermal_db as DB

MODEL_LABEL = "MODEL ESTIMATE (lumped RC thermal network, typical parameters; not a measurement)"
JOINT_KINDS = ("coxa", "femur", "tibia", "j4", "j5", "j6")
COPPER_TC = 0.00393            # 1/K, copper resistance temperature coefficient
# event level per status (façade levels: INFO | WARN | CRITICAL | FAILED)
EVENT_LEVEL = {2: "WARN", 3: "CRITICAL", 4: "FAILED"}
REG_OPEN_AIR_R1 = 7.0          # K/W SZBK hot-spot in open room air (BuckThermal "enclosed" assumptions text)


@dataclass
class Node:
    name: str
    group: str          # "servo winding" | "servo case" | "regulator" | "battery" | "logic" | "wiring" | "shell"
    kind: str           # key of thermal_db.STATUS_LIMITS
    c: float            # J/K
    note: str = ""


def _get(obj, key, default=None):
    if obj is None:
        return default
    v = obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)
    return default if v is None else v


def _servo_params(profile, rail_v: float) -> dict:
    """Servo thermal + loss parameters from an ActuatorProfile / dict (defaults from thermal_db)."""
    sp = dict(DB.SERVO_THERMAL_DEFAULT)
    sp.update(DB.SERVO_LOSS_DEFAULT)
    sp.update(dict(v_rated=6.0, stall_current_a=2.5, idle_current_a=0.12, winding_resistance_ohm=0.0))
    if profile is not None:
        th = None
        if hasattr(profile, "thermal_params"):
            try:
                th = profile.thermal_params()
            except Exception:
                th = None
        for k in list(sp):
            v = _get(profile, k)
            if callable(v):                       # e.g. ActuatorProfile.stall_current_a(v)
                try:
                    v = float(v(rail_v))
                except Exception:
                    v = None
            if v is not None and not isinstance(v, str):
                sp[k] = tuple(v) if isinstance(v, (list, tuple)) else v
        for k, v in (th or {}).items():
            if v is not None and k in sp:
                sp[k] = v
    return sp


class ThermalNetwork:
    """Lumped thermal network of a robot: servos, regulators, battery, logic, wiring, shell air.

    Façade use (``RobotSystems``)::

        net = ThermalNetwork(spec)            # spec from RobotSystems.thermal_spec()
        net.step(inputs, dt_s)                # dt_s already x time_scale_thermal
        net.servo_winding_c(), net.regulator_temps(), net.snapshot(), net.pop_events()

    Standalone use::

        net = ThermalNetwork.from_config(cfg, enclosure="vented", world="desert")
        net.step({"servo_current_a": I, "battery_v": 11.1}, 0.02)

    ``time_scale`` (default 1) multiplies every dt given to :meth:`step` (standalone
    accelerated time; the façade scales dt itself and leaves it at 1).
    """

    def __init__(self, spec: Optional[dict] = None, *, n_legs: int = 6, dof: int = 3,
                 joint_names: Optional[Sequence[str]] = None, inside_shell: Optional[Sequence[bool]] = None,
                 enclosure: str = "enclosed", ambient_c: Optional[float] = None, world: Optional[str] = None,
                 regulators: Optional[Sequence[dict]] = None, servo=None, battery: Optional[dict] = None,
                 logic: Optional[dict] = None, wiring: Optional[dict] = None, rail_v: float = 6.0,
                 battery_v_nominal: float = 11.1, time_scale: float = 1.0,
                 coxa_inside_frac: Optional[float] = None):
        self.facade = False
        if isinstance(spec, dict):
            self.facade = True
            cfg = spec.get("cfg")
            if cfg is not None:
                n_legs, dof = int(cfg.num_legs), int(cfg.dof_per_leg)
                rail_v = float(cfg.servo.supply_v)
                battery_v_nominal = 3.7 * float(cfg.power.cells)
            joint_names = spec.get("joint_names") or joint_names
            if spec.get("joint_inside_shell") is not None:
                inside_shell = [bool(x) for x in np.asarray(spec["joint_inside_shell"]).reshape(-1)]
            enclosure = spec.get("enclosure") or enclosure
            ambient_c = spec.get("ambient_c", ambient_c)
            world = spec.get("world_id") or spec.get("scenario") or world
            servo = spec.get("actuator", servo)
            if spec.get("regulators") is not None:
                regulators = [self._reg_from_spec(r) for r in spec["regulators"]]
            b = spec.get("battery") or {}
            if b:
                battery = dict(cells=b.get("cells"), capacity_mah=b.get("capacity_mah"), mass_g=b.get("mass_g"),
                               mount="inside_shell" if b.get("inside_shell") else "under_body", name=b.get("name"))
            if spec.get("logic_regulator"):
                logic = dict(logic or {}, reg_name=spec["logic_regulator"].get("name"))
        self.n_legs, self.dof = int(n_legs), int(dof)
        self.n_servos = self.n_legs * self.dof
        if joint_names and len(joint_names) == self.n_servos:
            self.joint_names = list(joint_names)
        else:
            legs = [f"L{i}" for i in range(self.n_legs)]
            self.joint_names = [f"{lg}-{JOINT_KINDS[j]}" for lg in legs for j in range(self.dof)]
        if inside_shell is None or len(inside_shell) != self.n_servos:
            inside_shell = [j == 0 for _ in range(self.n_legs) for j in range(self.dof)]
        self.inside = np.array(inside_shell, dtype=bool)
        self.enclosure = BT.enclosure_id(enclosure)
        self.encl = BT.BUCK_ENCLOSURES[self.enclosure]
        self.world = world
        self.ambient_c = DB.ambient_for(world, ambient_c)
        self.conv = DB.convection_factor(world)
        self.rail_v = float(rail_v)
        self.battery_v_nominal = float(battery_v_nominal)
        self.time_scale = float(time_scale)
        self.coxa_inside = DB.SERVO_PLACEMENT["coxa_inside_frac"] if coxa_inside_frac is None else float(coxa_inside_frac)

        sp = _servo_params(servo, self.rail_v)
        self.servo_params = sp
        self.r_w = float(sp["winding_resistance_ohm"]) if float(sp["winding_resistance_ohm"]) > 0 else \
            float(sp["v_rated"]) / max(float(sp["stall_current_a"]), 1e-6)
        self.i_idle = float(sp["idle_current_a"])
        self.eta_gear = min(max(float(sp["gear_efficiency"]), 0.05), 1.0)
        self.export = min(max(float(sp["work_export_frac"]), 0.0), 1.0)
        self.t_max_w = float(sp["t_max_winding_c"])
        tsd = _get(servo, "t_shutdown_c")             # smart servos: firmware overheat shutdown (internal sensor)
        self.t_shutdown = float(tsd) if isinstance(tsd, (int, float)) and tsd > 0 else None
        self.latch = True                              # False: report FAILED but keep heating ("if it kept running")

        self.regs = [dict(r) for r in (regulators if regulators is not None
                                       else [dict(name="Servo buck", model="szbk", r_scale=1.0)])]
        bt_ = dict(DB.BATTERY_THERMAL)
        bt_.update({k: v for k, v in dict(battery or {}).items() if v is not None})
        self.batt = bt_
        lg = dict(DB.LOGIC_DEFAULT)
        lg.update({k: v for k, v in dict(logic or {}).items() if v is not None})
        self.logic = lg
        wr = dict(DB.WIRING_DEFAULT)
        wr.update({k: v for k, v in dict(wiring or {}).items() if v is not None})
        self.wiring = wr
        self._build()
        self.reset()

    # ------------------------------------------------------------------
    @staticmethod
    def _reg_from_spec(r: dict) -> dict:
        th = r.get("thermal") or {}
        kind = str(r.get("kind") or th.get("model") or "szbk")
        model = "direct" if kind == "direct" else str(th.get("model") or ("szbk" if kind == "szbk" else "efficiency"))
        return dict(name=r.get("name") or "Regulator", model=model, r_scale=float(th.get("r_scale", 1.0) or 1.0),
                    inside_shell=bool(r.get("inside_shell", True)), rail=r.get("rail", "servo"),
                    units=int(r.get("units", 1) or 1))

    @classmethod
    def from_config(cls, cfg, world: Optional[str] = None, *, regulators=None, servo=None, battery=None,
                    enclosure: Optional[str] = None, ambient_c: Optional[float] = None, **kw) -> "ThermalNetwork":
        """Standalone: build from a RobotConfig (+ cfg.hardware: enclosure, ambient_c, regulator)."""
        hw = getattr(cfg, "hardware", {}) or {}
        try:
            from ..kinematics import leg_layout
            kinds = JOINT_KINDS[: cfg.dof_per_leg]
            names = [f"{L.name}-{k}" for L in leg_layout(cfg) for k in kinds]
        except Exception:
            names = None
        sc = cfg.servo
        if servo is None:
            servo = dict(v_rated=float(sc.supply_v), stall_current_a=float(sc.stall_current_a),
                         idle_current_a=float(sc.idle_current_a), dims_mm=tuple(sc.dims_mm))
        if regulators is None:
            rid = hw.get("regulator")
            model, rs = DB.regulator_thermal(rid)
            regulators = [dict(name="Servo buck", model=model, r_scale=rs)]
        pc = cfg.power
        if battery is None:
            battery = dict(cells=pc.cells, capacity_mah=pc.capacity_mah, r_ohm=pc.internal_resistance_ohm)
        enc = enclosure or hw.get("enclosure") or "enclosed"
        amb = ambient_c if ambient_c is not None else hw.get("ambient_c")
        return cls(None, n_legs=cfg.num_legs, dof=cfg.dof_per_leg, joint_names=names, enclosure=enc, ambient_c=amb,
                   world=world, regulators=regulators, servo=servo, battery=battery, rail_v=float(sc.supply_v),
                   battery_v_nominal=3.7 * pc.cells, **kw)

    # ------------------------------------------------------------------
    @staticmethod
    def _g_case_amb(p: dict) -> float:
        """Case -> room conductance: profile convection + radiation from the case area + bracket conduction."""
        d = [float(x) / 1000.0 for x in (p.get("dims_mm") or DB.SERVO_THERMAL_DEFAULT["dims_mm"])][:3]
        while len(d) < 3:
            d.append(d[-1] if d else 0.03)
        area = 2.0 * (d[0] * d[1] + d[0] * d[2] + d[1] * d[2])
        tm = float(p.get("t_rad_ref_c", 50.0)) + 273.15
        h_rad = 4.0 * float(p.get("emissivity", 0.9)) * 5.670e-8 * tm ** 3
        return 1.0 / float(p["r_th_case_amb"]) + h_rad * area + float(p.get("g_bracket_w_per_k", 0.0))

    def _build(self) -> None:
        nodes: List[Node] = []
        edges = []          # (i, j, g) ; j = -1 -> ambient
        conv = self.conv
        sp = self.servo_params

        def add(node):
            nodes.append(node)
            return len(nodes) - 1

        e = self.encl
        # BuckThermal's C2 already counts the PCBs and wiring inside the shell: the logic / wiring nodes
        # below carry part of it, so the shell-air node keeps the remainder (same total heat capacity)
        c_inner = sum(DB.NODE_RC[k][0] for k in ("mcu", "logic_regulator", "radio", "imu", "wiring"))
        c_shell = max(float(e["c_shell_j_per_k"]) - c_inner, 0.3 * float(e["c_shell_j_per_k"]))
        self.i_shell = add(Node("Shell air", "shell", "shell_air", c_shell,
                                f"{e['label']}: R2 {e['r_shell_k_per_w']} K/W to room"))
        edges.append((self.i_shell, -1, conv / float(e["r_shell_k_per_w"])))
        # regulators: BuckThermal hot-spot network (SZBK exact; others scaled); "direct" = no converter, no node
        self.i_reg: List[int] = []
        for r in self.regs:
            model = r.get("model", "szbk")
            if model == "direct":
                self.i_reg.append(-1)
                continue
            rs = float(r.get("r_scale", 1.0))
            cs = 1.0 if model == "szbk" else DB.REGULATOR_THERMAL["efficiency"]["c_scale"]
            c1 = float(e["c_th_j_per_k"]) * cs * max(1, int(r.get("units", 1)))
            if r.get("inside_shell", True):
                r1 = float(e["r_th_k_per_w"]) * rs
                f = float(e.get("f_room", 0.0))
            else:                                    # mounted outside: open room air
                r1, f = REG_OPEN_AIR_R1 * rs, 1.0
            r1 /= max(1, int(r.get("units", 1)))    # several units side by side: parallel heatsinks
            k = add(Node(r.get("name", "Servo buck"), "regulator", "regulator", c1,
                         f"R1 {r1:.1f} K/W (f_room {f}), C1 {c1:.0f} J/K"))
            if f < 1.0:
                edges.append((k, self.i_shell, (1.0 - f) / r1))
            if f > 0:
                edges.append((k, -1, conv * f / r1))
            self.i_reg.append(k)
        # servos
        self.i_wind = np.zeros(self.n_servos, dtype=int)
        self.i_case = np.zeros(self.n_servos, dtype=int)
        g_ca = self._g_case_amb(sp)
        self.g_case_amb = g_ca
        for s in range(self.n_servos):
            nm = self.joint_names[s]
            iw = add(Node(f"{nm} winding", "servo winding", "servo_winding", float(sp["c_th_winding"])))
            ic = add(Node(f"{nm} case", "servo case", "servo_case", float(sp["c_th_case"])))
            edges.append((iw, ic, 1.0 / float(sp["r_th_winding_case"])))
            fin = self.coxa_inside if self.inside[s] else 0.0
            edges.append((ic, -1, conv * (1.0 - fin) * g_ca))
            self.i_wind[s], self.i_case[s] = iw, ic
        # battery
        cells = float(self.batt.get("cells") or 3)
        cap = float(self.batt.get("capacity_mah") or 2200.0)
        mass = float(self.batt.get("mass_g") or 0.0) or DB.BATTERY_THERMAL["g_per_mah_3s"] * cap * (cells / 3.0)
        self.i_batt = add(Node("Battery (LiPo)", "battery", "battery", mass * float(self.batt["c_j_per_g_k"]),
                               f"{int(cells)}S {cap:.0f} mAh, ~{mass:.0f} g, {self.batt['mount']}"))
        r_b = float(self.batt["r_amb_k_per_w"]) * (mass / 180.0) ** (-2.0 / 3.0)     # area ~ mass^(2/3)
        if self.batt.get("mount") == "inside_shell":
            edges.append((self.i_batt, self.i_shell, 1.0 / r_b))
        else:
            edges.append((self.i_batt, -1, conv / r_b))
        # logic + wiring (inside the shell)
        self.i_mcu = add(Node("MCU board", "logic", "mcu", DB.NODE_RC["mcu"][0]))
        self.i_lreg = add(Node(str(self.logic.get("reg_name") or "Logic regulator"), "logic", "logic_regulator",
                               DB.NODE_RC["logic_regulator"][0]))
        self.i_radio = add(Node("Radio", "logic", "electronics", DB.NODE_RC["radio"][0]))
        self.i_imu = add(Node("IMU", "logic", "electronics", DB.NODE_RC["imu"][0]))
        self.i_wire = add(Node("Wiring / XT60", "wiring", "wiring", DB.NODE_RC["wiring"][0]))
        for i, key in ((self.i_mcu, "mcu"), (self.i_lreg, "logic_regulator"), (self.i_radio, "radio"),
                       (self.i_imu, "imu"), (self.i_wire, "wiring")):
            edges.append((i, self.i_shell, 1.0 / DB.NODE_RC[key][1]))

        n = len(nodes)
        K = np.zeros((n, n))
        g_amb = np.zeros(n)
        for i, j, g in edges:
            K[i, i] += g
            if j < 0:
                g_amb[i] += g
            else:
                K[j, j] += g
                K[i, j] -= g
                K[j, i] -= g
        self.nodes, self.n, self.K, self.g_amb = nodes, n, K, g_amb
        self.C = np.array([nd.c for nd in nodes])
        self.Kinv = np.linalg.inv(K)
        s = 1.0 / np.sqrt(self.C)
        lam, Q = np.linalg.eigh((s[:, None] * K) * s[None, :])
        self._lam = lam
        self._L = s[:, None] * Q                    # C^-1/2 Q
        self._R = Q.T * np.sqrt(self.C)[None, :]    # Q^T C^1/2
        self._cache: Dict[float, tuple] = {}
        # status limits
        lv = np.zeros((n, 3))
        fail = np.full(n, np.inf)
        for i, nd in enumerate(nodes):
            lim = DB.STATUS_LIMITS[nd.kind]
            lv[i] = lim["levels"]
            if lim["fail"] is not None:
                fail[i] = lim["fail"]
        tmax = self.t_max_w                         # winding limits follow the actuator profile
        fail[self.i_wind] = tmax
        lv[self.i_wind] = (min(70.0, tmax - 45.0), tmax - 30.0, tmax - 15.0)
        if self.t_shutdown is not None:             # the internal sensor sits on the motor / PCB: case node trips
            tsd = self.t_shutdown
            fail[self.i_case] = tsd
            lv[self.i_case] = (tsd - 20.0, tsd - 10.0, tsd - 5.0)
        self.levels_c, self.fail_c = lv, fail
        self.names = [nd.name for nd in nodes]
        self.groups = [nd.group for nd in nodes]
        self._index = {nd.name: i for i, nd in enumerate(nodes)}
        self._inside_idx = np.nonzero(self.inside)[0]
        self._reg_valid = [i for i in self.i_reg if i >= 0]
        # nodes whose FAILED / CRITICAL events the façade reports itself (no duplicates)
        self._facade_owned = set(self.i_wind.tolist()) | set(self._reg_valid) | {self.i_batt}

    # ------------------------------------------------------------------
    def reset(self, temp_c: Optional[float] = None) -> None:
        """Uniform temperature (default ambient); clears latches and events."""
        t0 = self.ambient_c if temp_c is None else float(temp_c)
        self.x = np.full(self.n, t0 - self.ambient_c)
        self.P = np.zeros(self.n)
        self.failed = np.zeros(self.n, dtype=bool)
        self.level = np.zeros(self.n, dtype=int)
        self._reported = np.zeros(self.n, dtype=int)
        self.peak_c = np.full(self.n, t0)
        self.first_fail = None                       # (t, node name) of the first FAILED node
        self.t_s = 0.0           # thermal time advanced (s)
        self.events: List[tuple] = []    # full history (t, level, msg)
        self._pending: List[tuple] = []  # for pop_events()
        self.servo_heat_w = np.zeros(self.n_servos)

    def set_ambient(self, ambient_c: float) -> None:
        """Change the ambient temperature; the component temperatures stay where they are."""
        T = self.temps_c
        self.ambient_c = float(ambient_c)
        self.x = T - self.ambient_c

    # ------------------------------------------------------------------ read-back (façade contract)
    @property
    def temps_c(self) -> np.ndarray:
        return self.ambient_c + self.x

    def temp(self, name: str) -> float:
        return float(self.ambient_c + self.x[self._index[name]])

    def index(self, name: str) -> int:
        return self._index[name]

    def servo_winding_c(self) -> np.ndarray:
        return self.ambient_c + self.x[self.i_wind]

    def servo_case_c(self) -> np.ndarray:
        return self.ambient_c + self.x[self.i_case]

    def regulator_temps(self) -> List[float]:
        return [float(self.ambient_c + self.x[i]) if i >= 0 else float(self.ambient_c) for i in self.i_reg]

    def shell_c(self) -> float:
        return float(self.ambient_c + self.x[self.i_shell])

    def battery_c(self) -> float:
        return float(self.ambient_c + self.x[self.i_batt])

    def servo_failed(self) -> np.ndarray:
        """Latched: burnt winding, or (smart servos) the firmware overheat shutdown tripped."""
        f = self.failed[self.i_wind].copy()
        if self.t_shutdown is not None:
            f |= self.failed[self.i_case]
        return f

    def regulator_failed(self) -> List[bool]:
        return [bool(self.failed[i]) if i >= 0 else False for i in self.i_reg]

    def battery_status(self) -> str:
        return DB.STATUS_NAMES[int(self.level[self.i_batt])]

    @property
    def status(self) -> List[str]:
        return [DB.STATUS_NAMES[k] for k in self.level]

    def limit_c(self, i: int) -> float:
        f = self.fail_c[i]
        return float(f if math.isfinite(f) else self.levels_c[i, 2])

    def pop_events(self) -> List[tuple]:
        ev, self._pending = self._pending, []
        return ev

    # ------------------------------------------------------------------ integration
    def _mats(self, dt: float):
        key = round(float(dt), 9)
        m = self._cache.get(key)
        if m is None:
            E = (self._L * np.exp(-self._lam * dt)[None, :]) @ self._R
            F = (np.eye(self.n) - E) @ self.Kinv
            if len(self._cache) > 32:
                self._cache.clear()
            m = (E, F)
            self._cache[key] = m
        return m

    def heat_vector(self, inputs: dict) -> np.ndarray:
        """Heat (W) into every node for one operating point.

        Keys (all optional; missing ones are estimated):
          servo_winding_w, servo_case_w   per-servo heat from the actuator model (W), arrays (n,)
          servo_current_a   per-servo current (A); used when the two above are missing
          servo_v           servo supply voltage (V), scalar or array (default: the rail set-point)
          regulator_loss_w  list, one per regulator (default: BuckThermal loss model at the rail current)
          logic_reg_loss_w  logic regulator loss (W)
          battery_heat_w    pack I²R (W)  (or battery_current_a + battery_r_ohm)
          wiring_heat_w, distribution_heat_w   battery-side leads/XT60 and servo-rail bus I²R (W)
          logic_heat_w      MCU + radio + IMU (+ sensors) electrical power = heat (W)
          battery_v, rail_current_a, extra_heat_w {node name: W}
        """
        P = np.zeros(self.n)
        ns = self.n_servos
        I = np.asarray(inputs.get("servo_current_a", np.zeros(ns)), dtype=float).reshape(-1)
        if I.size != ns:
            I = np.resize(I, ns) if I.size else np.zeros(ns)
        if inputs.get("servo_winding_w") is not None and inputs.get("servo_case_w") is not None:
            pw = np.asarray(inputs["servo_winding_w"], dtype=float).reshape(-1)
            pc = np.asarray(inputs["servo_case_w"], dtype=float).reshape(-1)
        else:
            V = np.asarray(inputs.get("servo_v", self.rail_v), dtype=float)
            im = np.maximum(I - self.i_idle, 0.0)
            idle = np.minimum(I, self.i_idle)
            p_in_m = V * im
            tw = self.ambient_c + self.x[self.i_wind]
            pw = np.minimum(im * im * self.r_w * (1.0 + COPPER_TC * (tw - 25.0)), p_in_m)
            pc = V * idle + (p_in_m - pw) * (1.0 - self.eta_gear * self.export)
        dead = self.servo_failed()
        if dead.any():                               # a burnt / tripped servo draws nothing
            pw = np.where(dead, 0.0, pw)
            pc = np.where(dead, 0.0, pc)
        P[self.i_wind] = pw
        P[self.i_case] = pc
        self.servo_heat_w = pw + pc
        if self.coxa_inside > 0 and self._inside_idx.size:   # body servos: inner share of the heat -> shell air
            q = self.coxa_inside * self.servo_heat_w[self._inside_idx]
            P[self.i_case[self._inside_idx]] -= q
            P[self.i_shell] += float(q.sum())
        i_rail = float(inputs.get("rail_current_a", I.sum()))
        v_b = float(inputs.get("battery_v", self.battery_v_nominal))
        # regulators
        rl = inputs.get("regulator_loss_w")
        nreg = len(self.i_reg)
        if rl is None:
            losses = []
            for r in self.regs:
                ik = i_rail / max(1, nreg)
                if r.get("model") == "direct":
                    losses.append(0.0)
                elif r.get("model", "szbk") == "szbk":
                    losses.append(float(BT.buck_losses(ik, v_b, self.rail_v)["p_loss"]))
                else:
                    eta = float(r.get("efficiency", 0.90))
                    losses.append(self.rail_v * ik * (1.0 / eta - 1.0))
        else:
            losses = [float(x) for x in np.atleast_1d(np.asarray(rl, dtype=float))]
            losses = (losses + [0.0] * nreg)[:nreg]
        for k, i in enumerate(self.i_reg):
            if i >= 0:
                P[i] = 0.0 if self.failed[i] else losses[k]
        # logic
        lg = self.logic
        base = float(lg["mcu_w"] + lg["radio_w"] + lg["imu_w"])
        logic_w = float(inputs.get("logic_heat_w", base)) if v_b > 0 else 0.0
        sc = logic_w / base if base > 0 else 0.0
        P[self.i_mcu] = lg["mcu_w"] * sc
        P[self.i_radio] = lg["radio_w"] * sc
        P[self.i_imu] = lg["imu_w"] * sc
        P[self.i_lreg] = float(inputs.get("logic_reg_loss_w", logic_w * (1.0 / float(lg["logic_reg_eff"]) - 1.0)))
        # battery + wiring
        if "battery_heat_w" in inputs:
            P[self.i_batt] = float(inputs["battery_heat_w"])
            i_b = float(inputs.get("battery_current_a", 0.0))
        else:
            p_total = self.rail_v * i_rail + float(np.sum(losses)) + logic_w + P[self.i_lreg]
            i_b = float(inputs.get("battery_current_a", p_total / max(v_b, 1e-3)))
            P[self.i_batt] = i_b * i_b * float(inputs.get("battery_r_ohm", self.batt.get("r_ohm", 0.035)))
        if "wiring_heat_w" in inputs or "distribution_heat_w" in inputs:
            # main leads / XT60 / switch sit inside; of the servo-rail distribution (bus, terminals, leg cables)
            # only the share inside the shell heats it, the leg cables shed theirs to the room
            P[self.i_wire] = (float(inputs.get("wiring_heat_w", 0.0)) + float(self.wiring["distribution_inside_frac"])
                              * float(inputs.get("distribution_heat_w", 0.0)))
        else:
            P[self.i_wire] = i_b * i_b * float(self.wiring["r_main_ohm"]) + i_rail * i_rail * float(self.wiring["r_rail_ohm"])
        for name, w in (inputs.get("extra_heat_w") or {}).items():
            if name in self._index:
                P[self._index[name]] += float(w)
        return P

    def step_heat(self, P: np.ndarray, dt: float, t: Optional[float] = None) -> np.ndarray:
        """Advance by dt x time_scale seconds with constant heat inputs P (W); returns the rises above ambient."""
        dts = max(0.0, float(dt)) * self.time_scale
        self.P = np.asarray(P, dtype=float)
        if dts > 0:
            E, F = self._mats(dts)
            self.x = E @ self.x + F @ self.P
            self.t_s += dts
        self._update_status(self.t_s if t is None else float(t))
        return self.x

    def step(self, inputs: dict, dt: float) -> np.ndarray:
        """One tick: heat from the electrical state, then the exact network update. Returns temperatures (°C)."""
        amb = inputs.get("ambient_c")
        if amb is not None and abs(float(amb) - self.ambient_c) > 1e-9:
            self.set_ambient(float(amb))
        P = self.heat_vector(inputs)
        self.step_heat(P, dt, inputs.get("t_s", inputs.get("t")))
        return self.temps_c

    # ------------------------------------------------------------------ statuses + events
    def _update_status(self, t: float) -> None:
        T = self.ambient_c + self.x
        np.maximum(self.peak_c, T, out=self.peak_c)
        over = T >= self.fail_c
        newly = (~self.failed) & over
        if newly.any():
            if self.first_fail is None:
                self.first_fail = (t, self.names[int(np.nonzero(newly)[0][0])])
            if self.latch:
                self.failed |= newly
        lvl = (T > self.levels_c[:, 0]).astype(int) + (T > self.levels_c[:, 1]) + (T > self.levels_c[:, 2])
        lvl = np.where(self.failed | over, 4, lvl)
        self.level = lvl
        up = lvl > self._reported
        if up.any():
            for i in np.nonzero(up)[0]:
                k = int(lvl[i])
                if k >= 2:
                    msg = f"{self.names[i]} {T[i]:.0f} °C: {DB.STATUS_NAMES[k]}"
                    if k == 4:
                        msg += self._fail_text(i)
                    self.events.append((t, EVENT_LEVEL[k], msg))
                    # the façade itself reports burnt windings, dead regulators and a critical LiPo
                    if not (self.facade and i in self._facade_owned and k >= 3):
                        self._pending.append((EVENT_LEVEL[k], msg))
                self._reported[i] = k
        down = (self._reported >= 2) & (lvl <= self._reported - 2) & ~self.failed
        if down.any():                               # cooled down well: allow re-reporting
            self._reported[down] = lvl[down]
        if len(self.events) > 1000:
            del self.events[:500]
        if len(self._pending) > 200:
            del self._pending[:100]

    def _fail_text(self, i: int) -> str:
        g = self.groups[i]
        if g == "regulator":
            return ", rail lost"
        if g == "servo case" and self.t_shutdown is not None:
            return ", overheat shutdown (torque off until reboot)"
        if g == "servo winding":
            return ", winding burnt (joint limp)"
        if g == "battery":
            return ", cell damage: stop and land"
        if self.nodes[i].kind == "mcu":
            return ", brown-outs / resets likely"
        return ""

    # ------------------------------------------------------------------ outputs
    def snapshot(self) -> List[dict]:
        """Node list for the HUD: {name, group, temp_c, limit_c, status, heat_w} (JSON-able)."""
        T = self.ambient_c + self.x
        return [dict(name=nd.name, group=nd.group, temp_c=round(float(T[i]), 2), limit_c=round(self.limit_c(i), 1),
                     status=DB.STATUS_NAMES[int(self.level[i])], heat_w=round(float(self.P[i]), 3))
                for i, nd in enumerate(self.nodes)]

    def summary(self) -> dict:
        """Hottest node per group, the worst node overall and totals (JSON-able)."""
        T = self.ambient_c + self.x
        groups: Dict[str, dict] = {}
        for i, g in enumerate(self.groups):
            if g not in groups or T[i] > groups[g]["temp_c"]:
                groups[g] = dict(name=self.names[i], temp_c=round(float(T[i]), 2),
                                 status=DB.STATUS_NAMES[int(self.level[i])])
        margin = T - self.levels_c[:, 1]
        worst = int(np.argmax(self.level * 1000.0 + margin))
        return dict(ambient_c=self.ambient_c, enclosure=self.enclosure, thermal_time_s=round(self.t_s, 2),
                    total_heat_w=round(float(self.P.sum()), 3),
                    worst=dict(name=self.names[worst], temp_c=round(float(T[worst]), 2),
                               status=DB.STATUS_NAMES[int(self.level[worst])]),
                    groups=groups, label=MODEL_LABEL)

    def steady_state_c(self, P: np.ndarray) -> np.ndarray:
        """Equilibrium temperatures (°C) for constant heat inputs P (W)."""
        return self.ambient_c + self.Kinv @ np.asarray(P, dtype=float)

    def time_constants_s(self) -> np.ndarray:
        return np.sort(1.0 / self._lam)

    def describe(self) -> str:
        return (f"{self.n} nodes ({self.n_servos} servos x winding/case, {len(self._reg_valid)} regulator(s), battery, "
                f"logic, wiring, shell air); {self.encl['label']}, ambient {self.ambient_c:.0f} °C.\n{MODEL_LABEL}")
