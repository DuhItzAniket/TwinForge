"""Buck converter thermal model (MODEL ESTIMATE, not a measurement).

Why this exists
---------------
The real robot's SZBK "20 A / 300 W" CC/CV buck converter (3S LiPo, 11.1 V
nominal / 12.6 V full, down to the 6.0 V servo rail for 18 MG995 servos) died
from overheating. It sat inside the closed 3D-printed hexagonal shell with no
airflow. This module estimates how hot it gets for a given servo-rail current,
so the twin can show *why* it failed and which fix keeps it safe.

Everything here is a lumped-parameter **estimate**. Every parameter is a
typical published value for this class of module, or a hand estimate from the
robot's geometry. Each one is listed with a plausible range in
``LOSS_ASSUMPTIONS``, ``SHELL_ASSUMPTIONS`` and ``BUCK_ENCLOSURES``.

Electrical loss model (non-synchronous buck, continuous conduction)
-------------------------------------------------------------------
This class of module has a TL494-type PWM controller, a high-side N-MOSFET,
a dual Schottky freewheel diode, a powder-core toroid and a current-sense
shunt for the CC mode. It has no synchronous rectifier and no thermal
shutdown::

    Vf(I)  = Vf0 + r_d*I                          Schottky forward drop (hot)
    D      = (Vout + Vf + I*(R_L+R_sh)) / (Vin - I*R_ds + Vf)
    P_fet  = I^2 * R_ds * D                       MOSFET conduction
    P_sw   = 0.5*Vin*I*t_sw*f_sw + Q_g*V_drv*f_sw MOSFET switching + gate drive
    P_d    = Vf(I) * I * (1-D)                    diode conduction (the biggest term at 6 V out)
    P_cu   = I^2 * (R_L + R_sh)                   inductor DCR + shunt + PCB/terminals
    P_0    = P_core + P_quiescent                 inductor core + controller
    eta    = Pout / (Pout + P_loss)

Above the constant-current (CC) limit the output current is clamped and the
output voltage collapses. This is the same convention as ``power.PowerModel``.
Pass the rail *set-point* voltage (6.0 V) and the *demanded* current; the
clamp is applied here.

Thermal model (2-node RC network)
---------------------------------
::

    node 1 "hot-spot"   C1 : module heatsinks + diode/MOSFET tabs + inductor + PCB copper
    node 2 "shell air"  C2 : air + PCBs + wiring + inner wall layer inside the hexagonal shell

    The hot-spot sheds heat through R1 into its *local* air. A fraction f_room of that
    air is room air (heatsink at a vent / fan duct); the rest is the shell air:
        g12 = (1 - f_room)/R1      hot-spot -> shell air
        g1a = f_room / R1          hot-spot -> room air
        g2  = 1 / R2               shell air -> room (walls, vents, fan)

    C1 dT1/dt = P_buck  - g12 (T1 - T2) - g1a (T1 - Ta)
    C2 dT2/dt = P_other + g12 (T1 - T2) - g2  (T2 - Ta)

``P_other`` is the other heat released inside the shell: the logic electronics
(LM2596, Arduino Mega, NRF24 PA/LNA, IMU, IR) and part of the six coxa servos'
heat (their bodies sit inside the shell). For the closed shell (f_room = 0)
the steady state is::

    T2 = Ta + (P_buck + P_other) * R2
    T1 = T2 + P_buck * R1

The network is linear, so it is integrated with the exact matrix exponential
for any step size: 20 ms sim ticks, x10 accelerated time, or 1 s plot steps.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np

# --------------------------------------------------------------------------
# Electrical loss assumptions (typical values for a 300 W / 20 A non-sync buck)
# --------------------------------------------------------------------------
LOSS_PARAMS: Dict[str, float] = dict(
    f_sw_hz=100e3,        # TL494-class modules run at ~65-150 kHz
    r_ds_ohm=0.010,       # high-side MOSFET R_ds(on) when hot (8-15 mOhm)
    t_sw_s=120e-9,        # rise + fall time with a weak gate drive (60-200 ns)
    q_g_c=60e-9,          # total gate charge (40-100 nC)
    v_drive_v=12.0,       # gate-drive voltage
    vf0_v=0.38,           # dual Schottky (40-45 V / 30-40 A class) knee voltage when hot (0.32-0.45 V)
    r_d_ohm=0.012,        # Schottky dynamic resistance, both halves in parallel (8-20 mOhm)
    r_l_ohm=0.006,        # inductor DCR (4-10 mOhm)
    r_sh_ohm=0.008,       # CC sense shunt + PCB traces + screw terminals (5-15 mOhm)
    p_core_w=0.20,        # inductor core loss at ~100 kHz ripple (0.1-0.4 W)
    p_q_w=0.30,           # controller, op-amps, LEDs (0.15-0.5 W)
    cc_limit_a=15.0,      # CC limit as set on the robot (config.power.buck_limit_a)
)

LOSS_ASSUMPTIONS = [
    # (parameter, value used, plausible range / basis)
    ("Topology", "non-synchronous buck: TL494-class PWM, high-side N-MOSFET, dual Schottky freewheel diode, "
                 "powder-core toroid, CC sense shunt; no thermal shutdown",
     "typical construction of 300 W / 20 A CC/CV modules"),
    ("Input / output", "11.1 V (3S nominal) -> 6.0 V servo rail; CC limit 15 A",
     "12.6 V full pack gives ~6 % more loss"),
    ("Switching frequency", "100 kHz", "65-150 kHz"),
    ("MOSFET R_ds(on), hot", "10 mΩ", "8-15 mΩ"),
    ("Switching time t_r + t_f", "120 ns", "60-200 ns"),
    ("Schottky V_f = V_f0 + r_d·I (hot)", "0.38 V + 12 mΩ·I (0.51 V at 10.6 A)", "0.45-0.60 V at 10 A"),
    ("Inductor DCR", "6 mΩ", "4-10 mΩ"),
    ("Shunt + PCB + terminals", "8 mΩ", "5-15 mΩ"),
    ("Core + quiescent", "0.2 W + 0.3 W", "0.25-0.9 W"),
    ("Temperature dependence of R_ds(on), V_f, leakage", "not modelled (hot values used; R_ds rises and V_f falls with "
     "temperature, so they partly cancel)", "-"),
]


def _losses_np(i_out_a, v_in_v, v_out_v, p):
    """Vectorised loss model; all inputs broadcast. Returns a dict of arrays."""
    i = np.maximum(np.asarray(i_out_a, dtype=float), 0.0)
    vin = np.asarray(v_in_v, dtype=float)
    vout = np.asarray(v_out_v, dtype=float)
    i, vin, vout = np.broadcast_arrays(i, vin, vout)
    on = (vin > 0.0) & (vout > 0.0)
    lim = float(p["cc_limit_a"])
    over = (i > lim) if lim > 0 else np.zeros_like(i, dtype=bool)
    vout_e = np.where(over, vout * lim / np.maximum(i, 1e-9), vout)   # CC mode: Vout collapses
    i_e = np.where(over, lim, i)
    vin_e = np.maximum(vin, vout_e + 0.5)
    vf = p["vf0_v"] + p["r_d_ohm"] * i_e
    r_series = p["r_l_ohm"] + p["r_sh_ohm"]
    d = (vout_e + vf + i_e * r_series) / np.maximum(vin_e - i_e * p["r_ds_ohm"] + vf, 1e-6)
    d = np.clip(d, 0.0, 0.98)
    p_fet = i_e * i_e * p["r_ds_ohm"] * d
    p_sw = 0.5 * vin_e * i_e * p["t_sw_s"] * p["f_sw_hz"] + p["q_g_c"] * p["v_drive_v"] * p["f_sw_hz"]
    p_diode = vf * i_e * (1.0 - d)
    p_cu = i_e * i_e * r_series
    p_fixed = np.full_like(i_e, p["p_core_w"] + p["p_q_w"])
    p_loss = p_fet + p_sw + p_diode + p_cu + p_fixed
    p_out = vout_e * i_e
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = np.where(p_out > 0, p_out / (p_out + p_loss), 0.0)
    z = np.zeros_like(i_e)
    out = dict(p_fet=p_fet, p_sw=p_sw, p_diode=p_diode, p_copper=p_cu, p_fixed=p_fixed, p_loss=p_loss,
               p_out=p_out, efficiency=eff, duty=d, i_eff=i_e, v_out_eff=vout_e)
    return {k: np.where(on, v, z) for k, v in out.items()}


def buck_losses(i_out_a, v_in_v=11.1, v_out_v=6.0, params: Optional[Dict[str, float]] = None) -> Dict:
    """Loss breakdown (W) of the buck at a given output current.

    Returns a dict with p_fet, p_sw, p_diode, p_copper, p_fixed, p_loss,
    p_out, efficiency, duty, i_eff (current after the CC clamp) and v_out_eff.
    Scalar inputs give floats; array inputs give arrays. A converter that is
    switched off (v_in <= 0 or v_out <= 0) has no losses.
    """
    p = LOSS_PARAMS if params is None else {**LOSS_PARAMS, **params}
    out = _losses_np(i_out_a, v_in_v, v_out_v, p)
    if np.ndim(i_out_a) == 0 and np.ndim(v_in_v) == 0 and np.ndim(v_out_v) == 0:
        return {k: float(v) for k, v in out.items()}
    return out


def buck_loss_w(i_out_a, v_in_v=11.1, v_out_v=6.0):
    """Total converter loss (W)."""
    return buck_losses(i_out_a, v_in_v, v_out_v)["p_loss"]


def buck_efficiency(i_out_a, v_in_v=11.1, v_out_v=6.0):
    """eta(I, Vin, Vout) of the non-synchronous buck (0 at zero load)."""
    return buck_losses(i_out_a, v_in_v, v_out_v)["efficiency"]


# --------------------------------------------------------------------------
# Other heat inside the shell
# --------------------------------------------------------------------------
SHELL_SOURCES = dict(
    p_logic_w=2.0,          # LM2596 loss (~0.4 W) + Mega / NRF24 PA / IMU / IR (~1.6 W)
    servo_heat_frac=0.095,  # share of the servo-rail power released as heat inside the shell:
                            # coxa servos draw ~19 % of the rail current while walking (twin) and their
                            # bodies sit inside the shell; ~50 % of their heat stays inside -> ~0.095
)

SHELL_ASSUMPTIONS = [
    ("Logic electronics heat inside the shell", "2.0 W", "1.5-3.0 W (LM2596 + Arduino Mega + NRF24 PA/LNA + IMU + IR)"),
    ("Coxa-servo heat into the shell", "9.5 % of servo-rail power (6.0 W at 10.6 A)",
     "5-13 %: coxa servos draw 19 % of the rail current when walking (twin); 30-70 % of their heat stays inside"),
    ("Shell", "closed hexagonal PLA shell, 240 x 220 x 46 mm, ~0.11 m² outer surface", "from the twin geometry"),
    ("Ambient", "30 °C (lab in Bengaluru)", "25-35 °C (shifts every temperature 1:1)"),
]

# --------------------------------------------------------------------------
# Enclosures
# --------------------------------------------------------------------------
BUCK_ENCLOSURES: Dict[str, dict] = {
    "enclosed": dict(
        label="Closed shell (as built)",
        short="closed shell",
        r_th_k_per_w=9.0,          # hot-spot -> local air (confined natural convection)
        c_th_j_per_k=60.0,         # heatsinks + inductor + PCB copper + tabs
        f_room=0.0,                # the heatsinks only see shell air
        r_shell_k_per_w=2.9,       # shell air -> room: inner film + PLA wall + outer film
        c_shell_j_per_k=250.0,     # air + PCBs + wiring + inner layer of the PLA walls
        r_th_range=(7.0, 12.0), c_th_range=(40.0, 100.0), f_room_range=(0.0, 0.0),
        r_shell_range=(2.0, 4.3), c_shell_range=(150.0, 450.0),
        assumptions=("Buck inside the closed 3D-printed shell, with no openings. In open air the module's hot-spot "
                     "resistance is ~7 K/W: two small extruded heatsinks, plus the toroid and the PCB. That fits the "
                     "usual seller advice to add cooling above ~15 A. The 46 mm body leaves only ~10-15 mm above the "
                     "fins, so the plume is choked: +30 % -> 9 K/W. Shell air to room: 2.9 K/W. That is "
                     "~0.11 m² with an inside film of ~5 W/m²K (convection + radiation), a 2.5 mm PLA wall "
                     "(0.17 K/W), and an outside film of ~10 W/m²K (convection ~4 + radiation ~6)."),
    ),
    "vented": dict(
        label="Vents, buck at a vent",
        short="vents",
        r_th_k_per_w=7.5,          # near-open-air natural convection through the opening
        c_th_j_per_k=60.0,
        f_room=0.7,                # 70 % of the heatsink's air is room air (fins in the top-plate opening)
        r_shell_k_per_w=1.9,       # walls (2.9 K/W) in parallel with a weak chimney flow (~5.7 K/W)
        c_shell_j_per_k=250.0,
        r_th_range=(6.0, 9.5), c_th_range=(40.0, 100.0), f_room_range=(0.5, 0.85),
        r_shell_range=(1.4, 2.5), c_shell_range=(150.0, 450.0),
        assumptions=("The buck is mounted under a cut-out in the top plate, with its heatsink fins in the opening, plus "
                     "side inlet slots. The fins see ~70 % room air, with almost open-air natural convection (7.5 K/W). "
                     "The shell is only 46 mm tall, so the chimney flow is weak: ~0.15 L/s through ~2 x 15 cm² of "
                     "vents, which gives 1/(rho·c_p·Q) ~5.7 K/W, in parallel with the walls -> 1.9 K/W."),
    ),
    "fan": dict(
        label="30 mm fan + vents",
        short="30 mm fan",
        r_th_k_per_w=2.5,          # forced air ~2 m/s over the fins: h x3-4
        c_th_j_per_k=60.0,
        f_room=0.8,                # the fan blows room air straight onto the heatsink
        r_shell_k_per_w=0.6,       # ~1.2 L/s effective exchange (0.69 K/W) parallel to the walls
        c_shell_j_per_k=250.0,
        r_th_range=(1.8, 3.5), c_th_range=(40.0, 100.0), f_room_range=(0.7, 0.95),
        r_shell_range=(0.45, 0.9), c_shell_range=(150.0, 450.0),
        assumptions=("A 30 mm 5 V fan (~4 CFM free air, ~0.4 W) in the shell wall blows room air across the buck "
                     "heatsinks and out through the vents. Forced convection at ~2 m/s raises the fins' heat-transfer "
                     "coefficient ~3-4x (7 -> 2.5 K/W). The fan also replaces the shell air: ~1.2 L/s against the vent "
                     "restriction is 0.69 K/W, in parallel with the walls -> 0.6 K/W."),
    ),
}
ENCLOSURE_ALIASES = {"closed": "enclosed", "as_built": "enclosed", "sealed": "enclosed", "vents": "vented",
                     "vent": "vented", "vented_fan": "fan", "vented+fan": "fan", "fan+vents": "fan", "fan_vented": "fan"}


def enclosure_id(name: str) -> str:
    """Canonical enclosure id ("enclosed" | "vented" | "fan"); accepts a few aliases."""
    key = str(name).strip().lower()
    key = ENCLOSURE_ALIASES.get(key, key)
    if key not in BUCK_ENCLOSURES:
        raise ValueError(f"unknown enclosure {name!r}; choose from {list(BUCK_ENCLOSURES)}")
    return key


# --------------------------------------------------------------------------
# Failure threshold and status levels
# --------------------------------------------------------------------------
T_FAIL_C = 120.0
T_FAIL_BAND_C = (110.0, 130.0)
FAILURE_BASIS = ("Failure is taken at a hot-spot (heatsink / diode-MOSFET tab) temperature of 120 °C, with a band of "
                 "110-130 °C. There, the 105 °C-rated electrolytic capacitors next to the heatsinks are beyond their "
                 "rating. The Schottky junction runs ~5-10 K hotter still, and its reverse leakage rises exponentially "
                 "(thermal runaway). The MOSFET and the commercial-grade PWM controller are far outside their "
                 "comfortable range, and the solder joints of the tabs degrade. The module has no over-temperature "
                 "shutdown, so nothing stops it.")
STATUS_LEVELS = (("WARM", 70.0), ("HOT", 90.0), ("CRITICAL", 110.0))
MODEL_LABEL = "MODEL ESTIMATE (lumped 2-node RC, typical parameters; not a measurement)"


def status_for(temp_c: float, t_fail_c: float = T_FAIL_C, failed: bool = False) -> str:
    """"OK" | "WARM" (>70) | "HOT" (>90) | "CRITICAL" (>110) | "FAILED" (>= t_fail)."""
    if failed or temp_c >= t_fail_c:
        return "FAILED"
    s = "OK"
    for name, thr in STATUS_LEVELS:
        if temp_c > thr:
            s = name
    return s


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------
class BuckThermal:
    """Lumped thermal model of the SZBK buck converter (model estimate).

        bt = BuckThermal(enclosure="enclosed", ambient_c=30.0)
        bt.step(i_out_a, v_out_v, dt_s) -> hot-spot temperature (degC)
        bt.temp_c, bt.shell_c, bt.p_loss_w, bt.efficiency, bt.status, bt.failed
        bt.time_to_fail_s(i_out_a, v_out_v)   # constant-current estimate from now; inf if never

    ``i_out_a`` is the demanded servo-rail current (``Telemetry.servo_current_a``),
    and ``v_out_v`` is the rail set-point (6.0 V). The CC clamp is applied inside.
    Optional knobs: ``v_in_v`` (battery side, default 11.1 V; can also be passed
    to ``step``), ``r_scale`` (multiplies every thermal resistance, for the
    +-30 % band), ``c_scale``, ``t_fail_c``, ``shell_sources`` (overrides
    SHELL_SOURCES), ``cc_limit_a`` and ``loss_params``.

    Once ``FAILED``, the state latches until ``reset()``. The dead converter
    makes no more losses and the servos lose power, but the logic stays powered
    (it has its own LM2596).
    """

    def __init__(self, enclosure: str = "enclosed", ambient_c: float = 30.0, *, v_in_v: float = 11.1,
                 r_scale: float = 1.0, c_scale: float = 1.0, t_fail_c: float = T_FAIL_C,
                 shell_sources: Optional[dict] = None, cc_limit_a: Optional[float] = None,
                 loss_params: Optional[dict] = None):
        self.enclosure = enclosure_id(enclosure)
        self.spec = BUCK_ENCLOSURES[self.enclosure]
        self.ambient_c = float(ambient_c)
        self.v_in_v = float(v_in_v)
        self.t_fail_c = float(t_fail_c)
        self.src = {**SHELL_SOURCES, **(shell_sources or {})}
        self.loss_params = {**LOSS_PARAMS, **(loss_params or {})}
        if cc_limit_a is not None:
            self.loss_params["cc_limit_a"] = float(cc_limit_a)
        s = self.spec
        self.r_scale, self.c_scale = float(r_scale), float(c_scale)
        self.r1 = s["r_th_k_per_w"] * r_scale
        self.r2 = s["r_shell_k_per_w"] * r_scale
        self.c1 = s["c_th_j_per_k"] * c_scale
        self.c2 = s["c_shell_j_per_k"] * c_scale
        f = float(s.get("f_room", 0.0))
        self.g12 = (1.0 - f) / self.r1
        self.g1a = f / self.r1
        self.g2 = 1.0 / self.r2
        self._G = np.array([[self.g12 + self.g1a, -self.g12], [-self.g12, self.g12 + self.g2]])
        self._Ginv = np.linalg.inv(self._G)
        self._A = -np.diag([1.0 / self.c1, 1.0 / self.c2]) @ self._G
        w, V = np.linalg.eig(self._A)              # A = C^-1 G (G symmetric pos. def.): real, negative, diagonalisable
        self._w = w.real
        self._V = V.real
        self._Vi = np.linalg.inv(self._V)
        self._expm_cache: Dict[float, np.ndarray] = {}
        self.reset()

    # ------------------------------------------------------------------
    @property
    def time_constants_s(self):
        """The two time constants of the RC network (fast, slow), in seconds."""
        tau = sorted(float(-1.0 / x) for x in self._w)
        return tau[0], tau[1]

    @property
    def r_eff_k_per_w(self) -> float:
        """Steady-state hot-spot rise per watt of buck loss alone (no other heat in the shell)."""
        return float(self._Ginv[0, 0])

    def reset(self, temp_c: Optional[float] = None) -> None:
        """Back to a uniform temperature (default: ambient); clears the FAILED latch."""
        t0 = self.ambient_c if temp_c is None else float(temp_c)
        self.x = np.array([t0 - self.ambient_c, t0 - self.ambient_c])   # rises above ambient
        self.failed = False
        self.failed_at_s: Optional[float] = None
        self.t_s = 0.0
        self.p_loss_w = 0.0
        self.p_other_w = 0.0
        self.efficiency = 0.0
        self.i_eff_a = 0.0
        self.peak_c = t0

    @property
    def temp_c(self) -> float:
        """Hot-spot (heatsink / tab) temperature, degC."""
        return float(self.ambient_c + self.x[0])

    @property
    def shell_c(self) -> float:
        """Shell-air temperature, degC."""
        return float(self.ambient_c + self.x[1])

    @property
    def status(self) -> str:
        return status_for(self.temp_c, self.t_fail_c, self.failed)

    # ------------------------------------------------------------------
    def losses(self, i_out_a: float, v_out_v: float = 6.0, v_in_v: Optional[float] = None, *, ignore_failed=False):
        """(P_buck, P_other, loss-breakdown dict) at one operating point."""
        vin = self.v_in_v if v_in_v is None else float(v_in_v)
        logic = self.src["p_logic_w"] if vin > 0 else 0.0
        if self.failed and not ignore_failed:
            return 0.0, logic, buck_losses(0.0, 0.0, 0.0)
        b = buck_losses(float(i_out_a), vin, float(v_out_v), self.loss_params)
        p_other = logic + self.src["servo_heat_frac"] * b["p_out"]
        return b["p_loss"], p_other, b

    def _expm(self, dt: float) -> np.ndarray:
        key = round(float(dt), 9)
        E = self._expm_cache.get(key)
        if E is None:
            E = self._V @ np.diag(np.exp(self._w * dt)) @ self._Vi
            if len(self._expm_cache) > 64:
                self._expm_cache.clear()
            self._expm_cache[key] = E
        return E

    def _x_ss(self, p_buck: float, p_other: float) -> np.ndarray:
        return self._Ginv @ np.array([p_buck, p_other])

    def step_power(self, p_buck: float, p_other: float, dt_s: float) -> float:
        """Advance by dt_s with given heat inputs (W); returns the hot-spot temperature."""
        dt = max(0.0, float(dt_s))
        if dt > 0:
            xs = self._x_ss(p_buck, p_other)
            self.x = xs + self._expm(dt) @ (self.x - xs)
            self.t_s += dt
        T = self.temp_c
        self.peak_c = max(self.peak_c, T)
        if not self.failed and T >= self.t_fail_c:
            self.failed = True
            self.failed_at_s = self.t_s
        return T

    def step(self, i_out_a: float, v_out_v: float = 6.0, dt_s: float = 0.02, v_in_v: Optional[float] = None) -> float:
        """Advance by dt_s at a constant output current; returns the hot-spot temperature (degC)."""
        if v_in_v is not None:
            self.v_in_v = float(v_in_v)
        p_b, p_o, b = self.losses(i_out_a, v_out_v)
        self.p_loss_w, self.p_other_w = p_b, p_o
        self.efficiency = b["efficiency"]
        self.i_eff_a = b["i_eff"]
        return self.step_power(p_b, p_o, dt_s)

    # ------------------------------------------------------------------
    def steady_state_from_power(self, p_buck: float, p_other: float):
        """(hot-spot, shell air) steady-state temperatures for constant heat inputs."""
        x = self._x_ss(p_buck, p_other)
        return float(self.ambient_c + x[0]), float(self.ambient_c + x[1])

    def steady_state_c(self, i_out_a: float, v_out_v: float = 6.0, v_in_v: Optional[float] = None):
        """(hot-spot, shell air) steady-state temperatures at a constant current (ignores the latch)."""
        p_b, p_o, _ = self.losses(i_out_a, v_out_v, v_in_v, ignore_failed=True)
        return self.steady_state_from_power(p_b, p_o)

    def trajectory_power(self, p_buck: float, p_other: float, times_s: Sequence[float]) -> np.ndarray:
        """Hot-spot temperature at the given times (s from now) for constant heat inputs; the state is unchanged."""
        xs = self._x_ss(p_buck, p_other)
        c = self._Vi @ (self.x - xs)
        t = np.asarray(times_s, dtype=float)
        mod = (self._V[0][None, :] * c[None, :] * np.exp(np.outer(t, self._w))).sum(axis=1)
        return self.ambient_c + xs[0] + mod

    def trajectory(self, i_out_a: float, v_out_v: float, times_s: Sequence[float], v_in_v: Optional[float] = None):
        """Hot-spot temperature at the given times (s from now) at a constant current; the state is unchanged."""
        p_b, p_o, _ = self.losses(i_out_a, v_out_v, v_in_v, ignore_failed=True)
        return self.trajectory_power(p_b, p_o, times_s)

    def time_to_temp_power_s(self, target_c: float, p_buck: float, p_other: float) -> float:
        """Seconds until the hot-spot reaches target_c for constant heat inputs (from now); inf if never."""
        if self.temp_c >= target_c:
            return 0.0
        t_ss, _ = self.steady_state_from_power(p_buck, p_other)
        if t_ss <= target_c:
            return math.inf
        horizon = 15.0 * self.time_constants_s[1]
        t = np.concatenate([[0.0], np.geomspace(0.05, horizon, 4000)])
        T = self.trajectory_power(p_buck, p_other, t)
        idx = np.nonzero(T >= target_c)[0]
        if len(idx) == 0:
            return math.inf
        k = int(idx[0])
        lo, hi = t[k - 1], t[k]
        for _ in range(60):                       # bisection refine
            mid = 0.5 * (lo + hi)
            if self.trajectory_power(p_buck, p_other, [mid])[0] >= target_c:
                hi = mid
            else:
                lo = mid
        return float(hi)

    def time_to_fail_s(self, i_out_a: float, v_out_v: float = 6.0, v_in_v: Optional[float] = None) -> float:
        """Seconds until the hot-spot reaches t_fail at a constant current (from the current state); inf if never."""
        if self.failed or self.temp_c >= self.t_fail_c:
            return 0.0
        p_b, p_o, _ = self.losses(i_out_a, v_out_v, v_in_v, ignore_failed=True)
        return self.time_to_temp_power_s(self.t_fail_c, p_b, p_o)

    def describe(self) -> str:
        """Short multi-line description for HUDs and reports."""
        t1, t2 = self.time_constants_s
        return (f"{self.spec['label']}: R_th {self.r1:.1f} K/W, C_th {self.c1:.0f} J/K, shell R {self.r2:.1f} K/W, "
                f"C {self.c2:.0f} J/K, time constants {t1 / 60:.1f} / {t2 / 60:.1f} min, ambient {self.ambient_c:.0f} °C, "
                f"failure at {self.t_fail_c:.0f} °C.\n{MODEL_LABEL}")


# --------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------
def simulate_profile(enclosure: str, t_s, i_a, v_out_v: float = 6.0, v_in_v=11.1, ambient_c: float = 30.0,
                     latch: bool = True, **kw) -> dict:
    """Run BuckThermal over a current profile (piecewise constant: i_a[k] holds on [t_k, t_k+1)).

    ``v_in_v`` may be a scalar or an array (battery voltage over time). With
    ``latch=False`` the model keeps heating after reaching t_fail; this is
    used for "what if it kept running" curves and sensitivity bands. Returns
    dict(t, temp, shell, p_loss, p_other, eff, failed_at_s, model).
    """
    bt = BuckThermal(enclosure, ambient_c, **kw)
    t_s = np.asarray(t_s, float)
    n = len(t_s)
    i_a = np.broadcast_to(np.asarray(i_a, float), t_s.shape)
    vin = np.broadcast_to(np.asarray(v_in_v, float), t_s.shape)
    b = buck_losses(i_a, vin, np.full(n, float(v_out_v)), bt.loss_params)
    logic = np.where(vin > 0, bt.src["p_logic_w"], 0.0)
    pb_all = b["p_loss"]
    po_all = logic + bt.src["servo_heat_frac"] * b["p_out"]
    T = np.empty(n); S = np.empty(n); P = np.zeros(n); PO = np.zeros(n); E = np.zeros(n)
    T[0], S[0] = bt.temp_c, bt.shell_c
    failed_at = None
    dts = np.diff(t_s)
    for k in range(1, n):
        dead = latch and bt.failed
        pb = 0.0 if dead else float(pb_all[k - 1])
        po = float(logic[k - 1]) if dead else float(po_all[k - 1])
        bt.step_power(pb, po, dts[k - 1])
        if bt.failed and failed_at is None:
            failed_at = bt.failed_at_s
        if not latch:
            bt.failed = False
        T[k], S[k], P[k], PO[k] = bt.temp_c, bt.shell_c, pb, po
        E[k] = 0.0 if dead else float(b["efficiency"][k - 1])
    return dict(t=t_s, temp=T, shell=S, p_loss=P, p_other=PO, eff=E, failed_at_s=failed_at, model=bt)


def synthetic_walk_trace(mean_a: float, peak_a: float, period_s: float = 1.2, dt_s: float = 0.02) -> np.ndarray:
    """One gait cycle of a tripod-like current ripple (two humps per cycle) with the given mean and peak."""
    n = max(2, int(round(period_s / dt_s)))
    ph = np.arange(n) / n
    return mean_a + (peak_a - mean_a) * np.cos(4.0 * np.pi * ph)


def walking_session_profile(duration_s: float, stand_a: float, walk_cycle_a, standup_a=None, stand_s: float = 60.0,
                            dt_s: float = 0.02):
    """Current profile: (stand-up spike), stand for ``stand_s``, then walk (gait-cycle trace tiled) until duration_s.

    Returns (t, i), with len(t) == len(i) + 1 (i[k] holds on [t_k, t_k+1)).
    """
    n = int(round(duration_s / dt_s))
    i = np.full(n, float(stand_a))
    if standup_a is not None and len(standup_a):
        m = min(len(standup_a), n)
        i[:m] = np.asarray(standup_a, float)[:m]
    k0 = min(n, int(round(stand_s / dt_s)))
    cyc = np.asarray(walk_cycle_a, float)
    if n > k0:
        i[k0:] = np.tile(cyc, (n - k0) // len(cyc) + 1)[: n - k0]
    t = np.arange(n + 1) * dt_s
    return t, i
