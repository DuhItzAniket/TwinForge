"""Whole-robot thermal network (hexapod_twin/systems/thermal.py): physics sanity and contract tests.

Everything here is a MODEL ESTIMATE; the tests check the physics is self-consistent
(steady state = P·R + Ta, exact integration for any dt, agreement with BuckThermal),
the statuses / latches, the façade contract, and the cost per tick.
"""
import json
import json as _json
import math
import time

import numpy as np
import pytest

from hexapod_twin import thermal as BT
from hexapod_twin.config import RobotConfig
from hexapod_twin.systems import thermal_db as DB
from hexapod_twin.systems.thermal import ThermalNetwork

# per-servo walking currents of the twin (A, coxa/femur/tibia x 6 legs; 10.6 A total, coxa 19 %)
WALK_I = np.tile([0.34, 0.88, 0.55], 6)


def net_for(enc="enclosed", **kw):
    return ThermalNetwork.from_config(RobotConfig.default(), enclosure=enc, **kw)


def only(net, **heat):
    """Heat vector with heat on the named nodes only."""
    P = np.zeros(net.n)
    for name, w in heat.items():
        P[net.index(name)] = w
    return P


# ---------------------------------------------------------------------------
def test_structure_default_hexapod():
    net = net_for()
    assert net.n_servos == 18
    assert net.n == 1 + 1 + 36 + 1 + 5            # shell, buck, 18x(winding, case), battery, mcu/lreg/radio/imu/wiring
    assert net.joint_names[0] == "LF-coxa" and net.joint_names[-1] == "RR-tibia"
    assert np.allclose(net.K, net.K.T)
    assert np.all(np.linalg.eigvalsh(net.K) > 0)   # symmetric positive definite -> stable
    assert all(c > 0 for c in net.C)
    assert net.ambient_c == DB.AMBIENT_DEFAULT_C


def test_steady_state_is_P_times_R_plus_Ta_per_node():
    net = net_for()
    Ta = net.ambient_c
    # femur servo (free air): case = Ta + P/G_ca, winding = case + P_w R_wc
    pw, pc = 1.2, 3.0
    P = only(net, **{"LF-femur winding": pw, "LF-femur case": pc})
    T = net.steady_state_c(P)
    g = net.g_case_amb
    r_wc = net.servo_params["r_th_winding_case"]
    assert T[net.index("LF-femur case")] == pytest.approx(Ta + (pw + pc) / g, rel=1e-9)
    assert T[net.index("LF-femur winding")] == pytest.approx(Ta + (pw + pc) / g + pw * r_wc, rel=1e-9)
    # battery (under the body, alone to ambient)
    P = only(net, **{"Battery (LiPo)": 2.0})
    r_b = 1.0 / net.g_amb[net.i_batt]
    assert net.steady_state_c(P)[net.i_batt] == pytest.approx(Ta + 2.0 * r_b, rel=1e-9)
    # MCU: Ta + P (R_mcu + R_shell)
    P = only(net, **{"MCU board": 1.0})
    expect = Ta + 1.0 * (DB.NODE_RC["mcu"][1] + BT.BUCK_ENCLOSURES["enclosed"]["r_shell_k_per_w"])
    assert net.steady_state_c(P)[net.i_mcu] == pytest.approx(expect, rel=1e-9)
    # integration converges to it
    net.reset()
    P = only(net, **{"LF-femur winding": pw, "LF-femur case": pc})
    for _ in range(200):
        net.step_heat(P, 60.0)
    assert np.allclose(net.temps_c, net.steady_state_c(P), atol=1e-6)


def test_exact_integration_independent_of_dt_and_time_scale():
    P = net_for().heat_vector(dict(servo_current_a=WALK_I))
    a, b, c = net_for(), net_for(), net_for(time_scale=50.0)
    for _ in range(30000):
        a.step_heat(P, 0.02)
    for _ in range(600):
        b.step_heat(P, 1.0)
    for _ in range(12):
        c.step_heat(P, 1.0)                        # 12 s real x 50 = 600 s thermal
    assert np.allclose(a.temps_c, b.temps_c, atol=1e-7)
    assert np.allclose(b.temps_c, c.temps_c, atol=1e-7)
    assert c.t_s == pytest.approx(600.0)
    # huge steps are stable: no overshoot, lands on the steady state
    d = net_for()
    d.step_heat(P, 1e7)
    assert np.allclose(d.temps_c, d.steady_state_c(P), atol=1e-6)
    assert np.all(d.temps_c >= d.ambient_c - 1e-9)


@pytest.mark.parametrize("enc", ["enclosed", "vented", "fan"])
def test_buck_node_reproduces_buckthermal_exactly(enc):
    """Same heat inputs as BuckThermal (buck loss + P_other into the shell air) -> same temperatures."""
    i_rail = 10.6
    bt = BT.BuckThermal(enc)
    p_b, p_o, _ = bt.losses(i_rail, 6.0, 11.1)
    net = net_for(enc)
    P = only(net, **{"Servo buck": p_b, "Shell air": p_o})
    ss_bt = bt.steady_state_from_power(p_b, p_o)
    ss = net.steady_state_c(P)
    assert ss[net.i_reg[0]] == pytest.approx(ss_bt[0], abs=1e-9)
    assert ss[net.i_shell] == pytest.approx(ss_bt[1], abs=1e-9)
    # transient: the extra logic/wiring heat capacities on the shell air node slow it a little (< 1 K)
    for _ in range(1200):
        net.step_heat(P, 1.0)
        bt.step_power(p_b, p_o, 1.0)
    assert net.regulator_temps()[0] == pytest.approx(bt.temp_c, abs=1.0)


@pytest.mark.parametrize("enc", ["enclosed", "vented", "fan"])
def test_full_network_buck_agrees_with_buckthermal_walking(enc):
    """With the real heat sources (servos, logic, wiring) the buck node stays within 3 K of
    BuckThermal's 20-min walking numbers (results/metrics.json['thermal'])."""
    net = net_for(enc)
    for _ in range(1200):
        net.step(dict(servo_current_a=WALK_I, battery_v=11.1), 1.0)
    t = np.arange(1201.0)
    r = BT.simulate_profile(enc, t, np.full(t.shape, WALK_I.sum()))
    assert net.regulator_temps()[0] == pytest.approx(r["temp"][-1], abs=3.0)
    assert net.shell_c() == pytest.approx(r["shell"][-1], abs=3.0)
    bt = BT.BuckThermal(enc)
    P = net.heat_vector(dict(servo_current_a=WALK_I, battery_v=11.1))
    assert net.steady_state_c(P)[net.i_reg[0]] == pytest.approx(bt.steady_state_c(WALK_I.sum())[0], abs=3.0)


def test_enclosure_order_and_free_air_servos():
    T = {}
    for enc in ("enclosed", "vented", "fan"):
        net = net_for(enc)
        P = net.heat_vector(dict(servo_current_a=WALK_I))
        T[enc] = net.steady_state_c(P)
    i_b, i_s = net.i_reg[0], net.i_shell
    assert T["enclosed"][i_b] > T["vented"][i_b] > T["fan"][i_b]
    assert T["enclosed"][i_s] > T["vented"][i_s] > T["fan"][i_s]
    # leg (femur/tibia) servos are in free air: the enclosure does not change them
    i_f = net.index("LM-femur winding")
    assert T["enclosed"][i_f] == pytest.approx(T["fan"][i_f], abs=1e-9)


def test_servo_heat_model_energy_and_copper_loss():
    net = net_for()
    I = np.full(18, 1.0)
    P = net.heat_vector(dict(servo_current_a=I, servo_v=6.0))
    pw = P[net.i_wind]
    i_m = 1.0 - net.i_idle
    tc = 1.0 + 0.00393 * (net.ambient_c - 25.0)
    assert pw[1] == pytest.approx(i_m ** 2 * net.r_w * tc, rel=1e-9)
    # total servo heat <= electrical input, and >= input minus the exported work share
    heat = net.servo_heat_w
    assert np.all(heat <= 6.0 * I + 1e-9)
    assert np.all(heat >= 6.0 * I * (1.0 - net.eta_gear * net.export) - 1e-9)
    # no current, no heat
    P0 = net.heat_vector(dict(servo_current_a=np.zeros(18)))
    assert np.allclose(P0[net.i_wind], 0.0) and np.allclose(P0[net.i_case], 0.0)


def test_statuses_latch_and_events():
    net = net_for()
    P = only(net, **{"RM-femur winding": 20.0})
    seen = []
    for _ in range(2000):
        net.step_heat(P, 1.0)
        seen.append(net.status[net.index("RM-femur winding")])
        if net.servo_failed().any():
            break
    assert "WARM" in seen and "HOT" in seen and "CRITICAL" in seen
    assert net.servo_failed()[13] and net.status[net.index("RM-femur winding")] == "FAILED"
    msgs = [m for _, lvl, m in net.events]
    assert any("RM-femur winding" in m and "FAILED" in m for m in msgs)
    # latched: cooling down keeps FAILED, and a dead winding gets no more heat
    for _ in range(100):
        net.step(dict(servo_current_a=WALK_I), 60.0)
    assert net.servo_failed()[13]
    assert net.P[net.index("RM-femur winding")] == 0.0
    net.reset()
    assert not net.failed.any() and net.events == []


def test_battery_and_regulator_status_paths():
    net = net_for()
    net.step_heat(only(net, **{"Battery (LiPo)": 6.0}), 1e6)
    assert net.battery_c() > 70.0 and net.battery_status() in ("CRITICAL", "FAILED")
    net.reset()
    net.step_heat(only(net, **{"Servo buck": 12.0}), 1e6)
    assert net.regulator_failed() == [True]
    assert net.status[net.i_reg[0]] == "FAILED"


def test_world_ambient_and_mars_convection():
    cfg = RobotConfig.default()
    assert ThermalNetwork.from_config(cfg, world="desert").ambient_c == 41.0
    assert ThermalNetwork.from_config(cfg, world="lab").ambient_c == 26.0
    earth = ThermalNetwork.from_config(cfg, ambient_c=0.0)
    mars = ThermalNetwork.from_config(cfg, world="mars", ambient_c=0.0)
    P = earth.heat_vector(dict(servo_current_a=WALK_I))
    rise_e = earth.steady_state_c(P) - earth.ambient_c
    rise_m = mars.steady_state_c(P) - mars.ambient_c
    assert np.all(rise_m >= rise_e - 1e-9) and rise_m[earth.i_shell] > rise_e[earth.i_shell]


def test_facade_spec_contract():
    from hexapod_twin.systems.actuator_db import get_profile
    cfg = RobotConfig.default()
    names = [f"{lg}-{k}" for lg in ("LF", "LM", "LR", "RF", "RM", "RR") for k in ("coxa", "femur", "tibia")]
    spec = {
        "cfg": cfg, "hardware": {}, "ambient_c": 26.0, "enclosure": "vented", "world_id": "lab", "scenario": "lab",
        "actuator": get_profile("MG995"), "joint_names": names, "joint_kind": [n.split("-")[1] for n in names],
        "joint_inside_shell": np.array([n.endswith("coxa") for n in names]),
        "regulators": [dict(name="SZBK L", kind="szbk", rail="servo L", units=1, inside_shell=True,
                            thermal=dict(model="szbk", r_scale=1.0)),
                       dict(name="SZBK R", kind="szbk", rail="servo R", units=1, inside_shell=True,
                            thermal=dict(model="szbk", r_scale=1.0)),
                       dict(name="Direct", kind="direct", rail="aux", units=1, inside_shell=False, thermal={})],
        "logic_regulator": dict(name="LM2596"), "battery": dict(name="3S", cells=3, capacity_mah=2200, mass_g=185,
                                                                 inside_shell=False),
    }
    net = ThermalNetwork(spec)
    assert net.ambient_c == 26.0 and net.enclosure == "vented"
    assert net.t_max_w == get_profile("MG995").t_max_winding_c
    inputs = {"t_s": 1.0, "ambient_c": 26.0, "servo_winding_w": np.full(18, 0.5), "servo_case_w": np.full(18, 1.5),
              "servo_current_a": WALK_I, "regulator_loss_w": [3.0, 3.0, 0.0], "logic_reg_loss_w": 0.3,
              "battery_heat_w": 1.0, "battery_current_a": 6.0, "wiring_heat_w": 0.2, "distribution_heat_w": 0.4,
              "logic_heat_w": 1.8, "fan_on": False}
    for _ in range(100):
        net.step(inputs, 1.0)
    assert len(net.regulator_temps()) == 3 and net.regulator_temps()[2] == 26.0
    assert net.regulator_failed() == [False, False, False]
    assert net.servo_winding_c().shape == (18,) and net.servo_case_c().shape == (18,)
    assert net.P[net.i_wire] == pytest.approx(0.2 + 0.5 * 0.4)
    assert net.P[net.i_mcu] + net.P[net.i_radio] + net.P[net.i_imu] == pytest.approx(1.8)
    snap = net.snapshot()
    assert isinstance(snap, list) and {"name", "group", "temp_c", "limit_c", "status", "heat_w"} <= set(snap[0])
    json.dumps(snap)
    _json.dumps(net.summary())
    assert isinstance(net.pop_events(), list) and net.pop_events() == []
    assert net.battery_status() in DB.STATUS_NAMES
    # ambient change from the inputs moves the reference, not the temperatures
    T0 = net.temps_c.copy()
    net.step(dict(inputs, ambient_c=30.0), 0.0)
    assert np.allclose(net.temps_c, T0) and net.ambient_c == 30.0


def test_parameters_have_sources():
    for k, v in DB.STATUS_LIMITS.items():
        assert v["source"], k
    for k, (c, r, src) in DB.NODE_RC.items():
        assert c > 0 and r > 0 and src, k
    for row in DB.assumptions_table():
        assert len(row) == 3 and all(row)


def test_cost_per_tick():
    net = net_for()
    inp = dict(servo_current_a=WALK_I, battery_v=11.1)
    net.step(inp, 0.02)
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        net.step(inp, 0.02)
    per_ms = (time.perf_counter() - t0) / n * 1000.0
    assert per_ms < 0.3, per_ms


# ---------------------------------------------------------------------------
# Through the façade (sim.systems): the network is the one RobotSystems uses, and the
# failure consequences fire only with couple_physics
# ---------------------------------------------------------------------------
def _systems_sim(couple: bool):
    from pathlib import Path
    from hexapod_twin.simulation import HexapodSim
    path = Path(__file__).resolve().parents[1] / "configs" / "hexapod_full_systems.json"
    if not path.exists():
        pytest.skip("configs/hexapod_full_systems.json not written yet")
    cfg = RobotConfig.load(path)
    cfg.hardware = dict(cfg.hardware, systems=True, couple_physics=couple)
    sim = HexapodSim(cfg, scenario="flat")
    if sim.systems is None:
        pytest.skip("systems façade not active")
    return sim


@pytest.mark.parametrize("couple", [False, True])
def test_facade_consequences_only_with_couple_physics(couple):
    sim = _systems_sim(couple)
    th = sim.systems.thermal
    assert isinstance(th, ThermalNetwork)
    sim.stand_up(extra_s=0.2)
    k = 13                                       # RM-femur
    th.x[th.i_wind[k]] = th.fail_c[th.i_wind[k]] + 5.0 - th.ambient_c
    sim.run(0.1)
    assert th.servo_failed()[k]
    mask = getattr(sim, "_servo_mask", None)
    cut = mask is not None and not bool(mask[k])
    assert cut == couple
    levels = [lvl for _, lvl, msg in sim.systems.events if "RM-femur" in msg]
    assert ("FAILED" in levels) == couple
    # dead buck: the servo rail goes only with coupling
    th.x[th.i_reg[0]] = 125.0 - th.ambient_c
    sim.run(0.1)
    assert th.regulator_failed()[0]
    assert sim.servo_power == (not couple)
    json.dumps(sim.systems.snapshot()["thermal"])


def test_smart_servo_overheat_shutdown_trips_on_case():
    from hexapod_twin.systems.actuator_db import get_profile
    cfg = RobotConfig.default()
    prof = get_profile("XL430-W250")
    net = ThermalNetwork.from_config(cfg, servo=prof)
    assert net.t_shutdown == prof.t_shutdown_c
    net.servo_params  # noqa: B018
    ThermalNetwork.from_config(cfg)          # hobby servo: no shutdown
    assert ThermalNetwork.from_config(cfg).t_shutdown is None
    P = only(net, **{"LF-femur case": 8.0})
    for _ in range(3000):
        net.step_heat(P, 1.0)
        if net.servo_failed()[1]:
            break
    assert net.servo_failed()[1] and not net.failed[net.i_wind[1]]
    assert net.servo_case_c()[1] >= prof.t_shutdown_c - 1e-6
    assert any("shutdown" in m for _, _, m in net.events)
    # without the latch the node reports FAILED but keeps its heat ("if it kept running")
    free = ThermalNetwork.from_config(cfg)
    free.latch = False
    free.step_heat(only(free, **{"LF-femur winding": 30.0}), 1e6)
    assert free.status[free.index("LF-femur winding")] == "FAILED" and not free.failed.any()
    assert free.first_fail is not None and free.first_fail[1] == "LF-femur winding"
