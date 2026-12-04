"""Actuator + power-system layer (hexapod_twin.systems): datasheet profiles, latency, battery,
regulators, energy balance, coupling gates, the full-systems config and the default-path baseline."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hexapod_twin.config import KGCM_TO_NM, RobotConfig  # noqa: E402
from hexapod_twin.controller import S_ACTIVE  # noqa: E402
from hexapod_twin.power import BuckThermal, buck_losses  # noqa: E402
from hexapod_twin.simulation import HexapodSim, policies  # noqa: E402
from hexapod_twin.systems import actuator_db as adb  # noqa: E402
from hexapod_twin.systems.actuators import ActuatorModel, LatencyLine  # noqa: E402
from hexapod_twin.systems.power_system import (Battery, PowerSystem, r_cell_from_c_rating,  # noqa: E402
                                               regulator_spec, szbk_loss)
from hexapod_twin.systems.robot_systems import FallbackThermal  # noqa: E402

FULL = ROOT / "configs" / "hexapod_full_systems.json"


def full_cfg(**hw) -> RobotConfig:
    cfg = RobotConfig.load(FULL)
    cfg.hardware.update(hw)
    return cfg


@pytest.fixture(scope="module")
def walked():
    """Full-systems robot, stand up + 12 s forward walk on the flat floor."""
    sim = HexapodSim(full_cfg(), scenario="flat")
    log = sim.run(15.0, policies.walk_forward(start=3.0))
    return sim, log


# ---------------------------------------------------------------- profiles
def test_mg995_profile_reproduces_current_config_exactly():
    cfg = RobotConfig.load()
    out = adb.apply_profile(cfg, "MG995", 6.0)
    assert out.servo == cfg.servo
    assert out.to_dict() == cfg.to_dict()
    # and the hook used by HexapodSim with the full-systems config
    full = full_cfg()
    assert adb.configure_actuator(full).servo == cfg.servo


@pytest.mark.parametrize("pid", adb.BUILTIN_IDS)
def test_builtin_profiles_are_sane_and_documented(pid):
    p = adb.get_profile(pid)
    assert p.type in adb.ACTUATOR_TYPES
    assert p.sources and all(isinstance(s, str) and s for s in p.sources)
    assert len(p.stall_torque_kgcm) >= 2 and len(p.speed_s60) >= 2           # at 2+ voltages
    assert p.v_min < p.v_rated <= p.v_max
    assert p.stall_torque_nm(p.v_max) > p.stall_torque_nm(p.v_min) > 0
    assert p.no_load_speed_rad_s(p.v_max) > p.no_load_speed_rad_s(p.v_min) > 0
    assert 0.5 <= p.stall_current_a(p.v_rated) <= 4.0
    assert 40 <= p.mass_g <= 70 and len(p.dims_mm) == 3
    assert 0.5 <= p.pwm_frame_ms <= 20.0 and 0.0 < p.electronics_latency_ms <= 5.0
    assert 0.0 < p.deadband_rad() < math.radians(1.0)
    assert 90 <= p.t_max_winding_c <= 140
    s = p.summary()
    json.dumps(s)
    # apply_profile is exact at the supply voltage
    v = adb.natural_supply_v(p)
    sc = adb.apply_profile(RobotConfig(), pid, v).servo
    assert sc.stall_torque_nm(v) == pytest.approx(p.stall_torque_nm(v), rel=1e-12)
    assert sc.max_speed_rad_s(v) == pytest.approx(p.no_load_speed_rad_s(v), rel=1e-12)
    assert sc.stall_current_a == pytest.approx(p.stall_current_a(v))


def test_datasheet_anchor_values():
    g = adb.get_profile
    assert g("MG995").stall_torque_kgcm_at(6.0) == 11.0
    assert g("DS3218").stall_torque_kgcm_at(6.8) == pytest.approx(21.5)
    assert g("DS3225").stall_torque_kgcm_at(6.8) == pytest.approx(25.0)
    assert g("AX-12A").stall_torque_nm(12.0) == pytest.approx(1.5, rel=0.01)
    assert g("XL430-W250-T").stall_torque_nm(11.1) == pytest.approx(1.4, rel=0.01)
    assert g("XL430").stall_current_a(11.1) == pytest.approx(1.3)
    assert g("MG995").pwm_frame_ms == 20.0 and g("DS3218").pwm_frame_ms == pytest.approx(3.3)
    # smart servos run from the pack, hobby servos from a 6 V rail
    assert adb.natural_supply_v(g("XL430")) == pytest.approx(11.1)
    assert adb.natural_supply_v(g("DS3218")) == 6.0


def test_catalog_cross_check_when_present():
    try:
        from hexapod_twin.hardware import catalog
    except Exception:
        pytest.skip("hardware catalogue not available")
    for pid in adb.BUILTIN_IDS:
        part = catalog.get(pid)
        if part is None:
            continue
        s = part["servo"]
        p = adb.get_profile(pid)
        assert np.allclose(np.array(sorted(map(tuple, s["stall_torque_kgcm"]))), np.array(sorted(map(tuple, p.stall_torque_kgcm))), atol=0.05)
        assert part.mass_g == pytest.approx(p.mass_g)


def test_custom_and_dict_profiles():
    c = adb.get_profile({"stall_torque_nm": 2.0, "v": 7.4, "speed_s60": 0.1, "stall_current_a": 3.0})
    assert c.id == "custom" and c.stall_torque_nm(7.4) == pytest.approx(2.0)
    over = adb.get_profile({"base": "MG995", "electronics_latency_ms": 5.0})
    assert over.electronics_latency_ms == 5.0 and over.stall_torque_kgcm_at(6.0) == 11.0
    with pytest.raises(KeyError):
        adb.get_profile("no-such-servo-xyz")


def test_apply_profile_adjusts_mass():
    cfg = RobotConfig.load()
    out = adb.apply_profile(cfg, "DS3218", 6.0)
    dm = 60.0 - 55.0
    assert out.total_mass_kg == pytest.approx(cfg.total_mass_kg + 18 * dm / 1000)
    assert out.link_mass_g.coxa == pytest.approx(cfg.link_mass_g.coxa + dm)
    assert out.body_mass_kg == pytest.approx(cfg.body_mass_kg + 6 * dm / 1000)
    assert out.servo.stall_torque_nm(6.0) > 1.8 * cfg.servo.stall_torque_nm(6.0)


# ---------------------------------------------------------------- latency
def test_latency_line_gives_configured_delay():
    dt = 0.002
    line = LatencyLine(3, frame_s=0.020, delay_s=0.004, phase_s=0.010)
    line.push(np.ones(3))
    t, out = 0.0, None
    while t < 0.050:
        out = line.advance(dt).copy()
        t += dt
        if out[0] == 1.0:
            break
    # latched at the next frame boundary (10 ms) + 4 ms electronics
    assert t == pytest.approx(0.014, abs=1e-9)
    assert line.last_latency_s == pytest.approx(0.014, abs=1e-9)
    assert line.expected_latency_s == pytest.approx(0.014)


def test_latency_line_zero_order_hold_and_mean():
    dt = 0.0005
    rng = np.random.default_rng(1)
    lat = []
    for _ in range(200):
        line = LatencyLine(1, frame_s=0.020, delay_s=0.003, phase_s=float(rng.uniform(0, 0.020)))
        for _ in range(int(rng.integers(0, 40))):     # random offset between control loop and PWM clock
            line.advance(dt)
        line.push([1.0])
        while line.n_applied == 0:
            line.advance(dt)
        lat.append(line.last_latency_s)
    assert np.mean(lat) == pytest.approx(0.010 + 0.003, abs=0.0015)
    assert min(lat) >= 0.003 - 1e-9 and max(lat) <= 0.023 + dt + 1e-9
    # ZOH: commands faster than the frame are held, one value per frame
    line = LatencyLine(1, frame_s=0.020, delay_s=0.0, phase_s=0.0)
    vals = []
    for k in range(100):                              # 2 ms commands, 20 ms frame
        line.push([float(k)])
        vals.append(float(line.advance(0.002)[0]))
    assert len(set(vals)) <= 11


def test_deadband_holds_small_moves():
    line = LatencyLine(2, frame_s=0.002, delay_s=0.0, phase_s=0.0, deadband_rad=math.radians(0.3))
    line.push([math.radians(0.2), math.radians(1.0)])
    out = line.advance(0.002)
    assert out[0] == 0.0 and out[1] == pytest.approx(math.radians(1.0))


def test_in_sim_latency_matches_pwm_frame(walked):
    sim, _ = walked
    act = sim.systems.actuators
    assert sim.servos.cmd_filter is act.line
    assert act.frame_ms == pytest.approx(20.0)                 # PCA9685 at 50 Hz as built
    exp = act.line.expected_latency_s                          # 10 ms + 3 ms
    assert exp == pytest.approx(0.013)
    dt = sim.cfg.physics_dt
    assert exp - 1e-9 <= act.line.last_latency_s <= exp + dt + 1e-9


# ---------------------------------------------------------------- battery
def test_battery_resistance_from_c_rating():
    r80 = r_cell_from_c_rating(2200, 80)
    r25 = r_cell_from_c_rating(2200, 25)
    assert 5.0 <= r80 <= 8.0                   # the documented 3S 2200 80C anchor
    assert 10.0 <= r25 <= 14.0
    assert r_cell_from_c_rating(5000, 30) < r_cell_from_c_rating(2200, 30)
    cs = [r_cell_from_c_rating(2200, c) for c in (20, 30, 50, 80, 120)]
    assert all(a > b for a, b in zip(cs, cs[1:]))


def test_battery_sag_vs_c_rating_and_default_path():
    cfg = RobotConfig.load()
    b25 = Battery(cfg, dict(cells=3, capacity_mah=2200, c_rating=25))
    b80 = Battery(cfg, dict(cells=3, capacity_mah=2200, c_rating=80))
    i25, v25 = b25.solve(250.0)
    i80, v80 = b80.solve(250.0)
    assert v80 > v25 and i80 < i25
    sag25, sag80 = b25.ocv() - v25, b80.ocv() - v80
    assert sag25 / sag80 == pytest.approx((b25.r_pack25 + b25.r_wiring) / (b80.r_pack25 + b80.r_wiring), rel=0.05)
    assert b80.i_cont == pytest.approx(176.0) and b25.i_cont == pytest.approx(55.0)
    # cold pack: higher resistance
    b80.temp_c = 0.0
    assert b80.r_pack() > 1.5 * b80.r_pack25
    # default path keeps PowerConfig.internal_resistance_ohm exactly
    bd = Battery(cfg, None)
    assert bd.r_pack() + bd.r_wiring == pytest.approx(cfg.power.internal_resistance_ohm, abs=1e-15)
    bd.temp_c = -10.0
    assert bd.r_pack() + bd.r_wiring == pytest.approx(cfg.power.internal_resistance_ohm, abs=1e-15)


def test_battery_current_warnings():
    cfg = RobotConfig.load()
    ps = PowerSystem(cfg, {"battery": {"cells": 3, "capacity_mah": 1000, "c_rating": 10}}, _legs(cfg))
    ps.step(np.full(18, 1.0), 0.02)           # 18 A -> ~10 A battery = 10C: OK
    assert not [e for e in ps.pop_events() if "Battery" in e[1]]
    big = RobotConfig.load()
    big.power.buck_limit_a = 100.0
    ps = PowerSystem(big, {"battery": {"cells": 3, "capacity_mah": 1000, "c_rating": 10},
                           "regulator": {"id": "szbk_20a", "cc_limit_a": 100.0}}, _legs(big))
    ps.step(np.full(18, 2.4), 0.02)           # 43 A at 6 V -> ~26 A battery > 10 A continuous
    ev = ps.pop_events()
    assert any(lvl == "WARN" and "continuous rating" in m and "Battery" in m for lvl, m in ev)


def _legs(cfg):
    from hexapod_twin.kinematics import leg_layout
    return leg_layout(cfg)


# ---------------------------------------------------------------- regulators
def test_szbk_fast_path_equals_buck_thermal_model():
    for i in np.linspace(0.0, 22.0, 45):
        for vin in (9.9, 11.1, 12.6, 16.8):
            for vout in (5.0, 6.0, 7.4):
                ref = buck_losses(float(i), vin, vout)
                got = szbk_loss(float(i), vin, vout)
                assert got[0] == pytest.approx(ref["p_loss"], rel=1e-12, abs=1e-12)
                assert got[1] == pytest.approx(ref["p_out"], rel=1e-12, abs=1e-12)
                assert got[4] == pytest.approx(ref["efficiency"], rel=1e-12, abs=1e-12)


def test_regulator_efficiency_consistent_with_buck_thermal():
    cfg = RobotConfig.load()
    ps = PowerSystem(cfg, {"regulator": "SZBK 20A"}, _legs(cfg))
    reg = ps.regulators[0]
    bt = BuckThermal("enclosed")
    for i in (2.0, 5.4, 10.6, 13.9, 17.0):           # incl. the CC clamp above 15 A
        reg.operate(i, 11.1)
        p_buck, _, b = bt.losses(i, 6.0, 11.1)
        assert reg.loss_w == pytest.approx(p_buck, rel=1e-12)
        assert reg.eff == pytest.approx(b["efficiency"], rel=1e-12)
    reg.operate(17.0, 11.1)
    assert reg.limited and reg.v_out < 6.0 and reg.i_out == pytest.approx(15.0)


def test_generic_regulators_and_dropout():
    cfg = RobotConfig.load()
    for key in ("XL4016", "Hobbywing UBEC", "Castle BEC", "LM2596"):
        spec = regulator_spec(key)
        ps = PowerSystem(cfg, {"regulator": spec}, _legs(cfg))
        r = ps.regulators[0]
        i_ref = 0.5 * r.continuous_a
        r.operate(i_ref, 11.1)
        assert r.eff == pytest.approx(spec["efficiency_typ"], abs=0.01)
        r.operate(r.peak_a * 1.5, 11.1)
        assert r.limited and r.v_out < r.v_set
    ps = PowerSystem(cfg, {"regulator": "SZBK"}, _legs(cfg))
    r = ps.regulators[0]
    r.operate(5.0, 6.2)                              # nearly flat pack: dropout limits the output
    assert r.v_out <= 6.2 - 0.6 + 1e-9


def test_split_regulators_per_side():
    cfg = RobotConfig.load()
    one = PowerSystem(cfg, {"regulator": "SZBK 20A"}, _legs(cfg))
    two = PowerSystem(cfg, {"regulator": "2x SZBK"}, _legs(cfg))
    assert len(two.regulators) == 2
    assert two.rail_joints(0).tolist() == [True] * 9 + [False] * 9          # left legs on PCA 0x40
    I = np.full(18, 0.6)
    one.step(I, 0.02)
    two.step(I, 0.02)
    assert two.regulators[0].i_out == pytest.approx(5.4) and two.regulators[1].i_out == pytest.approx(5.4)
    assert sum(r.loss_w for r in two.regulators) < one.regulators[0].loss_w


# ---------------------------------------------------------------- energy, snapshot, perf
def test_energy_balance_within_one_percent(walked):
    sim, _ = walked
    eb = sim.systems.power.energy_balance()
    assert eb["chemical"] > 0.1                                 # Wh over 15 s
    assert eb["rel_error"] < 0.01
    tree = sim.systems.snapshot()["power"]
    b = tree["battery"]
    out = (tree["loads"]["servos_w"] + tree["loads"]["logic_w"] + sum(tree["losses"].values()))
    assert b["ocv"] * b["i"] == pytest.approx(out, rel=0.01)    # instantaneous tree closes too
    # actuator side: electrical = heat + mechanical output - absorbed work
    e = sim.systems.actuators.energy_j
    assert e["electrical"] == pytest.approx(e["heat"] + e["mechanical_out"] - e["absorbed"], rel=0.01)
    # the servo energy the power system delivered = what the actuators drew (within the rounding)
    assert e["electrical"] / 3600 == pytest.approx(eb["servo_delivered"], rel=0.01)


def test_snapshot_is_json_and_complete(walked):
    sim, _ = walked
    s = sim.systems.snapshot()
    json.dumps(s)
    for k in ("t", "actuator", "joints", "actuator_totals", "power", "thermal", "events", "perf_ms"):
        assert k in s
    j = s["joints"][0]
    for k in ("name", "cmd_deg", "pos_deg", "err_deg", "torque_nm", "torque_pct_available", "current_a", "power_w",
              "temp_c", "saturated", "latency_ms"):
        assert k in j
    assert len(s["joints"]) == 18
    p = s["power"]
    for k in ("battery", "regulators", "rails", "loads"):
        assert k in p
    for k in ("v", "i", "p", "soc", "temp_c"):
        assert k in p["battery"]
    for k in ("name", "vin", "vout", "iout", "eff", "loss_w", "limited", "temp_c"):
        assert k in p["regulators"][0]
    assert s["thermal"] and all({"name", "temp_c", "status"} <= set(n) for n in s["thermal"])


def test_walking_numbers_plausible(walked):
    sim, log = walked
    walk = log.servo_current_a[-300:]
    assert 7.0 < walk.mean() < 14.0                              # twin: ~10.6 A walking
    tree = sim.systems.power.tree()
    assert 0.85 < tree["regulators"][0]["eff"] < 0.95
    assert 10.0 < tree["battery"]["v"] < 12.6
    tot = sim.systems.actuators.totals()
    assert 0 < tot["max_torque_pct"] <= 100.0 + 1e-6
    temps = sim.systems.thermal.servo_winding_c()
    assert np.all(temps > sim.systems.ambient_c - 1e-6) and np.all(temps < 80.0)


def test_systems_cost_within_budget(walked):
    sim, _ = walked
    # budget 0.4 ms per control tick; a looser bound keeps the test robust on a busy machine
    assert 0.0 < sim.systems.perf_ms < 0.8, sim.systems.perf_ms


def test_snapshot_restore_with_systems():
    sim = HexapodSim(full_cfg(), scenario="flat")
    sim.stand_up()
    snap = sim.snapshot()
    a = sim.run(1.0, policies.walk_forward())
    soc_a = sim.systems.power.battery.soc
    sim.restore(snap)
    assert sim.servos.cmd_filter is sim.systems.actuators.line
    assert sim.systems.sim is sim
    b = sim.run(1.0, policies.walk_forward())
    assert b.x[-1] == pytest.approx(a.x[-1], abs=1e-9)
    assert sim.systems.power.battery.soc == pytest.approx(soc_a, abs=1e-12)


# ---------------------------------------------------------------- gates and consequences
def test_default_config_has_no_systems_and_is_untouched():
    cfg = RobotConfig.load()
    assert not cfg.hardware.get("systems")
    sim = HexapodSim(cfg, scenario="flat")
    assert sim.systems is None and sim.servos.cmd_filter is None and sim._servo_mask is None
    lg1 = sim.run(3.0, policies.stand())
    # hardware entries without "systems" change nothing
    cfg2 = RobotConfig.load()
    cfg2.hardware = {"systems": False, "actuator": "DS3218", "battery": "3S 2200 80C", "couple_physics": True}
    sim2 = HexapodSim(cfg2, scenario="flat")
    assert sim2.systems is None and sim2.cfg.servo == cfg.servo
    lg2 = sim2.run(3.0, policies.stand())
    assert np.array_equal(sim.data.qpos, sim2.data.qpos)
    assert np.array_equal(lg1.servo_current_a, lg2.servo_current_a)


def _force_fail(sim, joint=None, regulator=None):
    th = sim.systems.thermal
    if joint is not None:
        f = np.zeros(18, bool)
        f[joint] = True
        th.servo_failed = lambda: f.copy()
    if regulator is not None:
        th.regulator_failed = lambda: [True]


@pytest.mark.parametrize("couple", [False, True])
def test_consequences_fire_only_with_couple_physics(couple):
    sim = HexapodSim(full_cfg(couple_physics=couple), scenario="flat")
    sim.stand_up()
    _force_fail(sim, joint=4)
    sim.run(0.2, policies.stand())
    act = sim.info.act_flat
    if couple:
        assert sim._servo_mask is not None and not sim._servo_mask[4]
        assert sim.model.actuator_gainprm[act[4], 0] == 0.0
        assert any(lvl == "FAILED" and "burnt out" in m for _, lvl, m in sim.systems.events)
    else:
        assert sim._servo_mask is None
        assert sim.model.actuator_gainprm[act[4], 0] > 0.0
        assert any(lvl == "WARN" and "would burn out" in m for _, lvl, m in sim.systems.events)
    _force_fail(sim, regulator=0)
    tel = sim.run(0.5, policies.stand())
    if couple:
        assert not sim.servo_power and tel.servo_current_a[-1] == 0.0
        assert any(lvl == "FAILED" and "rail lost" in m for _, lvl, m in sim.systems.events)
    else:
        assert sim.servo_power and tel.servo_current_a[-1] > 1.0
    # reset = fresh robot
    sim.reset()
    assert sim.servo_power and sim._servo_mask is None
    assert np.allclose(sim.model.actuator_forcerange[act, 1], sim.info.forcerange)


def test_voltage_coupling_scales_torque_limit(walked):
    sim, _ = walked
    act = sim.systems.actuators
    v = sim.systems.power.joint_voltage
    assert np.all(v < sim.cfg.servo.supply_v)                    # distribution drop while walking
    fr = sim.model.actuator_forcerange[sim.info.act_flat, 1]
    assert np.all(fr < sim.info.forcerange + 1e-12) and np.all(fr > 0.8 * sim.info.forcerange)
    k_hot = ActuatorModel.temp_derate(np.array([25.0, 120.0]))
    assert k_hot[0] == 1.0 and 0.55 < k_hot[1] < 0.75


def test_fallback_thermal_steady_state():
    sim = HexapodSim(full_cfg(couple_physics=False), scenario="flat")
    spec = sim.systems.thermal_spec()
    fb = FallbackThermal(spec)
    pw, pc = np.full(18, 1.0), np.full(18, 0.5)
    inp = dict(ambient_c=30.0, servo_winding_w=pw, servo_case_w=pc, regulator_loss_w=[0.0], regulator_pout_w=[0.0],
               battery_heat_w=0.0)
    for _ in range(40):
        fb.step(inp, 600.0)
    tp = spec["actuator"].thermal_params()
    outside = ~spec["joint_inside_shell"]
    exp = 30.0 + pw * (tp["r_th_winding_case"] + tp["r_th_case_amb"]) + pc * tp["r_th_case_amb"]
    assert np.allclose(fb.servo_winding_c()[outside], exp[outside], atol=0.05)
    json.dumps(fb.snapshot())


# ---------------------------------------------------------------- other actuators / worlds / AUTO
def test_smart_servo_runs_from_the_pack():
    sim = HexapodSim(full_cfg(actuator="XL430", regulator="direct"), scenario="flat")
    assert sim.cfg.servo.supply_v == pytest.approx(11.1)
    assert sim.systems.power.regulators[0].kind == "direct"
    # a bus servo is not behind the PCA9685: no 20 ms PWM frame, its own ~1 ms bus/loop period applies
    assert sim.systems.actuators.frame_ms == pytest.approx(1.0)
    assert sim.systems.actuators.line.expected_latency_s < 0.002
    lg = sim.stand_up()
    assert lg.state_id[-1] == S_ACTIVE
    tree = sim.systems.power.tree()
    assert tree["rails"][0]["v"] == pytest.approx(tree["battery"]["v"], abs=0.05)   # previous-tick pack voltage


@pytest.mark.parametrize("world", ["grassland", "lab"])
def test_full_systems_config_walks_15s(world):
    sim = HexapodSim(full_cfg(), scenario=world)
    log = sim.run(15.0, policies.walk_forward(start=2.0))
    assert log.state_id[-1] == S_ACTIVE
    assert log.path_len[-1] > 0.4
    assert not log.torso_ground_contact[-1]
    assert sim.systems.power.energy_balance()["rel_error"] < 0.01
    assert all(lvl != "FAILED" for _, lvl, _ in sim.systems.events)


def test_full_systems_config_auto_works():
    sim = HexapodSim(full_cfg(), scenario="lab")
    log = sim.run(40.0, policies.autonomous())
    assert log.state_id[-1] == S_ACTIVE
    assert set(log.mode[-500:]) == {"AUTO"}
    assert log.path_len[-1] > 0.8
    assert log.manoeuvres[-1] >= 1                 # the IR avoidance machine turned at least once
    assert not log.torso_ground_contact[-1]


def test_actuator_trial_compares_on_this_robot():
    from hexapod_twin.systems.robot_systems import actuator_trial
    cfg = full_cfg()
    mg = actuator_trial(cfg, "MG995", stand_s=1.5, walk_s=3.0)
    ds = actuator_trial(cfg, "DS3218", stand_s=1.5, walk_s=3.0)
    xl = actuator_trial(cfg, "XL430", stand_s=1.5, walk_s=3.0)
    json.dumps([mg, ds, xl])
    assert ds["stance_torque_margin"] > mg["stance_torque_margin"] > 0.0
    assert xl["regulator"] == "direct from battery" and xl["supply_v"] == pytest.approx(11.1)
    assert mg["latency_expected_ms"] == pytest.approx(13.0)
    for r in (mg, ds, xl):
        assert r["walk_current_a"] > 2.0 and r["rail_power_w"] > 10.0
