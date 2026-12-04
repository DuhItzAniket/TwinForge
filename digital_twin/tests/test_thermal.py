"""Physics sanity tests for the buck converter thermal model (hexapod_twin.thermal).

The model is an ESTIMATE (see thermal.py); these tests check that it behaves
like physics: energy balance, monotonicity, ordering of the enclosures, exact
time stepping, latching and the public API contract of SPEC_V2 section 2.1.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hexapod_twin.power import BuckThermal, BUCK_ENCLOSURES  # noqa: E402  (contract import path)
from hexapod_twin import thermal as TH  # noqa: E402

I_STAND, I_WALK, I_PEAK, I_CC = 5.4, 10.6, 13.9, 15.0
ENCS = ("enclosed", "vented", "fan")


def test_api_contract():
    for name in ENCS:
        spec = BUCK_ENCLOSURES[name]
        for key in ("r_th_k_per_w", "c_th_j_per_k", "label", "assumptions"):
            assert key in spec, (name, key)
        assert spec["r_th_k_per_w"] > 0 and spec["c_th_j_per_k"] > 0
    bt = BuckThermal(enclosure="enclosed", ambient_c=30.0)
    T = bt.step(I_WALK, 6.0, 0.02)
    assert isinstance(T, float)
    assert bt.temp_c == pytest.approx(T)
    assert bt.p_loss_w > 0 and 0 < bt.efficiency < 1
    assert bt.status in ("OK", "WARM", "HOT", "CRITICAL", "FAILED")
    assert isinstance(bt.time_to_fail_s(I_WALK, 6.0), float)
    # aliases used by the app ("Re-run with vented + fan enclosure")
    assert BuckThermal("vented+fan").enclosure == "fan"
    with pytest.raises(ValueError):
        BuckThermal("tupperware")


def test_losses_physically_sensible():
    """P_loss at 10 A is several watts (not 30 W); efficiency is 85-95 % across the working range."""
    b10 = TH.buck_losses(10.0, 11.1, 6.0)
    assert 3.0 < b10["p_loss"] < 10.0
    assert 0.85 < b10["efficiency"] < 0.95
    for i in (2.0, I_STAND, I_WALK, I_PEAK):
        eta = TH.buck_efficiency(i, 11.1, 6.0)
        assert 0.80 < eta < 0.96, (i, eta)
    # the diode conduction loss is the biggest single term at 6 V out (non-synchronous buck)
    parts = {k: b10[k] for k in ("p_fet", "p_sw", "p_diode", "p_copper", "p_fixed")}
    assert max(parts, key=parts.get) == "p_diode"
    assert sum(parts.values()) == pytest.approx(b10["p_loss"])
    # energy balance: P_in = P_out + P_loss
    assert b10["p_out"] == pytest.approx(60.0)


def test_losses_monotonic_in_current():
    i = np.linspace(0.0, I_CC, 61)
    p = TH.buck_losses(i, 11.1, 6.0)["p_loss"]
    assert np.all(np.diff(p) > 0)
    # higher input voltage -> more diode-on time and switching loss at 6 V out
    assert TH.buck_loss_w(I_WALK, 12.6, 6.0) > TH.buck_loss_w(I_WALK, 11.1, 6.0)
    # vectorised and scalar paths agree
    assert TH.buck_losses(np.array([I_WALK]), 11.1, 6.0)["p_loss"][0] == pytest.approx(TH.buck_loss_w(I_WALK))


def test_cc_limit_clamps_current_and_voltage():
    b = TH.buck_losses(20.0, 11.1, 6.0)
    assert b["i_eff"] == pytest.approx(15.0)
    assert b["v_out_eff"] == pytest.approx(6.0 * 15.0 / 20.0)
    b2 = TH.buck_losses(20.0, 11.1, 6.0, dict(cc_limit_a=20.0))
    assert b2["i_eff"] == pytest.approx(20.0) and b2["p_loss"] > b["p_loss"]


def test_unpowered_stays_at_ambient():
    """Zero power in -> exactly ambient, forever."""
    bt = BuckThermal("enclosed", ambient_c=27.0, v_in_v=0.0)
    for _ in range(100):
        bt.step(0.0, 0.0, 60.0)
    assert bt.temp_c == pytest.approx(27.0, abs=1e-9)
    assert bt.shell_c == pytest.approx(27.0, abs=1e-9)
    assert bt.p_loss_w == 0.0 and bt.status == "OK"


def test_zero_load_only_quiescent_heat():
    """Zero output current: only the quiescent loss and the logic heat; the buck stays far from any limit."""
    bt = BuckThermal("enclosed", 30.0, shell_sources=dict(p_logic_w=0.0))
    p_b, p_o, _ = bt.losses(0.0, 6.0)
    lp = TH.LOSS_PARAMS
    p_fixed = lp["p_core_w"] + lp["p_q_w"] + lp["q_g_c"] * lp["v_drive_v"] * lp["f_sw_hz"]   # + gate drive
    assert p_b == pytest.approx(p_fixed)
    assert p_o == 0.0
    t1, _ = bt.steady_state_c(0.0, 6.0)
    assert t1 == pytest.approx(30.0 + p_fixed * bt.r_eff_k_per_w)
    assert t1 < 40.0


@pytest.mark.parametrize("enc", ENCS)
def test_steady_state_energy_balance(enc):
    """Steady state = Ta + network(P); the closed shell has the textbook series form."""
    bt = BuckThermal(enc, 30.0)
    p_b, p_o, _ = bt.losses(I_WALK, 6.0)
    t1, t2 = bt.steady_state_c(I_WALK, 6.0)
    # heat balance at steady state: everything generated leaves to the room
    g1a = bt.g1a
    out = g1a * (t1 - 30.0) + bt.g2 * (t2 - 30.0)
    assert out == pytest.approx(p_b + p_o, rel=1e-9)
    if enc == "enclosed":
        assert t2 == pytest.approx(30.0 + (p_b + p_o) * bt.r2)
        assert t1 == pytest.approx(t2 + p_b * bt.r1)
        # buck alone (no other heat): T = Ta + P * (R1 + R2)
        bt0 = BuckThermal(enc, 30.0, shell_sources=dict(p_logic_w=0.0, servo_heat_frac=0.0))
        t1b, _ = bt0.steady_state_c(I_WALK, 6.0)
        assert t1b == pytest.approx(30.0 + p_b * (bt.r1 + bt.r2))
    # a long simulation converges to the steady state
    for _ in range(40):
        bt.step(I_WALK, 6.0, 600.0)
    assert bt.failed or bt.temp_c == pytest.approx(t1, abs=1e-6)
    sim = BuckThermal(enc, 30.0, t_fail_c=1e9)
    sim.step(I_WALK, 6.0, 1e6)
    assert sim.temp_c == pytest.approx(t1, abs=1e-6)
    assert sim.shell_c == pytest.approx(t2, abs=1e-6)


@pytest.mark.parametrize("enc", ENCS)
def test_heating_is_monotonic_and_bounded(enc):
    bt = BuckThermal(enc, 30.0, t_fail_c=1e9)
    t_ss, _ = bt.steady_state_c(I_WALK, 6.0)
    temps = [bt.temp_c]
    for _ in range(2400):                               # 40 min in 1 s steps
        temps.append(bt.step(I_WALK, 6.0, 1.0))
    d = np.diff(temps)
    assert np.all(d >= -1e-9)
    assert temps[-1] <= t_ss + 1e-6
    # steady state increases with current
    ss = [bt.steady_state_c(i, 6.0)[0] for i in (0.0, I_STAND, I_WALK, I_PEAK, I_CC)]
    assert np.all(np.diff(ss) > 0)
    # cooling after the load stops
    after = [bt.step(0.0, 0.0, 10.0) for _ in range(60)]
    assert np.all(np.diff(after) <= 1e-9)


@pytest.mark.parametrize("i", [I_STAND, I_WALK, I_PEAK])
def test_fan_cooler_than_vented_cooler_than_enclosed(i):
    models = {e: BuckThermal(e, 30.0, t_fail_c=1e9) for e in ENCS}
    for _ in range(120):                                # 20 min in 10 s steps
        T = {e: m.step(i, 6.0, 10.0) for e, m in models.items()}
        assert T["fan"] < T["vented"] < T["enclosed"]
    ss = {e: m.steady_state_c(i, 6.0)[0] for e, m in models.items()}
    assert ss["fan"] < ss["vented"] < ss["enclosed"]


def test_time_constants_are_minutes():
    for enc in ENCS:
        fast, slow = BuckThermal(enc).time_constants_s
        assert 60.0 < fast <= slow < 3600.0, (enc, fast, slow)
    fast, slow = BuckThermal("enclosed").time_constants_s
    assert slow > 10 * 60                              # the closed shell soaks slowly


def test_exact_integration_independent_of_step():
    a = BuckThermal("enclosed", t_fail_c=1e9)
    b = BuckThermal("enclosed", t_fail_c=1e9)
    a.step(I_WALK, 6.0, 600.0)
    for _ in range(30000):
        b.step(I_WALK, 6.0, 0.02)
    assert a.temp_c == pytest.approx(b.temp_c, abs=1e-6)
    assert a.shell_c == pytest.approx(b.shell_c, abs=1e-6)


def test_ambient_shifts_temperatures_one_to_one():
    a = BuckThermal("enclosed", 25.0)
    b = BuckThermal("enclosed", 35.0)
    for _ in range(20):
        a.step(I_WALK, 6.0, 30.0)
        b.step(I_WALK, 6.0, 30.0)
    assert b.temp_c - a.temp_c == pytest.approx(10.0)


def test_r_scale_band_orders_temperatures():
    lo, mid, hi = (BuckThermal("enclosed", 30.0, r_scale=s).steady_state_c(I_WALK)[0] for s in (0.7, 1.0, 1.3))
    assert lo < mid < hi


def test_status_levels():
    assert TH.status_for(30.0) == "OK"
    assert TH.status_for(70.5) == "WARM"
    assert TH.status_for(90.5) == "HOT"
    assert TH.status_for(110.5) == "CRITICAL"
    assert TH.status_for(TH.T_FAIL_C) == "FAILED"
    assert TH.T_FAIL_BAND_C[0] <= TH.T_FAIL_C <= TH.T_FAIL_BAND_C[1]


def test_time_to_fail_consistent_with_stepping_and_latch():
    bt = BuckThermal("enclosed", 30.0)
    ttf = bt.time_to_fail_s(I_CC, 6.0)
    assert math.isfinite(ttf) and 5 * 60 < ttf < 60 * 60
    a = BuckThermal("enclosed", 30.0)
    a.step(I_CC, 6.0, ttf - 1.0)
    assert a.status != "FAILED"
    a.step(I_CC, 6.0, 2.0)
    assert a.status == "FAILED" and a.failed
    # latched: the dead converter makes no more loss and cools down
    t_dead = a.temp_c
    a.step(I_CC, 6.0, 120.0)
    assert a.p_loss_w == 0.0 and a.temp_c < t_dead and a.status == "FAILED"
    assert a.time_to_fail_s(I_CC, 6.0) == 0.0
    a.reset()
    assert a.status == "OK" and a.temp_c == pytest.approx(30.0)
    # the fan keeps it safe at the CC limit, so there is no failure
    assert BuckThermal("fan", 30.0).time_to_fail_s(I_CC, 6.0) == math.inf
    # unreachable threshold -> inf
    assert BuckThermal("enclosed", 30.0).time_to_fail_s(0.0, 6.0) == math.inf


def test_simulate_profile_matches_stepping():
    t, i = TH.walking_session_profile(300.0, I_STAND, TH.synthetic_walk_trace(I_WALK, I_PEAK), stand_s=60.0, dt_s=0.02)
    assert len(t) == len(i) + 1
    r = TH.simulate_profile("enclosed", t, np.append(i, i[-1]), 6.0, 11.1, 30.0)
    bt = BuckThermal("enclosed", 30.0)
    for k in range(len(i)):
        bt.step(i[k], 6.0, 0.02)
    assert r["temp"][-1] == pytest.approx(bt.temp_c, abs=1e-6)
    wk = TH.synthetic_walk_trace(I_WALK, I_PEAK)
    assert wk.mean() == pytest.approx(I_WALK) and wk.max() == pytest.approx(I_PEAK)


def test_power_model_unchanged_by_additive_thermal_code():
    """PowerModel still uses its fixed 90 % efficiency (the thermal model is additive)."""
    from hexapod_twin.config import RobotConfig
    from hexapod_twin.power import PowerModel
    cfg = RobotConfig.load()
    pm = PowerModel(cfg)
    st = pm._solve(I_WALK)
    pc = cfg.power
    p_expected = (cfg.servo.supply_v * I_WALK + pc.logic_v * pc.logic_current_a) / pc.buck_efficiency
    assert st.p_batt_w == pytest.approx(p_expected)
