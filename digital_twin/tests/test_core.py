"""Acceptance tests for the hexapod digital twin core (SPEC section 3).

Run from the project root:
    digital_twin/.venv/Scripts/python.exe -m pytest digital_twin/tests -q
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402

from hexapod_twin import kinematics as K  # noqa: E402
from hexapod_twin.config import RobotConfig  # noqa: E402
from hexapod_twin.controller import Command, RobotController  # noqa: E402
from hexapod_twin.gait import GaitGenerator  # noqa: E402
from hexapod_twin.imu import SimIMU  # noqa: E402
from hexapod_twin.model_builder import build_mjcf, build_model  # noqa: E402
from hexapod_twin.pid import PID  # noqa: E402
from hexapod_twin.simulation import HexapodSim, policies, turn_step  # noqa: E402

CONFIGS = ROOT / "configs"


def cfg_default():
    return RobotConfig.load(CONFIGS / "hexapod_default.json")


def cfg_quad():
    return RobotConfig.load(CONFIGS / "quadruped_example.json")


def cfg_octo():
    return RobotConfig.load(CONFIGS / "octopod_example.json")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def test_default_config_matches_real_robot():
    c = cfg_default()
    assert (c.coxa_mm, c.femur_mm, c.tibia_mm) == (56.752, 87.632, 163.691)
    assert c.num_legs == 6 and c.dof_per_leg == 3 and c.total_mass_kg == 2.75
    legs = K.leg_layout(c)
    assert [L.name for L in legs] == ["LF", "LM", "LR", "RF", "RM", "RR"]
    exp = [(100.94, 57.112, 45), (0, 105.722, 90), (-100.94, 57.112, 135),
           (100.94, -57.112, -45), (0, -105.722, -90), (-100.94, -57.112, -135)]
    for L, (x, y, a) in zip(legs, exp):
        assert (L.x_mm, L.y_mm) == (x, y) and math.isclose(math.degrees(L.mount_rad), a)
    assert (c.stance.reach_mm, c.stance.height_mm, c.stance.sit_reach_mm, c.stance.sit_height_mm) == (60, 110, 130, 60)
    assert (c.gait.period_s, c.gait.step_height_mm, c.gait.max_stride_mm, c.gait.wz_max_dps) == (1.2, 35, 50, 20)
    assert (c.pid_heading.kp, c.pid_heading.ki, c.pid_heading.kd, c.pid_heading.i_max) == (1.2, 0.15, 0.05, 8.0)
    assert c.servo.supply_v == 6.0 and math.isclose(c.servo.stall_torque_nm(6.0), 11 * 0.0980665)
    assert math.isclose(c.servo.stall_torque_kgcm(4.8), 9.4)
    assert c.imu.comp_alpha == 0.98 and c.autonomy.speed_mm_s == 60 and c.ir.debounce == 3
    assert c.control_hz == 50 and c.physics_dt == 0.002
    assert not [i for i in c.validate() if i.level == "error"]


def test_config_roundtrip(tmp_path):
    c = cfg_octo()
    p = tmp_path / "x.json"
    c.save(p)
    c2 = RobotConfig.load(p)
    assert c2.to_dict() == c.to_dict()
    bad = RobotConfig()
    bad.num_legs = 5
    assert any(i.level == "error" for i in bad.validate())


# ---------------------------------------------------------------------------
# 1. IK / FK round trip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dof", [3, 2])
def test_ik_fk_roundtrip(dof):
    c = cfg_default()
    c.dof_per_leg = dof
    rng = np.random.default_rng(1)
    lim = np.array(c.joint_limits_deg.as_list(dof))
    worst = 0.0
    n = 0
    for L in K.leg_layout(c):
        for _ in range(300):
            a = rng.uniform(lim[:, 0], lim[:, 1])
            f, t = math.radians(a[1]), (math.radians(a[2]) if dof == 3 else 0.0)
            if c.coxa_mm + c.femur_mm * math.cos(f) + c.tibia_mm * math.sin(f + t) < 5:
                continue          # foot behind the coxa axis: not a reachable target
            if dof == 2 and a[1] < math.degrees(math.atan2(c.tibia_mm, c.femur_mm)) - 90:
                continue          # 2-DOF: below the lowest-foot femur angle the height has a 2nd solution
            p = K.fk(c, L, a)
            # reachable points only (inside the firmware's distance clamp, outward of the coxa axis)
            if dof == 3:
                lx, ly = K._to_leg_frame(L, p[0], p[1])
                r = math.hypot(lx, ly) - c.coxa_mm
                d = math.hypot(r, p[2])
                if not (abs(c.tibia_mm - c.femur_mm) + 1 < d < c.femur_mm + c.tibia_mm - 1) or math.hypot(lx, ly) < 5:
                    continue
            ang, ok = K.ik(c, L, p)
            assert ok
            worst = max(worst, float(np.max(np.abs(K.fk(c, L, ang) - p))))
            n += 1
    assert n > 1000
    assert worst < 0.01, worst


def test_ik_matches_firmware_stance():
    """Stand pose angles from the firmware formula (hand-computed)."""
    c = cfg_default()
    L = K.leg_layout(c)[1]
    a, ok = K.ik(c, L, K.neutral_foot(c, L, 60, 110))
    assert ok
    F, T = c.femur_mm, c.tibia_mm
    d = math.hypot(60, 110)
    fem = math.degrees(math.atan2(-110, 60) + math.acos((F * F + d * d - T * T) / (2 * F * d)))
    tib = math.degrees(math.acos((F * F + T * T - d * d) / (2 * F * T))) - 90
    assert np.allclose(a, [0.0, fem, tib], atol=1e-9)
    # coxa sign convention: + = forward on both sides
    for L in K.leg_layout(c):
        n = K.neutral_foot(c, L, 60, 110)
        a, _ = K.ik(c, L, n + [20, 0, 0])
        assert a[0] > 0, L.name


# ---------------------------------------------------------------------------
# 2. MuJoCo FK agrees with the analytic IK
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("loader", [cfg_quad, cfg_default, cfg_octo])
def test_mujoco_matches_ik(loader):
    c = loader()
    m, info = build_model(c, "flat", fixed_base=True)
    d = mujoco.MjData(m)
    legs = K.leg_layout(c)
    rng = np.random.default_rng(3)
    worst = 0.0
    for trial in range(25):
        targets = []
        for i, L in enumerate(legs):
            for _ in range(100):      # random reachable target near the working area
                n = K.neutral_foot(c, L, rng.uniform(30, 110), rng.uniform(70, 140))
                p = n + np.array([rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(0, 30)])
                a, ok = K.ik(c, L, p)
                if ok and K.within_limits(c, a):
                    break
            assert ok and K.within_limits(c, a)
            d.qpos[info.qpos_adr[i]] = np.radians(a)
            targets.append(p)
        mujoco.mj_kinematics(m, d)
        R = d.xmat[info.torso_body_id].reshape(3, 3)
        p0 = d.xpos[info.torso_body_id]
        for i in range(len(legs)):
            got = R.T @ (d.site_xpos[info.foot_site_id[i]] - p0) * 1000.0
            worst = max(worst, float(np.linalg.norm(got - targets[i])))
    assert worst < 1.0, worst


def test_joint_axis_signs():
    """+femur lifts the foot, +tibia moves it outward, +coxa moves it forward."""
    c = cfg_default()
    m, info = build_model(c, "flat", fixed_base=True)
    d = mujoco.MjData(m)
    legs = K.leg_layout(c)
    base = K.stance_angles(c, legs)

    def foot(i, ang):
        for k, L in enumerate(legs):
            d.qpos[info.qpos_adr[k]] = np.radians(base[k])
        d.qpos[info.qpos_adr[i]] = np.radians(ang)
        mujoco.mj_kinematics(m, d)
        return d.site_xpos[info.foot_site_id[i]].copy()
    for i, L in enumerate(legs):
        p0 = foot(i, base[i])
        u = np.array([math.cos(L.mount_rad), math.sin(L.mount_rad), 0])
        assert foot(i, base[i] + [10, 0, 0])[0] > p0[0] + 0.005          # forward
        assert foot(i, base[i] + [0, 10, 0])[2] > p0[2] + 0.005          # up
        assert np.dot(foot(i, base[i] + [0, 0, 10]) - p0, u) > 0.005    # outward


def test_ir_rays_do_not_hit_robot():
    sim = HexapodSim(cfg_default(), "flat")
    sim.stand_up()
    sim.run(3.0, policies.walk_forward())
    for k, adr in enumerate(sim.info.ir_rangefinder_adr):
        v = sim.data.sensordata[adr]
        assert v < 0 or v > sim.info.ir_range_m[k] * 1.2, v   # rangefinder: nothing close (robot excluded)
    flags, dist = sim._read_ir_raw()
    assert not any(flags)


@pytest.mark.parametrize("name", ["quadruped_example", "hexapod_default", "octopod_example"])
def test_ir_never_sees_own_body(name):
    """Regression: no robot geom may be in the IR ray mask (geom group 0 = world only).
    The femur servo boxes used to be in group 0, and the octopod's front ones blocked its IR
    beams, so it backed up forever in AUTO. Boot -> stand-up -> AUTO walk on an open floor
    must never raise a raw IR flag, for 4, 6 and 8 legs."""
    cfg = RobotConfig.load(CONFIGS / f"{name}.json")
    m, info = build_model(cfg, "flat", 0)
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        while b not in (0, info.torso_body_id):
            b = int(m.body_parentid[b])
        if b == info.torso_body_id:
            assert m.geom_group[g] != 0, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    sim = HexapodSim(cfg, "flat")
    log = sim.run(8.0, policies.autonomous())
    assert not np.any(log.irL_raw) and not np.any(log.irR_raw)
    assert not any("IR" in msg for _, msg in log.events), log.events


# ---------------------------------------------------------------------------
# firmware parity of the building blocks
# ---------------------------------------------------------------------------
def test_pid_matches_firmware_formula():
    p = PID(1.2, 0.15, 0.05, 20.0, 8.0)
    integ, prev, first = 0.0, 0.0, True
    rng = np.random.default_rng(0)
    for k in range(400):
        meas = rng.normal(0, 30)
        err = 60 - meas
        dt = 0.02
        integ = min(max(integ + 0.15 * err * dt, -8), 8)
        deriv = 0.0 if first else -(meas - prev) / dt
        first = False
        prev = meas
        ref = min(max(1.2 * err + integ + 0.05 * deriv, -20), 20)
        assert math.isclose(p.update(err, meas, dt), ref, abs_tol=1e-12)
        if k == 200:
            p.reset()
            integ, first = 0.0, True


def test_gait_matches_firmware_tripod():
    """Direct transcription of gaitUpdate() for 6 legs vs GaitGenerator."""
    c = cfg_default()
    legs = K.leg_layout(c)
    gg = GaitGenerator(c, legs)
    LEG_PHASE = [0, 0.5, 0, 0.5, 0, 0.5]
    vxF = vyF = wzF = 0.0
    lift_scale = phase = 0.0
    for k in range(300):
        vx, vy, wz = (83.3, 10.0, 12.0) if k < 200 else (0.0, 0.0, 0.0)
        dt = 0.02
        kk = dt / (0.3 + dt)
        vxF += kk * (vx - vxF); vyF += kk * (vy - vyF); wzF += kk * (wz - wzF)
        moving = abs(vxF) > 3 or abs(vyF) > 3 or abs(wzF) > 1
        lift_scale = min(max(lift_scale + (1 if moving else -1) * dt / 0.25, 0), 1)
        if moving or lift_scale > 0:
            phase = math.fmod(phase + dt / 1.2, 1.0)
        reach, height = 60.0, 110.0
        w = math.radians(wzF)
        n = [K.neutral_foot(c, L, reach, height) for L in legs]
        sx = [(vxF - w * p[1]) * 0.6 for p in n]
        sy = [(vyF + w * p[0]) * 0.6 for p in n]
        mx = max(math.hypot(a, b) for a, b in zip(sx, sy))
        sc = 50 / mx if mx > 50 else 1
        feet = gg.update(dt, vx, vy, wz, 1.0, 110.0)
        for L in range(6):
            p = math.fmod(phase + LEG_PHASE[L], 1.0)
            lift = 0.0
            if p < 0.5:
                s = p / 0.5; f = -0.5 + s; lift = 35 * lift_scale * math.sin(math.pi * s)
            else:
                s = (p - 0.5) / 0.5; f = 0.5 - s
            ref = [n[L][0] + sc * sx[L] * f, n[L][1] + sc * sy[L] * f, n[L][2] + lift]
            assert np.allclose(feet[L], ref, atol=1e-9)


def test_gait_phases_generalise():
    for loader, gtype, min_down in ((cfg_default, "ripple", 4), (cfg_default, "wave", 5), (cfg_quad, "wave", 3), (cfg_octo, "tripod", 4)):
        c = loader()
        c.gait.type = gtype
        gg = GaitGenerator(c, K.leg_layout(c))
        tl = gg.gait_timeline(1.0, 600)
        assert (~tl).sum(axis=1).min() >= min_down, (gtype, c.num_legs)
    c = cfg_default()
    off = GaitGenerator(c, K.leg_layout(c)).offsets
    assert list(off) == [0, 0.5, 0, 0.5, 0, 0.5]       # firmware LEG_PHASE


def test_imu_complementary_filter_still():
    c = cfg_default()
    imu = SimIMU(c, np.random.default_rng(0))
    still = [np.zeros(3)] * 750
    imu.calibrate(still, np.array([0, 0, 9.81]))
    for _ in range(500):
        imu.update(np.zeros(3), np.array([0, 0, 9.81]), 0.02)
    assert abs(imu.yaw) < 0.5 and abs(imu.roll) < 0.5 and abs(imu.pitch) < 0.5
    # left side up (+roll) and nose up (+pitch) give positive angles (firmware convention)
    imu2 = SimIMU(c, np.random.default_rng(0))
    imu2.calibrate(still, np.array([0, 0, 9.81]))
    s = math.sin(math.radians(10)); co = math.cos(math.radians(10))
    for _ in range(400):
        imu2.update(np.zeros(3), np.array([s * 9.81, s * 9.81, co * 9.81]), 0.02)
    assert imu2.roll > 5 and imu2.pitch > 5


# ---------------------------------------------------------------------------
# 3. Stand
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def stand_log():
    sim = HexapodSim(cfg_default(), "flat")
    lg = sim.run(8.0, policies.stand())
    return sim, lg


def test_stand(stand_log):
    sim, lg = stand_log
    t_arm = [t for t, msg in lg.events if msg.startswith("ARM")][0]
    k = int(np.argmin(np.abs(lg.t - (t_arm + 4.0))))
    h_cmd = lg.body_height_cmd[k]
    assert lg.state[k] == "ACTIVE"
    assert abs(lg.z[k] * 1000 - h_cmd) < 0.15 * h_cmd, (lg.z[k], h_cmd)
    assert abs(lg.roll_true[k]) < 5 and abs(lg.pitch_true[k]) < 5
    assert not lg.torso_ground_contact[k:].any()


# ---------------------------------------------------------------------------
# 4. Manual walk, PID on vs off
# ---------------------------------------------------------------------------
def _walk(pid_on: bool):
    sim = HexapodSim(cfg_default(), "flat")
    sim.stand_up()
    sim.set_pid_enabled(pid_on)
    t0 = sim.last_tel
    lg = sim.run(15.0, lambda t, tel: Command(ly=100, pot1=255, pot2=128, armed=True))
    h0 = math.radians(t0.heading_world)
    dx, dy = lg.x[-1] - t0.x, lg.y[-1] - t0.y
    fwd = dx * math.cos(h0) + dy * math.sin(h0)
    lat = -dx * math.sin(h0) + dy * math.cos(h0)
    return fwd, lat, lg.yaw_true[-1] - t0.yaw_true, lg


@pytest.fixture(scope="module")
def walks():
    return _walk(True), _walk(False)


def test_walk_pid_on(walks):
    (fwd, lat, yaw, lg), _ = walks
    assert fwd >= 0.6, fwd
    assert abs(yaw) < 5, yaw


def test_walk_pid_off_drifts(walks):
    (f1, l1, yaw_on, _), (f0, l0, yaw_off, _) = walks
    assert abs(yaw_off) > 8, yaw_off
    assert abs(yaw_off) > 2 * abs(yaw_on), (yaw_off, yaw_on)


# ---------------------------------------------------------------------------
# 5. Autonomous 60 deg turn
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("angle", [60.0, -60.0])
def test_auto_turn(angle):
    sim = HexapodSim(cfg_default(), "flat")
    sim.stand_up()
    lg = turn_step(sim, angle, 8.0)
    t0 = lg.t[0]
    done = [t for t, msg in lg.events if msg == "turn done"]
    assert done, lg.events
    assert done[0] - t0 < 6.0, done[0] - t0
    k = int(np.argmin(np.abs(lg.t - done[0])))
    assert abs(lg.target[k] - lg.yaw_est[k]) < 5.0


# ---------------------------------------------------------------------------
# 6. Arena autonomous run
# ---------------------------------------------------------------------------
def test_arena_autonomous():
    sim = HexapodSim(cfg_default(), "arena", seed=0)
    lg = sim.run(94.0, policies.autonomous())          # ~4 s stand-up + 90 s autonomous
    assert np.all(np.abs(lg.roll_true) < 45) and np.all(np.abs(lg.pitch_true) < 45)
    assert lg.path_len[-1] > 2.5, lg.path_len[-1]
    body = lg.body_obstacle_contacts > 0
    episodes = int(np.sum(body[1:] & ~body[:-1]) + body[0])
    assert episodes <= 1, episodes
    assert lg.manoeuvres[-1] >= 2


# ---------------------------------------------------------------------------
# 7. Quadruped / octopod
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("loader,min_dist", [(cfg_quad, 0.2), (cfg_octo, 0.5)])
def test_other_morphologies_walk(loader, min_dist):
    sim = HexapodSim(loader(), "flat")
    up = sim.stand_up()
    assert up.state[-1] == "ACTIVE"
    assert not up.torso_ground_contact[-1]
    x0 = sim.last_tel.x
    lg = sim.run(15.0, lambda t, tel: Command(ly=100, pot1=255, pot2=128, armed=True))
    assert lg.x[-1] - x0 >= min_dist, lg.x[-1] - x0
    assert np.all(np.abs(lg.roll_true) < 30)


# ---------------------------------------------------------------------------
# 8. Real-time factor, 9. standing current
# ---------------------------------------------------------------------------
def test_realtime_factor():
    sim = HexapodSim(cfg_default(), "arena")
    sim.stand_up()
    t = time.perf_counter()
    lg = sim.run(10.0, policies.walk_forward())
    rtf = 10.0 / (time.perf_counter() - t)
    assert rtf >= 3.0, rtf


def test_standing_current(stand_log):
    sim, lg = stand_log
    i = float(np.mean(lg.servo_current_a[-25:]))
    assert 1.5 <= i <= 10.0, i


# ---------------------------------------------------------------------------
# controller behaviour (firmware failsafes)
# ---------------------------------------------------------------------------
def test_link_loss_failsafe():
    sim = HexapodSim(cfg_default(), "flat")
    sim.stand_up()
    walk = Command(ly=100, pot1=255, armed=True)
    lost = Command(ly=100, pot1=255, armed=True, link=False)
    lg = sim.run(9.0, policies.sequence([(0, walk), (2, lost)]))
    t_loss = lg.t[0] + 2.0
    k1 = int(np.argmin(np.abs(lg.t - (t_loss + 1.0))))
    assert lg.state[k1] == "ACTIVE" and lg.vx_cmd[k1] == 0          # stopped, still standing
    assert any(msg.startswith("SIT_DOWN") for _, msg in lg.events)  # > 5 s -> sit
    assert lg.state[-1] in ("SIT_DOWN", "OFF")


def test_low_battery_lock():
    c = cfg_default()
    c.power.initial_soc = 0.07
    sim = HexapodSim(c, "flat")
    lg = sim.run(20.0, policies.walk_forward())
    assert "LOWBATT" in set(lg.state)


def test_autotune_smoke():
    from hexapod_twin.autotune import autotune_heading_pid
    t = time.perf_counter()
    g, h = autotune_heading_pid(cfg_default(), workers=4, max_evals=10)
    assert time.perf_counter() - t < 120
    assert len(h) >= 8 and g["cost"] <= g["baseline"]["cost"] + 1e-9
    assert all(k in g for k in ("kp", "ki", "kd"))


def test_scenarios_build():
    c = cfg_default()
    for sc in ("flat", "arena", "terrain"):
        xml = build_mjcf(c, sc)
        m = mujoco.MjModel.from_xml_string(xml)
        assert m.nu == 18
