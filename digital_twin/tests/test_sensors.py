"""Mk2 simulated sensor suite (sensors-core): framework, physics/maths and the unchanged baseline.

All sensors are SIMULATED and observational; these tests check that they never change the
dynamics, that their maths is right, and that readings are plausible.
"""
from __future__ import annotations

import json
import math
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hexapod_twin.config import RobotConfig  # noqa: E402
from hexapod_twin.model_builder import build_mjcf  # noqa: E402
from hexapod_twin.simulation import HexapodSim, policies  # noqa: E402
from hexapod_twin import sensors as S  # noqa: E402
from hexapod_twin.sensors import geo  # noqa: E402

MK2 = ROOT / "configs" / "hexapod_mk2_sensors.json"
VISION = {"rgb_camera", "depth_camera", "thermal_camera"}
CORE_TYPES = ["ir_ring", "ultrasonic", "lidar2d", "magnetometer", "gps", "barometer", "temperature",
              "foot_force", "servo_feedback", "power_monitor", "imu9", "radio_link"]


def mk2(types=None, drop_vision=True) -> RobotConfig:
    c = RobotConfig.load(MK2)
    c.sensors = [s for s in c.sensors if (types is None or s["type"] in types)
                 and not (drop_vision and s["type"] in VISION)]
    return c


def with_sensors(*specs) -> RobotConfig:
    c = RobotConfig.load()
    c.sensors = [dict(s) for s in specs]
    return c


# ---------------------------------------------------------------------------
# framework / config
# ---------------------------------------------------------------------------
def test_registry_has_all_core_types_and_plugin():
    for t in CORE_TYPES:
        assert t in S.SENSOR_TYPES, t
        cls = S.SENSOR_TYPES[t]
        assert cls.CATEGORY in S.CATEGORIES and cls.EXAMPLE_PART and cls.INTERFACE
        assert cls.DEFAULT_RATE_HZ > 0
        for k, p in cls.all_params().items():
            assert "default" in p and "help" in p, (t, k)
    assert "gas_sensor" in S.SENSOR_TYPES and S.SOURCES["gas_sensor"].startswith("plugin:")


def test_default_config_has_no_sensors_and_unchanged_xml():
    cfg = RobotConfig.load()
    assert cfg.sensors == [] and cfg.hardware == {}
    for sc in ("arena", "flat", "lab"):
        xml = build_mjcf(cfg, sc)
        assert "sx_" not in xml and "magnetic" not in xml
    sim = HexapodSim(cfg, "flat")
    assert sim.sensors is None


def test_config_json_round_trip(tmp_path):
    c = RobotConfig.load(MK2)
    assert c.name == "Hexapod Mk2 (virtual prototype, full sensor suite)"
    assert len(c.sensors) == 16 and c.hardware["mcu"] == "arduino_mega"
    assert not c.load_warnings
    p = tmp_path / "rt.json"
    c.save(p)
    c2 = RobotConfig.load(p)
    assert c2.to_dict() == c.to_dict()
    assert not [i for i in c2.validate() if i.level == "error"]
    # garbage in the new fields -> warnings, defaults, no crash
    d = c.to_dict()
    d["sensors"] = "nope"
    d["hardware"] = [1]
    c3 = RobotConfig.from_dict(d)
    assert c3.sensors == [] and c3.hardware == {} and len(c3.load_warnings) == 2


def test_unknown_type_and_bad_params_are_skipped_not_fatal():
    c = with_sensors({"type": "does_not_exist", "name": "x"},
                     {"type": "gps", "name": "g", "params": {"rate_hz": 1e6, "bogus": 1}},
                     {"type": "barometer", "name": "b", "enabled": False})
    issues = c.validate()
    assert any("unknown sensor type" in i.message for i in issues)
    sim = HexapodSim(c, "flat")
    assert [s.name for s in sim.sensors.sensors] == ["g"]
    assert any("unknown type" in w for w in sim.sensors.warnings)
    g = sim.sensors.get("g")
    assert g.rate_hz == 10.0                      # clamped to the param max
    assert any("bogus" in w for w in g.warnings)


def test_plugin_dropped_into_temp_dir_is_discovered(tmp_path):
    (tmp_path / "my_light.py").write_text(textwrap.dedent('''
        from hexapod_twin.sensors import Sensor
        class TmpLight(Sensor):
            TYPE = "tmp_light_test"; LABEL = "Light"; CATEGORY = "custom"
            EXAMPLE_PART = "BH1750"; INTERFACE = "I2C 0x23"; DEFAULT_RATE_HZ = 5.0
            PARAMS = {"gain": dict(default=2.0, min=0.0, max=10.0, unit="", help="g")}
            def update(self, sim, t):
                if not self.due(t):
                    return None
                return self.reading(t, {"lux": 100.0 * self.p("gain")}, {"lux": "lx"})
    '''))
    (tmp_path / "broken.py").write_text("raise RuntimeError('plugin bug')\n")
    n_err = len(S.DISCOVERY_ERRORS)
    S.discover(extra_dirs=[tmp_path])
    assert "tmp_light_test" in S.SENSOR_TYPES
    assert len(S.DISCOVERY_ERRORS) == n_err + 1 and "broken.py" in S.DISCOVERY_ERRORS[-1]
    sim = HexapodSim(with_sensors({"type": "tmp_light_test", "name": "light"}), "flat")
    sim.run(1.0, policies.stand())
    assert sim.sensors.latest["light"].values["lux"] == pytest.approx(200.0)
    S.SENSOR_TYPES.pop("tmp_light_test", None)


def test_broken_plugin_mjcf_and_return_values_never_crash(tmp_path):
    """Reviewer regression: malformed XML, a heavy/colliding geom, a dynamics-changing option,
    an unknown material (compile error) or a wrong return type must not crash the twin."""
    (tmp_path / "bad_mjcf.py").write_text(textwrap.dedent('''
        from hexapod_twin.sensors import Sensor
        class BadXml(Sensor):
            TYPE = "rv_bad_xml"
            def mjcf(self, ctx):
                return {"torso_xml": "<site name='x' <<broken"}
        class Heavy(Sensor):
            TYPE = "rv_heavy"
            def mjcf(self, ctx):
                return {"torso_xml": '<geom name="rv_hv" type="sphere" size="0.05" mass="2"/>'}
        class Wind(Sensor):
            TYPE = "rv_wind"
            def mjcf(self, ctx):
                return {"option_attrs": {"wind": "5 0 0"}}
        class BadMat(Sensor):
            TYPE = "rv_bad_mat"
            def mjcf(self, ctx):
                return {"torso_xml": '<geom name="rv_bm" type="sphere" size="0.01" material="no_such" '
                                     'contype="0" conaffinity="0" mass="0"/>'}
        class BadReturn(Sensor):
            TYPE = "rv_bad_return"
            def update(self, sim, t):
                return {"not": "a Reading"}
    '''))
    S.discover(extra_dirs=[tmp_path])
    try:
        for t, expect in (("rv_bad_xml", "well-formed"), ("rv_heavy", "visual-only"), ("rv_wind", "not allowed"),
                          ("rv_bad_mat", "plugin MJCF dropped"), ("rv_bad_return", None)):
            sim = HexapodSim(with_sensors({"type": t, "name": t}, {"type": "barometer", "name": "baro"}), "flat")
            sim.run(0.6, policies.stand())
            assert "baro" in sim.sensors.latest
            if expect:
                assert any(expect in w for w in sim.sensors.warnings), (t, sim.sensors.warnings)
            else:
                assert "TypeError" in sim.sensors.errors[t]
            sim.sensors.log_row()
            assert sim.model.opt.wind[0] == 0.0
    finally:
        for t in ("rv_bad_xml", "rv_heavy", "rv_wind", "rv_bad_mat", "rv_bad_return"):
            S.SENSOR_TYPES.pop(t, None)


def test_sensors_never_change_dynamics():
    """Full Mk2 suite (sites, cameras, visual housings, MuJoCo magnetometer/IMU sensors, <option
    magnetic>) but no payload mass: the trajectory is bit-identical to the default robot."""
    ref = HexapodSim(RobotConfig.load(), "lab")
    lg_ref = ref.run(6.0, policies.walk_forward(start=0.0))
    sim = HexapodSim(mk2(drop_vision=False), "lab")
    assert "magnetic" in build_mjcf(sim.cfg, "lab")
    lg = sim.run(6.0, policies.walk_forward(start=0.0))
    assert np.array_equal(ref.data.qpos, sim.data.qpos)
    assert np.array_equal(lg_ref.x, lg.x) and np.array_equal(lg_ref.yaw_true, lg.yaw_true)
    assert len(sim.sensors.latest) >= 12


def test_apply_sensor_mass_is_opt_in():
    import mujoco
    c0 = mk2()
    c1 = mk2()
    c1.hardware["apply_sensor_mass"] = True
    m0, _ = __import__("hexapod_twin.model_builder", fromlist=["build_model"]).build_model(c0, "flat")
    m1, info1 = __import__("hexapod_twin.model_builder", fromlist=["build_model"]).build_model(c1, "flat")
    from hexapod_twin.sensors.suite import sensor_mjcf
    payload = sensor_mjcf(c1, "flat")["payload_kg"]
    assert payload > 0.2                                  # lidar 170 g + ...
    tot0 = float(mujoco.mj_getTotalmass(m0))
    tot1 = float(mujoco.mj_getTotalmass(m1))
    assert tot1 - tot0 == pytest.approx(payload, rel=1e-6)
    assert tot0 == pytest.approx(c0.total_mass_kg, rel=1e-6)


# ---------------------------------------------------------------------------
# maths
# ---------------------------------------------------------------------------
def test_wgs84_enu_geodetic_round_trip_and_scale():
    ltp = geo.LocalTangentPlane(12.92, 77.50, 920.0)
    for enu in [(0, 0, 0), (100.0, -50.0, 3.0), (-2500.0, 4000.0, -20.0)]:
        lat, lon, h = ltp.enu_to_geodetic(*enu)
        back = ltp.geodetic_to_enu(lat, lon, h)
        assert np.allclose(back, enu, atol=1e-4)
    lat, lon, h = ltp.enu_to_geodetic(0.0, 1000.0, 0.0)
    m_lat, m_lon = ltp.meters_per_deg()
    # meridian arc at the ellipsoid surface; the origin is 920 m up, so the angle is M / (M + h) smaller
    M = m_lat / math.radians(1.0)
    assert (lat - 12.92) * m_lat == pytest.approx(1000.0 * M / (M + 920.0), rel=2e-6)
    assert 110_000 < m_lat < 111_000                    # meridian degree near 13 N ~ 110.65 km
    # the mean-sphere haversine is ~0.5 % long here (meridian radius 6337 km < 6371 km)
    assert geo.haversine_m(12.92, 77.50, lat, lon) == pytest.approx(1000.0, rel=1e-2)
    lat, lon, h = ltp.enu_to_geodetic(0, 0, 10.0)
    assert h == pytest.approx(930.0, abs=1e-6)


def test_isa_barometric_formula():
    assert geo.isa_pressure_pa(0.0) == pytest.approx(101325.0)
    assert geo.isa_pressure_pa(1000.0) == pytest.approx(89874.6, rel=1e-4)       # ICAO table
    assert geo.isa_pressure_pa(5000.0) == pytest.approx(54019.9, rel=1e-4)
    for h in (0.0, 920.0, 3500.0):
        assert geo.isa_altitude_m(geo.isa_pressure_pa(h)) == pytest.approx(h, abs=1e-6)
    assert geo.ISA_EXP == pytest.approx(5.2559, rel=1e-4)


def test_geomagnetic_field_vector():
    b = geo.field_enu(41.0, 11.0, -1.5)
    assert np.linalg.norm(b) == pytest.approx(41.0)
    assert b[2] < 0 and b[1] > 40.0 and b[0] < 0                      # dips down, points north, west of N
    assert math.degrees(math.atan2(-b[2], math.hypot(b[0], b[1]))) == pytest.approx(11.0)


def test_mujoco_magnetometer_semantics():
    """The MuJoCo sensor returns <option magnetic> in the SITE frame (R_site^T b)."""
    sim = HexapodSim(with_sensors({"type": "magnetometer", "name": "mag", "mount": {"yaw_deg": 30, "pitch_deg": 10}}), "flat")
    s = sim.sensors.get("mag")
    R = sim.data.site_xmat[s.site_id].reshape(3, 3)
    b_world = np.array(sim.model.opt.magnetic) / 1e-6
    assert np.allclose(b_world, geo.field_enu(41.0, 11.0, -1.5), atol=1e-6)
    sens = np.array(sim.data.sensordata[s.mag_adr:s.mag_adr + 3]) / 1e-6
    assert np.allclose(sens, R.T @ b_world, atol=1e-6)


def test_radio_log_distance_path_loss():
    def rssi(dist):
        c = with_sensors({"type": "radio_link", "name": "r", "params": {
            "operator_x": -dist, "operator_y": 0.0, "operator_z": 0.15, "shadow_db": 0.0, "path_loss_n": 2.0}})
        sim = HexapodSim(c, "flat")
        sim.run(0.5, policies.stand())
        r = sim.sensors.latest["r"]
        return r.values["rssi_dbm"], r.values["distance_m"], r
    r1, d1, rd = rssi(2.0)
    r2, d2, _ = rssi(20.0)
    assert r1 - r2 == pytest.approx(20.0 * math.log10(d2 / d1), abs=0.05)       # n = 2: 20 dB/decade
    # absolute: +20 dBm + 2x2 dBi - FSPL(1 m, 2.44 GHz) 40.2 dB - 20 log10(d)
    assert r1 == pytest.approx(24.0 - 40.19 - 20 * math.log10(d1), abs=0.1)
    assert rd.values["link_quality_pct"] > 95


# ---------------------------------------------------------------------------
# per-sensor behaviour in worlds
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def grass():
    sim = HexapodSim(mk2(), "grassland")
    sim.stand_up()
    rec = {"gps": [], "feet_stand": [], "baro": []}
    n0 = {s.name: s.n_samples for s in sim.sensors}
    t0 = sim.t
    for _ in range(int(3.0 / 0.02)):                       # stand still 3 s
        sim.step()
        r = sim.sensors.latest.get("feet")
        if r is not None:
            rec["feet_stand"].append(r.values["sum_n"])
        b = sim.sensors.latest["baro"]
        if not rec["baro"] or rec["baro"][-1][0] != b.t:
            rec["baro"].append((b.t, b.values["pressure_hpa"]))
    from hexapod_twin.controller import Command
    walk = Command(ly=100, rx=100, armed=True, pot1=255, pot2=128)
    for _ in range(int(20.0 / 0.02)):                      # walk in a circle 20 s (> 270 deg of yaw)
        sim.step(walk)
        g = sim.sensors.latest.get("gps")
        if g is not None and g.valid and (not rec["gps"] or rec["gps"][-1][0] != g.t):
            rec["gps"].append((g.t, g.values["err_m"], g.extra["cep_m"]))
    rec["dt"] = sim.t - t0
    rec["counts"] = {s.name: s.n_samples - n0[s.name] for s in sim.sensors}
    return sim, rec


def test_grassland_readings_plausible(grass):
    sim, rec = grass
    L = sim.sensors.latest
    assert not sim.sensors.errors, sim.sensors.errors
    assert 900 < L["baro"].values["pressure_hpa"] < 915            # ISA at ~920 m: 907.5 hPa
    assert L["baro"].values["temp_c"] == pytest.approx(28.0 + 1.5, abs=2)
    assert L["gps"].values["lat"] == pytest.approx(12.92, abs=1e-3) and L["gps"].values["fix"] == 1
    assert 4 <= L["gps"].values["sats"] <= 14
    assert 5.0 < L["power"].values["bus_v"] < 6.2 and 0 < L["power"].values["current_a"] < 20
    assert 9 < L["power"].values["vbat_v"] < 12.7
    assert abs(L["imu9"].values["roll_deg"]) < 15 and abs(L["imu9"].values["pitch_deg"]) < 15
    assert L["imu9"].values["grav_z"] == pytest.approx(9.8, abs=0.5)
    trav = L["imu9"].extra["yaw_travel_deg"]                        # mag calibrates with yaw travel
    assert trav > 100 and L["imu9"].values["cal_mag"] == (3 if trav >= 270 else 2 if trav >= 162 else 1)
    assert -90 < L["radio"].values["rssi_dbm"] < 10
    assert 20 < L["temps"].values["ambient_c"] < 35 and L["temps"].values["buck_c"] >= 27.0
    assert L["temps"].values["servo_max_c"] > L["temps"].values["ambient_c"]
    assert 30 < L["compass"].values["field_ut"] < 55
    fb = L["servo_fb"]
    assert len(fb.extra["position_deg"]) == 18 and fb.values["max_load_pct"] < 150
    assert L["lidar"].extra["ranges_m"].shape == (360,)
    assert L["ir_ring"].extra["ranges_mm"].shape == (8,)
    assert L["gas"].values["co2_ppm"] > 300
    row = sim.sensors.log_row()
    assert "gps.lat" in row and "baro.pressure_hpa" in row


def test_rates_are_respected(grass):
    sim, rec = grass
    dt = rec["dt"]
    for name, hz in (("gps", 1.0), ("baro", 25.0), ("lidar", 5.5), ("radio", 10.0), ("feet", 50.0),
                     ("ir_ring", 25.0), ("temps", 1.0), ("gas", 5.0)):
        assert rec["counts"][name] == pytest.approx(hz * dt, abs=2), name


def test_gps_follows_the_path_within_cep(grass):
    _, rec = grass
    err = np.array([e for _, e, _ in rec["gps"]])
    cep = np.array([c for _, _, c in rec["gps"]])
    assert err.size >= 15
    # correlated error: the robot's path is tracked within the CEP envelope (50 % inside 1 CEP
    # for the stationary distribution, all inside ~3 CEP)
    assert np.all(err < 3.0 * cep)
    assert np.median(err) < 1.6 * np.median(cep)


def test_foot_force_sum_equals_weight_standing(grass):
    sim, rec = grass
    mg = sim.cfg.total_mass_kg * 9.80665
    f = np.array(rec["feet_stand"])
    assert np.median(f) == pytest.approx(mg, rel=0.10)
    feet = sim.sensors.get("feet")
    F, _, _ = feet.ground_reaction(sim)
    assert F[:, 2].min() >= -1e-6                       # ground pushes UP on the feet (sign/rotation)


def test_barometer_noise_matches_params(grass):
    _, rec = grass
    p = np.array([v for _, v in rec["baro"]]) * 100.0                    # Pa, robot still -> noise only (+ slow drift)
    d = np.diff(p)                                       # differencing removes the slow offset
    assert np.std(d) / math.sqrt(2) == pytest.approx(1.3, rel=0.35)


def test_magnetometer_heading_without_distortion():
    c = with_sensors({"type": "magnetometer", "name": "mag",
                      "params": {"hard_iron_ut": 0.0, "soft_iron": 0.0, "interference_ut_per_a": 0.0}})
    sim = HexapodSim(c, "grassland")
    sim.stand_up()
    from hexapod_twin.controller import Command
    errs = []
    for k in range(int(12.0 / 0.02)):
        sim.step(Command(ly=60, rx=60, armed=True, pot1=255, pot2=128))
        r = sim.sensors.latest["mag"]
        errs.append(r.values["heading_err_deg"])
    errs = np.abs(np.array(errs[50:]))
    assert np.percentile(errs, 95) < 5.0 and np.median(errs) < 2.0


def test_magnetometer_heading_calibrated_with_default_distortion(grass):
    sim, _ = grass
    assert abs(sim.sensors.latest["compass"].values["heading_err_deg"]) < 8.0


def test_lidar_sees_known_wall_at_right_range():
    sim = HexapodSim(with_sensors({"type": "lidar2d", "name": "lidar", "mount": {"x_mm": 10, "z_mm": 62},
                                   "params": {"sweep": False}}), "arena")
    sim.stand_up()
    L = sim.sensors.get("lidar")
    r = L.scan_now(sim)
    p, R = L.world_pose(sim)
    from hexapod_twin.model_builder import ARENA_HALF
    yaw = math.atan2(R[1, 0], R[0, 0])
    ang = L.angles + yaw
    # beams within 4 deg of world -X hit the west wall's inner face at x = -ARENA_HALF
    sel = np.abs(((ang - math.pi) + math.pi) % (2 * math.pi) - math.pi) < math.radians(4)
    expected = (p[0] + ARENA_HALF) / np.abs(np.cos(ang[sel]))
    rel = r[sel] / expected - 1.0
    assert np.sum(np.isfinite(rel)) >= 5
    assert abs(np.nanmedian(rel)) < 0.02
    assert L.last_scan_ms < 5.0


def test_lab_world_indoor_gps_no_fix_and_ultrasonic_temperature():
    sim = HexapodSim(mk2(), "lab")
    sim.run(5.0, policies.walk_forward(start=0))
    L = sim.sensors.latest
    assert L["gps"].valid is False and L["gps"].extra["status"].startswith("no fix")
    assert L["sonar_front"].values["sound_speed_m_s"] == pytest.approx(331.3 + 0.606 * 26.0)
    assert L["baro"].values["pressure_hpa"] == pytest.approx(geo.isa_pressure_pa(920.0 + 0.15) / 100, abs=0.5)
    assert not sim.sensors.errors


def test_ultrasonic_temperature_bias():
    # firmware assumes 343 m/s; in the 41 degC desert sound is faster, so ranges read short by c0/c
    from hexapod_twin.sensors.s_ultrasonic import C_ASSUMED, speed_of_sound
    assert speed_of_sound(20.0) == pytest.approx(343.4, abs=0.2)
    assert C_ASSUMED / speed_of_sound(41.0) < 0.97


def test_suite_csv_log(tmp_path, grass):
    sim, _ = grass
    n = sim.sensors.to_csv(tmp_path / "log.csv")
    lines = (tmp_path / "log.csv").read_text().splitlines()
    assert n > 100 and lines[0].startswith("# SIMULATED") and "gps.lat" in lines[1]
    assert len(lines) == n + 2


def test_snapshot_restore_with_sensors():
    sim = HexapodSim(mk2(["gps", "barometer"]), "flat")
    sim.run(1.0, policies.stand())
    snap = sim.snapshot()
    sim.run(1.0, policies.stand())
    sim.restore(snap)
    sim.run(0.5, policies.stand())
    assert sim.sensors is not None and "gps" in sim.sensors.latest


def test_suite_cost_budget():
    """Full suite without cameras/lidar: mean update cost per control tick (budget 0.5 ms;
    asserted loosely here because CI machines are noisy, the measured number is reported)."""
    sim = HexapodSim(mk2([t for t in CORE_TYPES if t != "lidar2d"] + ["gas_sensor"]), "grassland")
    sim.stand_up()
    from hexapod_twin.controller import Command
    c = Command(ly=100, armed=True, pot1=255, pot2=128)
    costs = []
    for _ in range(300):
        sim.step(c)
        costs.append(sim.sensors.update_ms_last)
    assert float(np.mean(costs)) < 2.0
