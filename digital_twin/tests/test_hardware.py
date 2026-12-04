"""Hardware catalogue, validator and BOM (Mk2 concept test bench)."""
import copy
import json

import pytest

from hexapod_twin.config import RobotConfig
from hexapod_twin.hardware import (AS_BUILT_HARDWARE, FAIL, MK2_RECOMMENDED_HARDWARE, PASS, PRESETS, WARN, build_bom,
                                   catalog, hardware_report, mk2_sensor_specs, preset, validate_hardware)
from hexapod_twin.hardware import validate as V

SPEC_SENSOR_TYPES = ["ir_ring", "ultrasonic", "lidar2d", "magnetometer", "gps", "barometer", "temperature",
                     "foot_force", "servo_feedback", "power_monitor", "imu9", "radio_link", "rgb_camera",
                     "depth_camera", "thermal_camera", "gas_sensor"]


def _levels(checks, area_prefix):
    return [c for c in checks if c.area.startswith(area_prefix)]


def _mk2_on_mega():
    hw, sens = preset("mk2_on_mega")
    return validate_hardware(None, hw, sens)


# ---------------------------------------------------------------- catalogue
def test_catalog_structure():
    assert catalog.check_catalog() == []
    ids = [p.id for p in catalog.parts()]
    assert len(ids) == len(set(ids))
    for cat, n in (("servo", 6), ("regulator", 6), ("battery", 4), ("mcu", 4), ("radio", 3)):
        assert len(catalog.by_category(cat)) >= n, cat
    for t in SPEC_SENSOR_TYPES:
        assert catalog.part_for_sensor(t) is not None, t
    for pid in ("pca9685", "mpu6050", "fc51", "szbk_20a", "szbk_20a_x2", "xl4016_8a", "hobbywing_ubec_10a",
                "castle_bec_20a", "lm2596", "arduino_mega", "esp32_s3", "teensy41", "rpi4", "rpi_pico",
                "nrf24_pa_lna", "esp_now", "lora_sx1278", "mg995", "mg996r", "ds3218", "ds3225", "ax12a", "xl430_w250"):
        assert catalog.get(pid) is not None, pid
    assert "approx" in json.dumps(catalog.meta()).lower()


def test_catalog_lookup_and_addresses():
    assert catalog.get("INA219").id == "ina219"
    assert catalog.get("Mega 2560").id == "arduino_mega"
    assert catalog.get("nope") is None and catalog.get(None) is None
    ina = catalog.get("ina219")
    assert ina.i2c_default == 0x40 and 0x44 in ina.i2c_options
    assert catalog.get("pca9685").i2c_default == 0x40
    assert catalog.get("mpu6050").i2c_default == 0x68
    assert catalog.part_for_sensor("gps", {"rtk": True}).id == "zed_f9p"


def test_servo_config_from_catalog():
    cfg = RobotConfig.default()
    sc = catalog.servo_config("mg995", 6.0, base=cfg.servo)
    assert sc.stall_torque_nm() == pytest.approx(cfg.servo.stall_torque_nm(), rel=1e-6)
    assert sc.max_speed_rad_s() == pytest.approx(cfg.servo.max_speed_rad_s(), rel=1e-3)
    ds = catalog.servo_config("ds3218", 6.0)
    assert 19.0 < ds.stall_torque_kgcm(6.0) < 21.5
    xl = catalog.servo_config("xl430_w250", 11.1)
    assert xl.stall_torque_nm() == pytest.approx(1.4, abs=0.02)        # datasheet: 1.4 N·m at 11.1 V


# ---------------------------------------------------------------- validator: the Mk2 on the as-built electronics
def test_ina219_pca9685_conflict_with_strap_fix():
    checks = _mk2_on_mega()
    c = [c for c in checks if c.level == FAIL and "0x40" in c.message and "INA219" in c.message]
    assert c, [x.message for x in checks]
    assert "PCA9685" in c[0].message
    assert "0x44" in c[0].fix


def test_lidar_and_cameras_on_mega_fail_with_coprocessor_suggestion():
    checks = _mk2_on_mega()
    comp = [c for c in _levels(checks, "Compute (Mega)") if c.level == FAIL]
    assert comp
    assert "co-processor" in comp[0].fix and ("ESP32-S3" in comp[0].fix and "Raspberry Pi" in comp[0].fix)
    assert "RPLIDAR" in comp[0].message and "Pi Camera" in comp[0].message


def test_radio_3v3_warning():
    checks = _mk2_on_mega()
    r = [c for c in _levels(checks, "Radio") if c.level == WARN]
    assert r and "3.3 V" in r[0].message and "adapter" in r[0].fix


def test_szbk_thermal_enclosed():
    checks = _mk2_on_mega()
    t = _levels(checks, "Buck thermal")
    assert t and t[0].level in (WARN, FAIL)
    assert "°C" in t[0].message
    # the as-built robot: the model predicts the real failure (walking in the closed shell)
    t0 = _levels(validate_hardware(RobotConfig.default()), "Buck thermal")
    assert t0[0].level == FAIL
    # 2x SZBK still enclosed: better, but not cool
    hw = dict(AS_BUILT_HARDWARE, regulator="szbk_20a_x2")
    t2 = _levels(validate_hardware(RobotConfig.default(), hw, []), "Buck thermal")
    assert t2[0].level == WARN


def test_uart_gps_plus_lidar_on_mega():
    checks = _mk2_on_mega()
    u = _levels(checks, "UART (Mega)")
    assert u and u[0].level in (WARN, FAIL)
    assert "gps" in u[0].message.lower() and "lidar" in u[0].message.lower()
    assert "3 spare" in u[0].message
    # one more UART user -> FAIL
    hw, sens = preset("mk2_on_mega")
    sens = sens + [dict(type="gps", name="gps2"), dict(type="gps", name="gps3")]
    u2 = _levels(validate_hardware(None, hw, sens), "UART (Mega)")
    assert u2[0].level == FAIL


def test_other_real_issues_found():
    checks = _mk2_on_mega()
    msgs = " ".join(c.message for c in checks)
    assert any(c.level == FAIL and c.area.startswith("Pins") and "Analog" in c.message for c in checks)
    assert any(c.level == FAIL and c.area.startswith("Logic power") for c in checks)
    assert "Bus load" in msgs and "Pull-ups" in msgs


# ---------------------------------------------------------------- sensible configs pass
def test_mk2_recommended_passes():
    hw, sens = preset("mk2_recommended")
    rep = hardware_report(None, hw, sens)
    assert rep.summary["n_fail"] == 0, [c.message for c in rep.checks if c.level == FAIL]
    assert rep.verdict in (PASS, WARN)
    assert MK2_RECOMMENDED_HARDWARE["i2c_addresses"]["power_monitor"] == "0x44"
    # INA219 really sits at 0x44 and the lidar / cameras on the co-processor
    items = {it.sensor_type: it for it in rep.build.items if it.sensor_type}
    assert items["power_monitor"].addrs == [0x44]
    assert items["lidar2d"].host == "coprocessor" and items["depth_camera"].host == "coprocessor"


def test_sensible_as_built_variants_pass():
    cfg = RobotConfig.default()
    hw = dict(AS_BUILT_HARDWARE, enclosure="fan", radio_adapter=True)
    checks = validate_hardware(cfg, hw, [])
    assert not [c for c in checks if c.level == FAIL], [c.message for c in checks if c.level == FAIL]
    # an ESP32-S3 co-processor handles lidar + thermal camera
    hw2 = dict(hw, coprocessor="esp32_s3", sensor_regulator="xl4015_5v", regulator="szbk_20a_x2")
    sens = [dict(type="lidar2d", name="lidar"), dict(type="thermal_camera", name="th"), dict(type="gps", name="gps")]
    checks2 = validate_hardware(cfg, hw2, sens)
    assert not [c for c in checks2 if c.level == FAIL], [c.message for c in checks2 if c.level == FAIL]


def test_validator_reads_cfg_fields_and_json(tmp_path):
    hw, sens = preset("mk2_on_mega")
    cfg = RobotConfig.default()
    cfg.hardware, cfg.sensors = copy.deepcopy(hw), copy.deepcopy(sens)
    before = json.dumps(cfg.to_dict(), sort_keys=True, default=str)
    a = [c.as_dict() for c in validate_hardware(cfg)]
    assert json.dumps(cfg.to_dict(), sort_keys=True, default=str) == before       # never mutates the config
    d = cfg.to_dict()
    d["hardware"], d["sensors"] = hw, sens
    p = tmp_path / "c.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    b = [c.as_dict() for c in validate_hardware(str(p))]
    assert [x["message"] for x in a] == [x["message"] for x in b]


def test_mk2_config_file_flags_conflict():
    specs = mk2_sensor_specs()
    assert len(specs) >= 15
    if V.MK2_CONFIG_PATH.exists():
        cfg = RobotConfig.load(V.MK2_CONFIG_PATH)
        checks = validate_hardware(cfg)
        assert any(c.level == FAIL and "INA219" in c.message and "0x40" in c.message for c in checks)


def test_unknown_parts_and_types_never_crash(monkeypatch):
    hw = dict(AS_BUILT_HARDWARE, mcu="nonexistent_board", radio="weird radio")
    sens = [dict(type="does_not_exist", name="x"), dict(type="gps", name="g", part="bogus")]
    checks = validate_hardware(None, hw, sens)
    assert any(c.area == "Catalogue" for c in checks)
    assert any("does_not_exist" in c.message for c in checks)
    # the sensors package missing: the catalogue alone still covers the built-in types
    monkeypatch.setitem(V._SENSOR_TYPES_CACHE, "v", {})
    hw2, sens2 = preset("mk2_on_mega")
    assert any("INA219" in c.message for c in validate_hardware(None, hw2, sens2))


def test_plugin_type_uses_class_attributes(monkeypatch):
    class Fake:
        TYPE = "lux_meter"; LABEL = "Lux"; EXAMPLE_PART = "BH1750"; INTERFACE = "I2C 0x23"
        MASS_G = 1.0; CURRENT_MA = 0.2; DEFAULT_RATE_HZ = 5.0
    monkeypatch.setitem(V._SENSOR_TYPES_CACHE, "v", {"lux_meter": Fake})
    b = V.resolve_build(None, AS_BUILT_HARDWARE, [dict(type="lux_meter", name="lux")])
    it = [i for i in b.items if i.sensor_type == "lux_meter"][0]
    assert it.part.name == "BH1750" and it.addrs == [0x23]


def test_presets_and_speed():
    import time
    for name in PRESETS:
        hw, sens = preset(name)
        t = time.perf_counter()
        rep = hardware_report(None, hw, sens)
        assert time.perf_counter() - t < 1.0
        assert rep.summary["n_pass"] > 0
        md = rep.to_markdown()
        assert "Verdict" in md and "approx" in md


# ---------------------------------------------------------------- BOM
def test_bom_totals_and_exports(tmp_path):
    hw, sens = preset("mk2_recommended")
    bom = build_bom(None, hw, sens)
    t = bom.totals
    assert t["price_inr"] == pytest.approx(sum(r.price_inr for r in bom.rows))
    assert t["mass_g"] == pytest.approx(sum(r.mass_g for r in bom.rows))
    assert {r.section for r in bom.rows} == {"As built", "Mk2"}
    pca = [r for r in bom.rows if r.part_id == "pca9685"][0]
    assert pca.qty == 2 and "0x40/0x41" in pca.interface
    ina = [r for r in bom.rows if r.part_id == "ina219"][0]
    assert "0x44" in ina.interface
    md = bom.to_markdown()
    assert "Total" in md and "approx" in md
    csv_text = bom.to_csv(tmp_path / "bom.csv")
    assert (tmp_path / "bom.csv").exists() and csv_text.splitlines()[0].startswith("section,")
    assert csv_text.strip().splitlines()[-1].startswith("TOTAL")
    as_built = build_bom(RobotConfig.default(), AS_BUILT_HARDWARE, [])
    assert {r.section for r in as_built.rows} == {"As built"}
    assert [r for r in as_built.rows if r.part_id == "mg995"][0].qty == 18


# ---------------------------------------------------------------- Studio tab (standalone frame)
def test_hardware_tab_builds_headless():
    ctk = pytest.importorskip("customtkinter")
    try:
        root = ctk.CTk()
    except Exception as ex:                      # no display
        pytest.skip(f"no Tk display: {ex}")
    try:
        root.withdraw()
        from hexapod_twin.studio.hardware_tab import HardwareSensorsTab
        got = {}
        cfg = RobotConfig.default()
        tab = HardwareSensorsTab(root, lambda: cfg, lambda c: got.__setitem__("cfg", c))
        tab.pack()
        tab._on_preset(PRESETS["mk2_on_mega"]["label"])
        tab._revalidate_now()
        assert tab.report.verdict == FAIL
        assert "cfg" in got and len(got["cfg"].sensors) >= 15
        tab._on_preset(PRESETS["mk2_recommended"]["label"])
        tab._revalidate_now()
        assert tab.report.summary["n_fail"] == 0
        n = len(tab.sensors)
        tab.add_sensor("ultrasonic")
        assert len(tab.sensors) == n + 1
        tab.remove_sensor()
        assert len(tab.sensors) == n
        p = tab.write_lab_config()
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d["hardware"]["coprocessor"] == "rpi4" and len(d["sensors"]) == n
        p.unlink()
        tab.set_view("report")
        tab.set_view("editor")
        assert RobotConfig.default().to_dict() == cfg.to_dict()            # the host config is never mutated
    finally:
        root.destroy()
