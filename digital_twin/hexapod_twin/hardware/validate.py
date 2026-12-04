"""Hardware validation of a robot + sensor configuration (Mk2 virtual prototype test bench).

    from hexapod_twin.hardware import validate_hardware, hardware_report
    checks = validate_hardware(cfg)            # list[Check(level, area, message, fix)]
    rep = hardware_report(cfg)                 # checks + summary + budget, .to_markdown()

``cfg`` is a ``RobotConfig`` (``cfg.hardware`` / ``cfg.sensors``, once the
config has those fields), a config dict (JSON), or a path to a JSON file.
``hardware=`` and ``sensors=`` override what the config carries.

The ``hardware`` dict (all keys optional; the defaults are the robot as built)::

    servo_model       "mg995"          catalogue id / alias of the 18 servos
    regulator         "szbk_20a"       servo-rail regulator ("none" = servos on the pack)
    logic_regulator   "lm2596"         as built: 7.5 V into the Mega's VIN
    sensor_regulator  None             dedicated 5.1 V rail for sensors / co-processor (e.g. "xl4015_5v")
    battery           "lipo_3s_2200"
    mcu               "arduino_mega"
    coprocessor       None             e.g. "rpi4", "esp32_s3"
    coprocessor_link  "usb"            "usb" | "uart"
    radio             "nrf24_pa_lna"
    radio_adapter     False            NRF24 5 V -> 3.3 V adapter board fitted
    enclosure         "enclosed"       "enclosed" | "vented" | "fan" (hexapod_twin.thermal)
    ambient_c         30.0
    i2c_khz           100              Mega Wire clock (Arduino default 100 kHz)
    coprocessor_i2c_khz 400
    pullups_trimmed   False            extra breakout pull-ups removed
    level_shifters    False            level shifters fitted on mixed 3.3 / 5 V signals
    nonblocking_drivers False          HC-SR04 / DS18B20 read without blocking loop()
    external_adc      0                number of ADS1115 boards on the MCU bus
    i2c_mux           False            TCA9548A fitted (identical-address sensors)
    i2c_addresses     {}               sensor name / type / part id -> "0x44"
    routing           {}               sensor name / type -> "mcu" | "coprocessor"
    sensor_parts      {}               sensor type -> catalogue part id
    shunt_mohm        None             INA219 shunt (stock board: 100 mOhm)
    apply_sensor_mass False            (twin option, read by sensors-core)

Everything here is a static estimate from typical datasheet values, plus the
twin's measured servo-rail currents (results/metrics.json). It is a design aid
for the Mk2 virtual prototype, not a measurement.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import catalog as C
from .catalog import Part, fmt_addr, parse_addr

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
LEVEL_ORDER = {FAIL: 0, WARN: 1, PASS: 2}
BASELINE_MASS_KG = 2.75

DEFAULT_HARDWARE: Dict[str, Any] = dict(
    servo_model=None,          # None -> from cfg.servo.model
    regulator="szbk_20a", logic_regulator="lm2596", sensor_regulator=None,
    battery=None,              # None -> matched from cfg.power
    mcu="arduino_mega", coprocessor=None, coprocessor_link="usb",
    radio="nrf24_pa_lna", radio_adapter=False,
    enclosure="enclosed", ambient_c=30.0,
    i2c_khz=100, coprocessor_i2c_khz=400,
    pullups_trimmed=False, level_shifters=False, nonblocking_drivers=False,
    external_adc=0, i2c_mux=False,
    i2c_addresses={}, routing={}, sensor_parts={}, shunt_mohm=None,
    wiring_allowance=0.10, apply_sensor_mass=False,
)

# the twin's measured servo-rail currents (6.0 V, MG995, 2.75 kg) if results/metrics.json is missing
TWIN_RAIL_FALLBACK = dict(walk_current_mean_a=10.6, walk_current_peak_a=13.9, stand_current_a=5.4,
                          standup_current_peak_a=32.4)

# sensor types whose parts sit on or outside the shell (their heat does not stay inside)
_OUTSIDE_TYPES = {"lidar2d", "rgb_camera", "depth_camera", "thermal_camera", "gps", "ultrasonic", "ir_ring",
                  "foot_force", "gas_sensor", "servo_feedback", "radio_link"}


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------
@dataclass
class Check:
    level: str          # PASS | WARN | FAIL
    area: str
    message: str
    fix: str = ""
    detail: str = ""

    def as_dict(self) -> dict:
        return dict(level=self.level, area=self.area, message=self.message, fix=self.fix, detail=self.detail)


@dataclass
class Item:
    """One line of the build: a part, its quantity, where it is wired, and why it is there."""
    part: Part
    qty: int
    label: str
    role: str = "base"              # base (as built) | added (Mk2)
    host: str = "mcu"               # mcu | coprocessor | power | none
    sensor_name: str = ""
    sensor_type: str = ""
    addrs: List[int] = field(default_factory=list)
    rate_hz: float = 0.0
    params: dict = field(default_factory=dict)
    note: str = ""

    @property
    def mass_g(self) -> float:
        return self.part.mass_g * self.qty

    def current_ma(self, which="typ") -> float:
        return self.part.current_ma(which) * self.qty

    @property
    def price_inr(self) -> float:
        return self.part.price_inr * self.qty


@dataclass
class Build:
    cfg: Any
    hw: dict
    servo: Part
    regulator: Optional[Part]
    logic_regulator: Optional[Part]
    sensor_regulator: Optional[Part]
    battery: Part
    mcu: Part
    coprocessor: Optional[Part]
    radio: Optional[Part]
    items: List[Item]
    sensor_specs: List[dict]
    problems: List[Check] = field(default_factory=list)
    est: dict = field(default_factory=dict)

    def host_part(self, host: str) -> Optional[Part]:
        return self.mcu if host == "mcu" else self.coprocessor if host == "coprocessor" else None

    def on(self, host: str) -> List[Item]:
        return [it for it in self.items if it.host == host]

    @property
    def smart_servos(self) -> bool:
        return bool(self.servo["servo"].get("feedback")) and "bus" in self.servo.interface_type.lower()


@dataclass
class HardwareReport:
    checks: List[Check]
    summary: dict
    build: Build

    @property
    def verdict(self) -> str:
        return self.summary["verdict"]

    def sorted_checks(self) -> List[Check]:
        return sorted(self.checks, key=lambda c: LEVEL_ORDER.get(c.level, 3))

    def to_markdown(self) -> str:
        s = self.summary
        lines = [f"# Hardware validation: {s['name']}", "",
                 f"**Verdict: {s['verdict']}** ({s['n_fail']} FAIL, {s['n_warn']} WARN, {s['n_pass']} PASS)", "",
                 "> " + C.CATALOG_LABEL, "",
                 "| Level | Area | Finding | Fix |", "|---|---|---|---|"]
        for c in self.sorted_checks():
            lines.append(f"| {c.level} | {c.area} | {c.message.replace('|', '/')} | {c.fix.replace('|', '/')} |")
        b = s["budget"]
        lines += ["", "## Budget (estimates)", "",
                  f"- Mass: {b['mass_kg']:.2f} kg ({b['added_mass_g']:+.0f} g vs the {BASELINE_MASS_KG} kg robot)",
                  f"- Worst gait torque: {b['torque_pct']:.0f} % of stall",
                  f"- Servo rail: {b['rail_walk_a']:.1f} A walking, {b['rail_peak_a']:.1f} A peak",
                  f"- Logic / sensor load: {b['logic_w']:.1f} W",
                  f"- Runtime walking: ~{b['runtime_min']:.0f} min",
                  f"- Buck hot-spot (steady, walking): ~{b['buck_hotspot_c']:.0f} °C",
                  f"- Parts cost: ~₹{b['cost_inr']:,.0f} (approx)"]
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def _load_cfg(cfg):
    """(RobotConfig, raw dict or None) from a RobotConfig, a dict or a JSON path."""
    from ..config import RobotConfig
    if cfg is None:
        return RobotConfig.default(), None
    if isinstance(cfg, (str, Path)):
        d = json.loads(Path(cfg).read_text(encoding="utf-8"))
        return RobotConfig.from_dict(d), d
    if isinstance(cfg, dict):
        return RobotConfig.from_dict(cfg), cfg
    return cfg, None


def config_hardware(cfg) -> dict:
    """The ``hardware`` dict a config carries ({} if none)."""
    rc, d = _load_cfg(cfg)
    hw = getattr(rc, "hardware", None)
    if not hw and d is not None:
        hw = d.get("hardware")
    return dict(hw or {})


def config_sensors(cfg) -> List[dict]:
    """The sensor specs a config carries ([] if none)."""
    rc, d = _load_cfg(cfg)
    s = getattr(rc, "sensors", None)
    if not s and d is not None:
        s = d.get("sensors")
    return [dict(x) for x in (s or []) if isinstance(x, dict)]


_SENSOR_TYPES_CACHE: Dict[str, Any] = {}


def sensor_types() -> Dict[str, Any]:
    """``hexapod_twin.sensors.SENSOR_TYPES`` if the sensors package imports, else {} (never raises)."""
    if "v" not in _SENSOR_TYPES_CACHE:
        try:
            from ..sensors import SENSOR_TYPES
            _SENSOR_TYPES_CACHE["v"] = SENSOR_TYPES
        except Exception:                       # package missing or mid-development
            _SENSOR_TYPES_CACHE["v"] = {}
    return _SENSOR_TYPES_CACHE["v"]


def _plugin_part(stype: str) -> Optional[Part]:
    """A pseudo catalogue part from a sensor class's own attributes (plugins not in catalog.json)."""
    cls = sensor_types().get(stype)
    if cls is None:
        return None
    iface = str(getattr(cls, "INTERFACE", "") or "")
    low = iface.lower()
    d: dict = dict(id=f"plugin:{stype}", category="sensor", sensor_type=stype,
                   name=str(getattr(cls, "EXAMPLE_PART", "") or getattr(cls, "LABEL", stype)),
                   mass_g=float(getattr(cls, "MASS_G", 0.0) or 0.0),
                   current_ma={"idle": float(getattr(cls, "CURRENT_MA", 0.0) or 0.0),
                               "typ": float(getattr(cls, "CURRENT_MA", 0.0) or 0.0),
                               "peak": float(getattr(cls, "CURRENT_MA", 0.0) or 0.0)},
                   supply_v={"min": 3.3, "nom": 5.0, "max": 5.5}, logic_v=5.0, io_5v_tolerant=True,
                   rate_hz=float(getattr(cls, "DEFAULT_RATE_HZ", 10.0) or 10.0), ram_bytes=64,
                   price_inr_approx=0, notes="From the plugin's class attributes (not in the catalogue; no price).")
    if low.startswith("i2c"):
        import re
        m = re.search(r"0x[0-9a-f]+", low)
        d["interface"] = {"type": "I2C", "i2c": {"default": m.group(0) if m else "0x00",
                                                 "options": [m.group(0)] if m else [], "max_khz": 400,
                                                 "pullup_k": 10.0, "i2c_bytes": 8}}
    elif low.startswith("uart"):
        d["interface"] = {"type": "UART", "uart": {"baud": 9600, "count": 1, "stream_bytes_s": 200}}
    elif low.startswith("spi"):
        d["interface"] = {"type": "SPI", "pins": {"digital": 1, "spi_cs": 1}}
    elif "analog" in low:
        d["interface"] = {"type": "analog", "pins": {"analog": 1}}
    elif "digital" in low or "gpio" in low:
        d["interface"] = {"type": "digital", "pins": {"digital": 1}}
    else:
        d["interface"] = {"type": iface or "internal"}
    return Part(d)


def _lookup(table: dict, *keys):
    for k in keys:
        if k and k in table:
            return table[k]
    return None


def _readdressed(it: "Item", hw: dict) -> bool:
    """True for a group of identical software-addressable I2C sensors given new addresses at boot (XSHUT)."""
    return bool(it.part.i2c and it.qty > 1 and it.part.i2c.get("programmable") and not hw.get("i2c_mux"))


def _sensor_qty(part: Part, spec: dict, cfg) -> int:
    params = spec.get("params") or {}
    for k in part.get("qty_param", []) or []:
        v = params.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return int(v)
    src = part.get("qty_from")
    if src == "num_legs":
        return int(cfg.num_legs)
    if src == "num_servos":
        return int(cfg.num_servos)
    q = part.get("qty_default")
    return int(q) if q is not None else 1


def _battery_from_cfg(cfg) -> Part:
    pc = cfg.power
    best = None
    for p in C.by_category("battery"):
        b = p["battery"]
        if b["cells"] == pc.cells and abs(b["capacity_mah"] - pc.capacity_mah) < 1:
            return p
        if b["cells"] == pc.cells and best is None:
            best = p
    return best or C.require("lipo_3s_2200")


# ---------------------------------------------------------------------------
# resolve
# ---------------------------------------------------------------------------
def resolve_build(cfg=None, hardware: Optional[dict] = None, sensors: Optional[List[dict]] = None) -> Build:
    """Turn a config + hardware dict + sensor list into a concrete parts list (never raises on bad names)."""
    rc, _ = _load_cfg(cfg)
    hw_in = config_hardware(cfg) if hardware is None else dict(hardware)
    specs = config_sensors(cfg) if sensors is None else [dict(s) for s in sensors]
    hw = {**DEFAULT_HARDWARE, **{k: v for k, v in hw_in.items()}}
    for k in ("i2c_addresses", "routing", "sensor_parts"):
        hw[k] = dict(hw.get(k) or {})
    probs: List[Check] = []

    def pick(key, default, cat):
        v = hw.get(key)
        if v in (None, "") and default is None:
            return None
        if isinstance(v, str) and v.lower() in ("none", "null", "-", "no"):
            return None
        p = C.get(v if v not in (None, "") else default)
        if p is None:
            probs.append(Check(WARN, "Catalogue", f"Unknown {key.replace('_', ' ')} {v!r}: not in the catalogue, "
                               f"using {default!r}.", "Pick a part from hardware/catalog.json."))
            p = C.get(default) if default else None
        elif cat and p.category != cat:
            probs.append(Check(WARN, "Catalogue", f"{key} {p.name!r} is a {p.category}, not a {cat}."))
        return p

    servo = pick("servo_model", rc.servo.model or "mg995", "servo") or C.require("mg995")
    regulator = pick("regulator", "szbk_20a", "regulator")
    logic_reg = pick("logic_regulator", "lm2596", "regulator")
    sensor_reg = pick("sensor_regulator", None, "regulator")
    battery = pick("battery", _battery_from_cfg(rc).id, "battery") or _battery_from_cfg(rc)
    mcu = pick("mcu", "arduino_mega", "mcu") or C.require("arduino_mega")
    copro = pick("coprocessor", None, "mcu")
    radio = pick("radio", "nrf24_pa_lna", "radio")

    items: List[Item] = []
    smart = bool(servo["servo"].get("feedback")) and "bus" in servo.interface_type.lower()
    n_servo = int(rc.num_servos)
    items.append(Item(servo, n_servo, f"Servos ({servo.name})", "base" if servo.id == "mg995" else "added",
                      host="none" if not smart else "mcu"))
    if not smart:
        n_pca = int(hw.get("pwm_drivers") or max(2, math.ceil(n_servo / 16)))
        pca = C.require("pca9685")
        for k in range(n_pca):
            side = {0: " (left legs)", 1: " (right legs)"}.get(k, "") if n_pca == 2 else ""
            items.append(Item(pca, 1, f"PCA9685 #{k + 1}{side}", "base" if k < 2 else "added",
                              addrs=[0x40 + k], rate_hz=float(rc.control_hz)))
    else:
        items.append(Item(C.require("dxl_ttl_adapter"), 1, "Dynamixel half-duplex adapter", "added"))
    items.append(Item(C.require("mpu6050"), 1, "MPU-6050 (firmware heading IMU)", addrs=[0x68],
                      rate_hz=float(rc.control_hz)))
    n_ir = len(rc.ir.sensors)
    if n_ir:
        items.append(Item(C.require("fc51"), n_ir, f"FC-51 IR x{n_ir} (firmware avoidance)", rate_hz=rc.control_hz))
    items.append(Item(mcu, 1, f"MCU: {mcu.name}", "base" if mcu.id == "arduino_mega" else "added", host="power"))
    if copro is not None:
        items.append(Item(copro, 1, f"Co-processor: {copro.name}", "added", host="power"))
    if radio is not None:
        items.append(Item(radio, 1, f"Radio: {radio.name}", "base" if radio.id == "nrf24_pa_lna" else "added",
                          host="coprocessor" if (radio.get("radio", {}).get("requires_family") == "esp32"
                                                 and mcu["mcu"].get("family") != "esp32" and copro is not None
                                                 and copro["mcu"].get("family") == "esp32") else "mcu",
                          rate_hz=float(radio.rate_hz or 50)))
        if hw.get("radio_adapter") and radio.get("supply_3v3_only"):
            items.append(Item(C.require("nrf24_adapter"), 1, "Radio 3.3 V adapter", "added", host="power"))
    if regulator is not None:
        items.append(Item(regulator, 1, f"Servo rail: {regulator.name}", "base" if regulator.id == "szbk_20a" else "added",
                          host="power"))
    if logic_reg is not None:
        items.append(Item(logic_reg, 1, f"Logic rail: {logic_reg.name}", "base" if logic_reg.id == "lm2596" else "added",
                          host="power"))
    if sensor_reg is not None:
        items.append(Item(sensor_reg, 1, f"Sensor rail: {sensor_reg.name}", "added", host="power"))
    items.append(Item(battery, 1, f"Battery: {battery.name}", "base" if battery.id == "lipo_3s_2200" else "added",
                      host="power"))
    if str(hw.get("enclosure", "")).lower() in ("fan", "vented_fan", "fan+vents"):
        items.append(Item(C.require("fan_30mm"), 1, "Cooling fan (enclosure 'fan')", "added", host="power"))
    n_adc = int(hw.get("external_adc") or 0)
    if n_adc:
        ads = C.require("ads1115")
        for k in range(n_adc):
            items.append(Item(ads, 1, f"ADS1115 ADC #{k + 1}", "added", addrs=[0x48 + k], rate_hz=200.0))
    if hw.get("i2c_mux"):
        items.append(Item(C.require("tca9548a"), 1, "TCA9548A I2C mux", "added", addrs=[0x71]))

    # ---- sensors ----
    routing, addr_over, part_over = hw["routing"], hw["i2c_addresses"], hw["sensor_parts"]
    used_specs = []
    for spec in specs:
        if spec.get("enabled", True) is False:
            continue
        stype = str(spec.get("type", ""))
        name = str(spec.get("name") or stype)
        params = dict(spec.get("params") or {})
        pkey = spec.get("part") or params.get("part") or _lookup(part_over, name, stype)
        part = C.get(pkey) if pkey else None
        if pkey and part is None:
            probs.append(Check(WARN, "Catalogue", f"Sensor {name!r}: unknown part {pkey!r}; using the default part."))
        if part is None and params.get("model"):           # e.g. ir_ring model "vl53l0x" / "gp2y0a21"
            pm = C.get(params["model"])
            if pm is not None and pm.get("sensor_type") == stype:
                part = pm
        if part is None and stype == "servo_feedback" and smart:
            part = C.require("smart_servo_bus")
        if part is None:
            part = C.part_for_sensor(stype, params) or _plugin_part(stype)
        if part is None:
            probs.append(Check(WARN, "Sensors", f"Sensor {name!r} has unknown type {stype!r}: no catalogue part and no "
                               "registered plugin, so it is left out of the budget.",
                               "Add the part to hardware/catalog.json or give the plugin MASS_G / CURRENT_MA / INTERFACE."))
            continue
        used_specs.append(spec)
        qty = _sensor_qty(part, spec, rc)
        if qty <= 0:
            items.append(Item(part, 0, f"{name} ({part.name})", "added", host="none", sensor_name=name,
                              sensor_type=stype, params=params))
            continue
        host = _lookup(routing, name, stype, part.id) or spec.get("host") or (spec.get("hw") or {}).get("host")
        if host not in ("mcu", "coprocessor"):
            host = "coprocessor" if (copro is not None and part.get("prefer_host") == "coprocessor") else "mcu"
        if host == "coprocessor" and copro is None:
            host = "mcu"
        rate = params.get("rate_hz") or part.rate_hz or 10.0
        addrs: List[int] = []
        if part.i2c:
            given = (_lookup(addr_over, name, stype, part.id) or spec.get("i2c_addr")
                     or (spec.get("hw") or {}).get("i2c_addr") or params.get("i2c_addr")
                     or params.get("i2c_address") or params.get("address"))
            a0 = parse_addr(given) if given is not None else part.i2c_default
            if qty > 1 and part.i2c.get("programmable") and not hw.get("i2c_mux"):
                addrs = [0x30 + k for k in range(qty)]              # XSHUT boot re-addressing
            elif qty > 1 and hw.get("i2c_mux"):
                addrs = [a0]                                        # one per mux channel: only one visible upstream
            else:
                addrs = [a0] * qty
        items.append(Item(part, qty, f"{name} ({part.name}{f' x{qty}' if qty > 1 else ''})", "added", host=host,
                          sensor_name=name, sensor_type=stype, addrs=addrs, rate_hz=float(rate), params=params))
    # programmable multi-unit sensors (VL53L0X): boot re-addressing to free addresses from 0x30 up, per bus
    for host in ("mcu", "coprocessor"):
        fixed = {a for it in items if it.host == host and it.part.i2c and not _readdressed(it, hw) for a in it.addrs}
        nxt = 0x30
        for it in items:
            if it.host == host and _readdressed(it, hw):
                new = []
                for _ in range(it.qty):
                    while nxt in fixed or nxt in (0x70,):
                        nxt += 1
                    new.append(nxt)
                    fixed.add(nxt)
                    nxt += 1
                it.addrs = new
    b = Build(rc, hw, servo, regulator, logic_reg, sensor_reg, battery, mcu, copro, radio, items, used_specs, probs)
    _estimate(b)
    return b


# ---------------------------------------------------------------------------
# estimates shared by checks, BOM and UI
# ---------------------------------------------------------------------------
def twin_rail_metrics() -> dict:
    """The twin's measured servo-rail currents (results/metrics.json), with fallbacks."""
    out = dict(TWIN_RAIL_FALLBACK)
    try:
        from ..paths import results_dir
        m = json.loads((results_dir() / "metrics.json").read_text(encoding="utf-8"))
        for k in out:
            if isinstance(m.get(k), (int, float)):
                out[k] = float(m[k])
        out["source"] = "results/metrics.json (twin)"
    except Exception:
        out["source"] = "built-in twin values"
    return out


_STATIC_CACHE: Dict[Any, Tuple[float, float]] = {}


def _static(cfg) -> Tuple[float, float]:
    """(walking current A, worst gait torque % of stall) from analysis.static_report (cached)."""
    sv = cfg.servo
    key = (cfg.num_legs, cfg.dof_per_leg, round(cfg.total_mass_kg, 4), sv.model, sv.supply_v,
           sv.stall_torque_kgcm_4v8, sv.stall_torque_kgcm_6v, sv.stall_current_a, sv.idle_current_a,
           cfg.stance.reach_mm, cfg.stance.height_mm, cfg.femur_mm, cfg.tibia_mm, cfg.coxa_mm)
    if key not in _STATIC_CACHE:
        try:
            from ..analysis import static_report
            r = static_report(cfg)
            _STATIC_CACHE[key] = (float(r["current"]["walking_a"]), float(r["torque"]["max_pct_gait"]))
        except Exception:
            _STATIC_CACHE[key] = (float("nan"), float("nan"))
    return _STATIC_CACHE[key]


def _servo_rail_v(b: Build) -> float:
    s = b.servo
    if b.smart_servos and b.regulator is None:
        return float(b.battery.supply.get("nom", 11.1))
    v = float(b.hw.get("servo_v") or (b.cfg.servo.supply_v if s.id == (C.get(b.cfg.servo.model) or s).id
                                      else s.supply.get("nom", 6.0)))
    return v


def _rail_of(it: Item, b: Build) -> str:
    """Which supply feeds a part: 'servo' | 'mcu5' (Mega on-board 5 V) | 'mcu33' | 'sensor' | 'own' | 'none'."""
    p = it.part
    if p.category in ("servo", "regulator", "battery") or it.qty == 0 or p.interface_type == "internal":
        return "none"
    if p.category == "mcu":
        return "sensor" if (it is not None and p is b.coprocessor and b.sensor_regulator is not None) else \
            ("own" if p is b.coprocessor else "logic")
    if p.id == "nrf24_adapter":
        return "mcu5"
    if p.get("supply_3v3_only"):
        if b.hw.get("radio_adapter") and p.category == "radio":
            return "mcu5"
        if it.host == "coprocessor":
            return "copro"
        return "mcu33"
    if it.host == "coprocessor":
        return "copro" if p.id in ("picam_v2",) else ("sensor" if b.sensor_regulator is not None else "copro")
    if it.role == "added" and b.sensor_regulator is not None and p.category in ("sensor", "accessory"):
        return "sensor"
    if p.id == "fan_30mm":
        return "sensor" if b.sensor_regulator is not None else "mcu5"
    return "mcu5"


def _estimate(b: Build) -> None:
    """Fill ``b.est`` with mass, torque, currents, rails and runtime (all estimates)."""
    import dataclasses
    rc = b.cfg
    e: Dict[str, Any] = {}
    base_items_mass = 0.0
    # mass deltas vs the as-built robot (2.75 kg includes servos, PCA, Mega, NRF, SZBK, LM2596, 3S 2200)
    as_built = {"servo": C.require("mg995"), "regulator": C.require("szbk_20a"), "logic": C.require("lm2596"),
                "battery": C.require("lipo_3s_2200"), "mcu": C.require("arduino_mega"), "radio": C.require("nrf24_pa_lna")}
    delta = (b.servo.mass_g - as_built["servo"].mass_g) * rc.num_servos
    delta += (b.regulator.mass_g if b.regulator else 0.0) - as_built["regulator"].mass_g
    delta += (b.logic_regulator.mass_g if b.logic_regulator else 0.0) - as_built["logic"].mass_g
    delta += b.battery.mass_g - as_built["battery"].mass_g
    delta += b.mcu.mass_g - as_built["mcu"].mass_g
    delta += (b.radio.mass_g if b.radio else 0.0) - as_built["radio"].mass_g
    added_parts = 0.0
    for it in b.items:
        if it.part.category in ("servo", "regulator", "battery") or it.part is b.mcu or it.part is b.radio:
            continue
        if it.role == "added":
            added_parts += it.mass_g
    if b.sensor_regulator is not None:
        added_parts += b.sensor_regulator.mass_g
    wiring = float(b.hw.get("wiring_allowance", 0.10) or 0.0) * added_parts
    delta += added_parts + wiring
    e["added_parts_g"] = added_parts
    e["wiring_g"] = wiring
    e["added_mass_g"] = delta
    e["mass_kg"] = BASELINE_MASS_KG + delta / 1000.0 if abs(rc.total_mass_kg - BASELINE_MASS_KG) < 1e-6 \
        else rc.total_mass_kg + delta / 1000.0
    # torque + current via the analytic static model (same as the Studio's report)
    v_rail = _servo_rail_v(b)
    e["servo_v"] = v_rail
    try:
        new_servo = C.servo_config(b.servo, v_rail, base=rc.servo) if b.servo.id != "mg995" or \
            abs(v_rail - rc.servo.supply_v) > 1e-9 else rc.servo
    except Exception:
        new_servo = rc.servo
    cfg_new = rc.copy()
    cfg_new.servo = new_servo
    cfg_new.total_mass_kg = e["mass_kg"]
    i_base, t_base = _static(rc)
    i_new, t_new = _static(cfg_new)
    ratio = (i_new / i_base) if (i_base and i_base == i_base and i_new == i_new and i_base > 0) else 1.0
    tw = twin_rail_metrics()
    e["torque_pct"] = t_new
    e["torque_pct_base"] = t_base
    e["rail_ratio"] = ratio
    e["rail_walk_a"] = tw["walk_current_mean_a"] * ratio
    e["rail_peak_a"] = tw["walk_current_peak_a"] * ratio
    e["rail_stand_a"] = tw["stand_current_a"] * ratio
    e["rail_standup_a"] = tw["standup_current_peak_a"] * ratio
    e["rail_source"] = tw["source"]
    e["cfg_new"] = cfg_new
    # logic rails
    rails: Dict[str, Dict[str, float]] = {}
    for it in b.items:
        r = _rail_of(it, b)
        it.note = it.note or ""
        rr = rails.setdefault(r, {"typ": 0.0, "peak": 0.0, "items": []})
        rr["typ"] += it.current_ma("typ")
        rr["peak"] += it.current_ma("peak")
        rr["items"].append(it)
    e["rails"] = rails
    mcu_self = b.mcu.current_ma("typ")
    e["mcu5_typ_ma"] = rails.get("mcu5", {}).get("typ", 0.0) + rails.get("mcu33", {}).get("typ", 0.0)
    e["mcu5_peak_ma"] = rails.get("mcu5", {}).get("peak", 0.0) + rails.get("mcu33", {}).get("peak", 0.0)
    e["mcu33_typ_ma"] = rails.get("mcu33", {}).get("typ", 0.0)
    e["mcu33_peak_ma"] = rails.get("mcu33", {}).get("peak", 0.0)
    e["sensor_typ_ma"] = rails.get("sensor", {}).get("typ", 0.0) + rails.get("copro", {}).get("typ", 0.0)
    e["sensor_peak_ma"] = rails.get("sensor", {}).get("peak", 0.0) + rails.get("copro", {}).get("peak", 0.0)
    if b.coprocessor is not None and b.sensor_regulator is None:
        e["sensor_typ_ma"] += 0.0
    # logic regulator output (linear on-board 5 V regulator: I_in = I_out)
    lv = float((b.logic_regulator["regulator"].get("vout_set") if b.logic_regulator else 7.5) or 7.5)
    e["logic_v"] = lv
    e["logic_out_typ_ma"] = mcu_self + e["mcu5_typ_ma"]
    e["logic_out_peak_ma"] = b.mcu.current_ma("peak") + e["mcu5_peak_ma"]
    p_logic = lv * e["logic_out_typ_ma"] / 1000.0
    sv = float((b.sensor_regulator["regulator"].get("vout_set") if b.sensor_regulator else 5.1) or 5.1)
    p_sensor = sv * e["sensor_typ_ma"] / 1000.0 + 5.1 * rails.get("own", {}).get("typ", 0.0) / 1000.0
    e["logic_w"] = p_logic + p_sensor
    base_ma = sum(it.current_ma("typ") for it in b.items if it.role == "base" and _rail_of(it, b) in ("mcu5", "mcu33"))         + C.require("arduino_mega").current_ma("typ")
    e["logic_w_base"] = 7.5 * base_ma / 1000.0
    # heat released inside the shell by *added* electronics (the base 2.0 W is in thermal.SHELL_SOURCES)
    extra_inside = 0.0
    for it in b.items:
        if it.role != "added" or it.sensor_type in _OUTSIDE_TYPES or it.part.category in ("servo", "battery"):
            continue
        if it.part.category == "regulator" or it.part.id == "fan_30mm":
            continue
        extra_inside += 5.0 * it.current_ma("typ") / 1000.0
    if b.sensor_regulator is not None:
        eta = b.sensor_regulator["regulator"]["efficiency_typ"]
        extra_inside += p_sensor * (1.0 / eta - 1.0)
    e["extra_shell_heat_w"] = extra_inside
    # runtime (PowerModel with the chosen pack, buck efficiency and logic load)
    try:
        from ..power import PowerModel
        cfg_p = cfg_new.copy()
        bt = b.battery["battery"]
        cfg_p.power.cells = int(bt["cells"])
        cfg_p.power.capacity_mah = float(bt["capacity_mah"])
        if b.battery.id != "lipo_3s_2200":       # scale the twin's pack+wiring resistance by the pack's IR
            cfg_p.power.internal_resistance_ohm = rc.power.internal_resistance_ohm * float(bt.get("ir_mohm", 35)) / 35.0
        if b.regulator is not None:
            cfg_p.power.buck_efficiency = float(b.regulator["regulator"]["efficiency_typ"])
            cfg_p.power.buck_limit_a = 999.0
        else:
            cfg_p.power.buck_efficiency = 0.99
            cfg_p.power.buck_limit_a = 999.0
        cfg_p.power.logic_v = lv
        # the twin's logic current (0.25 A) covers the as-built electronics; add what this build adds
        cfg_p.power.logic_current_a = rc.power.logic_current_a + max(0.0, e["logic_w"] - e["logic_w_base"]) / lv
        pm = PowerModel(cfg_p)
        e["runtime_min"] = float(pm.runtime_min(e["rail_walk_a"]))
        e["runtime_stand_min"] = float(pm.runtime_min(e["rail_stand_a"]))
        e["batt_walk_a"] = float(pm._solve(e["rail_walk_a"]).i_batt)
        e["batt_peak_a"] = float(pm._solve(e["rail_standup_a"]).i_batt)
    except Exception:
        e["runtime_min"] = e["runtime_stand_min"] = float("nan")
        e["batt_walk_a"] = e["batt_peak_a"] = float("nan")
    e["cost_inr"] = sum(it.price_inr for it in b.items)
    e["cost_added_inr"] = sum(it.price_inr for it in b.items if it.role == "added")
    e["buck_hotspot_c"] = float("nan")
    b.est = e


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------
def _host_name(b: Build, host: str) -> str:
    p = b.host_part(host)
    if p is None:
        return host
    return {"arduino_mega": "Mega", "esp32_s3": "ESP32-S3", "teensy41": "Teensy 4.1", "rpi4": "Raspberry Pi 4",
            "rpi_pico": "Pico"}.get(p.id, p.name)


def _chk_mass(b: Build) -> List[Check]:
    e = b.est
    t, tb = e["torque_pct"], e["torque_pct_base"]
    added = e["added_mass_g"]
    msg = (f"Total ~{e['mass_kg']:.2f} kg ({added:+.0f} g vs the {BASELINE_MASS_KG:.2f} kg robot, incl. "
           f"{e['wiring_g']:.0f} g wiring/brackets allowance). Worst gait torque {t:.0f} % of {b.servo.name.split(' (')[0]} "
           f"stall at {e['servo_v']:.1f} V (as built {tb:.0f} %).")
    applied = "applied to the twin's torso" if b.hw.get("apply_sensor_mass") else \
        "not applied to the twin's torso (hardware.apply_sensor_mass = false)"
    detail = f"Sensor mass is {applied}."
    if not (t == t):
        return [Check(WARN, "Mass", msg, "", detail)]
    if t > 90:
        return [Check(FAIL, "Mass", msg, "Use 20-25 kg·cm servos (DS3218 / DS3225, same footprint) or cut mass: the "
                      "lidar (170 g) and the depth camera (72 g) are the heaviest additions.", detail)]
    if t > 65:
        return [Check(WARN, "Mass", msg, "Little margin for dynamics: upgrade to DS3218 (19-21.5 kg·cm, same footprint) "
                      "or drop heavy sensors.", detail)]
    return [Check(PASS, "Mass", msg, "", detail)]


def _chk_servo_rail(b: Build) -> List[Check]:
    e = b.est
    out: List[Check] = []
    s = b.servo
    bat = b.battery.supply
    walk, peak = e["rail_walk_a"], e["rail_peak_a"]
    head = (f"Servo rail ~{walk:.1f} A mean / {peak:.1f} A peak walking at {e['servo_v']:.1f} V "
            f"(twin measurement scaled by the static model x{e['rail_ratio']:.2f}).")
    if b.regulator is None:
        smin, smax = s.supply.get("min", 0), s.supply.get("max", 99)
        if bat["max"] > smax + 1e-6:
            out.append(Check(WARN if bat["max"] - smax < 1.0 else FAIL, "Servo rail",
                             f"{head} The servos run straight from the pack, but a full {b.battery.name.split(' ')[1]} pack is "
                             f"{bat['max']:.1f} V, above the {s.name}'s {smax:g} V maximum.",
                             "Charge to ≤4.0 V/cell, or use a lower-voltage pack / a regulator."))
        elif bat["min"] < smin:
            out.append(Check(FAIL, "Servo rail", f"{head} The empty pack ({bat['min']:.1f} V) is below the servo minimum "
                             f"({smin:g} V).", "Use a higher-voltage pack."))
        elif not b.smart_servos:
            out.append(Check(FAIL, "Servo rail", f"No servo regulator: {s.name} ({smax:g} V max) cannot run from the "
                             f"{bat['nom']:.1f} V pack.", "Select a servo-rail regulator (SZBK, UBEC, ...)."))
        else:
            out.append(Check(PASS, "Servo rail", f"{head} Smart servos run straight from the pack: no servo buck, "
                             "so no buck heat."))
        return out
    r = b.regulator["regulator"]
    n = int(r.get("units", 1))
    vin_lo, vin_hi = r["vin"]
    vo_lo, vo_hi = r["vout"]
    v = e["servo_v"]
    if bat["max"] > vin_hi:
        out.append(Check(FAIL, "Servo rail", f"{b.regulator.name}: a full pack ({bat['max']:.1f} V) exceeds its "
                         f"{vin_hi:g} V input maximum.", "Use a regulator rated for the pack voltage."))
    if not (vo_lo - 1e-6 <= v <= vo_hi + 1e-6):
        out.append(Check(FAIL, "Servo rail", f"{b.regulator.name} cannot output {v:.1f} V (range {vo_lo:g}-{vo_hi:g} V).",
                         "Pick a regulator whose output covers the servo voltage."))
    if bat["min"] < v + 1.0:
        out.append(Check(FAIL, "Servo rail", f"A buck needs ~1 V headroom: the pack falls to {bat['min']:.1f} V, too close "
                         f"to the {v:.1f} V rail.", "Use a 3S+ pack, or run smart servos straight from the pack."))
    smax = s.supply.get("max", 99)
    if v > smax + 1e-6:
        out.append(Check(FAIL, "Servo rail", f"Rail {v:.1f} V exceeds the {s.name}'s {smax:g} V maximum.",
                         f"Set the rail to ≤{smax:g} V."))
    cooled = str(b.hw.get("enclosure", "enclosed")).lower() == "fan"
    rating = float(r["continuous_a_cooled"] if cooled else r["continuous_a"])
    per = walk / n
    per_pk = peak / n
    split = f" per module ({n} modules, one per side)" if n > 1 else ""
    msg = (f"{head} {b.regulator.name}: {per:.1f} A{split} vs ~{rating:g} A continuous "
           f"({'with fan' if cooled else 'no forced air'}), {per_pk:.1f} A peak vs {r['peak_a']:g} A.")
    cc = r.get("cc_limit_a")
    det = ""
    if cc:
        det = (f"Stand-up spike ~{e['rail_standup_a']:.0f} A (the firmware's 1.08 s power-up quirk) is clamped by the "
               f"{cc:g} A CC limit{' of each module' if n > 1 else ''}.")
    if per > rating or per_pk > r["peak_a"]:
        out.append(Check(FAIL, "Servo rail", msg, "Use a larger regulator, two modules (one per side) or forced air.", det))
    elif per > 0.8 * rating:
        out.append(Check(WARN, "Servo rail", msg, "Less than 20 % current headroom: split the rail (2x SZBK, one per "
                         "side) or add a fan.", det))
    else:
        out.append(Check(PASS, "Servo rail", msg, "", det))
    return out


def _chk_thermal(b: Build) -> List[Check]:
    e = b.est
    if b.regulator is None:
        return []
    try:
        from ..thermal import BuckThermal, BUCK_ENCLOSURES, SHELL_SOURCES, T_FAIL_C, status_for, enclosure_id
    except Exception:
        return [Check(WARN, "Buck thermal", "Thermal model unavailable (hexapod_twin.thermal did not import).")]
    r = b.regulator["regulator"]
    th = r.get("thermal") or {}
    n = int(r.get("units", 1))
    try:
        enc = enclosure_id(b.hw.get("enclosure", "enclosed"))
    except ValueError:
        enc = "enclosed"
    amb = float(b.hw.get("ambient_c", 30.0))
    vin = float(b.battery.supply.get("nom", 11.1))
    v = e["servo_v"]
    i_unit = e["rail_walk_a"] / n
    p_logic = SHELL_SOURCES["p_logic_w"] + e["extra_shell_heat_w"]
    bt = BuckThermal(enc, amb, v_in_v=vin, r_scale=float(th.get("r_scale", 1.0)),
                     shell_sources={"p_logic_w": p_logic})
    if th.get("model") == "szbk":
        pb, _, br = bt.losses(i_unit, v, vin, ignore_failed=True)
        p_out = br["p_out"]
    else:
        p_out = v * i_unit
        pb = p_out * (1.0 / float(r["efficiency_typ"]) - 1.0)
    p_other = p_logic + bt.src["servo_heat_frac"] * p_out * n + (n - 1) * pb
    t_hot, t_shell = bt.steady_state_from_power(pb, p_other)
    ttf = bt.time_to_temp_power_s(T_FAIL_C, pb, p_other)
    e["buck_hotspot_c"] = t_hot
    e["buck_shell_c"] = t_shell
    e["buck_loss_w"] = pb
    e["buck_ttf_s"] = ttf
    st = status_for(t_hot, T_FAIL_C)
    lab = BUCK_ENCLOSURES[enc]["label"].lower()
    per = f" each ({n} modules)" if n > 1 else ""
    msg = (f"{b.regulator.name.split(' (')[0]} in {lab} at {amb:.0f} °C: ~{pb:.1f} W loss{per} at {i_unit:.1f} A walking -> "
           f"hot-spot ~{t_hot:.0f} °C steady state ({st}), shell air ~{t_shell:.0f} °C.")
    if math.isfinite(ttf):
        msg += f" Reaches the {T_FAIL_C:.0f} °C failure point after ~{ttf / 60:.0f} min of walking."
    det = ("BuckThermal 2-node RC model (hexapod_twin.thermal), MODEL ESTIMATE. Includes "
           f"{p_logic:.1f} W of logic heat inside the shell"
           + (f" ({e['extra_shell_heat_w']:.1f} W of it from the added electronics)" if e["extra_shell_heat_w"] > 0.05 else "")
           + ".")
    if th.get("model") != "szbk":
        det += f" Loss from the module's typical efficiency ({100 * r['efficiency_typ']:.0f} %), R_th x{th.get('r_scale', 1.0):g}."
    if t_hot > 100 or math.isfinite(ttf):
        fix = ("Move the buck to a vent and add a 30 mm fan (enclosure 'fan'), or split the rail into 2x SZBK, one per "
               "side. Fan + 2 modules gives the most margin.")
        return [Check(FAIL, "Buck thermal", msg, fix, det)]
    if t_hot > 70:
        return [Check(WARN, "Buck thermal", msg, "Add a 30 mm fan + vents (enclosure 'fan'), or put the buck at a vent.",
                      det)]
    return [Check(PASS, "Buck thermal", msg, "", det)]


def _chk_logic_power(b: Build) -> List[Check]:
    e = b.est
    out: List[Check] = []
    m = b.mcu["mcu"]
    lv = e["logic_v"]
    rails = e["rails"]
    on5 = sorted(rails.get("mcu5", {}).get("items", []) + rails.get("mcu33", {}).get("items", []),
                 key=lambda it: -it.current_ma("typ"))
    top = ", ".join(f"{it.part.short}{f' x{it.qty}' if it.qty > 1 else ''} {it.current_ma('typ'):.0f} mA"
                    for it in on5[:4] if it.current_ma("typ") >= 1)
    typ, pk = e["mcu5_typ_ma"], e["mcu5_peak_ma"]
    if m.get("onboard_5v_a", 0) > 0 and lv > 5.6:
        lim = min(float(m["onboard_5v_a"]), float(m.get("onboard_5v_max_w", 1.0)) / max(lv - 5.0, 0.1)) * 1000.0
        src = f"the {_host_name(b, 'mcu')}'s on-board 5 V regulator (~{lim:.0f} mA at {lv:g} V in, thermal limit)"
    elif lv <= 5.6 and b.logic_regulator is not None:
        lim = float(b.logic_regulator["regulator"]["continuous_a"]) * 1000.0
        src = f"the {b.logic_regulator.name} 5 V rail"
    else:
        lim = 500.0
        src = "the MCU board's 3.3 V/5 V regulator"
    msg = f"5 V loads on {src}: {typ:.0f} mA typ, {pk:.0f} mA peak" + (f" ({top})." if top else ".")
    if typ > lim:
        out.append(Check(FAIL, "Logic power", msg, "Add a dedicated 5.1 V buck for the sensors (XL4015 5 A, "
                         "hardware.sensor_regulator = 'xl4015_5v') and keep the Mega's regulator for the Mega."))
    elif pk > lim or typ > 0.8 * lim:
        out.append(Check(WARN, "Logic power", msg, "Peaks exceed the regulator: power the heavy sensors from a separate "
                         "5 V buck."))
    else:
        out.append(Check(PASS, "Logic power", msg))
    # 3.3 V pin
    t33, p33 = e["mcu33_typ_ma"], e["mcu33_peak_ma"]
    lim33 = float(m.get("onboard_3v3_ma", 50))
    non_radio = [it for it in rails.get("mcu33", {}).get("items", []) if it.part.category != "radio"]
    p33 = sum(it.current_ma("peak") for it in non_radio)
    if p33 > 0:
        names = ", ".join(it.part.short for it in non_radio)
        if p33 > lim33:
            out.append(Check(WARN, "Logic power", f"3.3 V parts on the {_host_name(b, 'mcu')}'s 3.3 V pin ({names}): "
                             f"{p33:.0f} mA peak vs {lim33:.0f} mA available.",
                             "Power them from a 3.3 V LDO on the 5 V rail, not from the MCU's 3.3 V pin."))
    # dedicated sensor rail / co-processor supply
    if b.coprocessor is not None and b.sensor_regulator is None:
        need = b.coprocessor.current_ma("peak")
        out.append(Check(FAIL, "Logic power", f"{b.coprocessor.name} needs its own 5.1 V supply ({need / 1000:.1f} A peak "
                         "with USB peripherals), and nothing provides it.",
                         "Add a 5.1 V / ≥3.5 A buck: hardware.sensor_regulator = 'xl4015_5v'."))
    if b.sensor_regulator is not None:
        sr = b.sensor_regulator["regulator"]
        fan = str(b.hw.get("enclosure", "")).lower() == "fan"
        lim_s = float(sr["continuous_a_cooled" if fan else "continuous_a"]) * 1000.0
        pk_s = float(sr["peak_a"]) * 1000.0
        st, sp = e["sensor_typ_ma"], e["sensor_peak_ma"]
        msg = (f"Sensor rail ({b.sensor_regulator.name.split(' (')[0]}, {sr.get('vout_set', 5.1):g} V): {st:.0f} mA typ, "
               f"{sp:.0f} mA peak vs {lim_s:.0f} mA continuous / {pk_s:.0f} mA peak.")
        if st > lim_s:
            out.append(Check(FAIL, "Logic power", msg, "Use a bigger 5 V converter or split the loads."))
        elif sp > pk_s or st > 0.8 * lim_s:
            out.append(Check(WARN, "Logic power", msg, "Little headroom: add bulk capacitance, or move the RealSense to "
                             "a powered USB hub."))
        else:
            out.append(Check(PASS, "Logic power", msg))
    # logic regulator itself
    if b.logic_regulator is not None:
        lr = b.logic_regulator["regulator"]
        lo, lp = e["logic_out_typ_ma"], e["logic_out_peak_ma"]
        lim_l = float(lr["continuous_a"]) * 1000.0
        if lo > lim_l:
            out.append(Check(FAIL, "Logic power", f"{b.logic_regulator.name.split(',')[0]}: {lo:.0f} mA typ vs ~{lim_l:.0f} mA "
                             "continuous.", "Use a 5 A logic buck."))
        elif b.battery.supply.get("min", 9.9) < lv + 1.5:
            out.append(Check(FAIL, "Logic power", f"{b.logic_regulator.name.split(',')[0]} needs ~1.5 V headroom: the pack "
                             f"falls to {b.battery.supply.get('min'):.1f} V, too close to {lv:g} V.",
                             "Use a 3S pack or set the logic rail to 5 V."))
    return out


def _chk_runtime(b: Build) -> List[Check]:
    e = b.est
    rt = e["runtime_min"]
    bt = b.battery["battery"]
    out = []
    if not (rt == rt):
        return [Check(WARN, "Runtime", "Runtime could not be estimated.")]
    msg = (f"~{rt:.0f} min walking, ~{e['runtime_stand_min']:.0f} min standing on the {b.battery.name.split(' (')[0]} "
           f"(battery ~{e['batt_walk_a']:.1f} A walking, logic + sensors {e['logic_w']:.1f} W, to the "
           f"{b.cfg.power.cutoff_v_per_cell:g} V/cell cut-off).")
    if rt < 10:
        out.append(Check(FAIL, "Runtime", msg, "Use a bigger pack (3S 3300-5000 mAh) or cut the sensor load."))
    elif rt < 15:
        out.append(Check(WARN, "Runtime", msg, "A 3S 3300 mAh pack (+80 g) gives ~+50 % runtime."))
    else:
        out.append(Check(PASS, "Runtime", msg))
    burst = bt["c_rating"] * bt["capacity_mah"] / 1000.0
    pk = e["batt_peak_a"]
    if pk == pk and pk > 0.8 * burst:
        out.append(Check(WARN, "Runtime", f"Stand-up battery peak ~{pk:.0f} A vs the pack's {bt['c_rating']}C rating "
                         f"({burst:.0f} A).", "Use a higher-C pack."))
    return out


def _bus_devices(b: Build, host: str):
    devs = []
    for it in b.on(host):
        if not it.part.i2c or it.qty == 0:
            continue
        for k, a in enumerate(it.addrs):
            devs.append((a, it, k))
    return devs


def _strap_suggestion(part: Part, used: set, reserved: set) -> Optional[Tuple[int, str]]:
    i2c = part.i2c or {}
    straps = i2c.get("strap")
    for a in part.i2c_options:
        if a in used or a in reserved:
            continue
        how = straps.get(f"0x{a:02x}", straps.get(f"0x{a:02X}", "")) if isinstance(straps, dict) else (straps or "")
        return a, how
    return None


def _chk_i2c(b: Build) -> List[Check]:
    out: List[Check] = []
    for host in ("mcu", "coprocessor"):
        hp = b.host_part(host)
        if hp is None:
            continue
        hname = _host_name(b, host)
        devs = _bus_devices(b, host)
        if not devs:
            continue
        by_addr: Dict[int, list] = {}
        for a, it, k in devs:
            by_addr.setdefault(a, []).append((it, k))
        reserved: Dict[int, str] = {}
        for a, it, k in devs:
            for r in (it.part.i2c or {}).get("reserved", []) or []:
                ra = parse_addr(r)
                if ra is not None:
                    reserved.setdefault(ra, f"{it.part.name.split(' ')[0]} {(it.part.i2c or {}).get('reserved_note', 'reserved')}")
        used = set(by_addr)
        conflicts = 0
        for a, lst in sorted(by_addr.items()):
            if len(lst) > 1:
                conflicts += 1
                names = [f"{it.part.short} ({it.sensor_name or it.label.split(' (')[0]})" if it.sensor_name
                         else it.label for it, _ in lst]
                movable = [it for it, _ in lst if it.role == "added"] or [lst[-1][0]]
                mv = movable[0]
                sug = _strap_suggestion(mv.part, used, set(reserved))
                if sug:
                    na, how = sug
                    key = mv.sensor_name or mv.sensor_type or mv.part.id
                    fix = (f"Strap the {mv.part.short} to {fmt_addr(na)}{f': {how}' if how else ''}. Then set "
                           f"hardware.i2c_addresses['{key}'] = '{fmt_addr(na)}' and use {fmt_addr(na)} in its driver.")
                    used.add(na)
                else:
                    fix = "No free strap option: move one device to the second bus / the co-processor, or add a TCA9548A mux."
                out.append(Check(FAIL, f"I2C ({hname})", f"Address conflict at {fmt_addr(a)}: " + " and ".join(names)
                                 + " answer the same address.", fix))
            if a in reserved:
                its = [it for it, _ in lst]
                out.append(Check(FAIL, f"I2C ({hname})", f"{its[0].label} at {fmt_addr(a)} collides with the "
                                 f"{reserved[a]}.", "Use another address (TCA9548A: strap A0 for 0x71)."))
                conflicts += 1
        # re-addressed groups
        notes = []
        for it in b.on(host):
            if it.part.i2c and it.qty > 1 and it.part.i2c.get("programmable") and not b.hw.get("i2c_mux"):
                notes.append(f"{it.qty}x {it.part.name.split(' (')[0]} re-addressed at boot to {fmt_addr(it.addrs[0])}-"
                             f"{fmt_addr(it.addrs[-1])} via {it.qty} XSHUT GPIOs")
        if not conflicts:
            groups: Dict[str, List[int]] = {}
            for a, it, k in devs:
                groups.setdefault(it.part.short, []).append(a)
            def _g(nm, aa):
                aa = sorted(set(aa))
                if len(aa) > 2 and aa[-1] - aa[0] == len(aa) - 1:
                    return f"{nm} x{len(aa)} {fmt_addr(aa[0])}-{fmt_addr(aa[-1])}"
                return f"{nm} " + "/".join(fmt_addr(x) for x in aa)
            lst = ", ".join(_g(nm, aa) for nm, aa in sorted(groups.items(), key=lambda kv: min(kv[1])))
            out.append(Check(PASS, f"I2C ({hname})", f"{len(devs)} device{'s' if len(devs) != 1 else ''}, no address conflicts: {lst}.",
                             "", "; ".join(notes)))
        # bus load
        khz_req = float(b.hw.get("i2c_khz" if host == "mcu" else "coprocessor_i2c_khz") or 100)
        max_khz = min(float((it.part.i2c or {}).get("max_khz", 400)) for _, it, _ in devs)
        khz = min(khz_req, max_khz)
        load_bps = 0.0
        parts_load = []
        for it in b.on(host):
            if not it.part.i2c or it.qty == 0:
                continue
            nb = float((it.part.i2c or {}).get("i2c_bytes", 8)) * it.qty * max(it.rate_hz, 0.0) * 9.0
            load_bps += nb
            parts_load.append((nb, it))
        cap = khz * 1000.0 * 0.8
        util = load_bps / cap if cap > 0 else 9.9
        parts_load.sort(key=lambda x: -x[0])
        top = ", ".join(f"{it.part.short}{f' x{it.qty}' if it.qty > 1 else ''} {nb / 1000:.0f} kbit/s"
                        for nb, it in parts_load[:3])
        msg = f"Bus load ~{load_bps / 1000:.0f} kbit/s at {khz:.0f} kHz = {100 * util:.0f} % ({top})."
        if khz_req > max_khz:
            msg += f" The slowest device limits the clock to {max_khz:.0f} kHz."
        fast_ok = max_khz >= 400
        if util > 1.0:
            out.append(Check(FAIL, f"I2C ({hname})", msg, "Raise the clock with Wire.setClock(400000) (all devices support "
                             "400 kHz)" if fast_ok and khz < 400 else "Move high-rate devices to a second bus / co-processor."))
        elif util > 0.7:
            out.append(Check(WARN, f"I2C ({hname})", msg, "Wire.setClock(400000) leaves headroom." if fast_ok and khz < 400
                             else "Lower the sample rates or split the bus."))
        else:
            out.append(Check(PASS, f"I2C ({hname})", msg))
        # pull-ups
        if not b.hw.get("pullups_trimmed"):
            g = sum(1.0 / float((it.part.i2c or {}).get("pullup_k", 10.0)) for it in b.on(host)
                    if it.part.i2c and it.qty > 0 and (it.part.i2c or {}).get("pullup_k"))
            # one set of pull-ups per board (a multi-unit sensor line counts each board)
            g = sum((it.qty if it.qty > 0 else 0) / float((it.part.i2c or {}).get("pullup_k", 10.0)) for it in b.on(host)
                    if it.part.i2c and (it.part.i2c or {}).get("pullup_k"))
            if g > 0:
                r_k = 1.0 / g
                vlog = float(hp.logic_v or 5.0)
                i_ma = vlog / r_k
                if i_ma > 3.0:
                    out.append(Check(WARN, f"I2C ({hname})", f"Pull-ups of {sum(it.qty for it in b.on(host) if it.part.i2c)} "
                                     f"breakouts in parallel ≈ {r_k * 1000:.0f} Ω: {i_ma:.1f} mA sink at {vlog:g} V, above "
                                     "the 3 mA I2C limit (slow edges and stuck bits become likely).",
                                     "Remove the pull-up resistors on all but one or two boards (target 2.2-4.7 kΩ total); "
                                     "then set hardware.pullups_trimmed = true."))
    return out


def _chk_uart(b: Build) -> List[Check]:
    out: List[Check] = []
    for host in ("mcu", "coprocessor"):
        hp = b.host_part(host)
        if hp is None:
            continue
        m = hp["mcu"]
        hname = _host_name(b, host)
        users = []
        for it in b.on(host):
            if it.part.uart and it.qty > 0 and it.part.category != "servo":
                users.append((it, it.part.uart))
        if b.smart_servos and host == "mcu":
            users.append((Item(b.servo, 1, "Dynamixel servo bus"), b.servo.uart))
        if b.coprocessor is not None and str(b.hw.get("coprocessor_link", "usb")).lower() == "uart":
            users.append((Item(b.coprocessor if host == "mcu" else b.mcu, 1,
                               f"Link to the {'co-processor' if host == 'mcu' else 'MCU'}"), {"baud": 115200}))
        free = int(m.get("uarts_free", 0))
        if not users:
            continue
        names = " + ".join(f"{it.label.split(' (')[0]} ({u.get('baud', '')} baud)" for it, u in users)
        msg = f"{len(users)} of {free} spare hardware UARTs used: {names}."
        if hp.id == "arduino_mega":
            msg += " Serial0 stays the USB / CSV log."
        if len(users) > free:
            out.append(Check(FAIL, f"UART ({hname})", msg, "Move a UART device to the co-processor (USB), or use a "
                             "UART-to-I2C bridge (SC16IS750)."))
            continue
        buf = float(m.get("uart_rx_buffer_b", 64))
        streams = [(it, u) for it, u in users if float(u.get("stream_bytes_s", 0)) > 4000]
        if streams and hp["mcu"].get("family") == "avr":
            it, u = streams[0]
            rate = float(u["stream_bytes_s"])
            t_ms = 1000.0 * buf / rate
            out.append(Check(WARN, f"UART ({hname})", msg + f" {it.part.name.split(' (')[0]} streams ~{rate / 1000:.1f} kB/s: "
                             f"the {buf:.0f}-byte RX buffer overflows after {t_ms:.1f} ms whenever loop() blocks "
                             "(18-servo PCA9685 updates, the 1.08 s power-up).",
                             "Put the lidar on the co-processor (its USB adapter), or raise SERIAL_RX_BUFFER_SIZE and "
                             "parse it in serialEvent."))
        elif len(users) == free and free > 0:
            out.append(Check(WARN, f"UART ({hname})", msg + " None is left for a co-processor link or debugging.",
                             "Link the co-processor over USB instead of a UART."))
        else:
            out.append(Check(PASS, f"UART ({hname})", msg))
    return out


def _chk_pins(b: Build) -> List[Check]:
    out: List[Check] = []
    for host in ("mcu", "coprocessor"):
        hp = b.host_part(host)
        if hp is None:
            continue
        m = hp["mcu"]
        hname = _host_name(b, host)
        base = m.get("base_pins", {}) if host == "mcu" else {"digital": 0, "analog": 0}
        dig = float(base.get("digital", 0))
        ana = float(base.get("analog", 0))
        ana_users, dig_users = [], []
        for it in b.on(host):
            if it.qty <= 0:
                continue
            pins = it.part.pins
            d = (pins.get("digital", 0) + pins.get("spi_cs", 0)) * it.qty
            if it.part.i2c and it.qty > 1 and it.part.i2c.get("programmable") and not b.hw.get("i2c_mux"):
                d += int(it.part.i2c.get("readdress_pins", 1)) * it.qty
            a = pins.get("analog", 0) * it.qty
            dig += d
            ana += a
            if a:
                ana_users.append(f"{it.part.short} {a}")
            if d:
                dig_users.append(f"{it.part.short} {d}")
        ext = 0
        if host == "mcu":
            ext = 4 * int(b.hw.get("external_adc") or 0)
        ana_avail = float(m.get("analog_in", 0)) + ext
        dig_avail = float(m.get("digital_io", 0))
        a_msg = (f"Analog inputs: {ana:.0f} used of {ana_avail:.0f}"
                 + (f" ({m.get('analog_in', 0)} on-board + {ext} on ADS1115)" if ext else "")
                 + (f" (battery divider 1, {', '.join(ana_users)})" if ana_users else "") + ".")
        if ana > ana_avail:
            out.append(Check(FAIL, f"Pins ({hname})", a_msg, "Add ADS1115 16-bit I2C ADCs (4 inputs each, "
                             "hardware.external_adc = N), or use smart servos for joint feedback (no pot taps)."))
        elif ana > 0.9 * ana_avail:
            out.append(Check(WARN, f"Pins ({hname})", a_msg, "Almost no analog inputs left."))
        elif ana > 0:
            out.append(Check(PASS, f"Pins ({hname})", a_msg))
        if dig == 0 and ana == 0:
            continue
        d_msg = f"Digital I/O: {dig:.0f} used of {dig_avail:.0f}" + (f" ({', '.join(dig_users)})" if dig_users else "") + "."
        if dig > dig_avail:
            out.append(Check(FAIL, f"Pins ({hname})", d_msg, "Use an I/O expander (MCP23017) or a TCA9548A instead of XSHUT lines."))
        elif dig > 0.9 * dig_avail:
            out.append(Check(WARN, f"Pins ({hname})", d_msg))
        else:
            out.append(Check(PASS, f"Pins ({hname})", d_msg))
    # servo PWM channels
    if not b.smart_servos:
        n_pca = sum(it.qty for it in b.items if it.part.id == "pca9685")
        ch = 16 * n_pca
        ns = b.cfg.num_servos
        if ch < ns:
            out.append(Check(FAIL, "Pins (PWM)", f"{ns} servos but only {ch} PCA9685 channels.", "Add a PCA9685."))
        else:
            out.append(Check(PASS, "Pins (PWM)", f"{ns} servos on {n_pca}x PCA9685 ({ch} channels, 12-bit)."))
    return out


def _chk_logic_level(b: Build) -> List[Check]:
    out: List[Check] = []
    shifted = bool(b.hw.get("level_shifters"))
    for host in ("mcu", "coprocessor"):
        hp = b.host_part(host)
        if hp is None:
            continue
        hv = float(hp.logic_v or 5.0)
        hname = _host_name(b, host)
        bad_in, bad_out = [], []
        for it in b.on(host):
            p = it.part
            if it.qty <= 0 or p.interface_type in ("internal", "CSI-2", "USB 3.1 Gen 1") or p.category == "mcu":
                continue
            if p.category == "radio":
                continue                                    # handled by the radio check
            if hv >= 4.5 and p.logic_v is not None and p.logic_v < 4.5 and not p.io_5v_tolerant:
                bad_in.append(p.name.split(" (")[0])
            if hv < 4.0 and float(p.get("output_v_max", 0) or 0) > hv + 0.3:
                bad_out.append(p.name.split(" (")[0])
        if b.coprocessor is not None and host == "mcu" and str(b.hw.get("coprocessor_link", "usb")).lower() == "uart":
            if abs(float(b.coprocessor.logic_v or 3.3) - hv) > 1.0:
                bad_in.append(f"{b.coprocessor.name.split(' (')[0]} UART link")
        if (bad_in or bad_out) and not shifted:
            parts = []
            if bad_in:
                parts.append(f"{', '.join(bad_in)} {'has' if len(bad_in) == 1 else 'have'} 3.3 V I/O that is not 5 V "
                             f"tolerant, wired to the {hv:g} V {hname}")
            if bad_out:
                parts.append(f"{', '.join(bad_out)} drive{'s' if len(bad_out) == 1 else ''} up to 5 V into the "
                             f"{hv:g} V {hname}")
            out.append(Check(WARN, "Logic level", "; ".join(parts) + ".",
                             "Add a level shifter (TXS0108E / BSS138) or resistor dividers on those lines; then set "
                             "hardware.level_shifters = true."))
        else:
            out.append(Check(PASS, "Logic level", f"{hname} ({hv:g} V I/O): every signal is level-compatible"
                             + (" (level shifters fitted)." if (bad_in or bad_out) else ".")))
    return out


def _chk_compute(b: Build) -> List[Check]:
    out: List[Check] = []
    for host in ("mcu", "coprocessor"):
        hp = b.host_part(host)
        if hp is None:
            continue
        m = hp["mcu"]
        hname = _host_name(b, host)
        caps = set()
        if m.get("csi"):
            caps.add("csi")
        if m.get("dvp") and float(m.get("psram_kb", 0)) > 0:
            caps.add("dvp")
        if m.get("usb_host") == "usb3":
            caps.add("usb3")
        missing = []
        ram = float(m.get("base_ram_bytes", 0))
        users = []
        for it in b.on(host):
            if it.qty <= 0:
                continue
            miss = [r for r in it.part.requires if r not in caps]
            if miss:
                missing.extend((it, r) for r in miss)
                continue                        # cannot run there at all: not counted in the RAM estimate
            rb = it.part.ram_bytes * (it.qty if it.part.ram_bytes < 1000 else 1)
            ram += rb
            if rb >= 200:
                users.append((rb, it))
        ram_avail = (float(m.get("ram_kb", 0)) + float(m.get("psram_kb", 0))) * 1024.0
        util = ram / ram_avail if ram_avail else 9.9
        users.sort(key=lambda x: -x[0])
        def _b(x):
            return f"{x / 1024:.1f} KB" if x < 1024 * 1024 else f"{x / 1048576:.0f} MB"
        top = ", ".join(f"{it.part.short} {_b(rb)}" for rb, it in users[:4])
        base_lbl = "OS + services" if m.get("family") == "linux-sbc" else "firmware"
        msg = (f"RAM estimate {_b(ram)} of {_b(ram_avail)} ({100 * util:.0f} %)"
               + (f": {base_lbl} {_b(m.get('base_ram_bytes', 0))}, {top}" if top else "") + ".")
        need = {"csi": "a CSI camera port", "usb3": "a USB 3 host + Linux (librealsense)", "dvp": "a DVP camera port + PSRAM"}
        if missing:
            miss = "; ".join(f"{it.part.short} needs {need.get(r, r)}" for it, r in missing)
            msg = f"The {hname} cannot run these sensors: {miss}. " + msg
        if missing or util > 1.0:
            if host == "mcu":
                fix = ("Add a co-processor and keep the gait/PID on the Mega: Raspberry Pi 4 (CSI + USB 3: cameras, "
                       "RealSense, lidar over USB, MLX90640) or ESP32-S3 N8R8 (lidar, MLX90640, OV7670). "
                       "Set hardware.coprocessor = 'rpi4'; lidar and cameras are routed to it automatically.")
            else:
                fix = "Use a Raspberry Pi 4/5 (USB 3 + CSI) as the co-processor for these sensors."
            out.append(Check(FAIL, f"Compute ({hname})", msg, fix))
        elif util > 0.75:
            out.append(Check(WARN, f"Compute ({hname})", msg, "Little RAM left for the stack: move buffers to the "
                             "co-processor." if host == "mcu" else "Little RAM left."))
        else:
            out.append(Check(PASS, f"Compute ({hname})", msg))
    return out


def _chk_radio(b: Build) -> List[Check]:
    out: List[Check] = []
    r = b.radio
    if r is None:
        return [Check(WARN, "Radio", "No radio selected: the remote cannot reach the robot.", "Select a radio.")]
    rr = r["radio"]
    host = next((it.host for it in b.items if it.part is r), "mcu")
    hp = b.host_part(host) or b.mcu
    hv = float(hp.logic_v or 5.0)
    hname = _host_name(b, host)
    fam = rr.get("requires_family")
    if fam:
        fams = {b.mcu["mcu"].get("family")} | ({b.coprocessor["mcu"].get("family")} if b.coprocessor else set())
        if fam not in fams:
            out.append(Check(FAIL, "Radio", f"{r.name} needs an {fam.upper()} on the robot (and in the remote); "
                             f"the {hname} has no such radio.", "Use an ESP32-S3 as MCU or co-processor, or keep the NRF24."))
            return out
    if r.get("supply_3v3_only") and hv >= 4.5:
        if r.io_5v_tolerant:
            msg = (f"{r.name.split(' (')[0]} is a 3.3 V part (VCC ≤3.6 V; SPI inputs are 5 V tolerant) on the {hv:g} V {hname}. "
                   f"Its PA/LNA draws ~{r.current_ma('peak'):.0f} mA TX peaks, more than the {hname}'s "
                   f"{float(hp['mcu'].get('onboard_3v3_ma', 50)):.0f} mA 3.3 V pin.")
        else:
            msg = (f"{r.name.split(' (')[0]} needs 3.3 V supply AND 3.3 V logic (NOT 5 V tolerant) on the {hv:g} V {hname}.")
        if b.hw.get("radio_adapter") and r.io_5v_tolerant:
            out.append(Check(PASS, "Radio", msg + " The 5 V to 3.3 V adapter board is fitted."))
        elif r.io_5v_tolerant:
            out.append(Check(WARN, "Radio", msg + " Brown-outs show up as 'NRF24 not responding' and lost packets.",
                             "Fit the 5 V to 3.3 V NRF adapter board (AMS1117 + caps) on the Mega's 5 V, or a 10-100 µF "
                             "capacitor at VCC; then set hardware.radio_adapter = true."))
        else:
            out.append(Check(WARN, "Radio", msg, "Use a 3.3 V regulator and a level shifter (or a 3.3 V MCU / "
                             "co-processor)."))
    else:
        out.append(Check(PASS, "Radio", f"{r.name.split(' (')[0]}: supply and logic levels match the {hname} ({hv:g} V)."))
    if float(rr.get("max_packet_hz", 1000)) < float(b.cfg.control_hz):
        out.append(Check(WARN, "Radio", f"{r.name.split(' (')[0]}: ~{rr['max_packet_hz']} packets/s max "
                         f"({rr.get('airtime_note', 'air time')}), below the ~{b.cfg.control_hz:.0f} Hz remote rate; "
                         f"the link survives the {b.cfg.safety.radio_timeout_s * 1000:.0f} ms timeout, but steering lags.",
                         "Keep the NRF24 / ESP-NOW for teleoperation and use LoRa only for long-range telemetry."))
    if rr.get("rssi") is False:
        out.append(Check(PASS, "Radio", f"Link monitoring: {rr.get('rssi_note', '')} (the Sensor Lab shows the modelled link budget)."))
    return out


def _chk_sensors(b: Build) -> List[Check]:
    out: List[Check] = []
    e = b.est
    for it in b.items:
        if it.qty <= 0:
            continue
        p = it.part
        if p.id == "ina219":
            sh = it.params.get("shunt_mohm") or b.hw.get("shunt_mohm")
            if sh is None and it.params.get("shunt_ohm"):
                sh = float(it.params["shunt_ohm"]) * 1000.0
            sh = float(sh or p.get("shunt_mohm_default", 100))
            i_max = float(p.get("shunt_max_mv", 320)) / sh
            peak = e["rail_peak_a"]
            su = float(e["rail_standup_a"])
            reg = b.regulator["regulator"] if b.regulator is not None else None
            cc = (reg or {}).get("cc_limit_a")
            if cc:                              # the buck's CC limit clamps the stand-up spike
                su = min(su, float(cc) * int((reg or {}).get("units", 1)))
            msg = (f"{it.label.split(' (')[0]} (INA219, {sh:g} mΩ shunt): measures up to ±{i_max:.1f} A; the servo rail peaks "
                   f"at ~{peak:.0f} A walking (~{su:.0f} A at stand-up{', CC-limited' if cc else ''}).")
            if i_max < max(peak, su):
                out.append(Check(WARN, "Sensors", msg + " Readings will saturate.",
                                 "Replace the 0.1 Ω shunt with a 2 mΩ one (±160 A range, ~5 mA steps; "
                                 "hardware.shunt_mohm = 2) or use an INA226 with an external shunt."))
            else:
                out.append(Check(PASS, "Sensors", msg))
        if p.id == "bno055" and it.host == "coprocessor" and b.coprocessor is not None and \
                not b.coprocessor["mcu"].get("i2c_clock_stretching", True):
            out.append(Check(WARN, "Sensors", f"BNO055 uses I2C clock stretching, which the {b.coprocessor.name.split(' (')[0]}'s "
                             "I2C mishandles (corrupted reads).", "Wire the BNO055 to the MCU, or use its UART mode."))
    blocking = [it for it in b.on("mcu") if it.qty > 0 and float(it.part.get("blocking_ms", 0) or 0) > 1000.0 / max(b.cfg.control_hz, 1)]
    if blocking and not b.hw.get("nonblocking_drivers"):
        names = ", ".join(f"{it.part.name.split(' (')[0]} (up to {it.part.get('blocking_ms'):g} ms)" for it in blocking)
        out.append(Check(WARN, "Timing", f"Blocking reads longer than the {1000 / b.cfg.control_hz:.0f} ms control tick: "
                         f"{names}. A blocking driver would stall the gait and the heading PID.",
                         "Use non-blocking drivers (NewPing timer mode, DallasTemperature setWaitForConversion(false)); "
                         "then set hardware.nonblocking_drivers = true."))
    n_added = sum(1 for it in b.items if it.sensor_type)
    if n_added:
        out.append(Check(PASS, "Twin", f"{n_added} simulated sensors (Mk2 virtual prototype). They are observational only: the "
                         "firmware's PID and IR avoidance are unchanged."))
    return out


ALL_CHECKS = (_chk_mass, _chk_servo_rail, _chk_thermal, _chk_logic_power, _chk_runtime, _chk_i2c, _chk_uart,
              _chk_pins, _chk_logic_level, _chk_compute, _chk_radio, _chk_sensors)


def run_checks(b: Build) -> List[Check]:
    out: List[Check] = list(b.problems)
    for fn in ALL_CHECKS:
        try:
            out.extend(fn(b))
        except Exception as ex:          # a broken check must never take the UI down
            out.append(Check(WARN, fn.__name__.replace("_chk_", "").title(), f"check failed: {ex!r}"))
    return out


def validate_hardware(cfg=None, hardware: Optional[dict] = None, sensors: Optional[List[dict]] = None) -> List[Check]:
    """Static hardware checks of a configuration: list of Check(level PASS|WARN|FAIL, area, message, fix)."""
    return run_checks(resolve_build(cfg, hardware, sensors))


def summarize(checks: List[Check], build: Optional[Build] = None) -> dict:
    n = {lv: sum(1 for c in checks if c.level == lv) for lv in (PASS, WARN, FAIL)}
    verdict = FAIL if n[FAIL] else WARN if n[WARN] else PASS
    first = next((c for c in checks if c.level == FAIL), None) or next((c for c in checks if c.level == WARN), None)
    s = dict(verdict=verdict, n_pass=n[PASS], n_warn=n[WARN], n_fail=n[FAIL],
             headline=(first.message if first else "All hardware checks pass."),
             label=C.CATALOG_LABEL)
    if build is not None:
        e = build.est
        s["name"] = getattr(build.cfg, "name", "robot")
        s["budget"] = dict(mass_kg=e["mass_kg"], added_mass_g=e["added_mass_g"], torque_pct=e["torque_pct"],
                           rail_walk_a=e["rail_walk_a"], rail_peak_a=e["rail_peak_a"], logic_w=e["logic_w"],
                           runtime_min=e["runtime_min"], buck_hotspot_c=e.get("buck_hotspot_c", float("nan")),
                           cost_inr=e["cost_inr"], cost_added_inr=e["cost_added_inr"])
    return s


def hardware_report(cfg=None, hardware: Optional[dict] = None, sensors: Optional[List[dict]] = None) -> HardwareReport:
    b = resolve_build(cfg, hardware, sensors)
    checks = run_checks(b)
    return HardwareReport(checks, summarize(checks, b), b)


# ---------------------------------------------------------------------------
# presets
# ---------------------------------------------------------------------------
MK2_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "hexapod_mk2_sensors.json"

# fallback Mk2 suite (SPEC_SENSORS section 4) if configs/hexapod_mk2_sensors.json is not there yet
_MK2_FALLBACK = [
    dict(type="ir_ring", name="ir_ring", params={"count": 8}, mount={"z_mm": 5.0}),
    dict(type="ultrasonic", name="sonar_front", mount={"x_mm": 125.0, "z_mm": 5.0}),
    dict(type="lidar2d", name="lidar", mount={"z_mm": 75.0}),
    dict(type="magnetometer", name="compass", mount={"x_mm": -60.0, "z_mm": 30.0}),
    dict(type="gps", name="gps", mount={"x_mm": -80.0, "z_mm": 32.0}),
    dict(type="barometer", name="baro", mount={"z_mm": 10.0}),
    dict(type="temperature", name="temps"),
    dict(type="foot_force", name="feet"),
    dict(type="servo_feedback", name="servo_fb"),
    dict(type="power_monitor", name="power"),
    dict(type="imu9", name="imu9"),
    dict(type="radio_link", name="radio"),
    dict(type="rgb_camera", name="cam_rgb", mount={"x_mm": 130.0, "z_mm": 15.0}),
    dict(type="depth_camera", name="cam_depth", mount={"x_mm": 128.0, "z_mm": 35.0}),
    dict(type="thermal_camera", name="cam_thermal", mount={"x_mm": 130.0, "z_mm": -5.0}),
    dict(type="gas_sensor", name="gas", mount={"x_mm": -100.0, "z_mm": 20.0}),
]


def mk2_sensor_specs() -> List[dict]:
    """The Mk2 full sensor suite: from configs/hexapod_mk2_sensors.json if present, else the built-in list."""
    try:
        if MK2_CONFIG_PATH.exists():
            d = json.loads(MK2_CONFIG_PATH.read_text(encoding="utf-8"))
            s = [dict(x) for x in d.get("sensors", []) if isinstance(x, dict)]
            if s:
                return s
    except Exception:
        pass
    return [json.loads(json.dumps(x)) for x in _MK2_FALLBACK]


AS_BUILT_HARDWARE: Dict[str, Any] = dict(
    servo_model="mg995", regulator="szbk_20a", logic_regulator="lm2596", sensor_regulator=None,
    battery="lipo_3s_2200", mcu="arduino_mega", coprocessor=None, radio="nrf24_pa_lna", radio_adapter=False,
    enclosure="enclosed", ambient_c=30.0, i2c_khz=100, apply_sensor_mass=False)

MK2_RECOMMENDED_HARDWARE: Dict[str, Any] = dict(
    servo_model="ds3218",            # same footprint, ~1.9x torque: the Mk2 suite adds ~0.6 kg
    regulator="szbk_20a_x2",         # one buck per side (each ~40 % of the single-module heat)
    enclosure="fan",                 # 30 mm fan + vents over the bucks
    logic_regulator="lm2596",        # unchanged: 7.5 V into the Mega VIN
    sensor_regulator="xl4015_5v",    # dedicated 5.1 V rail: Pi 4, lidar, cameras, sensors
    battery="lipo_3s_3300",
    mcu="arduino_mega",              # firmware unchanged: gait + heading PID + IR avoidance
    coprocessor="rpi4", coprocessor_link="usb",
    radio="nrf24_pa_lna", radio_adapter=True,
    i2c_khz=400, pullups_trimmed=True, level_shifters=True, nonblocking_drivers=True,
    external_adc=4,                  # 4x ADS1115: the 18 servo pot taps + feet need > 16 ADC inputs
    i2c_addresses={"power_monitor": "0x44"},   # INA219 off the left PCA9685's 0x40
    shunt_mohm=2.0,
    ambient_c=30.0, apply_sensor_mass=False)

PRESETS: Dict[str, dict] = {
    "as_built": dict(label="As built", hardware=AS_BUILT_HARDWARE, sensors="none",
                     description="The real robot: Mega + 2x PCA9685 + 18x MG995 + MPU-6050 + NRF24 + 2x FC-51, "
                                 "SZBK in the closed shell."),
    "mk2_on_mega": dict(label="Mk2 on the Mega", hardware=AS_BUILT_HARDWARE, sensors="mk2",
                        description="The full Mk2 sensor suite bolted onto the as-built electronics (what not to do)."),
    "mk2_recommended": dict(label="Mk2 recommended", hardware=MK2_RECOMMENDED_HARDWARE, sensors="mk2",
                            description="Mk2 suite with a Raspberry Pi 4 co-processor, 2x SZBK + fan, a 5 V sensor rail, "
                                        "DS3218 servos, INA219 at 0x44."),
}


def preset(name: str) -> Tuple[dict, List[dict]]:
    """(hardware dict, sensor specs) of a preset (deep copies)."""
    p = PRESETS[name]
    hw = json.loads(json.dumps(p["hardware"]))
    sens = mk2_sensor_specs() if p["sensors"] == "mk2" else []
    return hw, sens
