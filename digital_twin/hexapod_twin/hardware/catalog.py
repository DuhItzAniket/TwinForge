"""Hardware catalogue: typical datasheet values of candidate parts (Mk2 virtual prototype).

``catalog.json`` lists servos, regulators, batteries, MCUs / co-processors,
radios, the robot's existing boards and one or more parts per sensor type.
Every value is a TYPICAL / APPROXIMATE module value and prices are approximate
INR street prices; see ``CATALOG_LABEL``.

    from hexapod_twin.hardware import catalog
    p = catalog.get("INA219")              # by id or alias (case/punctuation-insensitive)
    p.i2c_default                          # 0x40
    catalog.by_category("servo")           # [Part, ...]
    catalog.part_for_sensor("lidar2d")     # default part of a sensor type
    catalog.servo_config("ds3218", 6.0)    # -> config.ServoConfig
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

CATALOG_PATH = Path(__file__).resolve().with_name("catalog.json")

CATEGORIES = ("servo", "regulator", "battery", "mcu", "radio", "existing", "accessory", "sensor")
CATEGORY_LABELS = {
    "servo": "Servos", "regulator": "Regulators", "battery": "Batteries", "mcu": "MCUs / co-processors",
    "radio": "Radios", "existing": "Existing boards", "accessory": "Accessories", "sensor": "Sensors",
}

# default catalogue part for each built-in sensor type (SPEC_SENSORS section 4)
SENSOR_DEFAULT_PART = {
    "ir_ring": "vl53l0x", "ultrasonic": "hcsr04", "lidar2d": "rplidar_a1", "magnetometer": "qmc5883l",
    "gps": "neo6m", "barometer": "bme280", "temperature": "ds18b20", "foot_force": "fsr402",
    "servo_feedback": "servo_pot_tap", "power_monitor": "ina219", "imu9": "bno055", "radio_link": "radio_rssi_model",
    "rgb_camera": "picam_v2", "depth_camera": "realsense_d435", "thermal_camera": "mlx90640", "gas_sensor": "mq135",
}


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def parse_addr(a) -> Optional[int]:
    """'0x40' / '64' / 64 -> 64; None for anything unparsable."""
    if a is None or a == "":
        return None
    if isinstance(a, bool):
        return None
    if isinstance(a, (int, float)):
        return int(a)
    s = str(a).strip().lower()
    try:
        return int(s, 16) if s.startswith("0x") else int(s)
    except ValueError:
        return None


def fmt_addr(a: Optional[int]) -> str:
    return "—" if a is None else f"0x{a:02X}"


class Part:
    """A catalogue entry: a thin, read-only wrapper over the JSON dict."""

    def __init__(self, d: dict):
        self.d = d

    def __getitem__(self, k):
        return self.d[k]

    def get(self, k, default=None):
        return self.d.get(k, default)

    def __repr__(self) -> str:
        return f"Part({self.id!r}, {self.name!r})"

    # --- common fields ---------------------------------------------------
    @property
    def id(self) -> str:
        return self.d["id"]

    @property
    def name(self) -> str:
        return self.d.get("name", self.id)

    @property
    def category(self) -> str:
        return self.d.get("category", "")

    @property
    def mass_g(self) -> float:
        return float(self.d.get("mass_g", 0.0) or 0.0)

    def current_ma(self, which: str = "typ") -> float:
        c = self.d.get("current_ma") or {}
        return float(c.get(which, c.get("typ", 0.0)) or 0.0)

    @property
    def price_inr(self) -> float:
        return float(self.d.get("price_inr_approx", 0.0) or 0.0)

    @property
    def notes(self) -> str:
        return self.d.get("notes", "")

    @property
    def logic_v(self) -> Optional[float]:
        v = self.d.get("logic_v")
        return float(v) if v is not None else None

    @property
    def io_5v_tolerant(self) -> bool:
        return bool(self.d.get("io_5v_tolerant", True))

    @property
    def supply(self) -> dict:
        return self.d.get("supply_v") or {}

    @property
    def interface(self) -> dict:
        return self.d.get("interface") or {}

    @property
    def interface_type(self) -> str:
        return self.interface.get("type", "")

    @property
    def i2c(self) -> Optional[dict]:
        return self.interface.get("i2c")

    @property
    def i2c_default(self) -> Optional[int]:
        i = self.i2c
        return parse_addr(i.get("default")) if i else None

    @property
    def i2c_options(self) -> List[int]:
        i = self.i2c or {}
        return [a for a in (parse_addr(x) for x in i.get("options", [])) if a is not None]

    @property
    def uart(self) -> Optional[dict]:
        return self.interface.get("uart")

    @property
    def pins(self) -> dict:
        return self.interface.get("pins") or {}

    @property
    def requires(self) -> List[str]:
        return list(self.d.get("requires", []))

    @property
    def ram_bytes(self) -> float:
        return float(self.d.get("ram_bytes", 0) or 0)

    @property
    def rate_hz(self) -> float:
        return float(self.d.get("rate_hz", 0) or 0)

    @property
    def short(self) -> str:
        """Short display name: the first alias ("INA219", "RPLIDAR"), else the name before any '('."""
        al = self.d.get("aliases") or []
        return str(al[0]) if al else self.name.split(" (")[0]

    def interface_label(self) -> str:
        t = self.interface_type
        if self.i2c:
            return f"I2C {fmt_addr(self.i2c_default)}"
        if self.uart:
            return f"{t} {self.uart.get('baud', '')}".strip()
        return t or "—"

    def short_specs(self) -> str:
        """One line of key specs for the UI."""
        bits = []
        if self.category == "servo":
            s = self.d["servo"]
            t = s["stall_torque_kgcm"][-1]
            bits.append(f"{t[1]:.1f} kg·cm @ {t[0]:g} V")
            bits.append(f"stall {s['stall_current_a']:g} A")
            bits.append("feedback" if s.get("feedback") else "no feedback")
        elif self.category == "regulator":
            r = self.d["regulator"]
            n = r.get("units", 1)
            bits.append(f"{'2x ' if n > 1 else ''}{r['continuous_a']:g} A cont. ({r['continuous_a_cooled']:g} A cooled), "
                        f"{r['peak_a']:g} A peak")
            bits.append(f"η ~{100 * r['efficiency_typ']:.0f} %")
        elif self.category == "battery":
            b = self.d["battery"]
            wh = b["cells"] * 3.7 * b["capacity_mah"] / 1000
            bits.append(f"{b['cells']}S {b['capacity_mah']} mAh {b['c_rating']}C, {wh:.1f} Wh")
        elif self.category == "mcu":
            m = self.d["mcu"]
            ram = m["ram_kb"]
            ram_s = f"{ram / 1048576:.0f} GB" if ram >= 1048576 else f"{ram:g} KB"
            bits.append(f"{m['clock_mhz']} MHz, {ram_s} RAM, {self.logic_v:g} V I/O")
            bits.append(f"{m['uarts_free']} free UART, {m['analog_in']} ADC")
        elif self.category == "radio":
            r = self.d["radio"]
            bits.append(f"{r['band']}, ≤{r['max_packet_hz']} pkt/s, ~{r['range_m']} m")
        else:
            if self.d.get("range"):
                bits.append(str(self.d["range"]))
            bits.append(self.interface_label())
        bits.append(f"{self.mass_g:g} g")
        if self.price_inr:
            bits.append(f"~₹{self.price_inr:,.0f}")
        return " · ".join(bits)


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def raw(path: Optional[Path] = None) -> dict:
    return _load(str(path or CATALOG_PATH))


def meta() -> dict:
    return raw().get("_meta", {})


CATALOG_LABEL = ("Typical / approximate datasheet values; prices approx. INR (Indian online retail, late 2026). "
                 "Mk2 payload: virtual prototype, simulated sensors.")


@lru_cache(maxsize=4)
def _index(path: str):
    parts = [Part(p) for p in _load(path)["parts"]]
    by_id: Dict[str, Part] = {}
    alias: Dict[str, Part] = {}
    for p in parts:
        if p.id in by_id:
            raise ValueError(f"duplicate catalogue id {p.id!r}")
        by_id[p.id] = p
    for p in parts:
        for a in [p.id, p.name] + list(p.get("aliases", [])):
            alias.setdefault(_norm(a), p)
    return parts, by_id, alias


def parts() -> List[Part]:
    return list(_index(str(CATALOG_PATH))[0])


def _match_spec(d: dict) -> Optional[Part]:
    """Closest catalogue battery for a systems-layer battery dict ({cells, capacity_mah, ...}), else by name."""
    if d.get("name"):
        _, _, alias = _index(str(CATALOG_PATH))
        p = alias.get(_norm(d["name"]))
        if p is not None:
            return p
    if "cells" not in d:
        return None
    try:
        cells, cap = int(d["cells"]), float(d.get("capacity_mah", 0.0))
    except (TypeError, ValueError):
        return None
    best, best_err = None, None
    for p in by_category("battery"):
        b = p["battery"]
        if int(b.get("cells", 0)) != cells:
            continue
        err = abs(float(b.get("capacity_mah", 0.0)) - cap)
        if best is None or err < best_err:
            best, best_err = p, err
    return best


def get(key) -> Optional[Part]:
    """Part by id, name or alias (case / punctuation-insensitive); None if unknown or empty."""
    if key is None or key == "" or (isinstance(key, str) and key.lower() in ("none", "null")):
        return None
    if isinstance(key, Part):
        return key
    if isinstance(key, dict):                     # {"part": id, ...} or a systems-layer spec dict
        d = key
        key = d.get("part") or d.get("id")
        if not key:
            return _match_spec(d)
    _, by_id, alias = _index(str(CATALOG_PATH))
    return by_id.get(str(key)) or alias.get(_norm(key))


def require(key) -> Part:
    p = get(key)
    if p is None:
        raise KeyError(f"unknown catalogue part {key!r}")
    return p


def by_category(cat: str) -> List[Part]:
    return [p for p in parts() if p.category == cat]


def parts_for_sensor(sensor_type: str) -> List[Part]:
    return [p for p in parts() if p.get("sensor_type") == sensor_type]


def part_for_sensor(sensor_type: str, params: Optional[dict] = None) -> Optional[Part]:
    """Default catalogue part of a sensor type (GPS with ``rtk`` -> ZED-F9P); None for unknown types."""
    params = params or {}
    if sensor_type == "gps" and params.get("rtk"):
        return get("zed_f9p")
    pid = SENSOR_DEFAULT_PART.get(sensor_type)
    if pid:
        return get(pid)
    opts = parts_for_sensor(sensor_type)
    return opts[0] if opts else None


def mcus(role: str = "mcu") -> List[Part]:
    return [p for p in by_category("mcu") if role in p["mcu"].get("roles", ["mcu"])]


def regulators(rail: str = "servo") -> List[Part]:
    return [p for p in by_category("regulator") if p["regulator"].get("rail") == rail]


# ---------------------------------------------------------------------------
# servos -> ServoConfig
# ---------------------------------------------------------------------------
def _line(points, v: float) -> float:
    """Value at v of the straight line through datasheet points [[V, x], ...]."""
    pts = sorted((float(a), float(b)) for a, b in points)
    if len(pts) == 1:
        return pts[0][1]
    (v0, x0), (v1, x1) = pts[0], pts[-1]
    return x0 + (x1 - x0) * (v - v0) / (v1 - v0)


def servo_supply_v(part, battery=None) -> float:
    """Natural supply voltage: 6.0 V for hobby servos on a buck rail, the pack voltage for smart servos."""
    p = require(part)
    nom = float(p.supply.get("nom", 6.0))
    return nom


def servo_config(part, supply_v: Optional[float] = None, base=None):
    """A ``config.ServoConfig`` for a catalogue servo at ``supply_v``.

    ServoConfig interpolates torque and *angular speed* linearly between its
    4.8 V and 6.0 V anchors, so the anchors are chosen on the straight line
    through the datasheet points; the value at the supply voltage is then exact.
    Simulation-only tuning (stall error, armature, friction) is kept from ``base``.
    """
    import dataclasses
    import math
    from ..config import ServoConfig
    p = require(part)
    s = p["servo"]
    v = float(supply_v if supply_v is not None else servo_supply_v(p))
    base = base or ServoConfig()
    t48, t6 = _line(s["stall_torque_kgcm"], 4.8), _line(s["stall_torque_kgcm"], 6.0)
    w = [[a, math.radians(60.0) / b] for a, b in s["speed_s60"]]          # rad/s, linear in V
    w48, w6 = max(0.5, _line(w, 4.8)), max(0.5, _line(w, 6.0))
    return dataclasses.replace(
        base, model=p.get("aliases", [p.id])[0] if p.get("aliases") else p.id, supply_v=v,
        stall_torque_kgcm_4v8=round(t48, 4), stall_torque_kgcm_6v=round(t6, 4),
        speed_s60_4v8=round(math.radians(60.0) / w48, 5), speed_s60_6v=round(math.radians(60.0) / w6, 5),
        stall_current_a=float(s["stall_current_a"]), idle_current_a=float(s["idle_current_a"]),
        mass_g=p.mass_g, dims_mm=list(s.get("dims_mm", base.dims_mm)))


def servo_part_for_config(servo_cfg) -> Optional[Part]:
    """Best catalogue match of a ServoConfig (by model name)."""
    return get(getattr(servo_cfg, "model", None))


def check_catalog() -> List[str]:
    """Structural self-check of catalog.json; returns problems (empty = OK)."""
    probs = []
    need = {"servo": "servo", "regulator": "regulator", "battery": "battery", "mcu": "mcu", "radio": "radio"}
    for p in parts():
        for k in ("id", "category", "name", "mass_g", "price_inr_approx", "notes"):
            if k not in p.d:
                probs.append(f"{p.id}: missing {k}")
        if p.category not in CATEGORIES:
            probs.append(f"{p.id}: unknown category {p.category}")
        if p.category in need and need[p.category] not in p.d:
            probs.append(f"{p.id}: missing '{need[p.category]}' block")
        if p.category not in ("battery",) and "current_ma" not in p.d:
            probs.append(f"{p.id}: missing current_ma")
        if p.i2c and p.i2c_default is None:
            probs.append(f"{p.id}: bad I2C default address")
    for t, pid in SENSOR_DEFAULT_PART.items():
        if get(pid) is None:
            probs.append(f"sensor type {t}: default part {pid} missing")
    return probs
