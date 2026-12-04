"""Hardware catalogue, validator and BOM for the Mk2 virtual prototype ("the twin is a hardware test bench").

    from hexapod_twin.hardware import catalog, validate_hardware, hardware_report, build_bom, PRESETS
    rep = hardware_report(cfg)                 # cfg.hardware / cfg.sensors, or hardware=..., sensors=...
    print(rep.verdict, rep.summary["headline"])
    for c in rep.sorted_checks(): print(c.level, c.area, c.message, "->", c.fix)
    bom = build_bom(cfg); bom.to_markdown(); bom.to_csv("bom.csv")

All values are TYPICAL / APPROXIMATE datasheet values and prices are approximate
INR. The added sensors are simulated (Mk2 payload, virtual prototype).
"""
from . import catalog
from .catalog import CATALOG_LABEL, Part
from .validate import (AS_BUILT_HARDWARE, DEFAULT_HARDWARE, FAIL, MK2_RECOMMENDED_HARDWARE, PASS, PRESETS, WARN,
                       Build, Check, HardwareReport, Item, config_hardware, config_sensors, hardware_report,
                       mk2_sensor_specs, preset, resolve_build, sensor_types, summarize, validate_hardware)
from .bom import Bom, build_bom

__all__ = ["catalog", "Part", "CATALOG_LABEL", "Check", "Item", "Build", "HardwareReport", "validate_hardware",
           "hardware_report", "resolve_build", "summarize", "PRESETS", "preset", "mk2_sensor_specs",
           "AS_BUILT_HARDWARE", "MK2_RECOMMENDED_HARDWARE", "DEFAULT_HARDWARE", "PASS", "WARN", "FAIL",
           "config_hardware", "config_sensors", "sensor_types", "Bom", "build_bom"]
