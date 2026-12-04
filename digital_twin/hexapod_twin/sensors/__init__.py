"""Extensible simulated sensor suite ("Mk2 virtual prototype").

The digital twin doubles as a hardware test bench: any sensor can be added as
configuration (``RobotConfig.sensors``) or as a one-file plugin and evaluated in
simulation (data, mass/power/IO budget) before it is bought or wired.

HONESTY: every sensor here is SIMULATED with typical-datasheet noise models (values
approximate). The firmware-faithful control loop is unchanged; these sensors are
observational only (visualised, logged, exported) and never feed the PID/avoidance logic.

Usage::

    from hexapod_twin.config import RobotConfig
    from hexapod_twin.simulation import HexapodSim
    cfg = RobotConfig.load("configs/hexapod_mk2_sensors.json")
    sim = HexapodSim(cfg, "grassland")
    sim.stand_up()
    sim.sensors.latest["gps"].values          # {"lat": ..., "lon": ..., "hdop": ..., ...}

    from hexapod_twin.sensors import SENSOR_TYPES   # type -> class (built-ins + plugins)
"""
from __future__ import annotations

from .base import MjcfContext, Reading, Sensor, CATEGORIES, MOUNT_KEYS
from .registry import (DISCOVERY_ERRORS, DISCOVERY_LOG, SENSOR_TYPES, SOURCES, catalogue, create,
                       discover, get_type, load_plugin_file, plugin_dirs, register)


def __getattr__(name):
    # lazy: the suite imports mujoco helpers; keep `import hexapod_twin.sensors` light
    if name in ("SensorSuite", "sensor_mjcf"):
        from . import suite
        return getattr(suite, name)
    raise AttributeError(name)


discover()

__all__ = ["Reading", "Sensor", "MjcfContext", "CATEGORIES", "MOUNT_KEYS", "SENSOR_TYPES", "SOURCES",
           "DISCOVERY_ERRORS", "DISCOVERY_LOG", "discover", "register", "get_type", "create", "catalogue",
           "load_plugin_file", "plugin_dirs", "SensorSuite", "sensor_mjcf"]
