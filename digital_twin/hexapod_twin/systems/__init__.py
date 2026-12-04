"""Engineering-physics layer of the robotics digital-twin platform.

Actuators, the power system and a whole-robot thermal network, on top of the
MuJoCo rigid-body simulation. Everything here is OFF unless the robot config
asks for it (``cfg.hardware["systems"] = True``), so the default robot stays
bit-identical.

    hexapod_twin.systems.actuator_db   ActuatorProfile + built-in datasheet table, apply_profile()
    hexapod_twin.systems.actuators     ActuatorModel: command latency (delay line + PWM-frame ZOH),
                                       deadband, voltage / temperature torque limits, per-joint telemetry
    hexapod_twin.systems.power_system  PowerSystem: battery (C rating -> internal resistance),
                                       regulators, rails, power tree, energy ledger
    hexapod_twin.systems.thermal       ThermalNetwork (whole-robot component heating)
    hexapod_twin.systems.robot_systems RobotSystems: the facade HexapodSim creates as ``sim.systems``

All parameters are TYPICAL datasheet values or documented ESTIMATES.
"""
from __future__ import annotations

__all__ = ["systems_enabled", "couple_enabled"]


def _hw(cfg) -> dict:
    hw = getattr(cfg, "hardware", None)
    return hw if isinstance(hw, dict) else {}


def systems_enabled(cfg) -> bool:
    """True when the robot config switches the engineering-physics layer on."""
    return bool(_hw(cfg).get("systems"))


def couple_enabled(cfg) -> bool:
    """True when the systems models may change the physics (voltage sag, derating, failures)."""
    return bool(_hw(cfg).get("systems")) and bool(_hw(cfg).get("couple_physics"))
