"""Command lines the Studio uses to open the TwinForge app (Simulate) and the Sensor Lab.

From source:  ``[python, -m, hexapod_twin, --config, CFG, --world, W, ...]``
              ``[python, -m, hexapod_twin.sensors.lab, --config, CFG, --world, W]``
Frozen exe:   ``[TwinForge.exe, --config, CFG, --world, W, ...]``
              ``[TwinForge.exe, --sensor-lab, --config, CFG, --world, W]``
"""
from __future__ import annotations

import importlib.util
import sys
from typing import List, Optional

# worlds the Sensor Lab can open (the classic arena / flat / terrain scenarios map to the lab world)
LAB_WORLDS = ["forest", "lab", "grassland", "mountain", "beach", "desert", "mars"]
CLASSIC_SCENARIOS = ("arena", "flat", "terrain")


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_world(scenario: str) -> str:
    """World id for the TwinForge app: the classic arena opens as the 'lab' world."""
    return "lab" if scenario == "arena" else scenario


def lab_world(scenario: str) -> str:
    """World id for the Sensor Lab (it only knows the sandbox worlds)."""
    return scenario if scenario in LAB_WORLDS else "lab"


def app_available() -> bool:
    return frozen() or importlib.util.find_spec("hexapod_twin.app.main") is not None


def sensor_lab_available() -> bool:
    return frozen() or importlib.util.find_spec("hexapod_twin.sensors.lab") is not None


def simulate_command(cfg_path: str, world: str, mode: Optional[str] = None,
                     smoke: Optional[float] = None) -> List[str]:
    base = [sys.executable] if frozen() else [sys.executable, "-m", "hexapod_twin"]
    cmd = base + ["--config", str(cfg_path), "--world", app_world(world)]
    if mode:
        cmd += ["--mode", str(mode).lower()]
    if smoke:
        cmd += ["--smoke", f"{float(smoke):g}"]
    return cmd


def legacy_command(cfg_path: str, scenario: str, mode: Optional[str] = None,
                   smoke: Optional[float] = None) -> List[str]:
    sc = scenario if scenario in CLASSIC_SCENARIOS else "arena"
    base = [sys.executable, "--legacy"] if frozen() else [sys.executable, "-m", "hexapod_twin.sim_app"]
    cmd = base + ["--config", str(cfg_path), "--scenario", sc]
    if mode:
        cmd += ["--mode", str(mode).lower()]
    if smoke:
        cmd += ["--smoke", f"{float(smoke):g}"]
    return cmd


def sensor_lab_command(cfg_path: str, world: str, smoke: Optional[float] = None) -> List[str]:
    base = [sys.executable, "--sensor-lab"] if frozen() else [sys.executable, "-m", "hexapod_twin.sensors.lab"]
    cmd = base + ["--config", str(cfg_path), "--world", lab_world(world)]
    if smoke:
        cmd += ["--smoke", f"{float(smoke):g}"]
    return cmd
