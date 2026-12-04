"""TwinForge Robot Library: the projects shown on the main menu.

A *project* is a robot definition (a JSON config in ``configs/``) plus how it is
presented. Choosing a project selects the config used by Simulate, Sensor Lab
and Studio (``settings.project``).

Legged robots are implemented; wheeled rovers, arms and drones are roadmap
cards (``status == "roadmap"``) that cannot be selected yet.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

DEFAULT_PROJECT = "hexapod_h1"
SENSOR_FALLBACK = "hexapod_mk2"          # Sensor Lab uses this when the selected robot has no sensors

# status -> (badge text, colour)
STATUS_BADGES = {
    "built": ("PHYSICAL ROBOT", (98, 202, 126)),
    "virtual": ("VIRTUAL PROTOTYPE", (96, 168, 236)),
    "variant": ("DESIGN VARIANT", (240, 202, 120)),
    "custom": ("CONFIGURATOR", (240, 202, 120)),
    "roadmap": ("COMING SOON", (130, 146, 162)),
}


@dataclass
class Project:
    id: str
    title: str
    kind: str                            # short type line, e.g. "Hexapod · 18 servos"
    description: str
    config: Optional[str] = None         # file name in configs/ (None: no robot yet / Studio default)
    status: str = "variant"              # built | virtual | variant | custom | roadmap
    features: Tuple[str, ...] = ()
    image: Optional[str] = None          # app/assets/projects/<image>.jpg
    accent: Tuple[int, int, int] = (212, 166, 74)
    icon: str = ""                       # procedural icon for cards without an image

    @property
    def selectable(self) -> bool:
        return self.status not in ("roadmap",)

    @property
    def opens_studio(self) -> bool:
        return self.status == "custom"


PROJECTS: List[Project] = [
    Project("hexapod_h1", "Hexapod H1", "Hexapod · 18 servos · tripod gait",
            "The physically built robot: MG995 legs, IMU heading PID and IR obstacle avoidance. "
            "Its firmware logic runs in the loop against the MuJoCo model.",
            "hexapod_default.json", "built", ("Firmware in the loop", "IR avoidance", "Heading PID"),
            image="hexapod_h1"),
    Project("hexapod_mk2", "Hexapod Mk2", "Hexapod · 16 sensors · systems model",
            "Virtual prototype of the next revision: lidar, depth, RGB and thermal cameras, GPS, compass, "
            "foot force and more, with actuator, power and thermal models.",
            "hexapod_mk2_sensors.json", "virtual", ("Sensor suite", "Power tree", "Thermal network"),
            image="hexapod_mk2", accent=(96, 168, 236)),
    Project("quadruped", "Quadruped", "Quadruped · 12 servos · wave gait",
            "Four-legged variant built from the same MG995 legs and controller, generated from a JSON "
            "definition.", "quadruped_example.json", "variant", ("Same controller", "12 DOF"),
            image="quadruped"),
    Project("octopod", "Octopod", "Octopod · 24 servos · tripod gait",
            "Eight-legged variant: more support, lower torque per leg, same firmware-derived controller.",
            "octopod_example.json", "variant", ("Same controller", "24 DOF"), image="octopod"),
    Project("custom", "Custom robot", "Open in Studio",
            "Define your own legged robot in the Studio configurator: legs, links, servos, battery and "
            "sensors, then simulate it here.", None, "custom", ("Configurator", "Auto-tune"), icon="custom"),
    Project("rover", "Wheeled rover", "Roadmap",
            "Differential and skid-steer rovers with wheel-terrain contact.", None, "roadmap", icon="rover"),
    Project("arm", "Robot arm", "Roadmap",
            "Serial manipulators with inverse kinematics and pick-and-place tasks.", None, "roadmap", icon="arm"),
    Project("drone", "Drone", "Roadmap",
            "Multirotors with rotor thrust, battery sag and wind.", None, "roadmap", icon="drone"),
]

_BY_ID = {p.id: p for p in PROJECTS}


def get(pid: Optional[str]) -> Project:
    """Project by id; unknown or non-selectable ids fall back to Hexapod H1."""
    p = _BY_ID.get(pid or "")
    if p is None or not p.selectable or p.opens_studio:
        p = _BY_ID[DEFAULT_PROJECT]
    return p


def available() -> List[Project]:
    return [p for p in PROJECTS if p.status != "roadmap"]


def roadmap() -> List[Project]:
    return [p for p in PROJECTS if p.status == "roadmap"]


def config_path(p: Project) -> Optional[Path]:
    """Absolute path of the project's robot JSON, or None if it has none / it is missing."""
    if not p.config:
        return None
    from .. import paths
    cp = paths.configs_dir() / p.config
    return cp if cp.is_file() else None


def has_sensors(path: Optional[Path]) -> bool:
    """True if the robot JSON defines a sensor suite."""
    if path is None:
        return False
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return bool(data.get("sensors"))
    except Exception:
        return False


def sensor_lab_project(selected: Project) -> Tuple[Project, bool]:
    """(project to open in Sensor Lab, fell_back). Robots without sensors use the Mk2."""
    if has_sensors(config_path(selected)):
        return selected, False
    return _BY_ID[SENSOR_FALLBACK], True


def image_path(p: Project) -> Optional[Path]:
    if not p.image:
        return None
    from .. import paths
    for ext in (".jpg", ".png"):
        q = paths.asset_path("projects", p.image + ext)
        if q.is_file():
            return q
    return None
