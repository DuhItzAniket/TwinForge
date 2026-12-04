"""RobotConfig + scenario -> MuJoCo MJCF / MjModel + ModelInfo.

Units in the model: m, kg, rad. Joint axes are chosen so that
**qpos = firmware angle (rad)**:

* coxa axis (0,0,-1) for left legs, (0,0,+1) for right legs (leg frame, x outward),
* femur axis (0,-1,0)  (+ = up),
* tibia axis (0,-1,0)  (+ = foot outward). Note: SPEC section 2 suggested
  (0,1,0) for the tibia, but with the firmware FK (tibia direction angle =
  femur + tibia - 90 deg in the r-z plane) both pitch joints rotate the same
  way; this is verified by tests/test_core.py (MuJoCo FK == analytic FK).

Scenarios: ``flat``, ``arena`` (4 x 4 m walled room with obstacles) and
``terrain`` (bumps + a gentle ramp). ``seed`` = 0 gives the canonical layout,
other seeds jitter the arena obstacles / terrain bumps.

Geom groups: 0 = world (floor, walls, obstacles), 1 = world decoration,
2 = robot visuals, 3 = robot collision proxies (hidden by default).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import RobotConfig
from .kinematics import LegGeom, ik, leg_layout, neutral_foot

MM = 0.001
SCENARIOS = ("flat", "arena", "terrain")

# Colours (linear RGBA)
C_SHELL = "0.105 0.108 0.115 1"
C_SHELL_TOP = "0.145 0.150 0.160 1"
C_SEAM = "0.045 0.046 0.050 1"
C_LINK = "0.035 0.035 0.038 1"
C_SERVO = "0.105 0.108 0.118 1"
C_HORN = "0.80 0.80 0.78 1"
C_FOOT = "0.12 0.12 0.12 1"
C_ORANGE = "1.0 0.45 0.05 1"
C_RED = "0.75 0.08 0.06 1"
C_BROWN = "0.30 0.17 0.08 1"
C_PCB_BLUE = "0.08 0.22 0.55 1"
C_GOLD = "0.83 0.65 0.29 1"


@dataclass
class ModelInfo:
    """Ids / addresses the controller, simulator and apps need.

    Arrays indexed [leg][joint] follow the firmware leg order (leg_layout()).
    """
    num_legs: int
    dof: int
    leg_names: List[str]
    joint_names: List[List[str]]
    qpos_adr: np.ndarray              # (n, dof) int
    qvel_adr: np.ndarray              # (n, dof) int
    act_id: np.ndarray                # (n, dof) int
    act_flat: np.ndarray              # (n*dof,) actuator ids in firmware servo order
    qpos_flat: np.ndarray
    qvel_flat: np.ndarray
    root_qpos_adr: int
    root_qvel_adr: int
    torso_body_id: int
    torso_geom_ids: List[int]
    robot_geom_ids: List[int]
    robot_body_ids: List[int]
    foot_site_id: np.ndarray          # (n,) site at the tibia tip (IK/FK point)
    foot_geom_id: np.ndarray          # (n,)
    foot_touch_adr: np.ndarray        # (n,) sensordata address of the touch sensor
    imu_site_id: int
    gyro_adr: int
    accel_adr: int
    quat_adr: int                     # framequat (truth) of the IMU site
    ir_names: List[str]
    ir_site_id: List[int]             # centre ray site per IR sensor
    ir_ray_site_ids: List[List[int]]  # all rays (cone) per IR sensor
    ir_rangefinder_adr: List[int]     # rangefinder sensordata address per sensor (centre ray)
    ir_range_m: List[float]
    floor_geom_id: int
    obstacle_geom_ids: List[int]
    wall_geom_ids: List[int]
    world_geom_ids: List[int]
    kp: np.ndarray                    # (n*dof,) actuator position gain
    kv: np.ndarray
    forcerange: np.ndarray            # (n*dof,) N*m
    spawn_pos: Tuple[float, float, float]
    spawn_yaw: float
    rest_qpos_joints: np.ndarray      # (n*dof,) joint angles of the resting (servos off) pose
    scenario: str = "flat"
    camera_names: List[str] = field(default_factory=list)
    # v2 (worlds): every geom that counts as FLOOR (terrain, floor planes); legacy = [floor]
    floor_geom_ids: List[int] = field(default_factory=list)
    world_id: str = ""                # registered world id, "" for flat/arena/terrain
    bounds_radius: float = 0.0        # walkable radius of a world (0 = n/a)


# ==========================================================================
# Helpers
# ==========================================================================
def _f(*v) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def _look_xyaxes(pos, target) -> str:
    p, t = np.asarray(pos, float), np.asarray(target, float)
    d = t - p
    d /= np.linalg.norm(d)
    right = np.cross(d, [0, 0, 1.0])
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, d)
    return _f(*right, *up)


def _polygon(legs: List[LegGeom], margin_mm: float) -> np.ndarray:
    """Body outline (k,2) in mm: mount points pushed radially outward."""
    pts = []
    for L in legs:
        p = np.array([L.x_mm, L.y_mm])
        r = np.linalg.norm(p)
        pts.append(p + (p / r) * margin_mm if r > 1e-6 else p)
    pts = np.array(pts)
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    return pts[np.argsort(ang)]


def _prism_vertices(poly_mm: np.ndarray, z0_mm: float, z1_mm: float,
                    scale0: float = 1.0, scale1: float = 1.0) -> str:
    v = []
    for s, z in ((scale0, z0_mm), (scale1, z1_mm)):
        for x, y in poly_mm:
            v.extend([x * s * MM, y * s * MM, z * MM])
    return _f(*v)


def _box_inertia(m, sx, sy, sz):
    return _f(m / 12 * (sy ** 2 + sz ** 2), m / 12 * (sx ** 2 + sz ** 2), m / 12 * (sx ** 2 + sy ** 2))


def rest_pose_angles(cfg: RobotConfig, legs: List[LegGeom]) -> Tuple[np.ndarray, float]:
    """Joint angles (deg, (n,dof)) and coxa-plane height (m) of the robot lying
    on its belly with the servos off and the legs in the sit spread."""
    h_rest = cfg.body_thickness_mm / 2.0 + 0.5
    ang = []
    for L in legs:
        a, _ = ik(cfg, L, neutral_foot(cfg, L, cfg.stance.sit_reach_mm, h_rest))
        ang.append(a)
    return np.array(ang), h_rest * MM


# ==========================================================================
# Scenario geometry
# ==========================================================================
ARENA_HALF = 2.0
ARENA_SPAWN = (-1.25, -0.25, 0.0)    # x, y, yaw(rad)

# kind, x, y, size..., yaw_deg, material   (box: half-x, half-y, half-z; cyl: radius, half-height)
_ARENA_OBSTACLES = [
    ("box", 0.07, -0.17, 0.20, 0.30, 0.13, 0.0, "obs_wood"),
    ("box", -1.10, -0.95, 0.28, 0.14, 0.12, -26.0, "obs_slate"),
    ("cyl", 0.88, -1.12, 0.15, 0.13, 0.0, 0.0, "obs_orange"),
    ("box", 1.15, 0.52, 0.16, 0.16, 0.15, -14.0, "obs_slate"),
    ("cyl", 0.60, 0.97, 0.14, 0.17, 0.0, 0.0, "obs_teal"),
    ("cyl", -0.77, 0.94, 0.16, 0.15, 0.0, 0.0, "obs_orange"),
    ("box", 1.82, -0.56, 0.18, 0.30, 0.14, 0.0, "obs_wood"),
]


def _world_xml(cfg: RobotConfig, scenario: str, seed: int) -> Tuple[str, Tuple[float, float, float]]:
    """Return (worldbody xml, spawn (x, y, yaw))."""
    s = cfg.sim
    rng = np.random.default_rng(seed)
    fr = f'friction="{s.floor_friction} 0.02 0.002"'
    solref = _f(*s.contact_solref)
    solimp = _f(*s.contact_solimp)
    out = []
    W = 'contype="1" conaffinity="2" group="0"'
    if scenario == "arena":
        floor_half = ARENA_HALF + 2.6
    elif scenario == "terrain":
        floor_half = 8.0
    else:
        floor_half = 15.0
    if scenario == "arena":
        out.append('<light name="arena_key" pos="0.6 -0.9 6.5" dir="-0.09 0.14 -1" cutoff="42" exponent="0" '
                   'diffuse="0.34 0.33 0.32" specular="0.25 0.25 0.25" castshadow="true"/>')
    out.append(f'<geom name="floor" type="plane" size="{floor_half} {floor_half} 0.05" material="floor" '
               f'{fr} solref="{solref}" solimp="{solimp}" {W}/>')
    spawn = (0.0, 0.0, 0.0)
    if scenario == "arena":
        A, t, h = ARENA_HALF, 0.04, 0.28
        for nm, x, y, sx, sy in (("wall_n", 0, A + t, A + 2 * t, t), ("wall_s", 0, -A - t, A + 2 * t, t),
                                 ("wall_e", A + t, 0, t, A), ("wall_w", -A - t, 0, t, A)):
            out.append(f'<geom name="{nm}" type="box" pos="{_f(x, y, h / 2)}" size="{_f(sx, sy, h / 2)}" '
                       f'material="wall" {fr} {W}/>')
            # gold cap strip on top of the walls (decoration)
            out.append(f'<geom name="{nm}_cap" type="box" pos="{_f(x, y, h + 0.0025)}" '
                       f'size="{_f(sx + 0.002, sy + 0.002, 0.0025)}" material="wallcap" contype="0" conaffinity="0" group="1"/>')
        for i, (kind, x, y, a, b, c, yaw, mat) in enumerate(_ARENA_OBSTACLES):
            if seed:
                x += rng.uniform(-0.12, 0.12)
                y += rng.uniform(-0.12, 0.12)
                yaw += rng.uniform(-25, 25)
            if kind == "box":
                out.append(f'<geom name="obs_{i}" type="box" pos="{_f(x, y, c)}" size="{_f(a, b, c)}" '
                           f'euler="0 0 {math.radians(yaw):.5f}" material="{mat}" {fr} {W}/>')
            else:
                out.append(f'<geom name="obs_{i}" type="cylinder" pos="{_f(x, y, b)}" size="{_f(a, b)}" '
                           f'material="{mat}" {fr} {W}/>')
        # start pad marking (decoration)
        sx, sy, _ = ARENA_SPAWN
        out.append(f'<geom name="start_ring" type="cylinder" pos="{_f(sx, sy, 0.0004)}" size="0.30 0.0004" '
                   f'material="wallcap" contype="0" conaffinity="0" group="1"/>')
        out.append(f'<geom name="start_pad" type="cylinder" pos="{_f(sx, sy, 0.0007)}" size="0.285 0.0005" '
                   f'material="startpad" contype="0" conaffinity="0" group="1"/>')
        spawn = ARENA_SPAWN
    elif scenario == "terrain":
        spawn = (-1.8, 0.0, 0.0)
        # gentle ramp up (7 deg), plateau, ramp down
        ang = math.radians(7.0)
        L_r, th = 0.9, 0.02
        rise = L_r * math.sin(ang)
        x0 = 0.35
        out.append(f'<geom name="ramp_up" type="box" pos="{_f(x0 + L_r / 2 * math.cos(ang), 0, rise / 2 - th * math.cos(ang) / 2 + 0.0)}" '
                   f'size="{_f(L_r / 2, 0.6, th / 2)}" euler="0 {-ang:.5f} 0" material="ramp" {fr} {W}/>')
        out.append(f'<geom name="plateau" type="box" pos="{_f(x0 + L_r * math.cos(ang) + 0.45, 0, rise / 2)}" '
                   f'size="{_f(0.45, 0.6, rise / 2)}" material="ramp" {fr} {W}/>')
        out.append(f'<geom name="ramp_down" type="box" pos="{_f(x0 + L_r * math.cos(ang) + 0.9 + L_r / 2 * math.cos(ang), 0, rise / 2 - th * math.cos(ang) / 2)}" '
                   f'size="{_f(L_r / 2, 0.6, th / 2)}" euler="0 {ang:.5f} 0" material="ramp" {fr} {W}/>')
        # random small bumps between the start and the ramp
        r2 = np.random.default_rng(1000 + seed)
        for i in range(34):
            x = r2.uniform(-1.25, 0.15)
            y = r2.uniform(-0.55, 0.55)
            hb = r2.uniform(0.006, 0.016)
            sx, sy = r2.uniform(0.03, 0.08), r2.uniform(0.03, 0.08)
            yaw = r2.uniform(0, math.pi)
            mat = "bump" if i % 3 else "bump2"
            out.append(f'<geom name="bump_{i}" type="box" pos="{_f(x, y, hb / 2)}" size="{_f(sx, sy, hb / 2)}" '
                       f'euler="0 0 {yaw:.4f}" material="{mat}" {fr} {W}/>')
        # path markings
        out.append(f'<geom name="lane" type="box" pos="{_f(-0.55, 0, 0.0004)}" size="0.85 0.62 0.0003" '
                   f'material="lane" contype="0" conaffinity="0" group="1"/>')
    return "\n    ".join(out), spawn


# PBR parameters of the robot materials (Filament only; the classic renderer ignores
# metallic/roughness, so classic renders and all physics stay identical). rgba is unchanged.
ROBOT_PBR = {
    "shell": (0.0, 0.62),       # dark matte 3D-printed shell
    "shell_top": (0.0, 0.50),
    "seam": (0.0, 0.70),
    "link": (0.15, 0.48),       # black anodised brackets
    "servo": (0.0, 0.30),       # glossier MG995 cases
    "horn": (0.85, 0.35),       # satin aluminium horns
    "foot": (0.0, 0.92),        # rubber feet
    "orange": (0.0, 0.45), "red": (0.0, 0.45), "brown": (0.0, 0.45),   # PVC servo leads
    "pcb": (0.0, 0.32),         # solder mask
    "gold": (0.75, 0.32),       # gold foil labels
    "ir_clear": (0.0, 0.08), "ir_dark": (0.0, 0.12), "led": (0.0, 0.20),
}


def _pbr(name: str) -> str:
    m, r = ROBOT_PBR[name]
    return f'metallic="{m:g}" roughness="{r:g}"'


def _assets_xml(cfg: RobotConfig, legs: List[LegGeom], scenario: str, robot_only: bool = False) -> str:
    h = cfg.body_thickness_mm
    poly = _polygon(legs, margin_mm=14.0)
    lower = _prism_vertices(poly, -h / 2, h * 0.18, 0.93, 1.0)
    lower2 = _prism_vertices(poly, h * 0.18, h * 0.30, 1.0, 0.97)
    seam = _prism_vertices(poly, -h * 0.02, h * 0.04, 1.012, 1.012)
    dome = _prism_vertices(poly, h * 0.30, h * 0.30 + 14.0, 0.80, 0.62)
    # tibia: tapered blade (convex)
    T = cfg.tibia_mm
    rf = cfg.sim.foot_radius_mm
    tib = []
    for (x, z) in ((-15, 12), (17, 12), (-13, -30), (15, -30), (-6, -(T - rf - 2)), (6, -(T - rf - 2))):
        for y in (-7.0, 7.0):
            tib.extend([x * MM, y * MM, z * MM])
    tibia_v = _f(*tib)
    floor_rgb = ("0.74 0.75 0.77", "0.63 0.64 0.67") if scenario != "terrain" else ("0.31 0.42 0.22", "0.28 0.38 0.20")
    scene_assets = f"""
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.42 0.52 0.66" rgb2="0.05 0.07 0.11" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="{floor_rgb[0]}" rgb2="{floor_rgb[1]}" width="512" height="512" mark="edge" markrgb="{'0.60 0.61 0.64' if scenario != 'terrain' else '0.40 0.50 0.30'}"/>
    <material name="floor" texture="grid" texrepeat="2 2" texuniform="true" reflectance="0.0"/>
    <material name="wall" rgba="0.82 0.83 0.84 1" specular="0.15" shininess="0.2"/>
    <material name="wallcap" rgba="0.70 0.55 0.25 1" specular="0.3" shininess="0.4"/>
    <material name="startpad" rgba="0.14 0.19 0.24 1" specular="0.1"/>
    <material name="obs_wood" rgba="0.70 0.52 0.33 1" specular="0.15" shininess="0.2"/>
    <material name="obs_teal" rgba="0.20 0.46 0.52 1" specular="0.3" shininess="0.4"/>
    <material name="obs_orange" rgba="0.86 0.42 0.14 1" specular="0.3" shininess="0.4"/>
    <material name="obs_slate" rgba="0.33 0.37 0.44 1" specular="0.25" shininess="0.3"/>
    <material name="ramp" rgba="0.50 0.50 0.49 1" specular="0.1"/>
    <material name="bump" rgba="0.52 0.47 0.40 1" specular="0.05"/>
    <material name="bump2" rgba="0.40 0.37 0.33 1" specular="0.05"/>
    <material name="lane" rgba="0.45 0.40 0.31 1" specular="0.02"/>"""
    return (scene_assets if not robot_only else "") + f"""
    <material name="shell" rgba="{C_SHELL}" specular="0.35" shininess="0.45" {_pbr("shell")}/>
    <material name="shell_top" rgba="{C_SHELL_TOP}" specular="0.45" shininess="0.55" {_pbr("shell_top")}/>
    <material name="seam" rgba="{C_SEAM}" specular="0.2" {_pbr("seam")}/>
    <material name="link" rgba="{C_LINK}" specular="0.3" shininess="0.4" {_pbr("link")}/>
    <material name="servo" rgba="{C_SERVO}" specular="0.5" shininess="0.6" {_pbr("servo")}/>
    <material name="horn" rgba="{C_HORN}" specular="0.3" {_pbr("horn")}/>
    <material name="foot" rgba="{C_FOOT}" specular="0.05" {_pbr("foot")}/>
    <material name="orange" rgba="{C_ORANGE}" specular="0.3" emission="0.15" {_pbr("orange")}/>
    <material name="red" rgba="{C_RED}" specular="0.3" {_pbr("red")}/>
    <material name="brown" rgba="{C_BROWN}" specular="0.2" {_pbr("brown")}/>
    <material name="pcb" rgba="{C_PCB_BLUE}" specular="0.4" {_pbr("pcb")}/>
    <material name="gold" rgba="{C_GOLD}" specular="0.6" shininess="0.7" {_pbr("gold")}/>
    <material name="ir_clear" rgba="0.85 0.88 0.95 1" specular="0.8" emission="0.2" {_pbr("ir_clear")}/>
    <material name="ir_dark" rgba="0.05 0.05 0.07 1" specular="0.8" {_pbr("ir_dark")}/>
    <material name="led" rgba="0.15 0.9 0.25 1" emission="0.9" {_pbr("led")}/>
    <mesh name="shell_lower" vertex="{lower}"/>
    <mesh name="shell_lower2" vertex="{lower2}"/>
    <mesh name="shell_seam" vertex="{seam}"/>
    <mesh name="shell_dome" vertex="{dome}"/>
    <mesh name="tibia_blade" vertex="{tibia_v}"/>"""


# ==========================================================================
# Robot
# ==========================================================================
def _servo_box(name, pos_mm, size_mm, axes, mat="servo") -> str:
    """Visual MG995 box. size_mm = full (x, y, z) in the given frame.

    group 2 (robot visuals) keeps it out of the IR ray mask (group 0 = world only): in
    group 0 the front femur servos of the 8-leg model blocked the IR beams, so the octopod
    backed up forever in AUTO. Collision flags are left at their defaults, so the physics is
    unchanged."""
    return (f'<geom name="{name}" type="box" pos="{_f(*(np.array(pos_mm) * MM))}" '
            f'size="{_f(*(np.array(size_mm) * MM / 2))}" material="{mat}" group="2" {axes}/>')


VIS = 'contype="0" conaffinity="0" group="2" mass="0"'
COL = 'contype="2" conaffinity="1"'


def _wires(prefix: str, p0_mm, p1_mm, spacing_mm=(0.0, 2.2, 0.0)) -> List[str]:
    """Three thin capsules: brown / red / orange servo leads."""
    out = []
    p0 = np.array(p0_mm, float)
    p1 = np.array(p1_mm, float)
    sp = np.array(spacing_mm, float)
    for k, mat in enumerate(("brown", "red", "orange")):
        off = (k - 1) * sp
        a, b = (p0 + off) * MM, (p1 + off) * MM
        out.append(f'<geom name="{prefix}_w{k}" type="capsule" fromto="{_f(*a, *b)}" size="0.00105" material="{mat}" {VIS}/>')
    return out


def _leg_xml(cfg: RobotConfig, L: LegGeom, dof: int) -> str:
    n = L.name
    Lc, F, T = cfg.coxa_mm, cfg.femur_mm, cfg.tibia_mm
    h = cfg.body_thickness_mm
    lm = cfg.link_mass_g
    lim = cfg.joint_limits_deg.as_list(3)
    sd = cfg.servo.dims_mm  # L, W, H
    rf = cfg.sim.foot_radius_mm
    s = cfg.sim
    coxa_axis = "0 0 -1" if L.side == "L" else "0 0 1"
    rad = lambda d: math.radians(d)
    fr_foot = f'friction="{s.foot_friction} 0.02 0.002"'
    solref = _f(*s.contact_solref)
    solimp = _f(*s.contact_solimp)
    zt = h / 2 + 3.0     # coxa bracket plates above / below the shell

    x = []
    x.append(f'<body name="{n}_coxa" pos="{_f(L.x_mm * MM, L.y_mm * MM, 0)}" euler="0 0 {L.mount_rad:.6f}">')
    x.append(f'  <inertial pos="{_f(Lc * 0.65 * MM, 0, 0)}" mass="{lm.coxa / 1000:.5f}" diaginertia="{_box_inertia(lm.coxa / 1000, Lc * MM, 0.04, 0.03)}"/>')
    x.append(f'  <joint name="{n}_coxa" class="servo" axis="{coxa_axis}" range="{rad(lim[0][0]):.5f} {rad(lim[0][1]):.5f}"/>')
    # coxa servo horn + bracket plates
    x.append(f'  <geom name="{n}_horn_c" type="cylinder" pos="{_f(0, 0, (zt + 1.5) * MM)}" size="{_f(10.5 * MM, 1.2 * MM)}" material="horn" {VIS}/>')
    x.append(f'  <geom name="{n}_cplate_t" type="box" pos="{_f((Lc - 30) / 2 * MM, 0, zt * MM)}" size="{_f((Lc - 30) / 2 * MM + 0.010, 13 * MM, 1.6 * MM)}" material="link" {VIS}/>')
    x.append(f'  <geom name="{n}_cplate_b" type="box" pos="{_f((Lc - 30) / 2 * MM, 0, -zt * MM)}" size="{_f((Lc - 30) / 2 * MM + 0.010, 13 * MM, 1.6 * MM)}" material="link" {VIS}/>')
    # femur servo: shaft along y at the femur joint, body extends inward along -x
    x.append(_servo_box(f"{n}_servo_f", (Lc - 10.0, 0.0, 0.0), (sd[0], sd[2] - 4.0, sd[1]), "", "servo"))
    x.append(_servo_box(f"{n}_servo_f_tab", (Lc - 10.0, 0.0, 0.0), (sd[0] + 13.0, sd[2] * 0.55, 2.4), "", "servo"))
    x.append(f'  <geom name="{n}_label_f" type="box" pos="{_f((Lc - 10) * MM, 0, (sd[1] / 2 + 0.2) * MM)}" size="{_f(12 * MM, 9 * MM, 0.2 * MM)}" material="gold" {VIS}/>')
    x += ["  " + w for w in _wires(f"{n}_cw", (Lc - 10 - sd[0] / 2, 6.0, 2.0), (Lc - 44.0, 6.0, 6.0))]
    x.append(f'  <geom name="{n}_coxa_col" type="box" pos="{_f((Lc - 10) * MM, 0, 0)}" size="{_f(sd[0] / 2 * MM, sd[2] / 2 * MM, sd[1] / 2 * MM)}" {COL} group="3" mass="0"/>')
    # ---------------- femur ----------------
    x.append(f'  <body name="{n}_femur" pos="{_f(Lc * MM, 0, 0)}">')
    x.append(f'    <inertial pos="{_f(F * 0.72 * MM, 0, 0)}" mass="{lm.femur / 1000:.5f}" diaginertia="{_box_inertia(lm.femur / 1000, F * MM, 0.045, 0.025)}"/>')
    x.append(f'    <joint name="{n}_femur" class="servo" axis="0 -1 0" range="{rad(lim[1][0]):.5f} {rad(lim[1][1]):.5f}"/>')
    yp = (sd[2] / 2 + 1.0)
    for sgn, tag in ((1, "l"), (-1, "r")):
        x.append(f'    <geom name="{n}_fplate_{tag}" type="box" pos="{_f(F / 2 * MM, sgn * yp * MM, 0)}" size="{_f((F / 2 + 8) * MM, 1.5 * MM, 12 * MM)}" material="link" {VIS}/>')
        x.append(f'    <geom name="{n}_horn_f_{tag}" type="cylinder" pos="{_f(0, sgn * (yp + 1.8) * MM, 0)}" size="{_f(9.5 * MM, 0.8 * MM)}" euler="1.5708 0 0" material="horn" {VIS}/>')
    # tibia servo at the knee, body extends back along -x
    x.append(_servo_box(f"{n}_servo_t", (F - 10.0, 0.0, 0.0), (sd[0], sd[2] - 4.0, sd[1]), "", "servo"))
    x.append(_servo_box(f"{n}_servo_t_tab", (F - 10.0, 0.0, 0.0), (sd[0] + 13.0, sd[2] * 0.55, 2.4), "", "servo"))
    x.append(f'    <geom name="{n}_label_t" type="box" pos="{_f((F - 10) * MM, 0, (sd[1] / 2 + 0.2) * MM)}" size="{_f(12 * MM, 9 * MM, 0.2 * MM)}" material="gold" {VIS}/>')
    x += ["    " + w for w in _wires(f"{n}_fw", (F - 10 - sd[0] / 2, 6.0, 3.0), (6.0, 6.0, 12.0))]
    x.append(f'    <geom name="{n}_femur_col" type="box" pos="{_f(F / 2 * MM, 0, 0)}" size="{_f(F / 2 * MM, (yp + 1.5) * MM, 12 * MM)}" {COL} group="3" mass="0"/>')
    # ---------------- tibia ----------------
    x.append(f'    <body name="{n}_tibia" pos="{_f(F * MM, 0, 0)}">')
    x.append(f'      <inertial pos="{_f(0, 0, -T * 0.42 * MM)}" mass="{lm.tibia / 1000:.5f}" diaginertia="{_box_inertia(lm.tibia / 1000, 0.02, 0.014, T * MM)}"/>')
    if dof == 3:
        x.append(f'      <joint name="{n}_tibia" class="servo" axis="0 -1 0" range="{rad(lim[2][0]):.5f} {rad(lim[2][1]):.5f}"/>')
    x.append(f'      <geom name="{n}_tibia_vis" type="mesh" mesh="tibia_blade" material="link" {VIS}/>')
    x.append(f'      <geom name="{n}_horn_t" type="cylinder" pos="{_f(0, (yp + 1.8) * MM, 0)}" size="{_f(9.0 * MM, 0.8 * MM)}" euler="1.5708 0 0" material="horn" {VIS}/>')
    x.append(f'      <geom name="{n}_tibia_ridge" type="box" pos="{_f(5 * MM, 0, -T * 0.40 * MM)}" size="{_f(1.2 * MM, 7.6 * MM, T * 0.30 * MM)}" material="seam" {VIS}/>')
    x.append(f'      <geom name="{n}_tibia_col" type="capsule" fromto="{_f(0, 0, -20 * MM, 0, 0, -(T - rf * 2.2) * MM)}" size="{8 * MM:.5f}" {COL} group="3" mass="0"/>')
    x.append(f'      <geom name="{n}_foot" type="sphere" pos="{_f(0, 0, -(T - rf) * MM)}" size="{rf * MM:.5f}" material="foot" '
             f'{fr_foot} solref="{solref}" solimp="{solimp}" condim="3" {COL} group="2" mass="0"/>')
    x.append(f'      <site name="{n}_foot" pos="{_f(0, 0, -T * MM)}" size="0.003" rgba="1 0.4 0 0"/>')
    x.append(f'      <site name="{n}_touch" pos="{_f(0, 0, -(T - rf) * MM)}" size="{rf * 1.35 * MM:.5f}" rgba="0 1 0 0"/>')
    x.append('    </body>')
    x.append('  </body>')
    x.append('</body>')
    return "\n      ".join(x)


def _torso_xml(cfg: RobotConfig, legs: List[LegGeom], spawn, z0: float, scenario: str = "flat") -> str:
    h = cfg.body_thickness_mm
    sd = cfg.servo.dims_mm
    poly = _polygon(legs, 14.0)
    ext = poly.max(axis=0) - poly.min(axis=0)
    mb = cfg.body_mass_kg
    sx, sy, yaw = spawn
    q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    x = []
    x.append(f'<body name="torso" pos="{_f(sx, sy, z0)}" quat="{_f(*q)}">')
    x.append('  <freejoint name="root"/>')
    x.append(f'  <inertial pos="0 0 {-0.004:.4f}" mass="{mb:.5f}" diaginertia="{_box_inertia(mb, ext[0] * MM * 0.8, ext[1] * MM * 0.8, h * MM)}"/>')
    x.append(f'  <geom name="shell_lower" type="mesh" mesh="shell_lower" material="shell" {VIS}/>')
    x.append(f'  <geom name="shell_lower2" type="mesh" mesh="shell_lower2" material="shell" {VIS}/>')
    x.append(f'  <geom name="shell_seam" type="mesh" mesh="shell_seam" material="seam" {VIS}/>')
    x.append(f'  <geom name="shell_dome" type="mesh" mesh="shell_dome" material="shell_top" {VIS}/>')
    x.append(f'  <geom name="torso_col" type="mesh" mesh="shell_lower" {COL} group="3" mass="0"/>')
    x.append(f'  <geom name="torso_col2" type="mesh" mesh="shell_dome" {COL} group="3" mass="0"/>')
    ztop = h * 0.30 + 14.0
    # coxa servos (vertical shaft at the pivot, body inward)
    for L in legs:
        u = np.array([math.cos(L.mount_rad), math.sin(L.mount_rad)])
        c = np.array([L.x_mm, L.y_mm]) - u * 10.0
        x.append(f'  <geom name="{L.name}_servo_c" type="box" pos="{_f(c[0] * MM, c[1] * MM, 0)}" '
                 f'size="{_f(sd[0] / 2 * MM, sd[1] / 2 * MM, (h / 2 + 0.8) * MM)}" euler="0 0 {L.mount_rad:.5f}" material="servo" {VIS}/>')
    # top details: logo plate, power switch, status LED, NRF24 antenna, IMU board
    x.append(f'  <geom name="top_badge" type="box" pos="{_f(-0.010, 0, (ztop + 0.3) * MM)}" size="{_f(0.022, 0.010, 0.0003)}" material="gold" {VIS}/>')
    x.append(f'  <geom name="top_led" type="sphere" pos="{_f(0.035, 0.0, (ztop + 0.5) * MM)}" size="0.0028" material="led" {VIS}/>')
    xmin = poly[:, 0].min()
    x.append(f'  <geom name="ant_base" type="box" pos="{_f((xmin + 22) * MM, 0.030, (ztop + 4) * MM)}" size="0.008 0.006 0.004" material="servo" {VIS}/>')
    x.append(f'  <geom name="antenna" type="capsule" fromto="{_f((xmin + 22) * MM, 0.030, (ztop + 6) * MM, (xmin + 14) * MM, 0.030, (ztop + 92) * MM)}" size="0.0042" material="link" {VIS}/>')
    x.append(f'  <geom name="switch" type="box" pos="{_f((xmin + 24) * MM, -0.035, (ztop + 3) * MM)}" size="0.007 0.004 0.003" material="red" {VIS}/>')
    # IMU site at the body centre (X fwd, Y left, Z up)
    x.append('  <site name="imu" pos="0 0 0" size="0.006" rgba="0.2 0.9 0.3 0"/>')
    # IR sensors (FC-51 boards) + ray sites
    ir = cfg.ir
    nr = max(1, int(ir.cone_rays))
    for sen in ir.sensors:
        yawr = math.radians(sen.yaw_deg)
        p = np.array([sen.x_mm, sen.y_mm, sen.z_mm]) * MM
        d = np.array([math.cos(yawr), math.sin(yawr), 0.0])
        # board behind the emitter
        b = p - d * 0.008
        x.append(f'  <geom name="{sen.name}_pcb" type="box" pos="{_f(*b)}" size="0.0016 0.0080 0.0070" euler="0 0 {yawr:.5f}" material="pcb" {VIS}/>')
        side = np.array([-d[1], d[0], 0.0])
        for k, mat in ((1, "ir_clear"), (-1, "ir_dark")):
            e = p - d * 0.003 + side * 0.0035 * k
            x.append(f'  <geom name="{sen.name}_led{k:+d}" type="cylinder" pos="{_f(*e)}" size="0.0025 0.003" '
                     f'zaxis="{_f(*d)}" material="{mat}" {VIS}/>')
        for k in range(nr):
            off = 0.0 if nr == 1 else (-ir.cone_deg + 2 * ir.cone_deg * k / (nr - 1))
            a = yawr + math.radians(off)
            dk = (math.cos(a), math.sin(a), 0.0)
            nm = sen.name if (nr == 1 or abs(off) < 1e-9) else f"{sen.name}_r{k}"
            x.append(f'  <site name="{nm}" pos="{_f(*p)}" zaxis="{_f(*dk)}" size="0.003" rgba="1 0 0 0"/>')
        if nr > 1 and nr % 2 == 0:   # even ray count: still provide a centre site
            x.append(f'  <site name="{sen.name}" pos="{_f(*p)}" zaxis="{_f(*d)}" size="0.003" rgba="1 0 0 0"/>')
    # key light that follows the robot (sharp shadows; a scene-wide directional
    # shadow map gives acne on a 4 m arena)
    if scenario != "arena" and scenario in SCENARIOS:     # worlds bring their own lights
        x.append('  <light name="key" mode="trackcom" pos="1.3 -1.0 4.2" dir="-0.31 0.24 -1" cutoff="55" exponent="0" '
                 'diffuse="0.40 0.39 0.37" specular="0.25 0.25 0.25" castshadow="true" attenuation="1 0 0"/>')
    # cameras
    cam_pos = (-0.62, -0.55, 0.50)
    x.append(f'  <camera name="track" mode="trackcom" pos="{_f(*cam_pos)}" xyaxes="{_look_xyaxes(cam_pos, (0, 0, -0.03))}" fovy="45"/>')
    cp2 = (0.42, 0.30, 0.20)
    x.append(f'  <camera name="closeup" mode="trackcom" pos="{_f(*cp2)}" xyaxes="{_look_xyaxes(cp2, (0, 0, -0.03))}" fovy="45"/>')
    cp3 = (0.0, -0.9, 0.30)
    x.append(f'  <camera name="side" mode="trackcom" pos="{_f(*cp3)}" xyaxes="{_look_xyaxes(cp3, (0, 0, -0.04))}" fovy="40"/>')
    cp4 = (0.0, 0.0, 1.5)
    x.append(f'  <camera name="top" mode="trackcom" pos="{_f(*cp4)}" xyaxes="1 0 0 0 1 0" fovy="40"/>')
    for L in legs:
        x.append(_leg_xml(cfg, L, cfg.dof_per_leg))
    x.append('</body>')
    return "\n    ".join(x)


def build_mjcf(cfg: RobotConfig, scenario: str = "arena", seed: int = 0, fixed_base: bool = False) -> str:
    """Build the MJCF XML string for ``cfg`` in ``scenario``.

    fixed_base=True drops the free joint (torso welded to the world at its
    spawn pose); used for kinematic checks.
    """
    if scenario not in SCENARIOS:
        from . import worlds
        if worlds.is_world(scenario):
            return _build_world_mjcf(cfg, scenario, seed, fixed_base)
        raise ValueError(f"scenario must be one of {SCENARIOS} or a world {tuple(worlds.ids())}")
    legs = leg_layout(cfg)
    sc = cfg.servo
    v = sc.supply_v
    stall = sc.stall_torque_nm(v)
    kp = sc.kp(v)
    damping = sc.damping(v)
    world, spawn = _world_xml(cfg, scenario, seed)
    _, z_rest = rest_pose_angles(cfg, legs)
    z0 = z_rest + 0.002
    torso = _torso_xml(cfg, legs, spawn, z0, scenario)
    if fixed_base:
        torso = torso.replace('<freejoint name="root"/>', "")
    acts = []
    lim = cfg.joint_limits_deg.as_list(3)
    jn = ["coxa", "femur", "tibia"][: cfg.dof_per_leg]
    for L in legs:
        for j, nm in enumerate(jn):
            lo, hi = math.radians(lim[j][0]), math.radians(lim[j][1])
            acts.append(f'<position name="{L.name}_{nm}" joint="{L.name}_{nm}" class="servo" '
                        f'ctrlrange="{lo:.5f} {hi:.5f}"/>')
    sens = [
        '<gyro name="gyro" site="imu"/>',
        '<accelerometer name="accel" site="imu"/>',
        '<framequat name="imu_quat" objtype="site" objname="imu"/>',
        '<framepos name="imu_pos" objtype="site" objname="imu"/>',
    ]
    for sen in cfg.ir.sensors:
        sens.append(f'<rangefinder name="{sen.name}_range" site="{sen.name}" cutoff="{sen.range_mm * MM * 1.5:.4f}"/>')
    for L in legs:
        sens.append(f'<touch name="{L.name}_touch" site="{L.name}_touch"/>')
    torso, sx_opt = _sensor_hook(cfg, scenario, None, torso, sens, {})
    s = cfg.sim
    xml = f"""<mujoco model="{_xml_escape(cfg.name)}">
  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
  <option timestep="{cfg.physics_dt}" integrator="implicitfast" cone="pyramidal"{sx_opt}>
    <flag multiccd="enable"/>
  </option>
  <statistic center="0 0 0.1" extent="1.0"/>
  <visual>
    <global offwidth="1920" offheight="1080" azimuth="135" elevation="-25"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.30 0.30 0.32" diffuse="0.22 0.22 0.22" specular="0.05 0.05 0.05"/>
    <map znear="0.01" zfar="60" haze="0.25" shadowclip="1.0" shadowscale="0.6"/>
    <rgba haze="0.10 0.13 0.18 1"/>
  </visual>
  <default>
    <default class="servo">
      <joint damping="{damping:.5f}" armature="{sc.armature_kgm2:.6f}" frictionloss="{sc.frictionloss_nm:.4f}" limited="true"/>
      <position kp="{kp:.4f}" forcerange="{-stall:.4f} {stall:.4f}" ctrllimited="true"/>
    </default>
  </default>
  <asset>{_assets_xml(cfg, legs, scenario)}
  </asset>
  <worldbody>
    <light name="sun" directional="true" castshadow="false" pos="0 0 6" dir="-0.35 0.25 -1" diffuse="0.42 0.41 0.39" specular="0.15 0.15 0.15"/>
    <light name="fill" directional="true" castshadow="false" pos="0 0 6" dir="0.5 -0.4 -0.6" diffuse="0.16 0.18 0.22" specular="0 0 0"/>
    <camera name="overview" pos="{_f(0, -4.6 if scenario == 'arena' else -3.5, 4.4 if scenario == 'arena' else 2.6)}" xyaxes="{_look_xyaxes((0, -4.6 if scenario == 'arena' else -3.5, 4.4 if scenario == 'arena' else 2.6), (0, -0.2, 0))}" fovy="45"/>
    <camera name="topdown" pos="0 0 7.2" xyaxes="1 0 0 0 1 0" fovy="40"/>
    {world}
    {torso}
  </worldbody>
  <actuator>
    {chr(10).join('    ' + a for a in acts)}
  </actuator>
  <sensor>
    {chr(10).join('    ' + q for q in sens)}
  </sensor>
</mujoco>
"""
    return xml


def _sensor_hook(cfg: RobotConfig, scenario: str, world, torso: str, sens: list, opt: dict):
    """Mk2 simulated sensor suite (cfg.sensors, hexapod_twin.sensors). With no sensors
    configured nothing changes. Sites/cameras/sensors never alter the dynamics; sensor
    mass is added only if cfg.hardware["apply_sensor_mass"]. Returns (torso, option-attr str)."""
    if not getattr(cfg, "sensors", None):
        return torso, ""
    from .sensors.suite import sensor_mjcf
    sx = sensor_mjcf(cfg, scenario, world)
    if sx["torso_xml"]:
        i = torso.rfind("</body>")
        torso = torso[:i] + sx["torso_xml"] + "\n    " + torso[i:]
    if sx["sensor_xml"]:
        sens.append(sx["sensor_xml"])
    for k, v in sx["option_attrs"].items():
        opt.setdefault(k, str(v))
    return torso, "".join(f' {k}="{_xml_escape(str(v))}"' for k, v in sx["option_attrs"].items())


def _xml_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


# ==========================================================================
# Worlds (v2): any registered hexapod_twin.worlds id is a scenario
# ==========================================================================
_VISUAL_DEFAULTS = {
    "global": {"offwidth": "1920", "offheight": "1080", "azimuth": "135", "elevation": "-25"},
    "quality": {"shadowsize": "4096", "offsamples": "8"},
    "headlight": {"ambient": "0.30 0.30 0.32", "diffuse": "0.22 0.22 0.22", "specular": "0.05 0.05 0.05"},
    "map": {"znear": "0.01", "zfar": "400", "haze": "0.25", "shadowclip": "1.0", "shadowscale": "0.6"},
    "rgba": {"haze": "0.10 0.13 0.18 1"},
}


def _merge_visual(override_xml: str) -> str:
    """Robot <visual> defaults updated attribute-by-attribute with a world's visual_xml children."""
    import xml.etree.ElementTree as ET
    vis = {k: dict(v) for k, v in _VISUAL_DEFAULTS.items()}
    if override_xml and override_xml.strip():
        root = ET.fromstring(f"<visual>{override_xml}</visual>")
        for child in root:
            vis.setdefault(child.tag, {}).update(child.attrib)
    lines = []
    for tag, attrs in vis.items():
        a = " ".join(f'{k}="{_xml_escape(str(v))}"' for k, v in attrs.items())
        lines.append(f"    <{tag} {a}/>")
    return "\n".join(lines)


def _build_world_mjcf(cfg: RobotConfig, world_id: str, seed: int = 0, fixed_base: bool = False) -> str:
    """Robot + WorldSpec. The robot part is identical to the legacy scenarios (same bodies,
    joints, actuators, sensors); the world supplies assets, lights, ground and decor."""
    from . import worlds
    spec = worlds.build(world_id, cfg, seed)
    legs = leg_layout(cfg)
    sc = cfg.servo
    v = sc.supply_v
    stall = sc.stall_torque_nm(v)
    kp = sc.kp(v)
    damping = sc.damping(v)
    _, z_rest = rest_pose_angles(cfg, legs)
    gz = 0.0
    if spec.ground_height is not None:
        try:
            gz = float(spec.ground_height(spec.spawn[0], spec.spawn[1]))
        except Exception:
            gz = 0.0
    z0 = z_rest + 0.002 + gz
    torso = _torso_xml(cfg, legs, spec.spawn, z0, world_id)
    if fixed_base:
        torso = torso.replace('<freejoint name="root"/>', "")
    acts = []
    lim = cfg.joint_limits_deg.as_list(3)
    jn = ["coxa", "femur", "tibia"][: cfg.dof_per_leg]
    for L in legs:
        for j, nm in enumerate(jn):
            lo, hi = math.radians(lim[j][0]), math.radians(lim[j][1])
            acts.append(f'<position name="{L.name}_{nm}" joint="{L.name}_{nm}" class="servo" '
                        f'ctrlrange="{lo:.5f} {hi:.5f}"/>')
    sens = [
        '<gyro name="gyro" site="imu"/>',
        '<accelerometer name="accel" site="imu"/>',
        '<framequat name="imu_quat" objtype="site" objname="imu"/>',
        '<framepos name="imu_pos" objtype="site" objname="imu"/>',
    ]
    # No MuJoCo rangefinder sensors in worlds: they ray-cast against EVERY geom each physics step
    # (incl. 1M-vertex decor meshes: measured 2.9 ms/step -> RTF 1.4x). The IR model uses mj_ray on
    # group 0 in HexapodSim; info.ir_rangefinder_adr is -1 for worlds.
    for L in legs:
        sens.append(f'<touch name="{L.name}_touch" site="{L.name}_touch"/>')
    opt = {k: str(val) for k, val in (spec.option_attrs or {}).items()
           if k not in ("timestep", "integrator", "cone")}
    torso, _ = _sensor_hook(cfg, world_id, spec, torso, sens, opt)
    opt_attrs = "".join(f' {k}="{_xml_escape(val)}"' for k, val in opt.items())
    custom = f"\n  <custom>\n    {spec.custom_xml}\n  </custom>" if spec.custom_xml.strip() else ""
    sx, sy, _ = spec.spawn
    ov = (sx, sy - 3.5, z0 + 2.4)
    xml = f"""<mujoco model="{_xml_escape(cfg.name)} in {_xml_escape(world_id)}">
  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
  <option timestep="{cfg.physics_dt}" integrator="implicitfast" cone="pyramidal"{opt_attrs}>
    <flag multiccd="enable"/>
  </option>
  <statistic center="{_f(sx, sy, 0.1 + gz)}" extent="1.0"/>
  <visual>
{_merge_visual(spec.visual_xml)}
  </visual>{custom}
  <default>
    <default class="servo">
      <joint damping="{damping:.5f}" armature="{sc.armature_kgm2:.6f}" frictionloss="{sc.frictionloss_nm:.4f}" limited="true"/>
      <position kp="{kp:.4f}" forcerange="{-stall:.4f} {stall:.4f}" ctrllimited="true"/>
    </default>
  </default>
  <asset>
    {spec.assets_xml}{_assets_xml(cfg, legs, world_id, robot_only=True)}
  </asset>
  <worldbody>
    <camera name="overview" pos="{_f(*ov)}" xyaxes="{_look_xyaxes(ov, (sx, sy, gz))}" fovy="45"/>
    <camera name="topdown" pos="{_f(sx, sy, gz + 7.2)}" xyaxes="1 0 0 0 1 0" fovy="40"/>
    {spec.worldbody_xml}
    {torso}
  </worldbody>
  <actuator>
    {chr(10).join('    ' + a for a in acts)}
  </actuator>
  <sensor>
    {chr(10).join('    ' + q for q in sens)}
  </sensor>
</mujoco>
"""
    return xml


def build_model(cfg: RobotConfig, scenario: str = "arena", seed: int = 0, fixed_base: bool = False):
    """Compile the model. Returns (MjModel, ModelInfo)."""
    import mujoco
    xml = build_mjcf(cfg, scenario, seed, fixed_base)
    try:
        m = mujoco.MjModel.from_xml_string(xml)
    except ValueError:
        if not getattr(cfg, "sensors", None):
            raise
        # a sensor plugin's MJCF broke the model: retry once without plugin fragments
        from .sensors.suite import builtin_mjcf_only
        with builtin_mjcf_only():
            m = mujoco.MjModel.from_xml_string(build_mjcf(cfg, scenario, seed, fixed_base))
    return m, make_info(m, cfg, scenario, seed)


def make_info(m, cfg: RobotConfig, scenario: str = "arena", seed: int = 0) -> ModelInfo:
    import mujoco
    legs = leg_layout(cfg)
    n, dof = len(legs), cfg.dof_per_leg
    jn = ["coxa", "femur", "tibia"][:dof]
    jid = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
    aid = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, nm)
    sid = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, nm)
    gid = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
    bid = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
    sens_adr = lambda nm: int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, nm)])
    names = [[f"{L.name}_{j}" for j in jn] for L in legs]
    qadr = np.array([[m.jnt_qposadr[jid(x)] for x in row] for row in names], dtype=int)
    vadr = np.array([[m.jnt_dofadr[jid(x)] for x in row] for row in names], dtype=int)
    act = np.array([[aid(x) for x in row] for row in names], dtype=int)
    torso = bid("torso")
    robot_bodies = [b for b in range(m.nbody) if _is_descendant(m, b, torso)]
    robot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in robot_bodies]
    torso_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == torso and m.geom_contype[g]]
    world_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0]
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    world_id, bounds = "", 0.0
    if scenario in SCENARIOS:
        obstacles = [g for g in world_geoms if gname(g).startswith(("obs_", "bump_", "ramp", "plateau"))]
        walls = [g for g in world_geoms if gname(g).startswith("wall_") and not gname(g).endswith("_cap")]
        floors = [gid("floor")] if gid("floor") >= 0 else []
        spawn = {"arena": ARENA_SPAWN, "terrain": (-1.8, 0.0, 0.0)}.get(scenario, (0.0, 0.0, 0.0))
    else:
        # worlds: group 0 + collidable = IR-visible obstacle (walls are "wall_*"),
        # collidable ground (group 2, or named floor*/terrain*) = FLOOR for the contact counters
        from . import worlds
        spec = worlds.build(scenario, cfg, seed)
        world_id, bounds, spawn = spec.id, float(spec.bounds_radius), tuple(spec.spawn)
        coll = [g for g in world_geoms if m.geom_contype[g] or m.geom_conaffinity[g]]
        walls = [g for g in coll if m.geom_group[g] == 0 and gname(g).startswith("wall_")]
        obstacles = [g for g in coll if m.geom_group[g] == 0 and g not in walls]
        floors = [g for g in coll if m.geom_group[g] != 0 or gname(g).startswith(("floor", "terrain"))]
        floors = [g for g in floors if g not in obstacles and g not in walls]
    ir_names = [s.name for s in cfg.ir.sensors]
    ray_ids = []
    for nm in ir_names:
        ids = [i for i in range(m.nsite)
               if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) or "") in
               ([nm] + [f"{nm}_r{k}" for k in range(16)])]
        ray_ids.append(ids)
    root_j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root")
    rest, _ = rest_pose_angles(cfg, legs)
    act_flat = act.reshape(-1)
    cams = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    return ModelInfo(
        num_legs=n, dof=dof, leg_names=[L.name for L in legs], joint_names=names,
        qpos_adr=qadr, qvel_adr=vadr, act_id=act, act_flat=act_flat,
        qpos_flat=qadr.reshape(-1), qvel_flat=vadr.reshape(-1),
        root_qpos_adr=int(m.jnt_qposadr[root_j]) if root_j >= 0 else -1,
        root_qvel_adr=int(m.jnt_dofadr[root_j]) if root_j >= 0 else -1,
        torso_body_id=torso, torso_geom_ids=torso_geoms, robot_geom_ids=robot_geoms,
        robot_body_ids=robot_bodies,
        foot_site_id=np.array([sid(f"{L.name}_foot") for L in legs]),
        foot_geom_id=np.array([gid(f"{L.name}_foot") for L in legs]),
        foot_touch_adr=np.array([sens_adr(f"{L.name}_touch") for L in legs]),
        imu_site_id=sid("imu"), gyro_adr=sens_adr("gyro"), accel_adr=sens_adr("accel"),
        quat_adr=sens_adr("imu_quat"),
        ir_names=ir_names, ir_site_id=[sid(nm) for nm in ir_names], ir_ray_site_ids=ray_ids,
        ir_rangefinder_adr=[sens_adr(f"{nm}_range") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, f"{nm}_range") >= 0
                            else -1 for nm in ir_names],
        ir_range_m=[s.range_mm * MM for s in cfg.ir.sensors],
        floor_geom_id=gid("floor"), obstacle_geom_ids=obstacles, wall_geom_ids=walls,
        world_geom_ids=world_geoms,
        kp=np.array(m.actuator_gainprm[act_flat, 0]),
        kv=np.array(-m.actuator_biasprm[act_flat, 2]),
        forcerange=np.array(m.actuator_forcerange[act_flat, 1]),
        spawn_pos=(spawn[0], spawn[1], float(m.body_pos[torso][2])), spawn_yaw=spawn[2],
        rest_qpos_joints=np.radians(rest).reshape(-1),
        scenario=scenario, camera_names=cams,
        floor_geom_ids=floors, world_id=world_id, bounds_radius=bounds,
    )


def _is_descendant(m, b: int, root: int) -> bool:
    while b > 0:
        if b == root:
            return True
        b = int(m.body_parentid[b])
    return root == 0 and b == 0
