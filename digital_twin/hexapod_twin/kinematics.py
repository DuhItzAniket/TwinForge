"""Leg layout, inverse and forward kinematics (firmware conventions).

Body frame: X forward, Y left, Z up, origin at the body centre on the plane of
the coxa joints (the firmware assumes the femur joint is level with the coxa).
All lengths in mm, all joint angles in firmware degrees:

* coxa  + = leg forward (left legs: clockwise seen from above, so the sign
  is flipped for the left side, exactly like ``legIK``),
* femur + = up,
* tibia + = knee opens / foot outward; 0 = tibia perpendicular to the femur.

Reference pose (all zeros) = coxa straight out along the mount direction,
femur horizontal, tibia vertical.

3-DOF legs use a direct port of ``legIK()`` in HexapodMain.ino.
2-DOF legs (coxa yaw + femur pitch, tibia rigidly perpendicular to the femur)
solve the femur angle from the requested height; the reach is then a
consequence and is reported by :func:`reach_for_height_2dof`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .config import RobotConfig

DEG = math.pi / 180.0


@dataclass(frozen=True)
class LegGeom:
    """Geometry of one leg mount. ``side`` is 'L' or 'R'; ``index_on_side``
    counts front (0) to rear. ``mount_rad`` = neutral coxa direction, CCW from +X."""
    name: str
    side: str
    index_on_side: int
    x_mm: float
    y_mm: float
    mount_rad: float

    @property
    def side_sign(self) -> float:
        """+1 for left legs, -1 for right legs (y direction)."""
        return 1.0 if self.side == "L" else -1.0

    @property
    def coxa_sign(self) -> float:
        """Firmware angle -> CCW angle factor (left legs are flipped)."""
        return -1.0 if self.side == "L" else 1.0

    @property
    def index(self) -> int:  # convenience alias
        return self.index_on_side


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
def leg_layout(cfg: RobotConfig) -> List[LegGeom]:
    """Return the legs in firmware order: left legs front->rear, then right
    legs front->rear (LF, LM, LR, RF, RM, RR for the hexapod)."""
    n = cfg.num_legs
    m = n // 2
    legs: List[LegGeom] = []
    if cfg.layout == "measured":
        mounts = list(cfg.leg_mounts)
        left = sorted([mt for mt in mounts if mt.y_mm > 0], key=lambda mt: -mt.x_mm)
        right = sorted([mt for mt in mounts if mt.y_mm <= 0], key=lambda mt: -mt.x_mm)
        for side, group in (("L", left), ("R", right)):
            for i, mt in enumerate(group):
                legs.append(LegGeom(mt.name, side, i, float(mt.x_mm), float(mt.y_mm),
                                    math.radians(mt.angle_deg)))
        return legs
    # ---- ellipse layout ----
    a = cfg.body_length_mm / 2.0
    b = cfg.body_width_mm / 2.0
    splay = cfg.corner_splay_deg
    names = _leg_names(m)
    for side in ("L", "R"):
        s = 1.0 if side == "L" else -1.0
        for i in range(m):
            th = math.pi * (i + 0.5) / m                 # parametric angle, front -> rear
            x = a * math.cos(th)
            y = s * b * math.sin(th)
            if m == 1:
                ang = 90.0
            else:
                ang = splay + (180.0 - 2.0 * splay) * i / (m - 1)
            legs.append(LegGeom(side + names[i], side, i, x, y, math.radians(s * ang)))
    return legs


def _leg_names(m: int) -> List[str]:
    if m == 2:
        return ["F", "R"]
    if m == 3:
        return ["F", "M", "R"]
    if m == 4:
        return ["F", "M1", "M2", "R"]
    return [str(i + 1) for i in range(m)]


# --------------------------------------------------------------------------
# IK / FK
# --------------------------------------------------------------------------
def _to_leg_frame(leg: LegGeom, fx: float, fy: float) -> Tuple[float, float]:
    dx, dy = fx - leg.x_mm, fy - leg.y_mm
    c, s = math.cos(leg.mount_rad), math.sin(leg.mount_rad)
    return dx * c + dy * s, -dx * s + dy * c


def ik(cfg: RobotConfig, leg: LegGeom, foot_xyz_mm) -> Tuple[np.ndarray, bool]:
    """Inverse kinematics. Returns (angles_deg[dof], reachable).

    3-DOF: line-by-line port of legIK() (knee-up solution, distance clamped to
    [|T-F|+1, F+T-1]). ``reachable`` is the firmware's distance check; joint
    limits are NOT applied here (the firmware clamps them in writeJoint()).
    2-DOF: coxa from the direction, femur from the height (tibia fixed at 0),
    using the branch femur >= atan2(T, F) - 90 deg (foot outward of its lowest
    point); the radial distance of the target is ignored (it follows from the height).
    """
    fx, fy, fz = float(foot_xyz_mm[0]), float(foot_xyz_mm[1]), float(foot_xyz_mm[2])
    lx, ly = _to_leg_frame(leg, fx, fy)
    coxa = math.atan2(ly, lx)                         # CCW +
    Lc, F, T = cfg.coxa_mm, cfg.femur_mm, cfg.tibia_mm
    if cfg.dof_per_leg == 2:
        R = math.hypot(F, T)
        phi = math.atan2(T, F)
        q = fz / R
        reachable = -1.0 <= q <= 1.0
        q = min(1.0, max(-1.0, q))
        femur = phi + math.asin(q)
        ang = np.array([leg.coxa_sign * coxa / DEG, femur / DEG])
        lim = cfg.joint_limits_deg.as_list(2)
        reachable = reachable and lim[1][0] - 1e-9 <= ang[1] <= lim[1][1] + 1e-9
        return ang, bool(reachable)
    r = math.sqrt(lx * lx + ly * ly) - Lc             # horizontal femur-joint -> foot
    z = fz
    d = math.sqrt(r * r + z * z)
    d_min, d_max = abs(T - F) + 1.0, F + T - 1.0
    reachable = d_min <= d <= d_max
    d = min(max(d, d_min), d_max)
    a1 = math.atan2(z, r)
    a2 = math.acos(_clamp((F * F + d * d - T * T) / (2 * F * d), -1.0, 1.0))
    knee = math.acos(_clamp((F * F + T * T - d * d) / (2 * F * T), -1.0, 1.0))
    ang = np.array([leg.coxa_sign * coxa / DEG, (a1 + a2) / DEG, (knee - math.pi / 2) / DEG])
    return ang, bool(reachable)


def fk(cfg: RobotConfig, leg: LegGeom, angles_deg) -> np.ndarray:
    """Forward kinematics: firmware angles (deg) -> foot position (mm, body frame).
    For 2-DOF legs only the first two angles are used (tibia fixed at 0)."""
    c = leg.coxa_sign * float(angles_deg[0]) * DEG     # CCW coxa angle
    f = float(angles_deg[1]) * DEG
    t = float(angles_deg[2]) * DEG if (cfg.dof_per_leg == 3 and len(angles_deg) > 2) else 0.0
    Lc, F, T = cfg.coxa_mm, cfg.femur_mm, cfg.tibia_mm
    h = Lc + F * math.cos(f) + T * math.sin(f + t)
    z = F * math.sin(f) - T * math.cos(f + t)
    psi = leg.mount_rad + c
    return np.array([leg.x_mm + h * math.cos(psi), leg.y_mm + h * math.sin(psi), z])


def knee_position(cfg: RobotConfig, leg: LegGeom, angles_deg) -> np.ndarray:
    """Position of the femur-tibia joint (mm, body frame)."""
    c = leg.coxa_sign * float(angles_deg[0]) * DEG
    f = float(angles_deg[1]) * DEG
    h = cfg.coxa_mm + cfg.femur_mm * math.cos(f)
    psi = leg.mount_rad + c
    return np.array([leg.x_mm + h * math.cos(psi), leg.y_mm + h * math.sin(psi),
                     cfg.femur_mm * math.sin(f)])


def leg_chain_points(cfg: RobotConfig, leg: LegGeom, angles_deg) -> np.ndarray:
    """(4,3) array: coxa pivot, femur joint, knee, foot (mm, body frame). Handy for plots."""
    c = leg.coxa_sign * float(angles_deg[0]) * DEG
    psi = leg.mount_rad + c
    u = np.array([math.cos(psi), math.sin(psi)])
    p0 = np.array([leg.x_mm, leg.y_mm, 0.0])
    p1 = p0 + np.array([*(cfg.coxa_mm * u), 0.0])
    return np.vstack([p0, p1, knee_position(cfg, leg, angles_deg), fk(cfg, leg, angles_deg)])


def reach_for_height_2dof(cfg: RobotConfig, height_mm: float) -> float:
    """2-DOF legs: horizontal femur-joint -> foot distance that results from a
    given height (foot ``height_mm`` below the coxa plane)."""
    F, T = cfg.femur_mm, cfg.tibia_mm
    R = math.hypot(F, T)
    f = math.atan2(T, F) + math.asin(_clamp(-height_mm / R, -1.0, 1.0))
    return F * math.cos(f) + T * math.sin(f)


def neutral_foot(cfg: RobotConfig, leg: LegGeom, reach_mm: float, height_mm: float) -> np.ndarray:
    """Firmware neutralFoot(): foot straight out along the mount direction at
    ``coxa + reach`` from the pivot, ``height`` below the coxa plane.
    For 2-DOF legs the reach is replaced by the one implied by the height."""
    if cfg.dof_per_leg == 2:
        reach_mm = reach_for_height_2dof(cfg, height_mm)
    R = cfg.coxa_mm + reach_mm
    return np.array([leg.x_mm + R * math.cos(leg.mount_rad),
                     leg.y_mm + R * math.sin(leg.mount_rad), -height_mm])


def stance_angles(cfg: RobotConfig, legs=None, reach_mm=None, height_mm=None) -> np.ndarray:
    """(n, dof) joint angles of the neutral stand pose (default: cfg.stance)."""
    legs = legs or leg_layout(cfg)
    reach = cfg.stance.reach_mm if reach_mm is None else reach_mm
    height = cfg.stance.height_mm if height_mm is None else height_mm
    return np.array([ik(cfg, L, neutral_foot(cfg, L, reach, height))[0] for L in legs])


def clamp_to_limits(cfg: RobotConfig, angles_deg: np.ndarray) -> np.ndarray:
    """Firmware writeJoint() clamp: constrain(deg, JOINT_MIN[j], JOINT_MAX[j])."""
    lim = np.array(cfg.joint_limits_deg.as_list(cfg.dof_per_leg))
    return np.clip(angles_deg, lim[:, 0], lim[:, 1])


def within_limits(cfg: RobotConfig, angles_deg, tol: float = 1e-6) -> bool:
    lim = np.array(cfg.joint_limits_deg.as_list(cfg.dof_per_leg))
    a = np.asarray(angles_deg)[..., : cfg.dof_per_leg]
    return bool(np.all(a >= lim[:, 0] - tol) and np.all(a <= lim[:, 1] + tol))


def workspace_side(cfg: RobotConfig, n: int = 60) -> np.ndarray:
    """Side-view workspace of one leg inside the joint limits.

    Returns an (N, 2) array of (r, z) in mm, where r = horizontal distance from
    the femur joint to the foot and z = foot height relative to the coxa plane.
    """
    lim = cfg.joint_limits_deg.as_list(3)
    F, T = cfg.femur_mm, cfg.tibia_mm
    fs = np.radians(np.linspace(lim[1][0], lim[1][1], n))
    if cfg.dof_per_leg == 2:
        ts = np.zeros(1)
    else:
        ts = np.radians(np.linspace(lim[2][0], lim[2][1], n))
    ff, tt = np.meshgrid(fs, ts)
    r = F * np.cos(ff) + T * np.sin(ff + tt)
    z = F * np.sin(ff) - T * np.cos(ff + tt)
    return np.column_stack([r.ravel(), z.ravel()])


def workspace_boundary(cfg: RobotConfig, n: int = 80) -> np.ndarray:
    """Closed outline (M, 2) of the side workspace (edges of the joint-limit box),
    in (r, z) mm. Useful for drawing a filled region."""
    lim = cfg.joint_limits_deg.as_list(3)
    F, T = cfg.femur_mm, cfg.tibia_mm
    f0, f1 = np.radians(lim[1])
    t0, t1 = np.radians(lim[2]) if cfg.dof_per_leg == 3 else (0.0, 0.0)
    pts = []
    for f, t in (
        (np.linspace(f0, f1, n), np.full(n, t0)),
        (np.full(n, f1), np.linspace(t0, t1, n)),
        (np.linspace(f1, f0, n), np.full(n, t1)),
        (np.full(n, f0), np.linspace(t1, t0, n)),
    ):
        pts.append(np.column_stack([F * np.cos(f) + T * np.sin(f + t), F * np.sin(f) - T * np.cos(f + t)]))
    return np.vstack(pts)


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v
