"""N-leg gait generator: a generalisation of firmware ``gaitUpdate()``.

For the 6-leg tripod with the default config this produces exactly the same
foot targets as the firmware (same low-pass, lift fade, stride scaling, sine
swing, linear stance, sit/stand blend and levelling term).

Gait types
----------
* ``tripod``: two alternating groups. Group A = left legs with even side
  index + right legs with odd side index (LF+LR+RM for 6 legs, a trot for 4).
  Duty factor 0.5.
* ``wave``: one leg swings at a time, left rear->front then right rear->front.
  Duty factor 1 - 1/n.
* ``ripple``: each side runs a rear->front wave, the sides are half a cycle
  apart. Duty factor 1 - 2/n, so at least n-2 (>= 4 for n = 6) feet are down.
"""
from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np

from .config import RobotConfig
from .kinematics import LegGeom, neutral_foot

DEG = math.pi / 180.0


def phase_offsets(cfg: RobotConfig, legs: Sequence[LegGeom]) -> np.ndarray:
    """Per-leg phase offset in [0, 1). Leg i is in swing while
    ``(phase + offset_i) mod 1 < 1 - duty``."""
    n = len(legs)
    m = n // 2
    gt = cfg.gait.type
    off = np.zeros(n)
    if gt == "tripod":
        for i, L in enumerate(legs):
            group_a = (L.side == "L" and L.index_on_side % 2 == 0) or \
                      (L.side == "R" and L.index_on_side % 2 == 1)
            off[i] = 0.0 if group_a else 0.5
    elif gt == "wave":
        # swing order: left rear->front, then right rear->front
        order = [i for i, L in sorted(enumerate(legs), key=lambda e: (e[1].side != "L", -e[1].index_on_side))]
        for k, i in enumerate(order):
            off[i] = (1.0 - k / n) % 1.0
    elif gt == "ripple":
        for i, L in enumerate(legs):
            k = m - 1 - L.index_on_side
            shift = 0.0 if L.side == "L" else 0.5
            off[i] = (1.0 - k / m - shift) % 1.0
    else:
        raise ValueError(f"unknown gait type {gt!r}")
    return off


class GaitGenerator:
    """Stateful gait generator.

    ``update(dt, vx, vy, wz_dps, pose_blend, body_height_mm, lvl_roll_deg,
    lvl_pitch_deg)`` returns the (n, 3) foot targets in the body frame (mm).
    Attributes ``phase`` (0..1), ``lift_scale`` (0..1), ``vxF/vyF/wzF``
    (smoothed commands) and ``feet`` (last output) are public.
    """

    def __init__(self, cfg: RobotConfig, legs: Sequence[LegGeom]):
        self.cfg = cfg
        self.legs: List[LegGeom] = list(legs)
        self.n = len(self.legs)
        self.offsets = phase_offsets(cfg, self.legs)
        self.duty = cfg.gait.duty_factor(self.n)
        self.swing_frac = 1.0 - self.duty
        self.reset()

    def reset(self) -> None:
        self.phase = 0.0
        self.lift_scale = 0.0
        self.vxF = self.vyF = self.wzF = 0.0
        self.scale = 1.0
        self.feet = np.zeros((self.n, 3))
        self.leg_phase = np.array(self.offsets, dtype=float)

    # firmware isMoving()
    def is_moving(self) -> bool:
        return abs(self.vxF) > 3 or abs(self.vyF) > 3 or abs(self.wzF) > 1

    def swing_mask(self) -> np.ndarray:
        """Bool (n,) - legs currently in their swing phase (and lifting)."""
        return (self.leg_phase < self.swing_frac) & (self.lift_scale > 0)

    def stance_mask(self) -> np.ndarray:
        return ~self.swing_mask()

    def update(self, dt: float, vx_mm_s: float, vy_mm_s: float, wz_dps: float,
               pose_blend: float, body_height_mm: float,
               lvl_roll_deg: float = 0.0, lvl_pitch_deg: float = 0.0) -> np.ndarray:
        g = self.cfg.gait
        st = self.cfg.stance
        # low-pass the commands so stride changes are smooth
        k = dt / (g.cmd_smooth_s + dt)
        self.vxF += k * (vx_mm_s - self.vxF)
        self.vyF += k * (vy_mm_s - self.vyF)
        self.wzF += k * (wz_dps - self.wzF)

        moving = self.is_moving()
        self.lift_scale += (1.0 if moving else -1.0) * dt / g.lift_fade_s
        self.lift_scale = min(1.0, max(0.0, self.lift_scale))
        if moving or self.lift_scale > 0:
            self.phase = math.fmod(self.phase + dt / g.period_s, 1.0)

        reach = st.sit_reach_mm + (st.reach_mm - st.sit_reach_mm) * pose_blend
        height = st.sit_height_mm + (body_height_mm - st.sit_height_mm) * pose_blend
        wz = self.wzF * DEG
        t_stance = g.period_s * self.duty          # firmware: halfT for tripod

        nfeet = np.array([neutral_foot(self.cfg, L, reach, height) for L in self.legs])
        sx = (self.vxF - wz * nfeet[:, 1]) * t_stance
        sy = (self.vyF + wz * nfeet[:, 0]) * t_stance
        max_s = float(np.max(np.hypot(sx, sy))) if self.n else 0.0
        sc = g.max_stride_mm / max_s if max_s > g.max_stride_mm else 1.0
        self.scale = sc

        tan_r = math.tan(lvl_roll_deg * DEG)
        tan_p = math.tan(lvl_pitch_deg * DEG)
        feet = np.empty((self.n, 3))
        sw = self.swing_frac
        for i in range(self.n):
            p = math.fmod(self.phase + self.offsets[i], 1.0)
            self.leg_phase[i] = p
            lift = 0.0
            if p < sw:                                   # swing
                s = p / sw
                f = -0.5 + s
                lift = g.step_height_mm * self.lift_scale * math.sin(math.pi * s)
            else:                                        # stance
                s = (p - sw) / (1.0 - sw)
                f = 0.5 - s
            nx, ny, nz = nfeet[i]
            feet[i, 0] = nx + sc * sx[i] * f
            feet[i, 1] = ny + sc * sy[i] * f
            feet[i, 2] = nz + lift - nx * tan_p - ny * tan_r   # levelling correction
        self.feet = feet
        return feet

    def gait_timeline(self, cycles: float = 2.0, samples: int = 400) -> np.ndarray:
        """(samples, n) bool array, True = swing, over ``cycles`` gait cycles
        (for gait diagrams). Does not change the generator state."""
        ph = np.linspace(0.0, cycles, samples, endpoint=False)
        p = np.mod(ph[:, None] + self.offsets[None, :], 1.0)
        return p < self.swing_frac
