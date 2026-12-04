"""Battery + buck converter + current model.

    I_rail = sum of servo currents (6.0 V SZBK rail)
    P_batt = V_rail*I_rail/eta + V_logic*I_logic/eta
    V_batt = OCV(SOC) - I_batt*R            (solved exactly: I = (E - sqrt(E^2 - 4RP)) / 2R)
    SOC   -= I_batt*dt / capacity
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import RobotConfig

# Li-ion / LiPo open-circuit voltage per cell vs state of charge (rest voltage).
# 4.20 V full -> 3.30 V empty (12.6 V -> 9.9 V for 3S).
_SOC = np.array([0.00, 0.03, 0.06, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
_OCV = np.array([3.30, 3.45, 3.55, 3.62, 3.69, 3.74, 3.78, 3.82, 3.87, 3.93, 4.00, 4.09, 4.20])


def ocv_per_cell(soc: float) -> float:
    return float(np.interp(min(max(soc, 0.0), 1.0), _SOC, _OCV))


@dataclass
class PowerState:
    v_batt: float
    i_batt: float
    soc: float
    i_rail: float
    v_rail: float
    buck_limited: bool
    p_batt_w: float


class PowerModel:
    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        self.reset()

    def reset(self, soc: float = None) -> None:
        pc = self.cfg.power
        self.soc = pc.initial_soc if soc is None else soc
        self.energy_wh = 0.0
        self.state = self._solve(0.0)

    def ocv(self) -> float:
        return self.cfg.power.cells * ocv_per_cell(self.soc)

    def _solve(self, i_rail: float) -> PowerState:
        pc = self.cfg.power
        v_rail = self.cfg.servo.supply_v
        limited = i_rail > pc.buck_limit_a
        if limited:   # constant-current mode: output voltage collapses
            v_rail = v_rail * pc.buck_limit_a / max(i_rail, 1e-9)
            i_rail_eff = pc.buck_limit_a
        else:
            i_rail_eff = i_rail
        p = (v_rail * i_rail_eff + pc.logic_v * pc.logic_current_a) / pc.buck_efficiency
        E = self.ocv()
        R = pc.internal_resistance_ohm
        disc = E * E - 4.0 * R * p
        if R <= 0:
            i_b = p / E
        elif disc <= 0:          # beyond max power transfer
            i_b = E / (2 * R)
        else:
            i_b = (E - math.sqrt(disc)) / (2.0 * R)
        v_b = E - i_b * R
        return PowerState(v_b, i_b, self.soc, i_rail, v_rail, limited, p)

    def update(self, i_rail: float, dt: float) -> PowerState:
        st = self._solve(float(i_rail))
        cap_as = self.cfg.power.capacity_mah / 1000.0 * 3600.0
        self.soc = max(0.0, self.soc - st.i_batt * dt / cap_as)
        self.energy_wh += st.p_batt_w * dt / 3600.0
        st.soc = self.soc
        self.state = st
        return st

    # ------------------------------------------------------------------
    def runtime_min(self, i_rail_avg: float, usable_frac: float = None) -> float:
        """Predicted runtime (minutes) at a constant average rail current, from
        the current SOC down to the firmware cutoff (VBAT_LOW)."""
        pc = self.cfg.power
        if usable_frac is None:
            cutoff_soc = float(np.interp(pc.cutoff_v_per_cell, _OCV, _SOC))
            usable_frac = max(0.0, self.soc - cutoff_soc)
        st = self._solve(i_rail_avg)
        ah = pc.capacity_mah / 1000.0 * usable_frac
        return 60.0 * ah / max(st.i_batt, 1e-6)


# ----------------------------------------------------------------------
# Buck converter thermal model (additive; see thermal.py). MODEL ESTIMATE.
# ----------------------------------------------------------------------
from .thermal import (BuckThermal, BUCK_ENCLOSURES, T_FAIL_C, buck_efficiency,  # noqa: E402,F401
                      buck_loss_w, buck_losses)
