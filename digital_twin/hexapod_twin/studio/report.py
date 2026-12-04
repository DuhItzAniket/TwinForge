"""Turn ``analysis.static_report`` and ``analysis.calibration_run`` results
into colour-coded checks (pass / warn / fail) for the Studio report.

Thresholds are engineering rules of thumb, stated in each check's ``rule``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..config import RobotConfig


@dataclass
class Check:
    key: str
    title: str
    value: str
    status: str            # pass | warn | fail | info | stale | pending
    detail: str = ""
    rule: str = ""         # threshold explanation (tooltip)


def _grade(v: float, good: float, bad: float, higher_is_better: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "info"
    if higher_is_better:
        return "pass" if v >= good else ("warn" if v >= bad else "fail")
    return "pass" if v <= good else ("warn" if v <= bad else "fail")


def static_checks(cfg: RobotConfig, rep: Dict) -> List[Check]:
    """Checks from the analytic report (instant)."""
    out: List[Check] = []
    if not rep or "torque" not in rep:
        msg = "; ".join(i.message for i in (rep or {}).get("issues", []) if i.level == "error")[:120]
        return [Check("structure", "Configuration", "invalid", "fail", msg or "structural error",
                      "Fix the errors listed below")]
    # 1 joint limits
    rows = rep["stance"] + rep["sit"]
    bad = [r["leg"] for r in rows if not (r["reachable"] and r["within_limits"])]
    margin = min(r["limit_margin_deg"] for r in rep["stance"])
    if bad:
        st = "fail"
        val = "violated"
        det = f"{', '.join(sorted(set(bad))[:4])} outside limits"
    else:
        st = "pass" if margin >= 5 else "warn"
        val = "within limits"
        det = f"stand margin {margin:.1f}°"
    out.append(Check("limits", "Joint limits", val, st, det,
                     "Stand and sit poses must be inside the joint limits; WARN if < 5° margin"))
    # 2 pose feasibility
    fe = rep["feasibility"]
    names = ["stand", "sit", "height_min", "height_max", "stand_lifted"]
    okc = sum(1 for k in names if fe.get(k))
    st = "pass" if okc == len(names) else ("fail" if not (fe.get("stand") and fe.get("sit")) else "warn")
    miss = [k.replace("_", " ") for k in names if not fe.get(k)]
    out.append(Check("poses", "Poses", f"{okc} / {len(names)} poses", st,
                     "stand, sit, height range, swing" if not miss else "fails: " + ", ".join(miss),
                     "Stand, sit, pot2 height min/max and the swing-apex foot must be reachable"))
    # 3 femur torque
    tq = rep["torque"]
    fem = tq["per_joint_max_pct"].get("femur", tq["max_pct_gait"])
    mx = tq["max_pct_gait"]
    st = _grade(mx, 65, 90)
    out.append(Check("torque", "Femur torque", f"{fem:.0f} % of stall", st,
                     f"at {tq['supply_v']:.1f} V · {tq['max_pct_gait_5v']:.0f} % at 5 V",
                     "Worst static torque during the gait vs stall torque: PASS < 65 %, WARN < 90 %, else FAIL"))
    # 4 stability
    sb = rep["stability"]
    m = sb["walk_min_margin_mm"]
    st = _grade(m, 15, 1e-6, higher_is_better=True)     # > 0 mm = statically stable (marginal: WARN)
    if st == "fail" and cfg.num_legs == 4 and cfg.gait.type == "tripod":
        st = "warn"       # a trot is dynamically balanced
    out.append(Check("stability", "Stability", f"{m:.0f} mm", st,
                     f"walking · {sb['stand_margin_mm']:.0f} mm standing",
                     "COM distance to the support-polygon edge while walking: PASS > 15 mm, WARN > 0"))
    # 5 stride
    sr = rep["stride"]
    mf, conf = sr["max_forward_mm"], sr["configured_max_mm"]
    st = "pass" if mf >= conf else ("fail" if mf <= 0.5 else "warn")
    out.append(Check("stride", "Stride", f"{conf:.0f} / {mf:.0f} mm", st,
                     f"VMAX {sr['vmax_mm_s']:.1f} mm/s",
                     "Configured max stride must fit inside the joint limits"))
    # 6-9 current / power
    cu = rep["current"]
    lim = cu["buck_limit_a"]
    st = "pass" if cu["standing_a"] < 0.6 * lim else ("warn" if cu["standing_a"] < lim else "fail")
    out.append(Check("i_stand", "Stand current", f"{cu['standing_a']:.1f} A", st,
                     f"{cfg.num_servos} servos · estimate",
                     "Servo-rail current standing: PASS < 60 % of the buck limit"))
    hr = cu["buck_headroom_a"]
    st = "pass" if hr >= 3 else ("warn" if hr >= 0 else "fail")
    out.append(Check("i_walk", "Walk current", f"{cu['walking_a']:.1f} A", st,
                     f"estimate · battery {cu['battery_a_walking']:.1f} A",
                     "Mean servo-rail current walking; PASS if >= 3 A below the buck limit"))
    out.append(Check("buck", "Buck headroom", f"{hr:+.1f} A", st,
                     f"buck limit {lim:.0f} A",
                     "Buck current limit minus the walking current: PASS >= 3 A, WARN >= 0"))
    rt = cu["runtime_walk_min"]
    st = _grade(rt, 15, 8, higher_is_better=True)
    out.append(Check("runtime", "Runtime", f"{rt:.0f} min", st,
                     f"walking · {cfg.power.cells}S {cfg.power.capacity_mah:.0f} mAh",
                     "Walking runtime to the low-battery cutoff: PASS >= 15 min, WARN >= 8 min"))
    # 10 clearance
    cl = fe.get("ground_clearance_mm", float("nan"))
    st = _grade(cl, 30, 15, higher_is_better=True)
    out.append(Check("clearance", "Clearance", f"{cl:.0f} mm", st,
                     "below the body, standing",
                     "Body underside to ground when standing: PASS >= 30 mm, WARN >= 15 mm"))
    return out


PHYSICS_KEYS = [("sag", "Body sag"), ("tracking", "Tracking error"), ("i_meas", "Measured current"),
                ("util", "Peak servo load"), ("walk", "Walk test")]


def physics_checks(cfg: RobotConfig, cal: Optional[Dict], state: str = "pending") -> List[Check]:
    """Checks from the MuJoCo calibration run. ``state``: pending | running | stale | done."""
    if cal is None or state in ("pending", "running"):
        txt = {"pending": "not run yet", "running": "running…"}.get(state, "")
        return [Check(k, t, txt, "running" if state == "running" else "pending",
                      "press Calibrate & Validate" if state == "pending" else "MuJoCo physics", "")
                for k, t in PHYSICS_KEYS]
    if cal.get("error"):
        return [Check("physics", "Physics run", "failed", "fail", str(cal["error"]).splitlines()[-1][:90], "")] + \
               [Check(k, t, "—", "pending", "", "") for k, t in PHYSICS_KEYS[1:]]
    out: List[Check] = []
    lim = cfg.power.buck_limit_a
    if not cal["stood_up"]:
        out.append(Check("sag", "Body sag", "did not stand", "fail", "servos could not lift the body", ""))
    else:
        sp = abs(cal["sag_pct"])
        out.append(Check("sag", "Body sag", f"{cal['sag_mm']:.1f} mm ({cal['sag_pct']:.1f} %)", _grade(sp, 5, 15),
                         f"{cal['body_height_mm']:.1f} of {cal['body_height_cmd_mm']:.1f} mm",
                         "Measured body height vs commanded: PASS < 5 %, WARN < 15 %"))
    rw = cal["joint_rms_err_walk_deg"]
    out.append(Check("tracking", "Tracking error", f"{cal['joint_rms_err_stand_deg']:.2f}° / {rw:.2f}°",
                     _grade(rw, 3, 6), "joint RMS, stand / walk",
                     "RMS servo position error while walking: PASS < 3°, WARN < 6°"))
    iw = cal["walking_current_a"]
    st = "pass" if iw < 0.8 * lim else ("warn" if iw < lim else "fail")
    out.append(Check("i_meas", "Measured current", f"{cal['standing_current_a']:.1f} / {iw:.1f} A", st,
                     f"stand / walk · peak {cal['walking_current_peak_a']:.1f} A",
                     "Simulated servo-rail current: PASS if the walking mean < 80 % of the buck limit"))
    u = 100 * cal["peak_utilisation"]
    out.append(Check("util", "Peak servo load", f"{u:.0f} % of stall", _grade(u, 90, 99),
                     "peak torque, walking",
                     "Peak joint torque / stall torque in the physics run: PASS < 90 %, WARN < 99 %"))
    if cal["flipped"]:
        st, val = "fail", "tipped over"
    else:
        st = _grade(cal["max_tilt_deg"], 10, 20)
        ratio = cal["speed_mm_s"] / max(cal["speed_cmd_mm_s"], 1e-6)
        val = f"{cal['speed_mm_s']:.0f} mm/s"
        if ratio < 0.25:
            st, val = "fail", f"{cal['speed_mm_s']:.0f} mm/s (no walk)"
        elif ratio < 0.6 and st == "pass":
            st = "warn"
    out.append(Check("walk", "Walk test", val, st,
                     f"cmd {cal['speed_cmd_mm_s']:.0f} mm/s · tilt {cal['max_tilt_deg']:.1f}°",
                     "4 s full-speed walk: no tip-over, tilt < 10° PASS, < 20° WARN; FAIL below 25 % of "
                     "the commanded speed, WARN below 60 %"))
    if state == "stale":
        for c in out:
            c.status = "stale"
            c.detail = "config changed: re-run"
    return out


def verdict(checks: List[Check]) -> Dict:
    n_fail = sum(c.status == "fail" for c in checks)
    n_warn = sum(c.status == "warn" for c in checks)
    n_pass = sum(c.status == "pass" for c in checks)
    n = n_fail + n_warn + n_pass
    if n_fail:
        return {"status": "fail", "text": f"{n_fail} check{'s' if n_fail > 1 else ''} failed"
                + (f", {n_warn} warning{'s' if n_warn > 1 else ''}" if n_warn else "")
                + " — fix before building"}
    if n_warn:
        return {"status": "warn", "text": f"{n_pass}/{n} checks pass, {n_warn} warning{'s' if n_warn > 1 else ''} — review before building"}
    return {"status": "pass", "text": f"All {n} checks pass — ready for the digital twin"}
