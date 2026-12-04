"""Static calibration / validation report, a short physics calibration run,
and plotting helpers (matplotlib) for the Studio and the results script.

    rep = static_report(cfg)          # fast (< 0.1 s), no physics
    cal = calibration_run(cfg, 4.0)   # ~1-2 s wall: stand + walk in MuJoCo
    fig, ax = plt.subplots(); plot_top_view(cfg, ax)

Torques in the static report come from J^T F with the vertical ground reaction
of each supporting foot (load shared by force/moment balance; the legs' own
weight is neglected, which is a <5 % effect for this robot).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import G, Issue, RobotConfig
from .gait import GaitGenerator, phase_offsets
from .kinematics import (LegGeom, clamp_to_limits, fk, ik, leg_chain_points, leg_layout,
                         neutral_foot, reach_for_height_2dof, within_limits, workspace_boundary,
                         workspace_side)
from .power import PowerModel

JOINTS = ["coxa", "femur", "tibia"]

# palette shared with the results generator
NAVY = "#232F3A"
GOLD = "#D4A64A"
CB = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


# ==========================================================================
# helpers
# ==========================================================================
def leg_jacobian(cfg: RobotConfig, leg: LegGeom, angles_deg, h: float = 1e-4) -> np.ndarray:
    """(3, dof) Jacobian d foot (m) / d q (rad), numerical, body frame."""
    a = np.asarray(angles_deg, float)
    dof = cfg.dof_per_leg
    J = np.zeros((3, dof))
    for j in range(dof):
        ap, am = a.copy(), a.copy()
        ap[j] += math.degrees(h)
        am[j] -= math.degrees(h)
        J[:, j] = (fk(cfg, leg, ap) - fk(cfg, leg, am)) / (2 * h) / 1000.0
    return J


def support_forces(feet_xy_m: np.ndarray, weight_n: float, com_xy=(0.0, 0.0)) -> np.ndarray:
    """Vertical foot forces (N) balancing ``weight_n`` at ``com_xy``:
    sum F = W, sum F*x = W*cx, sum F*y = W*cy, minimum-norm solution."""
    k = len(feet_xy_m)
    A = np.vstack([np.ones(k), feet_xy_m[:, 0], feet_xy_m[:, 1]])
    b = np.array([weight_n, weight_n * com_xy[0], weight_n * com_xy[1]])
    f, *_ = np.linalg.lstsq(A, b, rcond=None)
    return f


def _hull(points: np.ndarray) -> np.ndarray:
    """Convex hull (CCW) of 2-D points (monotone chain)."""
    pts = sorted(map(tuple, np.asarray(points, float)))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def stability_margin(feet_xy: np.ndarray, com_xy=(0.0, 0.0)) -> float:
    """Signed distance from the COM to the support polygon edge (positive = inside)."""
    if len(feet_xy) < 3:
        return -float("inf") if len(feet_xy) == 0 else -0.0
    hull = _hull(feet_xy)
    if len(hull) < 3:
        return 0.0
    c = np.asarray(com_xy, float)
    dmin = float("inf")
    inside = True
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        e = b - a
        nrm = np.array([e[1], -e[0]]) / (np.linalg.norm(e) + 1e-12)   # outward for CCW hull
        d = float(np.dot(c - a, nrm))
        if d > 0:
            inside = False
        dmin = min(dmin, abs(d))
    return dmin if inside else -dmin


def _pose_feet(cfg, legs, reach, height):
    return np.array([neutral_foot(cfg, L, reach, height) for L in legs])


def support_sets(cfg: RobotConfig, legs: Sequence[LegGeom]) -> List[np.ndarray]:
    """Distinct sets of legs on the ground during one gait cycle (bool masks)."""
    gg = GaitGenerator(cfg, legs)
    tl = ~gg.gait_timeline(1.0, 720)
    uniq = []
    for row in tl:
        if not any(np.array_equal(row, u) for u in uniq):
            uniq.append(row.copy())
    return uniq


def max_feasible_stride(cfg: RobotConfig, legs: Sequence[LegGeom], reach=None, height=None,
                        direction_deg: float = 0.0) -> Dict:
    """Largest stride (mm, per stance phase) in ``direction_deg`` for which every
    foot position (neutral +- stride/2, plus the swing apex) is reachable and
    inside the joint limits."""
    st = cfg.stance
    reach = st.reach_mm if reach is None else reach
    height = st.height_mm if height is None else height
    u = np.array([math.cos(math.radians(direction_deg)), math.sin(math.radians(direction_deg)), 0.0])
    lift = np.array([0, 0, cfg.gait.step_height_mm])

    def ok(s):
        for L in legs:
            n = neutral_foot(cfg, L, reach, height)
            for p in (n + u * s / 2, n - u * s / 2, n + lift, n + u * s / 2 + lift * 0.3, n - u * s / 2 + lift * 0.3):
                a, r = ik(cfg, L, p)
                if not r or not within_limits(cfg, a):
                    return False
        return True       # (2-DOF legs follow an arc; only the joint limits matter)
    if not ok(0.0):
        return {"stride_mm": 0.0, "ok": False}
    lo, hi = 0.0, 400.0
    if ok(hi):
        return {"stride_mm": hi, "ok": True}
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return {"stride_mm": lo, "ok": True}


# ==========================================================================
# static report
# ==========================================================================
def static_report(cfg: RobotConfig) -> Dict:
    """Fast analytic calibration/validation report. See module docstring.

    Returned keys: ``legs``, ``stance``, ``sit``, ``torque``, ``current``,
    ``stability``, ``stride``, ``feasibility``, ``issues`` (list of Issue) and
    ``summary`` (short human-readable lines).
    """
    issues: List[Issue] = list(cfg.validate())
    if any(i.level == "error" for i in issues if i.field in ("num_legs", "dof_per_leg", "layout", "leg_mounts")):
        return {"issues": issues, "summary": ["configuration has structural errors"], "ok": False}
    legs = leg_layout(cfg)
    n, dof = len(legs), cfg.dof_per_leg
    st = cfg.stance
    sv = cfg.servo
    W = cfg.total_mass_kg * G
    lim = np.array(cfg.joint_limits_deg.as_list(dof))

    # ---- poses ----
    def pose(reach, height, name):
        rows = []
        for L in legs:
            p = neutral_foot(cfg, L, reach, height)
            a, r = ik(cfg, L, p)
            inside = within_limits(cfg, a)
            margin = float(np.min(np.minimum(a - lim[:, 0], lim[:, 1] - a)))
            rows.append({"leg": L.name, "angles_deg": [round(float(x), 2) for x in a], "reachable": r,
                         "within_limits": inside, "limit_margin_deg": round(margin, 2),
                         "foot_mm": [round(float(x), 1) for x in p]})
            if not r:
                issues.append(Issue("error", "stance", f"{name}: {L.name} foot is out of reach"))
            elif not inside:
                issues.append(Issue("error", "joint_limits_deg", f"{name}: {L.name} needs {np.round(a, 1).tolist()} deg, outside the joint limits"))
            elif margin < 5:
                issues.append(Issue("warning", "joint_limits_deg", f"{name}: {L.name} is within {margin:.1f} deg of a joint limit"))
        return rows
    eff_reach = st.reach_mm if dof == 3 else reach_for_height_2dof(cfg, st.height_mm)
    stance = pose(st.reach_mm, st.height_mm, "stand")
    sit = pose(st.sit_reach_mm, st.sit_height_mm, "sit")
    if dof == 2:
        issues.append(Issue("info", "dof_per_leg", f"2-DOF legs: reach follows from the height ({eff_reach:.0f} mm at {st.height_mm:.0f} mm)"))

    # ---- torques ----
    feet = _pose_feet(cfg, legs, st.reach_mm, st.height_mm) / 1000.0
    angles = np.array([ik(cfg, L, feet[i] * 1000)[0] for i, L in enumerate(legs)])
    Js = [leg_jacobian(cfg, L, angles[i]) for i, L in enumerate(legs)]

    def torques_for(mask):
        tau = np.zeros((n, dof))
        idx = np.nonzero(mask)[0]
        if len(idx) == 0:
            return tau, np.zeros(n)
        f = np.zeros(n)
        f[idx] = support_forces(feet[idx, :2], W)
        for i in idx:
            F = np.array([0.0, 0.0, f[i]])           # ground reaction on the foot
            tau[i] = Js[i].T @ F
        return np.abs(tau), f
    all_mask = np.ones(n, dtype=bool)
    tau_all, f_all = torques_for(all_mask)
    sets = support_sets(cfg, legs)
    worst_tau = np.zeros((n, dof))
    worst_set = None
    worst_val = -1
    for msk in sets:
        t, _ = torques_for(msk)
        worst_tau = np.maximum(worst_tau, t)
        if t.max() > worst_val:
            worst_val, worst_set = t.max(), msk
    stall_v = sv.stall_torque_nm(sv.supply_v)
    stall_5 = sv.stall_torque_nm(5.0)
    pct = lambda t, s: (100.0 * t / s) if s > 0 else float("inf")
    tq = {
        "stall_nm_supply": stall_v, "stall_nm_5v": stall_5, "supply_v": sv.supply_v,
        "all_feet_nm": tau_all.round(4).tolist(), "gait_worst_nm": worst_tau.round(4).tolist(),
        "all_feet_pct": pct(tau_all, stall_v).round(1).tolist(),
        "gait_worst_pct": pct(worst_tau, stall_v).round(1).tolist(),
        "gait_worst_pct_5v": pct(worst_tau, stall_5).round(1).tolist(),
        "max_pct_stand": float(pct(tau_all.max(), stall_v)),
        "max_pct_gait": float(pct(worst_tau.max(), stall_v)),
        "max_pct_gait_5v": float(pct(worst_tau.max(), stall_5)),
        "per_joint_max_pct": {JOINTS[j]: float(pct(worst_tau[:, j].max(), stall_v)) for j in range(dof)},
        "foot_force_all_n": f_all.round(2).tolist(),
        "worst_support_set": [legs[i].name for i in np.nonzero(worst_set)[0]] if worst_set is not None else [],
    }
    mg = tq["max_pct_gait"]
    if mg > 90:
        issues.append(Issue("error", "servo", f"worst-case gait torque is {mg:.0f}% of stall at {sv.supply_v} V: the robot will stall / sag"))
    elif mg > 65:
        issues.append(Issue("warning", "servo", f"worst-case gait torque is {mg:.0f}% of stall at {sv.supply_v} V (little margin for dynamics)"))
    else:
        issues.append(Issue("info", "servo", f"worst-case gait torque {mg:.0f}% of stall at {sv.supply_v} V ({tq['max_pct_gait_5v']:.0f}% at 5.0 V)"))

    # ---- current / power ----
    def current(tau):
        u = np.minimum(tau / stall_v, 1.0)
        return float(np.sum(sv.idle_current_a + u * (sv.stall_current_a - sv.idle_current_a)))
    i_stand = current(tau_all)
    walk_currents = [current(torques_for(m)[0]) for m in sets]
    dyn = 1.35   # dynamic factor (accelerations, touchdown impacts), from the physics runs
    i_walk = float(np.mean(walk_currents)) * dyn
    pm = PowerModel(cfg)
    headroom = cfg.power.buck_limit_a - i_walk
    cur = {"standing_a": i_stand, "walking_a": i_walk, "walking_peak_set_a": float(max(walk_currents)) * dyn,
           "buck_limit_a": cfg.power.buck_limit_a, "buck_headroom_a": headroom,
           "battery_a_walking": pm._solve(i_walk).i_batt,
           "runtime_walk_min": pm.runtime_min(i_walk), "runtime_stand_min": pm.runtime_min(i_stand),
           "dynamic_factor": dyn}
    if headroom < 0:
        issues.append(Issue("error", "power.buck_limit_a", f"estimated walking current {i_walk:.1f} A exceeds the buck limit {cfg.power.buck_limit_a} A"))
    elif headroom < 3:
        issues.append(Issue("warning", "power.buck_limit_a", f"only {headroom:.1f} A buck headroom while walking"))

    # ---- stability ----
    gg = GaitGenerator(cfg, legs)
    vmax = cfg.gait.vmax_mm_s(n)
    margins = []
    worst_m = float("inf")
    for _ in range(int(3 * cfg.gait.period_s / 0.02)):
        f = gg.update(0.02, vmax, 0.0, 0.0, 1.0, st.height_mm)
        if gg.lift_scale < 1:
            continue
        msk = f[:, 2] <= -st.height_mm + 0.5          # feet on the ground (lift ~ 0)
        m = stability_margin(f[msk, :2])
        margins.append(m)
        worst_m = min(worst_m, m)
    stand_margin = stability_margin(feet[:, :2] * 1000)
    stab = {"stand_margin_mm": stand_margin, "walk_min_margin_mm": worst_m,
            "walk_mean_margin_mm": float(np.mean(margins)) if margins else float("nan"),
            "statically_stable": worst_m > 0}
    if worst_m <= 0:
        issues.append(Issue("warning" if cfg.gait.type == "tripod" and n == 4 else "error", "gait",
                            f"COM leaves the support polygon while walking (margin {worst_m:.0f} mm): dynamically balanced only"))
    elif worst_m < 15:
        issues.append(Issue("warning", "gait", f"small static stability margin while walking ({worst_m:.0f} mm)"))

    # ---- stride ----
    fwd = max_feasible_stride(cfg, legs, direction_deg=0.0)
    side = max_feasible_stride(cfg, legs, direction_deg=90.0)
    stride = {"max_forward_mm": fwd["stride_mm"], "max_sideways_mm": side["stride_mm"],
              "configured_max_mm": cfg.gait.max_stride_mm, "vmax_mm_s": vmax,
              "feasible_vmax_mm_s": min(cfg.gait.max_stride_mm, fwd["stride_mm"]) / (cfg.gait.period_s * gg.duty)}
    if fwd["stride_mm"] < cfg.gait.max_stride_mm:
        issues.append(Issue("warning", "gait.max_stride_mm",
                            f"max_stride {cfg.gait.max_stride_mm:.0f} mm is not reachable within the joint limits (max {fwd['stride_mm']:.0f} mm)"))

    # ---- reach / height feasibility ----
    feas = {}
    for nm, (r, h) in {"stand": (st.reach_mm, st.height_mm), "sit": (st.sit_reach_mm, st.sit_height_mm),
                        "height_min": (st.reach_mm, st.height_min_mm), "height_max": (st.reach_mm, st.height_max_mm),
                        "stand_lifted": (st.reach_mm, st.height_mm - cfg.gait.step_height_mm)}.items():
        okk = True
        for L in legs:
            a, rr = ik(cfg, L, neutral_foot(cfg, L, r, h))
            okk = okk and rr and within_limits(cfg, a)
        feas[nm] = okk
        if not okk:
            issues.append(Issue("error" if nm in ("stand", "sit") else "warning", "stance",
                                f"pose '{nm}' (reach {r:.0f}, height {h:.0f} mm) is not feasible within the joint limits"))
    clearance = st.height_mm - cfg.body_thickness_mm / 2
    feas["ground_clearance_mm"] = clearance
    if clearance < 30:
        issues.append(Issue("warning", "stance.height_mm", f"ground clearance only {clearance:.0f} mm"))

    summary = [
        f"{cfg.name}: {n} legs x {dof} DOF, {cfg.total_mass_kg:.2f} kg, {sv.model} @ {sv.supply_v:.1f} V",
        f"Stand pose: femur {stance[0]['angles_deg'][1]:.1f} deg" + (f", tibia {stance[0]['angles_deg'][2]:.1f} deg" if dof == 3 else ""),
        f"Worst gait torque {tq['max_pct_gait']:.0f}% of stall ({tq['max_pct_gait_5v']:.0f}% at 5 V); standing {tq['max_pct_stand']:.0f}%",
        f"Current: stand {i_stand:.1f} A, walk ~{i_walk:.1f} A (buck limit {cfg.power.buck_limit_a:.0f} A)",
        f"Runtime walking ~{cur['runtime_walk_min']:.0f} min",
        f"Stability margin: stand {stand_margin:.0f} mm, walking min {worst_m:.0f} mm",
        f"Max forward stride {fwd['stride_mm']:.0f} mm (configured {cfg.gait.max_stride_mm:.0f} mm)",
    ]
    return {"ok": not any(i.level == "error" for i in issues), "legs": [L.name for L in legs],
            "stance": stance, "sit": sit, "torque": tq, "current": cur, "stability": stab,
            "stride": stride, "feasibility": feas, "issues": issues, "summary": summary}


# ==========================================================================
# physics calibration run
# ==========================================================================
def calibration_run(cfg: RobotConfig, seconds: float = 4.0, scenario: str = "flat") -> Dict:
    """Short physics run: arm, stand, hold 1 s, then walk forward at full
    speed for ``seconds``. Measures body sag, joint tracking, currents and
    peak torque utilisation in the MuJoCo twin."""
    from .simulation import HexapodSim, policies
    from .controller import Command
    sim = HexapodSim(cfg, scenario)
    lg_up = sim.stand_up(timeout_s=10.0, extra_s=0.0)
    stood = lg_up.n > 0 and lg_up.state[-1] == "ACTIVE"
    lg_stand = sim.run(3.0, policies.stand())       # preload from the stand-up relaxes in ~2 s
    st = cfg.stance
    pot2 = 128
    h_cmd = st.height_min_mm + (st.height_max_mm - st.height_min_mm) * pot2 / 255.0
    z = float(np.mean(lg_stand.z[-25:])) * 1000.0
    sag = h_cmd - z
    tr = lg_stand.joint_pos_deg - lg_stand.joint_target_deg
    rms_stand = float(np.sqrt(np.mean(tr[-25:] ** 2)))
    x0, y0 = sim.last_tel.x, sim.last_tel.y
    walk = sim.run(seconds, lambda t, tel: Command(ly=100, pot1=255, pot2=pot2, armed=True))
    half = walk.n // 3
    trw = walk.joint_pos_deg - walk.joint_target_deg
    dist = math.hypot(walk.x[-1] - x0, walk.y[-1] - y0)
    v_meas = dist / max(walk.t[-1] - walk.t[0], 1e-6) * 1000
    flipped = bool(np.any(np.abs(walk.roll_true) > 60) or np.any(np.abs(walk.pitch_true) > 60))
    res = {
        "stood_up": bool(stood),
        "body_height_cmd_mm": h_cmd, "body_height_mm": z, "sag_mm": sag, "sag_pct": 100 * sag / h_cmd,
        "joint_rms_err_stand_deg": rms_stand,
        "joint_rms_err_walk_deg": float(np.sqrt(np.mean(trw[half:] ** 2))),
        "standing_current_a": float(np.mean(lg_stand.servo_current_a[-25:])),
        "walking_current_a": float(np.mean(walk.servo_current_a[half:])),
        "walking_current_peak_a": float(np.max(walk.servo_current_a[half:])),
        "battery_current_walk_a": float(np.mean(walk.battery_current_a[half:])),
        "peak_utilisation": float(np.max(walk.max_util[half:])),
        "peak_utilisation_stand": float(np.max(lg_stand.max_util)),
        "speed_mm_s": v_meas, "speed_cmd_mm_s": cfg.gait.vmax_mm_s(cfg.num_legs),
        "max_tilt_deg": float(max(np.max(np.abs(walk.roll_true)), np.max(np.abs(walk.pitch_true)))),
        "flipped": flipped, "rtf": walk.meta.get("rtf", float("nan")),
        "buck_limited_frac": float(np.mean(walk.buck_limited)),
    }
    issues = []
    if not stood:
        issues.append(Issue("error", "physics", "the robot did not reach ACTIVE (could not stand)"))
    if abs(res["sag_pct"]) > 15:
        issues.append(Issue("warning", "physics", f"body sags {sag:.0f} mm ({res['sag_pct']:.0f}%) below the commanded height"))
    if res["peak_utilisation"] > 0.95:
        issues.append(Issue("warning", "servo", "servos hit their stall torque while walking"))
    if flipped:
        issues.append(Issue("error", "physics", "the robot tipped over while walking"))
    if res["walking_current_a"] > cfg.power.buck_limit_a:
        issues.append(Issue("error", "power", f"walking current {res['walking_current_a']:.1f} A exceeds the buck limit"))
    res["issues"] = issues
    return res


# ==========================================================================
# plotting helpers
# ==========================================================================
def plot_workspace(cfg: RobotConfig, ax, show_points: bool = True) -> None:
    """Side-view workspace of one leg (r = horizontal distance from the femur
    joint, z = height relative to the coxa plane), with the stand/sit poses."""
    pts = workspace_side(cfg, 70)
    if show_points:
        ax.scatter(pts[:, 0], pts[:, 1], s=1.5, color=CB[5], alpha=0.25, lw=0, label="reachable (joint limits)")
    b = workspace_boundary(cfg)
    ax.plot(b[:, 0], b[:, 1], color=NAVY, lw=1.2, alpha=0.8)
    st = cfg.stance
    reach = st.reach_mm if cfg.dof_per_leg == 3 else reach_for_height_2dof(cfg, st.height_mm)
    ax.plot([reach], [-st.height_mm], "o", color=GOLD, ms=9, mec=NAVY, label=f"stand ({reach:.0f}, {-st.height_mm:.0f})")
    sreach = st.sit_reach_mm if cfg.dof_per_leg == 3 else reach_for_height_2dof(cfg, st.sit_height_mm)
    ax.plot([sreach], [-st.sit_height_mm], "s", color=CB[3], ms=7, mec=NAVY, label="sit")
    hs = np.linspace(st.height_min_mm, st.height_max_mm, 2)
    ax.plot([reach, reach], -hs, color=GOLD, lw=3, alpha=0.6, label="height range (pot2)")
    s = cfg.gait.max_stride_mm / 2
    ax.annotate("", xy=(reach + s, -st.height_mm), xytext=(reach - s, -st.height_mm),
                arrowprops=dict(arrowstyle="<->", color=CB[2], lw=1.5))
    ax.axhline(0, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel("horizontal distance from femur joint r [mm]")
    ax.set_ylabel("height relative to coxa plane z [mm]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.85)
    ax.set_title("Leg workspace (side view)")


def plot_top_view(cfg: RobotConfig, ax, phase_set: bool = True) -> None:
    """Top view: body outline, legs in the stand pose, support polygons of the
    gait's support sets, IR sensor rays and the COM."""
    from .model_builder import _polygon
    legs = leg_layout(cfg)
    st = cfg.stance
    poly = _polygon(legs, 14.0)
    pc = np.vstack([poly, poly[:1]])
    ax.fill(pc[:, 0], pc[:, 1], color=NAVY, alpha=0.9, zorder=2)
    ang = np.array([ik(cfg, L, neutral_foot(cfg, L, st.reach_mm, st.height_mm))[0] for L in legs])
    feet = []
    for i, L in enumerate(legs):
        ch = leg_chain_points(cfg, L, ang[i])
        ax.plot(ch[:, 0], ch[:, 1], "-o", color="0.15", lw=2.2, ms=3, zorder=3)
        feet.append(ch[-1])
        ax.text(ch[-1][0] * 1.10, ch[-1][1] * 1.10, L.name, ha="center", va="center", fontsize=7, color=NAVY)
    feet = np.array(feet)
    if phase_set:
        sets = support_sets(cfg, legs)
        colors = [GOLD, CB[0], CB[2], CB[3], CB[4], CB[5]]
        shown = 0
        for k, msk in enumerate(sets):
            if msk.sum() < 3 or msk.all():
                continue
            h = _hull(feet[msk, :2])
            hc = np.vstack([h, h[:1]])
            ax.plot(hc[:, 0], hc[:, 1], "--", color=colors[shown % len(colors)], lw=1.4, zorder=1,
                    label=f"support {'+'.join(legs[i].name for i in np.nonzero(msk)[0])}")
            shown += 1
            if shown >= 4:
                break
    h = _hull(feet[:, :2])
    hc = np.vstack([h, h[:1]])
    ax.fill(hc[:, 0], hc[:, 1], color=GOLD, alpha=0.12, zorder=0)
    for s in cfg.ir.sensors:
        a = math.radians(s.yaw_deg)
        for off in (-cfg.ir.cone_deg, 0.0, cfg.ir.cone_deg):
            b = a + math.radians(off)
            ax.plot([s.x_mm, s.x_mm + s.range_mm * math.cos(b)], [s.y_mm, s.y_mm + s.range_mm * math.sin(b)],
                    color=CB[3], lw=0.9 if off else 1.4, alpha=0.6 if off else 0.9, zorder=1)
    ax.plot(0, 0, "+", color="white", ms=10, mew=2, zorder=4)
    ax.annotate("", xy=(70, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=GOLD, lw=2), zorder=5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (forward) [mm]")
    ax.set_ylabel("y (left) [mm]")
    ax.legend(loc="lower right", fontsize=6.5, framealpha=0.85)
    ax.set_title("Top view: stand pose, support polygons, IR rays")


def plot_leg_side(cfg: RobotConfig, ax) -> None:
    """Side view of one leg (in its own vertical plane) in the stand and sit
    poses, with the ground line and the body."""
    st = cfg.stance
    F, T, Lc = cfg.femur_mm, cfg.tibia_mm, cfg.coxa_mm

    def chain(reach, height):
        L = leg_layout(cfg)[0]
        p = neutral_foot(cfg, L, reach, height)
        a, _ = ik(cfg, L, p)
        f = math.radians(a[1])
        t = math.radians(a[2]) if cfg.dof_per_leg == 3 else 0.0
        knee = (Lc + F * math.cos(f), F * math.sin(f))
        foot = (knee[0] + T * math.sin(f + t), knee[1] - T * math.cos(f + t))
        return np.array([(0, 0), (Lc, 0), knee, foot]), a
    h = cfg.body_thickness_mm
    ax.add_patch(__import__("matplotlib").patches.Rectangle((-60, -h / 2), 60, h, color=NAVY, alpha=0.9))
    for (reach, height, col, lab) in ((st.sit_reach_mm, st.sit_height_mm, CB[3], "sit"),
                                      (st.reach_mm, st.height_mm, "0.1", "stand")):
        c, a = chain(reach, height)
        ax.plot(c[:, 0], c[:, 1], "-o", color=col, lw=3 if lab == "stand" else 1.8, ms=5,
                alpha=1 if lab == "stand" else 0.7,
                label=f"{lab}: " + ", ".join(f"{x:.0f}" for x in a) + " deg")
    ax.axhline(-st.height_mm, color="0.4", lw=1)
    ax.fill_between([-70, Lc + F + T], -st.height_mm - 25, -st.height_mm, color="0.85", zorder=0)
    ax.set_aspect("equal")
    ax.set_xlabel("distance from coxa pivot [mm]")
    ax.set_ylabel("height [mm]")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("Leg side view (femur up, knee-up stance)")
