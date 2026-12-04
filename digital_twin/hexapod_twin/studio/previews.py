"""Dark-theme matplotlib previews used by the Studio.

* :func:`draw_top_view`  - body, legs in the stand pose coloured by gait group,
  support polygons (worst one highlighted), COM with the stability margin,
  IR sensor beams.
* :func:`draw_leg_side`  - one leg in its vertical plane: reachable workspace
  inside the joint limits, stand / sit poses, stance foot, stride, step height
  and the pot2 height range.
* :func:`draw_convergence` - auto-tune cost history.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import matplotlib
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

from ..analysis import _hull, stability_margin, support_sets
from ..config import RobotConfig
from ..gait import phase_offsets
from ..kinematics import (ik, leg_chain_points, leg_layout, neutral_foot, reach_for_height_2dof,
                          within_limits, workspace_boundary, workspace_side)
from ..model_builder import _polygon
from . import theme as T

matplotlib.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]


def _frame(ax, xmin, xmax, ymin, ymax) -> None:
    """Equal-aspect view containing the box, expanded to fill the axes (no warnings)."""
    ax.plot([xmin, xmax], [ymin, ymax], alpha=0.0)
    ax.margins(0.0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.autoscale_view()


def style_axes(ax, title: str = "") -> None:
    ax.set_facecolor(T.PLOT_BG)
    for s in ax.spines.values():
        s.set_color(T.PLOT_SPINE)
        s.set_linewidth(0.8)
    ax.tick_params(colors=T.PLOT_TEXT, labelsize=7.5, length=3, width=0.6)
    ax.xaxis.label.set_color(T.PLOT_TEXT)
    ax.yaxis.label.set_color(T.PLOT_TEXT)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.grid(True, color=T.PLOT_GRID, lw=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=T.TEXT, fontsize=9.5, loc="left", pad=6, fontweight="bold")


def _legend(ax, loc="upper right", ncol=1, fontsize=6.8):
    lg = ax.legend(loc=loc, fontsize=fontsize, ncol=ncol, framealpha=0.85, facecolor=T.PANEL,
                   edgecolor=T.PLOT_SPINE, labelcolor=T.PLOT_TEXT, borderpad=0.5, handlelength=1.6,
                   columnspacing=1.0)
    return lg


# ==========================================================================
# top view
# ==========================================================================
def draw_top_view(cfg: RobotConfig, ax, rep: Optional[Dict] = None) -> None:
    ax.clear()
    style_axes(ax, "Top view — stand pose, gait groups, support polygon")
    try:
        legs = leg_layout(cfg)
        if len(legs) < 3:
            raise ValueError("need at least 3 legs")
    except Exception as e:     # invalid layout
        ax.text(0.5, 0.5, f"cannot draw layout:\n{e}", transform=ax.transAxes, ha="center", va="center",
                color=T.FAIL, fontsize=9)
        return
    st = cfg.stance
    n = len(legs)
    angs, oks = [], []
    for L in legs:
        a, r = ik(cfg, L, neutral_foot(cfg, L, st.reach_mm, st.height_mm))
        angs.append(a)
        oks.append(bool(r and within_limits(cfg, a)))
    chains = [leg_chain_points(cfg, L, angs[i]) for i, L in enumerate(legs)]
    feet = np.array([c[-1][:2] for c in chains])

    # gait grouping
    try:
        offs = phase_offsets(cfg, legs)
    except Exception:
        offs = np.zeros(n)
    tripod = cfg.gait.type == "tripod"
    if tripod:
        cols = [T.GROUP_A if o < 0.25 else T.GROUP_B for o in offs]
    else:
        import matplotlib
        cmap = matplotlib.colormaps["plasma"]
        cols = [cmap(0.15 + 0.75 * float(o)) for o in offs]

    # all-feet support polygon
    hull = _hull(feet)
    if len(hull) >= 3:
        ax.add_patch(Polygon(hull, closed=True, fc="#FFFFFF", ec=T.PLOT_SPINE, alpha=0.05, lw=0, zorder=0))
        ax.add_patch(Polygon(hull, closed=True, fill=False, ec="#5B6E82", lw=0.8, ls=":", zorder=1))

    # support polygons during the gait
    worst = None
    try:
        sets = support_sets(cfg, legs)
    except Exception:
        sets = []
    worst_m = float("inf")
    for msk in sets:
        if msk.sum() < 3 or msk.all():
            continue
        m = stability_margin(feet[msk])
        if m < worst_m:
            worst_m, worst = m, msk
    if tripod:
        for grp, col, lab in ((0.0, T.GROUP_A, "tripod A"), (0.5, T.GROUP_B, "tripod B")):
            msk = np.array([abs(o - grp) < 0.25 for o in offs])
            if msk.sum() >= 3:
                h = _hull(feet[msk])
                ax.add_patch(Polygon(h, closed=True, fc=col, alpha=0.10, lw=0, zorder=1))
                ax.add_patch(Polygon(h, closed=True, fill=False, ec=col, lw=1.3, ls="--", zorder=2,
                                     label=f"support: {lab}"))
            elif msk.sum() == 2:
                p = feet[msk]
                ax.plot(p[:, 0], p[:, 1], "--", color=col, lw=1.3, zorder=2, label=f"support: {lab} (2 feet = line)")
    elif worst is not None:
        h = _hull(feet[worst])
        ax.add_patch(Polygon(h, closed=True, fc=T.WARN, alpha=0.10, lw=0, zorder=1))
        ax.add_patch(Polygon(h, closed=True, fill=False, ec=T.WARN, lw=1.3, ls="--", zorder=2,
                             label="worst support set"))

    # body
    poly = _polygon(legs, 14.0)
    ax.add_patch(Polygon(poly, closed=True, fc=T.NAVY_HI, ec=T.GOLD, lw=1.4, zorder=3))
    # legs
    for i, L in enumerate(legs):
        ch = chains[i]
        c = cols[i] if oks[i] else T.FAIL
        ax.plot(ch[:, 0], ch[:, 1], "-", color=c, lw=3.0, solid_capstyle="round", zorder=4)
        ax.plot(ch[:3, 0], ch[:3, 1], "o", color="#0B1016", mec=c, mew=1.2, ms=4.5, zorder=5)
        ax.plot(ch[-1, 0], ch[-1, 1], "o", color=c, mec="#0B1016", mew=0.8, ms=6.5, zorder=6)
        u = ch[-1, :2] / (np.linalg.norm(ch[-1, :2]) + 1e-9)
        tp = ch[-1, :2] + u * 26
        ax.text(tp[0], tp[1], L.name, ha="center", va="center", fontsize=7, color=T.TEXT, zorder=7,
                fontweight="bold")
    # IR beams
    for s in cfg.ir.sensors:
        a = s.yaw_deg
        ax.add_patch(Wedge((s.x_mm, s.y_mm), s.range_mm, a - cfg.ir.cone_deg, a + cfg.ir.cone_deg,
                           fc=T.IR_RAY, alpha=0.13, lw=0, zorder=2))
        b = math.radians(a)
        ax.plot([s.x_mm, s.x_mm + s.range_mm * math.cos(b)], [s.y_mm, s.y_mm + s.range_mm * math.sin(b)],
                color=T.IR_RAY, lw=1.0, alpha=0.9, zorder=2)
    ax.plot([], [], color=T.IR_RAY, lw=4, alpha=0.5, label=f"IR beams ({cfg.ir.sensors[0].range_mm:.0f} mm)"
            if cfg.ir.sensors else "IR beams")
    # COM + margin
    if rep and "stability" in rep:
        mwalk = rep["stability"]["walk_min_margin_mm"]
    else:
        mwalk = worst_m if math.isfinite(worst_m) else float("nan")
    if math.isfinite(mwalk) and mwalk > 0:
        ax.add_patch(Circle((0, 0), mwalk, fill=False, ec=T.GREEN, lw=1.0, ls=(0, (2, 2)), zorder=6,
                            label=f"stability margin {mwalk:.0f} mm"))
    ax.plot(0, 0, marker="+", color="white", ms=11, mew=1.8, zorder=8)
    ax.annotate("", xy=(75, 0), xytext=(8, 0), zorder=8,
                arrowprops=dict(arrowstyle="-|>", color=T.GOLD, lw=1.8, mutation_scale=12))
    ax.text(80, 0, "FWD", color=T.GOLD, fontsize=6.5, va="center", ha="left", zorder=8, fontweight="bold")
    if not tripod:
        ax.plot([], [], color=cols[0] if cols else T.GOLD, lw=3, label=f"legs coloured by {cfg.gait.type} phase")
    # limits
    allp = np.vstack([feet, poly, [[s.x_mm + s.range_mm, s.y_mm] for s in cfg.ir.sensors] or [[0, 0]]])
    span = np.max(np.abs(allp)) * 1.12 + 30
    _frame(ax, -span * 1.45, span * 1.02, -span * 0.80, span * 0.80)   # room for the legend on the left
    ax.set_xlabel("x forward [mm]")
    ax.set_ylabel("y left [mm]")
    _legend(ax, loc="upper left", fontsize=6.3)


# ==========================================================================
# leg side view
# ==========================================================================
def _chain2d(cfg, angles):
    Lc, F, Tb = cfg.coxa_mm, cfg.femur_mm, cfg.tibia_mm
    f = math.radians(angles[1])
    t = math.radians(angles[2]) if cfg.dof_per_leg == 3 and len(angles) > 2 else 0.0
    knee = (Lc + F * math.cos(f), F * math.sin(f))
    foot = (knee[0] + Tb * math.sin(f + t), knee[1] - Tb * math.cos(f + t))
    return np.array([(0.0, 0.0), (Lc, 0.0), knee, foot])


def _angles_txt(a, dof) -> str:
    names = ("C", "F", "T")[:dof]
    return "  ".join(f"{n} {round(float(x), 1) + 0.0:.1f}°" for n, x in zip(names, a))


def draw_leg_side(cfg: RobotConfig, ax, rep: Optional[Dict] = None) -> None:
    ax.clear()
    style_axes(ax, "Leg side view — reachable workspace & stance")
    try:
        legs = leg_layout(cfg)
        L = legs[0]
    except Exception as e:
        ax.text(0.5, 0.5, f"cannot draw leg:\n{e}", transform=ax.transAxes, ha="center", va="center",
                color=T.FAIL, fontsize=9)
        return
    st = cfg.stance
    Lc = cfg.coxa_mm
    # workspace (r measured from the femur joint -> shift by the coxa)
    pts = workspace_side(cfg, 60)
    ax.scatter(pts[:, 0] + Lc, pts[:, 1], s=2.2, color=T.WORKSPACE, alpha=0.20, lw=0, zorder=1)
    b = workspace_boundary(cfg, 60)
    ax.plot(b[:, 0] + Lc, b[:, 1], color=T.WORKSPACE, lw=1.0, alpha=0.75, zorder=2,
            label="reachable within joint limits")
    # ground and body
    gz = -st.height_mm
    xmax = Lc + cfg.femur_mm + cfg.tibia_mm
    from matplotlib.transforms import blended_transform_factory
    ground = Rectangle((0.0, gz - 5000.0), 1.0, 5000.0, fc="#1C2733", ec="none", zorder=0,
                       transform=blended_transform_factory(ax.transAxes, ax.transData))
    ax.add_artist(ground)       # add_artist: does not change the data limits
    ax.axhline(gz, color="#6B7D90", lw=1.2, zorder=2)
    h = cfg.body_thickness_mm
    ax.add_patch(Rectangle((-80, -h / 2), 80, h, fc=T.NAVY_HI, ec=T.GOLD, lw=1.2, zorder=3))

    def pose(reach, height):
        p = neutral_foot(cfg, L, reach, height)
        a, r = ik(cfg, L, p)
        return a, bool(r and within_limits(cfg, a))
    sa, sok = pose(st.sit_reach_mm, st.sit_height_mm)
    c = _chain2d(cfg, sa)
    ax.plot(c[:, 0], c[:, 1], marker="o", color=T.TEXT_DIM if sok else T.FAIL, lw=1.6, ms=3.5, ls="--", zorder=4,
            label="sit: " + _angles_txt(sa, cfg.dof_per_leg))
    a, ok = pose(st.reach_mm, st.height_mm)
    c = _chain2d(cfg, a)
    col = "#F2F5F8" if ok else T.FAIL
    ax.plot(c[:, 0], c[:, 1], "-", color=col, lw=3.2, solid_capstyle="round", zorder=5,
            label="stand: " + _angles_txt(a, cfg.dof_per_leg))
    ax.plot(c[:3, 0], c[:3, 1], "o", color="#0B1016", mec=T.GOLD, mew=1.4, ms=6, zorder=6)
    ax.plot(c[3, 0], c[3, 1], "o", color=T.GOLD if ok else T.FAIL, mec="#0B1016", ms=9, zorder=7,
            label="stance foot" if ok else "stance foot OUT OF LIMITS")
    # stride + step height
    s = cfg.gait.max_stride_mm / 2
    fx, fz = c[3]
    ax.annotate("", xy=(fx + s, fz + 6), xytext=(fx - s, fz + 6), zorder=7,
                arrowprops=dict(arrowstyle="<->", color=T.GREEN, lw=1.4))
    ax.text(fx, fz - 10, f"stride {cfg.gait.max_stride_mm:.0f} mm", color=T.GREEN, fontsize=6.5, ha="center",
            va="top", zorder=7)
    ax.annotate("", xy=(fx + s + 14, fz + cfg.gait.step_height_mm), xytext=(fx + s + 14, fz), zorder=7,
                arrowprops=dict(arrowstyle="->", color=T.GOLD, lw=1.2))
    ax.text(fx + s + 19, fz + cfg.gait.step_height_mm / 2, f"lift {cfg.gait.step_height_mm:.0f} mm",
            color=T.GOLD, fontsize=6.5, va="center", zorder=7)
    # pot2 height range
    reach = st.reach_mm if cfg.dof_per_leg == 3 else reach_for_height_2dof(cfg, st.height_mm)
    xr = Lc + reach
    ax.plot([xr - 48, xr - 48], [-st.height_min_mm, -st.height_max_mm], color=T.GOLD, lw=4, alpha=0.45,
            solid_capstyle="butt", zorder=3, label=f"height range {st.height_min_mm:.0f}–{st.height_max_mm:.0f} mm")
    ax.set_xlabel("distance from coxa pivot [mm]")
    ax.set_ylabel("height [mm]")
    zmin = min(np.min(b[:, 1]), gz) - 20
    zmax = max(np.max(b[:, 1]), h) + 30
    _frame(ax, -95, xmax + 30 + 0.55 * (xmax + 125), zmin, zmax)   # room for the legend on the right
    _legend(ax, loc="upper right", fontsize=6.3)


# ==========================================================================
# auto-tune convergence
# ==========================================================================
def draw_convergence(ax, history: List[Dict], gains: Optional[Dict] = None, live_best: Optional[List] = None) -> None:
    ax.clear()
    title = "Auto-tune convergence"
    if gains:
        title += f"  —  Kp {gains['kp']:.2f}   Ki {gains['ki']:.2f}   Kd {gains['kd']:.3f}"
    style_axes(ax, title)
    if history:
        c = np.array([h["cost"] for h in history], float)
        i = np.arange(1, len(c) + 1)
        ph = [h.get("phase", "") for h in history]
        colors = {"baseline": T.FAIL, "grid": T.GROUP_B, "refine": T.GREEN}
        names = {"baseline": "firmware gains (baseline)", "grid": "coarse grid", "refine": "Nelder-Mead refine"}
        for p in ("grid", "refine", "baseline"):
            m = np.array([q == p for q in ph])
            if m.any():
                ax.scatter(i[m], c[m], s=22 if p != "baseline" else 60, color=colors[p], label=names[p], zorder=3,
                           edgecolors="#0B1016", linewidths=0.5, marker="o" if p != "baseline" else "D")
        ax.plot(i, np.minimum.accumulate(c), color=T.GOLD, lw=2.2, label="best so far", zorder=4)
        lo, hi = float(np.min(c)), float(np.percentile(c, 97))
        ax.set_ylim(lo - 0.08 * (hi - lo) - 0.5, hi + 0.12 * (hi - lo) + 0.5)
        ax.set_xlim(0, len(c) + 1)
    elif live_best:
        x = [p[0] for p in live_best]
        y = [p[1] for p in live_best]
        ax.plot(x, y, "-o", color=T.GOLD, lw=2, ms=3, label="best so far (live)")
    else:
        ax.text(0.5, 0.5, "Press  Auto-tune PID  to search Kp / Ki / Kd\nwith headless MuJoCo runs",
                transform=ax.transAxes, ha="center", va="center", color=T.TEXT_MUTED, fontsize=9)
    ax.set_xlabel("evaluation")
    ax.set_ylabel("cost (lower is better)")
    if history or live_best:
        _legend(ax, loc="upper right", fontsize=7)
