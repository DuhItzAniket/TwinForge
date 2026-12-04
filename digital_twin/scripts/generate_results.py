#!/usr/bin/env python
"""Generate every result of the hexapod digital twin (figures, renders, videos, metrics).

    cd TwinForge\\digital_twin
    .venv\\Scripts\\python.exe scripts\\generate_results.py            # full run -> results/
    .venv\\Scripts\\python.exe scripts\\generate_results.py --quick    # fast check -> results/_quick/
    .venv\\Scripts\\python.exe scripts\\generate_results.py --only pid,turn --no-video

Everything here is a SIMULATION (MuJoCo physics + a Python port of the real
firmware loop). No number produced by this script is a hardware measurement.

Sections (SPEC section 6), each one independent and failure-isolated:
  pid        heading PID ON vs OFF, 20 s straight walk with the imperfection model
  turn       60 deg autonomous turn step (+60 and -60)
  arena      120 s autonomous run in the arena (map, timeline)
  power      current vs time, per-joint torque use, 5 V/6 V x reach 60/100 study, runtime
  static     leg workspace (side view) and top view with support polygons
  gait       gait diagram: commanded (gait generator) vs measured foot contacts
  autotune   heading-PID auto-tuning convergence + tuned vs firmware gains
  morph      4/6/8-leg morphology gallery (offscreen renders)
  hero       1920x1080 hero renders in the arena
  video_auto twin_autonomous.mp4  (H.264, 1280x720, 30 fps)
  video_pid  twin_pid_on_off.mp4  (H.264, 1280x720, 30 fps, split screen)
  thermal    buck converter overheating MODEL ESTIMATE (fig_buck_thermal.png, fig_buck_losses.png,
             metrics.json["thermal"]). `--only thermal` merges into the existing outputs and
             changes nothing else.
  systems    actuators, power tree and whole-robot thermal network MODEL ESTIMATE
             (fig_component_thermal.png, fig_power_tree.png, fig_actuator_comparison.png,
             metrics.json["systems"]; code in scripts/results_systems.py). `--only systems`
             merges into the existing outputs and changes nothing else.

Outputs: PNG figures (dpi 200), renders, MP4 videos, results/metrics.json (flat
keys), results/METRICS.md (meaning + unit of every key), results/manifest.json
and CSV logs in results/data/.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # digital_twin/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patches as mpatches  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import mujoco  # noqa: E402

from hexapod_twin.config import RobotConfig, CONFIG_DIR  # noqa: E402
from hexapod_twin.controller import Command  # noqa: E402
from hexapod_twin.simulation import HexapodSim, Log, policies, turn_step, default_scene_option  # noqa: E402
from hexapod_twin import kinematics as K  # noqa: E402
from hexapod_twin.gait import GaitGenerator, phase_offsets  # noqa: E402
from hexapod_twin.analysis import static_report, stability_margin, _hull  # noqa: E402
from hexapod_twin.model_builder import _polygon  # noqa: E402
from hexapod_twin.power import PowerModel  # noqa: E402

# ==========================================================================
# Style
# ==========================================================================
NAVY = "#232F3A"
GOLD = "#D4A64A"
WHITE = "#FFFFFF"
# Okabe-Ito colour-blind-safe palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERM = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
YELLOW = "#F0E442"
GREY = "#7D8792"
LIGHT = "#EEF1F4"

STATE_COL = {"FWD": BLUE, "TURN": ORANGE, "BACKUP": VERM}
STATE_LABEL = {"FWD": "FORWARD", "TURN": "TURN", "BACKUP": "BACK-UP"}
JOINT_COL = [SKY, BLUE, GOLD]          # coxa, femur, tibia
SIM_TAG = "Simulation (digital twin)"

WALK = Command(ly=100, pot1=255, pot2=128, armed=True)


def setup_style() -> None:
    from cycler import cycler
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 15,
        "axes.titlesize": 18, "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.titlepad": 10,
        "axes.labelsize": 16, "axes.labelcolor": NAVY, "axes.labelweight": "normal",
        "axes.edgecolor": "#5A6570", "axes.linewidth": 1.1,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#DDE2E7", "grid.linewidth": 0.9,
        "axes.prop_cycle": cycler(color=[BLUE, VERM, GREEN, ORANGE, PURPLE, SKY]),
        "xtick.labelsize": 14, "ytick.labelsize": 14, "xtick.color": "#2F3B46", "ytick.color": "#2F3B46",
        "legend.fontsize": 13, "legend.frameon": True, "legend.framealpha": 0.94, "legend.edgecolor": "#C9CED3",
        "legend.borderpad": 0.5, "legend.handlelength": 2.2,
        "lines.linewidth": 2.6, "lines.solid_capstyle": "round",
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200,
        "figure.titlesize": 21, "figure.titleweight": "bold",
        "mathtext.default": "regular",
    })


def new_fig(w=13.33, h=6.6, title=None, subtitle=None):
    fig = plt.figure(figsize=(w, h), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.08, w_pad=0.08, hspace=0.06, wspace=0.05)
    if title:
        txt = title if not subtitle else f"{title}\n"
        fig.suptitle(txt, x=0.01, ha="left", color=NAVY, fontsize=21, fontweight="bold")
        if subtitle:
            fig._subtitle = subtitle          # drawn on the empty 2nd suptitle line in finish()
    return fig


def finish(fig, ctx, name, desc):
    """Add the simulation tag + subtitle, save at dpi 200, register in the manifest."""
    sub = getattr(fig, "_subtitle", None)
    fig.canvas.draw()
    if sub:
        st = fig._suptitle
        # put the subtitle on the empty second line of the suptitle
        bb = st.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(0.0115, bb.y0 + 0.004, sub, ha="left", va="bottom", fontsize=14.5, color="#4A5662")
    fig.text(0.993, 0.982, SIM_TAG, ha="right", va="top", fontsize=11.5, color="white", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.38", fc=NAVY, ec=GOLD, lw=1.4))
    path = ctx.out / name
    fig.savefig(path, dpi=200)
    plt.close(fig)
    ctx.add_file(name, desc)
    return path


def sfmt(v, nd=1, unit=""):
    """Signed number with a typographic minus; tiny values print as 0."""
    s = f"{v:+.{nd}f}"
    if float(s) == 0:
        s = f"{0:.{nd}f}"
    return s.replace("-", "−") + unit


def chip(ax, x, y, text, fc, tc="white", fs=13, **kw):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=fs, color=tc, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec="none"), **kw)


# ==========================================================================
# Context, metrics bookkeeping
# ==========================================================================
class Ctx:
    def __init__(self, out: Path, quick: bool, workers):
        self.out = out
        self.data_dir = out / "data"
        self.quick = quick
        self.workers = workers
        self.cfg = RobotConfig.load()
        self.metrics: dict = {}
        self.files: dict = {}
        self.cache: dict = {}
        self.timing: dict = {}
        self.errors: list = []
        out.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def m(self, **kw):
        for k, v in kw.items():
            if isinstance(v, (np.floating, np.integer)):
                v = v.item()
            if isinstance(v, float):
                v = float(f"{v:.6g}") if math.isfinite(v) else None
            self.metrics[k] = v

    def add_file(self, name, desc):
        self.files[name] = desc

    # durations (quick mode shortens the long ones)
    @property
    def T_pid(self):
        return 10.0 if self.quick else 20.0

    @property
    def T_auto(self):
        return 40.0 if self.quick else 120.0


def say(msg):
    print(msg, flush=True)


# ==========================================================================
# Recording runner: telemetry + the physics state of every tick (for rendering)
# ==========================================================================
class Recording:
    """Runs a HexapodSim tick by tick and keeps, for every tick, the sim time,
    qpos and IR rays, so any moment can be re-rendered (renders never change
    the physics). The first entry is the state before the first step."""

    def __init__(self, sim: HexapodSim):
        self.sim = sim
        self.t = [sim.t]
        self.qpos = [sim.data.qpos.copy()]
        self.rays = [sim.ir_rays()]
        self.tel = [sim.last_tel]

    def run(self, duration, policy, stop=None) -> Log:
        sim = self.sim
        n = int(round(duration / sim.cfg.control_dt))
        t0 = sim.t
        tel = sim.last_tel
        ev0 = len(sim.controller.events)
        out = []
        w0 = time.perf_counter()
        for _ in range(n):
            tel = sim.step(policy(sim.t - t0, tel))
            out.append(tel)
            self.t.append(sim.t)
            self.qpos.append(sim.data.qpos.copy())
            self.rays.append(sim.ir_rays())
            self.tel.append(tel)
            if stop is not None and stop(tel):
                break
        wall = time.perf_counter() - w0
        st = sim.t - t0
        return Log(out, sim.controller.events[ev0:], {"wall_s": wall, "sim_s": st,
                                                       "rtf": st / wall if wall > 0 else float("inf")})

    def finalize(self):
        self.t_arr = np.array(self.t)
        self.q_arr = np.array(self.qpos)
        return self

    def index_at(self, t):
        return int(np.clip(np.searchsorted(self.t_arr, t), 0, len(self.t_arr) - 1))

    def qpos_at(self, t):
        """Interpolated qpos at time t (linear for joints, nlerp for the root quaternion)."""
        ta = self.t_arr
        i = int(np.searchsorted(ta, t))
        if i <= 0:
            return self.q_arr[0].copy(), 0
        if i >= len(ta):
            return self.q_arr[-1].copy(), len(ta) - 1
        t0, t1 = ta[i - 1], ta[i]
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        q0, q1 = self.q_arr[i - 1], self.q_arr[i]
        q = (1 - a) * q0 + a * q1
        ra = self.sim.info.root_qpos_adr
        if ra >= 0:
            qa, qb = q0[ra + 3:ra + 7], q1[ra + 3:ra + 7].copy()
            if np.dot(qa, qb) < 0:
                qb = -qb
            qq = (1 - a) * qa + a * qb
            q[ra + 3:ra + 7] = qq / np.linalg.norm(qq)
        return q, (i if a >= 0.5 else i - 1)


def walk_frame(t0_tel, lg):
    """Forward / lateral displacement (m) and heading change in the walk's start frame."""
    h0 = math.radians(t0_tel.heading_world)
    dx, dy = lg.x - t0_tel.x, lg.y - t0_tel.y
    fwd = dx * math.cos(h0) + dy * math.sin(h0)
    lat = -dx * math.sin(h0) + dy * math.cos(h0)
    return fwd, lat


# ==========================================================================
# Rendering helpers
# ==========================================================================
def _vgeom(scene, gtype, rgba, emission=0.0):
    if scene.ngeom >= scene.maxgeom:
        return None
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    g.emission = emission
    g.castshadow = 0
    scene.ngeom += 1
    return g


def add_segment(scene, a, b, radius, rgba, emission=0.0):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if np.linalg.norm(b - a) < 1e-6:
        return
    g = _vgeom(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, rgba, emission)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)


def add_floor_arrow(scene, origin, ang_deg, r0, r1, radius, rgba, z=0.004, head=0.07, emission=0.25):
    u = np.array([math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg)), 0.0])
    o = np.array([origin[0], origin[1], z])
    tip = o + u * r1
    add_segment(scene, o + u * r0, tip, radius, rgba, emission)
    for s in (+1, -1):
        a = math.radians(ang_deg + 180 + s * 28)
        add_segment(scene, tip, tip + np.array([math.cos(a), math.sin(a), 0]) * head, radius, rgba, emission)


def add_ir_rays(scene, rays):
    for a, b, det in rays:
        add_segment(scene, a, b, 0.0028, (1.0, 0.12, 0.08, 1.0) if det else (0.15, 0.95, 0.40, 0.95), emission=0.85)


def cam_pos(lookat, az, el, dist):
    a, e = math.radians(az), math.radians(el)
    fwd = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    return np.asarray(lookat, float) - dist * fwd


def free_cam(lookat, az, el, dist):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.azimuth = az
    c.elevation = el
    c.distance = dist
    return c


_GRP_WORLD = np.array([1, 0, 0, 0, 0, 0], np.uint8)


def view_clear(model, data, cp, targets, margin=0.04):
    """True if no world geom (walls/obstacles) blocks the lines camera -> targets."""
    gid = np.zeros(1, np.int32)
    for p in targets:
        v = np.asarray(p, float) - cp
        L = float(np.linalg.norm(v))
        if L < 1e-6:
            continue
        d = mujoco.mj_ray(model, data, cp, v / L, _GRP_WORLD, 1, -1, gid)
        if 0 <= d < L - margin:
            return False
    return True


def robot_targets(data, info, r=0.22):
    p = data.xpos[info.torso_body_id].copy()
    pts = [p]
    for k in range(6):
        a = k * math.pi / 3
        pts.append(np.array([p[0] + r * math.cos(a), p[1] + r * math.sin(a), 0.02]))
    return pts


def angdiff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


class ChaseCam:
    """Smooth 3/4-rear tracking camera that stays inside the arena and keeps a
    clear line of sight to the robot (walls and obstacles are avoided)."""

    def __init__(self, dist=1.5, elev=-35.0, side=28.0, bound=1.93, tau_az=1.1, tau_pos=0.35):
        self.dist, self.elev, self.side, self.bound = dist, elev, side, bound
        self.tau_az, self.tau_pos = tau_az, tau_pos
        self.az = None
        self.look = None
        self.h = None

    def update(self, model, data, info, heading_deg, dt):
        p = data.xpos[info.torso_body_id].copy()
        u = np.array([math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg)), 0.0])
        look = p + u * 0.18
        look[2] = 0.05
        if self.h is None:
            self.h = heading_deg
        else:
            self.h += angdiff(heading_deg, self.h) * (1 - math.exp(-dt / 2.0))
        desired = self.h + self.side
        targets = robot_targets(data, info)
        best = None
        offs = [0]
        for k in range(1, 13):
            offs += [15 * k, -15 * k]
        for el in (self.elev, self.elev - 12, self.elev - 25):
            for off in offs:
                az = desired + off
                cp = cam_pos(look, az, el, self.dist)
                if abs(cp[0]) > self.bound or abs(cp[1]) > self.bound:
                    continue
                if not view_clear(model, data, cp, targets):
                    continue
                best = (az, el)
                break
            if best:
                break
        if best is None:
            best = (desired, -70.0)
        if self.az is None:
            self.az, self.el = best
            self.look = look
        else:
            k = 1 - math.exp(-dt / self.tau_az)
            self.az += angdiff(best[0], self.az) * k
            self.el += (best[1] - self.el) * k
            kp = 1 - math.exp(-dt / self.tau_pos)
            self.look = self.look + (look - self.look) * kp
        return free_cam(self.look, self.az, self.el, self.dist)


def render_state(renderer, model, rd, qpos, cam, extra=None, opt=None):
    rd.qpos[:] = qpos
    mujoco.mj_forward(model, rd)
    renderer.update_scene(rd, camera=cam, scene_option=opt or default_scene_option())
    if extra is not None:
        extra(renderer.scene, rd)
    return renderer.render()


# ---------------- PIL overlay helpers ----------------
def _fonts():
    from PIL import ImageFont
    fdir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

    def ld(name, size):
        for nm in (name, "arialbd.ttf" if "b" in name else "arial.ttf"):
            try:
                return ImageFont.truetype(str(fdir / nm), size)
            except OSError:
                continue
        return ImageFont.load_default(size=size)
    return {
        "title": ld("segoeuib.ttf", 25), "sub": ld("segoeui.ttf", 15), "lab": ld("segoeuib.ttf", 15),
        "val": ld("consolab.ttf", 21), "valsm": ld("consola.ttf", 17), "cap": ld("segoeuib.ttf", 22),
        "tag": ld("segoeuib.ttf", 15), "big": ld("segoeuib.ttf", 34), "mid": ld("segoeuib.ttf", 20),
        "small": ld("segoeui.ttf", 14),
    }


def hex2rgb(h, a=255):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


def draw_tag(draw, W, H, fonts, text=SIM_TAG, corner="br"):
    f = fonts["tag"]
    tw = draw.textlength(text, font=f)
    pad = 9
    x1 = W - 14
    x0 = x1 - tw - 2 * pad
    y1 = H - 14
    y0 = y1 - 32
    if corner == "tr":
        y0, y1 = 14, 46
    draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=hex2rgb(NAVY, 225), outline=hex2rgb(GOLD), width=2)
    draw.text((x0 + pad, y0 + 6), text, font=f, fill=(255, 255, 255, 255))


def tag_image(img, fonts=None, scale=1.0):
    """Add the 'Simulation (digital twin)' tag to an RGB numpy image."""
    from PIL import Image, ImageDraw
    fonts = fonts or _fonts()
    im = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_tag(d, im.size[0], im.size[1], fonts)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


# ==========================================================================
# Arena geometry (for the map figure and the video mini-map)
# ==========================================================================
def arena_shapes(model, info):
    shapes = []
    for g in info.obstacle_geom_ids:
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not name.startswith("obs_"):
            continue
        q = model.geom_quat[g]
        yaw = 2 * math.atan2(q[3], q[0])
        mid = model.geom_matid[g]
        rgba = model.mat_rgba[mid] if mid >= 0 else model.geom_rgba[g]
        typ = model.geom_type[g]
        pos = model.geom_pos[g].copy()
        size = model.geom_size[g].copy()
        if typ == mujoco.mjtGeom.mjGEOM_BOX:
            c, s = math.cos(yaw), math.sin(yaw)
            hx, hy = size[0], size[1]
            pts = [(pos[0] + c * x - s * y, pos[1] + s * x + c * y) for x, y in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]
            shapes.append(("poly", np.array(pts), tuple(rgba[:3])))
        else:
            shapes.append(("circle", (pos[0], pos[1], size[0]), tuple(rgba[:3])))
    walls = []
    for g in info.wall_geom_ids:
        pos = model.geom_pos[g]
        size = model.geom_size[g]
        walls.append((pos[0] - size[0], pos[1] - size[1], 2 * size[0], 2 * size[1]))
    return shapes, walls


def body_outline_world(cfg, x, y, heading_deg):
    poly = _polygon(K.leg_layout(cfg), 14.0) / 1000.0
    c, s = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))
    return np.column_stack([x + c * poly[:, 0] - s * poly[:, 1], y + s * poly[:, 0] + c * poly[:, 1]])


# ==========================================================================
# 1. Heading PID ON vs OFF
# ==========================================================================
def get_pid_runs(ctx):
    if "pid" in ctx.cache:
        return ctx.cache["pid"]
    runs = {}
    for on in (True, False):
        sim = HexapodSim(ctx.cfg, "flat", seed=0)
        sim.stand_up()
        sim.set_pid_enabled(on)
        t0 = sim.last_tel
        rec = Recording(sim)
        lg = rec.run(ctx.T_pid, lambda t, tel: WALK)
        rec.finalize()
        fwd, lat = walk_frame(t0, lg)
        runs[on] = dict(sim=sim, rec=rec, log=lg, t0=t0, t=lg.t - t0.t, fwd=fwd, lat=lat,
                        yaw_true=lg.yaw_true - t0.yaw_true, yaw_est=lg.yaw_est - t0.yaw_est)
    ctx.cache["pid"] = runs
    return runs


def sec_pid(ctx):
    runs = get_pid_runs(ctx)
    on, off = runs[True], runs[False]
    T = ctx.T_pid
    for tag, d in (("on", on), ("off", off)):
        lg = d["log"]
        ctx.m(**{
            f"pid_{tag}_final_yaw_err_deg": d["yaw_true"][-1],
            f"pid_{tag}_final_yaw_est_deg": d["yaw_est"][-1],
            f"pid_{tag}_max_abs_yaw_err_deg": np.max(np.abs(d["yaw_true"])),
            f"pid_{tag}_rms_yaw_err_deg": np.sqrt(np.mean(d["yaw_true"] ** 2)),
            f"pid_{tag}_lateral_drift_mm": d["lat"][-1] * 1000,
            f"pid_{tag}_forward_m": d["fwd"][-1],
        })
        lg.to_csv(ctx.data_dir / f"pid_{tag}_walk.csv")
    ctx.m(pid_walk_duration_s=T,
          pid_yaw_err_reduction_pct=100 * (1 - abs(on["yaw_true"][-1]) / max(abs(off["yaw_true"][-1]), 1e-9)),
          pid_lateral_drift_reduction_pct=100 * (1 - abs(on["lat"][-1]) / max(abs(off["lat"][-1]), 1e-9)),
          walk_speed_mm_s=on["fwd"][-1] / T * 1000,
          walk_speed_cmd_mm_s=ctx.cfg.gait.vmax_mm_s(ctx.cfg.num_legs),
          realtime_factor=on["log"].meta["rtf"])
    steady = on["t"] >= 3.0
    ctx.m(walk_speed_steady_mm_s=(on["fwd"][-1] - on["fwd"][steady][0]) / (on["t"][-1] - on["t"][steady][0]) * 1000)

    fig = new_fig(13.33, 6.7, "Heading-hold PID: ON vs OFF",
                  f"{T:.0f} s straight walk at full speed, same robot model with the same servo calibration errors")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1])
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax1.axhline(0, color=GOLD, lw=2.4, ls="--", zorder=1, label="target heading (0°)")
    for d, col, lab in ((on, BLUE, "PID ON"), (off, VERM, "PID OFF")):
        ax1.plot(d["t"], d["yaw_true"], color=col, lw=3.0, label=f"{lab}: true heading", zorder=3)
        ax1.plot(d["t"], d["yaw_est"], color=col, lw=1.7, ls=(0, (3, 2.5)), alpha=0.95, label=f"{lab}: IMU estimate", zorder=2)
        v = d["yaw_true"][-1]
        ax1.annotate(sfmt(v, 1, "°"), xy=(d["t"][-1], v), xytext=(10, 10 if on is d else 0), textcoords="offset points",
                     va="center", color=col, fontsize=16, fontweight="bold")
    ax1.set_xlim(0, T * 1.16)
    lo = min(off["yaw_true"].min(), on["yaw_true"].min(), -3)
    hi = max(off["yaw_true"].max(), on["yaw_true"].max(), 3)
    ax1.set_ylim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
    ax1.set_xlabel("time since walk start [s]")
    ax1.set_ylabel("heading change [deg]")
    ax1.set_title("Heading vs time")
    ax1.legend(loc="lower left", ncol=1, fontsize=12.5)

    ax2.axhline(0, color=GOLD, lw=2.4, ls="--", zorder=1, label="intended straight line")
    for d, col, lab in ((on, BLUE, "PID ON"), (off, VERM, "PID OFF")):
        ax2.plot(d["fwd"], d["lat"] * 1000, color=col, lw=3.0, label=lab, zorder=3)
        ax2.plot(d["fwd"][-1], d["lat"][-1] * 1000, "o", color=col, ms=10, mec="white", mew=2, zorder=4)
        ax2.annotate(sfmt(d['lat'][-1] * 1000, 0, " mm"), xy=(d["fwd"][-1], d["lat"][-1] * 1000), xytext=(10, 0),
                     textcoords="offset points", va="center", color=col, fontsize=16, fontweight="bold")
    xmax = max(on["fwd"].max(), off["fwd"].max())
    ax2.set_xlim(-0.03, xmax * 1.22)
    lmin = min(on["lat"].min(), off["lat"].min()) * 1000
    lmax = max(on["lat"].max(), off["lat"].max()) * 1000
    span = max(lmax - lmin, 50)
    ax2.set_ylim(lmin - 0.15 * span, lmax + 0.15 * span)
    ax2.set_xlabel("forward distance [m]")
    ax2.set_ylabel("lateral drift [mm]   (+ = left)")
    ax2.set_title("Path seen from above (start frame)")
    ax2.legend(loc="lower left")
    finish(fig, ctx, "fig_pid_on_off.png", "Heading PID ON vs OFF: heading vs time and path (20 s straight walk)")


# ==========================================================================
# 2. 60 deg turn step
# ==========================================================================
def step_response(lg, angle, dt):
    t_step = lg.t[0] - dt
    t = lg.t - t_step
    tgt = lg.target[-1]
    base = tgt - angle
    y = lg.yaw_est - base
    yt = lg.yaw_true - (lg.yaw_true[0] - (lg.yaw_est[0] - base))   # true heading on the same axis
    yn = y / angle
    i10 = int(np.argmax(yn >= 0.1))
    i90 = int(np.argmax(yn >= 0.9))
    rise = t[i90] - t[i10] if yn.max() >= 0.9 else float("nan")
    os_frac = max(0.0, yn.max() - 1.0)
    band = np.abs(yn - 1.0) > 0.05
    idx = np.nonzero(band)[0]
    settle = t[idx[-1] + 1] if idx.size and idx[-1] + 1 < len(t) else (0.0 if not idx.size else float("nan"))
    last = t >= t[-1] - 1.0
    sse = float(np.mean(lg.target[last] - lg.yaw_est[last]))
    done = [ti for ti, msg in lg.events if msg == "turn done"]
    t_done = done[0] - t_step if done else float("nan")
    k_peak = int(np.argmax(yn))
    return dict(t=t, y=y, ytrue=yt, yn=yn, rise=rise, t10=t[i10], t90=t[i90], os_pct=os_frac * 100,
                os_deg=os_frac * abs(angle), t_peak=t[k_peak], y_peak=y[k_peak], settle=settle, sse=sse,
                t_done=t_done, wz=lg.wz_cmd, true_change=lg.yaw_true[-1] - lg.yaw_true[0] + (lg.yaw_est[0] - base),
                final_err=float(lg.target[-1] - lg.yaw_est[-1]))


def turn_run(cfg, angle, gains=None, T=8.0):
    sim = HexapodSim(cfg, "flat", seed=0)
    sim.stand_up()
    if gains is not None:
        sim.controller.set_heading_gains(*gains)
    lg = turn_step(sim, angle, T)
    return lg


def sec_turn(ctx):
    dt = ctx.cfg.control_dt
    res = {}
    for ang in (60.0, -60.0):
        lg = turn_run(ctx.cfg, ang)
        res[ang] = step_response(lg, ang, dt)
        tag = "turn" if ang > 0 else "turn_neg"
        r = res[ang]
        ctx.m(**{f"{tag}_rise_time_s": r["rise"], f"{tag}_overshoot_pct": r["os_pct"], f"{tag}_overshoot_deg": r["os_deg"],
                 f"{tag}_settling_time_s": r["settle"], f"{tag}_steady_state_err_deg": r["sse"],
                 f"{tag}_done_time_s": r["t_done"], f"{tag}_true_yaw_change_deg": r["true_change"],
                 f"{tag}_peak_rate_cmd_dps": float(np.max(np.abs(r["wz"])))})
        if ang > 0:
            lg.to_csv(ctx.data_dir / "turn_step_pos60.csv")
    ctx.m(turn_step_deg=60.0)
    r = res[60.0]
    rn = res[-60.0]

    fig = new_fig(13.33, 7.2, "Autonomous 60° turn: heading step response",
                  "Firmware heading PID (Kp 1.2, Ki 0.15, Kd 0.05, output ±20 °/s), exactly what an IR trigger does")
    gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.25])
    ax = fig.add_subplot(gs[0])
    axw = fig.add_subplot(gs[1], sharex=ax)
    t = r["t"]
    tmax = t[-1]
    ax.fill_between([0, tmax], 60 - 5, 60 + 5, color=GOLD, alpha=0.18, lw=0, label="firmware tolerance ±5°")
    ax.fill_between([0, tmax], 60 - 3, 60 + 3, color=GREEN, alpha=0.16, lw=0, label="settling band ±5 % (±3°)")
    ax.plot([-0.4, 0, 0, tmax], [0, 0, 60, 60], color=GOLD, lw=3.0, ls="--", label="target heading", zorder=2)
    ax.plot(rn["t"], -rn["y"], color=GREY, lw=2.0, ls=(0, (1.5, 1.5)), label="−60° step (sign-flipped)", zorder=3)
    ax.plot(t, r["ytrue"], color=SKY, lw=2.0, label="true heading (physics)", zorder=3)
    ax.plot(t, r["y"], color=NAVY, lw=3.2, label="IMU heading estimate (PID input)", zorder=4)
    # rise time
    yr = 0.5 * 60
    ax.annotate("", xy=(r["t90"], 6), xytext=(r["t10"], 6),
                arrowprops=dict(arrowstyle="<|-|>", color=BLUE, lw=2, shrinkA=0, shrinkB=0))
    ax.plot([r["t10"], r["t10"]], [6, 0.1 * 60], color=BLUE, lw=1.2, ls=":")
    ax.plot([r["t90"], r["t90"]], [6, 0.9 * 60], color=BLUE, lw=1.2, ls=":")
    ax.text((r["t10"] + r["t90"]) / 2, 8.5, f"rise 10→90 %: {r['rise']:.2f} s", ha="center", color=BLUE,
            fontsize=14, fontweight="bold")
    ax.plot(r["t_peak"], r["y_peak"], "v", color=VERM, ms=12, mec="white", mew=1.5, zorder=5)
    ax.annotate(f"overshoot {r['os_deg']:.1f}° ({r['os_pct']:.1f} %)", xy=(r["t_peak"], r["y_peak"]),
                xytext=(r["t_peak"] + 0.35, r["y_peak"] + 9), color=VERM, fontsize=14, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=VERM, lw=1.2))
    if math.isfinite(r["settle"]):
        ax.axvline(r["settle"], color=GREEN, lw=2, ls="-.", zorder=1)
        ax.text(r["settle"] - 0.08, 22, f"settled (±5 %)\n{r['settle']:.2f} s", color=GREEN, fontsize=14,
                fontweight="bold", va="center", ha="right")
    if math.isfinite(r["t_done"]):
        ax.axvline(r["t_done"], color=PURPLE, lw=2, ls=":", zorder=1)
        ax.text(r["t_done"] + 0.08, 38, f"firmware 'turn done'\n{r['t_done']:.2f} s", color=PURPLE, fontsize=14,
                fontweight="bold", va="center")
    ax.text(0.985, 0.05, f"steady-state error {sfmt(r['sse'], 2, '°')}  (mean of last 1 s)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=14, color=NAVY,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C9CED3"))
    ax.set_ylabel("heading change [deg]")
    ax.set_ylim(-6, 78)
    ax.set_xlim(-0.4, tmax)
    ax.legend(loc="center right", fontsize=12.5, bbox_to_anchor=(1.0, 0.43))
    ax.tick_params(labelbottom=False)
    lim = ctx.cfg.gait.wz_max_dps
    axw.axhspan(lim, lim * 1.6, color=VERM, alpha=0.08, lw=0)
    axw.axhline(lim, color=VERM, lw=1.6, ls="--")
    axw.plot(t, r["wz"], color=NAVY, lw=2.6, label="PID output: turn-rate command")
    axw.text(tmax, lim + 1.5, f"saturation ±{lim:.0f} °/s", ha="right", va="bottom", color=VERM, fontsize=12.5)
    axw.set_ylim(-4, lim * 1.45)
    axw.set_ylabel("turn rate\n[°/s]")
    axw.set_xlabel("time since IR trigger [s]")
    axw.legend(loc="center right", fontsize=12.5)
    finish(fig, ctx, "fig_turn_step.png", "60 deg autonomous turn step response (rise, overshoot, settling, steady-state error)")


# ==========================================================================
# 3. Autonomous arena run
# ==========================================================================
def get_arena_run(ctx):
    if "arena" in ctx.cache:
        return ctx.cache["arena"]
    sim = HexapodSim(ctx.cfg, "arena", seed=0)
    rec = Recording(sim)
    pol = policies.autonomous()
    w0 = time.perf_counter()
    lg1 = rec.run(15.0, pol, stop=lambda tel: tel.mode == "AUTO")
    t_auto = sim.t
    lg2 = rec.run(ctx.T_auto, pol)
    wall = time.perf_counter() - w0
    lg = Log.concat([lg1, lg2])
    lg.meta = {"wall_s": wall, "sim_s": lg.t[-1] - lg.t[0], "rtf": (lg.t[-1] - lg.t[0]) / wall}
    rec.finalize()
    ctx.cache["arena"] = dict(sim=sim, rec=rec, log=lg, t_auto=t_auto)
    return ctx.cache["arena"]


def classify_events(events):
    out = []
    for t, msg in events:
        if msg.startswith("IR left"):
            out.append((t, "left", msg))
        elif msg.startswith("IR right"):
            out.append((t, "right", msg))
        elif msg.startswith("IR both"):
            out.append((t, "both", msg))
    return out


IR_COL = {"left": PURPLE, "right": GREEN, "both": VERM}
IR_LABEL = {"left": "left IR → turn right 60°", "right": "right IR → turn left 60°", "both": "both IR → back up, turn right 90°"}


def sec_arena(ctx):
    A = get_arena_run(ctx)
    sim, lg, t_auto = A["sim"], A["log"], A["t_auto"]
    auto = lg.mode == "AUTO"
    ia = int(np.argmax(auto))
    path = lg.path_len[-1] - lg.path_len[ia]
    evs = classify_events(lg.events)
    n_turn = sum(1 for e in evs if e[1] in ("left", "right"))
    n_back = sum(1 for e in evs if e[1] == "both")
    body = lg.body_obstacle_contacts > 0
    body_ep = int(np.sum(body[1:] & ~body[:-1]) + body[0])
    timeouts = sum(1 for _, m in lg.events if "TIMEOUT" in m)
    tilt = float(max(np.max(np.abs(lg.roll_true[ia:])), np.max(np.abs(lg.pitch_true[ia:]))))
    dur = lg.t[-1] - lg.t[ia]
    ctx.m(auto_duration_s=dur, auto_path_length_m=path, auto_avoidance_count=len(evs), auto_turn_count=n_turn,
          auto_backup_count=n_back, auto_ir_left_triggers=sum(1 for e in evs if e[1] == "left"),
          auto_ir_right_triggers=sum(1 for e in evs if e[1] == "right"),
          auto_body_contacts=body_ep, auto_robot_contact_episodes=int(lg.contact_episodes[-1]),
          auto_turn_timeouts=timeouts, auto_max_tilt_deg=tilt, auto_mean_speed_mm_s=path / dur * 1000,
          auto_soc_start_pct=lg.soc[ia] * 100, auto_soc_end_pct=lg.soc[-1] * 100,
          auto_servo_current_mean_a=float(np.mean(lg.servo_current_a[ia:])),
          auto_flipped=bool(tilt > 45), realtime_factor_arena=lg.meta["rtf"], arena_seed=0)
    lg.to_csv(ctx.data_dir / "arena_autonomous.csv")
    fig_arena_map(ctx, sim, lg, ia, evs, dict(path=path, dur=dur, n_turn=n_turn, n_back=n_back, body_ep=body_ep,
                                              robot_ep=int(lg.contact_episodes[-1]), tilt=tilt,
                                              soc0=lg.soc[ia] * 100, soc1=lg.soc[-1] * 100))
    fig_arena_timeline(ctx, lg, ia, evs)


def draw_arena(ax, sim, lw_wall=1.0):
    shapes, walls = arena_shapes(sim.model, sim.info)
    ax.add_patch(mpatches.Rectangle((-2.0, -2.0), 4.0, 4.0, fc="#F4F6F8", ec="none", zorder=0))
    for kind, geo, col in shapes:
        if kind == "poly":
            ax.add_patch(mpatches.Polygon(geo, closed=True, fc=col, ec=NAVY, lw=1.4, zorder=2))
        else:
            ax.add_patch(mpatches.Circle(geo[:2], geo[2], fc=col, ec=NAVY, lw=1.4, zorder=2))
    for (x, y, w, h) in walls:
        ax.add_patch(mpatches.Rectangle((x, y), w, h, fc=NAVY, ec=NAVY, lw=lw_wall, zorder=2))
    sx, sy = sim.info.spawn_pos[:2]
    ax.add_patch(mpatches.Circle((sx, sy), 0.30, fc="#2B3846", ec=GOLD, lw=2.5, alpha=0.22, zorder=1))


def fig_arena_map(ctx, sim, lg, ia, evs, s):
    fig = new_fig(13.33, 7.5, f"Autonomous obstacle avoidance: {s['dur']:.0f} s arena run",
                  "Top view of the 4 × 4 m arena (seed 0). Path coloured by the firmware behaviour state.")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.32, 1])
    ax = fig.add_subplot(gs[0])
    axs = fig.add_subplot(gs[1])
    draw_arena(ax, sim)
    x, y = lg.x[ia:], lg.y[ia:]
    st = lg.auto_state[ia:]
    pts = np.column_stack([x, y])
    seg = np.stack([pts[:-1], pts[1:]], axis=1)
    cols = [STATE_COL.get(str(v), GREY) for v in st[:-1]]
    ax.add_collection(LineCollection(seg, colors=cols, linewidths=4.0, capstyle="round", zorder=4))
    # turns: an arc around the turning point shows direction and size of each heading change
    t_rel = lg.t[ia:] - lg.t[ia]
    for a, w in spans(st == "TURN", t_rel):
        k0 = int(np.argmin(np.abs(t_rel - a)))
        k1 = min(int(np.argmin(np.abs(t_rel - (a + w)))), len(x) - 1)
        h0 = lg.heading_world[ia + k0]
        dh = lg.yaw_true[ia + k1] - lg.yaw_true[ia + k0]
        R = 0.25
        th = np.radians(np.linspace(h0, h0 + dh, 40))
        ax.plot(x[k0] + R * np.cos(th), y[k0] + R * np.sin(th), color=STATE_COL["TURN"], lw=3.2, zorder=5,
                solid_capstyle="butt")
        ax.annotate("", xy=(x[k0] + R * np.cos(th[-1]), y[k0] + R * np.sin(th[-1])),
                    xytext=(x[k0] + R * np.cos(th[-4]), y[k0] + R * np.sin(th[-4])),
                    arrowprops=dict(arrowstyle="-|>", color=STATE_COL["TURN"], lw=2, mutation_scale=16), zorder=5)
    # IR trigger markers (shifted with a leader line when two triggers happen at the same spot)
    placed = []
    for i, (te, kind, msg) in enumerate(evs):
        k = int(np.argmin(np.abs(lg.t - te)))
        px, py = lg.x[k], lg.y[k]
        mx, my = px, py
        if any(math.hypot(mx - qx, my - qy) < 0.16 for qx, qy in placed):
            best = None
            for ang in range(0, 360, 30):
                cx = px + 0.36 * math.cos(math.radians(ang))
                cy = py + 0.36 * math.sin(math.radians(ang))
                dmin = min([math.hypot(cx - qx, cy - qy) for qx, qy in placed] +
                           [float(np.min(np.hypot(x - cx, y - cy))) * 1.5])
                if abs(cx) > 1.9 or abs(cy) > 1.9:
                    dmin -= 1
                if best is None or dmin > best[0]:
                    best = (dmin, cx, cy)
            mx, my = best[1], best[2]
            ax.plot([px, mx], [py, my], color=IR_COL[kind], lw=1.6, zorder=7)
            ax.plot(px, py, "o", ms=6, color=IR_COL[kind], zorder=7)
        placed.append((mx, my))
        ax.plot(mx, my, "o", ms=18, color="white", mec=IR_COL[kind], mew=3.0, zorder=8)
        ax.text(mx, my, str(i + 1), ha="center", va="center", fontsize=11.5, fontweight="bold", color=NAVY, zorder=9)
    # time ticks: label placed on the side away from the nearest trigger marker (skipped if on top of one)
    step = 20 if s["dur"] > 60 else 10
    n_ticks = 0
    for tt in np.arange(step, t_rel[-1] - 3, step):
        k = int(np.argmin(np.abs(t_rel - tt)))
        dists = [(math.hypot(x[k] - qx, y[k] - qy), qx, qy) for qx, qy in placed]
        near = min(dists) if dists else (9.0, 0.0, 0.0)
        if near[0] < 0.2:
            continue
        sx = -1 if near[0] < 0.6 and near[1] > x[k] else 1
        sy = -1 if near[0] < 0.6 and near[2] > y[k] else 1
        ax.plot(x[k], y[k], "o", color="white", mec=NAVY, mew=1.6, ms=7, zorder=6)
        ax.annotate(f"{tt:.0f} s", (x[k], y[k]), xytext=(8 * sx, 8 * sy), textcoords="offset points", fontsize=11.5,
                    ha="left" if sx > 0 else "right", va="bottom" if sy > 0 else "top",
                    color=NAVY, zorder=7, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        n_ticks += 1
    # robot footprint at start and end
    for k, alpha in ((ia, 0.55), (len(lg.x) - 1, 1.0)):
        ol = body_outline_world(ctx.cfg, lg.x[k], lg.y[k], lg.heading_world[k])
        ax.add_patch(mpatches.Polygon(ol, closed=True, fc=NAVY, ec=GOLD, lw=2, alpha=alpha, zorder=10))
        h = math.radians(lg.heading_world[k])
        ax.annotate("", xy=(lg.x[k] + 0.26 * math.cos(h), lg.y[k] + 0.26 * math.sin(h)), xytext=(lg.x[k], lg.y[k]),
                    arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.5, mutation_scale=18), zorder=11)
    ax.text(lg.x[ia], lg.y[ia] - 0.36, "START", ha="center", va="top", fontsize=12, fontweight="bold", color=NAVY, zorder=12)
    ax.text(lg.x[-1], lg.y[-1] - 0.24, "END", ha="center", va="top", fontsize=12, fontweight="bold", color=NAVY, zorder=12)
    ax.set_xlim(-2.12, 2.12)
    ax.set_ylim(-2.12, 2.12)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(True, color="#E2E6EA", lw=0.7, zorder=0)
    ax.set_title("Top view")

    axs.axis("off")
    axs.set_xlim(0, 1)
    axs.set_ylim(0, 1)
    rows = [
        (f"{s['path']:.2f} m", "path length"),
        (f"{len(evs)}", f"avoidance manoeuvres\n({s['n_turn']} turns, {s['n_back']} back-ups)"),
        (f"{s['body_ep']}", "body–obstacle contacts"),
        (f"{s['robot_ep']}", "contact episodes, any robot part"),
        (f"{s['tilt']:.1f}°", "maximum body tilt"),
        (f"{s['soc0'] - s['soc1']:.1f} %", f"battery used (SOC {s['soc0']:.1f} → {s['soc1']:.1f} %)"),
    ]
    y0 = 0.985
    for big, small in rows:
        axs.text(0.02, y0, big, fontsize=27, fontweight="bold", color=NAVY, va="top")
        axs.text(0.43, y0 - 0.012, small, fontsize=13.5, color="#3E4A56", va="top")
        y0 -= 0.104
    handles = [Line2D([], [], color=STATE_COL["FWD"], lw=5, label="path, FORWARD state"),
               Line2D([], [], color=STATE_COL["TURN"], lw=3.5, label="turn on the spot (arc = heading change)"),
               Line2D([], [], color=STATE_COL["BACKUP"], lw=5, label="path, BACK-UP state")]
    for kind in ("right", "left", "both"):
        handles.append(Line2D([], [], marker="o", ls="", ms=15, mfc="white", mec=IR_COL[kind], mew=3, label=IR_LABEL[kind]))
    if n_ticks:
        handles.append(Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=NAVY, mew=1.6, label="time since AUTO start"))
    axs.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.02), fontsize=12.5, frameon=True,
               title="Legend (numbers = trigger order)", title_fontsize=12.5)
    finish(fig, ctx, "fig_auto_arena_map.png", "Autonomous arena run: top-down map with path by state, IR triggers, scorecard")


def spans(mask, t):
    """Contiguous True runs of a bool array -> list of (t_start, t_end)."""
    out = []
    m = np.asarray(mask, bool)
    if not m.any():
        return out
    d = np.diff(m.astype(int))
    starts = list(np.nonzero(d == 1)[0] + 1)
    ends = list(np.nonzero(d == -1)[0] + 1)          # first index after each run
    if m[0]:
        starts = [0] + starts
    if m[-1]:
        ends = ends + [len(m)]
    dt = t[1] - t[0] if len(t) > 1 else 0.02
    for a, b in zip(starts, ends):
        t_end = t[b] if b < len(t) else t[-1] + dt
        out.append((t[a], t_end - t[a]))
    return out


def fig_arena_timeline(ctx, lg, ia, evs):
    t = lg.t[ia:] - lg.t[ia]
    fig = new_fig(13.33, 6.8, "Autonomous run: heading, behaviour state and IR sensors",
                  "Each IR trigger moves the heading target; the heading PID turns the robot until |error| < 5° for 0.3 s")
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.05])
    ax = fig.add_subplot(gs[0])
    ai = fig.add_subplot(gs[1], sharex=ax)
    st = lg.auto_state[ia:]
    for k in ("TURN", "BACKUP"):
        for a, w in spans(st == k, t):
            ax.axvspan(a, a + w, color=STATE_COL[k], alpha=0.17, lw=0)
    ax.plot(t, lg.target[ia:], color=GOLD, lw=2.8, ls="--", label="heading target", drawstyle="steps-post")
    ax.plot(t, lg.yaw_est[ia:], color=NAVY, lw=2.6, label="IMU heading estimate")
    ax.plot(t, lg.yaw_true[ia:], color=SKY, lw=1.6, label="true heading (physics)")
    yl = ax.get_ylim()
    for i, (te, kind, msg) in enumerate(evs):
        tr = te - lg.t[ia]
        ax.axvline(tr, color=IR_COL[kind], lw=1.4, alpha=0.9)
        ax.text(tr, yl[1] + 0.02 * (yl[1] - yl[0]), str(i + 1), ha="center", va="bottom", fontsize=12, fontweight="bold",
                color="white", bbox=dict(boxstyle="circle,pad=0.25", fc=IR_COL[kind], ec="none"))
    ax.set_ylim(yl[0], yl[1] + 0.12 * (yl[1] - yl[0]))
    ax.set_ylabel("heading [deg]")
    h = [Line2D([], [], color=GOLD, lw=2.8, ls="--", label="heading target"),
         Line2D([], [], color=NAVY, lw=2.6, label="IMU heading estimate"),
         Line2D([], [], color=SKY, lw=1.6, label="true heading (physics)"),
         mpatches.Patch(color=STATE_COL["TURN"], alpha=0.3, label="TURN state"),
         mpatches.Patch(color=STATE_COL["BACKUP"], alpha=0.3, label="BACK-UP state")]
    # the legend goes where the heading curve is high (least overlap with the data and the markers)
    tt_ = t
    yy_ = lg.yaw_est[ia:]
    best = None
    for x0 in np.linspace(0.05, 0.62, 20):
        sel = (tt_ >= tt_[-1] * x0) & (tt_ <= tt_[-1] * (x0 + 0.36))
        if not sel.any():
            continue
        low = float(np.min(yy_[sel]))
        if best is None or low > best[0]:
            best = (low, x0)
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(best[1] if best else 0.2, 0.03), fontsize=12.5, ncol=2)
    ax.tick_params(labelbottom=False)
    for row, (key, lab, col) in enumerate((("irR", "right IR", GREEN), ("irL", "left IR", PURPLE))):
        for a, w in spans(lg[key][ia:], t):
            ai.add_patch(mpatches.Rectangle((a, row + 0.18), max(w, 0.15), 0.64, fc=col, ec=col, lw=1.5))
    ai.set_yticks([0.5, 1.5])
    ai.set_yticklabels(["right IR", "left IR"])
    ai.set_ylim(0, 2)
    ai.grid(False, axis="y")
    ai.set_xlim(0, t[-1])
    ai.set_xlabel("time since AUTO mode [s]")
    ai.set_title("IR obstacle flags (debounced, 3 ticks)", fontsize=14, loc="left", pad=4)
    finish(fig, ctx, "fig_auto_timeline.png", "Autonomous run timeline: heading/target, behaviour states, IR flags")


# ==========================================================================
# 4. Power
# ==========================================================================
def get_power_run(ctx):
    if "power" in ctx.cache:
        return ctx.cache["power"]
    sim = HexapodSim(ctx.cfg, "flat", seed=0)
    stand = Command(armed=True, pot1=255, pot2=128)
    walk = Command(ly=100, armed=True, pot1=255, pot2=128)
    turn = Command(rx=100, armed=True, pot1=255, pot2=128)
    off = Command(armed=False, pot1=255, pot2=128)
    phases = [(0.0, stand, "stand"), (9.0, walk, "walk"), (19.0, turn, "turn"), (25.0, stand, "stand"), (29.0, off, "sit")]
    lg = sim.run(33.0, policies.sequence([(a, c) for a, c, _ in phases]))
    t = lg.t - lg.t[0] + ctx.cfg.control_dt
    ctx.cache["power"] = dict(sim=sim, log=lg, t=t, phases=phases)
    return ctx.cache["power"]


def study_case(cfg, supply_v, reach_mm, walk_s=8.0):
    c = cfg.copy()
    c.servo.supply_v = supply_v
    c.stance.reach_mm = reach_mm
    rep = static_report(c)
    sim = HexapodSim(c, "flat", seed=0)
    up = sim.stand_up(timeout_s=10.0, extra_s=0.0)
    stood = bool(up.n and up.state[-1] == "ACTIVE")
    st = sim.run(4.0, policies.stand())
    h_cmd = float(st.body_height_cmd[-1])
    z = float(np.mean(st.z[-50:])) * 1000
    i_stand = float(np.mean(st.servo_current_a[-50:]))
    t0 = sim.last_tel
    wk = sim.run(walk_s, lambda t, tel: WALK)
    stall = c.servo.stall_torque_nm(supply_v)
    steady = (wk.t - wk.t[0]) >= 2.0
    tq = np.abs(wk.joint_torques[steady]).reshape(int(steady.sum()), -1, c.dof_per_leg) / stall * 100
    fem = tq[:, :, 1]
    fwd, _ = walk_frame(t0, wk)
    return dict(v=supply_v, reach=reach_mm, stood=stood,
                static_femur=rep["torque"]["per_joint_max_pct"]["femur"], static_max=rep["torque"]["max_pct_gait"],
                sag=h_cmd - z, h_cmd=h_cmd, z=z, i_stand=i_stand,
                femur_p95=float(np.percentile(fem, 95)), femur_peak=float(fem.max()),
                i_walk=float(np.mean(wk.servo_current_a[steady])), i_walk_peak=float(np.max(wk.servo_current_a[steady])),
                speed=fwd[-1] / (wk.t[-1] - t0.t) * 1000,
                tilt=float(max(np.abs(wk.roll_true).max(), np.abs(wk.pitch_true).max())))


def sec_power(ctx):
    cfg = ctx.cfg
    P = get_power_run(ctx)
    lg, t = P["log"], P["t"]
    lg.to_csv(ctx.data_dir / "power_sequence.csv")
    ev_active = [e[0] for e in lg.events if e[1] == "ACTIVE"]
    t_active = (ev_active[0] - lg.t[0] + cfg.control_dt) if ev_active else 2.0
    I = lg.servo_current_a
    Ib = lg.battery_current_a

    def win(a, b):
        return (t >= a) & (t < b)
    w_stand = win(max(t_active + 3.0, 5.0), 9.0)
    w_walk = win(10.0, 19.0)
    w_walk_all = win(9.0, 19.0)
    w_turn = win(20.0, 25.0)
    w_up = win(0.0, t_active + 1.0)
    stall = cfg.servo.stall_torque_nm()
    ctx.m(stand_current_a=np.mean(I[w_stand]), stand_battery_current_a=np.mean(Ib[w_stand]),
          walk_current_mean_a=np.mean(I[w_walk]), walk_current_peak_a=np.max(I[w_walk_all]),
          walk_current_p95_a=np.percentile(I[w_walk], 95), walk_battery_current_a=np.mean(Ib[w_walk]),
          walk_buck_limited_pct=100 * np.mean(lg.buck_limited[w_walk]),
          turn_current_mean_a=np.mean(I[w_turn]), standup_current_peak_a=np.max(I[w_up]),
          buck_limit_a=cfg.power.buck_limit_a, walk_peak_util_substep_pct=100 * np.max(lg.max_util[w_walk]))

    # counterfactual: the same stand-up without the firmware's power-up dt quirk
    cq = cfg.copy()
    cq.safety.replicate_powerup_dt = False
    simq = HexapodSim(cq, "flat", seed=0)
    lq = simq.run(6.0, policies.stand())
    tq_ = lq.t - lq.t[0] + cfg.control_dt
    ctx.m(standup_current_peak_no_quirk_a=float(np.max(lq.servo_current_a)),
          standup_current_mean_3s_a=float(np.mean(I[t < 3.0])))

    # ---------- (a) current vs time ----------
    from scipy.ndimage import uniform_filter1d
    fig = new_fig(13.33, 7.0, "Servo-rail and battery current over a typical session",
                  "MG995 model I = I_idle + |τ|/τ_stall · (I_stall − I_idle), summed over 18 servos; 6.0 V rail, 3S LiPo")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.17, 1])
    axp = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1], sharex=axp)
    bounds = [(0.0, t_active, "stand-up"), (t_active, 9.0, "standing"), (9.0, 19.0, "walking (full speed)"),
              (19.0, 25.0, "turning in place"), (25.0, 29.0, "standing"), (29.0, t[-1], "sit-down, off")]
    for i, (a, b, lab) in enumerate(bounds):
        m = win(a, b)
        mean = float(np.mean(I[m])) if m.any() else 0
        fc = NAVY if i % 2 == 0 else "#3D4E5E"
        axp.add_patch(mpatches.Rectangle((a, 0), b - a, 1, fc=fc, ec="white", lw=2))
        narrow = (b - a) < 3.0
        axp.text((a + b) / 2, 0.66, lab, ha="center", va="center", fontsize=11 if narrow else 12.5, color="white",
                 fontweight="bold")
        axp.text((a + b) / 2, 0.27, f"{mean:.1f} A" + ("" if narrow else " avg"), ha="center", va="center",
                 fontsize=11 if narrow else 12, color=GOLD)
        if i % 2 == 0:
            ax.axvspan(a, b, color=LIGHT, lw=0, zorder=0)
    axp.set_ylim(0, 1)
    axp.set_yticks([])
    axp.grid(False)
    axp.tick_params(labelbottom=False, bottom=False)
    for sp in axp.spines.values():
        sp.set_visible(False)
    ax.plot(t, I, color=SKY, lw=0.9, alpha=0.8, label="servo rail, 20 ms samples", zorder=2)
    ax.plot(t, uniform_filter1d(I, 25, mode="nearest"), color=NAVY, lw=2.8, label="servo rail, 0.5 s average", zorder=3)
    ax.plot(t, Ib, color=GOLD, lw=2.4, label="battery current (11.1 V side)", zorder=3)
    sel = tq_ <= t_active + 2.5
    ax.plot(tq_[sel], uniform_filter1d(lq.servo_current_a, 25, mode="nearest")[sel], color=PURPLE, lw=2.2,
            ls=(0, (4, 2)), label="stand-up without the power-up dt quirk (0.5 s avg)", zorder=3)
    ax.axhline(cfg.power.buck_limit_a, color=VERM, lw=2, ls="--", zorder=1)
    ymax = max(float(I.max()), float(lq.servo_current_a.max())) * 1.08
    ax.text(t[-1] - 0.3, cfg.power.buck_limit_a + 0.35, f"buck converter current limit {cfg.power.buck_limit_a:.0f} A",
            color=VERM, fontsize=12.5, va="bottom", ha="right")
    kpk = int(np.argmax(I))
    ax.annotate(f"stand-up peak {I[kpk]:.0f} A (20 ms)\nabove the buck limit:\nflagged, not limited, by the model",
                (t[kpk], I[kpk]), xytext=(t[kpk] + 1.6, I[kpk] * 0.93), fontsize=12, color=NAVY, va="top",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3))
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, ymax)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("current [A]")
    ax.legend(loc="upper right", fontsize=12.2)
    finish(fig, ctx, "fig_power_current.png", "Servo-rail and battery current vs time: stand-up, stand, walk, turn, sit")

    # ---------- (b) per-joint torque utilisation ----------
    runs = get_pid_runs(ctx)
    wl = runs[True]["log"]
    steady = (wl.t - wl.t[0]) >= 3.0
    tq = np.abs(wl.joint_torques[steady]) / stall * 100
    n = cfg.num_legs
    dof = cfg.dof_per_leg
    peak = tq.max(axis=0).reshape(n, dof)
    p95 = np.percentile(tq, 95, axis=0).reshape(n, dof)
    rep = static_report(cfg)
    stat = np.array(rep["torque"]["gait_worst_pct"])
    names = [L.name for L in K.leg_layout(cfg)]
    jn = ["coxa", "femur", "tibia"][:dof]
    for j, nm in enumerate(jn):
        ctx.m(**{f"walk_util_{nm}_peak_pct": peak[:, j].max(), f"walk_util_{nm}_p95_pct": p95[:, j].max(),
                 f"static_util_{nm}_pct": stat[:, j].max()})
    fig = new_fig(13.33, 6.6, "Servo torque use per joint while walking (PID ON, full speed)",
                  f"Bars: 95th percentile, whisker: peak of 20 ms averages. Diamonds: static tripod worst case. Stall = {stall:.2f} N·m at 6.0 V")
    ax = fig.add_subplot()
    w = 0.26
    xs = np.arange(n)
    for j in range(dof):
        xj = xs + (j - (dof - 1) / 2) * w
        ax.bar(xj, p95[:, j], w * 0.92, color=JOINT_COL[j], ec=NAVY, lw=0.8, label=f"{jn[j]} (p95)", zorder=3)
        ax.errorbar(xj, p95[:, j], yerr=[np.zeros(n), peak[:, j] - p95[:, j]], fmt="none", ecolor=NAVY, elinewidth=1.6,
                    capsize=5, capthick=1.6, zorder=4)
        ax.plot(xj, stat[:, j], "D", ms=9, mfc="white", mec=NAVY, mew=1.8, zorder=5, clip_on=False,
                label="static tripod worst case" if j == 0 else None)
    ax.axhline(100, color=VERM, lw=2.2, ls="--", zorder=2)
    ax.text(n - 0.5, 101.5, "stall torque (100 %)", ha="right", va="bottom", color=VERM, fontsize=13)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=15, fontweight="bold")
    ax.set_xlabel("leg")
    ax.set_ylabel("torque [% of stall at 6.0 V]")
    ax.set_ylim(0, 112)
    ax.set_xlim(-0.6, n - 0.4)
    ax.legend(loc="upper left", ncol=4, fontsize=12.5)
    finish(fig, ctx, "fig_power_joint_util.png", "Per-joint torque utilisation while walking (p95 and peak) vs static estimate")

    # ---------- (c) 5 V vs 6 V and reach 60 vs 100 ----------
    cases = [(6.0, 60.0), (5.0, 60.0), (6.0, 100.0), (5.0, 100.0)]
    res = [study_case(cfg, v, r, 5.0 if ctx.quick else 8.0) for v, r in cases]
    for c in res:
        sfx = f"{int(c['v'])}v" + ("" if c["reach"] == 60 else f"_reach{int(c['reach'])}")
        ctx.m(**{f"femur_util_{sfx}_pct": c["static_femur"], f"femur_util_walk_p95_{sfx}_pct": c["femur_p95"],
                 f"body_sag_{sfx}_mm": c["sag"], f"stand_current_{sfx}_a": c["i_stand"],
                 f"walk_current_{sfx}_a": c["i_walk"], f"walk_speed_{sfx}_mm_s": c["speed"]})
    fig = new_fig(13.33, 6.6, "Design check: servo supply 5 V vs 6 V and stance reach 60 vs 100 mm",
                  "Same twin; only the servo supply and the stand reach change. Bold blue = firmware design (6 V, 60 mm)")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.4, 1, 1.12])
    axa, axb, axc = (fig.add_subplot(gs[i]) for i in range(3))
    labels = [f"{c['v']:.0f} V\n{c['reach']:.0f} mm" for c in res]
    xs = np.arange(len(res))
    cols = [BLUE, SKY, VERM, ORANGE]
    axa.bar(xs - 0.2, [c["static_femur"] for c in res], 0.38, color=cols, ec=NAVY, lw=1, hatch="//", alpha=0.55,
            label="static tripod worst case")
    axa.bar(xs + 0.2, [c["femur_p95"] for c in res], 0.38, color=cols, ec=NAVY, lw=1, label="physics, walking p95")
    for i, c in enumerate(res):
        axa.text(i - 0.2, c["static_femur"] + 2.0, f"{c['static_femur']:.0f}", ha="center", fontsize=12.5, color=NAVY,
                 fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9), zorder=5)
        axa.text(i + 0.2, c["femur_p95"] + 2.0, f"{c['femur_p95']:.0f}", ha="center", fontsize=12.5, color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9), zorder=5)
    axa.axhline(100, color=VERM, lw=2, ls="--")
    axa.set_ylim(0, 128)
    axa.set_ylabel("femur torque [% of stall]")
    axa.set_title("Femur servo load")
    leg_h = [mpatches.Patch(fc="#BBBBBB", ec=NAVY, hatch="//", label="static tripod worst case"),
             mpatches.Patch(fc="#777777", ec=NAVY, label="physics, walking p95")]
    axa.legend(handles=leg_h, loc="upper left", fontsize=12)
    axb.bar(xs, [c["sag"] for c in res], 0.62, color=cols, ec=NAVY, lw=1)
    for i, c in enumerate(res):
        axb.text(i, c["sag"] + 0.12, f"{c['sag']:.1f}", ha="center", fontsize=13, color=NAVY, fontweight="bold")
    axb.set_ylabel("body sag while standing [mm]")
    axb.set_title("Body sag")
    axb.set_ylim(0, max(c["sag"] for c in res) * 1.25 + 0.5)
    axc.bar(xs - 0.2, [c["i_stand"] for c in res], 0.38, color=cols, ec=NAVY, lw=1, alpha=0.55, hatch="..", label="standing")
    axc.bar(xs + 0.2, [c["i_walk"] for c in res], 0.38, color=cols, ec=NAVY, lw=1, label="walking")
    for i, c in enumerate(res):
        axc.text(i - 0.2, c["i_stand"] + 0.25, f"{c['i_stand']:.1f}", ha="center", fontsize=11.5, color=NAVY)
        axc.text(i + 0.2, c["i_walk"] + 0.25, f"{c['i_walk']:.1f}", ha="center", fontsize=11.5, color=NAVY, fontweight="bold")
    axc.axhline(cfg.power.buck_limit_a, color=VERM, lw=2, ls="--")
    axc.set_ylim(0, 18.5)
    axc.set_ylabel("servo-rail current [A]")
    axc.set_title("Current")
    leg_c = [mpatches.Patch(fc="#BBBBBB", ec=NAVY, hatch="..", label="standing"),
             mpatches.Patch(fc="#777777", ec=NAVY, label="walking (mean)")]
    axc.legend(handles=leg_c, loc="upper left", fontsize=12)
    for a in (axa, axb, axc):
        a.set_xticks(xs)
        a.set_xticklabels(labels, fontsize=13)
        a.grid(False, axis="x")
        a.get_xticklabels()[0].set_fontweight("bold")
        a.get_xticklabels()[0].set_color(BLUE)
        a.set_xlabel("servo supply / stance reach", fontsize=13.5)
    finish(fig, ctx, "fig_power_voltage_reach.png", "5 V vs 6 V and reach 60 vs 100 mm: femur load, body sag, current")

    # ---------- (d) battery runtime ----------
    A = ctx.cache.get("arena")
    cases_rt = [("standing", float(np.mean(I[w_stand])), GREEN)]
    if A is not None:
        la = A["log"]
        ia = int(np.argmax(la.mode == "AUTO"))
        cases_rt.append(("autonomous mode (arena)", float(np.mean(la.servo_current_a[ia:])), BLUE))
    cases_rt.append(("walking, full speed", float(np.mean(I[w_walk])), VERM))
    v_cut = cfg.power.cutoff_v_per_cell * cfg.power.cells
    fig = new_fig(13.33, 6.4, "Battery runtime prediction",
                  f"3S {cfg.power.capacity_mah:.0f} mAh LiPo from full charge, constant average load measured in the twin, buck efficiency {cfg.power.buck_efficiency:.0%}")
    ax = fig.add_subplot()
    tmax = 0
    curves = []
    for name, i_rail, col in cases_rt:
        pm = PowerModel(cfg)
        pm.reset(soc=1.0)
        ts, vs = [0.0], [pm._solve(i_rail).v_batt]       # loaded voltage at t = 0
        tt = 0.0
        t_cut = None
        while tt < 180 * 60:
            stt = pm.update(i_rail, 5.0)
            tt += 5.0
            ts.append(tt)
            vs.append(stt.v_batt)
            if stt.v_batt < v_cut:
                t_cut = tt / 60
                break
        ts = np.array(ts) / 60
        tmax = max(tmax, ts[-1])
        curves.append((name, i_rail, col, ts, vs, t_cut))
        key = {"standing": "runtime_stand_min", "walking, full speed": "runtime_walk_min"}.get(name, "runtime_auto_min")
        ctx.m(**{key: t_cut if t_cut else float("nan")})
    last_lab = []
    for name, i_rail, col, ts, vs, t_cut in curves:
        rt = f"≈ {t_cut:.0f} min" if t_cut else "> 3 h"
        ax.plot(ts, vs, color=col, lw=3.0, label=f"{name}: {i_rail:.1f} A rail → {rt}")
        if t_cut:
            ax.plot(t_cut, v_cut, "o", color=col, ms=12, mec="white", mew=2, zorder=5)
            dy = 16
            for tl_ in last_lab:
                if abs(tl_ - t_cut) < 0.06 * tmax:
                    dy += 26
            last_lab.append(t_cut)
            ax.annotate(rt, (t_cut, v_cut), xytext=(-8, dy), textcoords="offset points", ha="right",
                        color=col, fontsize=15, fontweight="bold")
    ax.axhline(v_cut, color=NAVY, lw=2, ls="--")
    ax.text(tmax * 1.0, v_cut - 0.08, f"firmware low-battery cutoff {v_cut:.1f} V (3.5 V/cell): robot sits down and locks",
            ha="right", va="top", color=NAVY, fontsize=12.5)
    ax.set_xlim(0, tmax * 1.03)
    ax.set_ylim(v_cut - 0.6, 12.8)
    ax.set_xlabel("time [min]")
    ax.set_ylabel("battery terminal voltage [V]")
    ax.legend(loc="upper right")
    finish(fig, ctx, "fig_power_runtime.png", "Battery voltage vs time and predicted runtime for standing/autonomous/walking loads")


# ==========================================================================
# 5. Static analysis figures
# ==========================================================================
def sec_static(ctx):
    cfg = ctx.cfg
    rep = static_report(cfg)
    st = cfg.stance
    Lc, F, T = cfg.coxa_mm, cfg.femur_mm, cfg.tibia_mm
    ctx.m(static_stand_margin_mm=rep["stability"]["stand_margin_mm"],
          static_walk_min_margin_mm=rep["stability"]["walk_min_margin_mm"],
          static_max_stride_mm=rep["stride"]["max_forward_mm"],
          static_stand_current_a=rep["current"]["standing_a"], static_walk_current_a=rep["current"]["walking_a"],
          static_runtime_walk_min=rep["current"]["runtime_walk_min"],
          static_femur_util_pct=rep["torque"]["per_joint_max_pct"]["femur"],
          stand_femur_deg=rep["stance"][0]["angles_deg"][1], stand_tibia_deg=rep["stance"][0]["angles_deg"][2])

    # ---------- side view ----------
    lim = cfg.joint_limits_deg
    fig = new_fig(13.33, 7.0, "Leg kinematics: workspace and poses (side view)",
                  f"Real link lengths: coxa {Lc:.1f} mm, femur {F:.1f} mm, tibia {T:.1f} mm; IK = port of the firmware legIK()")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])
    ax = fig.add_subplot(gs[0])
    axi = fig.add_subplot(gs[1])
    pts = K.workspace_side(cfg, 90)
    ax.scatter(pts[:, 0] + Lc, pts[:, 1], s=3, color=SKY, alpha=0.22, lw=0, zorder=1)
    b = K.workspace_boundary(cfg)
    ax.plot(b[:, 0] + Lc, b[:, 1], color=SKY, lw=1.6, zorder=2)
    leg0 = K.leg_layout(cfg)[1]

    def chain(reach, height, lift=0.0):
        p = K.neutral_foot(cfg, leg0, reach, height) + np.array([0, 0, lift])
        a, _ = K.ik(cfg, leg0, p)
        f = math.radians(a[1])
        tt = math.radians(a[2])
        knee = (Lc + F * math.cos(f), F * math.sin(f))
        foot = (knee[0] + T * math.sin(f + tt), knee[1] - T * math.cos(f + tt))
        return np.array([(0, 0), (Lc, 0), knee, foot]), a
    ax.add_patch(mpatches.FancyBboxPatch((-95, -cfg.body_thickness_mm / 2), 88, cfg.body_thickness_mm,
                                         boxstyle="round,pad=0,rounding_size=6", fc=NAVY, ec=NAVY, zorder=3))
    ax.text(-51, 0, "body", ha="center", va="center", color="white", fontsize=13, fontweight="bold", zorder=4)
    ax.fill_between([-110, 330], -st.height_mm - 30, -st.height_mm, color="#D9DDE1", zorder=0)
    ax.axhline(-st.height_mm, color=GREY, lw=1.5, zorder=1)
    ax.text(322, -st.height_mm - 15, "ground", ha="right", va="center", fontsize=12.5, color="#4A5662")
    c_sit, a_sit = chain(st.sit_reach_mm, st.sit_height_mm)
    ax.plot(c_sit[:, 0], c_sit[:, 1], "-o", color=GREY, lw=3.2, ms=9, mfc="white", mec=GREY, mew=2, zorder=4)
    c_sw, a_sw = chain(st.reach_mm, st.height_mm, cfg.gait.step_height_mm)
    ax.plot(c_sw[:, 0], c_sw[:, 1], marker="o", color=ORANGE, lw=2.6, ms=7, mfc="white", mec=ORANGE, mew=2, ls="--", zorder=5)
    c_st, a_st = chain(st.reach_mm, st.height_mm)
    ax.plot(c_st[:, 0], c_st[:, 1], "-o", color=NAVY, lw=5, ms=11, mfc=GOLD, mec=NAVY, mew=2, zorder=6)
    rr = Lc + st.reach_mm + 14
    ax.plot([rr, rr], [-st.height_min_mm, -st.height_max_mm], color=GOLD, lw=8, solid_capstyle="butt", zorder=7)
    ax.annotate(f"body height\n{st.height_min_mm:.0f}–{st.height_max_mm:.0f} mm", (rr, -st.height_max_mm + 5),
                xytext=(rr + 30, -st.height_max_mm - 18), fontsize=12.5, color="#8A6A1F", fontweight="bold", va="top",
                arrowprops=dict(arrowstyle="-", color=GOLD, lw=1.5), zorder=8)
    lbl_box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    for (p, lab, off, ha) in ((c_st[0], "coxa pivot", (-30, 52), "center"), (c_st[1], "femur joint", (6, -42), "center"),
                              (c_st[2], "knee", (10, 8), "left"), (c_st[3], "foot", (-14, -4), "right")):
        ax.annotate(lab, p, xytext=off, textcoords="offset points", fontsize=13, color=NAVY, fontweight="bold", zorder=8,
                    ha=ha, va="bottom" if off[1] > 0 else "top", bbox=lbl_box,
                    arrowprops=dict(arrowstyle="-", color=NAVY, lw=1.1) if lab == "coxa pivot" else None)
    ax.set_aspect("equal")
    ax.set_xlim(-110, 330)
    ax.set_ylim(-185, 245)
    ax.set_xlabel("horizontal distance from the coxa pivot [mm]")
    ax.set_ylabel("height relative to the coxa plane [mm]")
    ax.set_title("One leg in its vertical plane")
    # info panel
    axi.axis("off")
    axi.set_xlim(0, 1)
    axi.set_ylim(0, 1)
    hh = [Line2D([], [], color=NAVY, lw=5, marker="o", ms=10, mfc=GOLD, mec=NAVY,
                 label=f"stand: reach {st.reach_mm:.0f}, height {st.height_mm:.0f} mm"),
          Line2D([], [], color=ORANGE, lw=2.6, ls="--", marker="o", ms=7, mfc="white", mec=ORANGE,
                 label=f"swing apex: foot lifted {cfg.gait.step_height_mm:.0f} mm"),
          Line2D([], [], color=GREY, lw=3.2, marker="o", ms=9, mfc="white", mec=GREY,
                 label=f"sit: reach {st.sit_reach_mm:.0f}, height {st.sit_height_mm:.0f} mm"),
          mpatches.Patch(fc=SKY, alpha=0.45, ec=SKY, label="reachable within the joint limits"),
          Line2D([], [], color=GOLD, lw=8, label="body-height range (pot 2)")]
    axi.legend(handles=hh, loc="upper left", fontsize=13, bbox_to_anchor=(0.0, 1.0), title="Poses", title_fontsize=13.5)
    rows = [("pose", "coxa", "femur", "tibia"),
            ("stand", sfmt(a_st[0], 0, "°"), sfmt(a_st[1], 1, "°"), sfmt(a_st[2], 1, "°")),
            ("swing apex", sfmt(a_sw[0], 0, "°"), sfmt(a_sw[1], 1, "°"), sfmt(a_sw[2], 1, "°")),
            ("sit", sfmt(a_sit[0], 0, "°"), sfmt(a_sit[1], 1, "°"), sfmt(a_sit[2], 1, "°")),
            ("limits", f"{lim.coxa[0]:+.0f}…{lim.coxa[1]:+.0f}°", f"{lim.femur[0]:+.0f}…{lim.femur[1]:+.0f}°",
             f"{lim.tibia[0]:+.0f}…{lim.tibia[1]:+.0f}°")]
    y0 = 0.50
    axi.text(0.0, y0 + 0.075, "Joint angles (firmware convention)", fontsize=14, fontweight="bold", color=NAVY)
    for r_i, row in enumerate(rows):
        yy = y0 - r_i * 0.075
        for c_i, (cell, xx) in enumerate(zip(row, (0.0, 0.33, 0.56, 0.79))):
            axi.text(xx, yy, cell.replace("-", "−"), fontsize=13.5, va="top",
                     color=NAVY if r_i == 0 or c_i == 0 else "#2F3B46",
                     fontweight="bold" if (r_i == 0 or c_i == 0) else "normal")
    axi.plot([0, 0.98], [y0 - 0.058, y0 - 0.058], color="#C9CED3", lw=1.2)
    axi.text(0.0, 0.02, "+femur = up, +tibia = foot outward, 0° = reference pose\n(coxa straight out, femur level, tibia vertical)",
             fontsize=12, color="#4A5662", va="bottom")
    finish(fig, ctx, "fig_static_workspace.png", "Leg workspace (side view) with stand, sit and swing-apex poses + joint-angle table")

    # ---------- top view ----------
    legs = K.leg_layout(cfg)
    ang = K.stance_angles(cfg, legs)
    chains = [K.leg_chain_points(cfg, L, ang[i]) for i, L in enumerate(legs)]
    feet = np.array([c[-1][:2] for c in chains])
    off = phase_offsets(cfg, legs)
    gA = off < 0.25
    fig = new_fig(13.33, 7.4, "Top view: stand pose, tripod support polygons and IR sensors",
                  "Tripod gait: group A = LF + LR + RM, group B = LM + RF + RR; centre of mass at the body centre")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1])
    ax = fig.add_subplot(gs[0])
    axt = fig.add_subplot(gs[1])
    hall = _hull(feet)
    ax.add_patch(mpatches.Polygon(hall, closed=True, fc=GOLD, alpha=0.10, ec=GOLD, lw=1.6, ls="--", zorder=0))
    margins = {}
    for msk, col, name in ((gA, BLUE, "A"), (~gA, VERM, "B")):
        h = _hull(feet[msk])
        ax.add_patch(mpatches.Polygon(h, closed=True, fc=col, alpha=0.13, ec=col, lw=2.6, zorder=1))
        margins[name] = stability_margin(feet[msk])
        # nearest edge point
        best = None
        for i in range(len(h)):
            a, bb = h[i], h[(i + 1) % len(h)]
            e = bb - a
            tt = np.clip(np.dot(-a, e) / np.dot(e, e), 0, 1)
            q = a + tt * e
            dd = np.linalg.norm(q)
            if best is None or dd < best[0]:
                best = (dd, q)
        ax.plot([0, best[1][0]], [0, best[1][1]], color=col, lw=2.2, ls=":", zorder=6)
        ax.annotate(f"margin {name}: {best[0]:.0f} mm", best[1], xytext=(-6, 10 if best[1][1] >= 0 else -10),
                    textcoords="offset points", ha="right", va="bottom" if best[1][1] >= 0 else "top", fontsize=12.5,
                    color=col, fontweight="bold", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, lw=1.2, alpha=0.95))
    poly = _polygon(legs, 14.0)
    ax.add_patch(mpatches.Polygon(poly, closed=True, fc=NAVY, ec=NAVY, zorder=3))
    for s in cfg.ir.sensors:
        a0 = math.radians(s.yaw_deg)
        for o in (-cfg.ir.cone_deg, 0.0, cfg.ir.cone_deg):
            b2 = a0 + math.radians(o)
            ax.plot([s.x_mm, s.x_mm + s.range_mm * math.cos(b2)], [s.y_mm, s.y_mm + s.range_mm * math.sin(b2)],
                    color=GREEN, lw=2.2 if o == 0 else 1.2, alpha=0.95 if o == 0 else 0.6, zorder=2)
    for i, L in enumerate(legs):
        c = chains[i]
        col = BLUE if gA[i] else VERM
        ax.plot(c[:, 0], c[:, 1], "-", color="#15191E", lw=4.5, zorder=4, solid_capstyle="round")
        ax.plot(c[1:3, 0], c[1:3, 1], "o", color="#15191E", ms=6, zorder=5)
        ax.plot(feet[i, 0], feet[i, 1], "o", ms=14, mfc=col, mec="white", mew=2, zorder=6)
        u = feet[i] / np.linalg.norm(feet[i])
        ax.text(feet[i, 0] + u[0] * 30, feet[i, 1] + u[1] * 30, L.name, ha="center", va="center", fontsize=13,
                fontweight="bold", color=col, zorder=7)
    ax.plot(0, 0, "P", ms=13, mfc=GOLD, mec="white", mew=1.5, zorder=8)
    ax.annotate("", xy=(105, 0), xytext=(18, 0), arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=3, mutation_scale=20), zorder=8)
    ax.text(60, 10, "forward", color=GOLD, fontsize=12, fontweight="bold", ha="center", zorder=9)
    ax.set_aspect("equal")
    lim = np.abs(feet).max() + 60
    ir_reach = max(s.x_mm + s.range_mm for s in cfg.ir.sensors) + 15
    ax.set_xlim(-lim, max(lim, ir_reach))
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("x, forward [mm]")
    ax.set_ylabel("y, left [mm]")
    ax.set_title("Stand pose (reach 60 mm, height 110 mm)")
    axt.axis("off")
    axt.set_xlim(0, 1)
    axt.set_ylim(0, 1)
    rows = [(f"{min(margins.values()):.0f} mm", "static stability margin\n(tripod support, COM to polygon edge)"),
            (f"{rep['stability']['stand_margin_mm']:.0f} mm", "margin with all six feet down"),
            (f"{rep['torque']['max_pct_gait']:.0f} %", "worst femur torque in tripod\nsupport (% stall at 6 V)"),
            (f"{rep['stride']['max_forward_mm']:.0f} mm", f"max forward stride within joint\nlimits (configured {cfg.gait.max_stride_mm:.0f} mm)"),
            (f"{rep['current']['standing_a']:.1f} A", "static standing current estimate")]
    y0 = 0.96
    for big, small in rows:
        axt.text(0.0, y0, big, fontsize=25, fontweight="bold", color=NAVY, va="top")
        axt.text(0.47, y0 - 0.01, small, fontsize=13, color="#3E4A56", va="top")
        y0 -= 0.155
    hh = [mpatches.Patch(fc=BLUE, alpha=0.35, ec=BLUE, label="tripod A support polygon"),
          mpatches.Patch(fc=VERM, alpha=0.35, ec=VERM, label="tripod B support polygon"),
          mpatches.Patch(fc=GOLD, alpha=0.25, ec=GOLD, ls="--", label="all six feet"),
          Line2D([], [], color=GREEN, lw=2.2, label="IR beams (±12°, 200 mm)"),
          Line2D([], [], marker="P", ls="", ms=12, mfc=GOLD, mec="white", label="centre of mass")]
    axt.legend(handles=hh, loc="lower left", fontsize=12.5)
    finish(fig, ctx, "fig_static_topview.png", "Top view: stand pose, tripod support polygons with stability margins, IR beams")


# ==========================================================================
# 6. Gait diagram
# ==========================================================================
def sec_gait(ctx):
    cfg = ctx.cfg
    legs = K.leg_layout(cfg)
    n = len(legs)
    P = cfg.gait.period_s
    gg = GaitGenerator(cfg, legs)
    cycles = 2.0
    tl = gg.gait_timeline(cycles, 960)          # True = swing
    tt = np.linspace(0, cycles * P, tl.shape[0], endpoint=False)
    off = phase_offsets(cfg, legs)
    runs = get_pid_runs(ctx)
    lg = runs[True]["log"]
    fc = lg.foot_contacts.astype(bool)
    t = lg.t - lg.t[0]
    # align: first lift-off of the first leg after 4 s of walking
    i0 = int(np.argmax(t >= 4.0))
    k = i0
    while k < len(t) - 1 and not (fc[k, 0] and not fc[k + 1, 0]):
        k += 1
    k += 1
    win = (t >= t[k]) & (t < t[k] + cycles * P)
    tm = t[win] - t[k]
    fcw = fc[win]
    duty_meas = fc[(t >= 3.0)].mean(axis=0)
    ctx.m(gait_period_s=P, gait_duty_factor_cmd=gg.duty, gait_duty_factor_measured_mean=float(duty_meas.mean()),
          gait_duty_factor_measured_min=float(duty_meas.min()), gait_duty_factor_measured_max=float(duty_meas.max()))
    fig = new_fig(13.33, 7.0, "Tripod gait diagram: commanded vs measured in physics",
                  f"Period {P:.1f} s, duty factor {gg.duty:.2f}; group A = LF, LR, RM swing together, group B = LM, RF, RR")
    gs = fig.add_gridspec(1, 2)
    for col_i, (title, data, tx) in enumerate((("Commanded (firmware gait generator)", ~tl, tt),
                                               ("Measured foot contacts (MuJoCo touch sensors)", fcw, tm))):
        ax = fig.add_subplot(gs[col_i])
        for i, L in enumerate(legs):
            yrow = n - 1 - i
            for a, w in spans(data[:, i], tx):
                ax.add_patch(mpatches.Rectangle((a, yrow + 0.14), w, 0.72, fc=NAVY, ec=NAVY, lw=0.5, zorder=3))
            for a, w in spans(~data[:, i], tx):
                ax.add_patch(mpatches.Rectangle((a, yrow + 0.14), w, 0.72, fc=GOLD, ec=GOLD, alpha=0.55, lw=0.5, zorder=2))
        ax.set_yticks([n - 1 - i + 0.5 for i in range(n)])
        ax.set_yticklabels([f"{L.name}  ({'A' if off[i] < 0.25 else 'B'})" for i, L in enumerate(legs)], fontsize=14,
                           fontweight="bold")
        for i, lab in enumerate(ax.get_yticklabels()):
            lab.set_color(BLUE if off[i] < 0.25 else VERM)
        ax.set_ylim(0, n)
        ax.set_xlim(0, cycles * P)
        ax.grid(True, axis="x", color="#CCD2D8")
        ax.grid(False, axis="y")
        for c in range(1, int(cycles)):
            ax.axvline(c * P, color=GREY, lw=1.6, ls="--", zorder=4)
        ax.set_xlabel("time [s]")
        ax.set_title(title, fontsize=15.5)
        if col_i == 1:
            ax.text(0.99, -0.16, "measured duty factor per leg: " + ", ".join(f"{v:.2f}" for v in duty_meas),
                    transform=ax.transAxes, ha="right", fontsize=11.5, color="#4A5662")
    hh = [mpatches.Patch(fc=NAVY, label="stance (foot on ground)"), mpatches.Patch(fc=GOLD, alpha=0.6, label="swing (foot in the air)")]
    fig.legend(handles=hh, loc="outside lower center", ncol=2, fontsize=13.5)
    finish(fig, ctx, "fig_gait_diagram.png", "Gait diagram: commanded tripod timeline vs measured foot contacts")


# ==========================================================================
# 7. Auto-tune
# ==========================================================================
def sec_autotune(ctx):
    from hexapod_twin.autotune import autotune_heading_pid
    cfg = ctx.cfg
    n_ev = 14 if ctx.quick else 60

    def cb(i, ntot, best):
        if i == 1 or i % 10 == 0 or i == ntot:
            say(f"    autotune {i}/{ntot}  best cost {best['cost']:.2f} (Kp {best['kp']:.2f} Ki {best['ki']:.2f} Kd {best['kd']:.3f})")
    gains, hist = autotune_heading_pid(cfg, workers=ctx.workers, max_evals=n_ev, progress_cb=cb)
    base = gains["baseline"]
    ctx.m(tuned_kp=gains["kp"], tuned_ki=gains["ki"], tuned_kd=gains["kd"], firmware_kp=cfg.pid_heading.kp,
          firmware_ki=cfg.pid_heading.ki, firmware_kd=cfg.pid_heading.kd, autotune_cost_firmware=base["cost"],
          autotune_cost_tuned=gains["cost"], autotune_improvement_pct=gains["improvement_pct"],
          autotune_evals=gains["evals"], autotune_elapsed_s=gains["elapsed_s"], autotune_workers=gains["workers"])
    with open(ctx.data_dir / "autotune_history.json", "w", encoding="utf-8") as fh:
        json.dump({"gains": {k: v for k, v in gains.items() if k not in ("best", "baseline")},
                   "best": gains["best"], "baseline": base, "history": hist}, fh, indent=1, default=float)
    dt = cfg.control_dt
    r_fw = step_response(turn_run(cfg, 60.0), 60.0, dt)
    r_tu = step_response(turn_run(cfg, 60.0, (gains["kp"], gains["ki"], gains["kd"])), 60.0, dt)
    ctx.m(tuned_turn_overshoot_pct=r_tu["os_pct"], tuned_turn_settling_time_s=r_tu["settle"],
          tuned_turn_rise_time_s=r_tu["rise"])

    fig = new_fig(13.33, 6.8, "Heading-PID auto-tuning in the digital twin",
                  f"{gains['evals']} headless simulations ({gains['workers']} worker processes, {gains['elapsed_s']:.0f} s): coarse grid, then Nelder–Mead refinement")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    c = np.array([h["cost"] for h in hist])
    i = np.arange(1, len(c) + 1)
    ph = np.array([h.get("phase", "") for h in hist])
    for p, col, mk, lab in (("grid", SKY, "o", "coarse grid"), ("refine", GREEN, "o", "Nelder–Mead refine"),
                            ("baseline", VERM, "D", "firmware gains (baseline)")):
        msk = ph == p
        if msk.any():
            ax.scatter(i[msk], c[msk], s=70 if p == "baseline" else 46, color=col, marker=mk, ec="white", lw=0.8,
                       zorder=4 if p == "baseline" else 3, label=lab)
    ax.step(i, np.minimum.accumulate(c), where="post", color=NAVY, lw=2.8, label="best so far", zorder=5)
    ax.axhline(base["cost"], color=VERM, lw=1.5, ls="--", zorder=1)
    from matplotlib import ticker
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0)))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("evaluation #")
    ax.set_ylabel("cost (log scale)")
    ax.set_title("Convergence")
    ax.legend(loc="upper right", fontsize=12.5)
    t = r_fw["t"]
    ax2.plot([-0.3, 0, 0, t[-1]], [0, 0, 60, 60], color=GOLD, lw=2.6, ls="--", label="target")
    ax2.plot(r_fw["t"], r_fw["y"], color=NAVY, lw=3.0,
             label=f"firmware  Kp {cfg.pid_heading.kp:.2f}  Ki {cfg.pid_heading.ki:.2f}  Kd {cfg.pid_heading.kd:.2f}")
    ax2.plot(r_tu["t"], r_tu["y"], color=ORANGE, lw=3.0, ls=(0, (5, 2)),
             label=f"auto-tuned  Kp {gains['kp']:.2f}  Ki {gains['ki']:.2f}  Kd {gains['kd']:.2f}")
    ax2.set_xlim(-0.3, t[-1])
    ax2.set_ylim(-4, 75)
    ax2.set_xlabel("time since IR trigger [s]")
    ax2.set_ylabel("heading change [deg]")
    ax2.set_title("60° turn step: firmware vs tuned gains")
    ax2.legend(loc="lower right", fontsize=12)
    txt = (f"cost  firmware {base['cost']:.1f}  →  tuned {gains['cost']:.1f}  ({gains['improvement_pct']:.0f} % lower)\n"
           f"overshoot {r_fw['os_pct']:.1f} % → {r_tu['os_pct']:.1f} %,  settling {r_fw['settle']:.2f} s → {r_tu['settle']:.2f} s")
    ax2.text(0.02, 0.97, txt, transform=ax2.transAxes, va="top", fontsize=12, color=NAVY,
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#C9CED3"))
    finish(fig, ctx, "fig_autotune.png", "Auto-tune convergence and turn response with firmware vs auto-tuned gains")


# ==========================================================================
# 8. Morphology gallery
# ==========================================================================
def best_stride_tick(rec, model, info, ticks):
    rd = mujoco.MjData(model)
    best, bi = -1, ticks[0]
    for i in ticks:
        rd.qpos[:] = rec.q_arr[i]
        mujoco.mj_kinematics(model, rd)
        z = rd.site_xpos[info.foot_site_id][:, 2]
        if z.max() > best:
            best, bi = z.max(), i
    return bi


def sec_morph(ctx):
    from PIL import Image
    items = [("quadruped", "quadruped_example.json", "Quadruped"), ("hexapod", "hexapod_default.json", "Hexapod (real robot)"),
             ("octopod", "octopod_example.json", "Octopod")]
    T = 6.0 if ctx.quick else 15.0
    imgs, info_rows = [], []
    fonts = _fonts()
    for key, fn, title in items:
        cfg = RobotConfig.load(CONFIG_DIR / fn)
        sim = HexapodSim(cfg, "flat", seed=0)
        sim.stand_up()
        t0 = sim.last_tel
        rec = Recording(sim)
        lg = rec.run(T, lambda t, tel: WALK)
        rec.finalize()
        fwd, _ = walk_frame(t0, lg)
        rep = static_report(cfg)
        ctx.m(**{f"morph_{key}_walk_{int(T)}s_m": fwd[-1], f"morph_{key}_servos": cfg.num_legs * cfg.dof_per_leg,
                 f"morph_{key}_static_max_util_pct": rep["torque"]["max_pct_gait"],
                 f"morph_{key}_walk_current_a": float(np.mean(lg.servo_current_a[lg.t - lg.t[0] > 3]))})
        n_t = len(rec.t_arr)
        i = best_stride_tick(rec, sim.model, sim.info, list(range(max(1, n_t - 60), n_t)))
        r = mujoco.Renderer(sim.model, 960, 1280)
        rd = mujoco.MjData(sim.model)
        rd.qpos[:] = rec.q_arr[i]
        mujoco.mj_forward(sim.model, rd)
        p = rd.xpos[sim.info.torso_body_id].copy()
        ext = np.abs(rd.site_xpos[sim.info.foot_site_id][:, :2] - p[:2]).max()
        h = rec.tel[i].heading_world
        cam = free_cam(p + np.array([0, 0, -0.04]), h + 140, -22, 0.42 + 1.75 * ext)
        img = render_state(r, sim.model, rd, rec.q_arr[i], cam)
        r.close()
        Image.fromarray(tag_image(img, fonts)).save(ctx.out / f"render_morph_{key}.png")
        ctx.add_file(f"render_morph_{key}.png", f"{title} twin built from configs/{fn} (offscreen render)")
        imgs.append(img)
        info_rows.append((title, cfg, fwd[-1], rep, T))
    fig = new_fig(13.33, 5.6, "One configurator, many robots: 4-, 6- and 8-leg twins",
                  "Each model is generated from a JSON config, stands up and walks with the same firmware-derived controller")
    gs = fig.add_gridspec(1, 3)
    for k, (img, (title, cfg, dist, rep, T)) in enumerate(zip(imgs, info_rows)):
        ax = fig.add_subplot(gs[k])
        ax.imshow(img[90:-50, 100:-100])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(GOLD if "real" in title else "#C9CED3")
            sp.set_linewidth(3 if "real" in title else 1.2)
        ax.grid(False)
        ax.set_title(title, fontsize=17)
        ax.set_xlabel(f"{cfg.num_legs} legs × {cfg.dof_per_leg} DOF = {cfg.num_legs * cfg.dof_per_leg} servos, {cfg.gait.type} gait\n"
                      f"walks {dist:.2f} m in {T:.0f} s;  worst static torque {rep['torque']['max_pct_gait']:.0f} % stall",
                      fontsize=13, color=NAVY, labelpad=8)
    finish(fig, ctx, "render_morph_gallery.png", "Morphology gallery: quadruped, hexapod (real robot) and octopod twins")


# ==========================================================================
# 9. Hero renders (1920 x 1080)
# ==========================================================================
def trail_adder(lg_x, lg_y, states, upto, color_by_state=True, radius=0.006, step=3):
    def add(scene, rd):
        n = min(upto, len(lg_x) - 1)
        for i in range(0, n - step, step):
            col = STATE_COL.get(str(states[i]), GOLD) if color_by_state else GOLD
            rgba = hex2rgb(col)
            add_segment(scene, (lg_x[i], lg_y[i], 0.004), (lg_x[i + step], lg_y[i + step], 0.004), radius,
                        (rgba[0] / 255, rgba[1] / 255, rgba[2] / 255, 1.0), emission=0.3)
    return add


def sec_hero(ctx):
    from PIL import Image
    A = get_arena_run(ctx)
    sim, rec, lg = A["sim"], A["rec"], A["log"]
    m, info = sim.model, sim.info
    rd = mujoco.MjData(m)
    r = mujoco.Renderer(m, 1080, 1920)
    fonts = _fonts()
    evs = classify_events(lg.events)
    tel = rec.tel

    def tick_near(t, window=0.6, stride=True):
        i0 = rec.index_at(t - window / 2)
        i1 = rec.index_at(t + window / 2)
        ids = list(range(i0, max(i0 + 1, i1)))
        return best_stride_tick(rec, m, info, ids) if stride else rec.index_at(t)

    def choose_cam(i, look_off, az_rel, el, dist, tries=(0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 180)):
        rd.qpos[:] = rec.q_arr[i]
        mujoco.mj_forward(m, rd)
        p = rd.xpos[info.torso_body_id].copy()
        h = tel[i].heading_world
        look = p + np.array(look_off)
        for d in tries:
            az = h + az_rel + d
            cp = cam_pos(look, az, el, dist)
            if abs(cp[0]) < 1.97 and abs(cp[1]) < 1.97 and view_clear(m, rd, cp, robot_targets(rd, info)):
                return free_cam(look, az, el, dist)
        return free_cam(look, h + az_rel, -60, dist)

    shots = []
    t_a = lg.t[int(np.argmax(lg.mode == "AUTO"))]
    # 1: IR trigger close-up at the first trigger: the tick with the most detecting rays (red beams)
    e1 = evs[0][0] if evs else t_a + 10
    cand = list(range(rec.index_at(e1 - 0.25), rec.index_at(e1 + 0.1) + 1))
    n_det = [sum(1 for _, _, dd in rec.rays[i] if dd) for i in cand]
    best_n = max(n_det) if n_det else 0
    cand = [i for i, n in zip(cand, n_det) if n == best_n] or [rec.index_at(e1)]
    i1 = best_stride_tick(rec, m, info, cand)
    shots.append(("hero_1_ir_detection.png", i1, ((0, 0, -0.03), 75, -17, 0.95), "IR sensors detect an obstacle (beams turn red)"))
    # 2: chase view during a turn
    e_turn = [e for e in evs if e[1] in ("left", "right")]
    e2 = (e_turn[min(1, len(e_turn) - 1)][0] + 1.2) if e_turn else t_a + 20
    i2 = tick_near(e2)
    shots.append(("hero_2_turning.png", i2, ((0, 0, -0.02), 25, -30, 1.35), "Turning towards the new heading target"))
    # 3: low walking close-up in the most open spot of the run (largest clearance to obstacles and walls)
    shapes, _ = arena_shapes(m, info)

    def clearance(x, y):
        c = 2.0 - max(abs(x), abs(y))
        for kind, geo, _ in shapes:
            if kind == "circle":
                c = min(c, math.hypot(x - geo[0], y - geo[1]) - geo[2])
            else:
                c = min(c, float(np.min(np.hypot(geo[:, 0] - x, geo[:, 1] - y))))
        return c
    fwd_idx = np.nonzero((lg.auto_state == "FWD") & (lg.mode == "AUTO"))[0][::10]
    if len(fwd_idx):
        k3 = max(fwd_idx, key=lambda k: clearance(lg.x[k], lg.y[k]))
        i3t = lg.t[k3]
    else:
        i3t = t_a + 5
    i3 = tick_near(i3t)
    shots.append(("hero_3_walking_closeup.png", i3, ((0, 0, -0.03), 145, -14, 0.98), "Tripod gait close-up (servos, wiring, IR boards)"))
    for name, i, (lo, azr, el, dist), desc in shots:
        cam = choose_cam(i, lo, azr, el, dist)
        rays = rec.rays[i]
        img = render_state(r, m, rd, rec.q_arr[i], cam, extra=lambda sc, d, rays=rays: add_ir_rays(sc, rays))
        Image.fromarray(tag_image(img, fonts)).save(ctx.out / name)
        ctx.add_file(name, f"1920x1080 render: {desc} (t = {rec.t_arr[i]:.1f} s)")
    # 4: overview of the arena with the whole path drawn on the floor
    i4 = len(rec.t_arr) - 1
    ia = int(np.argmax(lg.mode == "AUTO"))
    xs, ys, sts = lg.x[ia:], lg.y[ia:], lg.auto_state[ia:]
    cam = free_cam(np.array([0.0, -0.05, 0.0]), 90.0, -54.0, 5.25)
    img = render_state(r, m, rd, rec.q_arr[i4], cam,
                       extra=lambda sc, d: (trail_adder(xs, ys, sts, len(xs), radius=0.014)(sc, d), add_ir_rays(sc, rec.rays[i4])))
    Image.fromarray(tag_image(img, fonts)).save(ctx.out / "hero_4_arena_overview.png")
    ctx.add_file("hero_4_arena_overview.png", "1920x1080 render: arena overview with the full autonomous path on the floor (blue forward, orange turn, red back-up)")
    r.close()
    ctx.m(hero_render_count=4)


# ==========================================================================
# Videos
# ==========================================================================
def open_writer(path, fps=30):
    import imageio.v2 as iio
    return iio.get_writer(str(path), format="FFMPEG", mode="I", fps=fps, codec="libx264", pixelformat="yuv420p",
                          quality=None, macro_block_size=16,
                          ffmpeg_params=["-preset", "medium", "-crf", "19", "-movflags", "+faststart", "-profile:v", "high"])


def verify_video(path, snap_png=None, at_frac=0.5):
    import imageio.v2 as iio
    rd = iio.get_reader(str(path), format="FFMPEG")
    meta = rd.get_meta_data()
    n = 0
    snap = None
    target = None
    try:
        nf_est = int(round(meta.get("duration", 0) * meta.get("fps", 30)))
        target = int(nf_est * at_frac)
    except Exception:
        target = 0
    for k, fr in enumerate(rd):
        if k == target:
            snap = fr
        n += 1
    rd.close()
    if snap_png is not None and snap is not None:
        from PIL import Image
        Image.fromarray(snap).save(snap_png)
    return dict(frames=n, fps=meta.get("fps"), size=meta.get("size"), duration=meta.get("duration"),
                codec=meta.get("codec"), shape=None if snap is None else snap.shape)


EVENT_TEXT = [
    ("ARM", "ARM switch: the 18 servos power up one by one (60 ms stagger)"),
    ("STAND_UP", "Standing up from the sit pose"),
    ("mode -> AUTO", "MODE switch → AUTONOMOUS: walk forward, heading hold"),
    ("IR right", "Right IR sees an obstacle → heading target +60° (turn left)"),
    ("IR left", "Left IR sees an obstacle → heading target −60° (turn right)"),
    ("IR both", "Both IR see an obstacle → back up for 1.5 s"),
    ("backup done", "Back-up done → heading target −90° (turn right)"),
    ("turn done", "Heading reached (|error| < 5° for 0.3 s) → walk forward"),
    ("turn TIMEOUT", "Turn timeout (8 s) → continue forward"),
]


def event_caption(msg):
    for key, txt in EVENT_TEXT:
        if msg.startswith(key):
            return txt
    return None


class MiniMap:
    def __init__(self, sim, size=270, pad=10):
        from PIL import Image, ImageDraw
        self.size, self.pad = size, pad
        self.half = 2.12
        self.sc = (size - 2 * pad) / (2 * self.half)
        self.base = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(self.base)
        d.rounded_rectangle((0, 0, size - 1, size - 1), radius=12, fill=hex2rgb(NAVY, 215), outline=hex2rgb(GOLD), width=2)
        d.rectangle(self._box(-2.0, -2.0, 2.0, 2.0), fill=(236, 239, 242, 255))
        shapes, walls = arena_shapes(sim.model, sim.info)
        for kind, geo, col in shapes:
            c = tuple(int(255 * v) for v in col) + (255,)
            if kind == "poly":
                d.polygon([self.px(x, y) for x, y in geo], fill=c, outline=hex2rgb(NAVY))
            else:
                x, y, rr = geo
                d.ellipse(self._box(x - rr, y - rr, x + rr, y + rr), fill=c, outline=hex2rgb(NAVY))
        for (x, y, w, h) in walls:
            d.rectangle(self._box(x, y, x + w, y + h), fill=hex2rgb(GOLD))
        self.trail = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        self.td = ImageDraw.Draw(self.trail)
        self.last = None

    def px(self, x, y):
        return (self.pad + (x + self.half) * self.sc, self.size - self.pad - (y + self.half) * self.sc)

    def _box(self, x0, y0, x1, y1):
        a, b = self.px(x0, y1), self.px(x1, y0)
        return (a[0], a[1], b[0], b[1])

    def add_path(self, x, y, state):
        p = self.px(x, y)
        if self.last is not None:
            self.td.line([self.last, p], fill=hex2rgb(STATE_COL.get(state, GOLD)), width=3)
        self.last = p

    def image(self, x, y, heading_deg, events_xy):
        from PIL import ImageDraw
        im = self.base.copy()
        im.alpha_composite(self.trail)
        d = ImageDraw.Draw(im)
        for (ex, ey, kind) in events_xy:
            cx, cy = self.px(ex, ey)
            d.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=(255, 255, 255, 255), outline=hex2rgb(IR_COL[kind]), width=2)
        cx, cy = self.px(x, y)
        h = math.radians(heading_deg)
        tri = []
        for a, rr in ((0, 13), (140, 9), (220, 9)):
            aa = h + math.radians(a)
            tri.append((cx + rr * math.cos(aa), cy - rr * math.sin(aa)))
        d.polygon(tri, fill=hex2rgb(GOLD), outline=(255, 255, 255, 255))
        return im


def hud_panel(draw, fonts, x, y, w, title, sub, rows, ir=None):
    h = 78 + 31 * len(rows) + (40 if ir is not None else 0)
    draw.rounded_rectangle((x, y, x + w, y + h), radius=12, fill=hex2rgb(NAVY, 212), outline=hex2rgb(GOLD), width=2)
    draw.text((x + 16, y + 10), title, font=fonts["title"], fill=hex2rgb(GOLD))
    draw.text((x + 16, y + 44), sub, font=fonts["sub"], fill=(205, 212, 220, 255))
    yy = y + 74
    for lab, val, col in rows:
        draw.text((x + 16, yy + 3), lab, font=fonts["lab"], fill=(170, 182, 194, 255))
        draw.text((x + 122, yy), val, font=fonts["val"], fill=col)
        yy += 31
    if ir is not None:
        draw.text((x + 16, yy + 9), "IR", font=fonts["lab"], fill=(170, 182, 194, 255))
        for k, (lab, on) in enumerate(ir):
            bx = x + 122 + k * 105
            col = (235, 60, 40, 255) if on else (40, 150, 80, 255)
            draw.ellipse((bx, yy + 8, bx + 22, yy + 30), fill=col, outline=(255, 255, 255, 255), width=2)
            draw.text((bx + 30, yy + 7), lab, font=fonts["lab"], fill=(255, 255, 255, 255))
    return h


def sec_video_auto(ctx):
    from PIL import Image, ImageDraw
    A = get_arena_run(ctx)
    sim, rec, lg = A["sim"], A["rec"], A["log"]
    m, info = sim.model, sim.info
    W, H, FPS = 1280, 720, 30
    t_first = rec.t_arr[0]
    t_auto = A["t_auto"]
    t_end = rec.t_arr[-1]
    # segment 1: lying -> power-up -> stand-up -> first steps in AUTO
    segs = [(t_first + 0.2, t_auto + (3.0 if ctx.quick else 4.5))]
    if not ctx.quick:
        trig = [t for t, msg in lg.events if msg.startswith(("IR ", "backup done"))]
        L = 22.0
        best, best_s = -1, None
        for s in np.arange(t_auto + 10.0, t_end - L, 0.5):
            cnt = sum(1 for tt in trig if s + 1.5 <= tt <= s + L - 4.0)
            if cnt > best:
                best, best_s = cnt, s
        if best_s is not None:
            segs.append((best_s, best_s + L))
    else:
        if t_end - t_auto > 25:
            segs.append((t_auto + 15.0, min(t_auto + 22.0, t_end)))
    fonts = _fonts()
    r = mujoco.Renderer(m, H, W)
    rd = mujoco.MjData(m)
    cam = ChaseCam()
    mm = MiniMap(sim)
    path = ctx.out / "twin_autonomous.mp4"
    wr = open_writer(path, FPS)
    tel_t = np.array([tt.t for tt in rec.tel])
    ev = [(t, msg) for t, msg in lg.events]
    ev_xy = []
    trail_i = 0
    nframes = 0
    poster = None
    poster_t = None
    trig_in_last = [t for t, msg in ev if msg.startswith("IR ") and segs[-1][0] <= t <= segs[-1][1]]
    if trig_in_last:
        poster_t = trig_in_last[0] + 0.6
    states = [str(tt.auto_state) for tt in rec.tel]
    modes = [str(tt.mode) for tt in rec.tel]
    for si, (ts, te) in enumerate(segs):
        nf = int(round((te - ts) * FPS))
        cam.az = None                                   # re-frame after a cut
        for k in range(nf):
            tf = ts + k / FPS
            q, i = rec.qpos_at(tf)
            # advance mini-map trail / event markers up to this tick
            while trail_i <= i:
                tt = rec.tel[trail_i]
                if modes[trail_i] == "AUTO":
                    mm.add_path(tt.x, tt.y, states[trail_i])
                trail_i += 1
            ev_xy = []
            for t_e, msg in ev:
                if t_e <= tf and msg.startswith("IR "):
                    j = int(np.argmin(np.abs(tel_t - t_e)))
                    kind = "both" if "both" in msg else ("left" if "left" in msg else "right")
                    ev_xy.append((rec.tel[j].x, rec.tel[j].y, kind))
            tl = rec.tel[i]
            rd.qpos[:] = q
            mujoco.mj_forward(m, rd)
            c = cam.update(m, rd, info, tl.heading_world, 1.0 / FPS)
            rays = rec.rays[i]
            yaw_to_world = tl.heading_world - tl.yaw_est

            def extra(sc, d, rays=rays, tl=tl):
                add_ir_rays(sc, rays)
                if tl.mode == "AUTO" and tl.state == "ACTIVE":
                    p = d.xpos[info.torso_body_id]
                    add_floor_arrow(sc, p, tl.heading_world, 0.20, 0.50, 0.008, (0.20, 0.62, 0.92, 1.0), head=0.075)
                    add_floor_arrow(sc, p, tl.target + yaw_to_world, 0.20, 0.60, 0.009,
                                    (0.85, 0.62, 0.15, 1.0), z=0.007, head=0.085)
            renderer_img = render_state(r, m, rd, q, c, extra=extra)
            im = Image.fromarray(renderer_img).convert("RGBA")
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            dr = ImageDraw.Draw(ov)
            beh = STATE_LABEL.get(str(tl.auto_state), str(tl.auto_state)) if tl.mode == "AUTO" else "—"
            bcol = hex2rgb(STATE_COL.get(str(tl.auto_state), GOLD)) if tl.mode == "AUTO" else (255, 255, 255, 255)
            if tl.mode == "AUTO" and str(tl.auto_state) == "FWD":
                bcol = (110, 190, 255, 255)
            rows = [("MODE", "AUTONOMOUS" if tl.mode == "AUTO" else "MANUAL", (255, 255, 255, 255)),
                    ("STATE", str(tl.state), (255, 255, 255, 255)),
                    ("BEHAVIOUR", beh, bcol),
                    ("YAW", f"{tl.yaw_est:+7.1f}°", (255, 255, 255, 255)),
                    ("TARGET", f"{tl.target:+7.1f}°", hex2rgb(GOLD)),
                    ("ERROR", f"{tl.target - tl.yaw_est:+7.1f}°" if tl.mode == "AUTO" else "    —", (255, 255, 255, 255)),
                    ("TIME", f"{tl.t - t_first:6.1f} s", (255, 255, 255, 255)),
                    ("PATH", f"{(tl.path_len):6.2f} m", (255, 255, 255, 255)),
                    ("AVOIDED", f"{tl.manoeuvres:4d}", (255, 255, 255, 255))]
            hud_panel(dr, fonts, 14, 14, 350, "HEXAPOD DIGITAL TWIN", "MuJoCo physics · firmware control loop",
                      rows, ir=[("L", bool(tl.irL)), ("R", bool(tl.irR))])
            mini = mm.image(tl.x, tl.y, tl.heading_world, ev_xy)
            mx0 = W - mini.size[0] - 14
            ov.alpha_composite(mini, (mx0, 14))
            cap_y = 14 + mini.size[1] + 4
            dr.rounded_rectangle((mx0, cap_y, W - 14, cap_y + 26), radius=6, fill=hex2rgb(NAVY, 200))
            xx = mx0 + 10
            for lab, col in (("top view:", (255, 255, 255, 255)), ("forward", (110, 190, 255, 255)),
                             ("turn", hex2rgb(ORANGE)), ("back-up", (255, 120, 60, 255))):
                dr.text((xx, cap_y + 3), lab, font=fonts["small"], fill=col)
                xx += dr.textlength(lab, font=fonts["small"]) + 9
            # legend for the arrows
            if tl.mode == "AUTO":
                lx, ly = W - 314, H - 92
                dr.rounded_rectangle((lx, ly, lx + 300, ly + 36), radius=8, fill=hex2rgb(NAVY, 200))
                dr.line((lx + 12, ly + 18, lx + 42, ly + 18), fill=(51, 158, 235, 255), width=5)
                dr.text((lx + 48, ly + 8), "heading", font=fonts["lab"], fill=(255, 255, 255, 255))
                dr.line((lx + 130, ly + 18, lx + 160, ly + 18), fill=(217, 158, 38, 255), width=5)
                dr.text((lx + 166, ly + 8), "target heading", font=fonts["lab"], fill=(255, 255, 255, 255))
            # event caption
            recent = [(t_e, msg) for t_e, msg in ev if tf - 3.2 <= t_e <= tf and event_caption(msg)]
            if recent:
                t_e, msg = recent[-1]
                a = min(1.0, (3.2 - (tf - t_e)) / 0.5)
                txt = event_caption(msg)
                tw = dr.textlength(txt, font=fonts["cap"])
                bx, by = 14, H - 66
                dr.rounded_rectangle((bx, by, bx + tw + 36, by + 50), radius=10, fill=hex2rgb(NAVY, int(225 * a)),
                                     outline=hex2rgb(GOLD, int(255 * a)), width=2)
                dr.text((bx + 18, by + 10), txt, font=fonts["cap"], fill=(255, 255, 255, int(255 * a)))
            if si > 0 and k < int(1.8 * FPS):
                txt = f"»  jump to t = {ts - t_first:.0f} s  (path so far shown on the map)"
                tw = dr.textlength(txt, font=fonts["mid"])
                cx = (364 + mx0) / 2
                dr.rounded_rectangle((cx - tw / 2 - 16, 18, cx + tw / 2 + 16, 66), radius=10, fill=hex2rgb(GOLD, 240))
                dr.text((cx - tw / 2, 28), txt, font=fonts["mid"], fill=hex2rgb(NAVY))
            draw_tag(dr, W, H, fonts)
            frame = np.array(Image.alpha_composite(im, ov).convert("RGB"))
            wr.append_data(frame)
            nframes += 1
            if poster is None and poster_t is not None and tf >= poster_t:
                poster = frame
    wr.close()
    r.close()
    if poster is None:
        poster = frame
    Image.fromarray(poster).save(ctx.out / "twin_autonomous_poster.png")
    ctx.add_file("twin_autonomous.mp4", "Video: autonomous obstacle avoidance in the arena (H.264 1280x720 30 fps, HUD + mini-map)")
    ctx.add_file("twin_autonomous_poster.png", "Poster frame of twin_autonomous.mp4")
    v = verify_video(path, ctx.out / "data" / "_check_twin_autonomous_frame.png")
    ctx.m(video_auto_frames=v["frames"], video_auto_duration_s=v["frames"] / FPS, video_auto_fps=v["fps"],
          video_auto_segments=len(segs))
    say(f"    twin_autonomous.mp4: {v}")
    ctx.cache["video_auto_segments"] = [(a - t_first, b - t_first) for a, b in segs]


def sec_video_pid(ctx):
    from PIL import Image, ImageDraw
    runs = get_pid_runs(ctx)
    W, H, FPS = 1280, 720, 30
    HW = W // 2
    TV = 5.0 if ctx.quick else 15.0
    sim0 = runs[True]["sim"]
    m = sim0.model
    info = sim0.info
    r = mujoco.Renderer(m, H, HW)
    rd = mujoco.MjData(m)
    fonts = _fonts()
    path = ctx.out / "twin_pid_on_off.mp4"
    wr = open_writer(path, FPS)
    prep = {}
    for on in (True, False):
        d = runs[on]
        t0 = d["t0"]
        h0 = t0.heading_world
        u = np.array([math.cos(math.radians(h0)), math.sin(math.radians(h0)), 0.0])
        prep[on] = dict(rec=d["rec"], t0=t0, u=u, p0=np.array([t0.x, t0.y, 0.0]), look=None, d=d)
    nf = int(round(TV * FPS))
    poster = None
    for k in range(nf + int(1.0 * FPS)):          # hold the last frame ~1 s
        kk = min(k, nf - 1)
        tf_rel = kk / FPS
        halves = []
        for on in (True, False):
            P = prep[on]
            rec, t0 = P["rec"], P["t0"]
            tf = t0.t + tf_rel
            q, i = rec.qpos_at(tf)
            tl = rec.tel[i]
            rd.qpos[:] = q
            mujoco.mj_forward(m, rd)
            p = rd.xpos[info.torso_body_id].copy()
            fwd = float(np.dot(p - P["p0"], P["u"]))
            look = P["p0"] + P["u"] * (fwd + 0.30)
            look[2] = 0.02
            if P["look"] is None:
                P["look"] = look
            else:
                P["look"] = P["look"] + (look - P["look"]) * (1 - math.exp(-(1 / FPS) / 0.25))
            cam = free_cam(P["look"], P["t0"].heading_world, -38.0, 1.75)
            lx, ly = P["d"]["log"].x, P["d"]["log"].y
            n_upto = int(np.searchsorted(P["d"]["log"].t, tf))
            col = BLUE if on else VERM

            def extra(sc, dd, P=P, lx=lx, ly=ly, n_upto=n_upto, col=col):
                p0, u = P["p0"], P["u"]
                for s in np.arange(-0.3, 2.4, 0.08):
                    a = p0 + u * s
                    b = p0 + u * (s + 0.045)
                    add_segment(sc, (a[0], a[1], 0.003), (b[0], b[1], 0.003), 0.005, (0.83, 0.65, 0.29, 1.0), 0.35)
                rgba = hex2rgb(col)
                pts = [(P["t0"].x, P["t0"].y)] + [(lx[j], ly[j]) for j in range(0, max(0, n_upto), 3)]
                for a, b in zip(pts[:-1], pts[1:]):
                    add_segment(sc, (a[0], a[1], 0.0045), (b[0], b[1], 0.0045), 0.0065,
                                (rgba[0] / 255, rgba[1] / 255, rgba[2] / 255, 1.0), 0.35)
            img = render_state(r, m, rd, q, cam, extra=extra)
            dyaw = tl.yaw_true - t0.yaw_true
            lat = float(np.dot(p[:2] - P["p0"][:2], np.array([-P["u"][1], P["u"][0]])))
            halves.append((img, dyaw, lat, fwd, on, tl))
        frame = np.concatenate([halves[0][0], halves[1][0]], axis=1)
        im = Image.fromarray(frame).convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        dr.rectangle((HW - 3, 0, HW + 2, H), fill=hex2rgb(NAVY))
        for (img, dyaw, lat, fwd, on, tl) in halves:
            x0 = 0 if on else HW
            col = hex2rgb(BLUE if on else VERM)
            bx, by = x0 + 14, 70
            dr.rounded_rectangle((bx, by, bx + 292, by + 172), radius=12, fill=hex2rgb(NAVY, 212), outline=col, width=3)
            dr.rounded_rectangle((bx + 12, by + 12, bx + 280, by + 50), radius=8, fill=col)
            dr.text((bx + 24, by + 15), f"HEADING PID  {'ON' if on else 'OFF'}", font=fonts["cap"], fill=(255, 255, 255, 255))
            rows = [("heading error", f"{dyaw:+6.1f}°"), ("lateral drift", f"{lat * 1000:+5.0f} mm"), ("distance", f"{fwd:5.2f} m")]
            yy = by + 62
            for lab, val in rows:
                dr.text((bx + 16, yy + 4), lab, font=fonts["lab"], fill=(175, 186, 198, 255))
                dr.text((bx + 152, yy), val, font=fonts["val"], fill=(255, 255, 255, 255))
                yy += 34
        title = "Heading-hold PID ON vs OFF  ·  same twin, same servo calibration errors  ·  full-speed straight walk"
        dr.rectangle((0, 0, W, 54), fill=hex2rgb(NAVY, 228))
        dr.line((0, 54, W, 54), fill=hex2rgb(GOLD), width=3)
        tw = dr.textlength(title, font=fonts["mid"])
        dr.text(((W - tw) / 2, 14), title, font=fonts["mid"], fill=(255, 255, 255, 255))
        tt = f"t = {tf_rel:4.1f} s"
        tw = dr.textlength(tt, font=fonts["val"])
        dr.rounded_rectangle((W / 2 - tw / 2 - 14, H - 56, W / 2 + tw / 2 + 14, H - 18), radius=8, fill=hex2rgb(NAVY, 225))
        dr.text((W / 2 - tw / 2, H - 50), tt, font=fonts["val"], fill=hex2rgb(GOLD))
        lx0, ly0 = 14, H - 56
        dr.rounded_rectangle((lx0, ly0, lx0 + 300, ly0 + 38), radius=8, fill=hex2rgb(NAVY, 200))
        dr.line((lx0 + 12, ly0 + 19, lx0 + 46, ly0 + 19), fill=hex2rgb(GOLD), width=5)
        dr.text((lx0 + 54, ly0 + 9), "intended straight line", font=fonts["lab"], fill=(255, 255, 255, 255))
        draw_tag(dr, W, H, fonts)
        out = np.array(Image.alpha_composite(im, ov).convert("RGB"))
        wr.append_data(out)
        if k == nf - 1:
            poster = out
    wr.close()
    r.close()
    Image.fromarray(poster).save(ctx.out / "twin_pid_on_off_poster.png")
    ctx.add_file("twin_pid_on_off.mp4", "Video: heading PID ON vs OFF split screen, 15 s straight walk (H.264 1280x720 30 fps)")
    ctx.add_file("twin_pid_on_off_poster.png", "Poster frame of twin_pid_on_off.mp4 (end of the walk)")
    v = verify_video(path, ctx.out / "data" / "_check_twin_pid_frame.png", at_frac=0.8)
    ctx.m(video_pid_frames=v["frames"], video_pid_duration_s=v["frames"] / FPS, video_pid_fps=v["fps"])
    say(f"    twin_pid_on_off.mp4: {v}")


# ==========================================================================
# thermal: buck converter overheating, MODEL ESTIMATE (hexapod_twin.thermal)
#   Runnable alone with --only thermal: it then MERGES its outputs into
#   metrics.json ("thermal" key), manifest.json and METRICS.md (marked block)
#   and leaves every other key, file and section untouched.
# ==========================================================================
TH_ENCS = ("enclosed", "vented", "fan")
NL = "\n"
TH_COL = {"enclosed": VERM, "vented": ORANGE, "fan": GREEN}
TH_SESSION_S = 20 * 60.0
TH_STAND_S = 60.0
TH_AMBIENT_C = 30.0
TH_VIN_V = 11.1
TH_R_BAND = (0.7, 1.3)
TH_MD_BEGIN = "<!-- thermal:begin (generated by scripts/generate_results.py, section 'thermal'; edits are overwritten) -->"
TH_MD_END = "<!-- thermal:end -->"
TH_FILES = {
    "fig_buck_thermal.png": "MODEL ESTIMATE: buck converter temperature over a 20-min walking session for closed shell / "
                            "vents / fan, with the +-30 % R_th band, the failure band and time-to-failure scenarios",
    "fig_buck_losses.png": "MODEL ESTIMATE: buck converter loss breakdown and efficiency vs servo-rail current "
                           "(non-synchronous buck, 11.1 V -> 6.0 V)",
    "data/buck_thermal_session.csv": "MODEL ESTIMATE: 20-min session current profile and buck temperatures (1 s samples)",
}


def _th_clean(v):
    """JSON-safe, 4-significant-digit values (inf/nan -> None)."""
    if isinstance(v, dict):
        return {k: _th_clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_th_clean(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, float):
        return float(f"{v:.4g}") if math.isfinite(v) else None
    return v


def _th_inputs(ctx):
    """Servo-rail current inputs: twin metrics + one stand-up and whole walking gait cycles of the 20 ms trace."""
    from hexapod_twin import thermal as TH
    cfg = ctx.cfg
    m = ctx.metrics
    dt = cfg.control_dt
    fallback = dict(stand_current_a=5.39, walk_current_mean_a=10.6, walk_current_peak_a=13.85,
                    standup_current_mean_3s_a=14.4, runtime_walk_min=19.2)
    used_fallback = [k for k in fallback if not isinstance(m.get(k), (int, float))]
    g = {k: float(m[k]) if k not in used_fallback else fallback[k] for k in fallback}
    t = I = None
    if "power" in ctx.cache:
        P = ctx.cache["power"]
        t, I = np.asarray(P["t"], float), np.asarray(P["log"].servo_current_a, float)
    else:
        path = ctx.data_dir / "power_sequence.csv"
        if path.exists():
            import csv
            with open(path, newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            if rows and "servo_current_a" in rows[0]:
                tt = np.array([float(r["t"]) for r in rows])
                t = tt - tt[0] + dt
                I = np.array([float(r["servo_current_a"]) for r in rows])
    period = cfg.gait.period_s
    if t is not None and t[-1] > 18.0:
        walk = I[(t >= 10.0) & (t < 10.0 + 6 * period - 1e-9)]          # 6 whole gait cycles of steady walking
        standup = I[t < 3.0]                                             # power-up + stand-up spike
        source = "20 ms servo-rail trace of the twin's power run (results/data/power_sequence.csv)"
    else:
        walk = TH.synthetic_walk_trace(g["walk_current_mean_a"], g["walk_current_peak_a"], period, dt)
        standup = np.full(int(round(3.0 / dt)), g["standup_current_mean_3s_a"])
        source = "synthetic gait-cycle ripple with the twin's mean and peak current (power trace not found)"
    return dict(dt=dt, stand_a=g["stand_current_a"], walk_cycle=walk, standup=standup, source=source,
                walk_mean_metric=g["walk_current_mean_a"], walk_peak_metric=g["walk_current_peak_a"],
                standup_mean=float(np.mean(standup)), runtime_walk_min=g["runtime_walk_min"],
                used_fallback=used_fallback, cc_limit_a=cfg.power.buck_limit_a, v_out=cfg.servo.supply_v,
                i_stall=cfg.servo.stall_current_a, i_idle=cfg.servo.idle_current_a)


def _th_compute(ctx, inp):
    from hexapod_twin import thermal as TH
    vout, cc = inp["v_out"], inp["cc_limit_a"]
    lp = dict(cc_limit_a=cc)
    t, i = TH.walking_session_profile(TH_SESSION_S, inp["stand_a"], inp["walk_cycle"], inp["standup"],
                                      TH_STAND_S, inp["dt"])
    i_full = np.append(i, i[-1])
    runs = {}
    for enc in TH_ENCS:
        runs[enc] = {1.0: TH.simulate_profile(enc, t, i_full, vout, TH_VIN_V, TH_AMBIENT_C, latch=True, cc_limit_a=cc)}
        for s in TH_R_BAND:
            runs[enc][s] = TH.simulate_profile(enc, t, i_full, vout, TH_VIN_V, TH_AMBIENT_C, latch=False,
                                               r_scale=s, cc_limit_a=cc)
    amb_runs = {a: TH.simulate_profile("enclosed", t, i_full, vout, TH_VIN_V, a, latch=False, cc_limit_a=cc)
                for a in (25.0, 35.0)}

    wc = np.asarray(inp["walk_cycle"], float)
    bw = TH.buck_losses(wc, TH_VIN_V, np.full(len(wc), vout), lp)
    p_walk = float(np.mean(bw["p_loss"]))
    pout_walk = float(np.mean(bw["p_out"]))
    eff_walk = pout_walk / (pout_walk + p_walk)

    def heat(enc_model, load, add=0.0):
        """(P_buck, P_other) averaged over the load ('walk' = gait-cycle trace, or a constant current)."""
        cur = wc + add if isinstance(load, str) else np.array([float(load)])
        b = TH.buck_losses(cur, TH_VIN_V, np.full(len(cur), vout), enc_model.loss_params)
        p_b = float(np.mean(b["p_loss"]))
        p_o = enc_model.src["p_logic_w"] + enc_model.src["servo_heat_frac"] * float(np.mean(b["p_out"]))
        return p_b, p_o

    def ttf_min(enc, load, amb=TH_AMBIENT_C, r=1.0, add=0.0, cc_lim=cc):
        bt = TH.BuckThermal(enc, amb, r_scale=r, cc_limit_a=cc_lim)
        p_b, p_o = heat(bt, load, add)
        s = bt.time_to_temp_power_s(bt.t_fail_c, p_b, p_o)
        return (s / 60.0 if math.isfinite(s) else math.inf), bt.steady_state_from_power(p_b, p_o)[0]

    k5, k10 = int(round(300 / inp["dt"])), int(round(600 / inp["dt"]))
    per = {}
    for enc in TH_ENCS:
        r = runs[enc][1.0]
        bt = TH.BuckThermal(enc, TH_AMBIENT_C, cc_limit_a=cc)
        T = r["temp"]
        pb_w, po_w = heat(bt, "walk")
        ss_walk = bt.steady_state_from_power(pb_w, po_w)
        band_ss = [TH.BuckThermal(enc, TH_AMBIENT_C, r_scale=s, cc_limit_a=cc).steady_state_from_power(pb_w, po_w)[0]
                   for s in TH_R_BAND]
        ttf_c, _ = ttf_min(enc, "walk")
        ttf_band = [ttf_min(enc, "walk", r=s)[0] for s in TH_R_BAND]
        ttf_cc, ss_cc = ttf_min(enc, cc)
        k_last = len(T) - 1
        k_1m = k_last - int(round(60 / inp["dt"]))
        fast, slow = bt.time_constants_s
        sp = bt.spec
        per[enc] = dict(
            label=sp["label"], r_th_k_per_w=sp["r_th_k_per_w"], c_th_j_per_k=sp["c_th_j_per_k"], f_room=sp["f_room"],
            r_shell_k_per_w=sp["r_shell_k_per_w"], c_shell_j_per_k=sp["c_shell_j_per_k"], r_eff_k_per_w=bt.r_eff_k_per_w,
            tau_fast_min=fast / 60, tau_slow_min=slow / 60,
            temp_5min_c=T[k5], temp_10min_c=T[k10], temp_20min_c=T[-1],
            temp_20min_band_c=[runs[enc][s]["temp"][-1] for s in TH_R_BAND],
            rise_rate_end_c_per_min=T[-1] - T[k_1m], status_20min=TH.status_for(T[-1], bt.t_fail_c, r["failed_at_s"] is not None),
            failed_in_session_min=(r["failed_at_s"] / 60 if r["failed_at_s"] is not None else None),
            shell_20min_c=r["shell"][-1], steady_walk_c=ss_walk[0], steady_walk_band_c=band_ss, steady_shell_walk_c=ss_walk[1],
            steady_stand_c=bt.steady_state_c(inp["stand_a"], vout, TH_VIN_V)[0], steady_cc_limit_c=ss_cc,
            time_to_fail_walk_min=ttf_c, time_to_fail_walk_band_min=ttf_band, time_to_fail_cc_limit_min=ttf_cc,
        )

    stall_add = inp["i_stall"] - inp["i_idle"]
    scen_defs = [
        ("Walking (10.6 A avg), 30 °C", "enclosed", "walk", {}),
        ("Walking, hot day 35 °C", "enclosed", "walk", dict(amb=35.0)),
        ("Walking, R_th +30 %", "enclosed", "walk", dict(r=1.3)),
        (f"Walking + 1 stalled servo (+{stall_add:.1f} A)", "enclosed", "walk", dict(add=stall_add)),
        (f"Pushing / legs fighting at the {cc:.0f} A CC limit", "enclosed", cc, {}),
        ("Jam at 20 A with the CC knob at max", "enclosed", 20.0, dict(cc_lim=25.0)),
        (f"Standing still ({inp['stand_a']:.1f} A)", "enclosed", inp["stand_a"], {}),
        (f"Vents: pushing at {cc:.0f} A", "vented", cc, {}),
        (f"Fan: pushing at {cc:.0f} A", "fan", cc, {}),
    ]
    scen = []
    for lab, enc, load, kw in scen_defs:
        tt_, ss_ = ttf_min(enc, load, **kw)
        cur = (float(np.mean(wc)) + kw.get("add", 0.0)) if isinstance(load, str) else float(load)
        scen.append(dict(label=lab, enclosure=enc, current_a=cur, ambient_c=kw.get("amb", TH_AMBIENT_C),
                         r_scale=kw.get("r", 1.0), cc_limit_a=kw.get("cc_lim", cc), time_to_fail_min=tt_, steady_c=ss_))

    # one stand-up spike vs standing: hot-spot temperature difference right after it
    bt_a = TH.BuckThermal("enclosed", TH_AMBIENT_C, cc_limit_a=cc)
    bt_b = TH.BuckThermal("enclosed", TH_AMBIENT_C, cc_limit_a=cc)
    for x in inp["standup"]:
        bt_a.step(x, vout, inp["dt"], TH_VIN_V)
        bt_b.step(inp["stand_a"], vout, inp["dt"], TH_VIN_V)
    spike_dc = bt_a.temp_c - bt_b.temp_c

    sens = {}
    for a in (25.0, 30.0, 35.0):
        T = (runs["enclosed"][1.0] if a == TH_AMBIENT_C else amb_runs[a])["temp"]
        tf, ss = ttf_min("enclosed", "walk", amb=a)
        sens[f"{a:.0f}"] = dict(temp_20min_c=T[-1], steady_walk_c=ss, time_to_fail_walk_min=tf,
                                status_20min=TH.status_for(T[-1]))

    b = {k: TH.buck_losses(v, TH_VIN_V, vout, lp) for k, v in
         dict(stand=inp["stand_a"], walk_peak=float(np.max(wc)), cc=cc, i10=10.0).items()}
    model = TH.BuckThermal("enclosed")
    th = dict(
        note=TH.MODEL_LABEL + ". Every value is an estimate; see METRICS.md section 10 for the assumptions.",
        ambient_c=TH_AMBIENT_C, v_in_v=TH_VIN_V, v_out_v=vout, cc_limit_a=cc,
        t_fail_c=TH.T_FAIL_C, t_fail_band_c=list(TH.T_FAIL_BAND_C), failure_basis=TH.FAILURE_BASIS,
        session_min=TH_SESSION_S / 60, session_profile=(f"stand-up spike (mean {inp['standup_mean']:.1f} A over 3 s), "
                                                        f"stand until 1 min ({inp['stand_a']:.1f} A), then continuous "
                                                        f"walking ({float(np.mean(wc)):.1f} A avg, {float(np.max(wc)):.1f} A peak)"),
        load_source=inp["source"], load_fallback_keys=inp["used_fallback"],
        load_stand_a=inp["stand_a"], load_walk_mean_a=float(np.mean(wc)), load_walk_peak_a=float(np.max(wc)),
        load_walk_rms_a=float(np.sqrt(np.mean(wc ** 2))), load_standup_mean_3s_a=inp["standup_mean"],
        p_loss_stand_w=b["stand"]["p_loss"], p_loss_walk_w=p_walk, p_loss_walk_peak_w=b["walk_peak"]["p_loss"],
        p_loss_cc_limit_w=b["cc"]["p_loss"], p_loss_10a_w=b["i10"]["p_loss"],
        eff_stand_pct=100 * b["stand"]["efficiency"], eff_walk_pct=100 * eff_walk,
        eff_walk_peak_pct=100 * b["walk_peak"]["efficiency"], eff_cc_limit_pct=100 * b["cc"]["efficiency"],
        p_other_walk_w=model.src["p_logic_w"] + model.src["servo_heat_frac"] * pout_walk,
        p_logic_w=model.src["p_logic_w"], servo_heat_frac=model.src["servo_heat_frac"],
        standup_spike_delta_c=spike_dc, battery_pack_walk_min=inp["runtime_walk_min"],
        enclosures=per, sensitivity_ambient=sens, scenarios=scen,
    )
    return th, dict(t=t, i=i, runs=runs, amb_runs=amb_runs, wc=wc)


def _th_fig_session(ctx, th, R):
    from hexapod_twin import thermal as TH
    t_min = R["t"] / 60.0
    tf = th["t_fail_c"]
    T_end = TH_SESSION_S / 60
    fig = new_fig(13.33, 7.0, "Why the buck converter overheated: temperature over a walking session",
                  f"MODEL ESTIMATE · SZBK buck {TH_VIN_V:.1f} V → {th['v_out_v']:.1f} V · load = the twin's servo-rail "
                  f"current · room {TH_AMBIENT_C:.0f} °C · shaded = thermal resistances ±30 %")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.2], width_ratios=[1.5, 1])
    ax = fig.add_subplot(gs[0, 0])
    axi = fig.add_subplot(gs[1, 0], sharex=ax)
    axb = fig.add_subplot(gs[:, 1])

    # failure band + status lines
    ax.axhspan(TH.T_FAIL_BAND_C[0], TH.T_FAIL_BAND_C[1], color=VERM, alpha=0.13, lw=0, zorder=0)
    ax.axhline(tf, color=VERM, lw=1.6, ls="--", zorder=1)
    ax.text(0.25, TH.T_FAIL_BAND_C[1] - 1.2, f"FAILURE BAND {TH.T_FAIL_BAND_C[0]:.0f}–{TH.T_FAIL_BAND_C[1]:.0f} °C",
            color=VERM, fontsize=12.5, va="top", fontweight="bold")
    ax.text(0.25, tf - 1.3, "capacitors, diode, MOSFET beyond ratings · no thermal shutdown",
            color=VERM, fontsize=11, va="top")
    for lv, nm, xl in ((70, "WARM", 0.25), (90, "HOT", 14.3)):
        ax.axhline(lv, color="#9AA4AE", lw=0.9, ls=":", zorder=1)
        ax.text(xl, lv + 0.8, f"{nm} {lv} °C", color="#6B7580", fontsize=10.5, va="bottom")
    ax.axhline(TH_AMBIENT_C, color="#9AA4AE", lw=0.9, zorder=1)
    ax.text(3.0, TH_AMBIENT_C - 0.8, f"room {TH_AMBIENT_C:.0f} °C", color="#6B7580", fontsize=10.5,
            ha="left", va="top")

    E = th["enclosures"]
    names = {"enclosed": "closed shell (as built)", "vented": "vents, buck at a vent", "fan": "30 mm fan + vents"}
    for enc in TH_ENCS:
        r = R["runs"][enc]
        c = TH_COL[enc]
        ax.fill_between(t_min, r[TH_R_BAND[0]]["temp"], r[TH_R_BAND[1]]["temp"], color=c, alpha=0.17, lw=0, zorder=2)
        ax.plot(t_min, r[1.0]["temp"], color=c, lw=3.0, zorder=4)
    # direct labels at the right end
    ee = E["fan"]
    lo_f = R["runs"]["fan"][TH_R_BAND[0]]["temp"][-1]
    ax.text(T_end - 0.2, lo_f - 1.5, f"{names['fan']}" + NL + f"settles ≈{ee['steady_walk_c']:.0f} °C",
            color=TH_COL["fan"], fontsize=12, ha="right", va="top", fontweight="bold", linespacing=1.1)
    ee = E["vented"]
    lo_v = R["runs"]["vented"][TH_R_BAND[0]]["temp"][-1]
    ax.text(T_end - 0.2, lo_v - 1.5, f"{names['vented']}" + NL + f"settles ≈{ee['steady_walk_c']:.0f} °C",
            color=TH_COL["vented"], fontsize=12, ha="right", va="top", fontweight="bold", linespacing=1.1,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75), zorder=5)
    e = E["enclosed"]
    if e["failed_in_session_min"] is not None:
        txt = f"{names['enclosed']}: FAILS after {e['failed_in_session_min']:.0f} min"
    else:
        txt = (f"{names['enclosed']}: {e['temp_20min_c']:.0f} °C after 20 min ({e['status_20min']})," + NL +
               f"still rising {e['rise_rate_end_c_per_min']:.1f} °C/min → settles ≈{e['steady_walk_c']:.0f} °C," + NL +
               f"inside the failure band: 120 °C after ≈{e['time_to_fail_walk_min']:.0f} min of walking")
    ax.annotate(txt, (T_end, e["temp_20min_c"]), xytext=(0.3, 107.5), fontsize=12, color=VERM, ha="left", va="top",
                fontweight="bold", linespacing=1.15,
                arrowprops=dict(arrowstyle="-|>", color=VERM, lw=1.5, connectionstyle="arc3,rad=-0.12",
                                shrinkA=4, shrinkB=2))
    ax.set_xlim(0, T_end)
    ax.set_ylim(20, 135)
    ax.set_ylabel("buck hot-spot temperature [°C]")
    ax.tick_params(labelbottom=False)

    # current strip (10 s min/max envelope + mean)
    i = R["i"]
    dt = R["t"][1] - R["t"][0]
    w = int(round(10.0 / dt))
    nb = len(i) // w
    ib = i[: nb * w].reshape(nb, w)
    tb = (np.arange(nb) + 0.5) * w * dt / 60.0
    axi.fill_between(tb, ib.min(1), ib.max(1), color=SKY, alpha=0.45, lw=0, step="mid")
    axi.plot(tb, ib.mean(1), color=NAVY, lw=2.0, drawstyle="steps-mid")
    axi.set_ylim(0, 16)
    axi.set_yticks([0, 5, 10, 15])
    axi.set_ylabel("rail [A]", fontsize=13)
    axi.set_xlabel("time [min]")
    axi.text(10.5, 2.8, f"servo rail: stand {th['load_stand_a']:.1f} A, then walk {th['load_walk_mean_a']:.1f} A avg "
             f"(ripple to {th['load_walk_peak_a']:.1f} A)", fontsize=11, color=NAVY, ha="center", va="center")

    # scenario bars: time to reach 120 °C
    sc = th["scenarios"]
    xmax = 80.0
    n = len(sc)
    for j, s in enumerate(sc):
        y = n - 1 - j
        c = TH_COL[s["enclosure"]]
        v = s["time_to_fail_min"]
        axb.text(0.3, y + 0.2, s["label"], fontsize=11.5, color=NAVY if s["enclosure"] == "enclosed" else c,
                 va="bottom", ha="left", zorder=4,
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
        if v is not None and math.isfinite(v):
            axb.barh(y, min(v, xmax), color=c, height=0.36, zorder=3, align="center")
            axb.text(min(v, xmax) + 1.0, y, f"{v:.0f} min", va="center", fontsize=12, color=NAVY, fontweight="bold")
        else:
            axb.barh(y, xmax, color="none", edgecolor=c, hatch="///", lw=1.0, height=0.36, zorder=3)
            axb.text(1.5, y, f"never · settles {s['steady_c']:.0f} °C", va="center", fontsize=11.5, color=c,
                     fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"), zorder=4)
    axb.set_yticks([])
    axb.spines["left"].set_visible(False)
    axb.set_xlim(0, xmax)
    axb.set_ylim(-0.5, n - 0.1)
    axb.set_xlabel("minutes to reach 120 °C, from cold")
    axb.set_title("What tips it over (continuous load)", fontsize=15, loc="left")
    axb.grid(axis="y", visible=False)
    pk = th["battery_pack_walk_min"]
    axb.axvline(pk, color="#B8C0C8", lw=1.2, ls="--", zorder=1)
    axb.text(pk + 0.8, n - 0.15, f"1 battery pack ≈ {pk:.0f} min of walking", fontsize=10.5, color=GREY, va="top",
             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
    return finish(fig, ctx, "fig_buck_thermal.png", TH_FILES["fig_buck_thermal.png"])


def _th_fig_losses(ctx, th):
    from hexapod_twin import thermal as TH
    cc = th["cc_limit_a"]
    vout = th["v_out_v"]
    i = np.linspace(0.0, cc, 301)[1:]
    b = TH.buck_losses(i, TH_VIN_V, np.full(len(i), vout), dict(cc_limit_a=cc))
    b126 = TH.buck_losses(i, 12.6, np.full(len(i), vout), dict(cc_limit_a=cc))
    fig = new_fig(13.33, 6.4, "Where the buck converter's heat comes from",
                  f"MODEL ESTIMATE · non-synchronous buck {TH_VIN_V:.1f} V → {vout:.1f} V, 100 kHz · the freewheel "
                  "Schottky diode conducts ~45 % of the time at 6 V out")
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 0.42])
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    parts = [("p_diode", "Schottky diode conduction  V_f·I·(1−D)", VERM), ("p_copper", "inductor DCR + shunt + PCB  I²R", ORANGE),
             ("p_sw", "MOSFET switching + gate drive", PURPLE), ("p_fet", "MOSFET conduction  I²·R_ds·D", BLUE),
             ("p_fixed", "core + controller (fixed)", GREY)]
    ax.stackplot(i, *[b[k] for k, _, _ in parts], labels=[lab for _, lab, _ in parts],
                 colors=[c for _, _, c in parts], alpha=0.85, lw=0)
    ax.plot(i, b126["p_loss"], color=NAVY, lw=1.8, ls="--", label="total at 12.6 V (full pack)")
    ax.set_xlim(0, cc)
    ax.set_ylim(0, float(np.max(b126["p_loss"])) * 1.5)
    ax.set_ylabel("heat in the buck [W]")
    ax.tick_params(labelbottom=False)
    ax2.plot(i, 100 * b["efficiency"], color=NAVY, lw=2.8)
    ax2.set_ylim(80, 96)
    ax2.set_yticks([80, 85, 90, 95])
    ax2.set_ylabel("efficiency η [%]", fontsize=14)
    ax2.set_xlabel("servo-rail current [A]")
    marks = [(th["load_stand_a"], "standing", 0.97, "left"), (th["load_walk_mean_a"], "walking avg", 0.97, "right"),
             (th["load_walk_peak_a"], "walk peak", 0.97, "right"), (cc, "CC limit", 0.80, "right")]
    ymax = ax.get_ylim()[1]
    for x, lab, yf, ha in marks:
        bb = TH.buck_losses(x, TH_VIN_V, vout, dict(cc_limit_a=cc))
        p = bb["p_loss"]
        for a_ in (ax, ax2):
            a_.axvline(x, color=NAVY, lw=1.0, ls=":", zorder=1)
        ax.plot([x], [p], "o", ms=8, mfc="white", mec=NAVY, mew=2, zorder=5)
        ax2.plot([x], [100 * bb["efficiency"]], "o", ms=7, mfc="white", mec=NAVY, mew=2, zorder=5)
        ax.text(x + (0.12 if ha == "left" else -0.12), ymax * yf, f"{lab}\n{x:.1f} A → {p:.1f} W, η {100 * bb['efficiency']:.0f} %",
                ha=ha, va="top", fontsize=11.5, color=NAVY,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    h1, l1 = ax.get_legend_handles_labels()
    ax.legend(h1[::-1], l1[::-1], loc="upper left", fontsize=11.5)
    return finish(fig, ctx, "fig_buck_losses.png", TH_FILES["fig_buck_losses.png"])


def _th_write_csv(ctx, R):
    t = R["t"]
    step = int(round(1.0 / (t[1] - t[0])))
    k = np.arange(0, len(t), step)
    i_full = np.append(R["i"], R["i"][-1])
    cols = [("t_s", t[k]), ("i_rail_a", i_full[k])]
    for enc in TH_ENCS:
        r = R["runs"][enc]
        cols += [(f"T_{enc}_c", r[1.0]["temp"][k]), (f"T_{enc}_lo_c", r[TH_R_BAND[0]]["temp"][k]),
                 (f"T_{enc}_hi_c", r[TH_R_BAND[1]]["temp"][k]), (f"shell_{enc}_c", r[1.0]["shell"][k])]
    hdr = "# MODEL ESTIMATE (hexapod_twin.thermal), not a measurement. lo/hi = thermal resistances x0.7 / x1.3\n"
    lines = [",".join(c for c, _ in cols)]
    for j in range(len(k)):
        lines.append(",".join(f"{v[j]:.3f}" for _, v in cols))
    (ctx.data_dir / "buck_thermal_session.csv").write_text(hdr + "\n".join(lines) + "\n", encoding="utf-8")
    ctx.add_file("data/buck_thermal_session.csv", TH_FILES["data/buck_thermal_session.csv"])


def sec_thermal(ctx):
    t0 = time.perf_counter()
    inp = _th_inputs(ctx)
    th, R = _th_compute(ctx, inp)
    _th_fig_session(ctx, th, R)
    _th_fig_losses(ctx, th)
    _th_write_csv(ctx, R)
    th["generated_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    th["runtime_s"] = time.perf_counter() - t0
    ctx.metrics["thermal"] = _th_clean(th)
    e = th["enclosures"]
    say(f"    buck loss walking {th['p_loss_walk_w']:.2f} W (eta {th['eff_walk_pct']:.1f} %); after 20 min: "
        + ", ".join(f"{k} {e[k]['temp_20min_c']:.0f} °C (settles {e[k]['steady_walk_c']:.0f})" for k in TH_ENCS)
        + f"; closed shell reaches 120 °C after {e['enclosed']['time_to_fail_walk_min']:.0f} min of walking")


def _th_fmt(v, nd=1, unit=""):
    if v is None:
        return "never"
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return "–".join(_th_fmt(x, nd) for x in v) + unit
    return f"{v:.{nd}f}{unit}"


def thermal_md_lines(th) -> list:
    """The METRICS.md block for metrics.json["thermal"] (between TH_MD_BEGIN / TH_MD_END)."""
    from hexapod_twin import thermal as TH
    E = th["enclosures"]
    L = [TH_MD_BEGIN, "## 10. Buck converter overheating: thermal model (MODEL ESTIMATE)", "",
         "> **Model estimate, not a measurement.** `metrics.json[\"thermal\"]` comes from `hexapod_twin/thermal.py`, "
         "a lumped 2-node RC model of the SZBK 20 A buck converter, using typical published values for this class of "
         "module and hand estimates from the robot's geometry. The servo-rail load is the twin's simulated current. "
         "Treat the absolute temperatures as ±15-20 °C. The *comparison* between the enclosures is the robust result. "
         f"Generated {th.get('generated_at', '?')}; figures `fig_buck_thermal.png` and `fig_buck_losses.png`.", "",
         f"Session profile: {th['session_profile']}. Load source: {th['load_source']}.", "",
         "### Key numbers", "", "| key | value | unit | meaning |", "|---|---|---|---|"]
    rows = [
        ("ambient_c", th["ambient_c"], "°C", "room temperature (lab in Bengaluru); 25-35 °C sensitivity below"),
        ("v_in_v / v_out_v", f"{th['v_in_v']} / {th['v_out_v']}", "V", "battery side (3S nominal) / servo-rail set-point"),
        ("cc_limit_a", th["cc_limit_a"], "A", "buck constant-current limit (as in config.power.buck_limit_a)"),
        ("load_stand_a", th["load_stand_a"], "A", "servo-rail current while standing (twin)"),
        ("load_walk_mean_a", th["load_walk_mean_a"], "A", "mean servo-rail current while walking (6 whole gait cycles of the twin's trace)"),
        ("load_walk_peak_a", th["load_walk_peak_a"], "A", "peak 20 ms servo-rail current while walking"),
        ("load_walk_rms_a", th["load_walk_rms_a"], "A", "RMS walking current (the I² losses follow this, not the mean)"),
        ("p_loss_10a_w", th["p_loss_10a_w"], "W", "buck loss at 10 A, 11.1 V → 6.0 V (sanity check: several W, not tens)"),
        ("p_loss_stand_w", th["p_loss_stand_w"], "W", "buck loss while standing"),
        ("p_loss_walk_w", th["p_loss_walk_w"], "W", "buck loss averaged over the walking ripple"),
        ("p_loss_walk_peak_w", th["p_loss_walk_peak_w"], "W", "buck loss at the walking peak current"),
        ("p_loss_cc_limit_w", th["p_loss_cc_limit_w"], "W", "buck loss at the 15 A CC limit"),
        ("eff_stand_pct / eff_walk_pct / eff_cc_limit_pct",
         f"{th['eff_stand_pct']:.1f} / {th['eff_walk_pct']:.1f} / {th['eff_cc_limit_pct']:.1f}", "%", "efficiency η"),
        ("p_other_walk_w", th["p_other_walk_w"], "W", "other heat inside the shell while walking (logic + share of coxa-servo heat)"),
        ("t_fail_c", th["t_fail_c"], "°C", f"failure threshold (band {th['t_fail_band_c'][0]:.0f}-{th['t_fail_band_c'][1]:.0f} °C), see basis below"),
        ("standup_spike_delta_c", th["standup_spike_delta_c"], "K", "extra hot-spot heating from one stand-up spike vs standing (too short to matter)"),
        ("battery_pack_walk_min", th["battery_pack_walk_min"], "min", "one 2200 mAh pack lasts this long when walking (twin): longer runs need pack swaps or a bench supply"),
    ]
    for k, v, u, d in rows:
        vs = format(v, ".4g") if isinstance(v, float) else v
        L.append(f"| `thermal.{k}` | {vs} | {u} | {d} |")
    L += ["", "### Per enclosure (`thermal.enclosures.<enclosure>.<key>`)", "",
          "| key | closed shell (as built) | vents, buck at a vent | 30 mm fan + vents | unit | meaning |",
          "|---|---|---|---|---|---|"]
    prow = [("r_th_k_per_w", 1, "K/W", "hot-spot → its local air (R1)"),
            ("f_room", 2, "-", "share of the heatsink's air that is room air (0 = only shell air)"),
            ("r_shell_k_per_w", 2, "K/W", "shell air → room (R2: walls, vents, fan)"),
            ("c_th_j_per_k", 0, "J/K", "hot-spot heat capacity (C1)"),
            ("c_shell_j_per_k", 0, "J/K", "shell-interior heat capacity (C2)"),
            ("r_eff_k_per_w", 2, "K/W", "effective hot-spot rise per W of buck loss alone, at steady state"),
            ("tau_fast_min", 1, "min", "fast time constant (heatsink)"),
            ("tau_slow_min", 1, "min", "slow time constant (shell soak)"),
            ("temp_5min_c", 0, "°C", "hot-spot temperature 5 min into the session"),
            ("temp_10min_c", 0, "°C", "… after 10 min"),
            ("temp_20min_c", 0, "°C", "… after 20 min (end of the session)"),
            ("temp_20min_band_c", 0, "°C", "after 20 min with all thermal resistances ×0.7 – ×1.3"),
            ("status_20min", None, "-", "OK / WARM >70 / HOT >90 / CRITICAL >110 / FAILED ≥120 °C"),
            ("rise_rate_end_c_per_min", 2, "°C/min", "still rising at the end of the session by"),
            ("shell_20min_c", 0, "°C", "shell-air temperature after 20 min (PLA softens from ~55-60 °C)"),
            ("steady_walk_c", 0, "°C", "equilibrium with continuous walking"),
            ("steady_walk_band_c", 0, "°C", "equilibrium with continuous walking, R ×0.7 – ×1.3"),
            ("steady_shell_walk_c", 0, "°C", "shell-air equilibrium with continuous walking"),
            ("steady_stand_c", 0, "°C", "equilibrium while standing still"),
            ("steady_cc_limit_c", 0, "°C", "equilibrium at the 15 A CC limit"),
            ("time_to_fail_walk_min", 0, "min", "continuous walking from cold until 120 °C (never = stays below)"),
            ("time_to_fail_walk_band_min", 0, "min", "same with R ×0.7 – ×1.3"),
            ("time_to_fail_cc_limit_min", 0, "min", "continuous 15 A (pushing / legs fighting) from cold until 120 °C")]
    for k, nd, u, d in prow:
        vals = []
        for enc in TH_ENCS:
            v = E[enc].get(k)
            vals.append(str(v) if nd is None else _th_fmt(v, nd))
        L.append(f"| `{k}` | " + " | ".join(vals) + f" | {u} | {d} |")
    L += ["", f"### Ambient sensitivity (closed shell, same session)", "",
          "| ambient | after 20 min | status | equilibrium walking | time to 120 °C walking |", "|---|---|---|---|---|"]
    for a, s in th["sensitivity_ambient"].items():
        L.append(f"| {a} °C | {_th_fmt(s['temp_20min_c'], 0)} °C | {s['status_20min']} | {_th_fmt(s['steady_walk_c'], 0)} °C | "
                 f"{_th_fmt(s['time_to_fail_walk_min'], 0)}{'' if s['time_to_fail_walk_min'] is None else ' min'} |")
    L += ["", "### What tips it over (`thermal.scenarios`, continuous load from a cold start)", "",
          "| scenario | enclosure | rail current | time to 120 °C | equilibrium |", "|---|---|---|---|---|"]
    for s in th["scenarios"]:
        tt = s["time_to_fail_min"]
        L.append(f"| {s['label']} | {E[s['enclosure']]['label']} | {s['current_a']:.1f} A | "
                 f"{'never' if tt is None else f'{tt:.0f} min'} | {s['steady_c']:.0f} °C |")
    L += ["", "### Model estimate - assumptions", "",
          "| parameter | value used | plausible range / basis |", "|---|---|---|"]
    for name, val, rng in TH.LOSS_ASSUMPTIONS + TH.SHELL_ASSUMPTIONS:
        L.append(f"| {name} | {val} | {rng} |")
    for enc in TH_ENCS:
        sp = TH.BUCK_ENCLOSURES[enc]
        L.append(f"| Enclosure: {sp['label']} | R1 {sp['r_th_k_per_w']} K/W, C1 {sp['c_th_j_per_k']:.0f} J/K, "
                 f"f_room {sp['f_room']}, R2 {sp['r_shell_k_per_w']} K/W, C2 {sp['c_shell_j_per_k']:.0f} J/K | "
                 f"R1 {sp['r_th_range'][0]}-{sp['r_th_range'][1]}, R2 {sp['r_shell_range'][0]}-{sp['r_shell_range'][1]} K/W, "
                 f"C2 {sp['c_shell_range'][0]:.0f}-{sp['c_shell_range'][1]:.0f} J/K. {sp['assumptions']} |")
    L.append(f"| Failure threshold | {th['t_fail_c']:.0f} °C hot-spot (band {th['t_fail_band_c'][0]:.0f}-"
             f"{th['t_fail_band_c'][1]:.0f} °C) | {th['failure_basis']} |")
    L.append("| Not modelled | temperature-dependent R_ds(on)/V_f, battery sag, sunlight, the airflow from walking "
             "(~0.07 m/s), heat-soak between sessions | each shifts the result by a few °C |")
    L += ["", "Thermal network: hot-spot (C1) → local air through R1. A share `f_room` of that air is room air, the rest "
          "is shell air. Shell air (C2) → room through R2. The losses are η(I, V_in, V_out) of a non-synchronous buck: "
          "diode V_f·I·(1−D) + MOSFET I²R_ds·D + switching ½·V_in·I·t_sw·f_sw + gate drive + I²(DCR + shunt) + core "
          "+ quiescent. The network is integrated exactly (matrix exponential).", "", TH_MD_END]
    return L


def merge_thermal_md(text: str, block_lines: list) -> str:
    """Replace the thermal block in METRICS.md text, or insert it before '## Notes on interpretation' (else append)."""
    block = "\n".join(block_lines)
    if TH_MD_BEGIN.split(" (")[0] in text and TH_MD_END in text:
        a = text.index(TH_MD_BEGIN.split(" (")[0])
        b = text.index(TH_MD_END) + len(TH_MD_END)
        return text[:a] + block + text[b:]
    anchor = "## Notes on interpretation"
    if anchor in text:
        a = text.index(anchor)
        return text[:a] + block + "\n\n" + text[a:]
    return text.rstrip("\n") + "\n\n" + block + "\n"


def run_thermal_only(ctx, mpath: Path, mfpath: Path) -> int:
    """--only thermal: compute the thermal section and MERGE it into existing outputs; nothing else changes."""
    say(f"[thermal] merge mode -> {ctx.out}")
    t0 = time.perf_counter()
    try:
        sec_thermal(ctx)
    except Exception:
        traceback.print_exc()
        say("[thermal] FAILED; existing metrics.json / manifest.json / METRICS.md left untouched")
        return 1
    # metrics.json: only the "thermal" key changes (key order of everything else preserved)
    old = {}
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
    old["thermal"] = ctx.metrics["thermal"]
    mpath.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")
    # manifest.json: add/refresh only the thermal files
    man = {"generated_at": old.get("generated_at"), "note": "All content is simulation (digital twin).", "files": {}}
    if mfpath.exists():
        man = json.loads(mfpath.read_text(encoding="utf-8"))
    files = man.setdefault("files", {})
    for name, desc in ctx.files.items():
        if name in TH_FILES:
            files[name] = desc
    mfpath.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    # METRICS.md: replace/insert only the marked thermal block
    mdpath = ctx.out / "METRICS.md"
    text = mdpath.read_text(encoding="utf-8") if mdpath.exists() else "# Results metrics (digital twin)\n"
    mdpath.write_text(merge_thermal_md(text, thermal_md_lines(ctx.metrics["thermal"])), encoding="utf-8")
    say(f"[thermal] ok ({time.perf_counter() - t0:.1f} s): merged into metrics.json['thermal'], manifest.json, METRICS.md")
    return 0


# ==========================================================================
# Metric documentation (key -> (unit, meaning)); METRICS.md is generated from this
# ==========================================================================
METRIC_DOCS = {
    # meta
    "generated_at": ("ISO time", "when this file was generated"),
    "quick_mode": ("bool", "true if generated with --quick (shortened runs; not for final results)"),
    "total_runtime_s": ("s", "wall-clock time of the whole generate_results.py run"),
    "mujoco_version": ("-", "MuJoCo version used"),
    "robot_config": ("-", "robot configuration name (configs/hexapod_default.json = the real robot)"),
    "section_errors": ("count", "number of result sections that failed (0 = everything generated)"),
    # pid
    "pid_walk_duration_s": ("s", "duration of the straight walk used for the PID ON/OFF comparison"),
    "pid_on_final_yaw_err_deg": ("deg", "PID ON: true heading change at the end of the walk (ground truth from physics; target 0)"),
    "pid_off_final_yaw_err_deg": ("deg", "PID OFF: true heading change at the end of the walk"),
    "pid_on_final_yaw_est_deg": ("deg", "PID ON: IMU (complementary filter) heading estimate at the end, relative to the start"),
    "pid_off_final_yaw_est_deg": ("deg", "PID OFF: IMU heading estimate at the end, relative to the start"),
    "pid_on_max_abs_yaw_err_deg": ("deg", "PID ON: largest |true heading change| during the walk"),
    "pid_off_max_abs_yaw_err_deg": ("deg", "PID OFF: largest |true heading change| during the walk"),
    "pid_on_rms_yaw_err_deg": ("deg", "PID ON: RMS of the true heading change over the walk"),
    "pid_off_rms_yaw_err_deg": ("deg", "PID OFF: RMS of the true heading change over the walk"),
    "pid_on_lateral_drift_mm": ("mm", "PID ON: sideways offset of the body centre at the end, in the start frame (+ = left)"),
    "pid_off_lateral_drift_mm": ("mm", "PID OFF: sideways offset of the body centre at the end, in the start frame (+ = left)"),
    "pid_on_forward_m": ("m", "PID ON: forward distance walked, in the start frame"),
    "pid_off_forward_m": ("m", "PID OFF: forward distance walked, in the start frame"),
    "pid_yaw_err_reduction_pct": ("%", "1 - |final heading error ON| / |final heading error OFF|"),
    "pid_lateral_drift_reduction_pct": ("%", "1 - |lateral drift ON| / |lateral drift OFF|"),
    "walk_speed_mm_s": ("mm/s", "average forward speed over the PID-ON walk (includes the start-up acceleration)"),
    "walk_speed_steady_mm_s": ("mm/s", "forward speed of the PID-ON walk after the first 3 s"),
    "walk_speed_cmd_mm_s": ("mm/s", "commanded speed at full stick and pot1 = 255 (firmware VMAX = 2 x 50 mm / 1.2 s)"),
    "realtime_factor": ("x", "headless simulation speed: simulated seconds per wall-clock second (PID-ON walk)"),
    "realtime_factor_arena": ("x", "headless simulation speed during the arena run (includes per-tick state recording for the video)"),
    # turn
    "turn_step_deg": ("deg", "size of the heading step (what one IR trigger commands)"),
    "turn_rise_time_s": ("s", "+60 deg step: time for the IMU heading to go from 10 % to 90 % of the step"),
    "turn_overshoot_pct": ("%", "+60 deg step: peak overshoot beyond the target, in % of the step"),
    "turn_overshoot_deg": ("deg", "+60 deg step: peak overshoot beyond the target"),
    "turn_settling_time_s": ("s", "+60 deg step: time after which the heading stays within +-5 % (+-3 deg) of the target"),
    "turn_steady_state_err_deg": ("deg", "+60 deg step: mean (target - IMU heading) over the last 1 s of the 8 s window"),
    "turn_done_time_s": ("s", "+60 deg step: time of the firmware 'turn done' event (|e| < 5 deg held for 0.3 s)"),
    "turn_true_yaw_change_deg": ("deg", "+60 deg step: true body rotation from physics at the end of the window"),
    "turn_peak_rate_cmd_dps": ("deg/s", "+60 deg step: largest turn-rate command from the PID (saturates at 20 deg/s)"),
    "turn_neg_rise_time_s": ("s", "-60 deg step: 10-90 % rise time"),
    "turn_neg_overshoot_pct": ("%", "-60 deg step: overshoot in % of the step"),
    "turn_neg_overshoot_deg": ("deg", "-60 deg step: overshoot"),
    "turn_neg_settling_time_s": ("s", "-60 deg step: settling time into the +-5 % band"),
    "turn_neg_steady_state_err_deg": ("deg", "-60 deg step: mean (target - IMU heading) over the last 1 s"),
    "turn_neg_done_time_s": ("s", "-60 deg step: time of the firmware 'turn done' event"),
    "turn_neg_true_yaw_change_deg": ("deg", "-60 deg step: true body rotation from physics"),
    "turn_neg_peak_rate_cmd_dps": ("deg/s", "-60 deg step: largest |turn-rate command|"),
    # arena
    "arena_seed": ("-", "arena layout seed (0 = canonical layout)"),
    "auto_duration_s": ("s", "length of the autonomous-mode part of the arena run"),
    "auto_path_length_m": ("m", "distance travelled by the body centre in AUTO mode"),
    "auto_avoidance_count": ("count", "IR-triggered avoidance manoeuvres (single-IR turns + double-IR back-ups)"),
    "auto_turn_count": ("count", "single-IR triggers (60 deg turns)"),
    "auto_backup_count": ("count", "double-IR triggers (1.5 s back-up, then 90 deg right turn)"),
    "auto_ir_left_triggers": ("count", "left-IR triggers (turn right)"),
    "auto_ir_right_triggers": ("count", "right-IR triggers (turn left)"),
    "auto_body_contacts": ("count", "contact episodes between the torso shell and any obstacle or wall"),
    "auto_robot_contact_episodes": ("count", "contact episodes between ANY robot part (incl. legs) and obstacles/walls"),
    "auto_turn_timeouts": ("count", "turns aborted by the 8 s firmware timeout"),
    "auto_max_tilt_deg": ("deg", "largest |roll| or |pitch| of the body in AUTO mode (truth)"),
    "auto_flipped": ("bool", "true if the body tilted more than 45 deg"),
    "auto_mean_speed_mm_s": ("mm/s", "path length / AUTO duration (includes turning in place and back-ups)"),
    "auto_soc_start_pct": ("%", "battery state of charge at AUTO start (config initial SOC 95 %)"),
    "auto_soc_end_pct": ("%", "battery state of charge at the end of the arena run"),
    "auto_servo_current_mean_a": ("A", "mean servo-rail current in AUTO mode"),
    # power
    "stand_current_a": ("A", "servo-rail current while standing, mean over a window >= 3 s after the stand-up"),
    "stand_battery_current_a": ("A", "battery current while standing (same window)"),
    "walk_current_mean_a": ("A", "servo-rail current while walking at full speed (mean, first 1 s excluded)"),
    "walk_current_peak_a": ("A", "largest 20 ms-average servo-rail current while walking"),
    "walk_current_p95_a": ("A", "95th percentile of the 20 ms-average servo-rail current while walking"),
    "walk_battery_current_a": ("A", "battery current while walking (mean)"),
    "walk_buck_limited_pct": ("%", "share of walking time where the rail current exceeded the 15 A buck limit (flag only)"),
    "turn_current_mean_a": ("A", "servo-rail current while turning in place at 20 deg/s"),
    "standup_current_peak_a": ("A", "largest 20 ms-average servo-rail current during power-up and stand-up from lying "
                                     "(above the 15 A buck limit: the model flags it but does not limit it)"),
    "standup_current_peak_no_quirk_a": ("A", "same stand-up peak with safety.replicate_powerup_dt = false, i.e. without the "
                                              "firmware's 1.1 s loop-dt jump after the blocking powerUpServos()"),
    "standup_current_mean_3s_a": ("A", "mean servo-rail current over the first 3 s after ARM (power-up + stand-up)"),
    "buck_limit_a": ("A", "SZBK buck converter constant-current limit used by the model"),
    "walk_peak_util_substep_pct": ("% stall", "largest single-servo torque within any 2 ms physics step while walking"),
    "walk_util_coxa_peak_pct": ("% stall", "walking (PID ON, 6 V): peak 20 ms-average coxa torque over all legs"),
    "walk_util_femur_peak_pct": ("% stall", "walking: peak 20 ms-average femur torque over all legs"),
    "walk_util_tibia_peak_pct": ("% stall", "walking: peak 20 ms-average tibia torque over all legs"),
    "walk_util_coxa_p95_pct": ("% stall", "walking: highest per-servo 95th-percentile coxa torque"),
    "walk_util_femur_p95_pct": ("% stall", "walking: highest per-servo 95th-percentile femur torque"),
    "walk_util_tibia_p95_pct": ("% stall", "walking: highest per-servo 95th-percentile tibia torque"),
    "static_util_coxa_pct": ("% stall", "static analysis: worst coxa torque over the tripod support sets (vertical loads)"),
    "static_util_femur_pct": ("% stall", "static analysis: worst femur torque over the tripod support sets"),
    "static_util_tibia_pct": ("% stall", "static analysis: worst tibia torque over the tripod support sets"),
    "femur_util_6v_pct": ("% stall", "static worst-case femur torque in tripod support, 6.0 V supply, reach 60 mm (firmware design)"),
    "femur_util_5v_pct": ("% stall", "static worst-case femur torque, 5.0 V supply (stall torque interpolated to 9.67 kg.cm), reach 60 mm"),
    "femur_util_6v_reach100_pct": ("% stall", "static worst-case femur torque, 6.0 V, wide 100 mm reach"),
    "femur_util_5v_reach100_pct": ("% stall", "static worst-case femur torque, 5.0 V, wide 100 mm reach (>100 % = would stall)"),
    "femur_util_walk_p95_6v_pct": ("% stall", "physics: 95th percentile of femur torque while walking (pooled over the 6 femur servos, 20 ms averages), 6.0 V, reach 60"),
    "femur_util_walk_p95_5v_pct": ("% stall", "physics: 95th percentile of femur torque while walking (pooled over the 6 femur servos), 5.0 V, reach 60"),
    "femur_util_walk_p95_6v_reach100_pct": ("% stall", "physics: 95th percentile of femur torque while walking (pooled over the 6 femur servos), 6.0 V, reach 100"),
    "femur_util_walk_p95_5v_reach100_pct": ("% stall", "physics: 95th percentile of femur torque while walking (pooled over the 6 femur servos), 5.0 V, reach 100"),
    "body_sag_6v_mm": ("mm", "physics: commanded minus measured body height while standing, 6.0 V, reach 60"),
    "body_sag_5v_mm": ("mm", "physics: body sag while standing, 5.0 V, reach 60"),
    "body_sag_6v_reach100_mm": ("mm", "physics: body sag while standing, 6.0 V, reach 100"),
    "body_sag_5v_reach100_mm": ("mm", "physics: body sag while standing, 5.0 V, reach 100"),
    "stand_current_6v_a": ("A", "study: standing servo-rail current, 6.0 V, reach 60"),
    "stand_current_5v_a": ("A", "study: standing servo-rail current, 5.0 V, reach 60"),
    "stand_current_6v_reach100_a": ("A", "study: standing servo-rail current, 6.0 V, reach 100"),
    "stand_current_5v_reach100_a": ("A", "study: standing servo-rail current, 5.0 V, reach 100"),
    "walk_current_6v_a": ("A", "study: mean walking servo-rail current, 6.0 V, reach 60"),
    "walk_current_5v_a": ("A", "study: mean walking servo-rail current, 5.0 V, reach 60"),
    "walk_current_6v_reach100_a": ("A", "study: mean walking servo-rail current, 6.0 V, reach 100"),
    "walk_current_5v_reach100_a": ("A", "study: mean walking servo-rail current, 5.0 V, reach 100"),
    "walk_speed_6v_mm_s": ("mm/s", "study: average walking speed, 6.0 V, reach 60"),
    "walk_speed_5v_mm_s": ("mm/s", "study: average walking speed, 5.0 V, reach 60"),
    "walk_speed_6v_reach100_mm_s": ("mm/s", "study: average walking speed, 6.0 V, reach 100"),
    "walk_speed_5v_reach100_mm_s": ("mm/s", "study: average walking speed, 5.0 V, reach 100"),
    "runtime_stand_min": ("min", "predicted runtime from full charge to the 10.5 V cutoff at the standing current"),
    "runtime_walk_min": ("min", "predicted runtime from full charge to the 10.5 V cutoff at the full-speed walking current"),
    "runtime_auto_min": ("min", "predicted runtime from full charge to the 10.5 V cutoff at the mean autonomous-mode current"),
    # static
    "static_stand_margin_mm": ("mm", "static stability margin with all six feet down (COM to support-polygon edge)"),
    "static_walk_min_margin_mm": ("mm", "smallest static stability margin while walking (tripod support)"),
    "static_max_stride_mm": ("mm", "largest forward stride reachable within the joint limits"),
    "static_stand_current_a": ("A", "static (analytic) standing-current estimate"),
    "static_walk_current_a": ("A", "static walking-current estimate (x1.35 dynamic factor)"),
    "static_runtime_walk_min": ("min", "static runtime estimate while walking (from SOC 95 %)"),
    "static_femur_util_pct": ("% stall", "static worst-case femur torque in tripod support at 6 V (same as femur_util_6v_pct)"),
    "stand_femur_deg": ("deg", "femur angle of the stand pose (firmware convention, + = up)"),
    "stand_tibia_deg": ("deg", "tibia angle of the stand pose (firmware convention, + = foot outward)"),
    # gait
    "gait_period_s": ("s", "gait cycle period"),
    "gait_duty_factor_cmd": ("-", "commanded duty factor (fraction of the cycle a foot is on the ground)"),
    "gait_duty_factor_measured_mean": ("-", "measured duty factor from the foot touch sensors, mean of the 6 legs"),
    "gait_duty_factor_measured_min": ("-", "measured duty factor, smallest leg"),
    "gait_duty_factor_measured_max": ("-", "measured duty factor, largest leg"),
    # autotune
    "firmware_kp": ("-", "heading PID Kp in the firmware (Config.h)"),
    "firmware_ki": ("1/s", "heading PID Ki in the firmware"),
    "firmware_kd": ("s", "heading PID Kd in the firmware"),
    "tuned_kp": ("-", "auto-tuned heading PID Kp"),
    "tuned_ki": ("1/s", "auto-tuned heading PID Ki"),
    "tuned_kd": ("s", "auto-tuned heading PID Kd"),
    "autotune_cost_firmware": ("-", "auto-tune cost of the firmware gains (lower is better)"),
    "autotune_cost_tuned": ("-", "auto-tune cost of the best gains found"),
    "autotune_improvement_pct": ("%", "cost reduction of the tuned gains vs the firmware gains"),
    "autotune_evals": ("count", "number of simulations evaluated by the auto-tuner"),
    "autotune_elapsed_s": ("s", "wall-clock time of the auto-tuning"),
    "autotune_workers": ("count", "parallel worker processes used by the auto-tuner"),
    "tuned_turn_overshoot_pct": ("%", "+60 deg step overshoot with the auto-tuned gains"),
    "tuned_turn_settling_time_s": ("s", "+60 deg step settling time (+-5 %) with the auto-tuned gains"),
    "tuned_turn_rise_time_s": ("s", "+60 deg step 10-90 % rise time with the auto-tuned gains"),
    # morph
    "morph_quadruped_walk_15s_m": ("m", "quadruped example: forward distance in a 15 s full-speed walk"),
    "morph_hexapod_walk_15s_m": ("m", "hexapod (real robot): forward distance in a 15 s full-speed walk"),
    "morph_octopod_walk_15s_m": ("m", "octopod example: forward distance in a 15 s full-speed walk"),
    "morph_quadruped_walk_6s_m": ("m", "(quick mode) quadruped: forward distance in 6 s"),
    "morph_hexapod_walk_6s_m": ("m", "(quick mode) hexapod: forward distance in 6 s"),
    "morph_octopod_walk_6s_m": ("m", "(quick mode) octopod: forward distance in 6 s"),
    "morph_quadruped_servos": ("count", "servo count of the quadruped example"),
    "morph_hexapod_servos": ("count", "servo count of the hexapod"),
    "morph_octopod_servos": ("count", "servo count of the octopod example"),
    "morph_quadruped_static_max_util_pct": ("% stall", "quadruped: static worst-case joint torque while walking"),
    "morph_hexapod_static_max_util_pct": ("% stall", "hexapod: static worst-case joint torque while walking"),
    "morph_octopod_static_max_util_pct": ("% stall", "octopod: static worst-case joint torque while walking"),
    "morph_quadruped_walk_current_a": ("A", "quadruped: mean servo-rail current while walking"),
    "morph_hexapod_walk_current_a": ("A", "hexapod: mean servo-rail current while walking"),
    "morph_octopod_walk_current_a": ("A", "octopod: mean servo-rail current while walking"),
    # renders / videos
    "hero_render_count": ("count", "number of 1920x1080 hero renders written"),
    "video_auto_frames": ("frames", "frames in twin_autonomous.mp4 (counted by re-opening the file)"),
    "video_auto_duration_s": ("s", "duration of twin_autonomous.mp4"),
    "video_auto_fps": ("1/s", "frame rate of twin_autonomous.mp4"),
    "video_auto_segments": ("count", "continuous segments in twin_autonomous.mp4 (cuts are labelled in the video)"),
    "video_pid_frames": ("frames", "frames in twin_pid_on_off.mp4 (counted by re-opening the file)"),
    "video_pid_duration_s": ("s", "duration of twin_pid_on_off.mp4 (15 s walk + 1 s hold)"),
    "video_pid_fps": ("1/s", "frame rate of twin_pid_on_off.mp4"),
}
for _s in ("pid", "turn", "arena", "power", "static", "gait", "autotune", "morph", "hero", "video_auto", "video_pid",
           "thermal", "systems"):
    METRIC_DOCS[f"runtime_section_{_s}_s"] = ("s", f"wall-clock time of the '{_s}' section of this script")
METRIC_DOCS["thermal"] = ("dict", "buck converter thermal MODEL ESTIMATE (nested); documented in its own METRICS.md section")
METRIC_DOCS["systems"] = ("dict", "actuators / power tree / whole-robot thermal MODEL ESTIMATE (nested); own METRICS.md section")


def fmt_val(v):
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) < 1e4 else f"{v:.0f}"
    return str(v)


def write_metrics_md(ctx):
    lines = ["# Results metrics (digital twin)", "",
             "Every key of `results/metrics.json`, with its value from the last run, unit and meaning.",
             "", "> All values come from the **MuJoCo digital twin** (simulation), not from the hardware. "
             "The robot model uses the real geometry, mass and MG995 data, and the controller is a port of the real "
             "firmware loop. Imperfection parameters (servo offsets, left/right gain mismatch) are modelling "
             "assumptions chosen to give realistic drift, not measurements.", "",
             "Regenerate with `digital_twin\\.venv\\Scripts\\python.exe digital_twin\\scripts\\generate_results.py` "
             f"(full run took {ctx.metrics.get('total_runtime_s', float('nan')):.0f} s on this PC).", ""]
    groups = [("Run information", ("generated_at", "quick_mode", "total_runtime_s", "mujoco_version", "robot_config", "section_errors", "realtime_factor")),
              ("1. Heading PID ON vs OFF (straight walk with imperfections)", ("pid_", "walk_speed_mm_s", "walk_speed_steady", "walk_speed_cmd")),
              ("2. 60° turn step response", ("turn_step", "turn_rise", "turn_over", "turn_settl", "turn_steady", "turn_done", "turn_true", "turn_peak", "turn_neg")),
              ("3. Autonomous arena run", ("auto_", "arena_seed", "realtime_factor_arena")),
              ("4. Power, torque and runtime", ("stand_current_a", "stand_battery", "walk_current_mean", "walk_current_peak", "walk_current_p95",
                                                "walk_battery", "walk_buck", "turn_current", "standup_", "buck_limit", "walk_peak_util", "walk_util_",
                                                "static_util_", "femur_util_", "body_sag_", "stand_current_", "walk_current_", "walk_speed_", "runtime_stand", "runtime_walk", "runtime_auto")),
              ("5. Static analysis", ("static_", "stand_femur", "stand_tibia")),
              ("6. Gait", ("gait_",)),
              ("7. Auto-tuning", ("firmware_k", "tuned_", "autotune_")),
              ("8. Morphology gallery", ("morph_",)),
              ("9. Renders and videos", ("hero_", "video_")),
              ("Script timing", ("runtime_section_",))]
    used = set()
    for title, prefixes in groups:
        keys = [k for k in ctx.metrics if k not in used and any(k == p or k.startswith(p) for p in prefixes)]
        if not keys:
            continue
        lines += [f"## {title}", "", "| key | value | unit | meaning |", "|---|---|---|---|"]
        for k in keys:
            unit, desc = METRIC_DOCS.get(k, ("?", "(undocumented)"))
            lines.append(f"| `{k}` | {fmt_val(ctx.metrics[k])} | {unit} | {desc} |")
            used.add(k)
        lines.append("")
    rest = [k for k in ctx.metrics if k not in used and k not in ("thermal", "systems")]
    if isinstance(ctx.metrics.get("thermal"), dict):        # nested buck-thermal block (section 'thermal')
        lines += thermal_md_lines(ctx.metrics["thermal"]) + [""]
    if isinstance(ctx.metrics.get("systems"), dict):        # nested engineering-physics block (section 'systems')
        import results_systems as _RS
        lines += _RS.md_lines(ctx.metrics["systems"]) + [""]
    if rest:
        lines += ["## Other", "", "| key | value | unit | meaning |", "|---|---|---|---|"]
        for k in rest:
            unit, desc = METRIC_DOCS.get(k, ("?", "(undocumented)"))
            lines.append(f"| `{k}` | {fmt_val(ctx.metrics[k])} | {unit} | {desc} |")
        lines.append("")
    lines += ["## Notes on interpretation", "",
              "* **Heading error** uses the physics ground truth (`yaw_true`), relative to the heading at the start of the walk. "
              "The PID itself only sees the IMU estimate (`*_yaw_est_*`).",
              "* **Turn metrics** use the IMU heading estimate, i.e. the signal the firmware PID controls. Rise time is 10→90 % "
              "of the 60° step, overshoot is relative to the step size, settling uses a ±5 % (±3°) band, and `turn_done_time_s` "
              "is the firmware's own completion criterion (|e| < 5° held for 0.3 s).",
              "* **Contacts**: `auto_body_contacts` counts torso-shell contact episodes (SPEC: body↔obstacle); "
              "`auto_robot_contact_episodes` also counts legs brushing walls or obstacles.",
              "* **Static vs physics torque**: the static numbers put the whole weight on one tripod with the centre of mass "
              "in the middle and no dynamics (the same method as the design document). The physics numbers are measured in "
              "MuJoCo while walking (20 ms averages). The physics peaks come out below the static worst case at the wide "
              "100 mm reach, so the static number is the conservative design bound. Both say the same thing: 6 V and a 60 mm "
              "reach leave margin, and 5 V with a 100 mm reach does not.",
              "* **5 V** means the MG995 stall torque linearly interpolated between the 4.8 V (9.4 kg·cm) and 6 V (11 kg·cm) "
              "datasheet values, i.e. 9.67 kg·cm. The design document's hand calculation used 9.4 kg·cm for its '5 V' column.",
              "* **Runtime** is predicted by discharging the battery model (3S LiPo OCV curve, 35 mΩ, 90 % buck efficiency) "
              "from full charge at a constant average load until the terminal voltage reaches the firmware's 10.5 V cutoff.",
              "* **Current peaks** above 15 A are only flagged by the power model (`walk_buck_limited_pct`); the model does not "
              "reduce servo torque when the buck converter current-limits.", ""]
    (ctx.out / "METRICS.md").write_text("\n".join(lines), encoding="utf-8")


# ==========================================================================
# systems: actuators, power tree, whole-robot thermal network (MODEL ESTIMATE)
#   Code in scripts/results_systems.py. `--only systems` MERGES into metrics.json
#   ("systems" key), manifest.json and METRICS.md (marked block); nothing else changes.
# ==========================================================================
def sec_systems(ctx):
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import results_systems as RS
    RS.sec_systems(ctx, sys.modules[__name__])


def run_systems_only(ctx, mpath: Path, mfpath: Path) -> int:
    """--only systems: compute the systems section and MERGE it into existing outputs; nothing else changes."""
    import results_systems as RS
    say(f"[systems] merge mode -> {ctx.out}")
    t0 = time.perf_counter()
    try:
        sec_systems(ctx)
    except Exception:
        traceback.print_exc()
        say("[systems] FAILED; existing metrics.json / manifest.json / METRICS.md left untouched")
        return 1
    old = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    old["systems"] = ctx.metrics["systems"]
    mpath.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")
    man = {"generated_at": old.get("generated_at"), "note": "All content is simulation (digital twin).", "files": {}}
    if mfpath.exists():
        man = json.loads(mfpath.read_text(encoding="utf-8"))
    files = man.setdefault("files", {})
    for name, desc in ctx.files.items():
        if name in RS.SYS_FILES:
            files[name] = desc
    mfpath.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    mdpath = ctx.out / "METRICS.md"
    text = mdpath.read_text(encoding="utf-8") if mdpath.exists() else "# Results metrics (digital twin)" + chr(10)
    mdpath.write_text(RS.merge_md(text, RS.md_lines(ctx.metrics["systems"])), encoding="utf-8")
    say(f"[systems] ok ({time.perf_counter() - t0:.1f} s): merged into metrics.json['systems'], manifest.json, METRICS.md")
    return 0


# ==========================================================================
# main
# ==========================================================================
SECTIONS = [("pid", sec_pid), ("turn", sec_turn), ("arena", sec_arena), ("power", sec_power), ("static", sec_static),
            ("gait", sec_gait), ("autotune", sec_autotune), ("morph", sec_morph), ("hero", sec_hero),
            ("video_auto", sec_video_auto), ("video_pid", sec_video_pid), ("thermal", sec_thermal),
            ("systems", sec_systems)]


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="output folder (default results/, or results/_quick with --quick)")
    ap.add_argument("--quick", action="store_true", help="shorter runs for fast iteration")
    ap.add_argument("--only", default=None, help="comma-separated sections: " + ",".join(s for s, _ in SECTIONS))
    ap.add_argument("--skip", default="", help="comma-separated sections to skip")
    ap.add_argument("--no-video", action="store_true", help="skip both videos")
    ap.add_argument("--workers", type=int, default=None, help="auto-tune worker processes (default: CPUs - 1, max 12)")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else (ROOT / "results" / ("_quick" if a.quick else ""))
    if not out.is_absolute():
        out = (Path.cwd() / out).resolve()
    setup_style()
    ctx = Ctx(out, a.quick, a.workers)
    t_start = time.perf_counter()
    only = set(a.only.split(",")) if a.only else None
    skip = set(x for x in a.skip.split(",") if x)
    if a.no_video:
        skip |= {"video_auto", "video_pid"}
    # partial runs update the existing metrics instead of replacing them
    mpath = out / "metrics.json"
    mfpath = out / "manifest.json"
    if only and only <= {"thermal", "systems"}:
        # thermal / systems alone: merge-only mode (other keys, run info, files and METRICS.md sections stay untouched)
        if mpath.exists():
            try:
                ctx.metrics.update(json.loads(mpath.read_text(encoding="utf-8")))
            except Exception:
                pass
        rc = 0
        if "thermal" in only:
            rc = max(rc, run_thermal_only(ctx, mpath, mfpath))
        if "systems" in only:
            rc = max(rc, run_systems_only(ctx, mpath, mfpath))
        return rc
    if only and mpath.exists():
        try:
            ctx.metrics.update(json.loads(mpath.read_text(encoding="utf-8")))
        except Exception:
            pass
    mfpath = out / "manifest.json"
    if only and mfpath.exists():
        try:
            ctx.files.update(json.loads(mfpath.read_text(encoding="utf-8")).get("files", {}))
        except Exception:
            pass
    say(f"Hexapod digital twin results -> {out}  ({'QUICK' if a.quick else 'full'} mode)")
    for name, fn in SECTIONS:
        if (only and name not in only) or name in skip:
            continue
        say(f"[{name}] ...")
        t0 = time.perf_counter()
        try:
            fn(ctx)
            ok = "ok"
        except Exception as e:                       # keep going, report at the end
            ok = f"FAILED: {e!r}"
            ctx.errors.append((name, traceback.format_exc()))
            traceback.print_exc()
        dt = time.perf_counter() - t0
        ctx.timing[name] = dt
        ctx.m(**{f"runtime_section_{name}_s": dt})
        say(f"[{name}] {ok} ({dt:.1f} s)")
    total = time.perf_counter() - t_start
    ctx.m(generated_at=_dt.datetime.now().isoformat(timespec="seconds"), quick_mode=bool(a.quick),
          total_runtime_s=total, mujoco_version=mujoco.__version__, robot_config=ctx.cfg.name,
          section_errors=len(ctx.errors))
    # metrics.json: flat, sorted by section order of insertion
    mpath.write_text(json.dumps(ctx.metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    ctx.add_file("metrics.json", "All numeric results (flat keys); see METRICS.md")
    ctx.add_file("METRICS.md", "Meaning and unit of every metrics.json key")
    write_metrics_md(ctx)
    mfpath.write_text(json.dumps({"generated_at": ctx.metrics["generated_at"], "note": "All content is simulation (digital twin).",
                                  "files": ctx.files}, indent=2, ensure_ascii=False), encoding="utf-8")
    undocumented = [k for k in ctx.metrics if k not in METRIC_DOCS]
    say("")
    say(f"Done in {total:.1f} s. {len(ctx.files)} files, {len(ctx.metrics)} metrics -> {out}")
    if undocumented:
        say(f"WARNING undocumented metrics: {undocumented}")
    for name, tb in ctx.errors:
        say(f"ERROR in section {name}:\n{tb}")
    return 1 if ctx.errors else 0


if __name__ == "__main__":
    sys.exit(main())
