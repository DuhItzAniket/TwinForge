"""Heading-PID auto-tuning by headless simulation (multiprocessing, Windows-safe).

    gains, history = autotune_heading_pid(cfg, workers=None, max_evals=60,
                                          progress_cb=lambda i, n, best: print(i, n, best))

Each evaluation restores a snapshot of the robot already standing (so the
stand-up is simulated only once per worker), sets the gains and runs:

1. a 10 s straight walk with the imperfection model (heading-hold, MANUAL
   mode, full speed) -> IAE of the true heading error, and an oscillation
   penalty on the commanded turn rate (sum |d wz|);
2. a 60 deg autonomous turn step (exactly what an IR trigger does) ->
   IAE, overshoot, time to finish the turn (|e| < 5 deg for 0.3 s), timeout.

Search: a coarse grid (evaluated in parallel), then a scipy Nelder-Mead refine
from the best grid point (each simplex step evaluated in the pool). The whole
thing takes ~20-60 s on a multi-core PC.

Windows note: worker functions are top-level and the pool uses the 'spawn'
context. Scripts that call this must use ``if __name__ == "__main__":``.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import RobotConfig

# bounds of the search space
BOUNDS = {"kp": (0.2, 4.0), "ki": (0.0, 1.0), "kd": (0.0, 0.4)}
WALK_S = 10.0
TURN_S = 7.0

_W = {}   # per-process cache: sim + snapshot


# --------------------------------------------------------------------------
# worker side
# --------------------------------------------------------------------------
def _worker_init(cfg_dict: dict, seed: int) -> None:
    from .simulation import HexapodSim
    cfg = RobotConfig.from_dict(cfg_dict)
    sim = HexapodSim(cfg, "flat", seed=seed)
    sim.stand_up(timeout_s=10.0, extra_s=1.0)
    _W["sim"] = sim
    _W["snap"] = sim.snapshot()
    _W["cfg"] = cfg


def evaluate_gains(gains: Tuple[float, float, float]) -> Dict:
    """Cost of one (kp, ki, kd) triple. Runs inside a worker process."""
    from .controller import Command
    from .simulation import turn_step
    sim = _W["sim"]
    kp, ki, kd = (float(max(BOUNDS[k][0], min(BOUNDS[k][1], v))) for k, v in zip(("kp", "ki", "kd"), gains))
    # ---- straight walk ----
    sim.restore(_W["snap"])
    sim.controller.set_heading_gains(kp, ki, kd)
    y0 = sim.last_tel.yaw_true
    go = Command(ly=100, pot1=255, pot2=128, armed=True)
    lg = sim.run(WALK_S, lambda t, tel: go)
    dt = sim.cfg.control_dt
    e_walk = lg.yaw_true - y0
    iae_walk = float(np.sum(np.abs(e_walk)) * dt)
    osc = float(np.sum(np.abs(np.diff(lg.wz_cmd))))
    final_walk = float(abs(e_walk[-1]))
    # ---- 60 deg turn step ----
    sim.restore(_W["snap"])
    sim.controller.set_heading_gains(kp, ki, kd)
    lt = turn_step(sim, 60.0, TURN_S)
    err = lt.target - lt.yaw_est
    iae_turn = float(np.sum(np.abs(err)) * dt)
    overshoot = float(max(0.0, -np.min(err)))            # target is +60: overshoot = negative error
    done = [t for t, msg in lt.events if msg == "turn done"]
    timeout = any("TIMEOUT" in msg for _, msg in lt.events)
    t_done = (done[0] - lt.t[0]) if done else TURN_S
    final_turn = float(abs(err[-1]))
    cost = (1.5 * iae_walk + 0.1 * iae_turn + 3.0 * overshoot + 4.0 * t_done
            + 0.02 * osc + (40.0 if timeout or not done else 0.0) + 1.0 * final_turn)
    return {"kp": kp, "ki": ki, "kd": kd, "cost": cost, "iae_walk": iae_walk, "iae_turn": iae_turn,
            "overshoot_deg": overshoot, "turn_time_s": t_done, "osc": osc,
            "final_walk_err_deg": final_walk, "final_turn_err_deg": final_turn, "timeout": bool(timeout or not done)}


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def _grid() -> List[Tuple[float, float, float]]:
    out = []
    for kp in (0.6, 1.2, 2.0, 3.0):
        for ki in (0.0, 0.15, 0.4):
            for kd in (0.0, 0.05, 0.15):
                out.append((kp, ki, kd))
    return out


def autotune_heading_pid(cfg: RobotConfig, workers: Optional[int] = None, max_evals: int = 60,
                         progress_cb: Optional[Callable] = None, seed: int = 0,
                         time_budget_s: float = 110.0) -> Tuple[Dict, List[Dict]]:
    """Tune the heading PID of ``cfg``.

    Returns (gains, history). ``gains`` = {kp, ki, kd, i_max, cost, baseline
    (the firmware gains' evaluation), best (full metrics), elapsed_s, evals}.
    ``history`` = list of evaluation dicts (with 'i' and 'phase').
    progress_cb(i, n_total, best_dict) is called after every evaluation.
    """
    from scipy.optimize import minimize
    t0 = time.perf_counter()
    if workers is None:
        workers = max(1, min(12, (os.cpu_count() or 2) - 1))
    ctx = mp.get_context("spawn")
    history: List[Dict] = []
    best: Dict = {}
    base_gains = (cfg.pid_heading.kp, cfg.pid_heading.ki, cfg.pid_heading.kd)
    grid = _grid()
    n_grid = min(len(grid), max(8, max_evals * 3 // 5))
    if n_grid < len(grid):     # subsample the grid evenly
        idx = np.linspace(0, len(grid) - 1, n_grid).round().astype(int)
        grid = [grid[i] for i in idx]
    total = 1 + len(grid) + max(0, max_evals - 1 - len(grid))

    def record(res, phase):
        nonlocal best
        res = dict(res)
        res["i"] = len(history)
        res["phase"] = phase
        res["t"] = time.perf_counter() - t0
        history.append(res)
        if not best or res["cost"] < best["cost"]:
            best = res
        if progress_cb is not None:
            try:
                progress_cb(len(history), total, dict(best))
            except Exception:
                pass

    with ctx.Pool(workers, initializer=_worker_init, initargs=(cfg.to_dict(), seed)) as pool:
        # baseline + coarse grid in parallel
        jobs = [base_gains] + grid
        for k, res in enumerate(pool.imap(evaluate_gains, jobs)):
            record(res, "baseline" if k == 0 else "grid")
        baseline = history[0]
        remaining = max(0, max_evals - len(history))

        # Nelder-Mead refine; each simplex evaluation goes through the pool
        cache: Dict[Tuple[float, float, float], float] = {}

        def f(x):
            nonlocal remaining
            key = tuple(np.round(_from_unit(x), 4))
            if key in cache:
                return cache[key]
            if remaining <= 0 or time.perf_counter() - t0 > time_budget_s:
                return 1e9
            remaining -= 1
            res = pool.apply(evaluate_gains, (key,))
            record(res, "refine")
            cache[key] = res["cost"]
            return res["cost"]
        if remaining > 0:
            x0 = _to_unit((best["kp"], best["ki"], best["kd"]))
            simplex = np.array([x0, x0 + [0.12, 0, 0], x0 + [0, 0.12, 0], x0 + [0, 0, 0.12]])
            # evaluate the initial simplex in parallel to save time
            pts = [tuple(np.round(_from_unit(p), 4)) for p in simplex[1:]]
            todo = [p for p in pts if p not in cache][:remaining]
            for p, res in zip(todo, pool.map(evaluate_gains, todo)):
                record(res, "refine")
                cache[p] = res["cost"]
                remaining -= 1
            cache[tuple(np.round(_from_unit(x0), 4))] = best["cost"]
            try:
                minimize(f, x0, method="Nelder-Mead",
                         options={"initial_simplex": simplex, "maxfev": max(remaining, 1) + 4,
                                  "xatol": 0.01, "fatol": 0.05})
            except Exception:   # pragma: no cover
                pass
    elapsed = time.perf_counter() - t0
    gains = {"kp": round(best["kp"], 3), "ki": round(best["ki"], 3), "kd": round(best["kd"], 3),
             "i_max": cfg.pid_heading.i_max, "cost": best["cost"], "best": best, "baseline": baseline,
             "improvement_pct": 100.0 * (baseline["cost"] - best["cost"]) / max(baseline["cost"], 1e-9),
             "elapsed_s": elapsed, "evals": len(history), "workers": workers}
    return gains, history


def _to_unit(g):
    return np.array([(g[i] - BOUNDS[k][0]) / (BOUNDS[k][1] - BOUNDS[k][0]) for i, k in enumerate(("kp", "ki", "kd"))])


def _from_unit(x):
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return tuple(BOUNDS[k][0] + x[i] * (BOUNDS[k][1] - BOUNDS[k][0]) for i, k in enumerate(("kp", "ki", "kd")))


def plot_convergence(history: List[Dict], ax, gains: Optional[Dict] = None) -> None:
    """Cost per evaluation and the running best."""
    c = np.array([h["cost"] for h in history])
    i = np.arange(len(c))
    ph = [h.get("phase", "") for h in history]
    col = {"baseline": "#D55E00", "grid": "#56B4E9", "refine": "#009E73"}
    for p in ("baseline", "grid", "refine"):
        m = np.array([q == p for q in ph])
        if m.any():
            ax.scatter(i[m], c[m], s=16, color=col[p], label=p, zorder=3)
    ax.plot(i, np.minimum.accumulate(c), color="#232F3A", lw=2, label="best so far")
    ax.set_yscale("log")
    ax.set_xlabel("evaluation")
    ax.set_ylabel("cost")
    if gains:
        ax.set_title(f"Auto-tune: Kp {gains['kp']:.2f}  Ki {gains['ki']:.2f}  Kd {gains['kd']:.2f}")
    ax.legend(fontsize=8)


if __name__ == "__main__":   # pragma: no cover
    g, h = autotune_heading_pid(RobotConfig.default(), progress_cb=lambda i, n, b: print(f"{i}/{n} best {b['cost']:.2f}"))
    print(g)
