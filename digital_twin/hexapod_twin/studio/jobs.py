"""Background jobs of the Studio.

Nothing heavy is imported at module level, so worker processes (spawn) start
fast. All functions submitted to worker processes are top-level.

* :class:`CalibrationRunner` - ``analysis.calibration_run`` in a separate,
  pre-warmed process (the GUI never blocks on physics).
* :class:`AutotuneRunner` - ``autotune.autotune_heading_pid`` coordinated from
  a daemon thread (the search itself runs in a pool of spawn processes).
* :class:`CompileRunner` - arduino-cli compile check of an exported Config.h.

Results are delivered through a ``queue.Queue`` that the GUI polls with
``after()`` (Tk is only touched from the main thread).
"""
from __future__ import annotations

import math
import queue
import threading
import time
import traceback
from typing import Any, Dict, Optional


# --------------------------------------------------------------------------
# worker-process functions (top level, spawn-safe)
# --------------------------------------------------------------------------
def _warm() -> bool:
    """Import the physics stack once so the first calibration is fast."""
    from .. import simulation, analysis  # noqa: F401
    return True


def _plain(v: Any) -> Any:
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return v.item()
    except Exception:
        pass
    return v


def run_calibration(cfg_dict: Dict, seconds: float = 4.0) -> Dict:
    """Worker: physics calibration of the config. Never raises."""
    t0 = time.perf_counter()
    try:
        from ..analysis import calibration_run
        from ..config import RobotConfig
        cfg = RobotConfig.from_dict(cfg_dict)
        res = calibration_run(cfg, seconds)
        out = {k: _plain(v) for k, v in res.items() if k != "issues"}
        out["issues"] = [tuple(i) for i in res.get("issues", [])]
    except Exception as e:     # report, never crash the GUI
        out = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    out["wall_s"] = time.perf_counter() - t0
    return out


# --------------------------------------------------------------------------
# runners (GUI side)
# --------------------------------------------------------------------------
class CalibrationRunner:
    def __init__(self, out_q: "queue.Queue"):
        self.q = out_q
        self._ex = None
        self._fut = None
        self.busy = False

    def _executor(self):
        if self._ex is None:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            self._ex = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
        return self._ex

    def warm_up(self) -> None:
        try:
            self._executor().submit(_warm)
        except Exception:
            pass

    def start(self, cfg_dict: Dict, token: Any, seconds: float = 4.0) -> None:
        self.busy = True
        t0 = time.perf_counter()
        fut = self._executor().submit(run_calibration, cfg_dict, seconds)

        def done(f):
            try:
                res = f.result()
            except Exception as e:      # broken pool etc.
                res = {"error": f"{type(e).__name__}: {e}"}
                self._ex = None
            res["elapsed_s"] = time.perf_counter() - t0
            self.busy = False
            self.q.put(("calibration", token, res))
        fut.add_done_callback(done)
        self._fut = fut

    def shutdown(self) -> None:
        if self._ex is not None:
            try:
                self._ex.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._ex = None


class AutotuneRunner:
    def __init__(self, out_q: "queue.Queue"):
        self.q = out_q
        self.thread: Optional[threading.Thread] = None

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, cfg_dict: Dict, token: Any, max_evals: int = 60, workers: Optional[int] = None) -> None:
        def work():
            try:
                from ..autotune import autotune_heading_pid
                from ..config import RobotConfig
                cfg = RobotConfig.from_dict(cfg_dict)

                def cb(i, n, best):
                    self.q.put(("autotune_progress", token, {"i": i, "n": n, "best": best}))
                gains, hist = autotune_heading_pid(cfg, workers=workers, max_evals=max_evals, progress_cb=cb)
                self.q.put(("autotune", token, {"gains": gains, "history": hist}))
            except Exception as e:
                self.q.put(("autotune", token, {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}))
        self.thread = threading.Thread(target=work, name="autotune", daemon=True)
        self.thread.start()


class CompileRunner:
    def __init__(self, out_q: "queue.Queue"):
        self.q = out_q
        self.thread: Optional[threading.Thread] = None

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, config_h_path, token: Any) -> None:
        def work():
            try:
                from ..firmware_export import summarize_compile, verify_compile
                ok, log = verify_compile(config_h_path)
                self.q.put(("compile", token, {"ok": ok, "log": log, "summary": summarize_compile(log)}))
            except Exception as e:
                self.q.put(("compile", token, {"ok": False, "log": traceback.format_exc(), "summary": str(e)}))
        self.thread = threading.Thread(target=work, name="compile", daemon=True)
        self.thread.start()


def terminate_children() -> None:
    """Terminate any multiprocessing children still alive (pool workers)."""
    try:
        import multiprocessing as mp
        for p in mp.active_children():
            try:
                p.terminate()
            except Exception:
                pass
    except Exception:
        pass
