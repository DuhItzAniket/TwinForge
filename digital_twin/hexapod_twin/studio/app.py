"""Entry point of TwinForge Studio.

    python -m hexapod_twin.studio.app                      # interactive
    python -m hexapod_twin.studio.app --hardware           # open in the Hardware & Sensors view
    python -m hexapod_twin.studio.app --smoke              # self-test: calibrate, hardware, export, close
    python -m hexapod_twin.studio.app --smoke --launch-smoke 6      # ... and Simulate for 6 s
    python -m hexapod_twin.studio.app --smoke --launch-lab-smoke 6  # ... and the Sensor Lab for 6 s
    python -m hexapod_twin.studio.app --screenshot DIR     # scripted tour, saves studio_*.png, closes
    python -m hexapod_twin.studio.app --smoke --screenshot shot.png

This module is deliberately light (no GUI imports at module level): the
calibration and auto-tune worker processes are started with 'spawn' and
re-import the main module.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

if __package__ in (None, ""):          # run as a plain script: make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _studio_name() -> str:
    try:
        from hexapod_twin.branding import STUDIO_NAME
        return STUDIO_NAME
    except Exception:
        return "TwinForge Studio"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="hexapod_twin.studio.app", description=_studio_name())
    ap.add_argument("--config", help="robot JSON to open (default: configs/hexapod_default.json)")
    ap.add_argument("--smoke", action="store_true",
                    help="self-test: calibrate, hardware view + actuator / systems switches, export Config.h "
                         "(+compile check) and MJCF, then close")
    ap.add_argument("--screenshot", metavar="PNG_OR_DIR",
                    help="a .png path: screenshot of the main view after Calibrate; a directory: scripted tour "
                         "saving studio_main / studio_systems / studio_hardware_tab / hardware_validation / "
                         "studio_octopod / studio_quad_2dof_warnings / studio_autotune.png")
    ap.add_argument("--launch-smoke", type=float, default=0.0, metavar="SECONDS",
                    help="with --smoke: also Simulate (the app) with --smoke SECONDS and check it exits cleanly")
    ap.add_argument("--launch-lab-smoke", type=float, default=0.0, metavar="SECONDS",
                    help="with --smoke: also open the Sensor Lab with --smoke SECONDS and check it exits cleanly")
    ap.add_argument("--hardware", action="store_true", help="start in the Hardware & Sensors view")
    ap.add_argument("--smoke-autotune", action="store_true", help="with --smoke: also run the auto-tune")
    ap.add_argument("--autotune-evals", type=int, default=60, help="auto-tune evaluations (default 60)")
    ap.add_argument("--timeout", type=float, default=600.0, help="hard time limit for --smoke/--screenshot runs")
    ap.add_argument("--no-zoom", action="store_true", help="do not maximise the window")
    ap.add_argument("--ui-scale", type=float, default=0.0, metavar="F",
                    help="scale the whole UI by F (e.g. 0.8 = smaller). Default: automatic fit to the screen")
    return ap.parse_args(argv)


def _dpi_aware():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def main(argv=None) -> int:
    args = parse_args(argv)
    _dpi_aware()
    from hexapod_twin.studio.gui import StudioApp, SCREEN_DIR
    from hexapod_twin.studio.jobs import terminate_children
    from hexapod_twin.studio import tour as tour_mod

    scripted = bool(args.smoke or args.screenshot)
    if args.launch_smoke and not args.smoke:
        args.launch_smoke = 0.0
    if args.launch_lab_smoke and not args.smoke:
        args.launch_lab_smoke = 0.0
    watchdog = None
    if scripted:
        def _kill():
            print(f"[studio] watchdog: still running after {args.timeout:.0f} s, aborting", flush=True)
            terminate_children()
            os._exit(3)
        watchdog = threading.Timer(args.timeout, _kill)
        watchdog.daemon = True
        watchdog.start()

    app = StudioApp(args)
    if args.hardware and not scripted:
        app.after(300, lambda: app.show_view("hardware"))
    tr = None
    if scripted:
        shot = args.screenshot
        launch, lab = bool(args.launch_smoke), bool(args.launch_lab_smoke)
        if shot and not str(shot).lower().endswith(".png") and not args.smoke:
            steps = tour_mod.screenshot_tour(app, Path(shot))
        elif shot and not str(shot).lower().endswith(".png"):
            steps = tour_mod.screenshot_tour(app, Path(shot)) + tour_mod.smoke_tour(
                app, None, launch, args.smoke_autotune, lab)[1:]
        else:
            steps = tour_mod.smoke_tour(app, shot, launch, args.smoke_autotune, lab) if args.smoke \
                else [("sleep", 0.8), ("do", app.on_calibrate),
                      ("wait", lambda: tour_mod._cal_done(app), 0.8, 90), ("shot", Path(shot))]
        tr = tour_mod.Tour(app, steps, on_done=app.on_close)
        tr.start(1500)
    try:
        app.mainloop()
    finally:
        terminate_children()
        if watchdog is not None:
            watchdog.cancel()
    if scripted:
        log = dict(app.smoke_log)
        log["tour_failures"] = tr.failed if tr else []
        ok = not log["tour_failures"] and not log.get("dialog_errors")
        if args.smoke:
            ok = ok and log.get("calibration", {}).get("ok", False)
            ch = log.get("config_h", {})
            ok = ok and ch.get("compile_ok", True)
            ok = ok and log.get("validation_rejects_text", False) and log.get("edit_applied", False)
            ok = ok and log.get("hardware", {}).get("ok", False)
            if args.launch_smoke:
                ok = ok and log.get("launch", {}).get("returncode") == 0
            if args.launch_lab_smoke:
                ok = ok and log.get("sensor_lab", {}).get("returncode") == 0
            if args.smoke_autotune:
                ok = ok and log.get("autotune", {}).get("ok", False)
        log["ok"] = bool(ok)
        print("[studio] smoke summary: " + json.dumps(log, default=str), flush=True)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
