"""Frozen entry point of TwinForge.exe (PyInstaller script).

Same as ``python -m hexapod_twin`` plus two frozen-only dispatches:

* ``multiprocessing.freeze_support()``: Studio auto-tune 'spawn' workers re-launch the
  exe; this makes them run the worker instead of opening another app window.
* ``--render-selftest``: :func:`hexapod_twin.render.view.filament_selftest` runs
  ``<exe> --render-selftest`` in a child process when frozen.
"""
import multiprocessing
import sys


def _run() -> int:
    multiprocessing.freeze_support()
    if "--render-selftest" in sys.argv[1:]:
        from hexapod_twin.render.selftest import main as selftest_main
        sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a != "--render-selftest"]
        try:
            return int(selftest_main() or 0)
        except SystemExit as e:
            return int(e.code or 0)
    from hexapod_twin.app.main import main
    return int(main() or 0)


if __name__ == "__main__":
    sys.exit(_run())
