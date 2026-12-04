"""``python -m hexapod_twin`` (and the frozen ``TwinForge.exe``) -> the TwinForge app.

See :mod:`hexapod_twin.app.main` for the arguments (``--studio``, ``--sensor-lab``,
``--world``, ``--project``, ``--smoke`` ...). The package keeps its internal name
``hexapod_twin``; the product is TwinForge (:mod:`hexapod_twin.branding`).
"""
import multiprocessing
import sys

if __name__ == "__main__":
    # Studio auto-tune uses 'spawn' worker processes: in a frozen exe they re-launch the exe,
    # and freeze_support() lets them run the worker instead of opening another app window.
    multiprocessing.freeze_support()
    from hexapod_twin.app.main import main
    sys.exit(main())
