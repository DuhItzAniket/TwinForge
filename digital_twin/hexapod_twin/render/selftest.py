"""Child-process Filament self-test (see :func:`hexapod_twin.render.view.filament_selftest`).

Run as ``python -m hexapod_twin.render.selftest``. In a frozen app, main() should call
:func:`main` when ``--render-selftest`` is on the command line, then exit with its
return code. Prints ``FILAMENT_OK <ms>`` on success.
"""
from __future__ import annotations

import sys
import time


def main() -> int:
    t0 = time.perf_counter()
    try:
        from hexapod_twin._compat import ensure_py311_compat
        ensure_py311_compat()
        import mujoco
        import numpy as np
        from hexapod_twin.render.view import FilamentView, missing_filament_assets
        miss = missing_filament_assets()
        if miss:
            print("FILAMENT_FAIL assets missing:", miss)
            return 2
        xml = """<mujoco><asset><texture name="sky" type="skybox" builtin="gradient"
        rgb1="0.4 0.6 0.9" rgb2="0.9 0.9 1" width="32" height="192"/>
        <material name="m" rgba="1 0.2 0.1 1" roughness="0.5" metallic="0"/></asset>
        <worldbody><light type="image" texture="sky" intensity="20000"/>
        <light type="directional" dir="0 0 -1" intensity="50000"/>
        <geom type="sphere" size="0.5" material="m"/></worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        v = FilamentView(m, 96, 64, "ultra")
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(m, cam)
        img = v.render(d, cam)
        ok = img.shape == (64, 96, 3) and float(img[32, 48, 0]) > float(img[32, 48, 2])
        v.close()
        if not ok:
            print("FILAMENT_FAIL bad image", img.shape, img[32, 48].tolist())
            return 3
        print(f"FILAMENT_OK {(time.perf_counter() - t0) * 1e3:.0f}")
        return 0
    except Exception as e:  # pragma: no cover - reported to the parent
        print("FILAMENT_FAIL", type(e).__name__, e)
        return 4


if __name__ == "__main__":
    sys.exit(main())
