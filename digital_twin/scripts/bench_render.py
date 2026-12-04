"""Render benchmark for the Hexapod Twin view (Filament or classic).

    python scripts/bench_render.py --world arena --size 1920x1080 --quality high --frames 300
    python scripts/bench_render.py --world lab --size 2560x1600 --quality ultra --outline
    python scripts/bench_render.py --scenario terrain --size 1280x720 --quality classic --no-blit

Prints fps p50 / p5 (5th percentile = slow frames) for

* render only: ``view.render`` (scene update + Filament render + readback [+ ink]);
* render + blit: the same plus ``blit_to_surface`` into a real pygame window of
  ``--size`` and ``pygame.display.flip()``.

The robot walks (MANUAL, forward + slight turn) under a chase camera, so the
frames are representative. Physics time is excluded. Works for any scenario or
world id that ``HexapodSim`` accepts (flat/arena/terrain and registered worlds).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _dpi_aware() -> None:
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)     # per-monitor v2
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def _stats(ms):
    import numpy as np
    a = np.asarray(ms, dtype=float)
    p50, p95 = float(np.percentile(a, 50)), float(np.percentile(a, 95))
    return {"ms_p50": round(p50, 2), "ms_p95": round(p95, 2),
            "fps_p50": round(1000.0 / p50, 1), "fps_p5": round(1000.0 / p95, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", "--scenario", dest="world", default="arena",
                    help="scenario/world id (flat, arena, terrain, lab, grassland, ...)")
    ap.add_argument("--size", default="1920x1080", help="window size WxH")
    ap.add_argument("--quality", default="high", help="ultra | high | performance | classic")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--outline", action="store_true", help="enable anime ink outlines")
    ap.add_argument("--camera", default="chase", help="chase | orbit | top | cinematic | fpv")
    ap.add_argument("--no-blit", action="store_true", help="skip the pygame window part")
    ap.add_argument("--json", default="", help="also write the results to this JSON file")
    ap.add_argument("--screenshot", default="", help="save the last frame (PNG)")
    a = ap.parse_args(argv)
    W, H = (int(v) for v in a.size.lower().split("x"))

    import mujoco
    import numpy as np
    from hexapod_twin.config import RobotConfig
    from hexapod_twin.controller import Command
    from hexapod_twin.simulation import HexapodSim
    from hexapod_twin.render import CameraRig, blit_to_surface, make_view

    t0 = time.perf_counter()
    sim = HexapodSim(RobotConfig.load(), scenario=a.world)
    t_build = time.perf_counter() - t0
    ground = None
    try:   # worlds may expose a ground-height lookup
        from hexapod_twin import worlds  # noqa: F401
        spec = getattr(sim, "world_spec", None) or getattr(sim, "spec", None)
        ground = getattr(spec, "ground_height", None)
    except Exception:
        pass
    stand = Command(armed=True, pot1=200, pot2=128)
    walk = Command(armed=True, ly=70, rx=12, pot1=200, pot2=128)
    for _ in range(150):
        sim.step(stand)

    t0 = time.perf_counter()
    view = make_view(sim.model, W, H, a.quality, outline=a.outline, warmup_data=sim.data)
    t_view = time.perf_counter() - t0
    rig = CameraRig(sim.model, mode=a.camera, ground_height=ground)

    def frame():
        tel = sim.step(walk)
        cam = rig.update(1 / 60, (tel.x, tel.y, tel.z), tel.heading_world)
        return cam

    res = {"world": a.world, "size": [W, H], "quality": a.quality, "backend": view.backend,
           "render_size": list(view.render_size), "outline": bool(a.outline),
           "fallback_reason": getattr(view, "fallback_reason", None),
           "model_build_s": round(t_build, 2), "view_first_frame_s": round(t_view, 2)}
    for _ in range(a.warmup):
        view.render(sim.data, frame(), fovy=rig.fovy)
    ms = []
    for _ in range(a.frames):
        cam = frame()
        t = time.perf_counter()
        img = view.render(sim.data, cam, fovy=rig.fovy)
        ms.append((time.perf_counter() - t) * 1e3)
    res["render_only"] = _stats(ms)
    if a.outline and getattr(view, "last_timing", None):
        res["last_timing_ms"] = {k: round(float(v), 2) for k, v in view.last_timing.items()}

    if not a.no_blit:
        _dpi_aware()
        os.environ.setdefault("SDL_VIDEO_WINDOW_POS", "0,0")
        import pygame
        pygame.init()
        screen = pygame.display.set_mode((W, H), pygame.NOFRAME)
        pygame.display.set_caption("Hexapod Twin render benchmark (simulation)")
        rect = screen.get_rect()
        for _ in range(a.warmup):
            pygame.event.pump()
            blit_to_surface(view.render(sim.data, frame(), fovy=rig.fovy), screen, rect)
            pygame.display.flip()
        ms_rb, ms_b = [], []
        for _ in range(a.frames):
            pygame.event.pump()
            cam = frame()
            t = time.perf_counter()
            img = view.render(sim.data, cam, fovy=rig.fovy)
            t1 = time.perf_counter()
            blit_to_surface(img, screen, rect)
            pygame.display.flip()
            t2 = time.perf_counter()
            ms_rb.append((t2 - t) * 1e3)
            ms_b.append((t2 - t1) * 1e3)
        res["render_blit"] = _stats(ms_rb)
        res["blit_flip_only"] = _stats(ms_b)
        res["display_surface"] = {"size": list(screen.get_size()), "bitsize": screen.get_bitsize()}
        pygame.quit()

    if a.screenshot:
        from PIL import Image
        Image.fromarray(view.render(sim.data, frame(), fovy=rig.fovy, full_size=True)).save(a.screenshot)
    view.close()
    r = res["render_only"]
    print(f"world={a.world} size={W}x{H} quality={a.quality} backend={res['backend']} "
          f"render={view.render_size[0]}x{view.render_size[1]} outline={a.outline}")
    print(f"  render only   : fps p50 {r['fps_p50']:6.1f}   p5 {r['fps_p5']:6.1f}   "
          f"(ms p50 {r['ms_p50']}, p95 {r['ms_p95']})")
    if "render_blit" in res:
        rb, b = res["render_blit"], res["blit_flip_only"]
        print(f"  render + blit : fps p50 {rb['fps_p50']:6.1f}   p5 {rb['fps_p5']:6.1f}   "
              f"(blit+flip ms p50 {b['ms_p50']}, p95 {b['ms_p95']})")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
