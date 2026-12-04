"""Render thumbnails, hero shots and QA views of the sandbox worlds (Filament PBR).

    python scripts/render_worlds.py --all                # thumbs + heroes for every world
    python scripts/render_worlds.py --world grassland --qa
    python scripts/render_worlds.py --world lab --qa --rebuild   # regenerate the world cache first

Outputs:
    hexapod_twin/app/assets/thumbs/<id>.jpg     640 x 360 menu thumbnail
    results/worlds/<id>.png                     1920 x 1080 hero shot (robot standing, ~4 s armed)
    results/worlds/qa/<id>_{chase,wide,top,sky}.png QA views (with --qa)
    results/worlds/qa/<id>_stats.json           build time, geom counts, slope stats

Everything rendered is a simulation of the robot in a simulated environment.
Uses hexapod_twin.render.make_view when available, else the raw Filament recipe.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from hexapod_twin._compat import ensure_py311_compat  # noqa: E402

ensure_py311_compat()
import mujoco  # noqa: E402

from hexapod_twin import worlds  # noqa: E402
from hexapod_twin.config import RobotConfig  # noqa: E402
from hexapod_twin.controller import Command  # noqa: E402
from hexapod_twin.simulation import HexapodSim  # noqa: E402

THUMBS = ROOT / "hexapod_twin" / "app" / "assets" / "thumbs"
OUT = ROOT / "results" / "worlds"


class RawFilament:
    """Minimal offscreen Filament renderer (SPEC_V2 section 1 recipe)."""

    def __init__(self, model, W, H):
        from mujoco import mjrf
        from mujoco.rendering.filament import model_scene, renderer
        self._renderer_mod = renderer
        self.m = model
        self.ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
        self.r = renderer.Renderer(self.ctx)
        self.ms = model_scene.ModelScene(self.ctx, model, self.r.scene("scn"))
        self.px = np.empty((H, W, 3), np.uint8)
        self.r.target("out", self.px)
        self.scn = mujoco.MjvScene(model, 2000)
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        self.pert = mujoco.MjvPerturb()
        self.backend = "filament-raw"

    def render(self, data, cam, fovy=None):
        self.ms.update(data)
        mujoco.mjv_updateScene(self.m, data, self.opt, self.pert, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        self.r.render([self._renderer_mod.View(scene="scn", target="out", camera=self.scn.camera[0])])
        return self.px.copy()

    def close(self):
        pass


def make_renderer(model, W, H, raw=False):
    if not raw:
        try:
            from hexapod_twin.render import make_view
            v = make_view(model, W, H, quality="ultra")
            if v.backend == "filament":
                return v
            v.close()
        except Exception as e:  # render package missing or broken -> raw recipe
            print("make_view unavailable:", type(e).__name__, e)
    return RawFilament(model, W, H)


def free_cam(lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def standing_sim(world_id, cfg, seconds=4.0):
    sim = HexapodSim(cfg, scenario=world_id)
    cmd = Command(armed=True, pot1=128, pot2=128)
    for _ in range(int(seconds / cfg.control_dt)):
        sim.step(cmd)
    return sim


def save(img, path, size=None, quality=92):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(img)
    if size:
        im = im.resize(size, Image.LANCZOS)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        im.save(path, quality=quality)
    else:
        im.save(path)


def render_world(world_id, qa=False, raw=False, rebuild=False, hero=True):
    cfg = RobotConfig.load()
    if rebuild:
        from hexapod_twin.worlds.cache import clear_world_cache
        clear_world_cache(world_id)
        worlds.refresh()
    t0 = time.perf_counter()
    spec = worlds.build(world_id, cfg)
    t_spec = time.perf_counter() - t0
    sim = standing_sim(world_id, cfg)
    m, d = sim.model, sim.data
    p = d.xpos[sim.info.torso_body_id].copy()
    yaw = math.degrees(math.atan2(d.xmat[sim.info.torso_body_id][3], d.xmat[sim.info.torso_body_id][0]))
    hc = dict(distance=1.25, azimuth=145.0, elevation=-14.0, lookat_z=0.1)
    hc.update(spec.hero_camera or {})
    stats = {"world": world_id, "spec_s": round(t_spec, 3), "ngeom": int(m.ngeom), "nmesh": int(m.nmesh),
             "nmeshvert": int(m.nmeshvert), "ntex": int(m.ntex), **spec.stats}
    W, H = 1920, 1080
    view = make_renderer(m, W, H, raw)
    stats["backend"] = getattr(view, "backend", "?")
    look = (p[0], p[1], p[2] - 0.12 + hc["lookat_z"])
    shots = {}
    if hero:
        cam = free_cam(look, hc["distance"], yaw + hc["azimuth"], hc["elevation"])
        img = view.render(d, cam)
        shots["hero"] = img
        save(img, OUT / f"{world_id}.png")
        save(img, THUMBS / f"{world_id}.jpg", size=(640, 360), quality=90)
    if qa:
        qa_cams = {
            "chase": free_cam(look, 0.85, yaw + 180.0 + 20.0, -20.0),
            "wide": free_cam((p[0], p[1], p[2] + 0.4), hc.get("wide_distance", 11.0), yaw + 160.0, -16.0),
            # indoor worlds give top_distance below their ceiling (+ a wider top_fovy / top_lookat)
            "top": free_cam((*hc.get("top_lookat", (p[0], p[1])), p[2] if "top_lookat" not in hc else 0.0),
                            hc.get("top_distance", 34.0), 90.0, -89.0),
            "sky": free_cam((p[0], p[1], p[2] + 1.0), 3.0, yaw + 200.0, 8.0),
        }
        for k, cam in qa_cams.items():
            t1 = time.perf_counter()
            img = view.render(d, cam, fovy=hc.get("top_fovy")) if k == "top" else view.render(d, cam)
            stats[f"t_{k}_ms"] = round((time.perf_counter() - t1) * 1000, 1)
            save(img, OUT / "qa" / f"{world_id}_{k}.png")
        (OUT / "qa").mkdir(parents=True, exist_ok=True)
        (OUT / "qa" / f"{world_id}_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    try:
        view.close()
    except Exception:
        pass
    print(json.dumps(stats))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", action="append", help="world id (repeatable)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--qa", action="store_true", help="also render chase/wide/top QA views")
    ap.add_argument("--raw", action="store_true", help="use the raw Filament recipe, not render.make_view")
    ap.add_argument("--rebuild", action="store_true", help="clear the world cache first")
    a = ap.parse_args(argv)
    ids = worlds.ids() if a.all or not a.world else a.world
    if worlds.errors():
        for k, v in worlds.errors().items():
            print(f"WARNING world module {k} failed to load:\n{v}")
    for wid in ids:
        render_world(wid, qa=a.qa, raw=a.raw, rebuild=a.rebuild)
    return 0


if __name__ == "__main__":
    sys.exit(main())
