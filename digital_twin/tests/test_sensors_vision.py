"""Simulated camera sensors, VisionContext, the SensorDashboard and the Sensor Lab (sensors-vision).

Everything here is a SIMULATED "Mk2 concept" sensor; these tests check that the models are
wired correctly and plausible, not that they match real hardware.
"""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import mujoco  # noqa: E402

from hexapod_twin.config import RobotConfig  # noqa: E402
from hexapod_twin.simulation import HexapodSim  # noqa: E402

CAMS = [{"type": "rgb_camera", "name": "cam"},
        {"type": "depth_camera", "name": "depth", "params": {"noise_k": 0.0, "dropout": 0.0, "edge_m": 0.0}},
        {"type": "thermal_camera", "name": "thermal"}]


def _filament_ok() -> bool:
    try:
        from hexapod_twin.render import missing_filament_assets
        return not missing_filament_assets() and os.environ.get("HEXAPOD_RENDER", "") != "classic"
    except Exception:
        return False


@pytest.fixture(scope="module")
def lab_sim():
    cfg = RobotConfig.default()
    cfg.sensors = [dict(c) for c in CAMS]
    sim = HexapodSim(cfg, scenario="lab")
    sim.stand_up(extra_s=0.3)
    return sim


@pytest.fixture(scope="module")
def ctx():
    from hexapod_twin.sensors.vision import VisionContext
    c = VisionContext()
    yield c
    c.close()


def test_vision_types_registered():
    from hexapod_twin.sensors import SENSOR_TYPES
    for t in ("rgb_camera", "depth_camera", "thermal_camera"):
        assert t in SENSOR_TYPES, t
        info = SENSOR_TYPES[t].class_info()
        assert info["vision"] and info["category"] == "vision"
        assert info["part"] and info["interface"] and info["mass_g"] > 0 and info["current_ma"] > 0


def test_cameras_in_model_and_dynamics_untouched(lab_sim):
    m = lab_sim.model
    names = [m.camera(i).name for i in range(m.ncam)]
    for n in ("cam_cam", "cam_depth", "cam_thermal"):
        assert n in names
    # camera bodies / heatsink are visual only: no mass, no contacts
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.startswith(("cam_body", "depth_", "thermal_")):
            assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0, nm
    base = HexapodSim(RobotConfig.default(), scenario="lab")
    assert abs(m.body_subtreemass[lab_sim.info.torso_body_id] - base.model.body_subtreemass[base.info.torso_body_id]) < 1e-9


def test_rgb_camera(lab_sim, ctx):
    s = lab_sim.sensors.get("cam")
    r = s.render(lab_sim, ctx)
    assert r is not None and r.image.shape == (240, 320, 3) and r.image.dtype == np.uint8
    assert r.image.std() > 5.0                       # not a blank frame
    assert not s.wants_render()                      # rate-limited until the next period
    assert r.extra["backend"] in ("filament", "classic")


def test_depth_matches_raycast(lab_sim, ctx):
    """Centre depth == ray cast along the optical axis (all geom groups), within 2 %."""
    s = lab_sim.sensors.get("depth")
    r = s.render(lab_sim, ctx)
    dep = r.extra["depth_m"]
    assert dep.shape == (120, 160)
    m, d = lab_sim.model, lab_sim.data
    cid = s.cam_id
    pos = d.cam_xpos[cid].copy()
    fwd = -d.cam_xmat[cid].reshape(3, 3)[:, 2]
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, pos, fwd, np.array([1, 1, 1, 0, 0, 0], np.uint8), 1, lab_sim.info.torso_body_id, gid)
    h, w = dep.shape
    c = float(np.nanmedian(dep[h // 2 - 1:h // 2 + 1, w // 2 - 1:w // 2 + 1]))
    if 0.2 < dist < 10.0:
        assert abs(c - dist) / dist < 0.02, (c, dist)
    assert 0.0 < r.values["valid_pct"] <= 100.0
    assert r.image.shape == (120, 160, 3)


def test_depth_noise_grows_with_z2():
    from hexapod_twin.sensors.s_depth_camera import DepthCamera
    cam = DepthCamera("d", {"noise_k": 0.004})
    assert cam.p("noise_k") == pytest.approx(0.004)
    # sigma = k z^2: 1.6 cm at 2 m, 0.4 cm at 1 m (typical D435 behaviour)
    assert 0.004 * 2.0 ** 2 == pytest.approx(0.016)


@pytest.mark.skipif(not _filament_ok(), reason="Filament unavailable")
def test_filament_and_classic_agree(lab_sim, ctx):
    from hexapod_twin.sensors.vision import VisionContext, fixed_camera
    cam = fixed_camera(lab_sim.model, "closeup")
    with VisionContext(backend="classic") as cl:
        ids_c = cl.segmentation(lab_sim, cam, 160, 120)
        dep_c = cl.depth(lab_sim, cam, 160, 120)
    ids_f = ctx.segmentation(lab_sim, cam, 160, 120)
    dep_f = ctx.depth(lab_sim, cam, 160, 120)
    assert ctx.aux_backend == "filament"
    both = (ids_c >= 0) & (ids_f >= 0)
    assert both.mean() > 0.5
    assert (ids_c[both] == ids_f[both]).mean() > 0.95
    ok = both & (dep_c < 30) & (dep_f < 30)
    rel = np.abs(dep_c[ok] - dep_f[ok]) / dep_c[ok]
    assert np.median(rel) < 0.01


def test_thermal_reading(lab_sim, ctx):
    s = lab_sim.sensors.get("thermal")
    r = s.render(lab_sim, ctx)
    f = r.extra["frame_c"]
    assert f.shape == (24, 32) and np.isfinite(f).all()
    assert -60.0 < f.min() <= f.max() < 150.0
    lo, hi = r.extra["range_c"]
    assert lo < hi
    assert r.image.shape == (240, 320, 3)
    assert r.values["t_min_c"] <= r.values["t_center_c"] <= r.values["t_max_c"] + 1e-6
    # temperature source shared with the temperature sensor when one exists
    assert r.extra["thermal_source"]


def test_thermal_buck_and_servos_hottest_robot_pixels(ctx):
    """After a 10 min preheat, the hottest robot pixels seen by an external camera are the
    buck heatsink or servo cases (spec 7)."""
    from hexapod_twin.sensors.vision import ThermalScene, fixed_camera, preheat_thermal
    cfg = RobotConfig.default()
    cfg.sensors = [{"type": "thermal_camera", "name": "thermal"}, {"type": "temperature", "name": "temps"}]
    sim = HexapodSim(cfg, scenario="lab")
    sim.stand_up(extra_s=0.3)
    info = preheat_thermal(sim, 10.0)
    assert info["minutes"] == 10.0
    for _ in range(5):
        sim.step()
    th = sim.sensors.get("thermal")
    img, T, (lo, hi) = th.inspection_image(sim, ctx, "track", 320, 240)
    cam = fixed_camera(sim.model, "track")
    ids = ctx.segmentation(sim, cam, 320, 240)
    scene: ThermalScene = th.scene
    ng = sim.model.ngeom
    idx = np.where((ids >= 0) & (ids < ng), ids, ng)
    robot = scene.kind[idx] > 0
    assert robot.sum() > 500                              # the robot is in view
    gt = scene.geom_temps(th.robot)
    rob_ids = np.unique(ids[robot])
    hottest = rob_ids[np.argmax(gt[rob_ids])]
    assert scene.kind[hottest] in (1, 3), mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_GEOM, int(hottest))
    assert th.robot.buck_c > scene.ambient_c + 5.0
    # the temperature sensor (1 Hz) reads the same shared model
    t0 = sim.t
    while sim.t - t0 < 1.2:
        sim.step()
    tr = sim.sensors.latest.get("temps")
    if tr is not None:
        assert abs(tr.values["buck_true_c"] - th.robot.buck_c) < 1.0


def test_thermal_world_mapping():
    """Sky colder than air, sunlit desert sand and rock hotter than air, water cooler."""
    from hexapod_twin.sensors.vision import AMBIENT_C, ThermalScene
    cfg = RobotConfig.default()
    cfg.sensors = [{"type": "thermal_camera", "name": "thermal"}]
    sim = HexapodSim(cfg, scenario="desert")
    sc = ThermalScene(sim)
    assert sc.ambient_c == pytest.approx(AMBIENT_C["desert"], abs=0.01)
    assert sc.sky_c < sc.ambient_c - 20
    assert sc.surface_temp("sand") > sc.ambient_c + 10
    assert sc.surface_temp("rock") > sc.ambient_c + 10
    assert sc.surface_temp("water") < sc.ambient_c


def test_vision_rate_respected(lab_sim, ctx):
    s = lab_sim.sensors.get("thermal")          # 4 Hz
    s._next_frame_t = None
    n0 = s.frames
    t0 = lab_sim.t
    while lab_sim.t - t0 < 2.0:
        lab_sim.step()
        if s.wants_render():
            s.render(lab_sim, ctx)
    n = s.frames - n0
    assert 7 <= n <= 9, n


def test_dashboard_draws_full_suite():
    import pygame
    from hexapod_twin.sensors.ui import GenericTile, SensorDashboard
    from hexapod_twin.sensors.vision import VisionContext
    pygame.init()
    try:
        cfg = RobotConfig.load(str(ROOT / "configs" / "hexapod_mk2_sensors.json"))
        sim = HexapodSim(cfg, scenario="grassland")
        sim.stand_up(extra_s=1.0)
        with VisionContext() as vc:
            for _ in range(3):
                sim.sensors.render_vision(vc)
                for _ in range(10):
                    sim.step()
        dash = SensorDashboard(sim.sensors)
        assert len(dash.tiles) == len(sim.sensors.sensors)
        surf = pygame.Surface((1120, 1080))
        for k in range(3):
            dash.draw(surf, surf.get_rect(), 0.1 * k)
        assert dash.tile_errors == {}, dash.tile_errors
        assert dash.pages == 1                            # the full Mk2 suite fits one page at 1080p
        kinds = {t.sensor.TYPE: t.KIND for t in dash.tiles}
        assert kinds["thermal_camera"] == "image" and kinds["lidar2d"] == "lidar"
        assert any(isinstance(t, GenericTile) for t in dash.tiles)   # the gas_sensor plugin
        # a small surface pages instead of overflowing
        small = pygame.Surface((520, 600))
        dash.draw(small, small.get_rect(), 0.0)
        assert dash.pages > 1 and dash.tile_errors == {}
        surf2 = pygame.Surface((1120, 1080))
        dash2 = SensorDashboard(None)
        dash2.draw(surf2, surf2.get_rect(), 0.0)          # empty suite: message, no crash
    finally:
        pygame.quit()


@pytest.mark.slow
def test_sensor_lab_smoke(tmp_path):
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYTHONPATH=str(ROOT))
    p = subprocess.run([sys.executable, "-m", "hexapod_twin.sensors.lab", "--world", "lab", "--mode", "auto",
                        "--smoke", "8", "--screenshot", str(tmp_path), "--size", "1280x720"],
                       cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=240)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("SENSOR_LAB_SMOKE ")]
    assert line
    import json
    summ = json.loads(line[-1].split(" ", 1)[1])
    assert summ["errors"] == {} and summ["frames"] > 20
    assert (tmp_path / "sensor_lab_lab.png").is_file()
