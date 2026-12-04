"""Functional tests for every registered world (SPEC_V2 sections 3 and 9).

Parametrised over ``hexapod_twin.worlds.ids()``, so new ``worlds/w_*.py`` modules are
tested automatically. Run one world:  pytest tests/test_worlds.py -k grassland
The 90 s AUTO run is marked ``slow`` (pytest -m slow tests/test_worlds.py).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402

from hexapod_twin import worlds  # noqa: E402
from hexapod_twin.config import RobotConfig  # noqa: E402
from hexapod_twin.controller import S_ACTIVE, Command  # noqa: E402
from hexapod_twin.model_builder import build_model  # noqa: E402
from hexapod_twin.simulation import HexapodSim, policies  # noqa: E402
from hexapod_twin.worlds import AMBIENTS, SURFACES  # noqa: E402

IDS = worlds.ids()
OUTDOOR_MAX_SLOPE = 8.0


@pytest.fixture(scope="module")
def cfg():
    return RobotConfig.load()


def test_registry_loads_cleanly():
    assert not worlds.errors(), worlds.errors()
    assert "lab" in IDS and "grassland" in IDS
    infos = worlds.list_worlds()
    assert [w.order for w in infos] == sorted(w.order for w in infos)
    for w in infos:
        assert w.title and w.tagline and "imulat" in w.description   # labelled as simulation


@pytest.mark.parametrize("wid", IDS)
def test_world_builds_and_cached_rebuild_is_fast(wid, cfg):
    m, info = build_model(cfg, wid)               # first build may generate the cache
    assert info.world_id == wid and info.floor_geom_ids
    worlds.refresh()                              # drop the in-process memo: disk cache only
    t0 = time.perf_counter()
    m2, info2 = build_model(cfg, wid)
    dt = time.perf_counter() - t0
    # The design target is < 1.5 s (typically 0.05-1.1 s, see VERIFICATION_V2 section 3), but the
    # measurement is wall-clock and flaked under load (parallel test runs, renders, AV scans).
    # 3.0 s still catches a broken cache (an uncached rebuild takes 5-20 s) without flaking.
    assert dt < 3.0, f"cached build+compile took {dt:.2f} s"
    assert m2.ngeom == m.ngeom


@pytest.mark.parametrize("wid", IDS)
def test_world_spec_contract(wid, cfg):
    spec = worlds.build(wid, cfg)
    assert spec.id == wid
    assert spec.ambient in AMBIENTS
    assert 1.5 <= spec.bounds_radius <= 14.0
    sx, sy, _ = spec.spawn
    # spawn clearing: flat within +-3 mm over r <= 1.2 m
    for r in np.linspace(0, 1.2, 7):
        for a in np.linspace(0, 2 * math.pi, 13):
            z = spec.ground_height(sx + r * math.cos(a), sy + r * math.sin(a))
            assert abs(z) <= 0.003, (r, a, z)
    # surfaces from the same masks as the textures
    rng = np.random.default_rng(0)
    for _ in range(200):
        x, y = rng.uniform(-spec.bounds_radius, spec.bounds_radius, 2)
        assert spec.surface_at(float(x), float(y)) in SURFACES
    m, info = build_model(cfg, wid)
    for g in info.obstacle_geom_ids + info.wall_geom_ids:
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        assert spec.geom_surface(nm) in SURFACES, nm
    for item in spec.minimap:
        assert item[0] in ("tree", "rock", "wall", "water", "cactus", "box") and len(item) >= 4
    # slopes inside the walkable area (outdoor worlds report it in stats)
    assert spec.stats.get("max_slope_bounds_deg", 0.0) <= OUTDOOR_MAX_SLOPE


@pytest.mark.parametrize("wid", IDS)
def test_geom_groups(wid, cfg):
    """Robot never in group 0; ground never in group 0; decor never collides."""
    m, info = build_model(cfg, wid)
    for g in info.robot_geom_ids:
        assert m.geom_group[g] != 0
    for g in info.floor_geom_ids:
        assert m.geom_group[g] != 0, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    for g in info.world_geom_ids:
        if m.geom_group[g] == 1:
            assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
    assert m.ngeom < 3000


@pytest.mark.parametrize("wid", IDS)
def test_ir_never_hits_terrain_in_clearing(wid, cfg):
    sim = HexapodSim(cfg, scenario=wid)
    sim.stand_up()
    m, d, info = sim.model, sim.data, sim.info
    z_ir = float(np.mean([d.site_xpos[s][2] for s in info.ir_site_id]))
    sx, sy, _ = sim.world.spawn
    gid = np.zeros(1, np.int32)
    floors = set(info.floor_geom_ids)
    grp = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    for r in (0.0, 0.6, 1.2):
        for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            p = np.array([sx + r * math.cos(a), sy + r * math.sin(a), z_ir])
            for b in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                for tilt in (-0.15, 0.0, 0.15):             # +-8.6 deg body pitch/roll
                    v = np.array([math.cos(b), math.sin(b), tilt])
                    v /= np.linalg.norm(v)
                    dist = mujoco.mj_ray(m, d, p, v, grp, 1, info.torso_body_id, gid)
                    if dist >= 0:
                        assert int(gid[0]) not in floors
    # and the live sensors see nothing while standing in the clearing
    tel = sim.step(Command(armed=True, pot1=128, pot2=128))
    assert not tel.irL_raw and not tel.irR_raw


@pytest.mark.parametrize("wid", IDS)
def test_boots_stands_and_walks(wid, cfg):
    sim = HexapodSim(cfg, scenario=wid)
    t0 = sim.t
    sim.stand_up(timeout_s=6.0, extra_s=0.0)
    assert sim.last_tel.state_id == S_ACTIVE and sim.t - t0 <= 6.0 + 1e-6
    x0, y0 = sim.last_tel.x, sim.last_tel.y
    w0 = time.perf_counter()
    log = sim.run(10.0, lambda t, tel: Command(ly=100, pot1=255, pot2=128, armed=True))
    rtf = 10.0 / (time.perf_counter() - w0)
    dist = math.hypot(log.x[-1] - x0, log.y[-1] - y0)
    assert dist >= 0.5, dist
    assert not log.torso_ground_contact.any()
    assert rtf >= 8.0, f"headless RTF {rtf:.1f}x"


@pytest.mark.slow
@pytest.mark.parametrize("wid", IDS)
def test_auto_90s(wid, cfg):
    sim = HexapodSim(cfg, scenario=wid)
    log = sim.run(90.0, policies.autonomous())
    assert log.path_len[-1] >= 2.0, log.path_len[-1]
    assert np.max(np.abs(log.roll_true)) < 35 and np.max(np.abs(log.pitch_true)) < 35
    assert log.contact_episodes[-1] <= 3, log.contact_episodes[-1]
    assert sim.controller.manoeuvres >= 1, "AUTO never met an obstacle (no IR manoeuvre in 90 s)"
    r = np.hypot(log.x - sim.world.spawn[0], log.y - sim.world.spawn[1])
    assert r.max() <= sim.world.bounds_radius + 1.5


@pytest.mark.parametrize("wid", IDS)
def test_obstacle_ahead_of_auto_heading(wid, cfg):
    """Every world puts an IR-visible obstacle on the spawn heading (2-4 m ahead, within 0.6 m of
    the line), so AUTO shows IR avoidance within about 40 s instead of walking into empty space."""
    spec = worlds.build(wid, cfg)
    sx, sy, yaw = spec.spawn
    m, info = build_model(cfg, wid)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c, s = math.cos(yaw), math.sin(yaw)
    ahead = []
    for g in info.obstacle_geom_ids + info.wall_geom_ids:
        dx, dy = d.geom_xpos[g][0] - sx, d.geom_xpos[g][1] - sy
        a, lat = dx * c + dy * s, -dx * s + dy * c
        if 0.5 <= a <= 4.0 and abs(lat) <= 0.6 + (2.5 if g in info.wall_geom_ids else 0.0):
            ahead.append(a)
    assert ahead, f"{wid}: nothing IR-visible ahead of the spawn heading"
