"""Render layer tests (render-engine). GPU tests skip if Filament is unavailable."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco  # noqa: E402

from hexapod_twin._compat import ensure_py311_compat  # noqa: E402

ensure_py311_compat()
from hexapod_twin import render as R  # noqa: E402

XML = """<mujoco><visual><map znear="0.01" zfar="60"/></visual><statistic center="0 0 0.1" extent="1"/>
<asset><texture name="sky" type="skybox" builtin="gradient" rgb1="0.45 0.62 0.88" rgb2="0.85 0.9 0.97" width="64" height="384"/>
<material name="ground" rgba="0.5 0.5 0.5 1" roughness="0.9" metallic="0"/></asset>
<worldbody><light type="image" texture="sky" intensity="20000"/>
<light type="directional" dir="-0.4 0.3 -0.8" intensity="60000"/>
<geom type="plane" size="20 20 0.1" material="ground" group="2"/>
<body name="b" pos="0.3 0.2 0.3"><freejoint/><geom name="ball" type="sphere" size="0.02" rgba="1 0 1 1" contype="0" conaffinity="0"/></body>
<geom name="proxy" type="box" pos="0 0 0.3" size="0.1 0.1 0.1" rgba="0 1 0 1" group="3" contype="0" conaffinity="0"/>
</worldbody></mujoco>"""


def _model():
    m = mujoco.MjModel.from_xml_string(XML)
    m.opt.gravity[:] = 0
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_compat_idempotent():
    import collections.abc as cabc
    assert R.ensure_py311_compat() is False          # already installed or native
    assert isinstance(b"x", cabc.Buffer) and isinstance(np.zeros(2), cabc.Buffer)
    assert not isinstance(1, cabc.Buffer)


def test_presets():
    assert {"ultra", "high", "performance", "classic"} <= set(R.QUALITY_PRESETS)
    assert R.get_preset("nope").name == "high"
    assert R.QUALITY_PRESETS["classic"].backend == "classic"
    for k, v in R.ROBOT_PBR.items():
        assert 0 <= v["metallic"] <= 1 and 0 <= v["roughness"] <= 1, k


def test_projection_centre_and_behind():
    m, d = _model()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.3, 0.2, 0.3]
    cam.distance, cam.azimuth, cam.elevation = 2.0, 40.0, -20.0
    xy, vis = R.project_points(m, d, cam, 640, 480, [[0.3, 0.2, 0.3]])
    assert vis[0] and np.allclose(xy[0], [320, 240], atol=1e-6)
    g = R.gl_camera(m, d, cam)
    behind = np.asarray(g.pos) - 3 * np.asarray(g.forward)
    xy, vis = R.project_points(m, d, cam, 640, 480, [behind])
    assert not vis[0] and np.isnan(xy[0]).all()
    assert g.frustum_far >= R.DEFAULT_FAR_MIN


def test_camera_rig_modes_smooth():
    rig = R.CameraRig(None, "chase", ground_height=lambda x, y: 0.0)
    for mode in R.MODES:
        rig.set_mode(mode)
        prev = None
        for i in range(120):
            cam = rig.update(1 / 60, (0.01 * i, 0.0, 0.1), 0.2)
            eye = rig.eye_position()
            assert np.all(np.isfinite(eye))
            if mode != "top":
                assert eye[2] > 0.0
            if prev is not None and i > 2:
                assert np.linalg.norm(eye - prev) < 0.2, mode
            prev = eye
        assert cam.type == mujoco.mjtCamera.mjCAMERA_FREE
    assert rig.cycle() in R.MODES


def test_camera_ground_clamp():
    hill = lambda x, y: 0.6 if x < -0.3 else 0.0          # noqa: E731  wall of ground behind
    rig = R.CameraRig(None, "chase", ground_height=hill)
    for _ in range(90):
        rig.update(1 / 60, (0.0, 0.0, 0.1), 0.0)
    e = rig.eye_position()
    assert e[2] > hill(e[0], e[1]) + 0.04 and rig.ground_clamped


@pytest.fixture(scope="module")
def fview():
    m, d = _model()
    v = R.make_view(m, 320, 240, "ultra")
    if v.backend != "filament":
        pytest.skip(f"Filament unavailable: {getattr(v, 'fallback_reason', '')}")
    yield m, d, v
    v.close()


def test_filament_projection_matches_render(fview):
    m, d, v = fview
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.25]
    cam.distance, cam.azimuth, cam.elevation = 1.2, 70.0, -15.0
    for fovy in (None, 70.0):
        img = v.render(d, cam, fovy=fovy)
        assert img.shape == (240, 320, 3) and img.dtype == np.uint8
        xy, vis = R.project_points(m, d, cam, 320, 240, [d.geom_xpos[m.geom("ball").id]], fovy=fovy)
        x, y = int(xy[0, 0]), int(xy[0, 1])
        px = img[y, x].astype(int)
        assert vis[0] and px[0] > 120 and px[2] > 120 and px[1] < px[0] - 40, (fovy, px.tolist())


def test_filament_hides_group3_and_set_model(fview):
    m, d, v = fview
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0, 0, 0.3]
    cam.distance, cam.azimuth, cam.elevation = 1.0, 90.0, -10.0
    img = v.render(d, cam)
    c = img[120, 160].astype(int)
    assert not (c[1] > 150 and c[0] < 100), "group-3 proxy must be hidden by default"
    for _ in range(3):
        v.set_model(m)
    v.set_flags({"cg.saturation": 0.0})
    g = v.render(d, cam).astype(int)
    assert np.abs(g[..., 0] - g[..., 2]).mean() < 3            # greyscale
    v.set_flags({"cg.saturation": None})
    v.resize(200, 150)
    assert v.render(d, cam).shape == (150, 200, 3)
    v.resize(320, 240)


def test_classic_view_same_api():
    m, d = _model()
    v = R.make_view(m, 160, 120, "classic")
    assert v.backend == "classic"
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(m, cam)
    img = v.render(d, cam)
    assert img.shape == (120, 160, 3)
    v.close()
