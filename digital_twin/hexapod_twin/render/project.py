"""World -> pixel projection that matches the rendered frustum exactly.

Both the Filament and the classic view render a free/fixed ``MjvCamera`` through
:func:`gl_camera`, which wraps ``mujoco.mjv_camera2GLCamera``. That function
returns the *mono* camera: the midpoint of the two stereo eyes that
``mjv_updateScene`` writes to ``scn.camera[0]`` / ``scn.camera[1]``. Those two eyes
are offset by +-``model.vis.global_.ipd``/2 (34 mm by default) along the camera's
right vector, and the classic ``mjr_render`` averages them in mono mode. The
frustum (near, far, top, bottom, center, width) is identical in all three.
Rendering Filament with ``scn.camera[0]`` directly (as in the first spike recipe)
therefore shifts the image by 34 mm, which is visible next to a 0.3 m robot, so we
never do that.

Projection (verified numerically against Filament renders, see the render-engine
report): with ``f``/``u`` the camera forward/up vectors and ``r = f x u``,

    x_n = near * (p-pos).r / (p-pos).f      y_n = near * (p-pos).u / (p-pos).f
    half_w = frustum_width/2 if frustum_width > 0 else (top-bottom)/2 * W/H
    px = (x_n - (center - half_w)) / (2*half_w) * W
    py = (top - y_n) / (top - bottom) * H          (row 0 = top of the image)

Pixel centres are at ``+0.5``; the returned coordinates are continuous, so pixel
``(i, j)`` covers ``[j, j+1) x [i, i+1)``.
"""
from __future__ import annotations

from typing import Optional, Tuple

import mujoco
import numpy as np

# Worlds put backdrops up to 150 m away. Filament honours frustum_far exactly
# (geometry beyond it is clipped), while model_builder's default <map zfar="60">
# times stat.extent (1.0) would clip them. The views therefore never use a far
# plane closer than this. Depth precision is not a concern: Filament uses a
# reversed-Z float depth buffer.
DEFAULT_FAR_MIN = 400.0


def gl_camera(model: mujoco.MjModel, data: mujoco.MjData, cam: mujoco.MjvCamera, *,
              fovy: Optional[float] = None, far_min: float = DEFAULT_FAR_MIN,
              near: Optional[float] = None) -> mujoco.MjvGLCamera:
    """The mono GL camera used for rendering *and* for :func:`project_points`.

    fovy (degrees) overrides the vertical field of view of a free camera (the
    model value is ``model.vis.global_.fovy``); far_min raises the far plane;
    near overrides the near plane (metres).
    """
    g = mujoco.mjv_camera2GLCamera(model, data, cam)
    if near is not None and near > 0:
        scale = near / max(g.frustum_near, 1e-9)
        g.frustum_top *= scale
        g.frustum_bottom *= scale
        g.frustum_center *= scale
        g.frustum_width *= scale
        g.frustum_near = near
    if fovy is not None and fovy > 1.0 and not g.orthographic:
        half = g.frustum_near * np.tan(np.radians(min(float(fovy), 170.0)) / 2.0)
        mid = 0.5 * (g.frustum_top + g.frustum_bottom)
        g.frustum_top = mid + half
        g.frustum_bottom = mid - half
    if far_min and g.frustum_far < far_min:
        g.frustum_far = float(far_min)
    return g


def _proj(g, w: int, h: int, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = np.asarray(g.pos, dtype=np.float64)
    f = np.asarray(g.forward, dtype=np.float64)
    up = np.asarray(g.up, dtype=np.float64)
    right = np.cross(f, up)
    v = pts - pos
    z = v @ f
    t, b = float(g.frustum_top), float(g.frustum_bottom)
    if g.frustum_width > 0:
        hw = 0.5 * float(g.frustum_width)
    else:
        hw = 0.5 * (t - b) * (w / float(h))
    c = float(g.frustum_center)
    if g.orthographic:
        xn = v @ right
        yn = v @ up
    else:
        zz = np.where(np.abs(z) < 1e-9, 1e-9, z)
        n = float(g.frustum_near)
        xn = (v @ right) / zz * n
        yn = (v @ up) / zz * n
    px = (xn - (c - hw)) / (2.0 * hw) * w
    py = (t - yn) / (t - b) * h
    return px, py, z


def project_points(model: mujoco.MjModel, data: mujoco.MjData, cam: mujoco.MjvCamera,
                   w: int, h: int, pts_world, *, fovy: Optional[float] = None,
                   far_min: float = DEFAULT_FAR_MIN, glcam=None):
    """Project world points to pixel coordinates of a ``w x h`` image.

    Returns ``(xy, visible)``: ``xy`` float (N, 2) pixel coordinates (x right,
    y down, origin at the top-left corner of the image) and ``visible`` bool (N,):
    in front of the near plane, before the far plane and inside the image.
    Points behind the camera get NaN coordinates.

    Pass the same ``fovy`` you passed to ``view.render`` (or the ready-made
    ``glcam``). ``w, h`` are the size you display the image at; the projection
    only depends on the aspect ratio, so it works for any render scale.
    """
    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    g = glcam if glcam is not None else gl_camera(model, data, cam, fovy=fovy, far_min=far_min)
    px, py, z = _proj(g, int(w), int(h), pts)
    front = (z > g.frustum_near) & (z < g.frustum_far)
    xy = np.stack([px, py], axis=1)
    xy[~front] = np.nan
    with np.errstate(invalid="ignore"):
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    return xy, front & inside


def project_segment(model, data, cam, w, h, p0, p1, *, fovy=None, far_min=DEFAULT_FAR_MIN,
                    glcam=None):
    """Project a 3D segment, clipped against the near plane.

    Returns ``((x0, y0), (x1, y1))`` in pixels, or ``None`` if the whole segment is
    behind the camera. Use this for IR beams/trails that can pass behind the camera
    (FPV), where projecting the raw end point would flip it across the screen.
    """
    g = glcam if glcam is not None else gl_camera(model, data, cam, fovy=fovy, far_min=far_min)
    f = np.asarray(g.forward, dtype=np.float64)
    pos = np.asarray(g.pos, dtype=np.float64)
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    za, zb = (a - pos) @ f, (b - pos) @ f
    zn = g.frustum_near * 1.01
    if za < zn and zb < zn:
        return None
    if za < zn:
        a = a + (b - a) * (zn - za) / (zb - za)
    elif zb < zn:
        b = b + (a - b) * (zn - zb) / (za - zb)
    px, py, _ = _proj(g, int(w), int(h), np.stack([a, b]))
    return (float(px[0]), float(py[0])), (float(px[1]), float(py[1]))
