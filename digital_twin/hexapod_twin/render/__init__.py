"""Rendering layer: Filament PBR view with classic fallback, camera rigs, projection.

    from hexapod_twin.render import make_view, CameraRig, project_points, QUALITY_PRESETS
    view = make_view(model, 1920, 1080, quality="high")     # view.backend: "filament"|"classic"
    rig = CameraRig(model, mode="chase", ground_height=spec.ground_height)
    cam = rig.update(dt, robot_xyz, robot_yaw, inputs)
    img = view.render(data, cam, fovy=rig.fovy)               # (rh, rw, 3) uint8, top-down
    blit_to_surface(img, screen, screen.get_rect())
    xy, visible = project_points(model, data, cam, W, H, pts, fovy=rig.fovy)

Importing this package installs the Python 3.11 ``collections.abc.Buffer`` shim that
MuJoCo's Filament bindings need (see ``hexapod_twin._compat``). Filament specifics
(asset lookup, groups, flags, depth, camera) are documented in ``view.py``.
"""
from .._compat import ensure_py311_compat

ensure_py311_compat()

from .camera import MODE_LABELS, MODES, CameraRig, smooth_damp  # noqa: E402
from .outline import OutlineStyle  # noqa: E402
from .project import DEFAULT_FAR_MIN, gl_camera, project_points, project_segment  # noqa: E402
from .quality import QUALITY_PRESETS, ROBOT_PBR, QualityPreset, get_preset  # noqa: E402
from .view import (ClassicView, FilamentView, blit_to_surface, filament_assets_dir,  # noqa: E402
                   filament_selftest, make_view, missing_filament_assets, model_flags)

__all__ = [
    "make_view", "FilamentView", "ClassicView", "blit_to_surface", "CameraRig", "MODES",
    "MODE_LABELS", "smooth_damp", "project_points", "project_segment", "gl_camera",
    "DEFAULT_FAR_MIN", "QUALITY_PRESETS", "QualityPreset", "get_preset", "ROBOT_PBR",
    "OutlineStyle", "filament_assets_dir", "missing_filament_assets", "filament_selftest",
    "model_flags", "ensure_py311_compat",
]
