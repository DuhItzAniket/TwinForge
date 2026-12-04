"""Quality presets, runtime Filament flag overrides and robot PBR recommendations.

A preset controls three things:

* ``backend``: ``"filament"`` (PBR, MuJoCo 4 Filament) or ``"classic"`` (OpenGL 1.5
  ``mujoco.Renderer``).
* ``scale``: render-resolution scale. The view renders at ``round(w*scale) x
  round(h*scale)`` and :func:`hexapod_twin.render.blit_to_surface` smooth-scales the
  image to the window (on the CPU, so only "performance" uses it: for a GPU-bound
  machine).
* Per-request Filament switches (``shadows``, ``post_processing``, ``reflections``,
  ``skybox``, ``haze``) plus ``flags``: ``filament.*`` custom-flag overrides that are
  merged over the model's own ``<custom>`` flags when the scene is configured (see
  ``view.py`` for how this works without recompiling the world).

``post_processing=False`` also disables tone mapping and colour grading, so the image
changes completely (washed out, no ACES/filmic curve). The presets therefore keep
post-processing on and switch off the expensive passes (SSAO, bloom) through flags
instead.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Mapping, Union

FlagValue = Union[float, int, str, tuple, list]


@dataclass(frozen=True)
class QualityPreset:
    name: str
    backend: str = "filament"          # "filament" | "classic"
    scale: float = 1.0                 # render resolution scale (0.3 .. 1.0)
    shadows: bool = True
    post_processing: bool = True
    reflections: bool = True
    skybox: bool = True
    haze: bool = True
    outline: bool = False              # anime ink outlines (depth-based post-process)
    msaa: int = 0                      # scene MSAA samples (0 = off; FXAA is on by default)
    flags: Mapping[str, FlagValue] = field(default_factory=dict)  # filament.* overrides
    label: str = ""

    def with_(self, **kw) -> "QualityPreset":
        """Copy with changed fields, e.g. ``QUALITY_PRESETS['high'].with_(scale=1.0)``."""
        return replace(self, **kw)


QUALITY_PRESETS: Dict[str, QualityPreset] = {
    # Everything on, native resolution. Target: >= 45 fps at 2560x1600 on the RTX 4050.
    "ultra": QualityPreset(
        "ultra", "filament", 1.0, True, True, True, True, True, False, 0,
        flags={}, label="Ultra (100 %, all effects)"),
    # All effects, SSAO at medium quality, 100 % resolution. SPEC_V2 suggested ~85 %,
    # but the upscale to the window happens on the CPU (pygame smoothscale: 5.8 ms at
    # 1080p, 11.5 ms at 2560x1600) and costs more than the ~1 ms of GPU time that
    # 85 % saves. Measured with scripts/bench_render.py; see the render-engine report.
    "high": QualityPreset(
        "high", "filament", 1.0, True, True, True, True, True, False, 0,
        flags={"filament.ao.quality": "medium", "filament.ao.upsampling": "medium",
               "filament.ao.low_pass_filter": "medium",
               # verifier: PCF instead of the worlds' PCSS saves ~3 ms/frame at 1080p once the
               # sun is actually lit in the app (mj_camlight fix); ultra keeps soft PCSS shadows
               "filament.shadows.type": "pcf"},
        label="High (100 %, all effects, medium AO, PCF shadows)"),
    # 66 % resolution, no SSAO / bloom / screen-space reflections, PCF shadows.
    "performance": QualityPreset(
        "performance", "filament", 0.66, True, True, False, True, True, False, 0,
        flags={"filament.ao.enabled": 0, "filament.bloom.enabled": 0,
               "filament.shadows.type": "pcf"},
        label="Performance (66 %, no AO/bloom)"),
    # OpenGL 1.5 fallback renderer (no PBR, works everywhere).
    "classic": QualityPreset(
        "classic", "classic", 1.0, True, False, True, True, True, False, 0,
        flags={}, label="Classic OpenGL"),
}


def get_preset(quality: Union[str, QualityPreset, None]) -> QualityPreset:
    """Resolve a preset name (case-insensitive) or pass a preset through.

    Unknown names fall back to ``"high"``.
    """
    if isinstance(quality, QualityPreset):
        return quality
    key = str(quality or "high").strip().lower()
    return QUALITY_PRESETS.get(key, QUALITY_PRESETS["high"])


# ---------------------------------------------------------------------------------
# Robot PBR recommendation (render-engine -> worlds-core, applied in model_builder)
# ---------------------------------------------------------------------------------
# Under Filament a material without metallic/roughness is shaded with a Phong
# approximation whose specular is scaled down by filament.phong.specular_multiplier
# (0.2) and shininess by 0.1. Under image-based lighting that reads as flat, dusty
# plastic: the dark shell loses its edges and the MG995 cases look like matte rubber.
# Adding metallic/roughness switches the material to the metallic-roughness PBR model
# (rgba unchanged, so classic renders are identical: the classic renderer ignores
# these two attributes). Values chosen by rendering the robot under the arena
# fallback lights and under an IBL + photometric-sun test rig and comparing by eye
# (render-engine report, scratchpad/v2/render-engine/robot_pbr_*.png).
ROBOT_PBR: Dict[str, Dict[str, float]] = {
    # 3D-printed hexagonal shell (matte-satin): soft sheen on the dome, no mirror look
    "shell":     {"metallic": 0.0, "roughness": 0.62},
    "shell_top": {"metallic": 0.0, "roughness": 0.48},
    "seam":      {"metallic": 0.0, "roughness": 0.80},
    # black leg plates / tibia blades: dielectric (metallic > 0 on a near-black
    # base colour only darkens them further under IBL)
    "link":      {"metallic": 0.0, "roughness": 0.55},
    # MG995 cases: at roughness 0.30 the flat case sides mirror the bright horizon
    # and read as light-grey slabs (robot_pbr_compare.png, column 2); 0.58 keeps a
    # sheen but stays black
    "servo":     {"metallic": 0.0, "roughness": 0.58},
    # MG995 horns are white plastic: dielectric. metallic 0.85 turns them mid-grey
    "horn":      {"metallic": 0.0, "roughness": 0.45},
    "foot":      {"metallic": 0.0, "roughness": 0.95},
    "orange":    {"metallic": 0.0, "roughness": 0.50},
    "red":       {"metallic": 0.0, "roughness": 0.50},
    "brown":     {"metallic": 0.0, "roughness": 0.50},
    "pcb":       {"metallic": 0.0, "roughness": 0.38},
    # gold labels: fully metallic reflects the blue sky and turns olive/brown;
    # 0.45 still reads as gold foil
    "gold":      {"metallic": 0.45, "roughness": 0.40},
    "ir_clear":  {"metallic": 0.0, "roughness": 0.12},
    "ir_dark":   {"metallic": 0.0, "roughness": 0.15},
    "led":       {"metallic": 0.0, "roughness": 0.25},
}
