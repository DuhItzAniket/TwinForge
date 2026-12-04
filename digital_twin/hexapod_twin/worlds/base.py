"""World data types and small XML helpers shared by every world module.

A world module ``worlds/w_<id>.py`` exposes::

    INFO = WorldInfo(id="meadow", title="Meadow", tagline="...", description="...", order=20)
    def build(cfg, seed=0) -> WorldSpec

``model_builder`` composes the WorldSpec with the robot (see AUTHORING.md).

Geom conventions (the IR rays only see group 0):

* ``group 0`` + collidable  -> obstacles the IR sensors see (trunks, boulders, crates, walls).
* ``group 2`` + collidable  -> walkable ground (hfield, floor planes). Name it ``floor`` /
  ``floor_*`` / ``terrain*``: it counts as FLOOR for the contact counters.
* ``group 1`` + ``contype=0 conaffinity=0`` -> decoration (grass, flowers, canopies, far hills).

Everything here is a SIMULATED test environment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------
SURFACES = ("grass", "leaves", "moss", "dirt", "sand", "wet_sand", "gravel", "rock", "snow",
            "concrete", "wood", "metal", "regolith", "water", "cactus")
AMBIENTS = ("menu", "lab", "meadow", "forest", "alpine", "beach", "desert", "mars")

# collision flags (must match model_builder: robot collision proxies use contype=2 conaffinity=1)
WORLD_COLLIDE = 'contype="1" conaffinity="2"'
NO_COLLIDE = 'contype="0" conaffinity="0"'


@dataclass(frozen=True)
class WorldInfo:
    """Menu metadata of a world (cheap: no generation needed)."""
    id: str
    title: str
    tagline: str = ""
    description: str = ""
    order: int = 100
    accent_rgb: Tuple[float, float, float] = (0.83, 0.65, 0.29)


def _zero_height(x: float, y: float) -> float:
    return 0.0


def _default_geom_surface(name: str) -> str:
    return "rock"


@dataclass
class WorldSpec:
    """Everything model_builder needs to put the robot into a world, plus app hints.

    ``assets_xml``/``worldbody_xml``/``custom_xml`` are XML *fragments* (children of
    ``<asset>``, ``<worldbody>`` and ``<custom>``). File paths inside them are absolute
    (forward slashes) and point into the world cache.
    ``visual_xml`` holds children of ``<visual>`` (e.g. ``<map zfar="400"/>``); they are
    merged attribute-by-attribute into the robot's defaults.
    """
    id: str
    assets_xml: str
    worldbody_xml: str
    custom_xml: str = ""
    visual_xml: str = ""
    option_attrs: Dict[str, str] = field(default_factory=dict)
    spawn: Tuple[float, float, float] = (0.0, 0.0, 0.0)          # x, y, yaw (rad); ground z = 0 there
    ground_height: Optional[Callable[[float, float], float]] = _zero_height
    bounds_radius: float = 12.0
    minimap: List[tuple] = field(default_factory=list)            # ("tree"|"rock"|"wall"|"water"|"cactus"|"box", x, y, r...)
    sky_rgb: Tuple[float, float, float] = (0.45, 0.62, 0.88)
    fog_rgb: Tuple[float, float, float] = (0.75, 0.82, 0.90)
    clear_rgb: Tuple[float, float, float] = (0.60, 0.72, 0.88)
    floor_friction: float = 1.0                                    # multiplier on cfg.sim.floor_friction
    # ---- section 9.3 (sound) ----
    surface_at: Callable[[float, float], str] = None               # ground surface under (x, y)
    geom_surface: Callable[[str], str] = _default_geom_surface      # obstacle material for bump sounds
    ambient: str = "meadow"                                         # one of AMBIENTS
    # ---- extras (optional) ----
    title: str = ""
    default_surface: str = "grass"
    ground_rgb: Tuple[float, float, float] = (0.35, 0.55, 0.25)    # minimap terrain tint
    hero_camera: Dict[str, float] = field(default_factory=dict)    # lookat/distance/azimuth/elevation for thumbnails
    stats: Dict[str, float] = field(default_factory=dict)          # max_slope_deg, n_decor, ... (filled by the builder)

    def __post_init__(self):
        if self.surface_at is None:
            ds = self.default_surface

            def _surf(x, y, _s=ds):
                return _s
            self.surface_at = _surf
        if self.ground_height is None:
            self.ground_height = _zero_height
        if self.ambient not in AMBIENTS:
            raise ValueError(f"ambient {self.ambient!r} not in {AMBIENTS}")


# ---------------------------------------------------------------------------
# XML helpers
# ---------------------------------------------------------------------------
def f(*v) -> str:
    """Format numbers for XML: ``f(1, 2.5) -> '1 2.5'``."""
    return " ".join(f"{float(x):.6g}" for x in v)


def path_attr(p) -> str:
    """Absolute path with forward slashes, safe for an XML attribute."""
    return str(p).replace("\\", "/").replace('"', "&quot;")


def ground_contact(cfg, friction_mult: float = 1.0) -> str:
    """friction/solref/solimp attributes for walkable ground, from the robot config."""
    s = cfg.sim
    return (f'friction="{s.floor_friction * friction_mult:.4g} 0.02 0.002" '
            f'solref="{f(*s.contact_solref)}" solimp="{f(*s.contact_solimp)}"')


def obstacle_contact(cfg) -> str:
    """friction attributes for IR-visible obstacles (same as the v1 arena)."""
    return f'friction="{cfg.sim.floor_friction:.4g} 0.02 0.002"'


def euler_z(yaw: float) -> str:
    return f'euler="0 0 {yaw:.5f}"'


def quat_zyx(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> Tuple[float, float, float, float]:
    """Quaternion (w x y z) for intrinsic rotations yaw (z), then pitch (y), then roll (x)."""
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def texture_xml(name: str, file, *, colorspace: str = "auto", kind: str = "2d", extra: str = "") -> str:
    """``<texture>`` loading a PNG from the cache. Use colorspace="sRGB" for albedo,
    "linear" for normal/ORM data."""
    cs = "" if colorspace == "auto" else f' colorspace="{colorspace}"'
    return f'<texture name="{name}" type="{kind}" file="{path_attr(file)}"{cs} {extra}/>'.replace("  ", " ")


def material_xml(name: str, *, rgba=(1, 1, 1, 1), roughness: float = 0.8, metallic: float = 0.0,
                 rgb: Optional[str] = None, normal: Optional[str] = None, orm: Optional[str] = None,
                 roughness_tex: Optional[str] = None, rgba_tex: Optional[str] = None,
                 texrepeat: Optional[Tuple[float, float]] = None, texuniform: bool = False,
                 specular: float = 0.3, shininess: float = 0.3, emission: float = 0.0,
                 reflectance: float = 0.0) -> str:
    """PBR material with optional texture layers (names of ``<texture>`` assets).

    ``specular``/``shininess`` only matter for the classic OpenGL fallback renderer."""
    attrs = [f'name="{name}"', f'rgba="{f(*rgba)}"', f'roughness="{roughness:.4g}"', f'metallic="{metallic:.4g}"',
             f'specular="{specular:.3g}"', f'shininess="{shininess:.3g}"']
    if emission:
        attrs.append(f'emission="{emission:.3g}"')
    if reflectance:
        attrs.append(f'reflectance="{reflectance:.3g}"')
    if texrepeat is not None:
        attrs.append(f'texrepeat="{f(*texrepeat)}"')
    if texuniform:
        attrs.append('texuniform="true"')
    layers = []
    for role, tex in (("rgb", rgb), ("rgba", rgba_tex), ("normal", normal), ("orm", orm), ("roughness", roughness_tex)):
        if tex:
            layers.append(f'<layer texture="{tex}" role="{role}"/>')
    if not layers:
        return f'<material {" ".join(attrs)}/>'
    return f'<material {" ".join(attrs)}>' + "".join(layers) + "</material>"


def mesh_asset_xml(name: str, file, *, scale: Optional[Sequence[float]] = None) -> str:
    sc = f' scale="{f(*scale)}"' if scale is not None else ""
    return f'<mesh name="{name}" file="{path_attr(file)}" inertia="shell"{sc}/>'


def decor_geom(name: str, *, mesh: Optional[str] = None, material: str, pos=(0, 0, 0), quat=None,
               gtype: Optional[str] = None, size=None, rgba=None, extra: str = "") -> str:
    """Decoration geom (group 1, no collision, no mass)."""
    a = [f'name="{name}"']
    if mesh:
        a.append(f'type="mesh" mesh="{mesh}"')
    else:
        a.append(f'type="{gtype}"')
        if size is not None:
            a.append(f'size="{f(*size)}"')
    a.append(f'pos="{f(*pos)}"')
    if quat is not None:
        a.append(f'quat="{f(*quat)}"')
    a.append(f'material="{material}"')
    if rgba is not None:
        a.append(f'rgba="{f(*rgba)}"')
    a.append(f'{NO_COLLIDE} group="1"')
    if extra:
        a.append(extra)
    return "<geom " + " ".join(a) + "/>"


def obstacle_geom(name: str, cfg, *, gtype: str = "box", size=None, pos=None, material: str, quat=None,
                  mesh: Optional[str] = None, fromto=None, extra: str = "") -> str:
    """IR-visible, collidable obstacle (group 0). Name it ``obs_*`` (or ``wall_*``).
    Give ``pos`` (+ ``quat``) or, for capsules/cylinders, ``fromto=(x0,y0,z0,x1,y1,z1)``."""
    a = [f'name="{name}"']
    if mesh:
        a.append(f'type="mesh" mesh="{mesh}"')
    else:
        a.append(f'type="{gtype}" size="{f(*size)}"')
    if fromto is not None:
        a.append(f'fromto="{f(*fromto)}"')
    else:
        a.append(f'pos="{f(*pos)}"')
    if quat is not None:
        a.append(f'quat="{f(*quat)}"')
    a.append(f'material="{material}" {obstacle_contact(cfg)} {WORLD_COLLIDE} group="0"')
    if extra:
        a.append(extra)
    return "<geom " + " ".join(a) + "/>"


def custom_xml(flags: Dict[str, object]) -> str:
    """``{"filament.fog.enabled": 1, "filament.cg.tone_mapping": "aces"}`` -> <numeric>/<text> lines."""
    out = []
    for k, v in flags.items():
        if isinstance(v, str):
            out.append(f'<text name="{k}" data="{v}"/>')
        elif isinstance(v, (list, tuple)):
            out.append(f'<numeric name="{k}" data="{f(*v)}"/>')
        else:
            out.append(f'<numeric name="{k}" data="{f(v)}"/>')
    return "\n    ".join(out)


def sun_direction(azimuth_deg: float, elevation_deg: float) -> Tuple[float, float, float]:
    """Unit vector pointing FROM the sun towards the ground (MuJoCo light ``dir``).
    azimuth 0 = sun in +x, 90 = sun in +y; elevation above the horizon."""
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    return (-math.cos(e) * math.cos(a), -math.cos(e) * math.sin(a), -math.sin(e))


def lights_xml(*, sun_dir, sun_intensity: float, sun_rgb=(1.0, 0.96, 0.88), ibl_texture: Optional[str] = "sky",
               ibl_intensity: float = 20000.0, classic_sun=(0.62, 0.60, 0.56), shadow: bool = True,
               bulbradius: float = 0.03, extra: Iterable[str] = ()) -> str:
    """Photometric image light (IBL from the sky cube map) + directional sun.

    ``diffuse`` doubles as the light colour in Filament and as the classic-renderer diffuse,
    so the classic fallback stays sensibly lit."""
    out = []
    if ibl_texture:
        out.append(f'<light name="w_ibl" type="image" texture="{ibl_texture}" intensity="{ibl_intensity:.6g}" '
                   f'castshadow="false" diffuse="0.25 0.27 0.30"/>')
    d = sun_dir
    p = (-d[0] * 30, -d[1] * 30, -d[2] * 30)
    col = tuple(c * cs for c, cs in zip(sun_rgb, classic_sun))
    out.append(f'<light name="w_sun" type="directional" pos="{f(*p)}" dir="{f(*d)}" intensity="{sun_intensity:.6g}" '
               f'diffuse="{f(*col)}" specular="0.25 0.25 0.25" castshadow="{"true" if shadow else "false"}" '
               f'bulbradius="{bulbradius:g}"/>')
    out.extend(extra)
    return "\n    ".join(out)
