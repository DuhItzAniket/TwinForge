"""Filament (PBR) and classic (OpenGL 1.5) views with one API, plus the pygame blit.

    view = make_view(model, w, h, quality="high")    # Filament if possible, else classic
    img = view.render(data, cam)                      # uint8 (rh, rw, 3), top-down rows
    blit_to_surface(img, screen, screen.get_rect())   # scales up if render scale < 1

``img`` has the *render* resolution ``view.render_size = (rw, rh) = round((w, h) *
preset.scale)``: equal to ``(w, h)`` on "ultra"/"classic", smaller on "high" (0.85)
and "performance" (0.66). Pass ``full_size=True`` (screenshots) to get exactly
``(h, w, 3)``. The returned array is the view's internal buffer, reused by the next
``render()``: copy it if you keep it (e.g. for a video writer queue).

Filament facts established for this project (MuJoCo 4.0.1, mujoco-studio 4.0.1,
RTX 4050 laptop, OpenGL backend; numbers and images in the render-engine report):

* **Backend.** Only ``GRAPHICS_API_OPENGL`` works (Vulkan/default: "not supported in
  this build"). Errors inside Filament (missing ``*.filamat``, a bad read request)
  are *process-fatal* (exit code 1, no Python exception). Hence the asset
  pre-check in :func:`filament_assets_dir` and the optional out-of-process
  :func:`filament_selftest`.
* **Assets.** ``pbr.filamat`` etc. and ``ibl.ktx`` are opened through MuJoCo's
  resource provider as ``filament:<name>``, which resolves to
  ``<directory of mujoco/studio/_studio*.pyd>/assets/<name>`` (the extension finds
  its own location with GetModuleHandleExW/GetModuleFileNameW). The
  ``MUJOCO_STUDIO_ASSETS_DIR`` environment variable is *not* honoured by the C++
  side (tested). For PyInstaller: ship ``mujoco/studio/assets/*.filamat`` and
  ``ibl.ktx`` next to ``mujoco/studio/_studio.cp311-win_amd64.pyd`` (i.e. in
  ``_internal/mujoco/studio/assets``).
* **One read per frame.** ``Context.render`` accepts exactly one ``ReadRequest``
  ("Only one read request is supported for now"); a second one kills the process.
  A read always returns the *colour* attachment: a ``DEPTH32F`` depth attachment
  cannot be read back (wrong byte count = fatal; colour UNKNOWN = "Unsupported
  format"). Depth is obtained with a second request in ``DRAW_MODE_DEPTH`` into an
  ``R32F`` colour target. It holds reversed-Z ``d = near*(far-z) / (z*(far-near))``
  (1 at near, 0 at far; linear ``z = near*far / (d*(far-near) + near)``; checked
  on planes at 0.5/2/10/40 m). The background gets the clear colour, so the view
  clears to 0 for that pass.
* **Geom groups.** ``ModelRenderables`` honours ``mjvOption.geomgroup`` (and
  ``sitegroup``) through ``set_options(opt)``. Without a call it behaves like the
  default ``MjvOption()``: groups 0, 1, 2 drawn, 3-5 hidden. So terrain/robot
  visuals in group 2 are visible and the robot's group-3 collision proxies are not
  (tested with one coloured box per group 0-5). The view applies ``opt`` and
  re-applies it only when it changes.
* **Camera.** Render with ``mjv_camera2GLCamera`` (the mono camera). ``scn.camera[0]``
  from ``mjv_updateScene`` is the *left stereo eye*, 34 mm to the side. The far
  plane comes from ``model.vis.map.zfar * model.stat.extent`` (60 m in
  model_builder) and Filament clips exactly there, so the view raises it to at
  least ``far_min`` (400 m). Near = ``znear * extent`` (10 mm).
* **Custom flags** (``filament.*``) are read by ``Scene.configure_from_model`` when
  the scene is configured; changing ``model.numeric_data`` afterwards does nothing
  until it is configured again (tested). Re-configuring an existing scene applies
  the flags the model *declares*, but flags it does not declare keep their previous
  value instead of returning to the default (tested: saturation 0 stuck after
  re-configuring from a model without that flag). So on every flag change the view
  builds a *fresh* scene (plus ModelLights/ModelRenderables, ~ms) and keeps the
  GPU resources (meshes, textures). No model reload or recompile is needed. Flags
  come from a tiny compiled "flags model" = the world's own flags + preset/user
  overrides + a copy of ``model.vis``; rendering through it is pixel-identical to
  configuring from the world model (mean diff 0.46/255 = dithering noise).
* **Lighting modes.** If no light has ``intensity > 0`` the model is lit in
  "classic fallback" mode: ``ModelLights`` adds an environment light, and the
  *headlight* must be requested per render request (``RenderRequest.headlight``;
  the Python ``ModelLights`` does not expose ``GetHeadlightIntensity``), so the
  view enables it with ``filament.fallback.head_light_intensity`` (40000 lux
  default) when ``model.vis.headlight.active``. In photometric mode it is off.
* **Clear colour** (``filament.clear_color``) is not applied by the library; the
  view applies it (default: dark navy) with ``Context.set_clear_color``.
* **Viewport size changes are expensive.** Rendering a different viewport size than
  the previous frame re-allocates Filament's frame graph: ~230 ms per switch. Keep
  one size per view (the outline depth pass therefore uses the colour size), and
  expect one slow frame after ``resize``. Each distinct size also leaves ~6-10 MB in
  Filament's GPU resource cache (bounded: plateaued at +87 MB after 15 sizes).
* **set_model** destroys scene/lights/renderables/resources and rebuilds them on the
  same context: 9-10 ms for the robot scenarios, 30 ms for a textured hfield world.
  80 switches: GPU dedicated memory flat at 366 MB from switch 4 on, working set
  flat (~365 MB), no growth.
* **Materials.** hfield geoms take material texture layers (rgb + normal) with
  ``texrepeat``; normal maps visibly shade the hfield. ``rgba`` alpha < 1 gives a
  real transparent PBR material (water: the ground and shadows show through).
* **Sky, fog, haze.** The skybox renders (``View.skybox=False`` shows the clear
  colour). Filament fog also covers the skybox (sky turns into fog colour), unless
  ``filament.fog.cut_off_distance`` is set (e.g. 150 m): then terrain is fogged and
  the painted sky stays visible. The classic ``<map haze>`` / ``<rgba haze>`` and
  ``View.haze`` / ``filament.haze.enabled`` had no visible effect on PBR scenes in
  our tests: use fog for aerial perspective.
* **Post effects.** cg.vibrance/saturation/contrast/temperature/exposure/
  tone_mapping, vignette (midpoint, feather) and bloom (enabled, strength) all work
  (bloom is only visible on HDR-bright pixels such as emissive materials or sun
  glints). The default vignette is strong; midpoint ~0.7-0.8 is subtler.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

import mujoco
import numpy as np

from .._compat import ensure_py311_compat
from .outline import OutlineStyle, composite_ink, composite_points, ink_points, luminance_edges
from .project import DEFAULT_FAR_MIN, gl_camera
from .quality import QualityPreset, get_preset

log = logging.getLogger("hexapod_twin.render")

DEFAULT_CLEAR = (0.137, 0.184, 0.227)          # navy #232F3A
_FIRST_RENDER_TIMEOUT_NOTE = "first Filament frame takes ~0.5-1 s (shader warm-up)"


# --------------------------------------------------------------------------- helpers
def _mjrf():
    ensure_py311_compat()
    from mujoco import mjrf  # noqa: WPS433 (import after the shim)
    return mjrf


def filament_assets_dir() -> Optional[str]:
    """Directory Filament loads ``*.filamat`` / ``ibl.ktx`` from, or None.

    Mirrors the C++ lookup: ``<dir of mujoco/studio/_studio*.pyd>/assets``.
    """
    try:
        import importlib.util
        spec = importlib.util.find_spec("mujoco.studio._studio")
        if spec is None or not spec.origin:
            return None
        d = os.path.join(os.path.dirname(spec.origin), "assets")
        return d if os.path.isdir(d) else None
    except Exception:  # pragma: no cover - defensive
        return None


REQUIRED_ASSETS = ("pbr.filamat", "pbr_transparent.filamat", "phong_color.filamat",
                   "phong_2d_uv.filamat", "phong_cube.filamat", "unlit_depth.filamat",
                   "haze.filamat", "decor.filamat", "ibl.ktx")


def missing_filament_assets() -> list:
    d = filament_assets_dir()
    if d is None:
        return ["<mujoco/studio/assets directory>"]
    return [a for a in REQUIRED_ASSETS if not os.path.isfile(os.path.join(d, a))]


def model_flags(model: mujoco.MjModel) -> Dict[str, Any]:
    """The ``filament.*`` custom flags declared by a model (numeric -> tuple, text -> str)."""
    out: Dict[str, Any] = {}
    for i in range(model.nnumeric):
        nm = model.numeric(i).name
        if nm.startswith("filament."):
            out[nm] = tuple(float(v) for v in np.atleast_1d(model.numeric(i).data))
    if model.ntext:
        raw = bytes(model.text_data)
        for i in range(model.ntext):
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TEXT, i) or ""
            if nm.startswith("filament."):
                a, n = int(model.text_adr[i]), int(model.text_size[i])
                out[nm] = raw[a:a + n].split(bytes(1), 1)[0].decode("utf-8", "replace")
    return out


def _flag_xml(flags: Dict[str, Any]) -> str:
    rows = []
    for k, v in flags.items():
        if isinstance(v, str):
            rows.append(f'<text name="{k}" data="{v}"/>')
        else:
            vals = np.atleast_1d(np.asarray(v, dtype=float))
            rows.append(f'<numeric name="{k}" data="{" ".join(repr(float(x)) for x in vals)}"/>')
    return "\n".join(rows)


def _copy_struct(dst, src) -> None:
    for name in dir(src):
        if name.startswith("_"):
            continue
        try:
            val = getattr(src, name)
        except Exception:
            continue
        if callable(val):
            continue
        try:
            if isinstance(val, np.ndarray):
                getattr(dst, name)[...] = val
            else:
                setattr(dst, name, val)
        except Exception:
            pass


def build_flags_model(model: mujoco.MjModel, overrides: Dict[str, Any]) -> mujoco.MjModel:
    """A minimal model carrying ``model``'s visual settings and merged custom flags.

    Used with ``Scene.configure_from_model`` so that quality presets can override
    ``filament.*`` flags at runtime without recompiling or mutating the world.
    """
    flags = model_flags(model)
    flags.update({k: v for k, v in overrides.items() if v is not None})
    for k in [k for k, v in overrides.items() if v is None]:
        flags.pop(k, None)
    xml = f"<mujoco><custom>{_flag_xml(flags)}</custom><worldbody/></mujoco>"
    fm = mujoco.MjModel.from_xml_string(xml)
    for part in ("global_", "quality", "headlight", "map", "scale", "rgba"):
        _copy_struct(getattr(fm.vis, part), getattr(model.vis, part))
    for name in ("extent", "center", "meansize", "meanmass", "meaninertia"):
        try:
            v = getattr(model.stat, name)
            if isinstance(v, np.ndarray):
                getattr(fm.stat, name)[...] = v
            else:
                setattr(fm.stat, name, v)
        except Exception:
            pass
    return fm


def _photometric(model: mujoco.MjModel) -> bool:
    try:
        return bool(model.nlight and np.any(np.asarray(model.light_intensity) > 0))
    except Exception:
        return False


def _option_key(opt: mujoco.MjvOption) -> bytes:
    return (np.asarray(opt.geomgroup).tobytes() + np.asarray(opt.sitegroup).tobytes()
            + np.asarray(opt.flags).tobytes() + np.asarray(opt.skingroup).tobytes()
            + np.asarray(opt.tendongroup).tobytes() + np.asarray(opt.flexgroup).tobytes())


def _render_size(w: int, h: int, scale: float) -> Tuple[int, int]:
    s = float(min(max(scale, 0.25), 1.0))
    return max(16, int(round(w * s))), max(16, int(round(h * s)))


def _resize_full(img: np.ndarray, w: int, h: int) -> np.ndarray:
    if img.shape[1] == w and img.shape[0] == h:
        return img.copy()
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


# ----------------------------------------------------------------------- base class
class _ViewBase:
    backend = "none"

    def __init__(self, width: int, height: int, quality, outline: Optional[bool],
                 far_min: float):
        self.preset: QualityPreset = get_preset(quality)
        self.width, self.height = max(16, int(width)), max(16, int(height))
        self.outline = bool(self.preset.outline if outline is None else outline)
        self.outline_style = OutlineStyle()
        self.far_min = float(far_min)
        self.fovy: Optional[float] = None      # vertical FOV override (deg), free cameras
        self.last_glcam = None                 # camera used by the last render()
        self.last_timing: Dict[str, float] = {}
        self.model: Optional[mujoco.MjModel] = None
        self._default_opt = mujoco.MjvOption()

    @property
    def size(self) -> Tuple[int, int]:
        return self.width, self.height

    @property
    def render_size(self) -> Tuple[int, int]:
        return _render_size(self.width, self.height, self.preset.scale)

    @property
    def quality(self) -> str:
        return self.preset.name

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


# ------------------------------------------------------------------- Filament view
class FilamentView(_ViewBase):
    """Filament PBR view. Keeps one Filament context for its whole life;
    ``set_model`` destroys and rebuilds only the scene and model resources."""

    backend = "filament"

    def __init__(self, model: mujoco.MjModel, width: int, height: int, quality="high", *,
                 outline: Optional[bool] = None, far_min: float = DEFAULT_FAR_MIN,
                 flags: Optional[Dict[str, Any]] = None, clear_rgb=None):
        super().__init__(width, height, quality, outline, far_min)
        if self.preset.backend != "filament":
            self.preset = get_preset("high").with_(name=self.preset.name, scale=self.preset.scale)
        missing = missing_filament_assets()
        if missing:
            raise RuntimeError(f"Filament assets missing: {missing} (looked in {filament_assets_dir()})")
        self._rf = _mjrf()
        rf = self._rf
        self.extra_flags: Dict[str, Any] = dict(flags or {})
        self._clear_override = clear_rgb
        self._ctx = rf.Context(rf.ContextConfig(graphics_api=rf.GraphicsApi.GRAPHICS_API_OPENGL))
        self._scene = self._resources = self._lights = self._renderables = None
        self._color = None          # (target, read, buf)
        self._depth = None          # (target, read, buf)
        self._opt_key = None
        self._clear = DEFAULT_CLEAR
        self._headlight = (False, 0.0)
        self.n_set_model = 0
        self._no_cast_ids: Tuple[int, ...] = ()     # geoms that must not cast shadows (see set_shadow_casters)
        self._no_cast: list = []
        self.set_model(model)
        self.resize(width, height)

    # -- model ---------------------------------------------------------------
    def _release_model(self) -> None:
        # destroy in reverse dependency order: renderables/lights reference the
        # scene and the resources; the scene goes last.
        for attr in ("_renderables", "_lights", "_resources", "_scene"):
            if getattr(self, attr, None) is not None:
                setattr(self, attr, None)
        try:
            self._ctx.flush()
        except Exception:
            pass

    def _effective_flags(self) -> Dict[str, Any]:
        f = dict(self.preset.flags)
        f.update(self.extra_flags)
        return f

    def _configure(self) -> None:
        over = self._effective_flags()
        if over:
            self._scene.configure_from_model(build_flags_model(self.model, over))
        else:
            self._scene.configure_from_model(self.model)

    def _build_scene(self) -> None:
        """(Re)create scene + lights + renderables on the existing GPU resources."""
        rf = self._rf
        self._renderables = None
        self._lights = None
        self._scene = None
        self._scene = self._ctx.create_scene(rf.SceneParams())
        self._configure()
        self._lights = rf.ModelLights(self._scene, self._resources)
        self._renderables = rf.ModelRenderables(self._scene, self._resources)
        self._bind_no_cast()
        if self.preset.msaa:
            self._scene.set_msaa(int(self.preset.msaa))
        self._opt_key = None

    def set_model(self, model: mujoco.MjModel) -> None:
        """Rebuild scene + GPU resources for a new model (world switch)."""
        rf = self._rf
        self._release_model()
        self.model = model
        self._no_cast_ids = ()
        self._resources = rf.ModelResources(self._ctx, model)
        self._build_scene()
        flags = model_flags(model)
        cc = self._clear_override or flags.get("filament.clear_color") or DEFAULT_CLEAR
        self._clear = tuple(float(c) for c in tuple(cc)[:3])
        self._ctx.set_clear_color(list(self._clear))
        if _photometric(model) or not model.vis.headlight.active:
            self._headlight = (False, 0.0)
        else:
            hl = flags.get("filament.fallback.head_light_intensity", (40000.0,))
            self._headlight = (True, float(hl[0]))
        self.n_set_model += 1

    # -- shadow casters (sim-pages, SPEC_FINAL 3) --------------------------------
    def set_shadow_casters(self, no_cast_geom_ids) -> None:
        """Geoms that receive but do not *cast* shadows (e.g. grass/flower decor, the hfield).

        ``ModelRenderables.update`` resets every renderable's cast-shadow flag, so the view
        re-applies ``Renderable.set_cast_shadow(False)`` after each update (~0.05 ms).
        Measured at 1920x1080 "high": Meadow 17.4 -> 14.5 ms, Forest 16.9 -> 10.8 ms per
        frame; the sun shadow pass was dominated by the 1 M-vertex terrain and the grass
        chunks. Pass ``()`` to restore the default (everything casts). Cleared by set_model."""
        self._no_cast_ids = tuple(int(g) for g in (no_cast_geom_ids or ()))
        self._bind_no_cast()

    def _bind_no_cast(self) -> None:
        self._no_cast = []
        r = getattr(self, "_renderables", None)
        if r is None or not self._no_cast_ids:
            return
        for g in self._no_cast_ids:
            try:
                ren = r.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, g)
            except Exception:
                ren = None
            if ren is not None:
                self._no_cast.append(ren)

    def _apply_no_cast(self) -> None:
        for ren in self._no_cast:
            ren.set_cast_shadow(False)

    def set_flags(self, flags: Optional[Dict[str, Any]] = None, **kw) -> None:
        """Override ``filament.*`` flags at runtime (re-configures the scene, ~ms).

        ``view.set_flags({"filament.cg.saturation": 1.2})``. A value of None
        removes an override. Keys without the ``filament.`` prefix get it.
        """
        upd = dict(flags or {})
        upd.update(kw)
        for k, v in upd.items():
            key = k if k.startswith("filament.") else "filament." + k
            if v is None:
                self.extra_flags.pop(key, None)
            else:
                self.extra_flags[key] = v
        self._build_scene()

    def set_quality(self, quality) -> None:
        old = self.preset
        self.preset = get_preset(quality)
        if self.preset.backend != "filament":
            self.preset = get_preset("high").with_(name=self.preset.name, scale=1.0)
        if dict(old.flags) != dict(self.preset.flags) or old.msaa != self.preset.msaa:
            self._build_scene()
        if old.scale != self.preset.scale:
            self.resize(self.width, self.height)
        if not self.outline and self.preset.outline:
            self.outline = True

    # -- targets -------------------------------------------------------------
    def _make_target(self, w: int, h: int, fmt, prev):
        rf = self._rf
        buf = np.zeros((h, w), np.float32) if fmt == rf.PixelFormat.PIXEL_FORMAT_R32F \
            else np.zeros((h, w, 3), np.uint8)
        if prev is None:
            cfg = rf.RenderTargetConfig()
            cfg.width, cfg.height = w, h
            cfg.color_format = fmt
            cfg.depth_format = rf.PixelFormat.PIXEL_FORMAT_DEPTH32F
            target = self._ctx.create_render_target(cfg)
            read = rf.ReadRequest(target)
        else:
            target, read, _ = prev
            target.resize(w, h)
        read.set_buffer(buf)
        return (target, read, buf)

    def resize(self, width: int, height: int) -> None:
        self.width, self.height = max(16, int(width)), max(16, int(height))
        rw, rh = self.render_size
        if self._color is None or self._color[2].shape[:2] != (rh, rw):
            self._color = self._make_target(rw, rh, self._rf.PixelFormat.PIXEL_FORMAT_RGB8,
                                            self._color)
        if self._depth is not None and self._depth[2].shape != (rh, rw):
            self._depth = self._make_target(rw, rh, self._rf.PixelFormat.PIXEL_FORMAT_R32F,
                                            self._depth)

    # -- rendering -----------------------------------------------------------
    def _request(self, target, w, h, mc, draw_mode, effects: bool):
        rf = self._rf
        p = self.preset
        req = rf.RenderRequest()
        req.scene = self._scene
        req.target = target
        req.camera = mc
        req.viewport.left = 0
        req.viewport.bottom = 0
        req.viewport.width = w
        req.viewport.height = h
        req.draw_mode = draw_mode
        if effects:
            req.post_processing = p.post_processing
            req.reflections = p.reflections
            req.shadows = p.shadows
            req.skybox = p.skybox
            req.haze = p.haze
            req.headlight = self._headlight[0]
            if self._headlight[0]:
                req.headlight_intensity = self._headlight[1]
                req.headlight_color = (1.0, 1.0, 1.0)
        else:
            req.post_processing = False
            req.reflections = False
            req.shadows = False
            req.skybox = False
            req.haze = False
            req.headlight = False
        return req

    def render(self, data: mujoco.MjData, cam: mujoco.MjvCamera, opt: Optional[mujoco.MjvOption] = None,
               *, outline: Optional[bool] = None, fovy: Optional[float] = None, glcam=None,
               full_size: bool = False) -> np.ndarray:
        rf = self._rf
        t0 = time.perf_counter()
        opt = opt if opt is not None else self._default_opt
        key = _option_key(opt)
        if key != self._opt_key:
            self._renderables.set_options(opt)
            self._opt_key = key
        self._lights.update(data)
        self._renderables.update(data)
        if self._no_cast:
            self._apply_no_cast()
        g = glcam if glcam is not None else gl_camera(
            self.model, data, cam, fovy=fovy if fovy is not None else self.fovy, far_min=self.far_min)
        self.last_glcam = g
        mc = rf.Camera(pos=g.pos, forward=g.forward, up=g.up, frustum_center=g.frustum_center,
                       frustum_width=g.frustum_width, frustum_bottom=g.frustum_bottom,
                       frustum_top=g.frustum_top, frustum_near=g.frustum_near,
                       frustum_far=g.frustum_far)
        target, read, buf = self._color
        rh, rw = buf.shape[:2]
        t1 = time.perf_counter()
        frame = self._ctx.render([self._request(target, rw, rh, mc, rf.DrawMode.DRAW_MODE_DEFAULT, True)], [read])
        self._ctx.wait_for_frame(frame)
        t2 = time.perf_counter()
        timing = {"update_ms": (t1 - t0) * 1e3, "render_ms": (t2 - t1) * 1e3}
        if self.outline if outline is None else outline:
            self._outline_pass(mc, g, buf, timing)
        self.last_timing = timing
        if full_size:
            return _resize_full(buf, self.width, self.height)
        return buf

    def render_depth(self, data=None, cam=None, *, glcam=None, half: bool = True) -> np.ndarray:
        """Reversed-Z depth (float32) of the last rendered camera (or of ``data``/``cam``).

        Half render resolution by default (stride 2). Convert with
        ``outline.linear_depth(d, near, far)`` using ``view.last_glcam``.
        """
        rf = self._rf
        g = glcam if glcam is not None else (self.last_glcam if data is None else gl_camera(
            self.model, data, cam, fovy=self.fovy, far_min=self.far_min))
        mc = rf.Camera(pos=g.pos, forward=g.forward, up=g.up, frustum_center=g.frustum_center,
                       frustum_width=g.frustum_width, frustum_bottom=g.frustum_bottom,
                       frustum_top=g.frustum_top, frustum_near=g.frustum_near,
                       frustum_far=g.frustum_far)
        d = self._depth_pass(mc)
        return (d[::2, ::2] if half else d).copy()

    def _depth_pass(self, mc) -> np.ndarray:
        # The depth target must have exactly the colour target's size and viewport:
        # Filament re-allocates its frame graph whenever the viewport size changes
        # between frames, which costs ~230 ms per switch (measured), so a cheaper
        # half-size depth pass is not an option.
        rf = self._rf
        rw, rh = self.render_size
        if self._depth is None or self._depth[2].shape != (rh, rw):
            self._depth = self._make_target(rw, rh, rf.PixelFormat.PIXEL_FORMAT_R32F, self._depth)
        target, read, dbuf = self._depth
        self._ctx.set_clear_color([0.0, 0.0, 0.0])
        try:
            frame = self._ctx.render([self._request(target, rw, rh, mc, rf.DrawMode.DRAW_MODE_DEPTH, False)], [read])
            self._ctx.wait_for_frame(frame)
        finally:
            self._ctx.set_clear_color(list(self._clear))
        return dbuf

    def _outline_pass(self, mc, g, buf, timing) -> None:
        t0 = time.perf_counter()
        d = self._depth_pass(mc)
        t1 = time.perf_counter()
        dh = d[::2, ::2]                       # edges at half resolution -> 2 px lines
        pts = ink_points(dh, float(g.frustum_near), self.outline_style, float(g.frustum_far))
        n = composite_points(buf, pts, dh.shape, self.outline_style)
        t2 = time.perf_counter()
        timing.update(depth_ms=(t1 - t0) * 1e3, ink_ms=(t2 - t1) * 1e3, ink_px=n)

    def close(self) -> None:
        if getattr(self, "_ctx", None) is None:
            return
        self._release_model()
        self._color = None
        self._depth = None
        try:
            self._ctx.flush()
        except Exception:
            pass
        self._ctx = None


# -------------------------------------------------------------------- classic view
class ClassicView(_ViewBase):
    """``mujoco.Renderer`` (OpenGL 1.5) behind the same API. Ignores Filament flags."""

    backend = "classic"

    def __init__(self, model: mujoco.MjModel, width: int, height: int, quality="classic", *,
                 outline: Optional[bool] = None, far_min: float = DEFAULT_FAR_MIN, **_ignored):
        super().__init__(width, height, quality, outline, far_min)
        # classic draws rangefinder rays (yellow lines) by default; Filament does not,
        # and the HUD draws its own IR beams, so keep the two backends consistent
        self._default_opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        self._r = None
        self.set_model(model)
        self.resize(width, height)

    def _make(self) -> None:
        if self._r is not None:
            try:
                self._r.close()
            except Exception:
                pass
            self._r = None
        rw, rh = self.render_size
        m = self.model
        # mujoco.Renderer refuses sizes above the model's offscreen buffer; these
        # are visual-only fields, raising them does not affect physics.
        if m.vis.global_.offwidth < rw:
            m.vis.global_.offwidth = rw
        if m.vis.global_.offheight < rh:
            m.vis.global_.offheight = rh
        self._r = mujoco.Renderer(m, rh, rw)

    def set_model(self, model: mujoco.MjModel) -> None:
        self.model = model
        if self._r is not None or getattr(self, "width", None):
            self._make()

    def set_quality(self, quality) -> None:
        old = self.preset.scale
        self.preset = get_preset(quality)
        if self.preset.scale != old:
            self._make()

    def set_flags(self, *a, **k) -> None:
        """No-op: the classic renderer has no Filament flags."""

    def resize(self, width: int, height: int) -> None:
        self.width, self.height = max(16, int(width)), max(16, int(height))
        rw, rh = self.render_size
        if self._r is None or (self._r.width, self._r.height) != (rw, rh):
            self._make()

    def render(self, data, cam, opt=None, *, outline: Optional[bool] = None, fovy=None,
               glcam=None, full_size: bool = False) -> np.ndarray:
        t0 = time.perf_counter()
        r = self._r
        r.update_scene(data, camera=cam, scene_option=opt if opt is not None else self._default_opt)
        g = gl_camera(self.model, data, cam, fovy=fovy if fovy is not None else self.fovy,
                      far_min=self.far_min)
        self.last_glcam = g
        for i in range(2):
            c = r.scene.camera[i]
            c.frustum_far = g.frustum_far
            c.frustum_top = g.frustum_top
            c.frustum_bottom = g.frustum_bottom
        img = r.render()
        t1 = time.perf_counter()
        timing = {"render_ms": (t1 - t0) * 1e3}
        if self.outline if outline is None else outline:
            small = img[::2, ::2]
            a = luminance_edges(small, self.outline_style)
            composite_ink(img, a, self.outline_style)
            timing["ink_ms"] = (time.perf_counter() - t1) * 1e3
        self.last_timing = timing
        if full_size:
            return _resize_full(img, self.width, self.height)
        return img

    def close(self) -> None:
        if getattr(self, "_r", None) is not None:
            try:
                self._r.close()
            except Exception:
                pass
            self._r = None


# ------------------------------------------------------------------------ factory
_SELFTEST_CACHE: Dict[str, Any] = {}


def filament_selftest(timeout: float = 30.0, use_cache: bool = True) -> Tuple[bool, str]:
    """Render one tiny Filament frame in a *child process* (Filament errors are fatal).

    Returns ``(ok, message)``. Cached per process. From source the child is
    ``python -m hexapod_twin.render.selftest``; in a frozen app it is
    ``<exe> --render-selftest``, which the app's main() must dispatch to
    :func:`hexapod_twin.render.selftest.main`.
    """
    if use_cache and "result" in _SELFTEST_CACHE:
        return _SELFTEST_CACHE["result"]
    import subprocess
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--render-selftest"]
    else:
        cmd = [sys.executable, "-m", "hexapod_twin.render.selftest"]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    flags = 0x08000000 if os.name == "nt" else 0   # CREATE_NO_WINDOW
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env,
                           cwd=root, creationflags=flags)
        out = (p.stdout or "") + (p.stderr or "")
        ok = p.returncode == 0 and "FILAMENT_OK" in out
        msg = "ok" if ok else f"exit {p.returncode}: " + out.strip().splitlines()[-1][:300] if out.strip() else f"exit {p.returncode}"
    except Exception as e:  # timeout, spawn failure
        ok, msg = False, f"{type(e).__name__}: {e}"
    _SELFTEST_CACHE["result"] = (ok, msg)
    return ok, msg


def make_view(model: mujoco.MjModel, width: int, height: int, quality="high", *,
              outline: Optional[bool] = None, far_min: float = DEFAULT_FAR_MIN,
              selftest: bool = False, flags: Optional[Dict[str, Any]] = None,
              warmup_data: Optional[mujoco.MjData] = None):
    """Filament view if possible, else the classic view (the reason is logged and
    stored in ``view.fallback_reason``).

    * ``quality="classic"`` (or env ``HEXAPOD_RENDER=classic``) forces classic.
    * ``selftest=True`` first renders a frame in a child process (cached per
      process), so a broken GPU driver can't take the app down with it.
    * The first frame is rendered here (with ``warmup_data`` or a fresh MjData),
      which also warms up Filament's shaders (~0.5-1 s); if it raises, we fall back.
    """
    preset = get_preset(quality)
    reason = None
    force = os.environ.get("HEXAPOD_RENDER", "").strip().lower()
    if preset.backend == "classic" or force == "classic":
        reason = "classic requested" if preset.backend == "classic" else "HEXAPOD_RENDER=classic"
    else:
        missing = missing_filament_assets()
        if missing:
            reason = f"Filament assets missing {missing} in {filament_assets_dir()}"
        elif selftest:
            ok, msg = filament_selftest()
            if not ok:
                reason = f"Filament self-test failed: {msg}"
    if reason is None:
        view = None
        try:
            t0 = time.perf_counter()
            view = FilamentView(model, width, height, preset, outline=outline, far_min=far_min,
                                flags=flags)
            d = warmup_data
            if d is None:
                d = mujoco.MjData(model)
                mujoco.mj_forward(model, d)
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(model, cam)
            img = view.render(d, cam, outline=False)
            if img is None or img.shape[:2] != view.render_size[::-1]:
                raise RuntimeError("first Filament frame has the wrong shape")
            view.first_frame_s = time.perf_counter() - t0
            view.fallback_reason = None
            log.info("Filament view %dx%d (%s) ready in %.2f s", width, height, preset.name,
                     view.first_frame_s)
            return view
        except Exception as e:
            reason = f"Filament failed: {type(e).__name__}: {e}"
            if view is not None:
                try:
                    view.close()
                except Exception:
                    pass
    log.warning("Using classic renderer: %s", reason)
    cpreset = preset if preset.backend == "classic" else preset.with_(backend="classic")
    view = ClassicView(model, width, height, cpreset, outline=outline, far_min=far_min)
    view.fallback_reason = reason
    view.first_frame_s = 0.0
    return view


# --------------------------------------------------------------------- pygame blit
def blit_to_surface(img: np.ndarray, surface, dest_rect=None, *, smooth: bool = True):
    """Draw an RGB uint8 image onto a pygame surface, scaled to ``dest_rect``.

    Same size: ``pygame.image.frombuffer`` (no copy) + one blit (1.0 ms at 1920x1080,
    2.2 ms at 2560x1600, measured). Different size (render scale < 1): the source is
    converted to the destination's pixel format first and smooth-scaled straight
    into the destination (5.8 ms at 1080p from 85 %; plain smoothscale of the 24-bit
    surface + blit costs 10.7 ms). CPU upscaling therefore costs more than the GPU
    saves on the RTX 4050, which is why "high" renders at 100 %.
    Returns the rect drawn.
    """
    import pygame
    if dest_rect is None:
        dest_rect = surface.get_rect()
    dest_rect = pygame.Rect(dest_rect).clip(surface.get_rect())
    if dest_rect.width <= 0 or dest_rect.height <= 0:
        return dest_rect
    h, w = img.shape[:2]
    if not img.flags.c_contiguous:
        img = np.ascontiguousarray(img)
    src = pygame.image.frombuffer(img, (w, h), "RGB")
    if (w, h) == dest_rect.size:
        return surface.blit(src, dest_rect)
    try:
        src = src.convert(surface)
        dst = surface.subsurface(dest_rect)
        if smooth:
            pygame.transform.smoothscale(src, dest_rect.size, dst)
        else:
            pygame.transform.scale(src, dest_rect.size, dst)
        return dest_rect
    except (ValueError, pygame.error):
        scaled = (pygame.transform.smoothscale if smooth else pygame.transform.scale)(
            pygame.image.frombuffer(img, (w, h), "RGB"), dest_rect.size)
        return surface.blit(scaled, dest_rect)
