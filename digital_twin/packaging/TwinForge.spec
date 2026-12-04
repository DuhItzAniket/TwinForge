# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for TwinForge (onedir, windowed): dist/TwinForge/TwinForge.exe.

Build with ``packaging/build_exe.ps1`` (recommended: it warms the world cache first), or:

    .venv/Scripts/python.exe -m PyInstaller packaging/TwinForge.spec --noconfirm ^
        --distpath dist --workpath build/pyinstaller

Inputs (all relative to digital_twin/):
    packaging/entry.py            frozen entry (freeze_support, --render-selftest)
    packaging/TwinForge.ico       app icon (python -m hexapod_twin.app.logo)
    packaging/version_info.txt    Windows version resource (TwinForge, Aniket Kumar)
    build/world_cache_stage/      pre-generated world caches (packaging/warm_cache.py)
                                  -> shipped read-only as _internal/world_cache/
    build/bundle_text_stage/      branded copies of configs/*.json and results/*.md|json
                                  (written by this spec, see branded_copy)

Bundled for the platform: hexapod_twin (app, sensors, systems, hardware, worlds, studio, audio)
as .py + PYZ, app/assets (fonts, sounds, thumbs, heroes, figures, logo, icon), plugins/
(example sensor plugin), configs/, the results gallery, the world caches and Filament.

Filament: mujoco's _studio.pyd resolves 'filament:<name>' to
'<dir of _studio*.pyd>/assets/<name>', so the .filamat / ibl.ktx files must sit in
_internal/mujoco/studio/assets next to _internal/mujoco/studio/_studio.cp311-win_amd64.pyd.
"""
import json
import os
import shutil
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

HERE = Path(SPECPATH).resolve()            # noqa: F821  (PyInstaller global)
ROOT = HERE.parent                         # digital_twin/
SITE = Path(__import__("mujoco").__file__).resolve().parent.parent
MJ = SITE / "mujoco"

CACHE_STAGE = Path(os.environ.get("HEXAPOD_BUNDLE_CACHE", ROOT / "build" / "world_cache_stage"))
TEXT_STAGE = ROOT / "build" / "bundle_text_stage"

# ------------------------------------------------------------------ data files
datas = []
binaries = []


def add_tree(src: Path, dest: str, skip=lambda p: False):
    for p in sorted(src.rglob("*")):
        if p.is_file() and not skip(p) and "__pycache__" not in p.parts:
            rel = p.parent.relative_to(src)
            datas.append((str(p), str(Path(dest) / rel)))


# Safety net: pre-1.0 text resources may still carry the old product name.
# The product calls it "Hexapod H1 (as built)" (same mapping as studio/brand.py), so text
# resources are shipped through this branding pass. Physics values are never touched.
_BRAND_FIX = (
    ("Hexapod Twin", "TwinForge"), ("%LOCALAPPDATA%/HexapodTwin", "%LOCALAPPDATA%/TwinForge"),
)


def branded_copy(src: Path, rel: str) -> str:
    """Copy a UTF-8 text file into TEXT_STAGE/rel with the brand fixes; returns the copy."""
    txt = src.read_text(encoding="utf-8")
    for old, new in _BRAND_FIX:
        txt = txt.replace(old, new)
    if src.suffix == ".json":
        json.loads(txt)                     # must still parse
    dst = TEXT_STAGE / rel / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(txt, encoding="utf-8")
    return str(dst)


if TEXT_STAGE.exists():
    shutil.rmtree(TEXT_STAGE)

# hexapod_twin package data (app assets: fonts, sounds, thumbs, heroes, figures, logo, icon;
# hardware catalog; package READMEs)
for _src, _dest in collect_data_files("hexapod_twin", excludes=["**/__pycache__/**", "**/*.pyc"]):
    # package docs (READMEs, sound CREDITS.txt) carry the product name: ship branded copies
    if Path(_src).suffix in (".md", ".txt"):
        _src = branded_copy(Path(_src), _dest)
    datas.append((_src, _dest))
# robot configs (config.CONFIG_DIR = <_internal>/configs), branded
for f in sorted((ROOT / "configs").rglob("*")):
    if f.is_file():
        rel = str(Path("configs") / f.parent.relative_to(ROOT / "configs"))
        datas.append((branded_copy(f, rel) if f.suffix in (".json", ".md") else str(f), rel))
# sensor plugins folder (registry.plugin_dirs: <_internal>/plugins/sensors), incl. the example
add_tree(ROOT / "plugins", "plugins")
# results gallery: figures, metrics, videos, world heroes (not QA renders or screen dumps)
res = ROOT / "results"
for pat in ("*.png", "*.mp4", "*.md", "*.json"):
    for f in sorted(res.glob(pat)):
        if not f.name.startswith("_"):
            datas.append((branded_copy(f, "results") if f.suffix in (".md", ".json") else str(f), "results"))
for f in sorted((res / "worlds").glob("*.png")):
    datas.append((str(f), "results/worlds"))
# pre-generated world caches (read-only; hexapod_twin.paths.bundled_cache_dir)
if (CACHE_STAGE / "worlds").is_dir():
    add_tree(CACHE_STAGE / "worlds", "world_cache/worlds",
             skip=lambda p: ".tmp" in p.name)
else:
    print("WARNING: no world cache staged at", CACHE_STAGE, "- first launch of each world will generate it")

# mujoco: Filament materials + IBL + Studio fonts (next to _studio.pyd), plugin DLLs, core DLL
for f in sorted((MJ / "studio" / "assets").iterdir()):
    datas.append((str(f), "mujoco/studio/assets"))
for f in sorted((MJ / "plugin").glob("*.dll")):
    binaries.append((str(f), "mujoco/plugin"))
binaries.append((str(MJ / "mujoco.dll"), "mujoco"))
# pyGLFW loads glfw3.dll via ctypes from its package folder (classic renderer + legacy viewer)
for f in sorted((SITE / "glfw").glob("*.dll")):
    binaries.append((str(f), "glfw"))

# customtkinter themes/fonts (contrib hook does this too; explicit is harmless)
datas += collect_data_files("customtkinter")

# ------------------------------------------------------------------ modules
_mj_skip = ("_test", "mujoco.egl", "mujoco.osmesa", "mujoco.cgl", "mujoco.usd", "mujoco.introspect",
            "mujoco.sysid", "mujoco.studio.web", "mujoco.studio.launch_web", "mujoco.studio.dear_imgui",
            "mujoco.studio.implot", "mujoco.studio.app", "mujoco.studio.hot_reload")
hiddenimports = (
    collect_submodules("hexapod_twin", filter=lambda n: not n.split(".")[-1].startswith("test_"))
    + collect_submodules("mujoco", filter=lambda n: not any(s in n for s in _mj_skip))
    + ["mujoco.studio._studio", "mujoco.mjrf", "mujoco.rendering.filament.renderer",
       "mujoco.rendering.filament.model_scene", "mujoco.glfw", "mujoco.viewer", "glfw",
       "scipy.signal", "scipy.ndimage", "scipy.special", "scipy.spatial", "scipy.interpolate",
       "imageio_ffmpeg", "imageio.plugins.ffmpeg", "PIL.ImageTk",
       "matplotlib.backends.backend_agg", "matplotlib.backends.backend_tkagg"]
)

excludes = [
    # test / dev tooling
    "pytest", "_pytest", "pluggy", "iniconfig", "pygments", "IPython", "jupyter", "notebook",
    # deck tooling (presentation/ only)
    "pptx", "xlsxwriter", "lxml",
    # mujoco parts the app never uses
    "mujoco_studio_wasm", "mujoco.usd", "mujoco.egl", "mujoco.osmesa", "mujoco.cgl",
    "mujoco.introspect", "mujoco.sysid", "mujoco.studio.web", "mujoco.studio.web_viewer",
    "mujoco.studio.launch_web", "websockets",
    "OpenGL",                       # PyOpenGL: only mujoco.egl/osmesa need it (not on Windows)
    # unused stdlib/big optional deps
    "matplotlib.tests", "numpy.tests", "scipy.tests", "PIL.tests", "pygame.tests", "pygame.examples",
    "pygame.docs", "lib2to3", "pydoc_data", "test", "unittest.test", "setuptools", "pkg_resources",
    "distutils", "PyQt5", "PyQt6", "PySide2", "PySide6", "wx", "gi",
]

a = Analysis(  # noqa: F821
    [str(HERE / "entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={"matplotlib": {"backends": ["Agg", "TkAgg"]}},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
    # ship hexapod_twin as .py too: pkgutil world/sensor discovery and tracebacks see real files
    module_collection_mode={"hexapod_twin": "pyz+py"},
)

# drop mujoco docs/tests/testdata/headers if any slipped in through hooks
_drop = ("mujoco/doc/", "mujoco/testdata/", "mujoco/include/", "mujoco_studio_wasm", "mujoco/usd/")
a.datas = [d for d in a.datas if not any(s in d[0].replace("\\", "/") + "/" for s in _drop)]

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TwinForge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(HERE / "TwinForge.ico"),
    version=str(HERE / "version_info.txt"),
    contents_directory="_internal",
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="TwinForge",
)
