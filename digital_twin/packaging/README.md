# Packaging TwinForge for Windows

This folder turns the Python sources into the Windows app **TwinForge**, *Robotics Digital Twin Studio*, by Aniket Kumar:

- `dist/TwinForge/TwinForge.exe`: PyInstaller onedir build, windowed (no console), with the TwinForge icon and version info (product TwinForge, company Aniket Kumar);
- `../installer/TwinForge_Setup_1.0.0.exe`: Inno Setup 6, per-user, no admin rights needed.

Everything the app shows is a simulation. The worlds are simulated test environments, and thermal and power figures are model estimates.

## One-command rebuild

```powershell
cd TwinForge\digital_twin
powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1                  # cache -> exe -> smoke -> installer
powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1 -RenderWorlds    # also re-render thumbnails/heroes
powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1 -Icon -FreshCache -SkipInstaller
```

A rebuild takes about 4 minutes with a warm cache: PyInstaller about 90 s, Inno Setup about 2 minutes, plus the smoke test. Re-rendering the worlds adds about 2 minutes, and a fresh cache adds about 2-3 minutes.

`build_exe.ps1` runs these steps in order:

| Step | Script | What it does |
|---|---|---|
| 1 (opt.) | `scripts/render_worlds.py --all` + `menu.sync_heroes()` | Regenerates `hexapod_twin/app/assets/thumbs/*.jpg`, `results/worlds/*.png` and `app/assets/heroes/*.jpg`. |
| 2 (opt.) | `python -m hexapod_twin.app.logo` | Redraws the TwinForge mark: `app/assets/logo.png`, `icon.png`, `app/assets/TwinForge.ico` and `packaging/TwinForge.ico` (16-256 px). `packaging/make_icon.py` does the same and also writes the preview `icon_sheet.png`. |
| 3 | `packaging/warm_cache.py` | Builds every world from `worlds.list_worlds()` into `build/world_cache_stage/` and prunes stale cache keys, so exactly one key is kept per world. |
| 4 | `packaging/TwinForge.spec` | Runs PyInstaller. It bundles the staged cache as `_internal/world_cache/` and ships branded copies of the text resources (see below). |
| 5 | (inline) | Copies `../firmware` to `dist/TwinForge/firmware`. The Studio's Config.h export reads `firmware/HexapodMain/Config.h` relative to the app. Also copies `LICENSE_NOTICE.txt`. |
| 6 | (inline) | Smoke test: `TwinForge.exe --smoke 15 --world lab --mode auto` must exit 0. |
| 7 | `packaging/installer.iss` | Compiles the installer with `ISCC.exe`. |

To verify an installer on this PC (removes the previous build, silent install, then checks and smoke runs from the installed exe):

```powershell
powershell -ExecutionPolicy Bypass -File packaging\verify_install.ps1     # writes build\verify_install\verify_install.json
```

`verify_install.ps1` checks, in order:

1. The previous product (installed as "Hexapod Twin" in `%LOCALAPPDATA%\Programs\HexapodTwin`) is removed with `unins000.exe /VERYSILENT /SUPPRESSMSGBOXES`, and its desktop and Start-menu shortcuts are gone.
2. The installer exits 0, `TwinForge.exe` exists, and its version resource says product TwinForge, company Aniket Kumar.
3. The shortcuts exist with the right targets and arguments: desktop **TwinForge**; Start menu **TwinForge**, **TwinForge Studio** (`--studio`), **TwinForge Sensor Lab** (`--sensor-lab`) and **Uninstall TwinForge**.
4. Smoke runs of the installed exe: lab AUTO, grassland MANUAL with `--script drive`, the failure scenario (`--script failure`, must reach the alert), the Sensor Lab started from its shortcut (`--smoke 12`), and the Studio started from its shortcut (`--smoke`). Every 3D run must report the Filament backend with no fallback.
5. Logs were written to `%LOCALAPPDATA%\TwinForge\logs`, and the old `%LOCALAPPDATA%\HexapodTwin\logs` was not touched.

## Prerequisites

- `digital_twin/.venv` (CPython 3.11) with `requirements.txt`, which includes `pyinstaller` 6.22.
- Inno Setup 6. It was installed per user with
  `winget install -e --id JRSoftware.InnoSetup --silent --accept-package-agreements --accept-source-agreements --scope user`
  and lives at `%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe`.
- An OpenGL 4.x GPU. Filament renders the world thumbnails.

## What goes into the bundle (and why)

| Item | Where in `_internal/` | Notes |
|---|---|---|
| mujoco core | `mujoco/mujoco.dll`, `mujoco/*.pyd`, `mujoco/plugin/*.dll` | `mujoco/__init__.py` loads `mujoco.dll` and the plugin dir relative to its own `__file__`. |
| Filament | `mujoco/studio/_studio.cp311-win_amd64.pyd` + `mujoco/studio/assets/*.filamat, ibl.ktx, *.ttf` | `_studio.pyd` resolves `filament:<name>` to `<dir of _studio.pyd>/assets/<name>`, and `MUJOCO_STUDIO_ASSETS_DIR` is ignored. A missing `.filamat` kills the process with no Python exception, so the assets **must** sit next to the pyd. `TwinForge.exe --render-selftest` prints `FILAMENT_OK`. |
| glfw | `glfw/glfw3.dll` | pyGLFW loads it through ctypes, so PyInstaller cannot see it. The classic OpenGL fallback and `--legacy` (mujoco.viewer) need it. |
| pygame-ce, SDL2 | root | Handled by pygame's own PyInstaller hook. |
| customtkinter, Tcl/Tk | `customtkinter/`, `_tcl_data`, `_tk_data` | Used by the Studio. |
| matplotlib (Agg, TkAgg), scipy, PIL | as usual | |
| imageio-ffmpeg | `imageio_ffmpeg/binaries/ffmpeg-*.exe` (~100 MB) | Used for F9 MP4 recording. |
| `hexapod_twin` | `hexapod_twin/` (as `.py` **and** in the PYZ) | The whole platform: app, Studio, `sensors/` (built-in sensor suite + Sensor Lab), `systems/` (actuators, power tree, thermal network), `hardware/` (catalogue + validator), `worlds/`, `audio/`. Shipping the `.py` files keeps `pkgutil` world and sensor discovery and the tracebacks working. Package data: `app/assets` (fonts, **sounds**, thumbs, heroes, figures, logo, `icon.png`, `TwinForge.ico`) and `hardware/catalog.json`. |
| configs | `configs/` | `config.CONFIG_DIR = <_internal>/configs` (H1, H1 + systems, Mk2 sensors, quadruped, octopod). |
| plugins | `plugins/` (incl. `plugins/sensors/example_gas_sensor.py`) | `sensors.registry.plugin_dirs()` scans `<_internal>/plugins/sensors` and `%LOCALAPPDATA%\TwinForge\plugins\sensors`. |
| results gallery | `results/*.png, *.mp4, *.md, *.json`, `results/worlds/*.png` | Used by Systems Analysis and the validator (`metrics.json`). QA renders, `screens/` and `data/` are left out. |
| world caches | `world_cache/worlds/<id>/<key>/` (~680 MB) | See below. |

The spec leaves out: pytest, the deck tooling (pptx, xlsxwriter, lxml), PyOpenGL (only EGL/OSMesa need it), and the mujoco parts the app never uses (`doc`, `testdata`, `include`, `usd`, `introspect`, `sysid`, the web viewer, `mujoco_studio_wasm`, `*_test.py`).

### Branded text resources

The source robot configs, `results/metrics.json` / `METRICS.md` and some package docs still carry the robot's historical display name. The spec ships **branded copies** of these text files (written to `build/bundle_text_stage/`): the display name becomes "Hexapod H1 (as built)" (the same mapping the Studio uses), and the old product name becomes TwinForge. JSON copies are re-parsed to make sure they stay valid; numbers are never changed. The sources in the repository are left as they are.

### Bundled world caches

`hexapod_twin.paths.bundled_cache_dir()` returns `<_internal>/world_cache`. `hexapod_twin.worlds.cache.WorldCache` looks there **read-only** after the writable user cache (`%LOCALAPPDATA%\TwinForge\cache`).

From source, the cache key also hashes the generator sources. When frozen it uses only the explicit `VERSION` numbers, and the bundled folders are matched through the `versions` stored in their `manifest.json`. That is why `warm_cache.py` keeps exactly one key per world.

If a world author changes a generator **without** bumping that world's `VERSION`, the bundled cache is stale. Rebuild with `build_exe.ps1` (or `-FreshCache`) after any world change.

## Frozen-app behaviour

- **Entry point.** `packaging/entry.py` runs `multiprocessing.freeze_support()` (the Studio's auto-tune spawn workers need it), handles `--render-selftest`, and then calls `hexapod_twin.app.main.main()`. All arguments work as they do from source: `--studio`, `--sensor-lab`, `--project`, `--legacy`, `--world/--mode/--config`, `--smoke/--screenshot/--script`, `--quality`, `--fullscreen/--windowed/--size`.
- **No console.** The PE subsystem is 2 (Windows GUI). Logs go to `%LOCALAPPDATA%\TwinForge\logs\hexapod_twin.log` and `faulthandler.log`. Captures go to `Documents\TwinForge`. On first start, settings and caches from an older `%LOCALAPPDATA%\HexapodTwin` folder are copied over once.
- **Studio exports.** Config.h and MJCF exports are written to `<install>\_internal\exports`. That folder is writable because the install is per user.

## Installer (`installer.iss`)

- Per-user install, no admin rights: `PrivilegesRequired=lowest`, installing to `{localappdata}\Programs\TwinForge`.
- Start menu "TwinForge" folder with these shortcuts:
  - **TwinForge** (the platform launcher);
  - **TwinForge Studio** (`TwinForge.exe --studio`);
  - **TwinForge Sensor Lab** (`TwinForge.exe --sensor-lab`);
  - **Uninstall TwinForge**.
- Desktop shortcut **TwinForge**, checked by default.
- Uninstaller, registered under Apps & features as "TwinForge".
- App name "TwinForge", version 1.0.0, publisher "Aniket Kumar".
- If the previous build is still installed (`{localappdata}\Programs\HexapodTwin\unins000.exe`), setup removes it silently before installing.
- Compression: LZMA2/max, solid.
- Silent install: `TwinForge_Setup_1.0.0.exe /VERYSILENT /SUPPRESSMSGBOXES /CURRENTUSER /NORESTART`.
- Reinstalling replaces `_internal` completely, so no stale cache or code is left behind.
- Uninstalling removes the app folder. User data in `%LOCALAPPDATA%\TwinForge` (settings, logs, cache) and `Documents\TwinForge` (captures) is kept on purpose.

## Troubleshooting

| Symptom | Fix |
|---|---|
| App closes instantly, no window | Read `%LOCALAPPDATA%\TwinForge\logs\faulthandler.log` and `hexapod_twin.log`. Run `TwinForge.exe --render-selftest > st.txt` to check Filament. |
| "classic" renderer shown in the HUD | Filament failed to start, and the reason is in the log (`fallback_reason`). The app still works through the OpenGL 1.5 fallback. |
| A world takes about 20 s on first load | Its bundled cache did not match (VERSION bumped after the build). Rebuild the package. |
| `ISCC.exe` not found | Install Inno Setup 6 (see Prerequisites). |
