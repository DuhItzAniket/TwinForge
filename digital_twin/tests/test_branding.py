"""TwinForge branding, data-folder migration, Robot Library and launcher commands.

Headless (SDL dummy video driver, temporary user-data folder). Everything here is the UI
of a simulation.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def dummy_display(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setenv("HEXAPOD_TWIN_DATA", str(tmp_path / "data"))
    import hexapod_twin.input  # noqa: F401  (SDL hints before pygame.init)
    import pygame
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((1600, 900))
    yield screen
    pygame.display.quit()


def test_branding_constants():
    from hexapod_twin import branding as B
    assert B.APP_NAME == "TwinForge" and B.APP_ID == "TwinForge"
    assert B.APP_SUBTITLE == "Robotics Digital Twin Studio"
    assert B.APP_AUTHOR == "Aniket Kumar" and B.CREDIT == "by Aniket Kumar"
    assert B.APP_VERSION == "1.0.0" and B.EXE_NAME == "TwinForge.exe"
    assert B.full_title("Sensor Lab").startswith("TwinForge")


def test_paths_use_twinforge_and_migrate_once(tmp_path, monkeypatch):
    from hexapod_twin import paths
    monkeypatch.delenv("HEXAPOD_TWIN_DATA", raising=False)
    monkeypatch.delenv("TWINFORGE_DATA", raising=False)
    monkeypatch.delenv("TWINFORGE_NO_MIGRATE", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    old = tmp_path / "HexapodTwin"
    (old / "logs").mkdir(parents=True)
    (old / "logs" / "hexapod_twin.log").write_text("old log")
    (old / "settings.json").write_text('{"quality": "ultra"}')
    (old / "plugins" / "sensors").mkdir(parents=True)
    (old / "plugins" / "sensors" / "mine.py").write_text("# plugin")
    k_old = old / "cache" / "worlds" / "lab" / "k_old"
    k_new = old / "cache" / "worlds" / "lab" / "k_new"
    k_old.mkdir(parents=True)
    k_new.mkdir(parents=True)
    (k_old / "a.npy").write_bytes(b"old")
    (k_new / "b.npy").write_bytes(b"new")
    import os
    os.utime(k_old, (1, 1))
    monkeypatch.setattr(paths, "_migration_checked", False)
    new = tmp_path / "TwinForge"
    assert paths.migrate_legacy_data(new, old, background_cache=False) is True
    assert (new / "settings.json").read_text() == '{"quality": "ultra"}'
    assert (new / "plugins" / "sensors" / "mine.py").is_file()
    assert (new / "cache" / "worlds" / "lab" / "k_new" / "b.npy").is_file()
    assert not (new / "cache" / "worlds" / "lab" / "k_old").exists()      # stale cache keys skipped
    assert not (new / "logs" / "hexapod_twin.log").exists()               # logs are not copied
    assert (old / "settings.json").is_file()                              # copy, never move
    (new / "settings.json").write_text('{"quality": "high"}')
    assert paths.migrate_legacy_data(new, old, background_cache=False) is False   # only once
    assert (new / "settings.json").read_text() == '{"quality": "high"}'
    assert paths.user_data_dir() == new
    assert paths.APP_NAME == "TwinForge"


def test_projects_and_launch_commands():
    from hexapod_twin.app import projects as PR
    from hexapod_twin.app.main import build_parser
    from hexapod_twin.app.menu import sensor_lab_command, studio_command
    ids = [p.id for p in PR.PROJECTS]
    for pid in ("hexapod_h1", "hexapod_mk2", "quadruped", "octopod", "custom", "rover", "arm", "drone"):
        assert pid in ids
    assert {p.id for p in PR.roadmap()} == {"rover", "arm", "drone"}
    assert PR.get("rover").id == PR.DEFAULT_PROJECT and PR.get("nope").id == PR.DEFAULT_PROJECT
    for p in PR.available():
        if p.config:
            assert PR.config_path(p) is not None, p.config
    h1 = PR.get("hexapod_h1")
    lab_pj, fell_back = PR.sensor_lab_project(h1)
    assert fell_back and lab_pj.id == "hexapod_mk2"
    assert PR.sensor_lab_project(PR.get("hexapod_mk2")) == (PR.get("hexapod_mk2"), False)
    cfg = PR.config_path(lab_pj)
    cmd = sensor_lab_command(cfg, "forest", "high")
    assert cmd[:3] == [sys.executable, "-m", "hexapod_twin.sensors.lab"]
    assert cmd[cmd.index("--config") + 1] == str(cfg) and cmd[cmd.index("--world") + 1] == "forest"
    sc = studio_command(cfg)
    assert "--studio" in sc and sc[sc.index("--config") + 1] == str(cfg)
    a = build_parser().parse_args(["--project", "hexapod_mk2", "--world", "forest"])
    assert a.project == "hexapod_mk2"
    assert "--sensor-lab" in build_parser().format_help()


def test_logo_renders_all_icon_sizes(tmp_path):
    from PIL import Image
    from hexapod_twin.app import logo
    for size in (16, 32, 48, 64, 256):
        im = logo.render_mark(size)
        assert im.size == (size, size) and im.mode == "RGBA"
        assert im.getpixel((size // 2, size // 2))[3] == 255          # opaque centre
        assert im.getpixel((0, 0))[3] == 0                            # transparent corner (hexagon)
    ico = logo.write_ico(tmp_path / "t.ico")
    sizes = Image.open(ico).info.get("sizes")
    assert (16, 16) in sizes and (256, 256) in sizes


def test_menu_projects_and_systems_screens(dummy_display, monkeypatch):
    monkeypatch.setenv("TWINFORGE_SMOKE_NO_SPAWN", "1")
    from hexapod_twin.app.menu import MenuApp, MenuSmoke, ProjectsScreen, SystemsAnalysisScreen, VALIDATION_PAGE
    from hexapod_twin.app.settings import Settings
    st = Settings()
    st.sound = False
    app = MenuApp(dummy_display, st, None, smoke=MenuSmoke(None))
    app.smoke.gen = iter(())          # no scripted tour: drive it by hand
    app.backdrop.set_world(app.current_world(), dummy_display.get_size(), instant=True)
    main = app.top
    main.focus = main.row_index("projects")
    main.nav("accept")
    assert isinstance(app.top, ProjectsScreen)
    for _ in range(3):
        app.frame(1 / 60)
    scr = app.top
    scr.focus = [p.id for p in scr.items].index("hexapod_mk2")
    scr.nav("accept")
    assert app.top is main and app.project.id == "hexapod_mk2" and st.project == "hexapod_mk2"
    # sensor lab with the Mk2 (has sensors): command recorded, nothing spawned
    main.focus = main.row_index("sensorlab")
    main.nav("accept")
    assert app.launched and "--config" in app.launched[-1]
    assert app.launched[-1][app.launched[-1].index("--config") + 1].endswith("hexapod_mk2_sensors.json")
    # systems analysis + validation report
    main.focus = main.row_index("results")
    main.nav("accept")
    sa = app.top
    assert isinstance(sa, SystemsAnalysisScreen) and VALIDATION_PAGE in sa.files
    sa.index = sa.files.index(VALIDATION_PAGE)
    import time
    t0 = time.time()
    while sa.report is None and sa.report_err is None and time.time() - t0 < 20:
        app.frame(1 / 30)
    assert sa.report is not None, sa.report_err
    assert sa.report["summary"]["verdict"] in ("PASS", "WARN", "FAIL") and sa.report["checks"]
    app.frame(1 / 30)
    app.pop()
    # start request carries the project's config
    main.focus = main.row_index("start")
    main.nav("accept")
    for _ in range(40):
        app.frame(1 / 30)
        if app.result:
            break
    assert app.result["project"] == "hexapod_mk2" and app.result["config"].endswith("hexapod_mk2_sensors.json")
    assert not app.errors, app.errors


def test_no_forbidden_user_visible_strings():
    """The app front end uses product wording only (brand guideline)."""
    files = [ROOT / "hexapod_twin" / "branding.py", ROOT / "hexapod_twin" / "paths.py",
             ROOT / "hexapod_twin" / "__main__.py", ROOT / "TwinForge.bat", ROOT / "HexapodTwin.bat"]
    files += sorted((ROOT / "hexapod_twin" / "app").glob("*.py"))
    bad = re.compile(r"\bR\.?V\.?\s?U(niversity)?\b|\bdemo\b", re.I)
    allowed = ("demo_", "_demo")                   # internal identifiers only
    hits = []
    for f in files:
        if f.name in ("hud.py", "simulator.py", "overlay.py", "minimap.py", "sound.py"):
            continue                                  # owned by the simulator, audited separately
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if bad.search(line) and not any(a in line for a in allowed):
                hits.append(f"{f.name}:{i}: {line.strip()}")
    assert not hits, "\n".join(hits)
