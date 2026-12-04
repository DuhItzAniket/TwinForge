"""Hexapod Twin app front end: settings persistence, theme helpers and a headless menu run.

Uses SDL's dummy video driver (no window) and a temporary user-data folder; no gamepad or
audio device is needed. Everything here is the UI of a simulation.
"""
import json
import os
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
    screen = pygame.display.set_mode((1280, 720))
    yield screen
    pygame.display.quit()


def test_settings_roundtrip_and_runtime_attrs(tmp_path):
    from hexapod_twin.app.settings import Settings
    p = tmp_path / "settings.json"
    s = Settings()
    s.quality = "ultra"
    s.master_volume = 0.33
    s.audio = object()                 # runtime only, must not be saved
    s.custom_toggle = True             # unknown fields added at runtime are kept
    assert s.save(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert "audio" not in data and "gamepad" not in data and "path" not in data
    assert data["custom_toggle"] is True
    s2 = Settings.load(p)
    assert s2.quality == "ultra" and abs(s2.master_volume - 0.33) < 1e-9 and s2.custom_toggle is True
    for k in ("master_volume", "sfx_volume", "ambient_volume", "ink_outlines", "enclosure", "stick_deadzone"):
        assert hasattr(s2, k)


def test_settings_corrupt_and_invalid_values(tmp_path):
    from hexapod_twin.app.settings import Settings
    p = tmp_path / "settings.json"
    p.write_text("{ not json", encoding="utf-8")
    s = Settings.load(p)
    assert s.quality == "high"                                  # defaults
    assert list(tmp_path.glob("settings.corrupt-*.json"))        # bad file kept for inspection
    p.write_text(json.dumps({"quality": "mega", "master_volume": 7, "fullscreen": "yes",
                             "stick_deadzone": "nan", "enclosure": "oven"}), encoding="utf-8")
    s = Settings.load(p)
    assert s.quality == "high" and s.master_volume == 1.0 and s.fullscreen is True
    assert s.stick_deadzone == 0.12 and s.enclosure == "enclosed"


def test_parser_and_studio_command():
    from hexapod_twin.app.main import build_parser
    from hexapod_twin.app.menu import studio_command
    a = build_parser().parse_args(["--world", "lab", "--mode", "auto", "--smoke", "5", "--script", "drive"])
    assert a.world == "lab" and a.mode == "auto" and a.smoke == 5.0 and a.script == "drive"
    cmd = studio_command()
    assert cmd[-1] == "--studio" and cmd[0] == sys.executable


def test_theme_helpers(dummy_display):
    import pygame
    from hexapod_twin.app import theme as T
    surf = pygame.Surface((400, 200), pygame.SRCALPHA)
    T.panel(surf, pygame.Rect(10, 10, 200, 100), 1.0)
    T.button(surf, pygame.Rect(20, 120, 200, 50), "Start", 1.0, focus=1.0, primary=True)
    r = T.hint_bar(surf, (10, 190), [("A", "Select"), ("LB+RB", "World"), ("key:Esc", "Back")], 0.6,
                   anchor="bottomleft")
    assert r.w > 50
    T.logo_mark(surf, (300, 60), 80)
    assert T.ellipsize("C:/a/very/long/path/that/does/not/fit/settings.json", 14, 120).count("\u2026") == 1
    assert surf.get_at((100, 50))[3] > 0          # panel drawn


def test_menu_headless_tour(dummy_display, tmp_path):
    """Open every screen through injected navigation commands; no errors, every screen drawn."""
    from hexapod_twin.app.menu import (AboutScreen, ControllerScreen, HelpScreen, MainScreen, MenuApp,
                                       ResultsScreen, SettingsScreen)
    from hexapod_twin.app.settings import Settings
    st = Settings()
    st.sound = False
    app = MenuApp(dummy_display, st, None)
    assert app.worlds, "world registry returned nothing"
    app.backdrop.set_world(app.current_world(), dummy_display.get_size(), instant=True)
    main = app.top
    assert isinstance(main, MainScreen)
    for _ in range(3):
        app.frame(1 / 60)
    n0 = app.world_index
    main.nav("next_tab")
    assert app.world_index == min(n0 + 1, len(app.worlds) - 1)
    main.nav("prev_tab")
    for rid, cls in (("settings", SettingsScreen), ("controller", ControllerScreen), ("help", HelpScreen),
                     ("results", ResultsScreen), ("about", AboutScreen)):
        main.focus = main.row_index(rid)
        main.nav("accept")
        assert isinstance(app.top, cls)
        for _ in range(4):
            app.frame(1 / 60)
        if cls is SettingsScreen:
            app.top.nav("next_tab")
            app.top.nav("right")
            app.frame(1 / 60)
        app.pop()
        app.frame(1 / 60)
        assert app.top is main
    # mode toggle + start request
    main.focus = main.row_index("mode")
    before = st.last_mode
    main.nav("right")
    assert st.last_mode != before
    main.focus = main.row_index("start")
    main.nav("accept")
    for _ in range(40):
        app.frame(1 / 30)
        if app.result:
            break
    assert app.result and app.result["action"] == "start" and app.result["world"] == app.current_world().id
    assert not app.errors, app.errors
