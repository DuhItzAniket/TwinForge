"""Tests for hexapod_twin.audio (sound engine + procedural sound bank).

They never need a real audio device: the engine runs on SDL's ``dummy`` audio
driver, and the no-device path is forced by making ``pygame.mixer.init`` fail.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hexapod_twin.audio import (AMBIENTS, EVENTS, SURFACES, UI_SOUNDS, bank, catalog, dsp,  # noqa: E402
                                recipes)

SOUNDS = bank.assets_dir()


class Settings:
    sound = True
    master_volume = 0.8
    sfx_volume = 1.0
    ambient_volume = 0.6


@pytest.fixture
def dummy_mixer(monkeypatch):
    """pygame.mixer on SDL's dummy driver; fully shut down afterwards."""
    import pygame
    from hexapod_twin.audio import engine
    if pygame.mixer.get_init():
        pygame.mixer.quit()
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(engine, "_BACKEND_FAILED_AT", 0.0)
    yield engine
    if engine._BACKEND is not None:
        engine._BACKEND.refs = 1
        engine._release_backend(engine._BACKEND)
    pygame.mixer.quit()


# --------------------------------------------------------------------------- names
def test_spec_names():
    assert SURFACES == ("grass", "leaves", "moss", "dirt", "sand", "wet_sand", "gravel", "rock",
                        "snow", "concrete", "wood", "metal", "regolith", "water", "cactus")
    assert AMBIENTS == ("menu", "lab", "meadow", "forest", "alpine", "beach", "desert", "mars")
    for n in ("move", "select", "back", "toggle_on", "toggle_off", "error", "start", "screenshot",
              "record_start", "record_stop", "slider"):
        assert n in UI_SOUNDS
    for n in ("arm", "disarm", "mode_auto", "mode_manual", "ir_detect", "estop", "pid_off", "pid_on",
              "warning", "failure", "chirp"):
        assert n in EVENTS


def test_every_name_resolves_to_a_shipped_wav():
    keys = catalog.all_keys()
    assert len(keys) == len(set(keys))
    for s in SURFACES:
        assert catalog.resolve_surface(s) == s
        assert sum(k.startswith(f"step:{s}:") for k in keys) >= 4
        assert any(k.startswith(f"bump:{s}:") for k in keys)
    for a in AMBIENTS:
        assert catalog.resolve_ambient(a) == a
    for k in keys:
        assert (SOUNDS / catalog.file_name(k)).is_file(), k
    assert (SOUNDS / "CREDITS.txt").is_file()
    man = json.loads((SOUNDS / "manifest.json").read_text(encoding="utf-8"))
    assert set(man["files"]) == set(keys)


def test_aliases_and_fallbacks():
    assert catalog.resolve_surface("Wet-Sand") == "wet_sand"
    assert catalog.resolve_surface("boulder") == "rock"
    assert catalog.resolve_surface("tree_trunk") == "wood"
    assert catalog.resolve_surface("lava???") == catalog.FALLBACK_SURFACE
    assert catalog.resolve_surface(None) == catalog.FALLBACK_SURFACE
    assert catalog.resolve_surface("xyz", catalog.FALLBACK_BUMP) == "rock"
    assert catalog.resolve_ambient("grassland") == "meadow"
    assert catalog.resolve_ambient("mountain") == "alpine"
    assert catalog.resolve_ambient(None) is None and catalog.resolve_ambient("none") is None
    assert catalog.resolve_ambient("volcano") == catalog.FALLBACK_AMBIENT
    assert catalog.resolve_ui("hover") == "move" and catalog.resolve_ui("??") == catalog.FALLBACK_UI
    assert catalog.resolve_event("armed") == "arm" and catalog.resolve_event("??") == catalog.FALLBACK_EVENT


# --------------------------------------------------------------------------- WAV quality
def _all_wavs():
    for k in catalog.all_keys():
        x, sr = dsp.read_wav(SOUNDS / catalog.file_name(k))
        yield k, x.astype(np.float64), sr


def test_wavs_format_no_clipping_no_dc_faded():
    for k, x, sr in _all_wavs():
        assert sr == catalog.SAMPLE_RATE, k
        assert dsp.peak_db(x) < -1.0, f"{k} peak {dsp.peak_db(x):.2f} dBFS"
        assert dsp.dc_offset(x) < 1e-3, k
        if not catalog.is_loop(k):
            assert np.max(np.abs(x[:, 0])) < 2e-3 and np.max(np.abs(x[:, -1])) < 2e-3, f"{k} click at edge"
        if k.startswith("step:"):
            assert 0.04 <= x.shape[1] / sr <= 0.2, k
        if k.startswith("amb:"):
            assert 30.0 <= x.shape[1] / sr <= 60.0 and x.shape[0] == 2, k


def test_loops_are_seamless():
    for k, x, sr in _all_wavs():
        if catalog.is_loop(k):
            seam, local, _med = dsp.loop_seam(x, sr=sr)
            assert seam <= local, f"{k}: seam step {seam:.4g} > neighbouring max {local:.4g}"


def test_loudness_is_normalised_per_category():
    for k, x, sr in _all_wavs():
        lufs = dsp.loudness_integrated(x, sr) if catalog.is_loop(k) else dsp.loudness_short_max(x, sr=sr)
        assert abs(lufs - catalog.loudness_target(k)) < 1.0, f"{k}: {lufs:.1f} LUFS"


def test_footstep_variations_really_differ():
    for s in SURFACES:
        xs = [dsp.read_wav(SOUNDS / catalog.file_name(catalog.step_key(s, v)))[0][0]
              for v in range(1, catalog.STEP_VARIANTS + 1)]
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                n = min(len(xs[i]), len(xs[j]))
                c = np.corrcoef(xs[i][:n], xs[j][:n])[0, 1]
                assert abs(c) < 0.9, f"{s} v{i + 1}/v{j + 1} nearly identical (r={c:.2f})"


def test_synthesis_is_deterministic_and_regenerates(tmp_path):
    a, info = recipes.render("step:gravel:2")
    b, _ = recipes.render("step:gravel:2")
    assert np.array_equal(a, b) and info["peak_db"] < -1.0
    p = bank.generate("bump:wood:1", tmp_path)
    x, sr = dsp.read_wav(p)
    assert p.is_file() and sr == 44100 and x.shape[1] > 1000


# --------------------------------------------------------------------------- engine
def _exercise(a):
    """Call the whole public API; nothing may raise."""
    for n in UI_SOUNDS + ("not-a-sound",):
        a.ui(n)
    for n in EVENTS + ("not-an-event",):
        a.event(n)
    for s in SURFACES + ("unknown_floor", None):
        a.footstep(s, 0.7, -0.5)
        a.bump(s)
    for a_id in AMBIENTS + ("grassland", "volcano", None):
        a.set_ambient(a_id)
        a.update(0.016)
    for cur in (0.0, 5.4, 10.6, 13.9, float("nan"), -3, "x"):
        a.servos(cur, True)
    a.set_volumes(master=0.5, sfx=0.9, ambient=0.3)
    a.set_volumes(master="bad")
    a.pause_all()
    a.resume_all()
    a.update(0.016)
    a.close()
    a.close()                       # idempotent
    a.ui("select")                  # after close: still a no-op, no raise


def test_engine_api_with_dummy_driver(dummy_mixer):
    from hexapod_twin.audio import AudioEngine
    a = AudioEngine(Settings())
    assert a.available, a.status
    assert a.ui("select") is True
    assert a.event("arm") is True
    assert a.footstep("grass", 0.8, 0.3) is True
    a.set_ambient("meadow")
    assert a.ambient == "meadow"
    _exercise(a)


def test_engine_handles_share_one_backend(dummy_mixer):
    from hexapod_twin.audio import AudioEngine
    a, b = AudioEngine(Settings()), AudioEngine({"sound": True})
    assert a._b is b._b and a._b.refs == 2
    b.close()
    assert a.available and a.ui("back")
    a.close()
    assert dummy_mixer._BACKEND is None


def test_engine_noop_when_mixer_fails(monkeypatch):
    import pygame
    from hexapod_twin.audio import AudioEngine, engine
    if pygame.mixer.get_init():
        pygame.mixer.quit()
    monkeypatch.setattr(engine, "_BACKEND_FAILED_AT", 0.0)

    def boom(*a, **k):
        raise pygame.error("No available audio device")
    monkeypatch.setattr(pygame.mixer, "init", boom)
    a = AudioEngine(Settings())
    assert not a.available and "no audio device" in a.status
    assert a.ui("select") is False and a.footstep("sand") is False
    _exercise(a)


def test_null_engine_and_sound_off(dummy_mixer):
    from hexapod_twin.audio import AudioEngine, NullAudioEngine
    n = NullAudioEngine(Settings())
    assert not n.available
    _exercise(n)
    s = Settings()
    s.sound = False
    a = AudioEngine(s)
    assert not a.available and "off" in a.status
    assert a.ui("select") is False
    a.set_ambient("forest")
    s.sound = True                  # switched on later in the settings screen
    a._next_sync = 0.0
    a.update(0.016)
    assert a.available and a._b.amb_id == "forest"
    a.close()


def test_footstep_rate_limiting(dummy_mixer, monkeypatch):
    from hexapod_twin.audio import AudioEngine
    clock = [1000.0]
    monkeypatch.setattr(dummy_mixer.time, "perf_counter", lambda: clock[0])
    a = AudioEngine(Settings())
    # one tripod: 6 touchdowns reported in the same frame -> at most 3 layered steps
    played = [a.footstep("rock", 1.0, p) for p in (-0.5, 0.0, 0.5, -0.2, 0.2, 0.1)]
    assert played == [True, True, True, False, False, False]
    # machine-gun calls every 10 ms for 1 s -> capped well below 1 per call
    n = 0
    for _ in range(100):
        clock[0] += 0.01
        n += a.footstep("sand", 1.0)
    assert n <= 3 * 9 + 6, n          # <= 3 per 120 ms window and ~9/s sustained
    assert n <= catalog.STEP_VARIANTS * 10
    # a real tripod gait (1.2 s period -> a tripod every 0.6 s) is never throttled
    clock[0] += 1.0
    ok = 0
    for _ in range(10):
        clock[0] += 0.6
        ok += sum(a.footstep("grass", 0.8, p) for p in (-0.4, 0.0, 0.4))
    assert ok == 30
    assert a.footstep("grass", 0.0) is False          # zero strength: silent
    # per-sound cooldown: two 'move' ticks in the same instant -> one plays
    clock[0] += 1.0
    assert a.ui("move") is True and a.ui("move") is False
    a.close()


def test_pan_gains():
    from hexapod_twin.audio.engine import pan_gains
    assert pan_gains(0.0) == pytest.approx((1.0, 1.0))
    l, r = pan_gains(1.0)
    assert l == pytest.approx(0.0, abs=1e-9) and r == pytest.approx(1.0)
    l, r = pan_gains(-1.0)
    assert r == pytest.approx(0.0, abs=1e-9) and l == pytest.approx(1.0)
    assert pan_gains(5)[0] == pytest.approx(0.0, abs=1e-9)
