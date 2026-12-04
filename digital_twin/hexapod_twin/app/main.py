"""TwinForge application entry point (``python -m hexapod_twin`` / ``TwinForge.exe``).

::

    python -m hexapod_twin                                  # main menu (platform launcher)
    python -m hexapod_twin --world lab --mode auto          # skip the menu
    python -m hexapod_twin --project hexapod_mk2 --world forest   # a Robot Library project
    python -m hexapod_twin --studio [studio args...]        # TwinForge Studio (in-process)
    python -m hexapod_twin --sensor-lab [lab args...]       # Sensor Lab (in-process)
    python -m hexapod_twin --legacy [sim_app args...]       # the v1 viewer (sim_app)
    python -m hexapod_twin --smoke 20 --screenshot DIR      # menu tour + 20 s lab/auto sim, exit 0 on success
    python -m hexapod_twin --smoke 15 --world lab --mode auto --script drive --screenshot DIR

Start-up order (matters):

1. Windows per-monitor-v2 DPI awareness (crisp 2560x1600 at 175 %), before any window.
2. ``import hexapod_twin.input`` puts the SDL joystick hints into the environment,
   then ``audio.pre_init()`` (low-latency mixer), then ``pygame.init()``.
3. Settings (``user_data_dir()/settings.json``), the display, one
   ``GamepadManager`` and one ``AudioEngine``.

Shared objects handed to the simulator (contract with sim-hud)::

    run_simulator(screen, settings, world_id, mode, gamepad, config_path=..., smoke=..., clock=...)

* ``settings.audio``   : the single AudioEngine (runtime attribute, never saved to JSON).
  The simulator should do ``audio = getattr(settings, "audio", None)``.
* ``settings.gamepad`` : the same GamepadManager that is passed as ``gamepad``.

Errors: everything is logged to ``user_data_dir()/logs/hexapod_twin.log`` (rotating),
and an exception shows a friendly in-window error screen with the log path instead of a
silent crash. When frozen there is no console window (PyInstaller ``--windowed``).
"""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger("hexapod_twin.app")

QUALITIES = ("ultra", "high", "performance", "classic")
SCRIPTS = ("none", "drive", "auto", "tour", "failure", "pages")


# =====================================================================================
# arguments
# =====================================================================================
def build_parser() -> argparse.ArgumentParser:
    from .. import branding as B
    ap = argparse.ArgumentParser(
        prog=B.EXE_STEM if getattr(sys, "frozen", False) else "python -m hexapod_twin",
        description=f"{B.APP_NAME}: {B.APP_SUBTITLE}, {B.CREDIT}. {B.TAGLINE} (simulation).")
    ap.add_argument("--studio", action="store_true",
                    help="open TwinForge Studio (configurator); all other arguments go to the Studio")
    ap.add_argument("--sensor-lab", action="store_true",
                    help="open the Sensor Lab; all other arguments go to hexapod_twin.sensors.lab")
    ap.add_argument("--project", default=None, metavar="ID",
                    help="Robot Library project (hexapod_h1, hexapod_mk2, quadruped, octopod); --config wins")
    ap.add_argument("--legacy", action="store_true",
                    help="open the v1 viewer (sim_app); all other arguments go to sim_app")
    ap.add_argument("--world", default=None, help="world id: skip the menu and start the simulation")
    ap.add_argument("--mode", default=None, choices=("auto", "manual"), help="start mode (with --world)")
    ap.add_argument("--config", default=None, metavar="PATH", help="robot JSON (default configs/hexapod_default.json)")
    ap.add_argument("--quality", default=None, choices=QUALITIES, help="render quality preset")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fullscreen", action="store_true", help="fullscreen at native resolution")
    g.add_argument("--windowed", action="store_true", help="windowed")
    ap.add_argument("--size", default=None, metavar="WxH", help="window size for --windowed (e.g. 1920x1080)")
    ap.add_argument("--smoke", type=float, default=None, metavar="SECONDS",
                    help="automated run for testing; exits 0 on success")
    ap.add_argument("--screenshot", default=None, metavar="DIR", help="screenshots + JSON summary go here (smoke)")
    ap.add_argument("--script", default="none", choices=SCRIPTS, help="smoke script for the simulator")
    ap.add_argument("--menu-only", action="store_true", help="with --smoke: tour the menu but do not start the sim")
    ap.add_argument("--no-sound", action="store_true", help="start with sound off (not saved)")
    ap.add_argument("--settings", default=None, metavar="PATH", help="settings JSON (default: user data folder)")
    ap.add_argument("--debug", action="store_true", help="verbose logging")
    return ap


# =====================================================================================
# platform setup
# =====================================================================================
def set_dpi_awareness() -> str:
    """Per-monitor v2 DPI awareness (Windows 10 1703+), with fallbacks. Call before any window."""
    if sys.platform != "win32":
        return "n/a"
    import ctypes
    try:
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):   # PER_MONITOR_AWARE_V2
            return "per-monitor-v2"
    except Exception:
        pass
    try:
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return "per-monitor"
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
        return "system"
    except Exception:
        return "unaware"


def setup_logging(debug: bool = False) -> Path:
    from .. import paths
    logp = paths.logs_dir() / "hexapod_twin.log"
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    have = {type(h) for h in root.handlers}
    try:
        if logging.handlers.RotatingFileHandler not in have:
            fh = logging.handlers.RotatingFileHandler(logp, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
            fh.setFormatter(fmt)
            root.addHandler(fh)
    except Exception:
        pass
    if sys.stderr is not None and not any(isinstance(h, logging.StreamHandler)
                                          and not isinstance(h, logging.FileHandler) for h in root.handlers):
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        sh.setLevel(logging.WARNING if not debug else logging.DEBUG)
        root.addHandler(sh)
    # faulthandler: native crashes (e.g. a GL driver) still leave a trace in the log folder
    try:
        import faulthandler
        global _FAULT_FH
        _FAULT_FH = open(paths.logs_dir() / "faulthandler.log", "w", encoding="utf-8")
        faulthandler.enable(_FAULT_FH)
    except Exception:
        pass

    def _hook(et, ev, tb):
        logging.getLogger("hexapod_twin").critical("uncaught exception:\n%s", "".join(traceback.format_exception(et, ev, tb)))
    sys.excepthook = _hook

    def _thook(args):
        logging.getLogger("hexapod_twin").error("exception in thread %s:\n%s", getattr(args.thread, "name", "?"),
                                                "".join(traceback.format_exception(args.exc_type, args.exc_value,
                                                                                   args.exc_traceback)))
    threading.excepthook = _thook
    return logp


_FAULT_FH = None


def message_box(title: str, text: str) -> None:
    """Last-resort error report when no pygame window exists (works without a console)."""
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)
            return
    except Exception:
        pass
    try:
        print(f"{title}: {text}", file=sys.stderr)
    except Exception:
        pass


# =====================================================================================
# display
# =====================================================================================
class Display:
    """Creates / switches the pygame window (windowed <-> borderless-native fullscreen)."""

    def __init__(self, size_override: Optional[tuple] = None) -> None:
        import pygame
        self.pg = pygame
        self.size_override = size_override
        try:
            self.desktop = tuple(pygame.display.get_desktop_sizes()[0])
        except Exception:
            info = pygame.display.Info()
            self.desktop = (info.current_w or 1920, info.current_h or 1080)

    def windowed_size(self, settings) -> tuple:
        if self.size_override:
            return self.size_override
        dw, dh = self.desktop
        if settings.window_w and settings.window_h:
            return (min(settings.window_w, dw), min(settings.window_h, dh))
        w = min(1920, int(dw * 0.86))
        h = min(int(w * 9 / 16), int(dh * 0.86))
        w = min(w, int(h * 16 / 9))
        return (w, h)

    def apply(self, settings):
        pg = self.pg
        if settings.fullscreen:
            os.environ["SDL_VIDEO_CENTERED"] = "0"
            scr = pg.display.set_mode(self.desktop, pg.FULLSCREEN)
        else:
            os.environ["SDL_VIDEO_CENTERED"] = "1"
            flags = pg.RESIZABLE if not self.size_override else 0
            scr = pg.display.set_mode(self.windowed_size(settings), flags)
        return scr


# =====================================================================================
# simulator hand-off
# =====================================================================================
def _simulator():
    """Import ``run_simulator`` (sim-hud). Raises ImportError with a clear message if missing."""
    try:
        from .simulator import run_simulator
    except ImportError as e:
        raise ImportError(f"the simulator module is not available ({e})") from e
    return run_simulator


def run_sim(screen, settings, world_id: str, mode: str, gamepad, *, config_path=None, smoke=None, clock=None) -> str:
    run_simulator = _simulator()
    import pygame
    try:
        pygame.key.set_repeat(0, 0)
    except Exception:
        pass
    log.info("starting simulator: world=%s mode=%s quality=%s smoke=%s", world_id, mode, settings.quality, smoke)
    LAST_SIM["summary"] = None
    res = run_simulator(screen, settings, world_id, mode, gamepad, config_path=config_path, smoke=smoke, clock=clock)
    LAST_SIM["summary"] = getattr(run_simulator, "last_summary", None)
    log.info("simulator returned %r", res)
    return res if res in ("menu", "quit") else "menu"


LAST_SIM: Dict[str, Any] = {"summary": None}


def _sim_ok(summary: Dict[str, Any]) -> bool:
    """Record the simulator's own smoke summary; False if it reported failure."""
    ss = LAST_SIM.get("summary")
    if isinstance(ss, dict):
        summary["sim"] = {k: ss.get(k) for k in ("ok", "world", "visited", "fps_p50", "fps_p5", "rtf", "errors",
                                                 "screenshots", "renderer", "backend") if k in ss}
        return bool(ss.get("ok", True))
    return True


# =====================================================================================
# main
# =====================================================================================
def _parse_size(s: Optional[str]):
    if not s:
        return None
    try:
        w, h = s.lower().split("x")
        return (max(320, int(w)), max(240, int(h)))
    except Exception:
        return None


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # --studio / --legacy: hand everything else to those programs unchanged
    if "--studio" in argv:
        rest = [a for a in argv if a != "--studio"]
        set_dpi_awareness()
        try:
            setup_logging("--debug" in rest)
        except Exception:
            pass
        from ..studio.app import main as studio_main
        return int(studio_main(rest) or 0)
    if "--sensor-lab" in argv:
        rest = [a for a in argv if a != "--sensor-lab"]
        set_dpi_awareness()
        try:
            setup_logging("--debug" in rest)
        except Exception:
            pass
        from ..sensors.lab import main as lab_main
        return int(lab_main(rest) or 0)
    if "--legacy" in argv:
        rest = [a for a in argv if a != "--legacy"]
        from ..sim_app import main as legacy_main
        return int(legacy_main(rest) or 0)

    args = build_parser().parse_args(argv)
    try:
        logp = setup_logging(args.debug)
    except Exception:
        logp = None
    dpi = set_dpi_awareness()
    from .. import branding as B
    log.info("%s %s starting (argv=%s, frozen=%s, dpi=%s)", B.APP_NAME, B.APP_VERSION, argv,
             getattr(sys, "frozen", False), dpi)
    smoke_mode = args.smoke is not None
    t_start = time.perf_counter()
    summary: Dict[str, Any] = {"ok": False, "argv": argv, "errors": []}
    shot_dir = Path(args.screenshot) if args.screenshot else None

    # ---- pygame + input + audio (order matters, see module doc)
    try:
        os.environ.setdefault("SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS", "0")   # fullscreen survives Studio windows
        os.environ.setdefault("SDL_HINT_VIDEO_MINIMIZE_ON_FOCUS_LOSS", "0")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        from .. import input as hx_input                       # noqa: F401  (sets SDL hints)
        try:
            from ..audio import pre_init
            pre_init()
        except Exception:
            pass
        import pygame
        pygame.init()
    except Exception as e:
        log.critical("pygame failed to start: %s", traceback.format_exc())
        if not smoke_mode:
            message_box(B.APP_NAME, f"The app could not start its window system:\n{e}\n\nLog: {logp}")
        return 2

    from .settings import Settings
    settings = Settings.load(args.settings) if args.settings else Settings.load()
    if args.quality:
        settings.quality = args.quality
    if args.fullscreen:
        settings.fullscreen = True
    elif args.windowed or args.size:
        settings.fullscreen = False
    if args.mode:
        settings.last_mode = args.mode
    if args.world:
        settings.last_world = args.world
    if args.project:
        from . import projects as PR
        settings.project = PR.get(args.project).id
    sound_override = None
    if args.no_sound:
        sound_override = settings.sound
        settings.sound = False

    from . import theme as T
    display = Display(_parse_size(args.size))
    try:
        screen = display.apply(settings)
    except Exception as e:
        log.error("display mode failed (%s); retrying windowed 1280x720", e)
        settings.fullscreen = False
        display.size_override = (1280, 720)
        screen = display.apply(settings)
    pygame.display.set_caption(B.full_title())
    try:
        from .. import paths
        icon_p = paths.asset_path("icon.png")
        icon = pygame.image.load(str(icon_p)) if icon_p.is_file() else T.make_window_icon(64)
        pygame.display.set_icon(icon)
    except Exception:
        pass
    clock = pygame.time.Clock()
    _splash(screen)

    gamepad = None
    try:
        from ..input import GamepadManager
        gamepad = GamepadManager(settings)
    except Exception as e:
        log.error("gamepad manager failed: %s", e)
        summary["errors"].append(f"gamepad: {e}")
    audio = None
    try:
        from ..audio import AudioEngine
        audio = AudioEngine(settings)
    except Exception as e:
        log.error("audio engine failed: %s", e)
    settings.audio = audio
    settings.gamepad = gamepad

    rc = 0
    try:
        rc = _run(args, settings, display, gamepad, clock, logp, summary, shot_dir)
    finally:
        if sound_override is not None:
            settings.sound = sound_override
        if not smoke_mode:
            settings.save()
        try:
            if audio is not None:
                audio.close()
        except Exception:
            pass
        try:
            if gamepad is not None:
                gamepad.close()
        except Exception:
            pass
        summary["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        if smoke_mode:
            summary["ok"] = rc == 0
            _write_summary(shot_dir, summary)
        try:
            pygame.quit()
        except Exception:
            pass
    log.info("%s exiting with code %s", B.APP_NAME, rc)
    return rc


def _splash(screen) -> None:
    """A branded first frame while worlds / pads / audio initialise (~0.3-1 s)."""
    try:
        import pygame
        from . import theme as T
        W, H = screen.get_size()
        s = T.ui_scale(W, H)
        from .. import branding as B
        screen.fill(T.NAVY_DEEP)
        screen.blit(T.radial_vignette(W, H, 140, 0.35), (0, 0))
        T.logo_mark(screen, (W / 2, H / 2 - 70 * s), 170 * s)
        T.wordmark(screen, (W / 2, H / 2 + 52 * s), 48 * s, anchor="midtop")
        T.draw_text(screen, B.APP_SUBTITLE, (W / 2, H / 2 + 118 * s), 21 * s, T.GOLD_HI, "semibold",
                    anchor="center")
        T.draw_text(screen, "Loading...", (W / 2, H / 2 + 160 * s), 17 * s, T.TEXT_MUTED, "medium", anchor="center")
        T.draw_text(screen, B.CREDIT, (W / 2, H - 48 * s), 15 * s, T.TEXT_MUTED, "medium", anchor="center")
        pygame.display.flip()
        pygame.event.pump()
    except Exception:
        pass


def _project_config(settings) -> Optional[str]:
    """Robot JSON of the Robot Library project in ``settings.project`` (None = default robot)."""
    try:
        from . import projects as PR
        pj = PR.get(getattr(settings, "project", None))
        if pj.id == PR.DEFAULT_PROJECT:
            return None                     # the simulator's default robot (Hexapod H1) as before
        p = PR.config_path(pj)
        return str(p) if p else None
    except Exception:
        return None


def _write_summary(shot_dir: Optional[Path], summary: Dict[str, Any]) -> None:
    try:
        from .. import paths
        d = shot_dir or paths.logs_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / "app_smoke.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    except Exception as e:
        log.error("could not write smoke summary: %s", e)


def _run(args, settings, display, gamepad, clock, logp, summary, shot_dir) -> int:
    import pygame
    from .menu import MenuApp, MenuSmoke, error_screen, loading_screen
    smoke_mode = args.smoke is not None
    smoke_dict = None
    if smoke_mode:
        smoke_dict = {"seconds": float(args.smoke), "screenshot_dir": str(shot_dir) if shot_dir else None,
                      "script": args.script}
    errors_in_row: List[float] = []
    direct = args.world is not None
    menu = None
    while True:
        screen = pygame.display.get_surface()
        try:
            if direct:
                world, mode = args.world, (args.mode or settings.last_mode)
                direct = False
                # a short loading screen also pre-builds the world
                if menu is None:
                    menu = MenuApp(screen, settings, gamepad, clock=clock, display=display)
                cfg = args.config or _project_config(settings)
                summary["config"] = cfg
                info = loading_screen(menu, world, mode, cfg, min_seconds=0.3)
                summary["loading"] = info
                res = run_sim(pygame.display.get_surface(), settings, world, mode, gamepad,
                              config_path=cfg, smoke=smoke_dict, clock=clock)
                summary["sim_result"] = res
                if smoke_mode:
                    return 0 if _sim_ok(summary) else 1
                if res == "quit":
                    return 0
                continue
            if menu is None:
                ms = MenuSmoke(shot_dir, "lab", "auto") if smoke_mode else None
                menu = MenuApp(screen, settings, gamepad, clock=clock, smoke=ms, display=display)
            res = menu.run()
            if menu.smoke is not None:
                summary["menu"] = menu.smoke.summary(menu)
                if menu.errors:
                    summary["errors"] += menu.errors
            if res.get("action") != "start":
                return 0 if not (smoke_mode and menu.errors) else 1
            if smoke_mode and args.menu_only:
                return 0 if not menu.errors else 1
            world, mode = res["world"], res["mode"]
            settings.last_world, settings.last_mode = world, mode
            if not smoke_mode:
                settings.save()
            cfg = args.config or res.get("config") or _project_config(settings)
            summary["config"] = cfg
            summary["project"] = res.get("project")
            info = loading_screen(menu, world, mode, cfg)
            summary["loading"] = info
            sres = run_sim(pygame.display.get_surface(), settings, world, mode, gamepad,
                           config_path=cfg, smoke=smoke_dict, clock=clock)
            summary["sim_result"] = sres
            if smoke_mode:
                return 0 if (not menu.errors and _sim_ok(summary)) else 1
            if sres == "quit":
                return 0
            menu.smoke = None
            # back to the menu: the simulator may have changed the display mode
            surf = pygame.display.get_surface()
            if surf is not None:
                settings.fullscreen = bool(surf.get_flags() & pygame.FULLSCREEN)
        except SystemExit:
            raise
        except Exception as e:
            tb = traceback.format_exc()
            log.error("unhandled error:\n%s", tb)
            summary["errors"].append(f"{type(e).__name__}: {e}")
            if smoke_mode:
                try:
                    error_screen(pygame.display.get_surface(), "Smoke run failed", tb, logp, allow_menu=False,
                                 gamepad=gamepad, auto_close=1.0)
                except Exception:
                    pass
                return 1
            now = time.time()
            errors_in_row = [t for t in errors_in_row if now - t < 20] + [now]
            title = ("The simulator is not available" if isinstance(e, ImportError)
                     else "Something went wrong")
            choice = error_screen(pygame.display.get_surface(), title, tb, logp, allow_menu=len(errors_in_row) < 3,
                                  gamepad=gamepad)
            if choice != "menu":
                return 1
            menu = None      # rebuild the menu from scratch


if __name__ == "__main__":
    sys.exit(main())
