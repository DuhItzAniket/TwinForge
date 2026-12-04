"""Sound board: audition every Hexapod Twin sound (keyboard or gamepad).

    .venv\\Scripts\\python.exe scripts\\sound_board.py

Keys                                   Gamepad
  Up/Down      choose a sound            D-pad / left stick up-down
  Left/Right   variant / surface         D-pad left-right
  Enter/Space  play                      A
  W            walk preview on this surface (tripod rhythm + servo loop)   X
  S            servo loop on/off (current follows a gait-like curve)   Y
  PgUp/PgDn    jump between groups       LB / RB
  +/-          master volume
  Esc          quit                      B / BACK

Ambiences crossfade when you play another one. Everything goes through the real
AudioEngine, so what you hear is what the app plays.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from hexapod_twin.audio import AMBIENTS, EVENTS, SERVO_LAYERS, SURFACES, UI_SOUNDS, catalog, dsp  # noqa: E402
from hexapod_twin.audio.bank import find  # noqa: E402
from hexapod_twin.audio.engine import AudioEngine, pre_init  # noqa: E402

NAVY, GOLD, INK, DIM, OK = (35, 47, 58), (212, 166, 74), (235, 238, 242), (140, 150, 165), (110, 200, 140)

GROUPS = [("UI", [("ui", n) for n in UI_SOUNDS]),
          ("Robot events", [("event", n) for n in EVENTS]),
          ("Footsteps", [("step", s) for s in SURFACES]),
          ("Bumps", [("bump", s) for s in SURFACES]),
          ("Servo layers", [("servo", n) for n in SERVO_LAYERS]),
          ("Ambience", [("amb", n) for n in AMBIENTS])]
ROWS = [(g, c, n) for g, items in GROUPS for c, n in items]


class Settings:
    sound = True
    master_volume = 0.8
    sfx_volume = 1.0
    ambient_volume = 0.6


def key_of(cat, name, variant):
    if cat == "step":
        return catalog.step_key(name, 1 + variant % catalog.STEP_VARIANTS)
    if cat == "bump":
        return catalog.bump_key(name, 1 + variant % catalog.BUMP_VARIANTS)
    return f"{cat}:{name}"


_wave_cache: dict = {}


def waveform(key):
    if key not in _wave_cache:
        p = find(key)
        _wave_cache[key] = dsp.read_wav(p)[0].mean(axis=0) if p else np.zeros(10)
    return _wave_cache[key]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=float, default=0.0, help="auto-run N seconds (walk preview) and exit")
    ap.add_argument("--shot", default=None, help="save a screenshot at the end of --smoke")
    args = ap.parse_args(argv)
    pre_init()
    pygame.init()
    screen = pygame.display.set_mode((980, 640))
    pygame.display.set_caption("Hexapod Twin - sound board (simulation audio)")
    font = pygame.font.SysFont("segoeui,arial", 18)
    small = pygame.font.SysFont("segoeui,arial", 14)
    big = pygame.font.SysFont("segoeui,arial", 26, bold=True)
    settings = Settings()
    audio = AudioEngine(settings)
    pads = {}
    clock = pygame.time.Clock()
    sel, variant = 0, 0
    walk = False
    servo = False
    walk_t = 0.0
    last_played = ""
    axis_lock = 0.0
    t0 = time.perf_counter()
    running = True

    def play(row, var):
        nonlocal last_played, servo
        _g, cat, name = row
        if cat == "ui":
            audio.ui(name)
        elif cat == "event":
            audio.event(name)
        elif cat == "step":
            audio._b and audio._b.ok and audio._b._play(key_of(cat, name, var), "step", 1.0)
        elif cat == "bump":
            audio._b and audio._b.ok and audio._b._play(key_of(cat, name, var), "bump", 1.0)
        elif cat == "amb":
            audio.set_ambient(name)
        elif cat == "servo":
            servo = not servo
        last_played = key_of(cat, name, var)

    if args.smoke:
        sel = next(i for i, r in enumerate(ROWS) if r[1] == "step" and r[2] == "gravel")
        walk = True
        audio.set_ambient("forest")
    while running:
        dt = clock.tick(60) / 1000.0
        now = time.perf_counter() - t0
        if args.smoke and now > args.smoke:
            running = False
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.JOYDEVICEADDED:
                j = pygame.joystick.Joystick(ev.device_index)
                pads[j.get_instance_id()] = j
            elif ev.type == pygame.JOYDEVICEREMOVED:
                pads.pop(ev.instance_id, None)
            elif ev.type == pygame.KEYDOWN or ev.type in (pygame.JOYBUTTONDOWN, pygame.JOYHATMOTION):
                act = None
                if ev.type == pygame.KEYDOWN:
                    act = {pygame.K_UP: "up", pygame.K_DOWN: "down", pygame.K_LEFT: "left",
                           pygame.K_RIGHT: "right", pygame.K_RETURN: "play", pygame.K_SPACE: "play",
                           pygame.K_w: "walk", pygame.K_s: "servo", pygame.K_ESCAPE: "quit",
                           pygame.K_PAGEUP: "gprev", pygame.K_PAGEDOWN: "gnext",
                           pygame.K_PLUS: "vol+", pygame.K_EQUALS: "vol+", pygame.K_KP_PLUS: "vol+",
                           pygame.K_MINUS: "vol-", pygame.K_KP_MINUS: "vol-"}.get(ev.key)
                elif ev.type == pygame.JOYBUTTONDOWN:     # XInput layout: A0 B1 X2 Y3 LB4 RB5 BACK6
                    act = {0: "play", 1: "quit", 2: "walk", 3: "servo", 4: "gprev", 5: "gnext", 6: "quit"}.get(ev.button)
                else:
                    hx, hy = ev.value
                    act = "up" if hy > 0 else "down" if hy < 0 else "left" if hx < 0 else "right" if hx > 0 else None
                if act == "quit":
                    running = False
                elif act == "up":
                    sel = (sel - 1) % len(ROWS)
                    variant = 0
                    audio.ui("move")
                elif act == "down":
                    sel = (sel + 1) % len(ROWS)
                    variant = 0
                    audio.ui("move")
                elif act in ("left", "right"):
                    variant += -1 if act == "left" else 1
                    play(ROWS[sel], variant)
                elif act == "play":
                    play(ROWS[sel], variant)
                elif act == "walk":
                    walk = not walk
                    audio.ui("toggle_on" if walk else "toggle_off")
                elif act == "servo":
                    servo = not servo
                elif act in ("gprev", "gnext"):
                    g = ROWS[sel][0]
                    names = [x[0] for x in GROUPS]
                    gi = (names.index(g) + (1 if act == "gnext" else -1)) % len(names)
                    sel = next(i for i, r in enumerate(ROWS) if r[0] == names[gi])
                    audio.ui("move")
                elif act in ("vol+", "vol-"):
                    settings.master_volume = min(1.0, max(0.0, settings.master_volume + (0.1 if act == "vol+" else -0.1)))
                    audio.ui("slider")
        axis_lock = max(0.0, axis_lock - dt)
        for j in pads.values():
            try:
                y = j.get_axis(1)
            except pygame.error:
                continue
            if abs(y) > 0.6 and axis_lock <= 0:
                sel = (sel + (1 if y > 0 else -1)) % len(ROWS)
                variant = 0
                axis_lock = 0.22
                audio.ui("move")

        # walk preview: a tripod lands every 0.6 s (gait period ~1.2 s), 3 feet within ~15 ms
        row = ROWS[sel]
        surf = row[2] if row[1] in ("step", "bump") else "grass"
        walking_now = walk
        if walk:
            walk_t += dt
            if walk_t >= 0.6:
                walk_t -= 0.6
                for f, p in enumerate((-0.45, 0.05, 0.4)):
                    audio.footstep(surf, 0.75 + 0.2 * np.random.rand(), p)
        cur = (10.6 + 3.0 * math.sin(now * 2 * math.pi / 0.6)) if (walking_now or servo) else 0.0
        audio.servos(cur, walking_now or servo)
        audio.update(dt)

        # ---- draw
        screen.fill(NAVY)
        screen.blit(big.render("HEXAPOD TWIN  ·  sound board", True, GOLD), (24, 16))
        screen.blit(small.render(f"{audio.status}   master {settings.master_volume:.1f}   "
                                 f"ambience: {audio.ambient or '-'}   walk preview: {'ON (' + surf + ')' if walk else 'off'}   "
                                 f"servo loop: {'ON' if (servo or walk) else 'off'}", True, DIM), (26, 52))
        top = max(0, min(sel - 12, len(ROWS) - 26))
        y = 84
        prev_g = None
        for i in range(top, min(len(ROWS), top + 26)):
            g, cat, name = ROWS[i]
            if g != prev_g:
                screen.blit(small.render(g.upper(), True, GOLD), (26, y))
                y += 18
                prev_g = g
            label = name
            if i == sel and cat in ("step", "bump"):
                n = catalog.STEP_VARIANTS if cat == "step" else catalog.BUMP_VARIANTS
                label += f"   < variant {1 + variant % n}/{n} >"
            col = INK if i == sel else DIM
            if i == sel:
                pygame.draw.rect(screen, (55, 70, 86), (20, y - 2, 330, 20), border_radius=4)
            screen.blit(font.render(label, True, col), (36, y - 2))
            y += 20
            if y > 620:
                break
        k = key_of(row[1], row[2], variant)
        x = waveform(k)
        box = pygame.Rect(380, 90, 570, 260)
        pygame.draw.rect(screen, (28, 37, 46), box, border_radius=6)
        if len(x) > 2:
            n = box.w
            idx = np.linspace(0, len(x) - 1, n + 1).astype(int)
            for px in range(n):
                seg = x[idx[px]:max(idx[px] + 1, idx[px + 1])]
                lo, hi = float(seg.min()), float(seg.max())
                pygame.draw.line(screen, OK, (box.x + px, box.centery - hi * box.h * 0.48),
                                 (box.x + px, box.centery - lo * box.h * 0.48))
        screen.blit(font.render(k + f"   ({len(x) / catalog.SAMPLE_RATE:.3f} s)", True, INK), (382, 360))
        help_ = ["Up/Down choose · Left/Right variant · Enter play · W walk preview · S servo loop",
                 "PgUp/PgDn groups · +/- volume · Esc quit   (pad: D-pad, A play, X walk, Y servo, B quit)",
                 "All sounds are procedurally synthesised (scripts/build_sounds.py) - simulation audio."]
        for i, h in enumerate(help_):
            screen.blit(small.render(h, True, DIM), (382, 400 + 20 * i))
        if last_played:
            screen.blit(small.render(f"last: {last_played}", True, GOLD), (382, 470))
        pygame.display.flip()
    if args.shot:
        pygame.image.save(screen, args.shot)
    print("sound board:", audio.status, audio.stats)
    audio.close()
    pygame.quit()


if __name__ == "__main__":
    main()
