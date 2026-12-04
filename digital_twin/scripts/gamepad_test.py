"""Gamepad test - developer tool for the Hexapod Twin input layer (simulation front-end).

Shows the live PadState (sticks raw + after deadzone/expo, triggers, buttons, edges),
the resulting robot Command fields (exactly what the twin would send, mirroring the
real NRF remote's ControlPacket) and the app actions. The polished controller screen
lives in the main app's menu; this is the bare-bones engineering view.

    .venv\\Scripts\\python.exe scripts\\gamepad_test.py            # live
    .venv\\Scripts\\python.exe scripts\\gamepad_test.py --virtual     # animated SDL virtual pad
    .venv\\Scripts\\python.exe scripts\\gamepad_test.py --virtual --smoke 4 --screenshot out.png

Keys: F1 Windows controller diagnostics (background thread), F2 rumble test,
F3 learn-mapping wizard (Space skip, Esc cancel, Enter save), F4 virtual pad on/off,
F5 clear log. All other keys go to the keyboard fallback mapping (W/S/A/D/Q/E, Space ARM,
M MODE, ...). Close the window to quit.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hexapod_twin.input import (GamepadManager, InputMapper, LearnWizard, diagnose_in_background,  # noqa: E402
                                format_report)
from hexapod_twin.input.bindings import SPEED_LEVEL_POT1, speed_scale  # noqa: E402
from hexapod_twin.input.gamepad import VirtualPad  # noqa: E402

NAVY = (35, 47, 58)
PANEL = (44, 58, 71)
EDGE = (70, 88, 104)
GOLD = (212, 166, 74)
TXT = (226, 232, 238)
DIM = (140, 156, 170)
GREEN = (88, 200, 120)
RED = (224, 88, 80)
BLUE = (96, 160, 230)


class Settings:
    stick_deadzone = 0.12
    stick_expo = 0.25
    rumble = True
    invert_camera_y = False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--virtual", "--demo", dest="demo", action="store_true", help="attach an animated SDL virtual pad and use it")
    ap.add_argument("--smoke", type=float, default=0.0, help="run N seconds then exit")
    ap.add_argument("--screenshot", type=str, default="", help="save a PNG at the end (with --smoke)")
    ap.add_argument("--doctor", action="store_true", help="run the Windows diagnostics at start")
    ap.add_argument("--size", type=str, default="1180x720")
    a = ap.parse_args(argv)

    import pygame
    pygame.init()
    W, H = (int(v) for v in a.size.lower().split("x"))
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Gamepad test - Hexapod Twin (developer tool, simulation)")
    clock = pygame.time.Clock()
    f_s = pygame.font.SysFont("segoeui", 15)
    f_m = pygame.font.SysFont("segoeui", 18, bold=True)
    f_l = pygame.font.SysFont("segoeui", 24, bold=True)
    f_mono = pygame.font.SysFont("consolas", 15)

    settings = Settings()
    demo = {"pad": None, "t0": time.monotonic()}

    def demo_on():
        if demo["pad"] is None and VirtualPad.available():
            demo["pad"] = VirtualPad(name="TwinForge Virtual Pad")
            demo["t0"] = time.monotonic()

    def demo_off():
        if demo["pad"] is not None:
            demo["pad"].detach()
            demo["pad"] = None

    if a.demo:
        demo_on()
    gm = GamepadManager(settings, device_filter=(lambda n, g: "Virtual" in n) if a.demo else None)
    mapper = InputMapper(settings)
    log = []
    doctor = {"fut": None, "report": None}
    wizard = None

    def add_log(msg):
        log.append((time.strftime("%H:%M:%S"), msg))
        del log[:-14]

    def start_doctor():
        if doctor["fut"] is None or doctor["fut"].done():
            doctor["report"] = None
            doctor["fut"] = diagnose_in_background(sdl_devices=gm.sdl_devices())
            add_log("doctor: scanning...")

    if a.doctor:
        start_doctor()

    t_start = time.monotonic()
    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        key_events = []
        for ev in pygame.event.get():
            gm.process_event(ev)
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key in (pygame.K_F1, pygame.K_F2, pygame.K_F3, pygame.K_F4,
                                                           pygame.K_F5):
                if ev.key == pygame.K_F1:
                    start_doctor()
                elif ev.key == pygame.K_F2:
                    add_log(f"rumble test -> {gm.rumble_preset('test')}")
                elif ev.key == pygame.K_F3:
                    wizard = LearnWizard(gm)
                    add_log("wizard: " + wizard.prompt)
                elif ev.key == pygame.K_F4:
                    demo_off() if demo["pad"] else demo_on()
                elif ev.key == pygame.K_F5:
                    log.clear()
            elif wizard is not None and wizard.active and ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    wizard.skip()
                elif ev.key == pygame.K_ESCAPE:
                    wizard.cancel()
                    add_log("wizard cancelled")
            elif wizard is not None and wizard.done and ev.type == pygame.KEYDOWN and ev.key == pygame.K_RETURN:
                p = wizard.save()
                add_log(f"mapping saved: {p}")
                wizard = None
            elif ev.type in (pygame.KEYDOWN, pygame.KEYUP):
                key_events.append(ev)
            else:
                mapper.feed_mouse(ev)

        # animate the virtual pad: a slow figure-eight + periodic presses
        vp = demo["pad"]
        if vp is not None:
            t = time.monotonic() - demo["t0"]
            vp.set_stick("l", 0.85 * math.sin(t * 0.9), 0.9 * math.sin(t * 1.8))
            vp.set_stick("r", 0.7 * math.sin(t * 0.6 + 1.0), 0.4 * math.cos(t * 0.7))
            vp.set_trigger("rt", max(0.0, math.sin(t * 0.5)))
            vp.set_trigger("lt", max(0.0, -math.sin(t * 0.5)) * 0.6)
            phase = int(t * 1.25) % 8
            for i, nm in enumerate(("A", "X", "DPAD_UP", "DPAD_LEFT", "LB", "Y", "RB", "B")):
                vp.press(nm, phase == i and (t * 1.25) % 1.0 < 0.35)

        pad = gm.poll()
        if wizard is not None and wizard.active:
            wizard.update()
            fields, actions = mapper.last_fields, []
        else:
            fields, actions = mapper.update(dt, pad, pygame.key.get_pressed(), key_events)
        for act in actions:
            add_log(f"action {act.name}")
        if doctor["fut"] is not None and doctor["fut"].done() and doctor["report"] is None:
            doctor["report"] = doctor["fut"].result()
            add_log(f"doctor: {doctor['report']['status']} ({doctor['report'].get('elapsed_s')} s)")
            print(format_report(doctor["report"]))

        draw(screen, pad, fields, mapper, gm, log, doctor["report"], wizard, (f_s, f_m, f_l, f_mono), clock)
        pygame.display.flip()
        if a.smoke and time.monotonic() - t_start >= a.smoke:
            running = False

    if a.screenshot:
        Path(a.screenshot).parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(screen, a.screenshot)
        print("screenshot:", a.screenshot)
    gm.close()
    demo_off()
    pygame.quit()
    return 0


# ----------------------------------------------------------------------------
def panel(screen, rect, title, fonts):
    import pygame
    pygame.draw.rect(screen, PANEL, rect, border_radius=10)
    pygame.draw.rect(screen, EDGE, rect, 1, border_radius=10)
    if title:
        screen.blit(fonts[1].render(title, True, GOLD), (rect[0] + 14, rect[1] + 8))


def text(screen, font, s, pos, col=TXT):
    screen.blit(font.render(str(s), True, col), pos)


def draw_stick(screen, c, r, raw, shaped, dz, label, font):
    import pygame
    pygame.draw.circle(screen, (30, 40, 50), c, r)
    pygame.draw.circle(screen, EDGE, c, r, 2)
    pygame.draw.circle(screen, (60, 74, 88), c, max(2, int(r * dz)), 1)       # deadzone ring
    pygame.draw.line(screen, (55, 68, 80), (c[0] - r, c[1]), (c[0] + r, c[1]))
    pygame.draw.line(screen, (55, 68, 80), (c[0], c[1] - r), (c[0], c[1] + r))
    rx, ry = raw
    sx, sy = shaped
    pygame.draw.circle(screen, DIM, (int(c[0] + rx * r), int(c[1] - ry * r)), 7, 2)     # raw (hollow)
    pygame.draw.circle(screen, GOLD, (int(c[0] + sx * r), int(c[1] - sy * r)), 9)       # shaped (filled)
    s = font.render(f"{label}   {sx:+.2f}  {sy:+.2f}", True, TXT)
    screen.blit(s, s.get_rect(midtop=(c[0], c[1] + r + 6)))


def lamp(screen, c, on, label, font, w=46, h=26, col=GREEN):
    import pygame
    rect = pygame.Rect(0, 0, w, h)
    rect.center = c
    pygame.draw.rect(screen, col if on else (34, 44, 54), rect, border_radius=8)
    pygame.draw.rect(screen, EDGE, rect, 1, border_radius=8)
    s = font.render(label, True, NAVY if on else DIM)
    screen.blit(s, s.get_rect(center=c))


def bar(screen, rect, frac, col, centered=False):
    import pygame
    x, y, w, h = rect
    pygame.draw.rect(screen, (30, 40, 50), rect, border_radius=4)
    if centered:
        mid = x + w // 2
        ww = int(abs(frac) * w / 2)
        r = pygame.Rect(mid, y, ww, h) if frac >= 0 else pygame.Rect(mid - ww, y, ww, h)
        pygame.draw.rect(screen, col, r, border_radius=4)
        pygame.draw.line(screen, EDGE, (mid, y), (mid, y + h))
    else:
        pygame.draw.rect(screen, col, (x, y, int(max(0.0, min(1.0, frac)) * w), h), border_radius=4)


def wrap(font, s, width):
    words, lines, cur = s.split(), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if font.size(t)[0] > width and cur:
            lines.append(cur)
            cur = wd
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines


def draw(screen, pad, fields, mapper, gm, log, report, wizard, fonts, clock):
    f_s, f_m, f_l, f_mono = fonts
    W, H = screen.get_size()
    screen.fill(NAVY)
    text(screen, f_l, "Gamepad test", (20, 12), GOLD)
    text(screen, f_s, "developer tool - Hexapod Twin input layer - SIMULATION", (190, 20), DIM)
    text(screen, f_s, f"{clock.get_fps():.0f} fps", (W - 70, 20), DIM)
    # status line
    chip = gm.status_text()
    col = GREEN if pad.connected else RED
    import pygame
    pygame.draw.circle(screen, col, (28, 62), 7)
    text(screen, f_m, chip, (44, 50), TXT)
    if pad.connected:
        text(screen, f_s, f"backend {pad.backend}   mapping {pad.mapping}   guid {pad.guid}   "
                          f"battery {pad.battery or '-'}   devices {pad.device_count}", (44, 74), DIM)

    # ---- pad visual ----
    px, py, pw, ph = 16, 100, 640, 360
    panel(screen, (px, py, pw, ph), "Pad state (after deadzone + expo; hollow = raw)", fonts)
    dz = gm._param("stick_deadzone", 0.12)
    draw_stick(screen, (px + 110, py + 190), 72, pad.raw[0:2], (pad.lx, pad.ly), dz, "LEFT", f_s)
    draw_stick(screen, (px + 400, py + 262), 58, pad.raw[2:4], (pad.rx, pad.ry), dz, "RIGHT", f_s)
    for i, (nm, v) in enumerate((("LT", pad.lt), ("RT", pad.rt))):
        x = px + 562 + i * 36
        pygame.draw.rect(screen, (30, 40, 50), (x, py + 60, 22, 150), border_radius=5)
        hh = int(150 * v)
        pygame.draw.rect(screen, BLUE, (x, py + 210 - hh, 22, hh), border_radius=5)
        text(screen, f_s, nm, (x + 2, py + 214), DIM)
        text(screen, f_s, f"{v:.2f}", (x - 4, py + 232), TXT)
    b = pad.buttons
    lamp(screen, (px + 110, py + 62), b["LB"], "LB", f_s, 64)
    lamp(screen, (px + 470, py + 62), b["RB"], "RB", f_s, 64)
    lamp(screen, (px + 230, py + 100), b["BACK"], "BACK", f_s, 54)
    lamp(screen, (px + 290, py + 100), b["GUIDE"], "HOME", f_s, 54, col=GOLD)
    lamp(screen, (px + 350, py + 100), b["START"], "START", f_s, 54)
    fx, fy = px + 470, py + 140
    lamp(screen, (fx, fy - 34), b["Y"], "Y", f_s, 34, col=(230, 200, 80))
    lamp(screen, (fx - 40, fy), b["X"], "X", f_s, 34, col=BLUE)
    lamp(screen, (fx + 40, fy), b["B"], "B", f_s, 34, col=RED)
    lamp(screen, (fx, fy + 34), b["A"], "A", f_s, 34, col=GREEN)
    dx, dy = px + 250, py + 232
    lamp(screen, (dx, dy - 32), b["DPAD_UP"], "UP", f_s, 52)
    lamp(screen, (dx, dy + 32), b["DPAD_DOWN"], "DOWN", f_s, 52)
    lamp(screen, (dx - 56, dy), b["DPAD_LEFT"], "LEFT", f_s, 52)
    lamp(screen, (dx + 56, dy), b["DPAD_RIGHT"], "RIGHT", f_s, 52)
    text(screen, f_s, "D-pad", (dx - 18, dy - 9), DIM)
    lamp(screen, (px + 110, py + 300), b["LS"], "LS click", f_s, 80)
    lamp(screen, (px + 548, py + 300), b["RS"], "RS click", f_s, 80)
    if pad.pressed:
        text(screen, f_s, "edge: " + " ".join(sorted(pad.pressed)), (px + 200, py + 330), GOLD)

    # ---- command ----
    cx, cy, cw, ch = 672, 100, W - 688, 360
    panel(screen, (cx, cy, cw, ch), "Robot Command (mirrors the NRF remote packet)", fonts)
    y = cy + 44
    for k in ("lx", "ly", "rx", "ry"):
        text(screen, f_mono, f"{k:>4} {fields[k]:+4d}", (cx + 16, y))
        bar(screen, (cx + 120, y + 3, cw - 140, 14), fields[k] / 100.0, GOLD, centered=True)
        y += 26
    lvl = mapper.speed_level
    text(screen, f_mono, f"pot1 {fields['pot1']:4d}", (cx + 16, y))
    bar(screen, (cx + 120, y + 3, cw - 140, 14), fields["pot1"] / 255.0, BLUE)
    y += 20
    text(screen, f_s, f"speed level {lvl}/5 (pot1 {SPEED_LEVEL_POT1[lvl]}), turbo {mapper.turbo:.2f} -> "
                      f"gait speed x{speed_scale(fields['pot1']):.2f}", (cx + 120, y), DIM)
    y += 26
    text(screen, f_mono, f"pot2 {fields['pot2']:4d}", (cx + 16, y))
    bar(screen, (cx + 120, y + 3, cw - 140, 14), fields["pot2"] / 255.0, BLUE)
    y += 20
    text(screen, f_s, f"body height {fields['pot2'] / 255 * 100:.0f} % of range   precision {mapper.precision:.2f}",
         (cx + 120, y), DIM)
    y += 32
    lamp(screen, (cx + 70, y + 12), fields["armed"], "ARMED" if fields["armed"] else "DISARMED", f_s, 110,
         col=GREEN)
    lamp(screen, (cx + 200, y + 12), fields["auto"], "AUTO" if fields["auto"] else "MANUAL", f_s, 110, col=GOLD)
    text(screen, f_s, f"input: {mapper.source}", (cx + 270, y + 3), DIM)
    y += 40
    cam = mapper.camera
    text(screen, f_s, f"camera tilt {cam['tilt']:+.2f}  zoom {cam['zoom']:+.1f}", (cx + 16, y), DIM)

    # ---- log ----
    ly0 = 476
    lw = 520
    panel(screen, (16, ly0, lw, H - ly0 - 16), "Actions / events", fonts)
    yy = ly0 + 40
    for ts, msg in log[-11:]:
        text(screen, f_mono, f"{ts}  {msg}", (30, yy))
        yy += 19

    # ---- doctor / wizard ----
    dx0 = 16 + lw + 16
    dw = W - dx0 - 16
    if wizard is not None:
        panel(screen, (dx0, ly0, dw, H - ly0 - 16), "Learn mapping wizard (Space skip, Esc cancel, Enter save)",
              fonts)
        yy = ly0 + 44
        for line in wrap(f_m, wizard.prompt, dw - 30):
            text(screen, f_m, line, (dx0 + 14, yy), TXT)
            yy += 24
        if wizard.last_capture:
            text(screen, f_mono, "last: " + wizard.last_capture, (dx0 + 14, yy + 8), DIM)
    else:
        title = "Windows controller diagnostics (F1)"
        panel(screen, (dx0, ly0, dw, H - ly0 - 16), title, fonts)
        yy = ly0 + 40
        if report is None:
            text(screen, f_s, "F1 scan  -  F2 rumble test  -  F3 learn mapping  -  F4 virtual pad  -  F5 clear log",
                 (dx0 + 14, yy), DIM)
        else:
            col = GREEN if report.get("ok") else RED
            for line in wrap(f_m, report.get("headline", ""), dw - 30):
                text(screen, f_m, line, (dx0 + 14, yy), col)
                yy += 22
            for h in report.get("hints", []):
                for k, line in enumerate(wrap(f_s, h, dw - 44)):
                    if yy > H - 40:
                        break
                    text(screen, f_s, ("- " if k == 0 else "  ") + line, (dx0 + 14, yy), TXT)
                    yy += 18


if __name__ == "__main__":
    raise SystemExit(main())
