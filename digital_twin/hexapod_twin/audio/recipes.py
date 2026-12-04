"""Procedural recipes for every sound in the bank (numpy + scipy only).

Each recipe takes a :class:`~hexapod_twin.audio.dsp.Rand` (seeded from the
sound key, so builds are reproducible) and returns float samples: mono ``(n,)``
for one-shots and the servo loops, stereo ``(2, n)`` for ambiences.
:func:`render` adds DC removal, fades and loudness normalisation.

Scale: the hexapod weighs 2.75 kg on six rubber-tipped legs, so footsteps are
soft, short (40-200 ms) taps, crunches and swishes; nothing like human boots.
"""
from __future__ import annotations

import zlib

import numpy as np

from . import catalog
from .dsp import (SR, TAU, Rand, attack_decay, band_gain, bp, bump_gain, circ_convolve, clfo,
                  cnoise, damped_sine, db, fade, fft_filter, hp, loudness_integrated,
                  loudness_short_max, lp, mix, modal, norm_peak, ns, oneshot_reverb,
                  pan_stereo, peak_db, peak_filter, periodic_phase, place, place_wrap, qfreq,
                  reverb_ir, smoothstep, sparse_impulses, sweep_phase, tvec)


def _delay(x, sec):
    d = ns(sec)
    if d <= 0:
        return x
    y = np.zeros_like(x)
    if d < len(x):
        y[d:] = x[:-d]
    return y


def _fit(x, n):
    """Pad or crop to n samples."""
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros(n - len(x))])


# ==========================================================================
# footstep building blocks
def _tip(n, r: Rand, f0=None, tau=None, k=1.0):
    """Rubber-tipped foot contact: a soft, pitch-dropping thump plus a muffled click."""
    f0 = f0 if f0 is not None else r.u(120, 175) / k ** 0.3
    tau = tau if tau is not None else r.u(0.010, 0.018) * k ** 0.5
    s = damped_sine(n, f0, tau, f_start=f0 * r.u(1.4, 1.9), glide_tau=0.005)
    s *= attack_decay(n, 0.0012, 10.0)                 # rubber: no instant attack
    c = lp(r.noise(n) * np.exp(-tvec(n) / 0.0025), r.u(1400, 2400))
    return norm_peak(s) + 0.35 * norm_peak(c)


def _crackle(n, r: Rand, count, spread, lo, hi, amp_sigma=0.8, start=0.0, shape=1.5, order=2):
    """Granular crackle: gamma-distributed impulses (dense at the onset) through a band-pass."""
    count = max(1, int(count))
    times = start + r.g.gamma(shape, spread / shape, size=count)
    amps = r.g.lognormal(0.0, amp_sigma, count) * r.g.choice([-1.0, 1.0], count)
    return bp(sparse_impulses(n, times, amps), lo, hi, order)


def _granular_noise(n, r: Rand, density, lo, hi, grain_ms=(1.5, 4.0)):
    """Noise whose amplitude is a dense train of tiny grains -> rough 'shff' texture."""
    dur = n / SR
    count = max(4, int(density * dur))
    times = np.sort(r.g.uniform(0, dur, count))
    amps = r.g.lognormal(0, 0.7, count)
    gl = ns(r.u(*grain_ms) / 1000.0)
    win = np.hanning(max(3, gl))
    genv = np.convolve(sparse_impulses(n, times, amps), win, mode="same")
    genv /= np.max(genv) + 1e-12
    return bp(r.noise(n) * (0.25 + genv), lo, hi)


def _swept_reson(x, f, q):
    """Two-pole resonator whose centre frequency follows the array ``f`` (wet squelches)."""
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    for i in range(len(x)):
        R = np.exp(-np.pi * (f[i] / q) / SR)
        c = 2.0 * R * np.cos(TAU * f[i] / SR)
        yi = (1.0 - R) * x[i] + c * y1 - R * R * y2
        y[i] = yi
        y2, y1 = y1, yi
    return y


def _bubble(r: Rand, f0=None, amp=1.0):
    """Single bubble 'plip' (rising damped sine, van den Doel's model)."""
    f0 = f0 or r.lu(500, 2200)
    d = 0.043 * f0 + 0.0014 * f0 ** 1.5                 # damping (1/s)
    tau = 1.0 / d
    n = ns(min(0.06, 5 * tau))
    t = tvec(n)
    xi = r.u(0.25, 0.6)
    f = f0 * (1.0 + xi * d * t)
    return amp * np.sin(sweep_phase(f)) * np.exp(-t / tau) * attack_decay(n, 0.0006, 10.0)


def _pebbles(n, r: Rand, count, spread, f_lo=1800, f_hi=5500, start=0.002):
    out = np.zeros(n)
    times = start + r.g.gamma(1.4, spread / 1.4, size=max(1, int(count)))
    for t0 in times:
        m = ns(0.02)
        f = r.lu(f_lo, f_hi)
        g = modal(m, [f, f * r.u(1.4, 1.9), f * r.u(2.3, 3.1)],
                  [r.u(0.002, 0.006), r.u(0.0015, 0.004), r.u(0.001, 0.003)],
                  [1.0, r.u(0.3, 0.7), r.u(0.1, 0.4)], r)
        g += 0.4 * hp(r.noise(m) * np.exp(-tvec(m) / 0.0004), 3000)
        place(out, g, ns(t0), r.g.lognormal(0, 0.6))
    return out


# ==========================================================================
# footsteps: one function per surface, ``k`` = intensity (1 = step, ~2 = bump)
def s_grass(r, k=1.0):
    n = ns(r.u(0.10, 0.16) * (1 + 0.6 * (k - 1)))
    tau = r.u(0.022, 0.040) * k
    sw = _granular_noise(n, r, r.u(1500, 3000), r.u(1800, 3000), r.u(6500, 9000), grain_ms=(1.0, 3.0))
    sw = lp(sw * attack_decay(n, r.u(0.006, 0.014), tau), 8500, 4)
    sw2 = _delay(bp(r.noise(n), r.u(2500, 4000), 10000) * attack_decay(n, 0.008, tau * 0.7),
                 r.u(0.025, 0.05))
    ticks = _crackle(n, r, r.i(12, 30) * k, r.u(0.02, 0.04), 3500, 10000, start=0.002)
    body = _tip(n, r, k=k)
    return mix((sw, 0), (sw2, -7), (ticks, -9), (body, -11))


def s_leaves(r, k=1.0):
    n = ns(r.u(0.11, 0.18) * (1 + 0.5 * (k - 1)))
    hi_c = _crackle(n, r, r.i(45, 90) * k, r.u(0.025, 0.05), r.u(1800, 2600), r.u(7000, 10000),
                    amp_sigma=0.9, start=0.002)
    lo_c = _crackle(n, r, r.i(10, 22) * k, r.u(0.02, 0.04), 600, 2200, start=0.002)
    rustle = bp(r.noise(n), 2500, 9000) * attack_decay(n, 0.008, r.u(0.02, 0.035) * k)
    body = _tip(n, r, k=k)
    return mix((hi_c, 0), (lo_c, -5), (rustle, -10), (body, -12))


def s_moss(r, k=1.0):
    n = ns(r.u(0.06, 0.11) * k ** 0.5)
    pat = lp(r.noise(n), r.u(450, 800)) * attack_decay(n, r.u(0.004, 0.008), r.u(0.015, 0.028) * k)
    damp = bp(r.noise(n), 900, 2400) * attack_decay(n, 0.006, 0.015)
    body = _tip(n, r, f0=r.u(85, 115), tau=r.u(0.015, 0.022) * k, k=k)
    return mix((pat, 0), (body, -2), (damp, -17))


def s_dirt(r, k=1.0):
    n = ns(r.u(0.08, 0.14) * (1 + 0.5 * (k - 1)))
    thud = _tip(n, r, f0=r.u(85, 125), tau=r.u(0.016, 0.026) * k, k=k)
    lpn = lp(r.noise(n), r.u(900, 1400)) * attack_decay(n, 0.002, 0.012 * k)
    grit = _crackle(n, r, r.i(8, 22) * k, r.u(0.03, 0.06), 2800, 7500, start=0.004)
    return mix((thud, 0), (lpn, -6), (grit, -14))


def s_sand(r, k=1.0):
    n = ns(r.u(0.12, 0.19) * (1 + 0.4 * (k - 1)))
    env = attack_decay(n, r.u(0.010, 0.022), r.u(0.030, 0.050) * k)
    g = _granular_noise(n, r, r.u(600, 1400), r.u(350, 600), r.u(2600, 3800)) * env
    crunch = lp(_crackle(n, r, r.i(25, 60) * k, 0.04, 500, 3000, start=0.004), 2800)
    body = _tip(n, r, f0=r.u(95, 125), tau=0.012 * k, k=k)
    return mix((g, 0), (crunch, -8), (body, -14))


def s_wet_sand(r, k=1.0):
    n = ns(r.u(0.10, 0.17) * (1 + 0.4 * (k - 1)))
    t = tvec(n)
    f = r.u(1000, 1400) * (r.u(320, 480) / 1200.0) ** smoothstep(t, 0, n / SR * 0.8)
    sq = _swept_reson(r.noise(n) * attack_decay(n, 0.004, r.u(0.03, 0.05) * k), f, r.u(3, 5))
    pat = lp(r.noise(n), 700) * attack_decay(n, 0.003, 0.02 * k)
    body = _tip(n, r, f0=r.u(80, 105), tau=0.02 * k, k=k)
    suck = np.zeros(n)
    m = ns(0.014)
    tt = tvec(m)
    blip = np.sin(sweep_phase(np.linspace(r.u(260, 320), r.u(480, 600), m))) * np.sin(np.pi * tt / tt[-1]) ** 2
    place(suck, blip, n - ns(r.u(0.03, 0.045)))
    plips = np.zeros(n)
    for _ in range(r.i(1, 3)):
        place(plips, _bubble(r, r.lu(1200, 2500)), ns(r.u(0.01, 0.07)), r.u(0.3, 1))
    return mix((sq, 0), (pat, -4), (body, -5), (suck, -16), (plips, -14))


def s_gravel(r, k=1.0):
    n = ns(r.u(0.10, 0.18) * (1 + 0.5 * (k - 1)))
    peb = _pebbles(n, r, r.i(7, 16) * k, r.u(0.025, 0.045))
    thud = _tip(n, r, k=k)
    crunch = lp(r.noise(n), 1600) * attack_decay(n, 0.002, 0.015 * k)
    return mix((peb, 0), (thud, -8), (crunch, -12))


def s_rock(r, k=1.0):
    n = ns(r.u(0.06, 0.11) * (1 + 0.6 * (k - 1)))
    f1 = r.u(900, 1600) / k ** 0.4
    ratios = [1.0, r.u(2.1, 2.5), r.u(3.6, 4.2), r.u(5.1, 5.9)]
    taus = [r.u(0.012, 0.025) * k, r.u(0.008, 0.015), r.u(0.005, 0.01), r.u(0.003, 0.007)]
    amps = [1.0, r.u(0.4, 0.8), r.u(0.2, 0.45), r.u(0.1, 0.3)]
    ring = modal(n, [f1 * q for q in ratios], taus, amps, r) * attack_decay(n, 0.0004, 10.0)
    t = tvec(n)
    tap = lp(r.noise(n) * np.exp(-t / 0.0008), r.u(3500, 5500))
    thud = _tip(n, r, f0=r.u(140, 190), tau=0.009 * k, k=k)
    grit = _crackle(n, r, r.i(2, 6) * k, 0.015, 3000, 8000, start=0.003)
    return mix((ring, 0), (tap, -3), (thud, -6), (grit, -16))


def s_snow(r, k=1.0):
    n = ns(r.u(0.14, 0.20) * (1 + 0.3 * (k - 1)))
    tpk = r.u(0.03, 0.07) * k ** 0.5
    count = int(r.i(60, 120) * k)
    times = tpk * 1.3 * r.g.beta(2.2, 1.6, count)
    amps = r.g.lognormal(0, 1.0, count) * r.g.choice([-1.0, 1.0], count)
    imp = sparse_impulses(n, times, amps)
    crunch = bp(imp, r.u(500, 800), r.u(3500, 5000))
    squeak = peak_filter(imp, r.u(1200, 2000), 6.0)
    soft = lp(r.noise(n), 500) * attack_decay(n, tpk * 0.8, 0.03)
    tip = _tip(n, r, k=k)
    x = mix((crunch, 0), (squeak, -9), (soft, -10), (tip, -16))
    return x * (1.0 - smoothstep(tvec(n), tpk * 1.3 + 0.03, tpk * 1.3 + 0.08))


def s_concrete(r, k=1.0):
    n = ns(r.u(0.07, 0.11) * (1 + 0.5 * (k - 1)))
    t = tvec(n)
    tap = bp(r.noise(n) * np.exp(-t / r.u(0.0012, 0.002)), r.u(400, 700), r.u(3500, 5000))
    body = _tip(n, r, f0=r.u(170, 240), tau=0.007 * k, k=k)
    scuff = hp(r.noise(n), 2500) * attack_decay(n, 0.003, 0.012)
    dry = mix((tap, 0), (body, -3), (scuff, -14))
    # small room: three early reflections + a short diffuse tail
    base = np.concatenate([dry, np.zeros(ns(0.075))])
    y = base.copy()
    for d, g in ((r.u(0.006, 0.009), -9), (r.u(0.011, 0.016), -12), (r.u(0.017, 0.024), -15)):
        y += lp(_delay(base, d), 3000) * db(g)
    ir = reverb_ir(0.18, r, stereo=False, predelay=0.004, bright=4000, dark=1500, early=0)
    return oneshot_reverb(y, ir, wet_db=-15)[: len(y)]


def s_wood(r, k=1.0):
    n = ns(r.u(0.10, 0.16) * (1 + 0.4 * (k - 1)))
    t = tvec(n)
    f1 = r.u(260, 420) / k ** 0.3
    modes = modal(n, [f1, f1 * r.u(2.4, 2.8), f1 * r.u(3.9, 4.4), f1 * r.u(5.6, 6.4)],
                  [r.u(0.03, 0.055) * k, r.u(0.015, 0.025), r.u(0.008, 0.014), r.u(0.005, 0.009)],
                  [1.0, r.u(0.4, 0.7), r.u(0.2, 0.4), r.u(0.1, 0.2)], r) * attack_decay(n, 0.0006, 10.0)
    cavity = damped_sine(n, r.u(150, 200), 0.03 * k) * attack_decay(n, 0.002, 10.0)
    tap = lp(r.noise(n) * np.exp(-t / 0.001), 3000)
    return mix((modes, 0), (cavity, -6), (tap, -4))


def s_metal(r, k=1.0):
    n = ns(r.u(0.12, 0.18) * (1 + 0.6 * (k - 1)))
    t = tvec(n)
    f1 = r.u(1600, 2500) / k ** 0.3
    rat = [1.0, 2.756 * r.u(0.97, 1.03), 5.404 * r.u(0.97, 1.03), 8.933 * r.u(0.97, 1.03)]
    modes = modal(n, [f1 * q for q in rat],
                  [r.u(0.035, 0.06) * k ** 0.5, r.u(0.025, 0.035), r.u(0.012, 0.02), r.u(0.006, 0.01)],
                  [1.0, r.u(0.3, 0.5), r.u(0.1, 0.2), r.u(0.03, 0.08)], r) * attack_decay(n, 0.0008, 10.0)
    tap = lp(r.noise(n) * np.exp(-t / 0.0008), 6000)
    thud = _tip(n, r, k=k)
    return mix((modes, 0), (tap, -6), (thud, -5))


def s_regolith(r, k=1.0):
    n = ns(r.u(0.10, 0.16) * (1 + 0.4 * (k - 1)))
    env = attack_decay(n, r.u(0.005, 0.009), r.u(0.025, 0.035) * k)
    g = _granular_noise(n, r, r.u(300, 700), 250, r.u(1700, 2300), grain_ms=(2.5, 6.0)) * env
    crunch = lp(_crackle(n, r, r.i(20, 45) * k, 0.03, 400, 2500, start=0.003), 2000)
    thud = _tip(n, r, f0=r.u(90, 120), tau=0.016 * k, k=k)
    return mix((g, 0), (crunch, -4), (thud, -6))


def s_water(r, k=1.0):
    n = ns(r.u(0.13, 0.20) * (1 + 0.5 * (k - 1)))
    splash = bp(r.noise(n), r.u(700, 1200), r.u(5000, 7000)) * attack_decay(n, 0.003, r.u(0.018, 0.03) * k)
    bub = np.zeros(n)
    for _ in range(int(r.i(3, 7) * k)):
        place(bub, _bubble(r), ns(r.u(0.004, 0.09)), r.u(0.3, 1.0))
    drops = np.zeros(n)
    for _ in range(r.i(2, 5)):
        place(drops, _bubble(r, r.lu(2000, 4000)), ns(r.u(0.05, n / SR - 0.03)), r.u(0.2, 0.7))
    plunge = lp(r.noise(n), 400) * attack_decay(n, 0.004, 0.02 * k)
    body = _tip(n, r, k=k)
    return mix((splash, 0), (bub, -3), (drops, -10), (plunge, -8), (body, -13))


def s_cactus(r, k=1.0):
    n = ns(r.u(0.08, 0.14) * (1 + 0.5 * (k - 1)))
    thud = _tip(n, r, f0=r.u(100, 130), tau=0.02 * k, k=k)
    leather = bp(r.noise(n), 400, 1400) * attack_decay(n, 0.002, 0.014 * k)
    needles = _crackle(n, r, r.i(4, 10) * k, 0.02, 5000, 10000, start=0.003)
    return mix((thud, 0), (leather, -4), (needles, -8))


SURFACE_FUNCS = {
    "grass": s_grass, "leaves": s_leaves, "moss": s_moss, "dirt": s_dirt, "sand": s_sand,
    "wet_sand": s_wet_sand, "gravel": s_gravel, "rock": s_rock, "snow": s_snow,
    "concrete": s_concrete, "wood": s_wood, "metal": s_metal, "regolith": s_regolith,
    "water": s_water, "cactus": s_cactus,
}
SOFT_SURFACES = {"grass", "leaves", "moss", "sand", "wet_sand", "snow", "water", "regolith", "dirt"}
MAX_STEP_S = 0.20


def footstep(surface, r):
    x = SURFACE_FUNCS[surface](r, 1.0)
    if len(x) > ns(MAX_STEP_S):
        x = fade(x[: ns(MAX_STEP_S)], 0, 0.025)
    return x


def bump(surface, r):
    """Robot shell/leg knocks into an obstacle made of ``surface`` (louder, longer)."""
    k = r.u(1.7, 2.1)
    surf = SURFACE_FUNCS[surface](r, k)
    n = len(surf) + ns(0.06)
    surf = _fit(surf, n)
    t = tvec(n)
    f1 = r.u(380, 620)                                   # 3D-printed shell modes
    shell = modal(n, [f1, f1 * 1.85, f1 * 2.9, f1 * 4.3], [0.02, 0.014, 0.009, 0.006],
                  [1.0, 0.6, 0.35, 0.2], r) * attack_decay(n, 0.0006, 10.0)
    shell += 0.5 * norm_peak(lp(r.noise(n) * np.exp(-t / 0.0012), 3500))
    weight = damped_sine(n, r.u(65, 85), 0.04, f_start=110, glide_tau=0.01) * attack_decay(n, 0.002, 10.0)
    sg = -4.0 if surface in SOFT_SURFACES else -3.0
    return mix((surf, 0), (shell, sg), (weight, -5))


# ==========================================================================
# UI and events (tonal)
def _room(x, r, rt=0.25, wet=-18.0):
    ir = reverb_ir(rt, r, stereo=False, predelay=0.006, bright=6000, dark=2000, early=3)
    return oneshot_reverb(x, ir, wet)


def _bell(f, dur, tau, r, partials=((1.0, 1.0), (2.0, 0.22), (3.0, 0.07)), attack=0.003, blip=0.0):
    n = ns(dur)
    t = tvec(n)
    out = np.zeros(n)
    for mult, amp in partials:
        ff = f * mult * (1.0 + blip * np.exp(-t / 0.01))
        out += amp * np.sin(sweep_phase(ff) + r.u(0, TAU)) * np.exp(-t / (tau / mult ** 0.7))
    return fade(out * attack_decay(n, attack, 10.0), 0, min(0.03, 0.4 * dur))


def _seq(notes, total, r, **kw):
    """notes: [(t0, freq, tau, gain_db)] of bells -> mono buffer."""
    out = np.zeros(ns(total))
    for t0, f, tau, g in notes:
        b = _bell(f, min(total - t0, 6 * tau), tau, r, **kw)
        place(out, b, ns(t0), db(g))
    return out


def _tick(f, tau, dur, r, click_db=-12.0):
    n = ns(dur)
    t = tvec(n)
    s = np.sin(sweep_phase(f * (1 + 0.25 * np.exp(-t / 0.003)))) * np.exp(-t / tau)
    s *= attack_decay(n, 0.0007, 10.0)
    c = hp(r.noise(n) * np.exp(-t / 0.0005), 4500)
    return fade(norm_peak(s) + db(click_db) * norm_peak(c), 0, 0.4 * dur)


def buzzer(f, dur, r, sub=0.22):
    """The remote's piezo beep (tone(PIN_BUZZ, f) for dur), softened: sine-ish, rounded edges."""
    n = ns(dur + 0.05)
    t = tvec(n)
    env = np.sin(0.5 * np.pi * np.clip(t / 0.005, 0, 1)) ** 2
    rel = np.clip((t - dur) / 0.03, 0, 1)
    env *= 0.5 + 0.5 * np.cos(np.pi * rel)
    ph = sweep_phase(f * (1 + 0.006 * np.exp(-t / 0.012)))
    x = np.sin(ph) + 0.10 * np.sin(2 * ph) + 0.04 * np.sin(3 * ph) + sub * np.sin(0.5 * ph)
    return x * env


def _power_sweep(up, dur, r):
    n = ns(dur)
    t = tvec(n)
    u = t / dur
    fa, fb = (170.0, 880.0) if up else (820.0, 150.0)
    f = fa * (fb / fa) ** smoothstep(u, 0, 1)
    ph = sweep_phase(f)
    x = lp(np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph), 2600)
    if up:
        env = smoothstep(u, 0, 0.6) * (1 - smoothstep(u, 0.85, 1.0))
    else:
        env = attack_decay(n, 0.01, dur * 0.35) * (1 - smoothstep(u, 0.8, 1.0))
    sh = bp(r.noise(n), 3000, 8000) * env
    return mix((x * env, 0), (sh, -26))


def ui_sound(name, r):
    if name == "move":
        return _room(_tick(2100, 0.010, 0.045, r), r, 0.2, -22)
    if name == "slider":
        return _tick(3000, 0.005, 0.025, r, click_db=-8)
    if name == "select":
        x = _bell(880, 0.16, 0.07, r, partials=((1, 1), (1.5, 0.5), (2, 0.25), (3, 0.06)), blip=0.04)
        return _room(x, r, 0.3, -16)
    if name == "back":
        n = ns(0.14)
        t = tvec(n)
        f = 495 + (660 - 495) * np.exp(-t / 0.025)
        ph = sweep_phase(f)
        x = fade((np.sin(ph) + 0.3 * np.sin(2 * ph)) * attack_decay(n, 0.003, 0.05), 0, 0.04)
        return _room(x, r, 0.3, -16)
    if name == "toggle_on":
        return _room(_seq([(0, 1046.5, 0.04, 0), (0.045, 1568.0, 0.06, 0)], 0.16, r), r, 0.25, -18)
    if name == "toggle_off":
        x = _seq([(0, 1568.0, 0.035, -2), (0.045, 1046.5, 0.05, 0)], 0.15, r)
        return _room(lp(x, 4000), r, 0.25, -18)
    if name == "error":
        out = np.zeros(ns(0.24))
        for t0, f in ((0.0, 247.0), (0.115, 233.0)):
            m = ns(0.08)
            tt = tvec(m)
            ph = TAU * f * tt
            tri = sum(((-1) ** h) * np.sin((2 * h + 1) * ph) / (2 * h + 1) ** 2 for h in range(5))
            place(out, fade(lp(tri, 1500) * attack_decay(m, 0.004, 0.035), 0, 0.03), ns(t0))
        return _room(out, r, 0.25, -18)
    if name == "start":
        total = 1.1
        x = _seq([(0.0, 659.3, 0.22, -2), (0.055, 830.6, 0.22, -2), (0.11, 987.8, 0.25, -1),
                  (0.165, 1318.5, 0.35, 0)], total, r)
        n = ns(total)
        t = tvec(n)
        sw = np.zeros(n)
        bands = [(300, 900), (900, 2500), (2500, 7000)]
        for i, (lo, hi) in enumerate(bands):
            c = 0.1 + 0.12 * i
            sw += bp(r.noise(n), lo, hi) * np.exp(-0.5 * ((t - c) / 0.07) ** 2)
        pad = (np.sin(TAU * 164.8 * t) + 0.6 * np.sin(TAU * 246.9 * t)) * attack_decay(n, 0.08, 0.35)
        y = mix((x, 0), (sw, -14), (pad, -12))
        return _room(y, r, 0.9, -12)
    if name == "screenshot":
        n = ns(0.17)
        out = np.zeros(n)
        for t0, f, g in ((0.0, 3200, 0), (0.075, 2600, -3)):
            m = ns(0.03)
            tt = tvec(m)
            c = lp(hp(r.noise(m) * attack_decay(m, 0.0004, 0.0025), 1500), 7000)
            c = norm_peak(c) + 0.7 * norm_peak(modal(m, [f, f * 1.6], [0.004, 0.0025], [1, 0.5], r))
            c += 0.8 * norm_peak(damped_sine(m, r.u(300, 380), 0.006) * attack_decay(m, 0.0008, 10.0))
            place(out, fade(c, 0, 0.01), ns(t0), db(g))
        whir = bp(r.noise(n), 900, 2800) * np.exp(-0.5 * ((tvec(n) - 0.04) / 0.018) ** 2)
        return _room(mix((out, 0), (whir, -12)), r, 0.2, -20)
    if name == "record_start":
        return _room(_seq([(0, 1046.5, 0.05, -1), (0.06, 1318.5, 0.05, -1), (0.12, 1568.0, 0.09, 0)],
                          0.32, r), r, 0.3, -16)
    if name == "record_stop":
        return _room(_seq([(0, 1568.0, 0.05, 0), (0.07, 1046.5, 0.09, 0)], 0.3, r), r, 0.3, -16)
    raise KeyError(name)


def event_sound(name, r):
    if name == "mode_auto":                      # RemoteController.ino: beep(200, 3000)
        return _room(buzzer(3000, 0.20, r), r, 0.3, -18)
    if name == "mode_manual":                    # beep(60, 2000)
        return _room(buzzer(2000, 0.06, r), r, 0.3, -18)
    if name == "chirp":                          # boot: beep(80); delay(120); beep(80) at 2500 Hz
        out = np.zeros(ns(0.36))
        place(out, buzzer(2500, 0.08, r), 0)
        place(out, buzzer(2500, 0.08, r), ns(0.20))
        return _room(out, r, 0.3, -18)
    if name == "arm":                            # power-up sweep + beep(150, 3200)
        total = 0.75
        out = np.zeros(ns(total))
        place(out, _power_sweep(True, 0.55, r), 0)
        place(out, norm_peak(buzzer(3200, 0.15, r)) * db(-3), ns(0.50))
        return _room(out, r, 0.35, -16)
    if name == "disarm":                         # beep(150, 1500) + power-down sweep
        total = 0.85
        out = np.zeros(ns(total))
        place(out, norm_peak(buzzer(1500, 0.15, r)) * db(-2), 0)
        place(out, norm_peak(_power_sweep(False, 0.62, r)), ns(0.18))
        return _room(out, r, 0.35, -16)
    if name == "ir_detect":
        n = ns(0.09)
        t = tvec(n)
        ph = sweep_phase(1320 * (1 + 0.12 * np.exp(-t / 0.008)))
        x = fade((np.sin(ph) + 0.2 * np.sin(2 * ph)) * attack_decay(n, 0.002, 0.025), 0, 0.04)
        return _room(x, r, 0.25, -18)
    if name == "estop":
        out = np.zeros(ns(0.55))
        t0 = 0.0
        for f, d in ((880, 0.09), (660, 0.09), (880, 0.09), (660, 0.12)):
            m = ns(d + 0.02)
            tt = tvec(m)
            ph = TAU * f * tt
            sq = sum(np.sin((2 * h + 1) * ph) / (2 * h + 1) ** 1.3 for h in range(5))
            env = np.sin(0.5 * np.pi * np.clip(tt / 0.004, 0, 1)) ** 2 * (1 - smoothstep(tt, d, d + 0.015))
            place(out, lp(sq, 3500) * env, ns(t0))
            t0 += d + 0.025
        return _room(out, r, 0.3, -16)
    if name == "pid_on":
        return _room(_seq([(0, 784.0, 0.06, -1), (0.07, 1174.7, 0.09, 0)], 0.3, r), r, 0.3, -16)
    if name == "pid_off":
        return _room(_seq([(0, 1174.7, 0.06, 0), (0.07, 784.0, 0.09, -1)], 0.3, r), r, 0.3, -16)
    if name == "warning":
        x = _seq([(0, 740.0, 0.12, 0), (0.17, 554.4, 0.16, 0)], 0.6, r,
                 partials=((1, 1), (2.0, 0.15), (3.0, 0.04)), attack=0.008)
        return _room(x, r, 0.4, -14)
    if name == "failure":
        total = 2.5
        n = ns(total)
        t = tvec(n)
        out = np.zeros(n)
        # 1) the pop: low thump + broadband crack
        pop = damped_sine(ns(0.2), 60, 0.04, f_start=140, glide_tau=0.01)
        place(out, norm_peak(pop), 0, 1.0)
        place(out, norm_peak(bp(r.noise(ns(0.03)) * np.exp(-tvec(ns(0.03)) / 0.004), 800, 9000)), 0, 0.8)
        # 2) fizz: sparks with a decaying rate + hiss + 100 Hz arc buzz
        fz_end = 1.0
        times, tt = [], 0.02
        while tt < fz_end:
            rate = 400.0 * np.exp(-tt / 0.3) + 15.0
            tt += r.g.exponential(1.0 / rate)
            times.append(tt)
        sparks = bp(sparse_impulses(n, times, r.g.lognormal(0, 0.8, len(times)) * r.g.choice([-1, 1], len(times))),
                    2000, 9000)
        hiss = hp(r.noise(n), 4000) * attack_decay(n, 0.01, 0.25) * (t < fz_end)
        saw = sum(np.sin(TAU * 100 * h * t) / h for h in range(1, 12))
        arc = lp(saw, 2500) * attack_decay(n, 0.01, 0.18) * (1 + 0.5 * clfo(n, 30, r))
        fizz = mix((sparks, 0), (hiss, -10), (arc, -12)) * (1 - smoothstep(t, 0.8, fz_end))
        out = mix((out, 0), (fizz, -5))
        # 3) the servo rail powers down
        pd = _power_sweep(False, 1.3, r)
        place(out, norm_peak(pd) * db(-4), ns(0.75))
        return _room(out, r, 0.6, -14)
    raise KeyError(name)


# ==========================================================================
# servo loops (mono, seamless): 18 x MG995, PWM hold buzz + geared motor whine
SERVO_LOOP_S = 6.0


def servo_layer(name, r):
    L = SERVO_LOOP_S
    n = ns(L)
    imp = np.zeros(n)
    for _ in range(18):                                   # 50 Hz PWM frames -> hold buzz
        f = qfreq(50.0 + r.u(-0.6, 0.6), L)
        k = int(round(f * L))
        pos = ((np.arange(k) / f + r.u(0, 1 / f)) * SR).astype(int) % n
        np.add.at(imp, pos, r.u(0.4, 1.0) * (1 + 0.25 * r.noise(k)))
    res = lambda f: (band_gain(f, 250, 5000, 2) * bump_gain(f, 900, 2.5, 9)
                     * bump_gain(f, 1900, 3.0, 8) * bump_gain(f, 3100, 3.0, 5))
    k = ns(0.0012)
    imp = np.real(np.fft.ifft(np.fft.fft(imp) * np.fft.fft(np.hanning(k), n)))   # soft 1.2 ms grains (circular)
    buzz = fft_filter(imp, res)
    f0 = {"idle": 520.0, "walk": 820.0, "strain": 1180.0}[name]
    parts = {"idle": (1, 0.3, 0.1), "walk": (1, 0.45, 0.25, 0.12),
             "strain": (1, 0.6, 0.4, 0.25, 0.15)}[name]
    whine = np.zeros(n)
    for _ in range(6):
        fv = f0 * (1 + r.u(-0.07, 0.07))
        ft = fv * (1 + r.u(0.015, 0.035) * clfo(n, r.u(0.4, 1.6), r))
        ph = periodic_phase(ft)
        v = sum(a * np.sin(h * ph + r.u(0, TAU)) for h, a in enumerate(parts, start=1))
        v += 0.3 * np.sin(periodic_phase(ft / r.u(2.5, 3.2)))      # slower gear stage
        am = 0.6 + 0.4 * np.tanh(clfo(n, r.u(0.3, 1.2), r))
        whine += v * am
    mesh = 0.5 + 0.5 * np.sin(periodic_phase(np.full(n, f0 * 1.5)))
    grit = cnoise(n, r, 1200, 5000) * mesh
    levels = {"idle": ((buzz, 0), (whine, -20), (grit, -28)),
              "walk": ((whine, 0), (buzz, -8), (grit, -15)),
              "strain": ((whine, 0), (buzz, -4), (grit, -10))}[name]
    x = mix(*levels)
    return fft_filter(x, lambda f: band_gain(f, 60, 3800, 2))       # muffled by the shell


# ==========================================================================
# ambience building blocks (stereo, circular)
def _gust(n, r, rate, depth, lag_s=0.0):
    g = 0.5 + 0.5 * np.tanh(0.9 * clfo(n, rate, r))
    env = (1 - depth) + depth * g
    if lag_s:
        return env, np.roll(env, ns(lag_s))
    return env, env


def _wind(n, r, lo, hi, rate, depth, tilt=-3.0, bright=(1500, 6000), bright_db=-8.0, corr=0.6):
    c = cnoise(n, r, lo, hi, 2, tilt)
    out = np.zeros((2, n))
    eL, eR = _gust(n, r, rate, depth, lag_s=r.u(0.2, 0.6))
    for ch, e in ((0, eL), (1, eR)):
        base = corr * c + np.sqrt(1 - corr ** 2) * cnoise(n, r, lo, hi, 2, tilt)
        br = cnoise(n, r, bright[0], bright[1], 2, -2.0)
        out[ch] = e * base + db(bright_db) * (e ** 2.5) * br
    return out


def _syllable(r, dur, f0, f1, curve="lin", trill=0.0, trill_depth=0.0, harm=0.08):
    n = ns(dur)
    u = np.linspace(0, 1, n)
    if curve == "exp":
        f = f0 * (f1 / f0) ** u
    elif curve == "arch":
        f = f0 + (f1 - f0) * np.sin(np.pi * u)
    elif curve == "late":
        f = f0 + (f1 - f0) * u ** 2.5
    else:
        f = f0 + (f1 - f0) * u
    t = tvec(n)
    if trill:
        f = f + trill_depth * np.sin(TAU * trill * t)
    ph = sweep_phase(f)
    a, b = r.u(0.4, 1.2), r.u(0.6, 1.8)
    amp = (u ** a) * ((1 - u) ** b)
    amp /= np.max(amp) + 1e-12
    return amp * (np.sin(ph) + harm * np.sin(2 * ph + 0.5))


def _join(parts):
    """parts: [(gap_before_s, signal)] -> concatenated mono."""
    out = []
    for gap, x in parts:
        out.append(np.zeros(ns(gap)) if gap > 0 else np.zeros(0))
        out.append(x)
    return np.concatenate(out) if out else np.zeros(1)


def bird_warbler(r):                 # skylark-like continuous babble (meadow, high in the sky)
    parts = []
    for _ in range(r.i(22, 40)):
        f0 = r.u(2800, 6500)
        f1 = np.clip(f0 * r.u(0.7, 1.4), 2500, 7500)
        tr = r.u(30, 60) if r.u(0, 1) < 0.25 else 0.0
        parts.append((r.u(0.004, 0.03), _syllable(r, r.u(0.025, 0.07), f0, f1,
                                                   r.choice(["lin", "exp", "arch"]), tr, r.u(200, 500))))
    return _join(parts)


def bird_tit(r):                     # "tee-chu tee-chu" two-note song
    s = r.u(0.92, 1.08)
    parts = []
    for i in range(r.i(3, 5)):
        parts.append((0.12 if i else 0.0, _syllable(r, 0.07 * s, 5200 * s, 4700 * s, "lin")))
        parts.append((0.05, _syllable(r, 0.09 * s, 3500 * s, 3300 * s, "arch", harm=0.12)))
    return _join(parts)


def bird_sparrow(r):                 # irregular chips
    parts = []
    for i in range(r.i(4, 7)):
        f = r.u(3000, 3500)
        parts.append((r.u(0.08, 0.28) if i else 0.0,
                      _syllable(r, r.u(0.035, 0.055), f, f * r.u(1.35, 1.6), "arch", harm=0.15)))
    return _join(parts)


def bird_thrush(r):                  # melodic repeated phrases (forest)
    phrases = []
    for p in range(r.i(2, 3)):
        notes = []
        for _ in range(r.i(3, 6)):
            kind = r.choice(["up", "down", "trill", "double"])
            f = r.u(1800, 3600)
            if kind == "up":
                notes.append((r.u(0.03, 0.08), _syllable(r, r.u(0.08, 0.16), f, f * r.u(1.15, 1.4), "exp")))
            elif kind == "down":
                notes.append((r.u(0.03, 0.08), _syllable(r, r.u(0.08, 0.18), f * 1.3, f, "exp")))
            elif kind == "trill":
                notes.append((r.u(0.03, 0.08), _syllable(r, r.u(0.12, 0.22), f, f, "lin", r.u(25, 40), r.u(250, 450))))
            else:
                notes.append((r.u(0.03, 0.06), _syllable(r, 0.06, f, f * 1.1, "arch")))
                notes.append((0.03, _syllable(r, 0.06, f, f * 1.1, "arch")))
        phrase = _join(notes)
        for rep in range(r.i(2, 3)):        # song thrushes repeat each phrase
            phrases.append((r.u(0.25, 0.45) if (p or rep) else 0.0, phrase * r.u(0.8, 1.0)))
    return _join(phrases)


def bird_dove(r):                    # soft low "hoo-HOO-hoo, hoo-hoo" (forest, distant)
    f = r.u(470, 560)
    parts = []
    for gap, d, g in ((0, 0.25, 0.7), (0.08, 0.42, 1.0), (0.08, 0.22, 0.75), (0.35, 0.25, 0.8), (0.08, 0.25, 0.7)):
        s = _syllable(r, d, f * 1.03, f * 0.95, "lin", harm=0.2)
        parts.append((gap, lp(s, 1200) * g))
    return _join(parts)


def woodpecker(r):
    n_k = r.i(12, 20)
    rate = r.u(15, 20)
    f = r.u(900, 1400)
    out = np.zeros(ns(n_k / rate + 0.1))
    for i in range(n_k):
        m = ns(0.03)
        k = modal(m, [f, f * 2.3, f * 3.7], [0.006, 0.004, 0.002], [1, 0.4, 0.2], r)
        k += 0.5 * lp(r.noise(m) * np.exp(-tvec(m) / 0.001), 4000)
        place(out, k, ns(i / rate), 0.6 + 0.4 * (1 - i / n_k))
    return out


def gull(r):                         # laughing-gull style "kyow kyow"
    calls = []
    base = r.u(650, 850)
    for i in range(r.i(2, 5)):
        d = r.u(0.26, 0.36)
        n = ns(d)
        u = np.linspace(0, 1, n)
        f = base * (1.0 + 1.0 * smoothstep(u, 0, 0.2) - 0.55 * smoothstep(u, 0.2, 1.0)) * r.u(0.95, 1.05)
        ph = sweep_phase(f)
        x = sum((1.0 / h ** 0.8) * np.sin(h * ph) for h in range(1, 9))
        x *= 1 + 0.15 * np.sin(TAU * 70 * tvec(n))
        x = peak_filter(x, r.u(1900, 2500), 1.5) + 0.3 * x
        x *= np.sin(np.pi * u) ** 0.7
        calls.append((r.u(0.08, 0.2) if i else 0.0, lp(x, 5000)))
    return _join(calls)


def hawk(r):                         # distant raptor "kee-eeer" with a mountain echo
    d = r.u(1.0, 1.4)
    n = ns(d)
    u = np.linspace(0, 1, n)
    f = r.u(2700, 3000) * (1 - 0.22 * smoothstep(u, 0.1, 1.0))
    ph = sweep_phase(f)
    x = (np.sin(ph) + 0.25 * np.sin(2 * ph)) * (1 + 0.2 * clfo(n, 80, r))
    x *= smoothstep(u, 0, 0.08) * (1 - smoothstep(u, 0.6, 1.0))
    out = np.zeros(n + ns(1.6))
    place(out, x, 0)
    place(out, lp(x, 2500), ns(0.72), db(-10))         # echo from the cliffs
    place(out, lp(x, 1800), ns(1.45), db(-18))
    return out


def bee(r, dur=None):
    dur = dur or r.u(2.0, 3.2)
    n = ns(dur)
    t = tvec(n)
    u = t / dur
    f = r.u(190, 240) * (1 + 0.03 * np.tanh((0.5 - u) * 6))        # doppler-ish
    ph = sweep_phase(f)
    x = sum(np.sin(h * ph) / h for h in range(1, 14))
    x = lp(x, 2500) * (1 + 0.2 * np.sin(TAU * r.u(6, 11) * t))
    return x * np.exp(-0.5 * ((u - 0.5) / 0.2) ** 2)


def _scatter(buf, rev, r, maker, count, pan=(-0.9, 0.9), dist=(0.2, 1.0), send=(-14, -6),
             lp_near=12000, lp_far=4000, gain_db=0.0):
    """Place ``count`` events made by ``maker(r)`` at random times (wrap-around) and places."""
    n = buf.shape[-1]
    for _ in range(count):
        x = maker(r)
        d = r.u(*dist)
        x = lp(x, lp_near + (lp_far - lp_near) * d)
        g = db(gain_db - 12.0 * d)
        st = pan_stereo(x, r.u(*pan))
        t0 = int(r.u(0, n))
        place_wrap(buf, st, t0, g)
        place_wrap(rev, st, t0, g * db(send[0] + (send[1] - send[0]) * d))


def _crickets(n, r, L, count=3, level=1.0):
    out = np.zeros((2, n))
    for _ in range(count):
        fc = r.u(4200, 5000)
        period = r.u(0.35, 0.6)
        k = max(1, int(round(L / period)))
        pulses = r.i(3, 4)
        m = ns(0.016)
        tt = tvec(m)
        pulse = np.sin(TAU * fc * tt) * np.sin(np.pi * tt / tt[-1]) ** 2
        chirp = np.zeros(ns(pulses * 0.024))
        for p in range(pulses):
            place(chirp, pulse, ns(p * 0.024))
        chirp += 0.1 * np.concatenate([chirp[1:], [0]])
        mono = np.zeros(n)
        off = r.u(0, period)
        for j in range(k):
            t0 = (off + j * L / k + r.u(-0.02, 0.02)) * SR
            place_wrap(mono, chirp, int(t0) % n, r.u(0.6, 1.0))
        mono = fft_filter(mono, lambda f: band_gain(f, None, 7000, 2))
        out += pan_stereo(mono, r.u(-0.8, 0.8)) * level * r.u(0.4, 1.0)
    return out


def _creek(n, r, L):
    mono = np.zeros(n)
    for _ in range(int(140 * L)):
        b = _bubble(r, r.lu(350, 2200), r.g.lognormal(0, 0.5))
        place_wrap(mono, b, int(r.u(0, n)))
    rush = cnoise(n, r, 300, 3000, 2, -3) * (0.8 + 0.2 * clfo(n, 0.5, r))
    x = norm_peak(mono) + 0.35 * norm_peak(rush)
    x = fft_filter(x, lambda f: band_gain(f, 150, 3500, 2))
    st = np.vstack([x, 0.55 * np.roll(x, ns(0.013))])                 # off to the left
    return st


def _wave(r, dur):
    n = ns(dur)
    t = tvec(n)
    u = t / dur
    ct = r.u(0.25, 0.35)
    rise = smoothstep(u, 0.0, ct)
    roar = rise * np.exp(-np.maximum(u - ct, 0) / 0.25)
    crash = smoothstep(u, ct - 0.03, ct) * np.exp(-np.maximum(u - ct, 0) / 0.05)
    wash = smoothstep(u, ct, ct + 0.08) * np.exp(-np.maximum(u - ct, 0) / 0.32)
    fizz = smoothstep(u, ct + 0.05, ct + 0.2) * (1 - smoothstep(u, 0.7, 1.0))
    out = np.zeros((2, n))
    for ch in range(2):
        low = lp(r.noise(n), 380) * roar
        mid = bp(r.noise(n), 300, 1800) * roar ** 1.5
        cr = bp(r.noise(n), 500, 6500) * crash
        wa = bp(r.noise(n), 1500, 9000) * wash
        times = np.sort(r.g.uniform(0, dur, int(2500 * dur)))
        foam = bp(sparse_impulses(n, times, r.g.lognormal(0, 0.7, len(times))), 3000, 9500) * fizz
        out[ch] = mix((low, 0), (mid, -4), (cr, -3), (wa, -5), (foam, -9))
    return fade(out * (1 - smoothstep(u, 0.85, 1.0)), 0.05, 0.1) * r.u(0.7, 1.0)


def _finish_amb(dry, rev, r, rt60, wet_db, bright=6000, dark=1500):
    ir = reverb_ir(rt60, r, stereo=True, predelay=0.02, bright=bright, dark=dark, early=4)
    wet = circ_convolve(rev, ir)
    return dry + wet * db(wet_db)


AMB_LOOP_S = {"menu": 40.0}
AMB_DEFAULT_S = 30.0


def ambience(name, r):
    L = AMB_LOOP_S.get(name, AMB_DEFAULT_S)
    n = ns(L)
    z = lambda: np.zeros((2, n))
    if name == "lab":
        room = cnoise(n, r, 25, 500, 2, -3.0, ch=2)
        air = cnoise(n, r, 80, 2500, 2, -4.5, ch=2) * (0.9 + 0.1 * clfo(n, 0.05, r))
        t = tvec(n)
        fan = sum(a * np.sin(TAU * qfreq(118.0 * h, L) * t + r.u(0, TAU)) for h, a in ((1, 1), (2, 0.4), (3, 0.15)))
        fan *= 1 + 0.15 * clfo(n, 0.3, r)
        hum = np.sin(TAU * 100.0 * t) + 0.3 * np.sin(TAU * 200.0 * t)
        x = mix((room, 0), (air, -3), (np.vstack([fan, fan]), -22), (np.vstack([hum, hum]), -30))
        return x
    if name == "meadow":
        bed = _wind(n, r, 120, 2500, 0.15, 0.55, tilt=-3.0, bright=(1500, 7000), bright_db=-10)
        dry, rev = z(), z()
        _scatter(dry, rev, r, bird_warbler, 2, dist=(0.5, 0.9), gain_db=-2)
        _scatter(dry, rev, r, bird_tit, 3, dist=(0.2, 0.8))
        _scatter(dry, rev, r, bird_sparrow, 3, dist=(0.1, 0.7))
        _scatter(dry, rev, r, bee, 1, dist=(0.0, 0.2), gain_db=-6)
        birds = _finish_amb(dry, rev, r, 0.8, -6)
        ins = _crickets(n, r, L, 3)
        return mix((bed, 0), (birds, -3), (ins, -17))
    if name == "forest":
        lowwind = _wind(n, r, 60, 700, 0.1, 0.5, tilt=-4.0, bright=(700, 2000), bright_db=-12)
        g, _ = _gust(n, r, 0.12, 0.7)
        am = np.maximum(clfo(n, 40, r), 0) ** 1.5
        leaves = cnoise(n, r, 1500, 9000, 2, -2.0, ch=2) * (0.3 + am) * (g ** 1.5)
        dry, rev = z(), z()
        _scatter(dry, rev, r, bird_thrush, 3, dist=(0.2, 0.8))
        _scatter(dry, rev, r, bird_tit, 2, dist=(0.4, 0.9))
        _scatter(dry, rev, r, bird_dove, 1, dist=(0.6, 0.9), gain_db=-4)
        _scatter(dry, rev, r, woodpecker, 1, dist=(0.6, 0.9), gain_db=-6)
        birds = _finish_amb(dry, rev, r, 1.6, -4, bright=5000, dark=1200)
        creek = _creek(n, r, L)
        return mix((lowwind, 0), (leaves, -4), (birds, -4), (creek, -11))
    if name == "alpine":
        bed = _wind(n, r, 50, 1800, 0.12, 0.8, tilt=-3.5, bright=(800, 4000), bright_db=-6)
        g, _ = _gust(n, r, 0.12, 1.0)
        t = tvec(n)
        whistle = np.zeros((2, n))
        for ch in range(2):
            f = r.u(560, 700) * (1 + 0.6 * g)
            base = np.sin(periodic_phase(f))
            amn = 0.5 + 0.5 * np.tanh(2 * clfo(n, 3.0, r))
            whistle[ch] = base * amn * g ** 3
        rumble = cnoise(n, r, 25, 180, 2, 0.0, ch=2) * (0.5 + 0.5 * g)
        dry, rev = z(), z()
        _scatter(dry, rev, r, hawk, 1, dist=(0.6, 0.85), gain_db=-6)
        far = _finish_amb(dry, rev, r, 1.2, -8)
        return mix((bed, 0), (whistle, -20), (rumble, -8), (far, -8))
    if name == "beach":
        waves = z()
        k = 4
        lens = np.array([r.u(6.5, 9.0) for _ in range(k)])
        lens *= L / lens.sum()
        t0 = r.u(0, 2)
        for d in lens:
            w = _wave(r, d * 1.15)
            place_wrap(waves, w, ns(t0))
            t0 += d
        bed = cnoise(n, r, 80, 800, 2, -3.0, ch=2) * 0.5                # distant surf floor
        breeze = _wind(n, r, 200, 3000, 0.12, 0.5, bright_db=-12)
        dry, rev = z(), z()
        _scatter(dry, rev, r, gull, 2, dist=(0.4, 0.9), gain_db=-2)
        gulls = _finish_amb(dry, rev, r, 0.6, -8)
        return mix((waves, 0), (bed, -10), (breeze, -12), (gulls, -6))
    if name == "desert":
        bed = _wind(n, r, 70, 1500, 0.1, 0.7, tilt=-3.5, bright=(1500, 5000), bright_db=-10)
        eL, eR = _gust(n, r, 0.1, 0.9, lag_s=0.8)
        am = np.maximum(clfo(n, 60, r), 0) ** 2
        hiss = cnoise(n, r, 3500, 14000, 2, -1.5, ch=2) * (0.2 + am)
        hiss[0] *= eL ** 2
        hiss[1] *= eR ** 2
        return mix((bed, 0), (hiss, -11))
    if name == "mars":
        wind = _wind(n, r, 30, 320, 0.05, 0.7, tilt=-2.0, bright=(300, 900), bright_db=-16)
        t = tvec(n)
        drone = np.zeros((2, n))
        for f, a in ((110.0, 1.0), (164.6, 0.55), (220.3, 0.3), (1318.5, 0.05)):
            for ch in range(2):
                ff = qfreq(f * (1 + r.u(-0.002, 0.002)), L)
                amp = 0.6 + 0.4 * np.tanh(clfo(n, 0.04, r))
                drone[ch] += a * amp * np.sin(TAU * ff * t + r.u(0, TAU))
        ir = reverb_ir(3.5, r, stereo=True, predelay=0.03, bright=3000, dark=900)
        drone = 0.5 * drone + circ_convolve(drone, ir) * 0.7
        return mix((wind, 0), (drone, -19))
    if name == "menu":
        return _menu_pad(n, L, r)
    raise KeyError(name)


def _midi(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def _menu_pad(n, L, r):
    """Warm, slow D-major pad: Dmaj9 -> Bm9 -> Gmaj9 -> Aadd9, 10 s each, soft shimmer."""
    chords = [(38, [50, 57, 66, 73, 76]), (35, [47, 54, 62, 69, 73]),
              (31, [43, 50, 59, 66, 69]), (33, [45, 52, 61, 71, 76])]
    seg = L / len(chords)
    xf = 3.0                                        # crossfade between chords (s)
    out = np.zeros((2, n))
    for i, (bass, notes) in enumerate(chords):
        start = i * seg - xf / 2
        s0 = int(round(start * SR))                  # may be negative (wraps to the loop end)
        m = ns(seg + xf)
        tt = (s0 + np.arange(m)) / SR                # absolute (unwrapped) time
        u = np.arange(m) / SR
        env = smoothstep(u, 0, xf) * (1 - smoothstep(u, seg, seg + xf))
        bright = 0.55 + 0.45 * np.sin(TAU * tt / (L / 2) + 0.7)        # slow filter movement
        acc = np.zeros((2, m))
        for note in notes:
            f = _midi(note)
            for cents in (-6.0, 0.0, 6.0):
                fd = qfreq(f * 2 ** (cents / 1200.0), L)
                v = np.zeros(m)
                for h in range(1, 7):
                    if fd * h > 6000:
                        break
                    v += (bright ** (h - 1)) / h ** 1.6 * np.sin(TAU * fd * h * tt + r.u(0, TAU))
                p = np.clip(cents / 8.0 + r.u(-0.3, 0.3), -0.9, 0.9)
                acc += pan_stereo(v, p) * (0.8 if note > 70 else 1.0)
        fb = qfreq(_midi(bass), L)
        sub = np.sin(TAU * fb * tt) + 0.25 * np.sin(TAU * 2 * fb * tt)
        acc += 1.4 * np.vstack([sub, sub])
        place_wrap(out, acc * env, s0 % n)
    sh = np.zeros((2, n))
    penta = [86, 88, 90, 93, 95, 98]
    t0 = r.u(0, 2)
    while t0 < L:
        f = _midi(r.choice(penta))
        b = _bell(f, 3.0, 1.2, r, partials=((1, 1), (2.0, 0.12)), attack=0.02)
        place_wrap(sh, pan_stereo(b, r.u(-0.7, 0.7)), ns(t0), r.u(0.4, 1.0))
        t0 += r.u(2.2, 4.5)
    out = mix((out, 0), (sh, -20))
    ir = reverb_ir(2.8, r, stereo=True, predelay=0.03, bright=5000, dark=1500)
    wet = circ_convolve(out, ir)
    y = out + wet * (np.std(out) / (np.std(wet) + 1e-12)) * db(-4)
    return fft_filter(y, lambda f: band_gain(f, 30, 5500, 1))


# ==========================================================================
# render a key -> finished float samples
def seed_for(key: str) -> int:
    return zlib.crc32(("hexapod-twin-audio/" + catalog.BANK_VERSION + "/" + key).encode())


def synth(key: str) -> np.ndarray:
    """Raw (un-normalised) samples for a key."""
    r = Rand(seed_for(key))
    parts = key.split(":")
    cat = parts[0]
    if cat == "step":
        return footstep(parts[1], r)
    if cat == "bump":
        return bump(parts[1], r)
    if cat == "ui":
        return ui_sound(parts[1], r)
    if cat == "event":
        return event_sound(parts[1], r)
    if cat == "servo":
        return servo_layer(parts[1], r)
    if cat == "amb":
        return ambience(parts[1], r)
    raise KeyError(key)


def _trim_tail(x, floor_db=-60.0):
    """Drop the inaudible end of a one-shot (reverb tails below ``floor_db`` re peak)."""
    a = np.abs(x) if x.ndim == 1 else np.max(np.abs(x), axis=0)
    k = ns(0.005)
    a = np.convolve(a, np.ones(k) / k, mode="same")
    idx = np.nonzero(a > np.max(a) * db(floor_db))[0]
    if not len(idx):
        return x
    end = min(x.shape[-1], int(idx[-1]) + ns(0.01))
    return x[..., :end]


def render(key: str) -> tuple[np.ndarray, dict]:
    """Finished sound for ``key``: DC-free, faded, loudness-normalised, peak < ceiling."""
    x = np.asarray(synth(key), dtype=float)
    loop = catalog.is_loop(key)
    if loop:
        x = fft_filter(x, lambda f: (f >= 18.0).astype(float))        # DC/sub-sonic out, circular
        lufs = loudness_integrated(x)
    else:
        x = _trim_tail(hp(x, 20.0, 2))
        x = fade(x, 0.0005, min(0.02, 0.15 * x.shape[-1] / SR))
        lufs = loudness_short_max(x)
    target = catalog.loudness_target(key)
    g = db(target - lufs)
    ceiling = db(catalog.PEAK_CEILING_DB)
    pk = float(np.max(np.abs(x))) * g
    limited = False
    if pk > ceiling:
        g *= ceiling / pk
        limited = True
    y = x * g
    info = {"key": key, "loop": loop, "target_lufs": target,
            "lufs": round(loudness_integrated(y) if loop else loudness_short_max(y), 2),
            "peak_db": round(peak_db(y), 2), "peak_limited": limited,
            "duration_s": round(y.shape[-1] / SR, 4), "channels": 1 if y.ndim == 1 else y.shape[0]}
    return y.astype(np.float32), info
