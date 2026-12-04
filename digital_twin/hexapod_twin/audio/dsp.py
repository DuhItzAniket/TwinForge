"""Small numpy/scipy DSP toolkit for the procedural sound bank.

Two families of helpers:

* causal filters (scipy ``sosfilt``) for one-shot sounds, so transients keep
  their natural attack;
* *circular* helpers (FFT-domain filtering, periodic random LFOs, wrap-around
  event placement, circular convolution reverb) for loops. A loop built only
  from circular operations is seamless by construction: the sample after the
  last one is exactly the first one.

Plus loudness/peak/DC/loop-seam metrics (BS.1770-style K-weighting, "LUFS-ish")
and a 16-bit WAV writer/reader with TPDF dither.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from scipy import signal

SR = 44100
TAU = 2.0 * np.pi


def ns(sec: float, sr: int = SR) -> int:
    return max(1, int(round(sec * sr)))


def tvec(n: int, sr: int = SR) -> np.ndarray:
    return np.arange(n) / sr


class Rand:
    """numpy Generator with a few sound-design conveniences."""

    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def u(self, a, b):
        return float(self.g.uniform(a, b))

    def lu(self, a, b):                       # log-uniform
        return float(np.exp(self.g.uniform(np.log(a), np.log(b))))

    def i(self, a, b):                        # inclusive int
        return int(self.g.integers(a, b + 1))

    def noise(self, n, ch=None):
        return self.g.standard_normal(n if ch is None else (ch, n))

    def choice(self, seq):
        return seq[int(self.g.integers(0, len(seq)))]

    def sign(self):
        return 1.0 if self.g.random() < 0.5 else -1.0


# --------------------------------------------------------------------------
# causal filters (one-shots)
def _sos(kind, f, order, sr):
    nyq = 0.5 * sr
    if kind == "bandpass":
        lo, hi = f
        lo = float(np.clip(lo, 15.0, nyq * 0.9))
        hi = float(np.clip(hi, lo * 1.05, nyq * 0.95))
        return signal.butter(order, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    f = float(np.clip(f, 15.0, nyq * 0.95))
    return signal.butter(order, f / nyq, btype=kind, output="sos")


def lp(x, f, order=2, sr=SR):
    return signal.sosfilt(_sos("lowpass", f, order, sr), x, axis=-1)


def hp(x, f, order=2, sr=SR):
    return signal.sosfilt(_sos("highpass", f, order, sr), x, axis=-1)


def bp(x, lo, hi, order=2, sr=SR):
    return signal.sosfilt(_sos("bandpass", (lo, hi), order, sr), x, axis=-1)


def peak_filter(x, f, q, sr=SR):
    """Resonant band-pass (constant 0 dB peak gain) - a 'formant'."""
    b, a = signal.iirpeak(float(np.clip(f, 20, sr * 0.45)), q, fs=sr)
    return signal.lfilter(b, a, x, axis=-1)


# --------------------------------------------------------------------------
# envelopes and fades
def attack_decay(n, attack, tau, hold=0.0, sr=SR):
    """Smooth (sin^2) attack then exponential decay with time constant ``tau``."""
    t = tvec(n, sr)
    a = np.ones(n) if attack <= 0 else np.sin(0.5 * np.pi * np.clip(t / attack, 0, 1)) ** 2
    d = np.exp(-np.maximum(t - attack - hold, 0.0) / max(tau, 1e-5))
    return a * d


def fade(x, fin=0.0, fout=0.0, sr=SR):
    """Raised-cosine fade in/out (in place on a copy). Works on (n,) or (ch, n)."""
    y = np.array(x, dtype=float, copy=True)
    n = y.shape[-1]
    if fin > 0:
        k = min(n, ns(fin, sr))
        y[..., :k] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    if fout > 0:
        k = min(n, ns(fout, sr))
        y[..., n - k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, k + 1) / k)
    return y


def smoothstep(x, a, b):
    t = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def place(buf, x, start, gain=1.0):
    """Add ``x`` into ``buf`` at sample ``start`` (truncating at the end)."""
    start = int(start)
    if start >= buf.shape[-1] or start + x.shape[-1] <= 0:
        return buf
    a = max(0, start)
    b = min(buf.shape[-1], start + x.shape[-1])
    buf[..., a:b] += gain * x[..., a - start:b - start]
    return buf


def place_wrap(buf, x, start, gain=1.0):
    """Add ``x`` into the loop ``buf`` at ``start``, wrapping past the end (circular)."""
    n = buf.shape[-1]
    idx = (int(start) + np.arange(x.shape[-1])) % n
    if buf.ndim == 1:
        np.add.at(buf, idx, gain * x)
    else:
        for c in range(buf.shape[0]):
            np.add.at(buf[c], idx, gain * (x[c] if x.ndim == 2 else x))
    return buf


def norm_peak(x, peak=1.0):
    m = float(np.max(np.abs(x))) if x.size else 0.0
    return x * (peak / m) if m > 1e-12 else x


def db(g):
    return 10.0 ** (g / 20.0)


def mix(*parts):
    """mix((signal, gain_db), ...) of equal-length arrays; each part is peak-normalised first."""
    out = None
    for x, g in parts:
        y = norm_peak(np.asarray(x, dtype=float)) * db(g)
        out = y if out is None else out + y
    return out


# --------------------------------------------------------------------------
# oscillators
def sweep_phase(freq, sr=SR):
    """Phase (radians) of an oscillator whose instantaneous frequency is ``freq`` (array)."""
    return TAU * np.cumsum(freq) / sr


def damped_sine(n, f0, tau, f_start=None, glide_tau=0.006, phase=0.0, sr=SR):
    """Damped sinusoid; optional pitch glide from ``f_start`` down/up to ``f0``."""
    t = tvec(n, sr)
    if f_start is None:
        ph = TAU * f0 * t + phase
    else:
        f = f0 + (f_start - f0) * np.exp(-t / glide_tau)
        ph = sweep_phase(f, sr) + phase
    return np.sin(ph) * np.exp(-t / max(tau, 1e-5))


def modal(n, freqs, taus, amps, r: Rand | None = None, sr=SR):
    """Bank of damped sine modes (struck object)."""
    t = tvec(n, sr)
    out = np.zeros(n)
    for f, tau, a in zip(freqs, taus, amps):
        if f >= sr * 0.45:
            continue
        ph = r.u(0, TAU) if r is not None else 0.0
        out += a * np.sin(TAU * f * t + ph) * np.exp(-t / tau)
    return out


def sparse_impulses(n, times_s, amps, sr=SR):
    """Impulse train (fractional positions rounded) for granular textures."""
    x = np.zeros(n)
    idx = np.clip(np.round(np.asarray(times_s) * sr).astype(int), 0, n - 1)
    np.add.at(x, idx, np.asarray(amps, dtype=float))
    return x


# --------------------------------------------------------------------------
# circular (loop) helpers
def band_gain(f, lo=None, hi=None, order=2, tilt_db_oct=0.0, f_ref=1000.0):
    """Butterworth-like magnitude response evaluated on a frequency grid (for FFT filtering)."""
    f = np.asarray(f, dtype=float)
    fs = np.maximum(f, 1e-3)
    g = np.ones_like(fs)
    if lo:
        g /= np.sqrt(1.0 + (lo / fs) ** (2 * order))
    if hi:
        g /= np.sqrt(1.0 + (fs / hi) ** (2 * order))
    if tilt_db_oct:
        g *= (fs / f_ref) ** (tilt_db_oct / 6.0206)
    g[f < 18.0] = 0.0         # no DC / sub-sonic content in loops
    return g


def bump_gain(f, centre, q, gain_db):
    """Gaussian (in log-frequency) bump for FFT-domain EQ."""
    f = np.maximum(np.asarray(f, dtype=float), 1e-3)
    w = np.log2(f / centre) * q
    return 1.0 + (db(gain_db) - 1.0) * np.exp(-0.5 * w * w)


def fft_filter(x, gain_fn, sr=SR):
    """Circular (zero-phase) filtering of a loop: multiply the spectrum by gain_fn(freqs)."""
    n = x.shape[-1]
    X = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    return np.fft.irfft(X * gain_fn(f), n=n, axis=-1)


def cnoise(n, r: Rand, lo=None, hi=None, order=2, tilt_db_oct=0.0, ch=None, sr=SR):
    """Periodic coloured noise of length n (seamless when looped)."""
    w = r.noise(n, ch)
    y = fft_filter(w, lambda f: band_gain(f, lo, hi, order, tilt_db_oct), sr)
    s = np.std(y)
    return y / s if s > 0 else y


def clfo(n, rate_hz, r: Rand, sr=SR):
    """Smooth periodic random modulation (unit std) with energy below ``rate_hz``."""
    w = r.noise(n)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    W *= np.exp(-0.5 * (f / max(rate_hz, 1e-3)) ** 2)
    W[0] = 0.0
    y = np.fft.irfft(W, n=n)
    s = np.std(y)
    return y / s if s > 0 else y


def periodic_phase(freq, sr=SR):
    """Phase for a loop: like sweep_phase, but nudged so it ends on a whole number of cycles."""
    freq = np.asarray(freq, dtype=float)
    n = len(freq)
    inc = TAU * freq / sr
    ph = np.concatenate([[0.0], np.cumsum(inc[:-1])])      # phase[0] = 0
    total = ph[-1] + inc[-1]                               # phase of sample n (== sample 0)
    k = max(1.0, float(np.round(total / TAU)))
    return ph - (total - TAU * k) * (np.arange(n) / n)     # phase[n] == 2*pi*k exactly


def qfreq(f, loop_s):
    """Quantise a frequency so it completes a whole number of cycles in ``loop_s``."""
    return max(1.0, round(f * loop_s)) / loop_s


def circ_convolve(x, ir):
    """Circular convolution (seamless reverb on a loop). x: (n,) or (ch, n); ir: (m,) or (ch, m)."""
    n = x.shape[-1]
    X = np.fft.rfft(x, axis=-1)
    H = np.fft.rfft(ir, n=n, axis=-1)
    return np.fft.irfft(X * H, n=n, axis=-1)


def reverb_ir(rt60, r: Rand, stereo=True, predelay=0.012, bright=7000.0, dark=1800.0,
              early=6, sr=SR):
    """Exponentially decaying noise IR with frequency-dependent damping and early taps."""
    n = ns(rt60 * 1.05 + predelay, sr)
    t = tvec(n, sr)
    chs = 2 if stereo else 1
    out = np.zeros((chs, n))
    d = ns(predelay, sr)
    env = 10.0 ** (-3.0 * np.maximum(t - predelay, 0) / rt60)
    env[:d] = 0.0
    wb = np.exp(-np.maximum(t - predelay, 0) / (rt60 / 4.0))
    for c in range(chs):
        w = r.noise(n)
        b = lp(w, bright, 2, sr)
        k = lp(w, dark, 2, sr)
        out[c] = env * (wb * b + (1 - wb) * k)
        for _ in range(early):
            ti = d + ns(r.u(0.004, 0.045), sr)
            if ti < n:
                out[c, ti] += r.u(0.3, 0.9) * r.sign() * 6.0 * np.sqrt(np.mean(out[c] ** 2) + 1e-12)
    e = np.sqrt(np.sum(out ** 2) / chs)
    out /= e if e > 0 else 1.0
    return out if stereo else out[0]


def oneshot_reverb(x, ir, wet_db=-12.0):
    """Convolve a mono one-shot with a mono IR and mix wet under dry (length grows by the tail)."""
    wet = signal.fftconvolve(x, ir)
    y = np.zeros_like(wet)
    y[: len(x)] += x
    rx = np.sqrt(np.mean(x ** 2)) + 1e-12
    rw = np.sqrt(np.mean(wet[: len(x)] ** 2)) + 1e-12
    y += wet * (rx / rw) * db(wet_db)
    return y


def pan_stereo(x, pan):
    """Constant-power pan of a mono signal: -1 left .. +1 right -> (2, n)."""
    th = (np.clip(pan, -1, 1) + 1.0) * np.pi / 4.0
    return np.vstack([np.cos(th) * x, np.sin(th) * x])


# --------------------------------------------------------------------------
# metrics
def _biquad_high_shelf(fc, gain_db, q, sr):
    A = 10 ** (gain_db / 40.0)
    w0 = TAU * fc / sr
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    b = [A * ((A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * alpha),
         -2 * A * ((A - 1) + (A + 1) * cw),
         A * ((A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * alpha)]
    a = [(A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * alpha,
         2 * ((A - 1) - (A + 1) * cw),
         (A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * alpha]
    return np.array(b) / a[0], np.array(a) / a[0]


def _biquad_high_pass(fc, q, sr):
    w0 = TAU * fc / sr
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
    a = [1 + alpha, -2 * cw, 1 - alpha]
    return np.array(b) / a[0], np.array(a) / a[0]


def k_weight(x, sr=SR):
    """ITU-R BS.1770 K-weighting (high shelf +4 dB @1.5 kHz, high-pass @38 Hz)."""
    b1, a1 = _biquad_high_shelf(1500.0, 4.0, 1 / np.sqrt(2), sr)
    b2, a2 = _biquad_high_pass(38.0, 0.5, sr)
    return signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=-1), axis=-1)


def _as_ch(x):
    x = np.asarray(x, dtype=float)
    return x[None, :] if x.ndim == 1 else x


def loudness_short_max(x, win=0.2, hop=0.01, sr=SR):
    """Loudest ``win``-second window, in LUFS-ish (one-shots: ear integrates ~200 ms)."""
    y = _as_ch(x)
    p = np.sum(k_weight(y, sr) ** 2, axis=0)
    w = ns(win, sr)
    if len(p) < w:
        p = np.concatenate([p, np.zeros(w - len(p))])
    c = np.concatenate([[0.0], np.cumsum(p)])
    h = max(1, ns(hop, sr))
    starts = np.arange(0, len(p) - w + 1, h)
    m = (c[starts + w] - c[starts]) / w
    return float(-0.691 + 10 * np.log10(np.max(m) + 1e-20))


def loudness_integrated(x, sr=SR, circular=True):
    """BS.1770 gated integrated loudness (400 ms blocks, 75 % overlap, -70/-10 gates)."""
    y = _as_ch(x)
    if circular:                                   # loops: wrap filter state
        y = np.concatenate([y[:, -ns(0.5, sr):], y], axis=1)
        p = np.sum(k_weight(y, sr) ** 2, axis=0)[ns(0.5, sr):]
    else:
        p = np.sum(k_weight(y, sr) ** 2, axis=0)
    w, h = ns(0.4, sr), ns(0.1, sr)
    if len(p) < w:
        return float(-0.691 + 10 * np.log10(np.mean(p) + 1e-20))
    c = np.concatenate([[0.0], np.cumsum(p)])
    starts = np.arange(0, len(p) - w + 1, h)
    z = (c[starts + w] - c[starts]) / w
    lk = -0.691 + 10 * np.log10(z + 1e-20)
    z1 = z[lk > -70]
    if not len(z1):
        return -70.0
    rel = -0.691 + 10 * np.log10(np.mean(z1)) - 10
    z2 = z[(lk > -70) & (lk > rel)]
    return float(-0.691 + 10 * np.log10(np.mean(z2) + 1e-20))


def peak_db(x):
    m = float(np.max(np.abs(x))) if np.size(x) else 0.0
    return 20 * np.log10(m + 1e-20)


def true_peak_db(x, os=4):
    y = _as_ch(x)
    up = signal.resample_poly(y, os, 1, axis=-1)
    return peak_db(up)


def rms_db(x):
    return float(10 * np.log10(np.mean(np.asarray(x, dtype=float) ** 2) + 1e-20))


def dc_offset(x):
    return float(np.max(np.abs(np.mean(_as_ch(x), axis=-1))))


def loop_seam(x, local_s=0.002, sr=SR):
    """Loop-point continuity, worst channel: (|x[0]-x[-1]|, max |delta| of the neighbouring
    samples within +-local_s on both sides of the seam, median |delta| of the whole loop).
    A seamless loop has seam <= local max (the jump looks like any other sample step)."""
    y = _as_ch(x)
    k = ns(local_s, sr)
    seam = np.abs(y[:, 0] - y[:, -1])
    around = np.concatenate([y[:, -k - 1:], y[:, :k + 1]], axis=1)
    d = np.abs(np.diff(around, axis=-1))
    d = np.delete(d, k, axis=-1)                       # drop the seam step itself
    local = d.max(axis=-1)
    med = np.median(np.abs(np.diff(y, axis=-1)), axis=-1)
    i = int(np.argmax(seam / (local + 1e-12)))
    return float(seam[i]), float(local[i]), float(med[i])


def onset_ms(x, sr=SR):
    """Attack time 10 % -> 90 % of the smoothed (1 ms) envelope peak, in ms."""
    y = np.abs(_as_ch(x)).max(axis=0)
    k = ns(0.001, sr)
    e = np.convolve(y, np.ones(k) / k, mode="same")
    pk = np.max(e)
    if pk <= 0:
        return 0.0
    i10 = int(np.argmax(e >= 0.1 * pk))
    i90 = int(np.argmax(e >= 0.9 * pk))
    return 1000.0 * max(0, i90 - i10) / sr


def spectral_centroid(x, sr=SR):
    y = _as_ch(x).mean(axis=0)
    X = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    f = np.fft.rfftfreq(len(y), 1 / sr)
    return float(np.sum(f * X ** 2) / (np.sum(X ** 2) + 1e-20))


def band_energies(x, edges, sr=SR):
    """Energy (dB, normalised to total) in frequency bands given by ``edges``."""
    y = _as_ch(x).mean(axis=0)
    X = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    tot = np.sum(X) + 1e-20
    return np.array([10 * np.log10(np.sum(X[(f >= a) & (f < b)]) / tot + 1e-12)
                     for a, b in zip(edges[:-1], edges[1:])])


# --------------------------------------------------------------------------
# WAV I/O
def to_int16(x, rng: np.random.Generator | None = None):
    """float (n,) or (ch, n) in [-1, 1] -> interleaved int16 frames with TPDF dither."""
    y = _as_ch(x)
    rng = rng or np.random.default_rng(0)
    d = (rng.random(y.shape) - rng.random(y.shape))      # TPDF, +-1 LSB
    q = np.clip(np.round(y * 32767.0 + d), -32768, 32767).astype("<i2")
    return q.T.copy()                                      # (n, ch)


def write_wav(path, x, sr=SR, rng=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = to_int16(x, rng)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(frames.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(frames.tobytes())
    tmp.replace(path)
    return path


def read_wav(path):
    """-> (float32 array (ch, n) in [-1, 1], sample rate)."""
    with wave.open(str(path), "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {8 * sw}-bit")
    a = np.frombuffer(raw, dtype="<i2").reshape(-1, ch).T.astype(np.float32) / 32768.0
    return a, sr
