"""Build (and objectively analyse) the Hexapod Twin procedural sound bank.

    python scripts/build_sounds.py                      # all sounds -> hexapod_twin/app/assets/sounds/
    python scripts/build_sounds.py --only step:sand     # just some keys (prefix match)
    python scripts/build_sounds.py --analyze OUTDIR     # + metrics.json and waveform/spectrogram PNGs
    python scripts/build_sounds.py --no-build --analyze OUTDIR   # analyse the existing WAVs

Every sound is synthesised from numpy/scipy recipes in ``hexapod_twin/audio/recipes.py``
(no samples, no downloads). The script writes 16-bit PCM WAVs at 44.1 kHz,
``manifest.json`` (levels per file) and ``CREDITS.txt``.

The analysis checks what we cannot hear: peak and 4x-oversampled true peak
(< -1 dBFS), loudness per category (BS.1770 K-weighted, "LUFS-ish"), DC offset,
loop-seam continuity (sample delta at the loop point vs the typical delta),
duration, onset time, and how clearly the footstep surfaces differ spectrally.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from hexapod_twin.audio import bank, catalog, dsp  # noqa: E402

CREDITS = """Hexapod Twin - sound credits
============================

All sounds in this folder are ORIGINAL and PROCEDURALLY SYNTHESISED by
scripts/build_sounds.py (recipes in hexapod_twin/audio/recipes.py) with numpy
and scipy: filtered noise, granular impulses, modal resonators, FM chirps,
additive pads and circular-convolution reverb. No recorded samples and no
third-party sound packs are used, so there is nothing to attribute.

The mode/arm chirps imitate the piezo buzzer of the physical hexapod's own remote
(firmware/RemoteController/RemoteController.ino: beep(200, 3000) AUTO,
beep(60, 2000) MANUAL, beep(150, 3200/1500) ARM/DISARM), softened.

Licence: these generated WAVs are part of the Hexapod Twin project and may be
reused freely (treat them as CC0).

Bank version {version}, {count} files, 44.1 kHz 16-bit PCM.
Regenerate:  .venv\\Scripts\\python.exe scripts\\build_sounds.py
"""


def analyse_file(key, path):
    x, sr = dsp.read_wav(path)
    x = x.astype(np.float64)
    loop = catalog.is_loop(key)
    m = {"key": key, "file": path.name, "channels": int(x.shape[0]), "sr": int(sr),
         "duration_s": round(x.shape[1] / sr, 4),
         "peak_db": round(dsp.peak_db(x), 2), "true_peak_db": round(dsp.true_peak_db(x), 2),
         "rms_db": round(dsp.rms_db(x), 2), "dc": float(f"{dsp.dc_offset(x):.2e}"),
         "onset_ms": round(dsp.onset_ms(x, sr), 2), "centroid_hz": round(dsp.spectral_centroid(x, sr), 1),
         "target_lufs": catalog.loudness_target(key)}
    if loop:
        m["lufs"] = round(dsp.loudness_integrated(x, sr), 2)
        seam, local, med = dsp.loop_seam(x, sr=sr)
        m["seam_delta"] = float(f"{seam:.3e}")
        m["local_max_delta"] = float(f"{local:.3e}")
        m["median_delta"] = float(f"{med:.3e}")
        m["seam_ratio"] = round(seam / (local + 1e-12), 3)   # <= 1: indistinguishable from neighbours
    else:
        m["lufs"] = round(dsp.loudness_short_max(x, sr=sr), 2)
        m["head_abs"] = float(f"{float(np.max(np.abs(x[:, 0]))):.2e}")
        m["tail_abs"] = float(f"{float(np.max(np.abs(x[:, -1]))):.2e}")
    return m, x


def check(m):
    """Problems for one file (empty list = OK)."""
    p = []
    if m["true_peak_db"] > -1.0:
        p.append(f"true peak {m['true_peak_db']} dBFS > -1")
    if m["dc"] > 1e-3:
        p.append(f"DC {m['dc']}")
    if abs(m["lufs"] - m["target_lufs"]) > 1.5:
        p.append(f"loudness {m['lufs']} vs target {m['target_lufs']}")
    if "seam_ratio" in m and m["seam_ratio"] > 1.0:
        p.append(f"loop seam delta {m['seam_delta']} > neighbouring max {m['local_max_delta']}")
    if "tail_abs" in m and (m["tail_abs"] > 2e-3 or m["head_abs"] > 2e-3):
        p.append(f"edge not faded (head {m['head_abs']}, tail {m['tail_abs']})")
    if m["key"].startswith("step:") and not (0.04 <= m["duration_s"] <= 0.2):
        p.append(f"footstep duration {m['duration_s']} s outside 40-200 ms")
    if m["key"].startswith("amb:") and not (30.0 <= m["duration_s"] <= 60.0):
        p.append(f"ambience length {m['duration_s']} s outside 30-60 s")
    return p


THIRD_OCT = np.array([25 * 2 ** (i / 3) for i in range(0, 31)])   # 25 Hz .. 25.6 kHz edges


def surface_report(xs):
    """Band-energy fingerprints per surface and a distinguishability score."""
    edges = THIRD_OCT[(THIRD_OCT >= 50) & (THIRD_OCT <= 16000)]
    fp = {}
    for s in catalog.SURFACES:
        bands = [dsp.band_energies(xs[catalog.step_key(s, v)], edges) for v in range(1, catalog.STEP_VARIANTS + 1)]
        fp[s] = np.array(bands)
    means = {s: fp[s].mean(axis=0) for s in fp}
    intra = {s: float(np.mean([np.linalg.norm(b - means[s]) for b in fp[s]])) for s in fp}
    names = list(catalog.SURFACES)
    D = np.array([[np.linalg.norm(means[a] - means[b]) for b in names] for a in names])
    nearest = {}
    for i, a in enumerate(names):
        d = D[i].copy()
        d[i] = np.inf
        j = int(np.argmin(d))
        nearest[a] = (names[j], round(float(d[j]), 2), round(intra[a], 2))
    # leave-one-out nearest-centroid classification of every variant
    correct = 0
    total = 0
    for s in names:
        for v in range(len(fp[s])):
            b = fp[s][v]
            best, bd = None, np.inf
            for t in names:
                rows = fp[t] if t != s else np.delete(fp[t], v, axis=0)
                d = np.linalg.norm(b - rows.mean(axis=0))
                if d < bd:
                    best, bd = t, d
            correct += best == s
            total += 1
    return edges, means, D, nearest, correct / total


def make_plots(out, ms, xs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal as sps

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "figure.dpi": 110})

    def spec(ax, x, sr=44100, title="", fmax=16000, nper=512):
        y = x.mean(axis=0)
        nper = min(nper, max(64, len(y) // 4))
        f, t, S = sps.spectrogram(y, sr, nperseg=nper, noverlap=nper * 3 // 4, window="hann")
        Sd = 10 * np.log10(S + 1e-14)
        ax.pcolormesh(t, f / 1000, Sd, shading="auto", cmap="magma", vmin=Sd.max() - 80, vmax=Sd.max())
        ax.set_ylim(0, fmax / 1000)
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=6)

    def wave(ax, x, sr=44100, color="#2a6", label=None):
        t = np.arange(x.shape[1]) / sr * 1000
        ax.plot(t, x[0], lw=0.5, color=color, label=label)
        ax.set_ylim(-1, 1)
        ax.axhline(10 ** (-1 / 20), color="r", lw=0.4, ls=":")
        ax.axhline(-(10 ** (-1 / 20)), color="r", lw=0.4, ls=":")
        ax.tick_params(labelsize=6)

    # footsteps: waveform of all variants + spectrogram of variant 1, per surface
    for cat, nv in (("step", catalog.STEP_VARIANTS), ("bump", catalog.BUMP_VARIANTS)):
        fig, axes = plt.subplots(6, 5, figsize=(16, 13))
        for i, s in enumerate(catalog.SURFACES):
            r, c = divmod(i, 5)
            axw, axs = axes[2 * r][c], axes[2 * r + 1][c]
            for v in range(1, nv + 1):
                x = xs[f"{cat}:{s}:{v}"]
                wave(axw, x, color=plt.cm.viridis(v / (nv + 1)))
            axw.set_title(f"{cat} {s}: {nv} variants (ms)", fontsize=8)
            spec(axs, xs[f"{cat}:{s}:1"], title=f"{s} v1 spectrogram (kHz)", nper=256)
        fig.tight_layout()
        fig.savefig(out / f"{cat}s_overview.png")
        plt.close(fig)

    # UI + events
    for cat, names in (("ui", catalog.UI_SOUNDS), ("event", catalog.EVENTS)):
        fig, axes = plt.subplots(4, 6, figsize=(16, 9))
        for i, nm in enumerate(names):
            r, c = divmod(i, 6)
            x = xs[f"{cat}:{nm}"]
            spec(axes[2 * r][c], x, title=f"{cat} {nm}", fmax=8000 if cat == "event" else 12000, nper=1024)
            wave(axes[2 * r + 1][c], x)
        for j in range(len(names), 12):
            r, c = divmod(j, 6)
            axes[2 * r][c].axis("off")
            axes[2 * r + 1][c].axis("off")
        fig.tight_layout()
        fig.savefig(out / f"{cat}_overview.png")
        plt.close(fig)

    # loops: spectrogram + level over time + seam zoom
    loops = [f"amb:{a}" for a in catalog.AMBIENTS] + [f"servo:{s}" for s in catalog.SERVO_LAYERS]
    fig, axes = plt.subplots(len(loops), 3, figsize=(16, 2.0 * len(loops)),
                             gridspec_kw={"width_ratios": [4, 2, 1.2]})
    for i, k in enumerate(loops):
        x = xs[k]
        spec(axes[i][0], x, title=k, fmax=14000, nper=2048)
        p = np.sum(dsp.k_weight(x) ** 2, axis=0)
        w = dsp.ns(0.4)
        c = np.concatenate([[0.0], np.cumsum(p)])
        mov = (c[w:] - c[:-w]) / w                     # moving mean via cumsum (O(n))
        lv = -0.691 + 10 * np.log10(mov[::441] + 1e-12)
        axes[i][1].plot(np.arange(len(lv)) / 100, lv, lw=0.6)
        axes[i][1].set_ylim(-60, -10)
        axes[i][1].set_title(f"{k} momentary loudness (LUFS)", fontsize=8)
        z = dsp.ns(0.004)
        seg = np.concatenate([x[:, -z:], x[:, :z]], axis=1)
        tt = (np.arange(seg.shape[1]) - z) / 44.1
        axes[i][2].plot(tt, seg[0], lw=0.7)
        if seg.shape[0] > 1:
            axes[i][2].plot(tt, seg[1], lw=0.7)
        axes[i][2].axvline(0, color="r", lw=0.5)
        axes[i][2].set_title("loop seam (end|start), ms", fontsize=8)
        for a in axes[i]:
            a.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(out / "loops_overview.png")
    plt.close(fig)

    # surface fingerprints
    edges, means, D, nearest, acc = surface_report(xs)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [3, 2.2, 2]})
    M = np.array([means[s] for s in catalog.SURFACES])
    centres = np.sqrt(edges[:-1] * edges[1:])
    im = axes[0].imshow(M, aspect="auto", cmap="viridis", vmin=-40, vmax=-3)
    axes[0].set_yticks(range(len(catalog.SURFACES)), catalog.SURFACES)
    ticks = list(range(0, len(centres), 3))
    axes[0].set_xticks(ticks, [f"{centres[t]/1000:.2g}k" if centres[t] >= 1000 else f"{centres[t]:.0f}" for t in ticks])
    axes[0].set_title("footstep 1/3-octave energy (dB re total, mean of variants)")
    fig.colorbar(im, ax=axes[0])
    im2 = axes[1].imshow(D, cmap="magma_r")
    axes[1].set_xticks(range(len(catalog.SURFACES)), catalog.SURFACES, rotation=90)
    axes[1].set_yticks(range(len(catalog.SURFACES)), catalog.SURFACES)
    axes[1].set_title(f"distance between surface fingerprints (dB)\nleave-one-out ID accuracy {acc*100:.0f}%")
    fig.colorbar(im2, ax=axes[1])
    for s in catalog.SURFACES:
        cs = [ms[catalog.step_key(s, v)]["centroid_hz"] for v in range(1, catalog.STEP_VARIANTS + 1)]
        ds = [ms[catalog.step_key(s, v)]["duration_s"] * 1000 for v in range(1, catalog.STEP_VARIANTS + 1)]
        axes[2].scatter(ds, cs, s=12, label=s)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("duration (ms)")
    axes[2].set_ylabel("spectral centroid (Hz)")
    axes[2].legend(fontsize=6, ncol=2)
    axes[2].set_title("footsteps: duration vs brightness")
    fig.tight_layout()
    fig.savefig(out / "surfaces_compare.png")
    plt.close(fig)
    return nearest, acc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="output folder (default: hexapod_twin/app/assets/sounds)")
    ap.add_argument("--only", nargs="*", default=None, help="key prefixes to build, e.g. step:sand amb:")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--analyze", default=None, help="folder for metrics.json and PNG plots")
    ap.add_argument("--no-build", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out) if a.out else bank.assets_dir()
    keys = catalog.all_keys()
    if a.only:
        keys = [k for k in keys if any(k.startswith(p) for p in a.only)]
    if not a.no_build:
        t0 = time.time()
        n = [0]

        def prog(k, info):
            n[0] += 1
            if catalog.is_loop(k) or n[0] % 20 == 0:
                print(f"  [{n[0]:3d}/{len(keys)}] {k:22s} {info['duration_s']:7.3f} s  "
                      f"{info['lufs']:6.1f} LUFS  peak {info['peak_db']:6.1f} dBFS", flush=True)

        bank.build_all(out, keys, workers=a.workers, progress=prog)
        (out / "CREDITS.txt").write_text(CREDITS.format(version=catalog.BANK_VERSION,
                                                        count=len(catalog.all_keys())), encoding="utf-8")
        size = sum(p.stat().st_size for p in out.glob("*.wav")) / 1e6
        print(f"built {len(keys)} sounds into {out} in {time.time() - t0:.1f} s ({size:.1f} MB of WAV)")

    if a.analyze:
        ad = Path(a.analyze)
        ms, xs, problems = {}, {}, {}
        for k in catalog.all_keys():
            p = out / catalog.file_name(k)
            if not p.is_file():
                problems[k] = ["missing"]
                continue
            m, x = analyse_file(k, p)
            ms[k], xs[k] = m, x
            pr = check(m)
            if pr:
                problems[k] = pr
        nearest, acc = make_plots(ad, ms, xs) if len(xs) == len(catalog.all_keys()) else ({}, None)
        cats = {}
        for k, m in ms.items():
            c = catalog.category(k)
            cats.setdefault(c, []).append(m)
        summary = {c: {"count": len(v), "lufs_min": min(m["lufs"] for m in v), "lufs_max": max(m["lufs"] for m in v),
                       "true_peak_max_db": max(m["true_peak_db"] for m in v),
                       "dur_min_s": min(m["duration_s"] for m in v), "dur_max_s": max(m["duration_s"] for m in v)}
                   for c, v in cats.items()}
        loops = {k: {"seam_delta": m["seam_delta"], "local_max": m["local_max_delta"], "ratio": m["seam_ratio"]}
                 for k, m in ms.items() if "seam_ratio" in m}
        rep = {"summary": summary, "problems": problems, "loops": loops,
               "surface_nearest": nearest, "surface_id_accuracy": acc, "files": ms}
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "metrics.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps({"summary": summary, "problems": problems, "loops": loops,
                          "surface_nearest": nearest, "surface_id_accuracy": acc}, indent=1))
        print(f"plots + metrics in {ad}")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
