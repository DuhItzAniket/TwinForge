"""Where the sound bank lives, and how to (re)build it.

Lookup order for a sound key:

1. ``hexapod_twin/app/assets/sounds/<file>.wav``: shipped with the app
   (``scripts/build_sounds.py`` writes these);
2. ``cache_dir()/audio/<file>.wav``: regenerated on demand if the shipped
   file is missing (e.g. a trimmed bundle).

``cache_dir()`` comes from :mod:`hexapod_twin.paths`; if that module is not
importable we fall back to ``%LOCALAPPDATA%/TwinForge/cache``.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

from . import catalog

log = logging.getLogger("hexapod_twin.audio")

_gen_lock = threading.Lock()


def assets_dir() -> Path:
    try:
        from .. import paths
        return Path(paths.asset_path("sounds"))
    except Exception:
        return Path(__file__).resolve().parents[1] / "app" / "assets" / "sounds"


def cache_audio_dir() -> Path:
    try:
        from .. import paths
        base = Path(paths.cache_dir())
    except Exception:
        root = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        base = Path(root) / "TwinForge" / "cache"
    return base / "audio"


def search_dirs(extra=None) -> list[Path]:
    dirs = [Path(extra)] if extra else []
    return dirs + [assets_dir(), cache_audio_dir()]


def find(key: str, extra=None) -> Path | None:
    fn = catalog.file_name(key)
    for d in search_dirs(extra):
        p = d / fn
        try:
            if p.is_file() and p.stat().st_size > 44:
                return p
        except OSError:
            continue
    return None


def generate(key: str, out_dir=None) -> Path:
    """Synthesise one sound into ``out_dir`` (default: the cache) and return its path."""
    from . import dsp, recipes                      # numpy/scipy only when needed
    out = Path(out_dir) if out_dir else cache_audio_dir()
    with _gen_lock:
        p = out / catalog.file_name(key)
        if p.is_file():
            return p
        y, _info = recipes.render(key)
        dsp.write_wav(p, y, catalog.SAMPLE_RATE)
    log.info("audio: generated %s", p)
    return p


def ensure(key: str, extra=None) -> Path:
    """Path of the WAV for ``key``, generating it into the cache if it is missing."""
    p = find(key, extra)
    return p if p is not None else generate(key)


def build_all(out_dir=None, keys=None, workers: int = 0, progress=None) -> dict:
    """Render every sound into ``out_dir`` (default: the shipped assets dir) + manifest.json.

    Returns the manifest dict. ``workers`` > 1 uses a process pool.
    """
    from . import dsp, recipes
    out = Path(out_dir) if out_dir else assets_dir()
    out.mkdir(parents=True, exist_ok=True)
    keys = list(keys) if keys else catalog.all_keys()
    infos = {}
    t0 = time.time()

    def _done(key, y, info):
        dsp.write_wav(out / catalog.file_name(key), y, catalog.SAMPLE_RATE)
        info["file"] = catalog.file_name(key)
        infos[key] = info
        if progress:
            progress(key, info)

    if workers and workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        # long ambiences first so the pool stays busy
        order = sorted(keys, key=lambda k: 0 if catalog.category(k) == "amb" else 1)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {k: ex.submit(recipes.render, k) for k in order}
            for k in keys:
                y, info = futs[k].result()
                _done(k, y, info)
    else:
        for k in keys:
            y, info = recipes.render(k)
            _done(k, y, info)
    manifest = {"bank_version": catalog.BANK_VERSION, "sample_rate": catalog.SAMPLE_RATE,
                "generator": "hexapod_twin.audio.recipes (procedural, numpy/scipy)",
                "build_seconds": round(time.time() - t0, 2),
                "files": {k: infos[k] for k in keys}}
    mp = out / "manifest.json"
    old = {}
    if mp.is_file() and set(keys) != set(catalog.all_keys()):
        try:
            old = json.loads(mp.read_text(encoding="utf-8")).get("files", {})
        except Exception:
            old = {}
    if old:
        old.update(manifest["files"])
        manifest["files"] = {k: old[k] for k in catalog.all_keys() if k in old}
    mp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest
