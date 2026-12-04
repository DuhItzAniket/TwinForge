"""Disk cache for generated world assets (textures, heightfields, meshes, arrays).

Layout: ``cache_dir()/worlds/<world_id>/<key>/<artifact files>``, where ``<key>`` is a
hash of the world id, the world module's ``VERSION``, the generator versions
(``textures.VERSION``, ``terrain.VERSION``, ``props.VERSION``), the seed and any extra
parameters. When running from source the hash also includes the source text of the
world module and the shared generators, so editing a generator invalidates the cache
automatically. A frozen build cannot read source, so it falls back to the explicit
versions recorded in ``manifest.json`` (packaging bundles the cache as ``world_cache/``,
see ``paths.bundled_cache_dir``).

Usage inside ``build()``::

    c = WorldCache("meadow", version=VERSION, seed=seed, module=__name__)
    albedo = c.file("ground_albedo.png", lambda p: save_png(p, make_albedo()))
    heights = c.array("heights", make_heights)        # .npy, loaded with np.load
    meta = c.json("layout", make_layout)              # JSON-serialisable dict

Each artifact is written atomically (tmp file + os.replace), so a killed first build never
leaves a half-written file behind; the next build simply regenerates what is missing.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from .. import paths

CACHE_FORMAT = 1
_SRC_HASH: Dict[str, str] = {}
_lock = threading.RLock()   # re-entrant: makers may create other artifacts


def _module_source_hash(modname: str) -> str:
    """sha1 of a module's source file, '' when unavailable (frozen)."""
    if modname in _SRC_HASH:
        return _SRC_HASH[modname]
    h = ""
    try:
        mod = sys.modules.get(modname)
        if mod is None:
            __import__(modname)
            mod = sys.modules[modname]
        fn = getattr(mod, "__file__", None)
        if fn and fn.endswith(".py") and os.path.isfile(fn):
            with open(fn, "rb") as fh:
                h = hashlib.sha1(fh.read()).hexdigest()[:12]
    except Exception:
        h = ""
    _SRC_HASH[modname] = h
    return h


def generator_versions() -> Dict[str, str]:
    from . import props, terrain, textures
    return {"textures": textures.VERSION, "terrain": terrain.VERSION, "props": props.VERSION,
            "format": str(CACHE_FORMAT)}


class WorldCache:
    """Artifact cache for one world build (see module docstring)."""

    def __init__(self, world_id: str, version: str, seed: int = 0, module: Optional[str] = None,
                 extra: Optional[Dict[str, Any]] = None, root: Optional[Path] = None):
        self.world_id = world_id
        self.versions = dict(generator_versions(), world=str(version), seed=int(seed))
        if extra:
            self.versions["extra"] = json.dumps(extra, sort_keys=True, default=str)
        src = {}
        if not paths.is_frozen():
            for mn in ("hexapod_twin.worlds.textures", "hexapod_twin.worlds.terrain",
                       "hexapod_twin.worlds.props", "hexapod_twin.worlds.base", module or ""):
                if mn:
                    src[mn] = _module_source_hash(mn)
        key_src = json.dumps({"v": self.versions, "src": src}, sort_keys=True)
        self.key = hashlib.sha1(key_src.encode()).hexdigest()[:12]
        base = Path(root) if root is not None else paths.cache_dir()
        self.dir = base / "worlds" / world_id / self.key
        self._ro_dirs = self._find_readonly_dirs()
        self.generated: list = []          # artifact names generated in this build (empty = fully cached)
        self._manifest_written = False

    # ------------------------------------------------------------------
    def _find_readonly_dirs(self):
        """Bundled (packaged) cache dirs that can serve artifacts read-only."""
        out = []
        b = paths.bundled_cache_dir()
        if b is None:
            return out
        wdir = b / "worlds" / self.world_id
        exact = wdir / self.key
        if exact.is_dir():
            out.append(exact)
        elif wdir.is_dir():
            for d in sorted(wdir.iterdir()):
                try:
                    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                except Exception:
                    continue
                if man.get("versions") == self.versions:
                    out.append(d)
        return out

    def _lookup(self, name: str) -> Optional[Path]:
        p = self.dir / name
        if p.is_file():
            return p
        for d in self._ro_dirs:
            q = d / name
            if q.is_file():
                return q
        return None

    def path(self, name: str) -> Path:
        """Where an artifact lives (existing location, else the writable cache path)."""
        return self._lookup(name) or (self.dir / name)

    def _write_manifest(self):
        if self._manifest_written:
            return
        self._manifest_written = True
        try:
            (self.dir / "manifest.json").write_text(
                json.dumps({"world": self.world_id, "key": self.key, "versions": self.versions}, indent=1),
                encoding="utf-8")
        except OSError:
            pass

    # ------------------------------------------------------------------
    def file(self, name: str, maker: Callable[[Path], Any]) -> Path:
        """Return the path of artifact ``name``; call ``maker(tmp_path)`` to create it if missing.
        ``maker`` must write exactly the file it is given. Thread-safe (see :meth:`parallel`)."""
        p = self._lookup(name)
        if p is not None:
            return p
        with _lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._write_manifest()
        final = self.dir / name
        tmp = self.dir / f"{final.stem}.tmp{os.getpid()}_{threading.get_ident()}{final.suffix}"
        maker(tmp)
        os.replace(tmp, final)
        with _lock:
            self.generated.append(name)
        return final

    @staticmethod
    def parallel(*fns: Callable[[], Any], workers: int = 6) -> list:
        """Run independent generators concurrently (numpy/scipy FFTs release the GIL, so texture
        and sky generation overlap well). Returns their results in order."""
        if len(fns) <= 1:
            return [f_() for f_ in fns]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(fns))) as ex:
            futs = [ex.submit(f_) for f_ in fns]
            return [f_.result() for f_ in futs]

    def array(self, name: str, maker: Callable[[], np.ndarray]) -> np.ndarray:
        def _mk(p):
            with open(p, "wb") as fh:
                np.save(fh, np.asarray(maker()))
        return np.load(self.file(name + ".npy", _mk), allow_pickle=False)

    def json(self, name: str, maker: Callable[[], Any]) -> Any:
        def _mk(p):
            p.write_text(json.dumps(maker(), separators=(",", ":")), encoding="utf-8")
        return json.loads(self.file(name + ".json", _mk).read_text(encoding="utf-8"))

    @property
    def was_cached(self) -> bool:
        """True if nothing had to be generated so far in this build."""
        return not self.generated


def clear_world_cache(world_id: Optional[str] = None) -> None:
    """Delete generated caches (all worlds, or one). Never touches the bundled cache."""
    import shutil
    base = paths.cache_dir() / "worlds"
    target = base / world_id if world_id else base
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
