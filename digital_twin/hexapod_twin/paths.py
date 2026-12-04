"""Where TwinForge finds its resources and writes its data.

Works both from source (``python -m hexapod_twin``) and frozen (PyInstaller
onedir ``TwinForge.exe``).

* ``resource_dir()``: ``digital_twin/`` from source; ``sys._MEIPASS`` (the
  ``_internal`` folder) when frozen.
* ``package_dir()``: the ``hexapod_twin`` package (``<resource_dir>/hexapod_twin`` when frozen).
* ``configs_dir()``: ``<resource_dir>/configs``.
* ``user_data_dir()``: ``%LOCALAPPDATA%/TwinForge`` (both modes).
* ``cache_dir()``: ``%LOCALAPPDATA%/TwinForge/cache`` (both modes).
* ``bundled_cache_dir()``: ``<resource_dir>/world_cache`` if it exists (read-only).
* ``captures_dir()``: ``digital_twin/exports/captures`` from source;
  ``Documents/TwinForge`` when frozen.
* ``logs_dir()``: ``%LOCALAPPDATA%/TwinForge/logs``.

Environment overrides (handy for tests and packaging):
``HEXAPOD_TWIN_DATA`` replaces ``user_data_dir()``, ``HEXAPOD_TWIN_CACHE``
replaces ``cache_dir()``.

Migration: the product used to be called "Hexapod Twin" and kept its data in
``%LOCALAPPDATA%/HexapodTwin``.  The first time ``user_data_dir()`` is resolved
and ``%LOCALAPPDATA%/TwinForge`` does not hold a migration marker yet, the old
folder's settings, gamepad mapping, plugins and caches are *copied* (never
moved) into the new one.  Files that already exist in the new folder win.

Packager note: copy ``cache_dir()/worlds`` into the bundle as
``world_cache/worlds`` and the world loader uses it read-only (see
``hexapod_twin.worlds.cache``), so the first launch does not generate textures.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .branding import APP_ID, LEGACY_APP_ID

#: Folder name of the per-user data directory (kept for backwards compatibility).
APP_NAME = APP_ID
LEGACY_APP_NAME = LEGACY_APP_ID
_MIGRATION_MARKER = ".migrated_from_HexapodTwin"
_CACHE_MARKER = ".migrated_cache_from_HexapodTwin"
_migration_checked = False


def is_frozen() -> bool:
    """True when running from a PyInstaller (or similar) frozen build."""
    return bool(getattr(sys, "frozen", False))


def resource_dir() -> Path:
    """Root of read-only resources: ``digital_twin/`` from source, the bundle when frozen."""
    if is_frozen():
        mp = getattr(sys, "_MEIPASS", None)
        return Path(mp) if mp else Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def package_dir() -> Path:
    """The ``hexapod_twin`` package folder (for package data such as ``app/assets``)."""
    if is_frozen():
        p = resource_dir() / "hexapod_twin"
        if p.exists():
            return p
    return Path(__file__).resolve().parent


def asset_path(*parts: str) -> Path:
    """Path of an app asset: ``asset_path("thumbs", "lab.jpg")`` -> ``hexapod_twin/app/assets/thumbs/lab.jpg``."""
    return package_dir().joinpath("app", "assets", *parts)


def configs_dir() -> Path:
    """Robot configuration JSON files (``hexapod_default.json`` ...)."""
    return resource_dir() / "configs"


def _mkdir(p: Path) -> Path:
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


def _local_appdata() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        base = str(Path.home() / "AppData" / "Local") if os.name == "nt" else str(Path.home() / ".local" / "share")
    return Path(base)


def _copy_file_atomic(src: Path, dst: Path) -> bool:
    import shutil
    if dst.exists():
        return False
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".migrating")
        shutil.copy2(src, tmp)
        if dst.exists():
            tmp.unlink()
            return False
        os.replace(tmp, dst)
        return True
    except OSError:
        return False


def _legacy_cache_sources(old_cache: Path) -> list:
    """The cache files worth carrying over: only the newest key folder per world.

    Older key folders belong to previous generator versions and would never be
    read again, so copying them would only waste disk space.
    """
    out = []
    worlds = old_cache / "worlds"
    for top in sorted(old_cache.iterdir()) if old_cache.is_dir() else []:
        if top == worlds:
            continue
        out.extend(f for f in top.rglob("*") if f.is_file()) if top.is_dir() else out.append(top)
    if worlds.is_dir():
        for wdir in worlds.iterdir():
            if not wdir.is_dir():
                if wdir.is_file():
                    out.append(wdir)
                continue
            keys = [k for k in wdir.iterdir() if k.is_dir()]
            if keys:
                newest = max(keys, key=lambda k: k.stat().st_mtime)
                out.extend(f for f in newest.rglob("*") if f.is_file())
            out.extend(f for f in wdir.iterdir() if f.is_file())
    return out


def migrate_legacy_data(new_dir: Path, old_dir: Path, background_cache: bool = True) -> bool:
    """Copy the old ``HexapodTwin`` data folder into ``new_dir``, once.

    * Settings, gamepad mapping and user plugins are copied immediately.
    * The world/audio cache (regenerable, possibly gigabytes) is copied in a
      background daemon thread, newest cache key per world only, each file
      atomically (tmp + ``os.replace``), so a half-finished copy is harmless.
    * Logs are not copied; existing files in ``new_dir`` always win; the old
      folder is left untouched.  Every error is swallowed: a failed
      migration never stops the app from starting.

    Returns True when the settings were migrated by this call (the old folder
    existed and no marker was present yet); the cache copy resumes on later
    starts until it has completed once.  Set ``TWINFORGE_NO_MIGRATE=1`` to skip it.
    """
    if os.environ.get("TWINFORGE_NO_MIGRATE"):
        return False
    marker = new_dir / _MIGRATION_MARKER
    cache_marker = new_dir / _CACHE_MARKER
    try:
        if not old_dir.is_dir():
            return False
        settings_done = marker.exists()
        if settings_done and cache_marker.exists():
            return False
        new_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    if not settings_done:
        for src in old_dir.iterdir():
            if src.name in ("logs", "cache"):
                continue
            try:
                files = [src] if src.is_file() else [f for f in src.rglob("*") if f.is_file()]
                for f in files:
                    _copy_file_atomic(f, new_dir / f.relative_to(old_dir))
            except OSError:
                continue
        try:
            marker.write_text(f"Copied from {old_dir}{os.linesep}", encoding="utf-8")
        except OSError:
            pass

    def _copy_cache() -> None:
        # resumable: an interrupted copy (app closed early) continues on the next start
        try:
            for f in _legacy_cache_sources(old_dir / "cache"):
                if f.name.endswith((".tmp", ".migrating")):
                    continue
                _copy_file_atomic(f, new_dir / f.relative_to(old_dir))
            cache_marker.write_text(f"Cache copied from {old_dir / 'cache'}{os.linesep}", encoding="utf-8")
        except Exception:
            pass

    if background_cache:
        import threading
        threading.Thread(target=_copy_cache, name="twinforge-migrate", daemon=True).start()
    else:
        _copy_cache()
    return not settings_done


def user_data_dir() -> Path:
    """Per-user writable data: settings, logs, cache, gamepad mapping (``%LOCALAPPDATA%/TwinForge``).

    On first use, data from the old ``%LOCALAPPDATA%/HexapodTwin`` folder is
    copied over once (see :func:`migrate_legacy_data`).
    """
    global _migration_checked
    env = os.environ.get("HEXAPOD_TWIN_DATA") or os.environ.get("TWINFORGE_DATA")
    if env:
        return _mkdir(Path(env))
    new_dir = _local_appdata() / APP_NAME
    if not _migration_checked:
        _migration_checked = True
        migrate_legacy_data(new_dir, _local_appdata() / LEGACY_APP_NAME)
    return _mkdir(new_dir)


def cache_dir() -> Path:
    """Writable cache (generated world textures, heightfields, meshes)."""
    env = os.environ.get("HEXAPOD_TWIN_CACHE") or os.environ.get("TWINFORGE_CACHE")
    if env:
        return _mkdir(Path(env))
    return _mkdir(user_data_dir() / "cache")


def bundled_cache_dir() -> Path | None:
    """Read-only pre-generated cache shipped with the app (``world_cache/``), or None."""
    p = resource_dir() / "world_cache"
    return p if p.is_dir() else None


def logs_dir() -> Path:
    return _mkdir(user_data_dir() / "logs")


def documents_dir() -> Path:
    """The user's Documents folder (handles OneDrive/known-folder redirection on Windows)."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            # CSIDL_PERSONAL = 5 (My Documents), SHGFP_TYPE_CURRENT = 0
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:
                return Path(buf.value)
        except Exception:
            pass
    return Path.home() / "Documents"


def captures_dir() -> Path:
    """Screenshots and recordings: ``Documents/TwinForge`` when frozen, else ``digital_twin/exports/captures``."""
    if is_frozen():
        return _mkdir(documents_dir() / APP_NAME)
    return _mkdir(resource_dir() / "exports" / "captures")


def results_dir() -> Path:
    """``digital_twin/results`` (source runs only; read-only in a frozen build)."""
    return resource_dir() / "results"
