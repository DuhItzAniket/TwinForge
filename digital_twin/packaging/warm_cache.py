"""Pre-generate every registered world's cache into a staging folder for the bundle.

    python packaging/warm_cache.py [--stage build/world_cache_stage] [--fresh]

* Points ``HEXAPOD_TWIN_CACHE`` at the staging folder, then builds and compiles every
  world returned by ``hexapod_twin.worlds.list_worlds()`` (never a hard-coded list).
* Records which cache key folders the current sources use and deletes stale ones, so
  the bundle holds exactly one key per world. The frozen app matches bundled folders by
  the versions in their ``manifest.json`` (``hexapod_twin.worlds.cache``), so a stale
  duplicate would be ambiguous.
* Reports first/cached build times and folder sizes; exits 1 if a world fails or has no
  manifest.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=str(ROOT / "build" / "world_cache_stage"))
    ap.add_argument("--fresh", action="store_true", help="delete the staging folder first")
    a = ap.parse_args(argv)
    stage = Path(a.stage).resolve()
    if a.fresh and stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    os.environ["HEXAPOD_TWIN_CACHE"] = str(stage)
    sys.path.insert(0, str(ROOT))

    from hexapod_twin._compat import ensure_py311_compat
    ensure_py311_compat()
    import mujoco
    from hexapod_twin import worlds
    from hexapod_twin.config import RobotConfig
    from hexapod_twin.model_builder import build_mjcf
    from hexapod_twin.worlds import cache as wc

    used = set()
    orig_init = wc.WorldCache.__init__

    def rec_init(self, *args, **kw):
        orig_init(self, *args, **kw)
        used.add(self.dir)

    wc.WorldCache.__init__ = rec_init
    # CoastCache changes self.dir after super().__init__; record at file() time too
    orig_file = wc.WorldCache.file

    def rec_file(self, name, maker):
        used.add(self.dir)
        return orig_file(self, name, maker)

    wc.WorldCache.file = rec_file

    cfg = RobotConfig.load()
    report = {}
    ok = True
    if worlds.errors():
        print("world modules failed to load:", json.dumps(worlds.errors(), indent=1))
        ok = False
    for info in worlds.list_worlds():
        wid = info.id
        r = {}
        try:
            for k in ("first", "cached"):
                t0 = time.perf_counter()
                xml = build_mjcf(cfg, wid)
                m = mujoco.MjModel.from_xml_string(xml)
                r[f"{k}_s"] = round(time.perf_counter() - t0, 2)
            r["ngeom"] = int(m.ngeom)
        except Exception as e:  # report and continue
            import traceback
            r["error"] = traceback.format_exc()
            ok = False
        report[wid] = r
        print(wid, json.dumps(r), flush=True)

    # prune stale keys
    wroot = stage / "worlds"
    keep = {Path(p).resolve() for p in used}
    removed = []
    for wdir in sorted(wroot.iterdir()) if wroot.is_dir() else []:
        for kdir in sorted(wdir.iterdir()):
            if kdir.resolve() not in keep:
                shutil.rmtree(kdir, ignore_errors=True)
                removed.append(f"{wdir.name}/{kdir.name}")
        for kdir in wdir.iterdir():
            if not (kdir / "manifest.json").is_file():
                print("ERROR: no manifest.json in", kdir)
                ok = False
            for t in kdir.glob("*.tmp*"):
                t.unlink()
    total = 0
    for wdir in sorted(wroot.iterdir()):
        sz = sum(f.stat().st_size for f in wdir.rglob("*") if f.is_file())
        total += sz
        report.setdefault(wdir.name, {})["mb"] = round(sz / 1e6, 1)
        report[wdir.name]["keys"] = [k.name for k in wdir.iterdir()]
    print("pruned stale keys:", removed)
    print(f"staged cache total: {total / 1e6:.0f} MB in {stage}")
    (stage / "warm_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
