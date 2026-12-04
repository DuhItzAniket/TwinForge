"""Write the TwinForge icon files (thin wrapper around :mod:`hexapod_twin.app.logo`).

    python packaging/make_icon.py            # logo.png, icon.png, both TwinForge.ico + icon_sheet.png

The TwinForge mark (gold-rimmed navy hexagon with the "TF" ligature) is drawn
procedurally by ``hexapod_twin.app.logo``; this script only regenerates it and a
preview sheet of every .ico size next to this file.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from hexapod_twin.app import logo
    for p in logo.build_assets(ROOT):
        print(p)
    print(logo.preview_sheet(Path(__file__).with_name("icon_sheet.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
