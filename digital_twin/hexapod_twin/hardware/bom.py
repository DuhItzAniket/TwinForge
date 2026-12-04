"""Bill of materials (BOM) of a build: Markdown / CSV with mass, current and approximate cost totals.

    from hexapod_twin.hardware import build_bom
    bom = build_bom(cfg)                       # or build_bom(cfg, hardware=..., sensors=...) / build_bom(build)
    print(bom.to_markdown())
    bom.to_csv("exports/bom_mk2.csv")

Prices are approximate INR street prices (catalog.json); masses and currents are
typical module values. "As built" lines are the parts already on the real robot;
"Mk2" lines are the parts this configuration adds.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .catalog import CATALOG_LABEL
from .validate import Build, resolve_build

COLUMNS = ["section", "category", "item", "part_id", "qty", "unit_mass_g", "mass_g", "current_typ_ma",
           "unit_price_inr_approx", "price_inr_approx", "interface", "host", "notes"]

_CAT_ORDER = {"mcu": 0, "regulator": 1, "battery": 2, "servo": 3, "existing": 4, "radio": 5, "sensor": 6, "accessory": 7}


@dataclass
class BomRow:
    section: str
    category: str
    item: str
    part_id: str
    qty: int
    unit_mass_g: float
    mass_g: float
    current_typ_ma: float
    unit_price_inr: float
    price_inr: float
    interface: str
    host: str
    notes: str = ""

    def as_list(self) -> list:
        return [self.section, self.category, self.item, self.part_id, self.qty, round(self.unit_mass_g, 1),
                round(self.mass_g, 1), round(self.current_typ_ma, 1), round(self.unit_price_inr),
                round(self.price_inr), self.interface, self.host, self.notes]


@dataclass
class Bom:
    rows: List[BomRow]
    name: str = ""
    label: str = CATALOG_LABEL
    totals: dict = field(default_factory=dict)

    def section_totals(self, section: str) -> dict:
        rs = [r for r in self.rows if r.section == section]
        return dict(mass_g=sum(r.mass_g for r in rs), current_typ_ma=sum(r.current_typ_ma for r in rs),
                    price_inr=sum(r.price_inr for r in rs), lines=len(rs))

    def to_markdown(self, max_note: int = 90) -> str:
        t = self.totals
        out = [f"# Bill of materials: {self.name}", "", f"> {self.label}", "",
               "| Section | Item | Qty | Mass (g) | Current typ (mA) | Unit price (₹ approx) | Price (₹ approx) | Interface | Host |",
               "|---|---|---:|---:|---:|---:|---:|---|---|"]
        for r in self.rows:
            out.append(f"| {r.section} | {r.item.replace('|', '/')} | {r.qty} | {r.mass_g:.1f} | {r.current_typ_ma:.0f} | "
                       f"{r.unit_price_inr:,.0f} | {r.price_inr:,.0f} | {r.interface} | {r.host} |")
        for sec in ("As built", "Mk2"):
            s = self.section_totals(sec)
            if s["lines"]:
                out.append(f"| **{sec} subtotal** | | | **{s['mass_g']:.0f}** | **{s['current_typ_ma']:.0f}** | | "
                           f"**{s['price_inr']:,.0f}** | | |")
        out.append(f"| **Total** | | | **{t['mass_g']:.0f}** | **{t['current_typ_ma']:.0f}** | | **{t['price_inr']:,.0f}** | | |")
        out += ["", f"- Robot mass estimate: {t['robot_mass_kg']:.2f} kg (2.75 kg as built "
                    f"{t['added_mass_g']:+.0f} g incl. wiring allowance). Line masses exclude the printed frame and wiring.",
                "- Currents are typical values on each part's own rail; the servo-rail current comes from the twin "
                f"(~{t['rail_walk_a']:.1f} A walking).",
                "- Prices: approximate INR (Indian online retail, late 2026), clone boards unless noted. Check before buying."]
        notes = [r for r in self.rows if r.notes]
        if notes:
            out += ["", "## Notes", ""]
            for r in notes:
                n = r.notes if len(r.notes) <= max_note else r.notes[:max_note - 1].rstrip() + "…"
                out.append(f"- **{r.item}**: {n}")
        return "\n".join(out) + "\n"

    def to_csv(self, path=None) -> str:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(COLUMNS)
        for r in self.rows:
            w.writerow(r.as_list())
        t = self.totals
        w.writerow(["TOTAL", "", "", "", "", "", round(t["mass_g"], 1), round(t["current_typ_ma"], 1), "",
                    round(t["price_inr"]), "", "", self.label])
        text = buf.getvalue()
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8-sig")       # BOM-prefixed so Excel shows ₹ / ° correctly
        return text

    def save_markdown(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_markdown(), encoding="utf-8")
        return p


def build_bom(cfg=None, hardware: Optional[dict] = None, sensors: Optional[List[dict]] = None,
              build: Optional[Build] = None) -> Bom:
    """BOM of a configuration (or of an already resolved Build)."""
    if isinstance(cfg, Build):
        build, cfg = cfg, None
    b = build or resolve_build(cfg, hardware, sensors)
    from .validate import _host_name
    from .catalog import fmt_addr
    rows: List[BomRow] = []
    groups: dict = {}
    for it in b.items:
        p = it.part
        if it.qty <= 0:
            continue
        host = _host_name(b, it.host) if it.host in ("mcu", "coprocessor") else ("power" if it.host == "power" else "—")
        if p.category == "servo":
            host = "PCA9685" if not b.smart_servos else "servo bus"
        sec = "As built" if it.role == "base" else "Mk2"
        key = (sec, p.id, host)
        g = groups.get(key)
        if g is None:
            groups[key] = g = dict(part=p, qty=0, host=host, sec=sec, addrs=[], cur=0.0)
        g["qty"] += it.qty
        g["addrs"] += list(it.addrs)
        g["cur"] += 0.0 if p.category in ("servo", "regulator", "battery") else it.current_ma("typ")
    for (sec, pid, host), g in groups.items():
        p = g["part"]
        iface = p.interface_label() if p.category not in ("regulator", "battery", "mcu") else "—"
        aa = sorted(set(g["addrs"]))
        if p.i2c and aa:
            if len(aa) > 2 and aa[-1] - aa[0] == len(aa) - 1:
                iface = f"I2C {fmt_addr(aa[0])}-{fmt_addr(aa[-1])}"
            else:
                iface = "I2C " + "/".join(fmt_addr(a) for a in aa)
        rows.append(BomRow(sec, p.category, p.name, p.id, g["qty"], p.mass_g, p.mass_g * g["qty"], g["cur"],
                           p.price_inr, p.price_inr * g["qty"], iface, host, p.notes))
    rows.sort(key=lambda r: (0 if r.section == "As built" else 1, _CAT_ORDER.get(r.category, 9), r.item))
    e = b.est
    totals = dict(mass_g=sum(r.mass_g for r in rows), current_typ_ma=sum(r.current_typ_ma for r in rows),
                  price_inr=sum(r.price_inr for r in rows), robot_mass_kg=e["mass_kg"], added_mass_g=e["added_mass_g"],
                  rail_walk_a=e["rail_walk_a"])
    return Bom(rows, getattr(b.cfg, "name", ""), CATALOG_LABEL, totals)
