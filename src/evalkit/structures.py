"""Structured views of the three Train families, built only from citytools outputs.

- dft_series(src, sheet): the regular DfT bus tables (header row starting 'Year ending', one row per year,
  one column per area) as a long table with cell addresses, displayed text and parsed displayed number.
- hsy_long(): the Helsinki-region workbook (sheet Tulokset) as a long table:
  municipality, block ('fuel' or 'sector'), row label, year, cell, stored value; plus the per-capita block.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd
from openpyxl.utils import get_column_letter

from citytools import cells
from citytools.core import find_source, parse_number, src_file

PACK_BUS = "transport__dft-bus-2026"
PACK_HSY = "buildings_energy__hsy-energy-2024"
PACK_TPO = "urban_greenery__liverpool-tpo-2026"

BUS_FILES = ["bus01.ods", "bus02_km.ods", "bus02_mi.ods", "bus03.ods", "bus04i.ods", "bus04ii.ods",
             "bus05i.ods", "bus05ii.ods", "bus06.ods", "bus08.ods"]


def bus_src(filename: str) -> str:
    return find_source(PACK_BUS, "^" + re.escape(filename) + "$")


@lru_cache(maxsize=None)
def dft_series(src: str, sheet: str) -> pd.DataFrame | None:
    """Long table for a regular DfT sheet, or None if the sheet is not in that shape."""
    c = cells._cells(src)
    d = c[c.sheet == sheet]
    hdr = d[(d.col == 1) & d.display.astype(str).str.match(r"^Year ending", na=False)]
    if hdr.empty:
        return None
    hr = int(hdr.row.min())
    heads = d[(d.row == hr) & (d.col > 1)].sort_values("col")
    if heads.display.astype(str).str.fullmatch(r"Type|Notes?", case=False).any():
        return None                                     # two-level tables are skipped
    meta = {r.row: r.display for r in d[(d.col == 1) & (d.row < hr)].itertuples()}
    measure = meta.get(hr - 1, "")
    title = meta.get(1, "")
    rows = []
    for yr in d[(d.col == 1) & (d.row > hr)].itertuples():
        m = re.match(r"^(\d{4})\b", str(yr.display))
        if not m:
            continue
        year = int(m.group(1))
        for h in heads.itertuples():
            cell = d[(d.row == yr.row) & (d.col == h.col)]
            if cell.empty:
                continue
            disp = str(cell.display.iloc[0])
            num, marker = parse_number(disp)
            rows.append({"src": src, "file": src_file(src), "sheet": sheet, "measure": measure, "title": title,
                         "year": year, "year_label": str(yr.display), "area": re.sub(r"\s*\[note \d+\]", "", str(h.display)).strip(),
                         "area_header": str(h.display), "cell": f"{get_column_letter(int(h.col))}{int(yr.row)}",
                         "display": disp, "num": num, "marker": marker})
    return pd.DataFrame(rows) if rows else None


@lru_cache(maxsize=None)
def bus_catalogue() -> pd.DataFrame:
    """All regular DfT series across the bus workbooks."""
    frames = []
    for f in BUS_FILES:
        s = bus_src(f)
        for sh in cells.sheets(s):
            if sh.lower() in {"cover_sheet", "table_of_contents", "notes"}:
                continue
            df = dft_series(s, sh)
            if df is not None:
                frames.append(df)
    return pd.concat(frames, ignore_index=True)


def unit_of(measure: str) -> tuple[str, str]:
    """('million journeys', 'millions') style unit text from the measure row, e.g. 'Passenger journeys (millions)'."""
    m = re.search(r"\(([^)]*)\)", measure)
    return (measure.split("(")[0].strip().lower(), m.group(1).strip() if m else "")


# ------------------------------------------------------------------------------------------- HSY
HSY_CITIES = ["Helsinki", "Espoo", "Vantaa", "Kauniainen"]
FUEL_ROWS = ["Kaukolämpö", "Öljylämmitys", "Sähkölämmitys", "Kulutussähkö", "Liikenne", "Teollisuus ja työkoneet", "Yhteensä"]
SECTOR_ROWS = ["Asuminen", "Palvelut", "Teollisuus", "Yhteensä"]
FI_EN = {"Kaukolämpö": "district heating", "Öljylämmitys": "oil heating", "Sähkölämmitys": "electric heating",
         "Kulutussähkö": "consumer electricity", "Liikenne": "transport", "Teollisuus ja työkoneet": "industry and machinery",
         "Asuminen": "residential", "Palvelut": "services", "Teollisuus": "industry", "Yhteensä": "total", "PKS": "metropolitan area (PKS)"}


def hsy_src() -> str:
    return find_source(PACK_HSY, r"^Paakaupunkiseudun")


@lru_cache(maxsize=None)
def hsy_long() -> pd.DataFrame:
    """Long table of the GWh blocks (columns B..AA) and per-capita blocks (AD..BE) of sheet Tulokset."""
    src = hsy_src()
    c = cells._cells(src)
    t = c[c.sheet == "Tulokset"]
    years = {int(r.col): int(r.display) for r in t[(t.row == 2) & t.display.astype(str).str.fullmatch(r"\d{4}")].itertuples()}
    labels = t[t.col == 1].sort_values("row")
    rows, area, block = [], None, None
    for r in labels.itertuples():
        lab = str(r.display).strip()
        if lab in HSY_CITIES + ["PKS"]:
            # a city label opens a block; the first block per city is fuels, the second is sectors
            block = "sector" if (area == lab and block == "fuel") else "fuel"
            area = lab
            continue
        if lab == "Energiankulutus (GWh)":
            continue
        for col, yr in years.items():
            cell = t[(t.row == r.row) & (t.col == col)]
            if cell.empty:
                continue
            rows.append({"src": src, "file": src_file(src), "area": area, "block": block, "label": lab, "label_en": FI_EN.get(lab, lab),
                         "year": yr, "per_capita": col > 28, "row": int(r.row), "cell": f"{get_column_letter(col)}{int(r.row)}",
                         "stored": float(cell.value.iloc[0]) if parse_number(cell.value.iloc[0])[0] is not None else None,
                         "display": str(cell.display.iloc[0])})
    return pd.DataFrame(rows)
