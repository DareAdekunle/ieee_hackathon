"""Shared types, paths, catalogue access and exact-arithmetic helpers.

Every tool returns a ToolResult: a value, its unit, the evidence that supports it and any notes
(assumptions, caveats, conventions applied). Evidence lines follow the submission format
``SOURCE_ID | locator | supported claim``.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd


# --------------------------------------------------------------------------- results
@dataclass
class Evidence:
    source_id: str
    locator: str
    claim: str = ""

    def line(self) -> str:
        return f"{self.source_id} | {self.locator} | {self.claim}".rstrip(" |")


@dataclass
class ToolResult:
    value: Any
    unit: str | None = None
    evidence: list[Evidence] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    data: Any = None  # optional DataFrame / dict with the detail behind the value

    def evidence_lines(self) -> list[str]:
        return [e.line() for e in self.evidence]

    def __repr__(self) -> str:
        v = self.value if not isinstance(self.value, float) else round(self.value, 6)
        s = f"ToolResult(value={v!r}" + (f", unit={self.unit!r}" if self.unit else "")
        if self.evidence:
            s += f", evidence=[{'; '.join(self.evidence_lines()[:3])}{' …' if len(self.evidence) > 3 else ''}]"
        if self.notes:
            s += f", notes={self.notes}"
        return s + ")"


def combine(value, unit=None, parts=(), notes=(), data=None) -> ToolResult:
    """Build a result whose evidence is the union of several results' evidence."""
    ev, nt = [], list(notes)
    for p in parts:
        for e in p.evidence:
            if e not in ev:
                ev.append(e)
        nt += [n for n in p.notes if n not in nt]
    return ToolResult(value, unit, ev, nt, data)


# --------------------------------------------------------------------------- paths
def project_root() -> Path:
    env = os.getenv("CITYTOOLS_PROJECT")
    if env:
        return Path(env)
    here = Path.cwd()
    for p in [here, *here.parents]:
        if (p / "data" / "catalog" / "sources.parquet").exists():
            return p
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "data" / "catalog" / "sources.parquet").exists():
            return p
    raise FileNotFoundError("Project root not found: run notebook 01 first or set CITYTOOLS_PROJECT.")


def data_dir() -> Path:
    return project_root() / "data"


def processed(*parts) -> Path:
    return data_dir().joinpath("processed", *parts)


def catalog_dir() -> Path:
    return data_dir() / "catalog"


# --------------------------------------------------------------------------- catalogue
@lru_cache(maxsize=None)
def sources() -> pd.DataFrame:
    return pd.read_parquet(catalog_dir() / "sources.parquet").set_index("Source_ID", drop=False)


@lru_cache(maxsize=None)
def packs() -> pd.DataFrame:
    return pd.read_parquet(catalog_dir() / "packs.parquet").set_index("pack_id", drop=False)


@lru_cache(maxsize=None)
def questions() -> pd.DataFrame:
    return pd.read_parquet(catalog_dir() / "questions.parquet").set_index("ID", drop=False)


def src_file(source_id: str) -> str:
    """Original publisher filename, used in human-readable locators."""
    return sources().loc[source_id, "Original_File"]


def src_path(source_id: str) -> Path:
    """Absolute path of the raw source (data/raw/sources/...)."""
    return data_dir() / "raw" / sources().loc[source_id, "File"]


def pack_sources(pack_id: str, role: str | None = None) -> pd.DataFrame:
    ids = list(packs().loc[pack_id, "source_ids"])
    df = sources().loc[ids]
    return df[df.role == role] if role else df


def find_source(pack_or_ids, filename_pattern: str) -> str:
    """Source_ID whose original filename matches a regex, inside a pack (or list of IDs)."""
    ids = list(packs().loc[pack_or_ids, "source_ids"]) if isinstance(pack_or_ids, str) else list(pack_or_ids)
    hits = [i for i in ids if re.search(filename_pattern, src_file(i), re.I)]
    if len(hits) != 1:
        raise LookupError(f"{len(hits)} sources match {filename_pattern!r}: {[src_file(h) for h in hits]}")
    return hits[0]


# --------------------------------------------------------------------------- numbers
MARKERS = {"[z]": "not applicable", "[x]": "not available", "[c]": "confidential", "[u]": "low reliability",
           "[r]": "revised", "[p]": "provisional", "[low]": "rounds to zero", "..": "not available", "-": "nil or n/a"}


def parse_number(text) -> tuple[float | None, str | None]:
    """'2,198' -> (2198.0, None); '[z]' -> (None, '[z]'); '12.5%' -> (12.5, None); '1 234,5' -> (1234.5, None).

    Returns (number, marker). A marker like [r] after a number is returned alongside it.
    """
    if text is None:
        return None, None
    if isinstance(text, (int, float)):
        return float(text), None
    s = str(text).strip()
    markers = re.findall(r"\[[a-z]+\]|\[note \d+\]", s, re.I)
    core = re.sub(r"\[[^\]]*\]", "", s).replace(" ", " ").strip().rstrip("%").strip()
    marker = " ".join(markers) or (s if s in MARKERS else None)
    if not core:
        return None, marker
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", core):        # 3,672 / 1,234.5  (thousands commas) — checked first
        core = core.replace(",", "")
    elif re.fullmatch(r"-?\d{1,3}( \d{3})+(,\d+)?", core):       # 1 234,5 (space thousands, decimal comma)
        core = core.replace(" ", "").replace(",", ".")
    elif re.fullmatch(r"-?\d+,\d{1,2}|-?\d+,\d{4,}", core):      # 12,5 / 0,1234 (decimal comma, not 3 digits)
        core = core.replace(",", ".")
    else:
        core = core.replace(",", "")
    try:
        return float(core), marker
    except ValueError:
        return None, marker or s


def round_half_up(x: float, ndigits: int = 2) -> float:
    """Commercial rounding (2.345 -> 2.35), unlike Python's banker's rounding."""
    q = Decimal(1).scaleb(-ndigits)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))   # float() also accepts numpy scalars


def pct_change(old: float, new: float) -> float:
    return (new - old) / old * 100.0


def share(part: float, whole: float) -> float:
    return part / whole * 100.0


def pp_diff(pct_a: float, pct_b: float) -> float:
    """Percentage-point difference a - b."""
    return pct_a - pct_b


# --------------------------------------------------------------------------- dates
def to_date(x) -> date:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    s = str(x).strip()
    for fmt in ("%Y-%m-%d", "%Y%m%d", "%d/%m/%Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return pd.Timestamp(s).date()          # ISO timestamps and other unambiguous forms


def days_between(start, end, include_start: bool = False, include_end: bool = True) -> int:
    """Calendar days from start to end. Default = 'excluding the starting day' (end - start)."""
    n = (to_date(end) - to_date(start)).days
    return n + (1 if include_start else 0) - (0 if include_end else 1)


# --------------------------------------------------------------------------- units
US_SURVEY_FOOT_M = 1200 / 3937          # exact, NIST
INTERNATIONAL_FOOT_M = 0.3048           # exact
INCH_M = 0.0254
UNIT_TO_M = {"m": 1.0, "km": 1000.0, "cm": 0.01, "mm": 0.001, "ft": INTERNATIONAL_FOOT_M,
             "ftUS": US_SURVEY_FOOT_M, "in": INCH_M, "mi": 1609.344}
AREA_TO_M2 = {"m2": 1.0, "ha": 1e4, "km2": 1e6, "ft2": INTERNATIONAL_FOOT_M ** 2, "ftUS2": US_SURVEY_FOOT_M ** 2}


def convert_length(value: float, from_unit: str, to_unit: str) -> float:
    return value * UNIT_TO_M[from_unit] / UNIT_TO_M[to_unit]


def convert_area(value: float, from_unit: str, to_unit: str) -> float:
    return value * AREA_TO_M2[from_unit] / AREA_TO_M2[to_unit]
