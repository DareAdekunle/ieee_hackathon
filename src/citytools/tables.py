"""Tabular tools: DuckDB over data/processed/tables/*.parquet (CSV, GTFS, JSON records, CityJSON attributes).

All columns are stored as text exactly as published. Cast in SQL (TRY_CAST) or pandas per question.
Row locators: `_line` = physical CSV line (header = line 1); `_record` = 0-based index in a JSON array.
"""
from __future__ import annotations

import re
from functools import lru_cache

import duckdb
import pandas as pd

from .core import Evidence, ToolResult, processed, sources, src_file

_CON: duckdb.DuckDBPyConnection | None = None


def view_name(stem: str) -> str:
    return "tbl_" + re.sub(r"[^A-Za-z0-9_]", "_", stem)


def con() -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with one view per processed table: tbl_<SRC> (archives: tbl_<SRC>__<member>)."""
    global _CON
    if _CON is None:
        _CON = duckdb.connect()
        for p in sorted(processed("tables").glob("*.parquet")):
            _CON.execute(f"CREATE VIEW {view_name(p.stem)} AS SELECT * FROM read_parquet('{p.as_posix()}')")
    return _CON


def sql(query: str) -> pd.DataFrame:
    return con().execute(query).df()


@lru_cache(maxsize=32)
def table(stem: str) -> pd.DataFrame:
    """Full table as a pandas DataFrame (all text)."""
    return pd.read_parquet(processed("tables", f"{stem}.parquet"))


def columns(stem: str) -> list[str]:
    return [c for c in table(stem).columns if not c.startswith("_")]


def card(stem: str, n_examples: int = 3, max_cols: int = 60) -> str:
    """Column card for prompts: name, non-blank count, distinct count, example values."""
    df = table(stem)
    src = stem.split("__")[0]
    lines = [f"[{src_file(src) if src in sources().index else stem} · {len(df)} rows]"]
    for c in [c for c in df.columns if not c.startswith("_")][:max_cols]:
        s = df[c].astype("string")
        nonblank = s[s.notna() & (s.str.strip() != "")]
        ex = ", ".join(repr(v[:40]) for v in nonblank.drop_duplicates().head(n_examples))
        lines.append(f"- {c}: {len(nonblank)} non-blank, {nonblank.nunique()} distinct; e.g. {ex}")
    return "\n".join(lines)


def _row_ev(stem, row, claim=""):
    src = stem.split("__")[0]
    member = stem.split("__", 1)[1] if "__" in stem else None
    fname = (member + " in " if member else "") + (src_file(src) if src in sources().index else stem)
    if "_line" in row:
        return Evidence(src, f"{fname}, line {int(row['_line'])}", claim)
    if "_record" in row:
        return Evidence(src, f"{fname}, record {int(row['_record'])}", claim)
    return Evidence(src, fname, claim)


def find_rows(stem: str, column: str, value, exact: bool = True, key_cols: list[str] | None = None) -> ToolResult:
    """Rows where column == value (or contains it). Evidence cites each row by line/record and key column."""
    df = table(stem)
    s = df[column].astype("string")
    hit = df[s.eq(str(value)).fillna(False)] if exact else df[s.str.contains(str(value), case=False, na=False, regex=False)]
    ev = []
    for _, r in hit.head(20).iterrows():
        e = _row_ev(stem, r, f"{column}={r[column]}")
        if key_cols:
            e.claim += "; " + ", ".join(f"{k}={r[k]}" for k in key_cols)
        ev.append(e)
    notes = [] if len(hit) <= 20 else [f"{len(hit)} rows matched; evidence lists the first 20"]
    return ToolResult(len(hit), "rows", ev, notes, data=hit)


def blanks(stem: str, column: str) -> ToolResult:
    """Count blank/NULL-like values (empty string, whitespace, 'NULL', 'null', 'None', 'NaN')."""
    s = table(stem)[column].astype("string").str.strip()
    is_blank = s.isna() | s.isin(["", "NULL", "null", "None", "NaN", "nan"])
    by = s[is_blank].fillna("<null>").replace("", "<empty>").value_counts().to_dict()
    return ToolResult(int(is_blank.sum()), "rows", [Evidence(stem.split("__")[0], f"{src_file(stem.split('__')[0])}, column {column}",
                                                          f"blank-like values: {by}")], data=by)


def compare_keys(a: pd.DataFrame | str, col_a: str, b: pd.DataFrame | str, col_b: str,
                 label_a: str = "A", label_b: str = "B") -> ToolResult:
    """Key reconciliation between two tables/layers: keys only in A, only in B, duplicates in each.

    a / b may be a table stem or an already-loaded DataFrame/GeoDataFrame.
    """
    da = table(a) if isinstance(a, str) else a
    db = table(b) if isinstance(b, str) else b
    ka, kb = da[col_a].astype(str), db[col_b].astype(str)
    sa, sb = set(ka), set(kb)
    out = {"only_" + label_a: sorted(sa - sb), "only_" + label_b: sorted(sb - sa),
           "dups_" + label_a: sorted(ka[ka.duplicated()].unique()), "dups_" + label_b: sorted(kb[kb.duplicated()].unique()),
           "n_" + label_a: len(ka), "n_" + label_b: len(kb), "distinct_" + label_a: len(sa), "distinct_" + label_b: len(sb)}
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in out.items()}
    return ToolResult(summary, None, notes=["keys compared as exact text"], data=out)


def value_counts(stem: str, column: str, top: int = 30) -> pd.DataFrame:
    s = table(stem)[column].astype("string")
    return s.value_counts().head(top).rename_axis(column).reset_index(name="n")
