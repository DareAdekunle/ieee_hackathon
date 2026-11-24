"""Spreadsheet tools over data/processed/cells/<SRC>.parquet (one row per non-empty cell).

Two readings of every cell are available:
- mode="stored"  -> the typed value held in the file (full precision)
- mode="display" -> the text as a reader sees it (number format applied)
The question's Context says which one to use.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd
from openpyxl.utils import column_index_from_string, get_column_letter, range_boundaries

from .core import Evidence, ToolResult, parse_number, processed, src_file


@lru_cache(maxsize=64)
def _cells(source_id: str) -> pd.DataFrame:
    return pd.read_parquet(processed("cells", f"{source_id}.parquet"))


def sheets(source_id: str) -> list[str]:
    return list(dict.fromkeys(_cells(source_id).sheet))


def _locator(source_id, sheet, ref):
    return f"{src_file(source_id)}, sheet {sheet}, cell {ref}"


def cell(source_id: str, sheet: str, ref: str, mode: str = "display") -> ToolResult:
    """One cell. Numbers are parsed (thousands separators, [z]-style markers kept in notes)."""
    df = _cells(source_id)
    hit = df[(df.sheet == sheet) & (df.cell == ref.upper())]
    ev = [Evidence(source_id, _locator(source_id, sheet, ref.upper()))]
    if hit.empty:
        return ToolResult(None, evidence=ev, notes=["cell is empty or absent"])
    r = hit.iloc[0]
    raw = r["display"] if mode == "display" else r["value"]
    num, marker = parse_number(raw)
    notes = [f"{mode} value '{raw}'"]
    if marker:
        notes.append(f"marker {marker}")
    if mode == "display" and not r.get("display_exact", True):
        notes.append("display text rendered from number format (check)")
    ev[0].claim = str(raw)
    return ToolResult(num if num is not None else raw, evidence=ev, notes=notes,
                      data={"stored": r["value"], "display": r["display"], "type": r["type"],
                            "number_format": r.get("number_format"), "formula": r.get("formula")})


def value(source_id, sheet, ref, mode="display"):
    """Shortcut: just the number (or text)."""
    return cell(source_id, sheet, ref, mode).value


def block(source_id: str, sheet: str, rng: str, mode: str = "display") -> pd.DataFrame:
    """A rectangular range (e.g. 'A20:F30') as a grid DataFrame indexed by row number, columns by letter."""
    min_col, min_row, max_col, max_row = range_boundaries(rng.upper())
    df = _cells(source_id)
    df = df[(df.sheet == sheet) & df.row.between(min_row, max_row) & df.col.between(min_col, max_col)]
    col = "display" if mode == "display" else "value"
    grid = df.pivot_table(index="row", columns="col", values=col, aggfunc="first")
    grid = grid.reindex(index=range(min_row, max_row + 1), columns=range(min_col, max_col + 1))
    grid.columns = [get_column_letter(c) for c in grid.columns]
    return grid.fillna("")


def view(source_id: str, sheet: str, rng: str | None = None, max_rows: int = 60, max_cols: int = 30,
         width: int = 28) -> str:
    """Compact text rendering of a sheet region with row numbers and column letters — for prompts."""
    df = _cells(source_id)
    df = df[df.sheet == sheet]
    if rng is None:
        rng = f"A1:{get_column_letter(min(df.col.max(), max_cols))}{min(df.row.max(), max_rows)}"
    g = block(source_id, sheet, rng)
    g = g.map(lambda s: (str(s)[:width - 1] + "…") if len(str(s)) > width else str(s))
    return f"[{src_file(source_id)} · sheet {sheet} · {rng}]\n" + g.to_string()


def find(source_id: str, pattern: str, sheet: str | None = None, regex: bool = True,
         case: bool = False) -> pd.DataFrame:
    """Cells whose display text matches a pattern (labels, years, notes)."""
    df = _cells(source_id)
    if sheet:
        df = df[df.sheet == sheet]
    m = df.display.astype(str).str.contains(pattern, regex=regex, case=case, na=False)
    return df[m][["sheet", "cell", "row", "col", "display", "value"]]


def lookup(source_id: str, sheet: str, row_label: str, col_label: str, mode: str = "display",
           label_col: str = "A", header_row: int | None = None, after_row: int = 0,
           cols: str | None = None, before_row: int | None = None) -> ToolResult:
    """Cell at the intersection of a row label (in label_col) and a column header.

    - after_row: start searching for the row label below this row (for repeated blocks, e.g. one per city).
    - header_row: row that holds column headers; if None, the nearest header above the found row is used.
    - cols: restrict header search to a column span such as "B:AA" (side-by-side tables share header rows).
    Labels match case-insensitively on the full cell text (exact) first, then as a regex.
    If several headers match on the same row, the leftmost is used and the others are listed in notes.
    """
    df = _cells(source_id)
    df = df[df.sheet == sheet]
    lc = column_index_from_string(label_col)

    def _match(series, label):
        s = series.astype(str).str.strip()
        exact = s.str.lower() == str(label).strip().lower()
        return exact if exact.any() else s.str.contains(label, case=False, regex=True, na=False)

    rows = df[(df.col == lc) & (df.row > after_row) & (df.row < (before_row or 10 ** 9))]
    rows = rows[_match(rows.display, row_label)]
    if rows.empty:
        raise LookupError(f"row label {row_label!r} not found in {sheet}!{label_col} after row {after_row}")
    r = int(rows.row.min())
    heads = df[(df.row == header_row)] if header_row else df[(df.row < r)]
    if cols:
        a, b = (column_index_from_string(x) for x in cols.upper().split(":"))
        heads = heads[heads.col.between(a, b)]
    heads = heads[_match(heads.display, col_label)]
    if heads.empty:
        raise LookupError(f"column header {col_label!r} not found")
    nearest = heads[heads.row == heads.row.max()].sort_values("col")   # nearest header row above, leftmost first
    h = nearest.iloc[0]
    ref = f"{get_column_letter(int(h.col))}{r}"
    res = cell(source_id, sheet, ref, mode)
    res.notes.append(f"row '{row_label}' = row {r}; column '{col_label}' = {get_column_letter(int(h.col))} "
                     f"(header {get_column_letter(int(h.col))}{int(h.row)})")
    if len(nearest) > 1:
        res.notes.append("AMBIGUOUS header: also " + ", ".join(nearest.cell.iloc[1:]) + " — pass cols= to choose")
    return res


def note(source_id: str, number: int, sheet: str = "Notes") -> ToolResult:
    """Text of note N from a 'Notes' sheet (number in column A, text to its right)."""
    df = _cells(source_id)
    df = df[df.sheet.str.lower() == sheet.lower()]
    hit = df[(df.col == 1) & (df.display.astype(str).str.strip() == str(number))]
    if hit.empty:
        raise LookupError(f"note {number} not found in {sheet}")
    r = int(hit.row.iloc[0])
    text = " ".join(df[(df.row == r) & (df.col > 1)].sort_values("col").display.astype(str))
    return ToolResult(text, None, [Evidence(source_id, f"{src_file(source_id)}, {sheet}, note {number} (row {r})", text[:120])])


def merged(source_id: str) -> pd.DataFrame:
    p = processed("cells", f"{source_id}__merged.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["sheet", "range"])


def notes_sheet(source_id: str, sheet: str = "Notes") -> pd.DataFrame:
    """Rows of a 'Notes' sheet as (cell, text) — notes are often cited as evidence ('Notes, note 4')."""
    df = _cells(source_id)
    df = df[df.sheet.str.lower() == sheet.lower()].sort_values(["row", "col"])
    return df.groupby("row").agg(cells=("cell", ", ".join), text=("display", " | ".join)).reset_index()
