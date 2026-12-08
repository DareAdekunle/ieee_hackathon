"""Tools the model may call, as a registry with JSON arguments.

Each tool wraps citytools and returns a ToolResult. The agent shows the model a compact observation and keeps the
ToolResult's evidence lines for the final answer. Only tools relevant to the file families in the question's pack
are offered (fewer, clearer choices for a small model).

Arguments may reference earlier results: "$1" is the value of step 1, "$2.area_km2" a field of step 2's data
(dict or one-row DataFrame). That lets `calc` combine exact tool values without the model copying numbers.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from citytools import cells, core, raster, sheetrank, spatial, tables, text
from citytools.core import Evidence, ToolResult, packs, sources, src_file


@dataclass
class QState:
    pack_id: str
    results: list = field(default_factory=list)          # ToolResult per step (None if failed)
    llm: object = None
    budget: object = None
    context: str = ""                                    # the question's Context column
    question: str = ""                                   # the question text (CRS and unit cues)

    @property
    def value_mode(self) -> str | None:
        """'display' or 'stored' when the Context fixes which spreadsheet values to use (it overrides the model)."""
        c = self.context.lower()
        if re.search(r"visibly formatted|as (?:they are )?(?:visibly )?(?:formatted|displayed|shown)|displayed values", c):
            return "display"
        if re.search(r"use the stored|stored numeric|stored cell values|stored values", c):
            return "stored"
        return None

    @property
    def source_ids(self):
        return list(packs().loc[self.pack_id, "source_ids"])

    def families(self):
        return set(sources().loc[self.source_ids, "family"])


@dataclass
class Tool:
    name: str
    doc: str
    args: dict                     # name -> "type: description"
    fn: Callable
    families: set | None = None    # offered only if the pack has one of these families (None = always)


REGISTRY: dict[str, Tool] = {}


def tool(name, doc, args, families=None):
    def deco(fn):
        REGISTRY[name] = Tool(name, doc, args, fn, families)
        return fn
    return deco


class ToolError(ValueError):
    pass


def _src(st: QState, source_id: str) -> str:
    sid = str(source_id).strip()
    if sid not in st.source_ids:
        # tolerate a filename instead of an ID
        hit = [s for s in st.source_ids if src_file(s).lower() == sid.lower()]
        if len(hit) == 1:
            return hit[0]
        raise ToolError(f"{sid!r} is not a source of this pack; use an ID from the source list")
    return sid


def resolve(st: QState, v):
    """'$2' -> value of step 2; '$2.key' -> field 'key' of step 2's data."""
    if isinstance(v, str) and re.fullmatch(r"\$\d+(\.[\w%-]+)?", v.strip()):
        n, _, key = v.strip()[1:].partition(".")
        i = int(n) - 1
        if not (0 <= i < len(st.results)) or st.results[i] is None:
            lit = core.parse_number(v.strip()[1:])[0]
            known = [r.value for r in st.results if r is not None and isinstance(r.value, (int, float))]
            if lit is not None and (key.isdigit() or any(abs(float(k) - lit) < 1e-9 for k in known)):
                return lit                     # the model wrote a value with a '$' (e.g. "$1821.0"): use the number
            ok = [f"${j + 1}" for j, r in enumerate(st.results) if r is not None]
            raise ToolError(f"{v}: no result numbered {n}. Valid references: {ok}; or pass a plain number")
        r = st.results[i]
        if not key:
            return r.value
        d = r.data
        if isinstance(d, dict) and key in d:
            return d[key]
        if isinstance(d, pd.DataFrame) and key in d.columns:
            return d[key].iloc[0] if len(d) == 1 else d[key].tolist()
        raise ToolError(f"{v}: field {key!r} not in step {n}")
    if isinstance(v, list):
        return [resolve(st, x) for x in v]
    return v


def _ratio_unit(st, a, b):
    """'Passenger kilometres per Passenger journeys' for a ratio of two looked-up measures (None if unknown)."""
    ua, ub = _ref_unit(st, a), _ref_unit(st, b)
    if not ua or not ub:
        return None
    base = lambda u: re.sub(r"\s*\(.*?\)\s*", " ", str(u)).strip().lower()
    return f"{base(ua)} per {base(ub)} (both converted to units)"


def _num(st, v, name):
    v = resolve(st, v)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    n, _ = core.parse_number(v)
    if n is None:
        raise ToolError(f"{name}={v!r} is not a number")
    return n


# ============================================================================== generic
OP_ALIASES = {"divide": "ratio", "division": "ratio", "div": "ratio", "quotient": "ratio", "per": "ratio",
              "multiply": "product", "times": "product", "mul": "product",
              "subtract": "sub", "minus": "sub", "difference": "diff", "change": "diff",
              "add": "sum", "plus": "sum", "total": "sum",
              "percent_change": "pct_change", "percentage_change": "pct_change", "pct": "pct_change", "growth": "pct_change",
              "percent_of": "share", "pct_of": "share", "percentage_of": "share", "percentage": "share", "percent": "share",
              "days": "days_between", "date_diff": "days_between", "days_diff": "days_between", "elapsed_days": "days_between",
              "percentage_points": "pp_diff", "pp": "pp_diff", "convert": "convert_length"}
_SCALE = [(r"\bbillions?\b|\bbn\b", 1e9), (r"\bmillions?\b|\bmn\b", 1e6), (r"\bthousands?\b|'000|\b000s\b", 1e3)]


def _ref_unit(st, v):
    if isinstance(v, str) and re.fullmatch(r"\$\d+", v.strip()):
        i = int(v.strip()[1:]) - 1
        if 0 <= i < len(st.results) and st.results[i] is not None:
            return st.results[i].unit
    return None


def _scale(unit):
    u = str(unit or "").lower()
    for pat, f in _SCALE:
        if re.search(pat, u):
            return f
    return None


def _is_date(st, v):
    v = resolve(st, v)
    if isinstance(v, (int, float)):
        return False
    try:
        return bool(re.search(r"\d{4}-\d{2}-\d{2}|\d{1,2}[/.]\d{1,2}[/.]\d{4}", str(v))) and core.to_date(str(v)) is not None
    except Exception:
        return False


@tool("calc", "Exact arithmetic on numbers or earlier results ($n). Units in billions/millions are converted automatically. ops: diff (b-a), sub (a-b), pct_change (% change FROM a TO b: a = "
      "earlier/base value, b = later value), share (a as % of b, e.g. '2025 as a percentage of 2019': a = 2025 value, "
      "b = 2019 value), "
      "ratio (a/b), product, sum (a=list), pp_diff (a-b), round, days_between (dates a→b, excluding start day), "
      "convert_length (a, from_unit, to_unit: m km ft ftUS in mi)",
      {"op": "str", "a": "number|$n|list|date", "b": "number|$n|date (optional)", "digits": "int (default 2)",
       "from_unit": "str (convert_length)", "to_unit": "str (convert_length)"})
def calc(st, op, a=None, b=None, digits=2, from_unit=None, to_unit=None):
    op = str(op).lower().strip().replace(" ", "_").replace("-", "_")
    op = OP_ALIASES.get(op, op)
    d = int(digits) if digits is not None else 2
    if op in ("diff", "sub") and b is not None and _is_date(st, a) and _is_date(st, b):
        op = "days_between"
    if op == "days_between":
        n = core.days_between(resolve(st, a), resolve(st, b))
        notes = ["calendar days excluding the starting day"]
        if n < 0:                                            # arguments given latest-first: the elapsed time is positive
            n = -n; notes.append("dates were given latest first; reported as the elapsed (positive) number of days")
        return ToolResult(n, "days", notes=notes)
    if op == "sum":
        ra = resolve(st, a)
        items = list(ra) if isinstance(ra, list) else [a] + ([b] if b is not None else [])
        vals = [_num(st, x, "a") for x in items]
        x, unit = sum(vals), None
    elif op == "round":
        x, unit = _num(st, a, "a"), None
    elif op == "convert_length":
        x, unit = core.convert_length(_num(st, a, "a"), from_unit, to_unit), to_unit
    else:
        A, B = _num(st, a, "a"), _num(st, b, "b")
        sa, sb = _scale(_ref_unit(st, a)), _scale(_ref_unit(st, b))
        scaled = None
        if sa and sb and sa != sb:                 # e.g. billions of km ÷ millions of journeys
            A, B = A * sa, B * sb
            scaled = f"units differ: a in {_ref_unit(st, a)!r} (×{sa:g}), b in {_ref_unit(st, b)!r} (×{sb:g}) — both converted to units"
        if op == "sub":
            x, unit = A - B, None
        elif op == "diff":
            x, unit = B - A, None
        elif op == "pct_change":
            x, unit = core.pct_change(A, B), "%"
        elif op == "share":
            x, unit = core.share(A, B), "%"
        elif op == "ratio":
            x, unit = A / B, _ratio_unit(st, a, b)
        elif op == "product":
            x, unit = A * B, None
        elif op == "pp_diff":
            x, unit = A - B, "percentage points"
        else:
            raise ToolError(f"unknown op {op!r}; ops: diff, sub, pct_change, share, ratio, product, sum, pp_diff, round, "
                            "days_between, convert_length")
    formula = {"diff": "b - a", "sub": "a - b", "pct_change": "(b - a) / a × 100", "share": "a / b × 100", "ratio": "a / b",
               "product": "a × b", "pp_diff": "a - b"}.get(op)
    notes = [f"exact {x!r}, rounded HALF_UP to {d} dp"]
    if formula:
        notes.insert(0, f"{op} = {formula} with a = {A!r}, b = {B!r}")
        if scaled:
            notes.insert(0, scaled)
    return ToolResult(core.round_half_up(x, d), unit, notes=notes, data={"exact": x})


@tool("grep", "Search the pack's documents and notes for a phrase or regex; returns matching passages with locators.",
      {"pattern": "str", "source_id": "str (optional: one source)"})
def grep(st, pattern, source_id=None):
    ids = [_src(st, source_id)] if source_id else st.source_ids
    df = text.grep(ids, pattern)
    if df.empty:
        return ToolResult(0, "matches", notes=[f"no match for {pattern!r}"])
    ev = [Evidence(r.source_id, f"{r.file}, {r.locator}", r.snippet[:120]) for r in df.head(6).itertuples()]
    return ToolResult(len(df), "matches", ev, data=df.head(6)[["source_id", "locator", "snippet"]])


@tool("pdf_page", "Exact text of one PDF page (excerpt page number).", {"source_id": "str", "page": "int"}, {"document"})
def pdf_page(st, source_id, page):
    sid = _src(st, source_id)
    r = text.pdf_page(sid, int(page))
    r.data = {"text": r.value[:3500]}
    r.value = f"(page {page}: {len(r.value)} chars)"
    return r


# ============================================================================== spreadsheets
@tool("sheet_view", "Show a sheet region as a grid with row numbers and column letters (find rows/columns before lookup).",
      {"source_id": "str", "sheet": "str", "range": "str like A1:H30 (optional)"}, {"spreadsheet"})
def sheet_view(st, source_id, sheet, range=None):
    sid = _src(st, source_id)
    v = cells.view(sid, sheet, range, max_rows=40, max_cols=20)
    return ToolResult(f"(grid shown, {len(v)} chars)", None, [Evidence(sid, f"{src_file(sid)}, sheet {sheet}")], data={"text": v})


@tool("cell", "Value of one cell. mode: 'display' (as formatted) or 'stored' (full precision) — follow the Context.",
      {"source_id": "str", "sheet": "str", "ref": "str like H23", "mode": "display|stored"}, {"spreadsheet"})
def _mode(st, mode):
    m = st.value_mode
    return (m, f"mode set to '{m}' by the question's Context") if m and m != mode else (mode or "display", None)


def cell(st, source_id, sheet, ref, mode="display"):
    m, why = _mode(st, mode)
    r = cells.cell(_src(st, source_id), sheet, ref, m)
    if why: r.notes.append(why)
    return r


from citytools.sheetrank import aliases as _aliases  # noqa: E402  (shared with the sheet ranker's label hints)


def _hdr_row(d):
    counts = d[d.row <= 15].groupby("row").size()
    return int(counts.idxmax()) if len(counts) else 0


def _lookup_core(st, sid, sheet, row_label, col_label, m, label_col, cols, after_row, before_row, header_row):
    """direct → swapped → column letter → phrasing aliases. Raises LookupError."""
    kw = dict(mode=m, label_col=label_col, cols=cols, after_row=after_row, before_row=before_row, header_row=header_row)
    first = None
    for rl, cl, swapped in ((row_label, col_label, False), (col_label, row_label, True)):
        try:
            r = cells.lookup(sid, sheet, str(rl), str(cl), **kw)
            if swapped:
                r.notes.append(f"row/column labels were swapped: '{rl}' is a row label, '{cl}' a column header")
            return r
        except (LookupError, re.error) as e:
            first = first or e
    df = cells._cells(sid)
    d = df[df.sheet == sheet]
    lc = cells.column_index_from_string(label_col)
    for rl, cl in ((row_label, col_label), (col_label, row_label)):        # column given as a letter or cell ref
        mm = re.fullmatch(r"([A-Za-z]{1,3})(\d+)?(?::[A-Za-z]*\d*)?", str(cl).strip())
        if not mm:
            continue
        rows = d[(d.col == lc) & (d.row > after_row) & (d.row < (before_row or 10 ** 9))]
        rows = rows[rows.display.astype(str).str.strip().str.lower() == str(rl).strip().lower()]
        if rows.empty:
            continue
        r0 = int(rows.row.min())
        letter = mm.group(1).upper()
        col_i = cells.column_index_from_string(letter)
        hdrs = d[(d.col == col_i) & (d.row < r0)].sort_values("row")
        hdr = hdrs[hdrs.display.astype(str).str.strip() != ""].tail(1)
        res = cells.cell(sid, sheet, f"{letter}{r0}", m)
        res.notes.append(f"column given as letter {letter}: header there is "
                         f"'{hdr.display.iloc[0] if len(hdr) else '?'}' — use header text as col_label next time")
        return res
    texts = d.display.astype(str).tolist()
    for rl, cl, swapped in ((row_label, col_label, False), (col_label, row_label, True)):
        for a in [str(rl)] + _aliases(rl, texts)[:3]:
            for b in [str(cl)] + _aliases(cl, texts)[:3]:
                if a == str(rl) and b == str(cl):
                    continue
                try:
                    r = cells.lookup(sid, sheet, a, b, **kw)
                except (LookupError, re.error):
                    continue
                r.notes.append(f"label phrasing matched to the sheet's own labels: row '{a}', column '{b}'"
                               + (" (rows/columns swapped)" if swapped else ""))
                return r
    raise LookupError(str(first))


_IN_BLOCK_LOOKUP = False


@tool("lookup", "Cell at a row label × column header (e.g. row 'London' or '2025', column '2024'). block: for sheets that "
      "are stacks of blocks (one per area), the block's column-A label, e.g. block='Helsinki'. after_row skips earlier "
      "blocks; cols limits the header search (e.g. 'B:AA').",
      {"source_id": "str", "sheet": "str", "row_label": "str", "col_label": "str", "block": "str (optional)",
       "mode": "display|stored", "label_col": "str (default A)", "after_row": "int (optional)", "cols": "str (optional)"},
      {"spreadsheet"})
def lookup(st, source_id, sheet, row_label, col_label, mode="display", label_col="A", after_row=0, cols=None, block=None):
    sid = _src(st, source_id)
    m, why = _mode(st, mode)
    if cols and ":" not in str(cols):                         # 'AA' alone is not a range: search all columns
        cols = None
    if sheet not in cells.sheets(sid):
        raise ToolError(f"sheet {sheet!r} not in {src_file(sid)}; sheets: {cells.sheets(sid)}")
    B = sheetrank.blocks(sid, sheet)
    if B and not _IN_BLOCK_LOOKUP:
        globals()["_IN_BLOCK_LOOKUP"] = True
        try:
            r_ = lookup_many(st, sid, sheet, [str(row_label)], [str(col_label)], mode=mode, label_col=label_col,
                             after_row=after_row, cols=cols, block=block)
            cells_ = [pr for _, pr in r_.data["_parts"] if isinstance(pr, ToolResult)]
            if len(cells_) == 1:
                cells_[0].notes += list(r_.notes or [])
                return cells_[0]
            raise ToolError(f"{r_.value}: use lookup_many for several cells")
        finally:
            globals()["_IN_BLOCK_LOOKUP"] = False
    labels = {b["label"].lower(): b["label"] for b in B}
    if B and not block:
        for cand in (row_label, col_label):
            if str(cand).strip().lower() in labels:          # the model put the area where a row label belongs
                raise ToolError(f"'{cand}' is a block header in {sheet} (an area), not a data row. Call again with "
                                f"block='{labels[str(cand).strip().lower()]}' and row_label = one of the block's rows: "
                                f"{list(dict.fromkeys(x for b in B if b['label'].lower() == str(cand).strip().lower() for x in b['rows']))[:20]}")
    spans = [(int(after_row or 0), None, None, None)]
    if block:
        bl = [b for b in B if b["label"].strip().lower() == str(block).strip().lower()]
        if not bl:
            raise ToolError(f"block {block!r} not in {sheet}; blocks: {list(dict.fromkeys(b['label'] for b in B))}"
                            if B else f"{sheet} is not a stack of blocks: omit block")
        spans = [(b["header"], b["end"] + 1, b["header"], b) for b in bl]
    err, r = None, None
    rlow = str(row_label).strip().lower()
    spans = sorted(spans, key=lambda sp: 0 if (sp[3] is not None and rlow in [x.lower() for x in sp[3]["rows"]]) else 1)
    for a_row, b_row, h_row, blk in spans:
        try:
            r = _lookup_core(st, sid, sheet, row_label, col_label, m, label_col or "A", cols, a_row, b_row, h_row)
            if blk is not None and len(spans) > 1:
                r.notes.append(f"from block '{blk['label']}' at row {blk['header']} (the block has {len(spans)} parts; "
                               "the first containing the row label is used)")
            break
        except LookupError as e:
            err = err or e
    if r is None:
        df = cells._cells(sid)
        d = df[df.sheet == sheet]
        hr = (spans[0][2] or _hdr_row(d))
        lo, hi = (spans[0][0], spans[0][1] or 10 ** 9)
        rows = list(dict.fromkeys(d[(d.col == 1) & (d.row > max(hr, lo)) & (d.row < hi)].sort_values("row")
                                  .display.astype(str).str.strip()))[:30]
        hdr = d[d.row == hr].sort_values("col")
        msg = (f"{err}. Row labels in column A include: {rows}. Column headers (row {hr}): "
               f"{[f'{c}={str(v)[:30]}' for c, v in zip(hdr.cell, hdr.display)][:25]}")
        if B and not block:
            msg += f". This sheet is a stack of blocks {list(dict.fromkeys(b['label'] for b in B))}: pass block=<area>"
        raise ToolError(msg)
    if B and not block:                                          # warn when the label repeats across blocks
        row_i = int(re.search(r"(\d+)$", r.evidence[0].locator.split("cell ")[-1]).group(1)) if r.evidence else None
        inb = [b for b in B if row_i and b["header"] < row_i <= b["end"]]
        rep = [b for b in B if str(row_label).strip() in b["rows"] or str(col_label).strip() in b["rows"]]
        if inb and len(rep) > 1:
            r.notes.append(f"this value is from block '{inb[0]['label']}' (header row {inb[0]['header']}); the label "
                           f"appears in {len(rep)} blocks — pass block=<area> to choose")
    if r.unit is None and r.evidence:
        mcol = re.search(r"cell ([A-Z]+)\d+", r.evidence[0].locator)
        if mcol:
            r.unit = sheetrank.sheet_unit(sid, sheet, cells.column_index_from_string(mcol.group(1)))
    if why:
        r.notes.append(why)
    if isinstance(r.value, str) and re.fullmatch(r"\[[A-Za-z]{1,3}\]", r.value.strip()):
        _marker_legend(r, sid, sheet)
    return r


def _marker_legend(r, sid, sheet):
    """A [z]-style marker cell: say what the marker means (the sheet's own legend row, else the Notes sheet) and cite it."""
    mk = r.value.strip()
    df = cells._cells(sid)
    for sh in [sheet] + [x for x in cells.sheets(sid) if re.fullmatch(r"notes", x, re.I)]:
        d = df[df.sheet == sh]
        t = d[d.display.astype(str).str.contains(re.escape(mk), regex=True) & (d.display.astype(str).str.len() > len(mk) + 6)]
        if len(t):
            c = t.sort_values(["row", "col"]).iloc[0]
            txt = re.sub(r"\s+", " ", str(c.display)).strip()[:220]
            r.notes.append(f"marker {mk} is explained in {sh}!{c.cell}: \"{txt}\"")
            r.evidence = list(r.evidence) + [Evidence(sid, f"{src_file(sid)}, sheet {sh}, cell {c.cell}", txt[:80])]
            return


def _orient(st, sid, sheet, rl, cl, base, label_col="A"):
    """Repair the usual small-model mistakes in lookup_many label lists, using the sheet itself:
    column letters ('H') become the header text there ('London'); lists are assigned to rows (column-A labels,
    e.g. years) and columns (header cells, e.g. places) by where their labels actually occur; an empty row axis is
    filled from `base` and the years named in the question. Returns (rl, cl, notes)."""
    d = cells._cells(sid)
    d = d[d.sheet == sheet]
    hr = _hdr_row(d)
    lc = cells.column_index_from_string(label_col or "A")
    norm = lambda x: re.sub(r"\s+", " ", str(x)).strip().lower()
    heads = d[(d.row.between(max(hr - 2, 1), hr)) & (d.col != lc)]
    head_by_letter = {}
    for r in heads.sort_values("row").itertuples():
        head_by_letter[re.sub(r"\d+", "", r.cell).upper()] = str(r.display).strip()
    A = {norm(x) for x in d[(d.col == lc) & (d.row > hr)].display}
    H = {norm(x) for x in heads.display}
    notes = []

    def fix(lst):
        out = []
        for x in lst:
            if re.fullmatch(r"[A-Za-z]{1,2}", str(x).strip()) and norm(x) not in A and str(x).strip().upper() in head_by_letter:
                out.append(head_by_letter[str(x).strip().upper()]); notes.append(f"column letter {x} → header '{out[-1]}'")
            else:
                out.append(str(x))
        return out
    rl, cl = fix(rl), fix(cl)
    score = lambda lst, S: sum(norm(x) in S for x in lst)
    if score(rl, H) + score(cl, A) > score(rl, A) + score(cl, H):
        rl, cl = cl, rl; notes.append("row_labels and col_labels were swapped")
    if rl and score(rl, A) == 0 and score(rl, H) > 0:                 # both lists are header labels: rows are missing
        cl = cl + [x for x in rl if x not in cl]; rl = []
    if not cl and rl and score(rl, A) == 0:
        cl, rl = rl, []
    if not rl:
        years = [y for y in sorted({int(y) for y in sheetrank.YEAR.findall(st.question)}) if norm(y) in A]
        want = ([str(base)] if base is not None and norm(base) in A else []) + [str(y) for y in years]
        rl = list(dict.fromkeys(want))
        if rl:
            notes.append(f"row labels taken from base/question years: {rl}")
    return rl, cl, notes


def _orient_blocks(st, sid, sheet, rl, cl, block, base, compare):
    """Stacked-block sheets (one block per area, two block types): sort every label the model supplied into
    areas (block labels), row labels (also from English phrasing: 'residential' → 'Asuminen') and year headers
    (also as column letters), whatever list it put them in. Returns (rows, years, areas, base, notes)."""
    B = sheetrank.blocks(sid, sheet)
    d = cells._cells(sid); d = d[d.sheet == sheet]
    areas = list(dict.fromkeys(b["label"] for b in B))
    rows_all = list(dict.fromkeys(x for b in B for x in b["rows"]))
    hdr_rows = [b["header"] for b in B]
    heads = d[d.row.isin(hdr_rows) & (d.col >= 2)]
    year_by_letter = {}
    for r in heads.itertuples():
        year_by_letter.setdefault(re.sub(r"\d+", "", r.cell).upper(), str(r.display).strip())
    year_by_letter = {k: v for k, v in year_by_letter.items() if re.fullmatch(r"(?:19|20)\d{2}", v)}
    cols_range = None
    if re.search(r"per[- ](?:resident|capita|person|inhabitant)|asukasta", st.question, re.I):
        # the per-resident table sits to the right of the totals: use the last cluster of year headers
        idx = sorted(cells.column_index_from_string(k) for k in year_by_letter)
        clusters, cur = [], [idx[0]] if idx else []
        for c in idx[1:]:
            if c - cur[-1] > 1:
                clusters.append(cur); cur = [c]
            else:
                cur.append(c)
        if cur:
            clusters.append(cur)
        if len(clusters) > 1:
            last = clusters[-1]
            cols_range = f"{cells.get_column_letter(last[0])}:{cells.get_column_letter(last[-1])}"
            year_by_letter = {k: v for k, v in year_by_letter.items() if last[0] <= cells.column_index_from_string(k) <= last[-1]}
            notes_pc = [f"per-resident table: columns {cols_range}"]
        else:
            notes_pc = []
    else:
        notes_pc = []
    years_all = set(year_by_letter.values())
    notes = list(notes_pc)
    raw = [str(x) for x in (rl + cl + ([] if block is None else (block if isinstance(block, list) else [block])))]
    A, R, Y = [], [], []
    bad_labels = []
    for x in raw:
        xs = x.strip()
        if xs in years_all:
            Y.append(xs)
        elif re.fullmatch(r"[A-Za-z]{1,2}", xs) and xs.upper() in year_by_letter and sheetrank._norm_label(xs) not in {sheetrank._norm_label(a) for a in areas + rows_all}:
            Y.append(year_by_letter[xs.upper()]); notes.append(f"column {xs.upper()} is the year {Y[-1]}")
        elif (a := sheetrank.area_label(xs, areas)):
            A.append(a)
            if a != xs:
                notes.append(f"'{xs}' → area '{a}'")
        elif (r_ := sheetrank.translate_row(xs, rows_all)):
            R.append(r_)
            if r_ != xs:
                notes.append(f"'{xs}' → row '{r_}'")
        elif (mm := re.fullmatch(r"([A-Za-z]{1,2})\d+", xs)) and mm.group(1).upper() in year_by_letter:
            Y.append(year_by_letter[mm.group(1).upper()]); notes.append(f"cell reference {xs} → year {Y[-1]}")
        else:
            bad_labels.append(xs)
    if bad_labels:
        if not (A or R or Y):
            raise ToolError(f"cannot place labels {bad_labels}: areas {areas}; row labels {rows_all}; years {sorted(years_all)}")
        notes.append(f"ignored labels not in the sheet: {bad_labels}")
    b_ = None
    if base is not None:
        bs = str(base).strip()
        if bs in years_all:
            b_ = bs
        else:
            b_ = sheetrank.translate_row(bs, rows_all) or (sheetrank.area_label(bs, areas))
            if b_ is None and re.fullmatch(r"[A-Za-z]{1,2}", bs) and bs.upper() in year_by_letter:
                b_ = year_by_letter[bs.upper()]
    qy = {str(y) for y in sheetrank.YEAR.findall(st.question)}
    if b_ in years_all and b_ not in Y and b_ not in qy:           # a year nobody asked about: not a real base
        notes.append(f"base {b_} ignored (not in the question)"); b_ = None
    if not R:
        R = [x for x in sheetrank.rows_named_in(st.question, rows_all) if x != "Yhteensä"]
        if R:
            notes.append(f"rows named in the question: {R}")
    if R and "Yhteensä" not in R and re.search(r"\btotal\b|\boverall\b", st.question, re.I) and compare != "share":
        R = ["Yhteensä"] + R; notes.append("the question also asks for the total: row 'Yhteensä' added")
    if compare == "share" and (b_ is None or (b_ in years_all and b_ not in Y and not Y)) and "Yhteensä" in rows_all and R:
        b_ = "Yhteensä"; notes.append("base for the share is the total row 'Yhteensä'")
    if b_ in rows_all and b_ not in R:
        R.append(b_)
    if b_ in years_all and b_ not in Y:
        Y.append(b_)
    if not Y:
        Y = [y for y in map(str, sorted({int(y) for y in sheetrank.YEAR.findall(st.question)})) if y in years_all]
        if Y:
            notes.append(f"years taken from the question: {Y}")
    if not R and "Yhteensä" in rows_all:
        R = ["Yhteensä"]; notes.append("row defaulted to the total row 'Yhteensä'")
    if not A:
        raise ToolError(f"name the area(s): blocks are {areas}")
    return list(dict.fromkeys(R)), list(dict.fromkeys(Y)), list(dict.fromkeys(A)), b_, notes, cols_range


# ---- arithmetic the question asks for over looked-up cells (combined total, higher/lower, verdicts) -----------------------
_CLAIM_Q = re.compile(r"\bis (?:that|it|this|the (?:note|figure|claim|report|slide|statement))\b[^.?]{0,20}\b(?:correct|right|accurate|consistent|true)\b|"
                      r"\bcorrect\?|\bconsistent with\b|\bis that right\b", re.I)
_UP = r"\b(?:rise|rose|risen|increase[sd]?|grew|grow|growth|higher|up)\b"
_DOWN = r"\b(?:fall|fell|fallen|decrease[sd]?|declined?|drop(?:ped)?|lower|down)\b"


def _claimed_numbers(q: str) -> list:
    """Figures a question quotes as a claim: decimals, thousands-separated numbers, or numbers with a unit; never years or file names."""
    q = re.sub(r"\b[\w.-]+\.(?:ods|xlsx|csv|geojson|gpkg|json)\b|\bsheet \w+", " ", q)
    out = []
    for m in re.finditer(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+)\s*(%|percent|gwh|million|billion)?", q, re.I):
        raw, unit = m.group(1), m.group(2)
        v = float(raw.replace(",", ""))
        if re.fullmatch(r"(?:19|20)\d{2}", raw) and not unit:
            continue
        if "." in raw or "," in raw or unit:
            out.append((v, (unit or "").lower()))
    return out


def _cell_arith(st, got, rl, cl, compare_res, digits, blocks_=None):
    """Code-made lines for the arithmetic a question asks for over the looked-up cells: combined total, higher/lower with the gap,
    highest/lowest, 'did both rise' verdicts and 'is that figure correct' verdicts. Empty string when nothing applies."""
    q = st.question
    ql = q.lower()
    out = []
    vals = {}
    for (bk, a, b), r in got.items():
        try:
            vals[(bk, a, b)] = (_num(st, r.value, "v"), r)
        except Exception:
            pass
    if not vals:
        return "", "", {}
    req = {"nums": [], "verdict": None}                      # what an answer must contain: derived numbers and the Yes/No
    lead = []                                                # a short plain-language ANSWER line, in the order the question asks
    is_year = lambda x: bool(re.fullmatch(r"(?:19|20)\d{2}", str(x)))
    uni = lambda r: (lambda m: m.group(1) if m else (r.unit or ""))(re.search(r"\(([^)]*)\)", str(r.unit or "")))
    nd = lambda xs: 0 if all(abs(x - round(x)) < 1e-9 for x in xs) else int(digits or 2)
    f = lambda x, n: f"{core.round_half_up(x, n):,.{n}f}" if n else f"{int(round(x)):,}"
    if len(vals) == 1 and not (re.search(r"\bis (?:that|it|this)\b|\bconsistent\b|\bcorrect\b", ql)):
        (bk0, a0, b0), (v0, r0) = next(iter(vals.items()))
        u0 = uni(r0)
        lead.append(f"{(str(bk0) + ' · ') if bk0 else ''}{b0} × {a0} = {f(v0, nd([v0]))}{(' ' + u0) if u0 else ''}")
    # ---- entities: several columns in one row (or several rows in one column), none of them years ----
    ents = None
    if len(rl) == 1 and len(cl) >= 2 and not any(is_year(c) for c in cl):
        ents = [((bk, a, b), b) for (bk, a, b) in vals if a == rl[0]]
    elif len(cl) == 1 and len(rl) >= 2 and not any(is_year(r_) for r_ in rl):
        ents = [((bk, a, b), a) for (bk, a, b) in vals if b == cl[0]]
    if ents is None and blocks_ and len([b for b in blocks_ if b]) >= 2 and len({(a, b) for (_, a, b) in vals}) == 1:
        ents = [(k, str(k[0])) for k in vals]               # one cell per area/block (stacked-block sheets)
    if ents and len(ents) >= 2:
        nums = [vals[k][0] for k, _ in ents]
        names = [n for _, n in ents]
        r0 = vals[ents[0][0]][1]
        u = uni(r0)
        n_ = nd(nums)
        lead.append("; ".join(f"{nm} = {f(v, n_)}{(' ' + u) if u else ''}" for nm, v in zip(names, nums)))
        if re.search(r"\bcombined\b|\bsum of\b|\badded together\b|\baltogether\b|\bin total\b|\btogether\b|\bwhat is the total\b|\btotal of\b", ql) \
                and not re.search(r"\badd up to\b|\bshare\b|\bpercent", ql):
            out.append(f"combined total of {', '.join(names)}: {f(sum(nums), n_)}{(' ' + u) if u else ''}")
            lead.append(f"combined total of {', '.join(names)} = {f(sum(nums), n_)}{(' ' + u) if u else ''}")
            req["nums"].append(round(sum(nums), n_))
        if re.search(r"\bhigher\b|\blower\b|\bhighest\b|\blowest\b|\blarger\b|\blargest\b|\bsmaller\b|\bsmallest\b|\bmost\b|\bfewest\b|\bgreater\b|\bbigger\b|\bwhich\b", ql):
            hi, lo = max(zip(nums, names)), min(zip(nums, names))
            if hi[0] != lo[0]:
                out.append(f"highest: {hi[1]} ({f(hi[0], n_)}{(' ' + u) if u else ''}); lowest: {lo[1]} ({f(lo[0], n_)}{(' ' + u) if u else ''}); "
                           f"difference between them (highest minus lowest): {f(hi[0] - lo[0], n_)}{(' ' + u) if u else ''}")
                lead.append(f"higher/highest: {hi[1]}; lower/lowest: {lo[1]}; difference = {f(hi[0] - lo[0], n_)}{(' ' + u) if u else ''}")
                if re.search(r"by how much|difference|\bgap\b|how much (?:more|less|higher|lower)", ql):
                    req["nums"].append(round(hi[0] - lo[0], n_))
    # ---- direction verdicts and claim checks over change results ----
    chg = (compare_res or {}).get("diff") or []
    pct = (compare_res or {}).get("pct_change") or []
    if chg:
        if re.search(r"percent|%", ql):
            req["nums"] += [round(x, 2) for _, x, _ in pct]
        else:
            req["nums"] += [round(x, 2) for _, x, _ in chg]
        pmap = {w: x for w, x, _ in pct}
        lead.append("change per place: " + "; ".join(f"{w} {x:+,.2f}{(' ' + (u_ or '').split('(')[-1].rstrip(')')) if u_ else ''}"
                                                      + (f" ({pmap[w]:+.2f} %)" if w in pmap else "") for w, x, u_ in chg))
    elif pct:
        lead.append("% change: " + "; ".join(f"{w} {x:+.2f} %" for w, x, _ in pct))
    both = re.search(r"\b(?:both|all|each|every)\b", ql)
    up, down = re.search(_UP, ql), re.search(_DOWN, ql)
    if chg and both and (up or down) and len(chg) >= 2:
        want_up = bool(up) and not (down and ql.find(down.group(0)) < ql.find(up.group(0)))
        ok = [w for w, x, _ in chg if (x > 0) == want_up and x != 0]
        bad = [w for w, x, _ in chg if not ((x > 0) == want_up and x != 0)]
        out.append(f"verdict for '{'rose' if want_up else 'fell'} in {'all' if len(chg) > 2 else 'both'}': {'YES' if not bad else 'NO'} "
                   f"— {'rose' if want_up else 'fell'}: {', '.join(ok) or 'none'}; {'fell' if want_up else 'rose'}: {', '.join(bad) or 'none'}")
        req["verdict"] = "Yes" if not bad else "No"
        lead.insert(0, f"{'Yes' if not bad else 'No'} — {'rose' if want_up else 'fell'} in: {', '.join(ok) or 'none'}; {'fell' if want_up else 'rose'} in: {', '.join(bad) or 'none'}")
    if _CLAIM_Q.search(q):
        cl_nums = _claimed_numbers(q)
        if cl_nums:
            cand = []                                       # (label, value, kind)
            for lst, kind in ((pct, "%"), (chg, "")):
                for w, x, _ in lst:
                    cand.append((w, x, kind))
            if not cand and len(vals) == 1:
                (k, (v, r_)), = vals.items()
                cand.append((k[2] if k[1] and is_year(k[1]) else f"{k[2]} {k[1]}", v, ""))
            if cand:
                for cv, cu in cl_nums[:1]:
                    pool = [c for c in cand if (cu in ("%", "percent")) == (c[2] == "%")] or cand
                    hit = [c for c in pool if abs(abs(c[1]) - cv) <= max(0.01, abs(cv) * 0.0006) or abs(c[1] - cv) <= max(0.01, abs(cv) * 0.0006)]
                    claim_dir = ("up" if up and not (down and ql.find(down.group(0)) < ql.find(up.group(0))) else ("down" if down else None)) if (chg or pct) else None
                    if hit:
                        c = hit[0]
                        from_change = c[2] == "%" or c in [(w, x, "") for w, x, _ in chg]
                        dir_ok = not (claim_dir and from_change) or (claim_dir == "up") == (c[1] > 0)
                        out.append(f"claim check: the figure in the question ({cv:g}{' %' if cu in ('%', 'percent') else ''}) "
                                   + ("MATCHES the sheet" if dir_ok else "has the right size but the WRONG DIRECTION")
                                   + f" (actual {c[0]}: {f(c[1], int(digits or 2))}{' %' if c[2] == '%' else ''}); verdict: {'YES' if dir_ok else 'NO'}")
                        req["verdict"] = "Yes" if dir_ok else "No"
                        req["nums"] = [round(abs(c[1]), 2)]
                        lead.insert(0, f"{'Yes' if dir_ok else 'No'} — the question's {cv:g}{' %' if cu in ('%', 'percent') else ''} "
                                       f"{'is correct' if dir_ok else 'has the wrong direction'}; actual {c[0]}: {f(c[1], int(digits or 2))}{' %' if c[2] == '%' else ''}")
                    else:
                        c = pool[0]
                        out.append(f"claim check: the figure in the question ({cv:g}{' %' if cu in ('%', 'percent') else ''}) does NOT match the sheet; "
                                   f"the actual {c[0]} is {f(c[1], int(digits or 2))}{' %' if c[2] == '%' else ''}; verdict: NO")
                        req["verdict"] = "No"
                        req["nums"] = [round(abs(c[1]), 2)]
                        lead.insert(0, f"No — the question's {cv:g}{' %' if cu in ('%', 'percent') else ''} is not correct; "
                                       f"the actual {c[0]} is {f(c[1], int(digits or 2))}{' %' if c[2] == '%' else ''}")
    return "".join(f"; {x}" for x in out), ("; ".join(lead) if out or chg or len(vals) == 1 else ""), req


@tool("lookup_many", "Several cells at once: every row label × every column header (e.g. row_labels ['2019','2025'], "
      "col_labels ['London','rest of England']). Each value gets its own number $n. compare + base do the arithmetic "
      "per place: compare='share' base='2019' gives each place's 2025 value as % of its own 2019 value (also "
      "'pct_change', 'diff', 'ratio'). block: area label(s) for stacked-block sheets, e.g. ['Helsinki','Espoo']. Max 12 cells.",
      {"source_id": "str", "sheet": "str", "row_labels": "list of str", "col_labels": "list of str",
       "compare": "share|pct_change|diff|ratio (optional)", "base": "the label to compare against (optional)",
       "block": "str or list (optional)", "mode": "display|stored", "label_col": "str (default A)",
       "after_row": "int (optional)", "cols": "str (optional)"},
      {"spreadsheet"})
def lookup_many(st, source_id, sheet, row_labels, col_labels, mode="display", label_col="A", after_row=0, cols=None,
                block=None, compare=None, base=None, digits=2):
    rl = [str(x) for x in (row_labels if isinstance(row_labels, list) else [row_labels])]
    cl = [str(x) for x in (col_labels if isinstance(col_labels, list) else [col_labels])]
    onotes = []
    if cols and ":" not in str(cols):
        cols = None
    sid_ = _src(st, source_id)
    if sheetrank.blocks(sid_, sheet):
        rl, cl, block, base, onotes, cr = _orient_blocks(st, sid_, sheet, rl, cl, block, base, str(compare or "").lower())
        cols = cols or cr
    else:
        try:
            rl, cl, onotes = _orient(st, sid_, sheet, rl, cl, base, label_col)
        except Exception:
            pass
    if not compare:                                       # the model asked for cells only; the question asks for arithmetic
        ql = st.question.lower()
        yrs = sorted({x for x in rl + cl if re.fullmatch(r"(?:19|20)\d{2}", x)})
        if sheetrank.blocks(sid_, sheet) and rl and re.search(r"\bshare\b|proportion|percentage of|% of", ql):
            if "Yhteensä" not in rl:
                rl = rl + ["Yhteensä"]
            compare, base = "share", "Yhteensä"; onotes = list(onotes) + ["compare=share against the total row (the question asks for a share)"]
        elif (mm := re.search(r"(20\d{2}|19\d{2})[^.?]{0,40}?as a (?:percentage|share|proportion|%) of[^.?]{0,40}?((?:19|20)\d{2})", ql)) and len(yrs) == 2:
            compare, base = "share", mm.group(2); onotes = list(onotes) + [f"compare=share against {base}"]
        elif len(yrs) == 2 and re.search(r"\b(?:rise|rose|increase|increased|growth|grew|fell|decrease|decline|change|changed|difference)\b", ql):
            compare, base = "diff", yrs[0]; onotes = list(onotes) + [f"compare=diff against {yrs[0]} (the question asks for a change)"]
    pairs = [(a, b) for b in cl for a in rl][:12]
    if not pairs:
        raise ToolError("give row_labels and col_labels as lists")
    blocks_ = block if isinstance(block, list) else [block]
    parts, ok, got = [], 0, {}
    prev = globals()["_IN_BLOCK_LOOKUP"]
    globals()["_IN_BLOCK_LOOKUP"] = True                   # cells are looked up directly (labels were oriented above)
    try:
        for bk in blocks_:
            for a, b in pairs:
                tag = (f"{bk}: " if bk and len(blocks_) > 1 else "") + f"{b} × {a}"
                try:
                    r = lookup(st, source_id, sheet, a, b, mode=mode, label_col=label_col, after_row=after_row, cols=cols, block=bk)
                    parts.append((tag, r)); ok += 1; got[(bk, a, b)] = r
                except (ToolError, LookupError, KeyError, ValueError) as e:
                    parts.append((tag, f"ERROR: {str(e)[:300]}"))
    finally:
        globals()["_IN_BLOCK_LOOKUP"] = prev
    if not ok:
        raise ToolError(parts[0][1])
    value = f"{ok} of {len(parts)} cells"
    if compare:
        op = OP_ALIASES.get(str(compare).lower().strip(), str(compare).lower().strip())
        if op not in ("share", "pct_change", "diff", "ratio"):
            raise ToolError("compare must be share | pct_change | diff | ratio")
        bs = str(base).strip() if base is not None else ""
        if bs in rl:
            others, ents, key = [x for x in rl if x != bs], cl, (lambda o, e: (o, e))
        elif bs in cl:
            others, ents, key = [x for x in cl if x != bs], rl, (lambda o, e: (e, o))
        else:
            value += f"; compare={op} ignored: base {bs!r} is not one of the labels {rl + cl} (cells returned as they are)"
            return ToolResult(value, None, list({e.line(): e for _, r in parts if isinstance(r, ToolResult) for e in r.evidence}.values()),
                              notes=onotes, data={"_parts": parts})
        ops = ["diff", "pct_change"] if op in ("diff", "pct_change") else [op]       # a change question wants both
        res = {o_: [] for o_ in ops}
        for bk in blocks_:
            for e in ents:
                for o in others:
                    ka, kb = key(o, e), key(bs, e)
                    ra, rb = got.get((bk, *ka)), got.get((bk, *kb))
                    if ra is None or rb is None:
                        continue
                    A, B = _num(st, ra.value, "a"), _num(st, rb.value, "b")
                    for op_ in ops:
                        x = {"share": lambda: A / B * 100, "pct_change": lambda: (A - B) / B * 100,
                             "diff": lambda: A - B, "ratio": lambda: A / B}[op_]()
                        unit = "%" if op_ in ("share", "pct_change") else (ra.unit if op_ == "diff" else None)
                        desc = {"share": "as % of", "pct_change": "% change from", "diff": "minus", "ratio": "÷"}[op_]
                        who = (f"{bk} · " if bk and len(blocks_) > 1 else "") + e
                        rr = ToolResult(core.round_half_up(x, int(digits or 2)), unit, ra.evidence + rb.evidence,
                                        [f"{who}: {o} {desc} {bs} = {A!r} vs {B!r}; exact {x!r}"], data={"exact": x})
                        parts.append((f"{who}: {o} {desc} {bs}", rr)); res[op_].append((who, x, unit))
        compare_res = res
        for op_, lst in res.items():
            if not lst:
                continue
            def fmt(t):
                u = re.search(r"\(([^)]*)\)", t[2] or "")
                u = u.group(1) if u else (t[2] or "")
                return f"{t[0]} ({core.round_half_up(t[1], int(digits or 2))}{(' ' + u) if u else ''})"
            if op_ == "share":
                best = min(lst, key=lambda t: abs(t[1] - 100))
                value += f"; closest to its {bs} level: {fmt(best)}"
            hi, lo = max(lst, key=lambda t: t[1]), min(lst, key=lambda t: t[1])
            tag = {"share": "share", "pct_change": "% change", "diff": "change", "ratio": "ratio"}[op_]
            value += f"; highest {tag}: {fmt(hi)}; lowest {tag}: {fmt(lo)}"
            if len(lst) == 2:
                gap = abs(lst[0][1] - lst[1][1])
                value += f"; gap between the two {tag}s: {core.round_half_up(gap, int(digits or 2))}" + (" percentage points" if op_ in ("share", "pct_change") else "")
    lead_, req_ = "", {}
    try:
        txt_, lead_, req_ = _cell_arith(st, got, rl, cl, locals().get("compare_res"), digits, blocks_)
        value += txt_
    except Exception:
        pass
    if not compare and len(blocks_) >= 3 and "PKS" in [str(b) for b in blocks_]:
        for a_ in rl:
            for b_ in cl:
                vals = {bk: got[(bk, a_, b_)] for bk in blocks_ if (bk, a_, b_) in got and isinstance(got[(bk, a_, b_)].value, (int, float))}
                if "PKS" in vals and len(vals) >= 3:
                    tot = sum(v.value for k_, v in vals.items() if k_ != "PKS")
                    value += (f"; {a_} {b_}: PKS {vals['PKS'].value!r} minus the sum of the other areas ({tot!r}) = "
                              f"{core.round_half_up(vals['PKS'].value - tot, int(digits or 2))}")
    ev = [e for _, r in parts if isinstance(r, ToolResult) for e in r.evidence]
    ev = list({e.line(): e for e in ev}.values())
    return ToolResult(value, None, ev, notes=onotes, data={"_parts": parts, "lead": lead_, "lead_req": req_})


@tool("find_cells", "Cells whose text matches a pattern (labels, years, markers like [z]).",
      {"source_id": "str", "pattern": "str", "sheet": "str (optional)"}, {"spreadsheet"})
def find_cells(st, source_id, pattern, sheet=None):
    sid = _src(st, source_id)
    df = cells.find(sid, pattern, sheet=sheet).head(15)
    ev = [Evidence(sid, f"{src_file(sid)}, sheet {r.sheet}, cell {r.cell}", str(r.display)[:80]) for r in df.head(5).itertuples()]
    return ToolResult(len(df), "cells", ev, data=df[["sheet", "cell", "display"]])


@tool("note", "Text of note N on a workbook's Notes sheet.", {"source_id": "str", "number": "int"}, {"spreadsheet"})
def note(st, source_id, number):
    sid = _src(st, source_id)
    try:
        return cells.note(sid, int(number))
    except LookupError:
        nt = cells.notes_sheet(sid)
        nums = [x.split("|")[0].strip() for x in nt.text if x.split("|")[0].strip().isdigit()]
        raise ToolError(f"note {number} does not exist in {src_file(sid)}; notes available: {nums[:40]}")


# ============================================================================== tables / layers
TABULAR = {"table", "json_records", "cityjson", "gtfs"}


def _frame(st, source_id, layer=None):
    sid = _src(st, source_id)
    fam = sources().loc[sid, "family"]
    if fam == "vector":
        try:
            if layer and re.search(r"\.\w{2,7}$", str(layer)):               # a file name is not a layer name
                layer = re.sub(r"\.\w{2,7}$", "", str(layer))
            return sid, spatial.load(sid, layer)
        except LookupError as e:
            raise ToolError(f"{e}. Layers: {spatial.layers(sid)} — pass layer=")
    if fam in TABULAR:
        stems = [p.stem for p in core.processed("tables").glob(f"{sid}*.parquet")]
        if len(stems) == 1:
            return sid, tables.table(stems[0])
        if layer:
            pick = [s for s in stems if layer in s]
            if len(pick) == 1:
                return sid, tables.table(pick[0])
        raise ToolError(f"{src_file(sid)} holds {len(stems)} tables: {[s.split('__', 1)[-1] for s in stems][:20]} — pass layer=")
    ok = [f"{s} ({src_file(s)})" for s in st.source_ids if sources().loc[s, "family"] in TABULAR | {"vector"}]
    raise ToolError(f"{sid} ({src_file(sid)}) is a {fam}, not a table or map layer. Tables/layers in this pack: {ok}")


@tool("columns", "Columns of a table or map layer with counts and example values.", {"source_id": "str"},
      {"table", "gtfs", "json_records", "vector", "cityjson"})
def columns(st, source_id):
    sid = _src(st, source_id)
    fam = sources().loc[sid, "family"]
    if fam == "vector":
        txt = "\n".join(spatial.summary(sid, lay) for lay in (spatial.layers(sid) or [None]))
    elif fam in TABULAR:
        txt = "\n".join(tables.card(p.stem) for p in sorted(core.processed("tables").glob(f"{sid}*.parquet"))[:6])
    else:
        _frame(st, source_id)                                 # raises a helpful ToolError
    return ToolResult(f"({len(txt)} chars)", None, [Evidence(sid, f"{src_file(sid)}, columns")], data={"text": txt[:3000]})


@tool("find_rows", "Rows/features where column == value (exact text) or contains it (exact=false).",
      {"source_id": "str", "column": "str", "value": "str", "exact": "bool (default true)", "layer": "str (optional)"},
      {"table", "gtfs", "json_records", "vector"})
def find_rows(st, source_id, column, value, exact=True, layer=None):
    sid, df = _frame(st, source_id, layer)
    if column not in df.columns:
        raise ToolError(f"column {column!r} not in {src_file(sid)}; columns: {list(df.columns)[:30]}")
    s = df[column].astype(str)
    hit = df[s == str(value)] if str(exact).lower() != "false" else df[s.str.contains(str(value), case=False, regex=False, na=False)]
    loccol = "_line" if "_line" in hit.columns else "_fid" if "_fid" in hit.columns else None
    ev = []
    for _, r in hit.head(8).iterrows():
        loc = f"{src_file(sid)}, " + (f"line {int(r['_line'])}, " if loccol == "_line" else "") + f"{column}={r[column]}"
        ev.append(Evidence(sid, loc))
    show = hit.drop(columns=[c for c in ("geometry",) if c in hit.columns]).head(8)
    return ToolResult(len(hit), "rows", ev, data=show)


@tool("count", "Count rows, optionally where column == value, or blank values of a column (blank=true). "
      "distinct=true counts distinct values of the column.",
      {"source_id": "str", "column": "str (optional)", "value": "str (optional)", "blank": "bool", "distinct": "bool",
       "layer": "str (optional)"},
      {"table", "gtfs", "json_records", "vector"})
def count(st, source_id, column=None, value=None, blank=False, distinct=False, layer=None):
    sid, df = _frame(st, source_id, layer)
    if column and column not in df.columns:
        raise ToolError(f"column {column!r} not in {src_file(sid)}")
    if column and str(blank).lower() == "true":
        s = df[column].astype(str).str.strip()
        n = int(s.isin(["", "None", "nan", "NULL", "null", "NaN"]).sum())
        desc = f"{column} blank"
    elif column and str(distinct).lower() == "true" and value is None:
        n, desc = int(df[column].astype(str).nunique()), f"distinct {column}"
    elif column and value is not None:
        n, desc = int((df[column].astype(str) == str(value)).sum()), f"{column}={value}"
    else:
        n, desc = len(df), "all rows"
    return ToolResult(n, "rows", [Evidence(sid, f"{src_file(sid)}, {desc}", f"{n} rows")])


@tool("compare_keys", "Reconcile key columns of two tables/layers: keys only in A, only in B, duplicates in each.",
      {"a_source_id": "str", "a_column": "str", "b_source_id": "str", "b_column": "str"},
      {"table", "gtfs", "json_records", "vector"})
def compare_keys(st, a_source_id, a_column, b_source_id, b_column):
    a, da = _frame(st, a_source_id)
    b, db = _frame(st, b_source_id)
    r = tables.compare_keys(da, a_column, db, b_column, "A", "B")
    r.evidence = [Evidence(a, f"{src_file(a)}, {a_column} column"), Evidence(b, f"{src_file(b)}, {b_column}")]
    return r


@tool("sql", "Read-only DuckDB SELECT over pack tables; table names are tbl_<SOURCE_ID> (all columns are text: use TRY_CAST).",
      {"query": "str"}, {"table", "gtfs", "json_records", "cityjson"})
def sql(st, query):
    q = str(query).strip().rstrip(";")
    if not re.match(r"(?is)^\s*(select|with)\b", q) or re.search(r"(?i)\b(insert|update|delete|drop|create|attach|copy|pragma)\b", q):
        raise ToolError("only read-only SELECT queries are allowed")
    used = set(re.findall(r"tbl_(SRC_[0-9a-f]{12})", q))
    bad = used - set(st.source_ids)
    if bad:
        raise ToolError(f"tables outside this pack: {sorted(bad)}")
    df = tables.sql(q)
    ev = [Evidence(s, f"{src_file(s)}, query result", q[:100]) for s in sorted(used)]
    val = df.iloc[0, 0] if df.shape == (1, 1) else f"{len(df)} rows"
    return ToolResult(val, None, ev, data=df.head(15))


# ============================================================================== spatial
_NAMED_CRS = [(r"british national grid|\bbng\b|osgb\s*-?\s*36|ordnance survey", 27700),
              (r"\blv95\b|swiss (?:grid|coordinates)|ch1903\+", 2056), (r"lambert[- ]?93|rgf ?93", 2154),
              (r"etrs-?tm35fin|tm35fin", 3067), (r"\brd new\b|amersfoort", 28992),
              (r"etrs ?89 ?/ ?utm (?:zone )?32", 25832), (r"etrs ?89 ?/ ?utm (?:zone )?33", 25833)]


def _crs(st, crs, sid):
    """Planar CRS for area/distance: the question's explicit CRS wins; a geographic CRS is never used for planar
    measures (falls back to the layer's own projected CRS); notes say what was chosen."""
    from pyproj import CRS
    txt = f"{st.question} {st.context}"
    explicit = None
    m = re.search(r"EPSG\s*[: ]\s*(\d{4,5})", txt, re.I)
    if m:
        explicit = int(m.group(1))
    else:
        for pat, code in _NAMED_CRS:
            if re.search(pat, txt, re.I):
                explicit = code
                break
    try:
        given = int(re.sub(r"\D", "", str(crs))) if crs not in (None, "") and re.search(r"\d", str(crs)) else None
    except ValueError:
        given = None
    if given is None and crs:                                     # a name such as "British National Grid"
        for pat, code in _NAMED_CRS:
            if re.search(pat, str(crs), re.I):
                given = code
    if explicit and explicit != given:
        return explicit, f"crs set to EPSG:{explicit} by the question (model gave {crs!r})"
    if given and not CRS.from_epsg(given).is_geographic:
        return given, None
    native = spatial.load(sid).crs
    if native is not None and not native.is_geographic and native.to_epsg():
        return int(native.to_epsg()), (f"EPSG:{given} is geographic (degrees); used the layer's projected CRS "
                                       f"EPSG:{native.to_epsg()}" if given else f"used the layer's CRS EPSG:{native.to_epsg()}")
    raise ToolError(f"planar area/distance needs a projected CRS (metres), e.g. 27700 British National Grid; "
                    f"{'EPSG:%s is geographic' % given if given else 'no crs given'}")


@tool("area", "Planar area of feature(s) where column == value, in a projected crs (EPSG code; the question's CRS is "
      "used if it names one). Geometry is not repaired. unit: m2|ha|km2.",
      {"source_id": "str", "column": "str", "value": "str", "crs": "int EPSG (optional)", "unit": "m2|ha|km2"}, {"vector"})
def area(st, source_id, column, value, crs=None, unit="m2"):
    sid = _src(st, source_id)
    code, note = _crs(st, crs, sid)
    g = spatial.load(sid)
    if column not in g.columns:
        raise ToolError(f"column {column!r} not in {src_file(sid)}; columns: {[c for c in g.columns if c != 'geometry'][:30]}")
    if not (g[column].astype(str) == str(value)).any():
        raise ToolError(f"no feature with {column} = {value!r} in {src_file(sid)}")
    r = spatial.area(sid, crs=code, unit=unit, key=column, **{column: value})
    if note:
        r.notes.append(note)
    return r


@tool("distance", "Planar distance (m) between two features (column == value each) in a projected crs (the question's "
      "CRS is used if it names one).",
      {"source_id": "str", "column": "str", "value_a": "str", "value_b": "str", "crs": "int EPSG (optional)"}, {"vector"})
def distance(st, source_id, column, value_a, value_b, crs=None):
    sid = _src(st, source_id)
    code, note = _crs(st, crs, sid)
    g = spatial.load(sid)
    if column not in g.columns:
        raise ToolError(f"column {column!r} not in {src_file(sid)}; columns: {[c for c in g.columns if c != 'geometry'][:30]}")
    a = g[g[column].astype(str) == str(value_a)].to_crs(code)
    b = g[g[column].astype(str) == str(value_b)].to_crs(code)
    if a.empty or b.empty:
        raise ToolError(f"feature not found: {[v for v, x in ((value_a, a), (value_b, b)) if x.empty]} in column {column}")
    d = float(a.geometry.iloc[0].distance(b.geometry.iloc[0]))
    notes = [f"planar distance in EPSG:{code}"] + ([note] if note else [])
    return ToolResult(d, "m", [Evidence(sid, f"{src_file(sid)}, {column}={value_a}"), Evidence(sid, f"{src_file(sid)}, {column}={value_b}")],
                      notes)


@tool("validity", "Invalid / empty / null geometries in a layer (nothing is repaired).", {"source_id": "str"}, {"vector"})
def validity(st, source_id):
    return spatial.validity(_src(st, source_id))


# ============================================================================== rasters
def _mask_geoms(st, mask_source_id, mask_column, mask_value):
    if not mask_source_id:
        return None, None
    g = spatial.load(_src(st, mask_source_id))
    if mask_column:
        g = g[g[mask_column].astype(str) == str(mask_value)]
    if g.empty:
        raise ToolError("mask feature not found")
    return g.geometry, g.crs


@tool("raster_classes", "Per-class pixel counts, geodesic areas (km²) and shares of a categorical raster, optionally inside "
      "polygons of a layer (mask_column == mask_value). Native pixels, all_touched=False, nodata excluded.",
      {"source_id": "str", "mask_source_id": "str (optional)", "mask_column": "str (optional)",
       "mask_value": "str (optional)", "exclude_codes": "list of int (optional)"}, {"raster"})
def raster_classes(st, source_id, mask_source_id=None, mask_column=None, mask_value=None, exclude_codes=None):
    geoms, crs = _mask_geoms(st, mask_source_id, mask_column, mask_value)
    return raster.class_areas(_src(st, source_id), geoms=geoms, geoms_crs=crs, exclude_codes=tuple(exclude_codes or ()))


@tool("raster_compare", "Share of jointly valid cells whose class differs between two rasters on the same grid.",
      {"source_a": "str", "source_b": "str", "mask_source_id": "str (optional)", "mask_column": "str (optional)",
       "mask_value": "str (optional)"}, {"raster"})
def raster_compare(st, source_a, source_b, mask_source_id=None, mask_column=None, mask_value=None):
    geoms, crs = _mask_geoms(st, mask_source_id, mask_column, mask_value)
    return raster.compare(_src(st, source_a), _src(st, source_b), geoms=geoms, geoms_crs=crs)


@tool("surface_height", "DSM minus DTM statistics inside polygons (pixel centres, joint valid mask). admissible: [0, 30] to "
      "keep 0 ≤ h ≤ 30; threshold: count/area with h ≥ threshold.",
      {"dsm_source_id": "str", "dtm_source_id": "str", "mask_source_id": "str", "mask_column": "str", "mask_value": "str",
       "admissible": "list [lo, hi] (optional)", "threshold": "number (optional)"}, {"raster"})
def surface_height(st, dsm_source_id, dtm_source_id, mask_source_id, mask_column=None, mask_value=None, admissible=None, threshold=None):
    geoms, crs = _mask_geoms(st, mask_source_id, mask_column, mask_value)
    return raster.surface_difference(_src(st, dsm_source_id), _src(st, dtm_source_id), geoms=geoms, geoms_crs=crs,
                                     admissible=tuple(admissible) if admissible else None,
                                     threshold=float(threshold) if threshold is not None else None)


# ============================================================================== point clouds, GTFS, 3D, BIM, maps
@tool("points_by_class", "Point counts per classification code in a LAZ file, optionally inside a polygon "
      "(mask_column == mask_value, boundary included).",
      {"source_id": "str", "mask_source_id": "str (optional)", "mask_column": "str (optional)", "mask_value": "str (optional)"},
      {"pointcloud"})
def points_by_class(st, source_id, mask_source_id=None, mask_column=None, mask_value=None):
    from citytools import pointcloud
    poly = None
    if mask_source_id:
        g, _ = _mask_geoms(st, mask_source_id, mask_column, mask_value)
        poly = g.union_all() if hasattr(g, "union_all") else g.iloc[0]
    r = pointcloud.class_counts(_src(st, source_id), polygon=poly)
    r.data = r.data["by_class"]
    return r


def _feed(st, source_id=None):
    from citytools import gtfs
    feeds = gtfs.Feed.from_pack(st.pack_id)
    if source_id:
        sid = _src(st, source_id)
        feeds = [f for f in feeds if any(v[1] == sid for v in f.members.values())] or feeds
    if not feeds:
        raise ToolError("no GTFS feed in this pack")
    return feeds[0]


@tool("gtfs_services", "Service IDs active on a date (calendar window, then calendar_dates exceptions).",
      {"date": "YYYY-MM-DD", "feed_source_id": "str (optional: archive or member file)"}, {"gtfs", "archive"})
def gtfs_services(st, date, feed_source_id=None):
    return _feed(st, feed_source_id).active_services(date)


@tool("gtfs_stops", "Stops whose name contains text (location_type: 0 stop/platform, 1 station, 2 entrance, 3 node).",
      {"name": "str", "feed_source_id": "str (optional)"}, {"gtfs", "archive"})
def gtfs_stops(st, name, feed_source_id=None):
    f = _feed(st, feed_source_id)
    s = f.stops(name)
    cols = [c for c in ["stop_id", "stop_name", "location_type", "parent_station", "level_id", "wheelchair_boarding", "_line"] if c in s.columns]
    return ToolResult(len(s), "stops", [f.ev("stops", r["_line"], r["stop_id"]) for _, r in s.head(6).iterrows()], data=s[cols].head(12))


@tool("gtfs_journey", "Earliest direct (single-trip) journey between stop IDs on a date after a time.",
      {"from_stop_ids": "list of str", "to_stop_ids": "list of str", "date": "YYYY-MM-DD", "depart_after": "HH:MM:SS",
       "feed_source_id": "str (optional)"}, {"gtfs", "archive"})
def gtfs_journey(st, from_stop_ids, to_stop_ids, date, depart_after="00:00:00", feed_source_id=None):
    return _feed(st, feed_source_id).direct_journey(from_stop_ids, to_stop_ids, date, depart_after)


@tool("gtfs_pathway", "Shortest station pathway traversal time (s). allowed_modes default [1,5,6,7] (no stairs/escalators); "
      "excluded_modes e.g. [5] to remove lifts.",
      {"from_ids": "list of str", "to_ids": "list of str", "allowed_modes": "list of int (optional)",
       "excluded_modes": "list of int (optional)"}, {"gtfs"})
def gtfs_pathway(st, from_ids, to_ids, allowed_modes=None, excluded_modes=None):
    return _feed(st).pathway_route(from_ids, to_ids, allowed_modes=tuple(allowed_modes) if allowed_modes else (1, 5, 6, 7),
                                   excluded_modes=tuple(excluded_modes or ()))


@tool("ifc_count", "Number of IFC entities of a type (e.g. IfcWall, IfcDoor, IfcSpace), subtypes included.",
      {"source_id": "str", "ifc_type": "str"}, {"bim"})
def ifc_count(st, source_id, ifc_type):
    from citytools import bim
    return bim.count(_src(st, source_id), ifc_type)


@tool("bag_roofs", "3D BAG roof faces across the pack's pages with recorded slope/azimuth in inclusive ranges; returns 3D area "
      "(m²) and kWp for a coverage and Wp/m².",
      {"slope_min": "number", "slope_max": "number", "azimuth_min": "number", "azimuth_max": "number",
       "coverage": "number (default 0.55)", "wp_per_m2": "number (default 200)"}, {"cityjson"})
def bag_roofs(st, slope_min, slope_max, azimuth_min, azimuth_max, coverage=0.55, wp_per_m2=200):
    from citytools import geometry3d
    ids = [s for s in st.source_ids if sources().loc[s, "family"] == "cityjson"]
    r = geometry3d.bag_roof_screen(ids, (float(slope_min), float(slope_max)), (float(azimuth_min), float(azimuth_max)),
                                   float(coverage), float(wp_per_m2))
    r.data = {"kWp": r.data["kWp"], "faces": len(r.data["faces"]), "buildings": int(r.data["faces"].building_id.nunique())}
    return r


@tool("map_find", "Locate a printed label on a scanned map sheet (OCR boxes, fuzzy match). Returns pixel boxes.",
      {"source_id": "str", "label": "str"}, {"image"})
def map_find(st, source_id, label):
    from citytools import maps
    sid = _src(st, source_id)
    df = maps.find_label(sid, label)
    ev = [Evidence(sid, f"{src_file(sid)}, label '{r.text}' at pixels ({int(r.x0)},{int(r.y0)})-({int(r.x1)},{int(r.y1)})") for r in df.head(3).itertuples()]
    return ToolResult(len(df), "matches", ev, data=df[["text", "match", "x0", "y0", "x1", "y1"]].head(5))


@tool("map_look", "Look at a region of a scanned map sheet with the vision model and answer a short question about it "
      "(costs one model call). box: [x0, y0, x1, y1] pixels, e.g. from map_find.",
      {"source_id": "str", "box": "list [x0,y0,x1,y1]", "question": "str", "pad": "int (default 200)"}, {"image"})
def map_look(st, source_id, box, question, pad=200):
    from citytools import maps
    sid = _src(st, source_id)
    flat = []
    for x in resolve(st, box):                    # accept [x0,y0,x1,y1] and [[x0,y0],[x1,y1]]
        flat += list(x) if isinstance(x, (list, tuple)) else [x]
    box = flat
    p = maps.crop(sid, [float(x) for x in box], pad=int(pad or 200))
    msg = [{"role": "user", "content": f"This is a crop of a historical fire-insurance map sheet. {question} "
                                          "Answer briefly and say what you see (text, numbers, colours, symbols)."}]
    out = st.llm.chat(msg, st.budget, purpose="vision", max_tokens=200, images=[p])
    return ToolResult(out.strip(), None, [Evidence(sid, f"{src_file(sid)}, pixel box {tuple(int(v) for v in box)}", "visual reading")],
                      ["read by the vision model from the crop; OCR is an aid, not proof"])


# ============================================================================== menu
def menu(st: QState) -> list[Tool]:
    fam = st.families()
    return [t for t in REGISTRY.values() if t.families is None or t.families & fam]


def menu_text(tools: list[Tool]) -> str:
    lines = []
    for t in tools:
        args = ", ".join(f"{k}: {v}" for k, v in t.args.items())
        lines.append(f"- {t.name}({args}) — {t.doc}")
    return "\n".join(lines)


def run(st: QState, name: str, args: dict) -> ToolResult:
    if name not in REGISTRY:
        raise ToolError(f"unknown tool {name!r}")
    t = REGISTRY[name]
    clean = {k: resolve(st, v) for k, v in (args or {}).items() if k in t.args and v not in (None, "")}
    if name == "calc":                       # calc resolves its own references (keeps lists/dates intact)
        clean = {k: v for k, v in (args or {}).items() if k in t.args and v not in (None, "")}
    return t.fn(st, **clean)


def observation(n: int, name: str, r: ToolResult, max_chars: int = 1800) -> str:
    """Compact text the model sees after a tool call."""
    parts = [f"[{n}] {name} → value: {r.value!r}" + (f" {r.unit}" if r.unit else "")]
    if r.notes:
        parts.append("notes: " + "; ".join(map(str, r.notes))[:400])
    if r.evidence:
        parts.append("evidence: " + " || ".join(e.line() for e in r.evidence[:4])[:500])
    d = r.data
    if isinstance(d, dict) and "text" in d:
        parts.append(str(d["text"]))
    elif isinstance(d, pd.DataFrame) and len(d):
        parts.append(d.head(12).to_string(max_colwidth=50))
    elif isinstance(d, dict) and d:
        parts.append(json.dumps({k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)[:80])
                                 for k, v in list(d.items())[:15]}, default=str))
    return "\n".join(parts)[:max_chars]
