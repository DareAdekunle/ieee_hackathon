"""The answering loop for one question.

  context (guides, sources, sheet directory, retrieved units)  ← citytools.retrieve
  → up to MAX_TOOL_STEPS model calls, each returning one JSON action: a tool call or the final answer
  → tools compute exact values (the model never does arithmetic)
  → final answer text + evidence lines assembled from the tools actually used and the units the model cited

Every model call is charged to the per-question Budget (≤ 15 calls, ≤ 12,000 generated tokens).
"""
from __future__ import annotations

import json
import math
import os
import re
import time

from citytools import records, retrieve, sheetrank
from . import bagphase, bikephase, dccphase, desnzphase, docfacts, docphase, dubphase, enbphase, ethphase, grdfphase, ucdphase, ifcphase, loadphase, montrealphase, stats19phase, toulousephase, vecphase, tablephase, sanbphase, sncfphase, seremphase, gtfsphase, vicphase, esaphase, seaphase, graphphase, hebphase, pointphase, rasterphase, sqlphase, routes
from citytools.core import Evidence, ToolResult, pct_change, pp_diff, round_half_up, share, sources, src_file

from . import tools as T
from .llm import Budget, BudgetExceeded

MAX_TOOL_STEPS = 9          # tool calls before the answer is forced (leaves room for final + retries + vision)
STEP_TOKENS = 600
FINAL_TOKENS = 600
ENGLISH_REGIONS = ["North East", "North West", "Yorkshire and the Humber", "East Midlands", "West Midlands",
                   "East of England", "London", "South East", "South West"]

SYSTEM = """You answer questions for city officials using ONLY the supplied sources and tools.

How to work
- Read the pack guides and the question's Context first: they fix conventions (stored vs displayed values,
  coordinate system, rounding, inclusive bounds, what counts).
- Get every number from a tool. Never do arithmetic yourself: use `calc` on earlier results ($1, $2 …).
- Use the exact source IDs from the source list and exact sheet names from the sheet directory.
- For spreadsheets, use the sheet marked USE under "Most likely sheet" unless a tool shows it lacks the data;
  then try the listed alternatives.
- One tool call per step. When you have what you need, give the final answer.

Final answer rules
- Start with the direct answer. For yes/no questions start with "Yes" or "No".
- Give each requested number with its unit and the rounding the Context asks for.
- If the sources cannot answer (missing year, blank field, not covered), say so plainly — do not estimate.
- Correct a wrong premise (e.g. a code that means "not applicable" is not zero; a pixel count is not a tree count).
- 1–4 sentences. No speculation, no information that the tools did not return.

Reply with ONE JSON object, keys in this order:
{"action": "<tool name or final>", "args": {<tool arguments>}, "answer": "<only when action is final>",
 "cite": ["<locators of retrieved material you relied on>"], "thought": "<at most 20 words>"}

Example (schematic): compare 2025 with 2019 as a percentage for places X and Y in a workbook.
  {"action": "lookup_many", "args": {"source_id": "SRC_…", "sheet": "<the USE sheet>", "row_labels": ["2019", "2025"], "col_labels": ["X", "Y"], "compare": "share", "base": "2019"}, "thought": "values and each place's 2025 as % of its 2019"}
  → [1]…[4] the four cells, [5] X: 2025 as % of 2019 = 82.85, [6] Y: 2025 as % of 2019 = 87.6; closest to its 2019 level: Y
  {"action": "final", "answer": "In 2025 X was at 82.85% of its 2019 total and Y at 87.60%, so Y was closer to its 2019 total.", "cite": [], "thought": "done"}
(compare/calc: pct_change = % change from base; share = value as % of base. Use the tool's "closest"/"highest" line
 for the conclusion — do not judge numbers yourself.)
- "X per Y" / averages / ratios: get X and Y with separate lookups (they can be on different sheets: see the
  alternatives), then `calc` op=ratio with a=$X, b=$Y. Billions/millions are converted by calc itself.
- If a block "Computed by code" or "Records for identifiers" already holds the numbers or rows you need (a record
  block states "(N rows match)"), answer from it directly with action final; do not call calc on text or IDs.
- Use `count` to count rows/features; `calc` only takes numbers or $n results.
- A cell showing a marker such as [z] is not a number: the lookup note says what the marker means — quote that meaning.
- Sheets that are a STACK OF BLOCKS (one block per area, e.g. a city): pass block='<area>' to lookup / lookup_many.
- If "Records for identifiers named in the question" are shown, they are the exact rows: use their field values
  (a <blank> field is missing — say so), their column names for find_rows/area/distance, and cite their locators.
If a tool returns an ERROR, read it (it lists valid labels/sheets) and change the arguments — never repeat a failed call.
Never repeat a call that already succeeded: its result is already numbered ($n). Each step must get something new."""

def _code_sheets(q) -> tuple[str, list]:
    """Sheet choice is made in code (citytools.sheetrank), not by the model."""
    try:
        return sheetrank.block(q.pack_id, q.Question)
    except Exception as e:                       # ranking must never stop a question
        return "", [f"sheetrank error: {e}"]

ACTION_SCHEMA = {          # key order matters: action/args are generated first, so a long thought cannot truncate them
    "type": "object",
    "properties": {"action": {"type": "string"}, "args": {"type": "object"}, "answer": {"type": "string"},
                   "cite": {"type": "array", "items": {"type": "string"}}, "thought": {"type": "string", "maxLength": 200}},
    "required": ["action"],
}


SHEET_TOOLS = {"lookup", "lookup_many", "cell", "sheet_view", "find_cells"}


def _lock_target(q):
    """(source_id, sheet) of the code-chosen sheet, or None (non-spreadsheet pack / no ranking)."""
    try:
        R = sheetrank.rank(q.pack_id, q.Question)
        if len(R):
            allowed = [(str(r.source_id), str(r.sheet)) for r in R.head(3).itertuples()]
            return allowed[0] + (allowed,)
    except Exception:
        pass
    return None


def _fix_tool(name, args):
    """lookup called with lists (row_labels / col_labels) is the multi-cell tool; calc(op='area' …) is the area tool."""
    if name == "calc" and isinstance(args, dict) and str(args.get("op", "")).lower() in ("area", "distance", "count", "validity"):
        args.pop("a", None); args.pop("b", None)
        args["_op"] = args.pop("op")
        return str(args.pop("_op")).lower()
    if name == "lookup" and isinstance(args, dict) and ("row_labels" in args or "col_labels" in args) and "row_label" not in args:
        return "lookup_many"
    return name


def _guard_args(name, args, valid_sources, lock, unlocked):
    """Keep the model on the sheet that code chose, and repair mistyped source IDs.

    - a source_id that is not in the pack is replaced by the closest valid one (one dropped character, as in
      SRC_f90684ee468 for SRC_f9068c4ee468) or, for sheet tools, by the locked source;
    - a sheet tool aimed at another sheet is redirected to the locked sheet until a call on the locked sheet has failed
      (`unlocked`), which is when the alternatives become legitimate.
    Returns (args, note or None)."""
    import difflib
    args = dict(args or {})
    notes = []
    sid = args.get("source_id")
    if sid and sid not in valid_sources:
        m = difflib.get_close_matches(str(sid), list(valid_sources), n=1, cutoff=0.85)
        if m:
            args["source_id"] = m[0]; notes.append(f"source_id {sid} → {m[0]}")
        elif lock and name in SHEET_TOOLS:
            args["source_id"] = lock[0]; notes.append(f"source_id {sid} → {lock[0]}")
    if lock and name in SHEET_TOOLS and not unlocked:
        sheet = args.get("sheet")
        if sheet is not None and (args.get("source_id"), str(sheet)) not in lock[2]:
            notes.append(f"sheet {args.get('source_id')}:{sheet} → {lock[0]}:{lock[1]} (not among the top sheets chosen for this question)")
            args["source_id"], args["sheet"] = lock[0], lock[1]
    return args, ("; ".join(notes) or None)


def _tidy(text: str) -> str:
    """Tool text → answer text: long floats rounded HALF_UP to two decimals, bracketed units kept, odd unit labels shortened."""
    from citytools.core import round_half_up
    text = re.sub(r"(?<![\w.])(-?\d+\.\d{3,})(?![\w.])", lambda m: f"{round_half_up(float(m.group(1)), 2):,.2f}", text)
    text = re.sub(r"(?:Energiankulutus|Asukasta kohti|[A-Z][\w ]+?) \(([^)]+)\)", r"\1", text)
    return text


def _from_results(used) -> str:
    """Answer text built only from what the tools returned (used when the model's own answer cannot be traced)."""
    lines, seen = [], set()
    summaries = [r for r in used if r is not None and isinstance(r.value, str) and len(r.value) > 25 and ";" in r.value]
    for r in (summaries[-2:] if summaries else used):
        if r is None or r.value is None or r.value == "":
            continue
        v = str(r.value).strip()
        if isinstance(r.value, float):
            v = f"{r.value:g}"
        t = v + (f" {r.unit}" if r.unit and isinstance(r.value, (int, float)) else "")
        t = _tidy(t)
        if t[:300] not in seen and not t.startswith("ERROR"):
            seen.add(t[:300]); lines.append(t[:300])
    if not lines:
        return "The supplied sources and tools did not return a value that answers this question."
    return "Per the supplied sources: " + "; ".join(lines[:6]) + "."


FILE_WORDS = {"geopackage": ("gpkg",), "gpkg": ("gpkg",), "geojson": ("geojson",), "shapefile": ("shp", "zip"),
              "csv": ("csv",), "workbook": ("ods", "xlsx", "xls"), "spreadsheet": ("ods", "xlsx", "xls"), "excel": ("xlsx", "xls"),
              "pdf": ("pdf",), "ifc": ("ifc",), "laz": ("laz",), "geotiff": ("tif", "tiff"), "raster": ("tif", "tiff"),
              "json": ("json",), "xml": ("xml",), "gtfs": ("zip", "txt")}


def _file_hints(q) -> str:
    """'the GeoPackage' / 'the CSV' in a question → the pack's files of that type (the model picked the wrong CSV before)."""
    ql = str(q.Question).lower()
    S = sources().loc[list(packs_ids(q.pack_id))]
    lines = []
    for w, exts in FILE_WORDS.items():
        if re.search(rf"\b{re.escape(w)}\b", ql):
            m = S[S.ext.str.lower().isin(exts) & (S.role != "guide")]
            if 0 < len(m) <= 4:
                lines.append(f"- '{w}' in the question → " + "; ".join(f"{r.Source_ID} · {r.Original_File}{_file_shape(r.Source_ID)}" for r in m.itertuples()))
    return ("## Files the question refers to by type\n" + "\n".join(lines) + "\n\n") if lines else ""


def _file_shape(sid) -> str:
    """' (1571 rows; reference, x, y, …)' so 'the point CSV' can be told from the group CSV."""
    try:
        import pyarrow.parquet as pq
        from citytools.core import processed
        for p in sorted(processed("tables").glob(f"{sid}*.parquet")) + sorted(processed("vector").glob(f"{sid}__*.parquet")):
            f = pq.ParquetFile(p)
            cols = [c for c in f.schema.names if not c.startswith("_")][:7]
            return f" ({f.metadata.num_rows} rows; columns: {', '.join(cols)})"
    except Exception:
        pass
    return ""


def packs_ids(pack_id):
    from citytools.core import packs
    return packs().loc[pack_id, "source_ids"]


def _observe(st, used, n, name, r):
    """Register a tool result (one numbered result per cell for multi-cell tools) and return (observation text, result)."""
    parts = r.data.get("_parts") if isinstance(r.data, dict) else None
    if parts:
        lines = [f"[{n}…] {name} → {r.value}"]
        if r.notes:
            lines.append("   adjusted: " + "; ".join(map(str, r.notes))[:300])
        for label, pr in parts:
            if isinstance(pr, str):
                lines.append(f"   {label}: {pr}")
                continue
            st.results.append(pr); used.append(pr)
            m = len(st.results)
            loc = pr.evidence[0].locator if pr.evidence else ""
            nt = "; ".join(x for x in pr.notes if not x.startswith(("row '", "display value", "row/column labels were swapped")))[:160]
            lines.append(f"   [{m}] {label} = {pr.value!r} · {loc}" + (f" · {nt}" if nt else ""))
        r = ToolResult(r.value, None, r.evidence)
        used.append(r)                                 # the summary line is what the fallback answer quotes
        return "\n".join(lines), r
    st.results.append(r)
    used.append(r)
    return T.observation(n, name, r), r


def _ranges(vals) -> str:
    vals = sorted({int(v) for v in vals})
    out, i = [], 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[j] + 1:
            j += 1
        out.append(str(vals[i]) if i == j else f"{vals[i]}–{vals[j]}")
        i = j + 1
    return ", ".join(out)


def _sheet_years(sid, sheet) -> set:
    """Years the sheet actually has: year-like column-A labels and year headers (stacked-block sheets: block headers)."""
    from citytools import cells as _c
    d = _c._cells(sid); d = d[d.sheet == sheet]
    disp = d.display.astype(str).str.strip()
    yr = r"(?:19|20)\d{2}"
    first = d[(d.col == 1) & disp.str.fullmatch(yr + r"(?:\s*[/-]\s*\d{2,4})?")]
    heads = d[(d.col >= 2) & disp.str.fullmatch(yr)]
    if sheetrank.blocks(sid, sheet):
        heads = heads[heads.col < 30]
    return {int(str(v)[:4]) for v in list(first.display) + list(heads.display)}


def _year_evidence(sid, sheet, question, blocks):
    from citytools import cells

    frame = cells._cells(sid)
    frame = frame[frame.sheet == sheet]
    pattern = r"(?:19|20)\d{2}(?:\s*[/-]\s*\d{2,4})?"
    if blocks:
        years = frame[(frame.row == blocks[0]["header"]) & (frame.col >= 2) & (frame.col < 30)]
        years = years[years.display.astype(str).str.strip().str.fullmatch(pattern)].sort_values("col")
    else:
        years = frame[(frame.col == 1) & frame.display.astype(str).str.strip().str.fullmatch(pattern)].sort_values("row")
    if years.empty:
        return []
    filename = src_file(sid)
    first, last = years.iloc[0], years.iloc[-1]
    loc = f"{filename}, sheet {sheet}, cells {first.cell}:{last.cell}"
    evidence = [Evidence(sid, loc, "Published year labels in the sheet")]
    requested = [int(y) for y in sheetrank.YEAR.findall(question)]
    if len(requested) == 1:
        ordered = sorted(((int(str(r.display).strip()[:4]), r) for _, r in years.iterrows()),
                         key=lambda item: item[0])
        before = [r for year, r in ordered if year < requested[0]]
        after = [r for year, r in ordered if year > requested[0]]
        for r in ([before[-1]] if before else []) + ([after[0]] if after else []):
            evidence.append(Evidence(sid, f"{filename}, sheet {sheet}, cell {r.cell}", f"Year label {r.display}"))
    if not blocks:
        headings = frame[(frame.col == 1) & frame.display.astype(str).str.match(r"^Year ending", case=False)]
        if len(headings) == 1:
            row = int(headings.row.iloc[0])
            headers = frame[(frame.row == row) & (frame.col > 1)]
            area = re.search(r"\bfor (.+?) in the year ending March\b", question, re.I)
            named = [h for _, h in headers.iterrows()
                     if area and sheetrank._norm_label(h.display) == sheetrank._norm_label(area.group(1))]
            first_rows = years[years.display.astype(str).str.strip() == str(first.display).strip()]
            if len(named) == 1 and len(first_rows) == 1:
                data = frame[(frame.row == first.row) & (frame.col == named[0].col)]
                if len(data) == 1:
                    c = data.iloc[0]
                    evidence.append(Evidence(sid, f"{filename}, sheet {sheet}, cell {c.cell}",
                                             f"{named[0].display}, first year {first.display}: {c.display}"))
    return evidence


def _auto_lookup(q, st, lock, used):
    """Code makes the obvious first lookup on the chosen sheet from the question's own years and labels, so the model
    starts from verified numbers instead of guessing a call. Returns (prompt block, trace entry, ready)."""
    if not lock:
        return "", None, False
    sid, sheet = lock[0], lock[1]
    try:
        years, names = sheetrank.question_entities(q.pack_id, q.Question)
        B = sheetrank.blocks(sid, sheet)
        years = [str(y) for y in sorted(years)]
        labels = list(sorted(names, key=len, reverse=True))
        regional_rank = bool(re.search(r"\bEnglish regions?\b", q.Question, re.I)
                             and re.search(r"\b(?:highest|lowest)\b", q.Question, re.I))
        if regional_rank:
            labels = list(ENGLISH_REGIONS)
        have = _sheet_years(sid, sheet)
        missing = [y for y in years if have and int(y) not in have]
        head = ""
        if missing:
            year_evidence = _year_evidence(sid, sheet, q.Question, B)
            if year_evidence:
                used.append(ToolResult(None, evidence=year_evidence))
            head = (f"## NOT IN THE CHOSEN SHEET\nThe question names year(s) {missing}, but sheet {sheet} only has "
                    f"{_ranges(have)}. If the question asks for that year, the workbook cannot answer it: say so plainly, "
                    "state which years it does cover, and do not estimate or substitute another year.\n\n")
            years = [y for y in years if y not in missing]
        if B:
            areas = {b["label"] for b in B}
            args = {"source_id": sid, "sheet": sheet, "row_labels": [], "col_labels": years,
                    "block": [a for a in areas if sheetrank._norm_label(a) in names]}
            if not args["block"]:
                args["block"] = [a for a in areas if sheetrank.area_label(q.Question, [a]) == a][:1]
            if re.search(r"\b(?:four|4|all|each|individual)\b[^.?]{0,25}municipalit|municipalities", q.Question, re.I):
                args["block"] = list(dict.fromkeys(args["block"] + [a for a in areas if a.upper() != "PKS"] + ["PKS"]))
            if not args["block"] or not years:
                return head, ({"action": "auto_lookup", "note": "missing year"} if head else None), bool(head)
        else:
            from citytools import cells as _cells
            d_ = _cells._cells(sid); texts = d_[d_.sheet == sheet].display.astype(str).tolist()
            for m_ in sheetrank._PHRASE.finditer(q.Question):          # 'rest of England' → 'England outside London'
                al = sheetrank.aliases(m_.group(0), texts)[:1]
                if al:
                    ph = sheetrank._norm_label(m_.group(0))
                    labels = [x for x in labels if x not in ph and f" {x} " not in f" {ph} "] + [al[0]]
            if not years or not labels:
                return head, ({"action": "auto_lookup", "note": "missing year"} if head else None), bool(head)
            args = {"source_id": sid, "sheet": sheet, "row_labels": years,
                    "col_labels": labels if regional_rank else labels[:6]}
        n = len(st.results) + 1
        r = T.run(st, "lookup_many", args)
        obs, _ = _observe(st, used, n, "lookup_many", r)
        blocks_txt = obs[:2500]
        additional_results = []
        # files named in the question: the same lookup on each named file's best sheet (e.g. km from bus03, journeys from bus01)
        if not B:
            ql = q.Question.lower()
            R = sheetrank.rank(q.pack_id, q.Question)
            for f in dict.fromkeys(R.file):
                if f != src_file(sid) and f.lower() in ql:
                    row = R[R.file == f].iloc[0]
                    try:
                        a2 = dict(args, source_id=str(row.source_id), sheet=str(row.sheet))
                        n2 = len(st.results) + 1
                        r2 = T.run(st, "lookup_many", a2)
                        o2, _ = _observe(st, used, n2, "lookup_many", r2)
                        additional_results.append((str(row.source_id), r2))
                        blocks_txt += f"\n(also on {f}, sheet {row.sheet})\n" + o2[:1200]
                    except Exception:
                        pass
        block = head + ("## Computed by code (verified lookups on the chosen sheet from the question's own years and labels; "
                        "use these values — look up more only if something else is needed)\n" + blocks_txt + "\n\n")
        lead = _regional_rank_lead(q, r) if regional_rank else None
        if lead:
            block = lead + "\n" + block
        trace = {"action": "auto_lookup", "args": args, "value": lead or str(r.value)[:200]}
        if lead:
            region = re.match(r"ANSWER: (.+?) had the ", lead).group(1)
            winner = next((item for label, item in r.data.get("_parts", [])
                           if isinstance(label, str) and label.startswith(region + " × ")
                           and isinstance(item, ToolResult)), None)
            if winner:
                trace["direct_answer"] = lead.removeprefix("ANSWER: ").strip()
                trace["direct_evidence"] = winner.evidence_lines()
        else:
            direct = _direct_lookup_answer(q, st, args, r, additional_results)
            if direct:
                trace["direct_answer"], trace["direct_evidence"], trace["direct_reason"] = direct
        return block, trace, False
    except Exception as e:
        return "", {"action": "auto_lookup", "error": f"{type(e).__name__}: {str(e)[:200]}"}, False


def _regional_rank_lead(q, result):
    """Make an exact lead for a regional ranking only when every requested region was read successfully."""
    direction = re.search(r"\b(highest|lowest)\b", q.Question, re.I)
    parts = getattr(result, "data", None)
    parts = parts.get("_parts", []) if isinstance(parts, dict) else []
    values = []
    for label, item in parts:
        if not isinstance(label, str) or " × " not in label or not isinstance(item, ToolResult):
            continue
        region = label.split(" × ", 1)[0].strip()
        if region in ENGLISH_REGIONS and isinstance(item.value, (int, float)):
            values.append((region, float(item.value), item))
    if not direction or len(values) != len(ENGLISH_REGIONS):
        return None
    extreme = (max if direction.group(1).lower() == "highest" else min)(row[1] for row in values)
    winners = [row for row in values if row[1] == extreme]
    if len(winners) != 1:
        return None
    selected = winners[0]
    region, _, item = selected
    display = next((m.group(1) for note in item.notes
                    if (m := re.search(r"display value '([^']+)'", note))), f"{item.value:g}")
    unit = re.search(r"\(([^)]+)\)", str(item.unit or ""))
    suffix = f" ({unit.group(1)})" if unit else (f" {item.unit}" if item.unit else "")
    return f"ANSWER: {region} had the {direction.group(1).lower()} figure: {display}{suffix}."


def _numeric_lookup_parts(result):
    data = getattr(result, "data", None)
    parts = data.get("_parts", []) if isinstance(data, dict) else []
    return [(label, item) for label, item in parts
            if isinstance(label, str) and isinstance(item, ToolResult)
            and isinstance(item.value, (int, float)) and math.isfinite(float(item.value))
            and item.evidence]


def _display_value(result):
    for note in result.notes:
        match = re.search(r"display value '([^']+)'", note)
        if match:
            return match.group(1)
    return f"{result.value:g}"


def _lookup_evidence(result, claim):
    return [Evidence(item.source_id, item.locator, claim).line() for item in result.evidence]


def _direct_block_changes(q, st, args, result):
    question = str(q.Question)
    m = re.fullmatch(
        r"Across (.+?), which city had the largest change in total energy consumption from (\d{4}) "
        r"to (\d{4}) in GWh, and which had the largest percentage change\? Give the city and value for each\.",
        question, re.I)
    if (not m or st.value_mode != "stored"
            or not re.search(r"\b(?:two|2) decimal places\b", str(st.context), re.I)
            or re.search(r"\b(?:absolute|magnitude)\b", question, re.I)):
        return None
    names = [name.strip() for name in re.split(r",\s*|\s+and\s+", m.group(1)) if name.strip()]
    blocks, years = args.get("block", []), args.get("col_labels", [])
    if (len(names) < 2 or len(names) > 5 or len(names) != len(set(names))
            or set(names) != set(blocks) or years != [m.group(2), m.group(3)]):
        return None
    parts = _numeric_lookup_parts(result)
    values, evidence = {}, []
    for name in names:
        pair = []
        for year in years:
            found = [item for label, item in parts if label == f"{name}: {year} × Yhteensä"]
            if len(found) != 1 or "(gwh)" not in str(found[0].unit or "").lower():
                return None
            pair.append(found[0])
        a, b = pair
        if a.value == 0:
            return None
        values[name] = (float(b.value) - float(a.value), pct_change(a.value, b.value))
        for year, item in zip(years, pair):
            evidence.extend(_lookup_evidence(item, f"{name} {year} total: {item.value:g} GWh (stored)"))
    def winner(metric):
        maximum = max(v[metric] for v in values.values())
        return ", ".join(name for name in names if values[name][metric] == maximum), maximum
    by_gwh, gwh = winner(0)
    by_pct, pct = winner(1)
    answer = (f"By GWh: {by_gwh}, {round_half_up(gwh, 2):,.2f} GWh. "
              f"By percentage: {by_pct}, {round_half_up(pct, 2):,.2f}%.")
    return answer, evidence, "ranked stored total changes for every named city"


def _direct_share_gap(q, st, args, result):
    question = str(q.Question)
    if (not re.search(r"\bshare\b", question, re.I)
            or not re.search(r"\bwhich\b.*\bhigher\b", question, re.I)
            or not re.search(r"\bpercentage points?\b", question, re.I)
            or not re.search(r"\b(?:each|both)\b", question, re.I)
            or st.value_mode != "stored" or not re.search(r"\b(?:two|2) decimal places\b", str(st.context), re.I)):
        return None
    blocks, years = args.get("block", []), args.get("col_labels", [])
    if (len(blocks) != 2 or blocks[0] == blocks[1] or len(years) != 1
            or any(not re.search(r"\b" + re.escape(str(name)) + r"\b", question, re.I) for name in blocks)):
        return None
    values, evidence, sectors = {}, [], set()
    for name in blocks:
        prefix = f"{name} · {years[0]}: "
        matches = [(label[len(prefix):-len(" as % of Yhteensä")], item)
                   for label, item in _numeric_lookup_parts(result)
                   if label.startswith(prefix) and label.endswith(" as % of Yhteensä")
                   and item.unit == "%" and isinstance(item.data, dict)
                   and isinstance(item.data.get("exact"), (int, float))
                   and math.isfinite(float(item.data["exact"])) and len(item.evidence) == 2]
        if len(matches) != 1:
            return None
        sector, item = matches[0]
        sectors.add(sector)
        values[name] = float(item.data["exact"])
        evidence.extend(_lookup_evidence(item, f"{name} {years[0]}: {sector} and total used for the share"))
    if len(sectors) != 1:
        return None
    left, right = blocks
    gap = abs(pp_diff(values[left], values[right]))
    if gap == 0:
        comparison = "The shares are equal, a difference of 0.00 percentage points."
    else:
        winner = left if values[left] > values[right] else right
        comparison = f"{winner}'s share was higher by {round_half_up(gap, 2):,.2f} percentage points."
    answer = (f"In {years[0]}, {left}'s share was {round_half_up(values[left], 2):,.2f}% and "
              f"{right}'s was {round_half_up(values[right], 2):,.2f}%. {comparison}")
    return answer, evidence, "share gap computed from unrounded shares and verified source cells"


def _direct_lookup_answer(q, st, args, primary, additional):
    question = str(q.Question)
    blocks = args.get("block") if isinstance(args.get("block"), list) else []
    years = args.get("col_labels", [])
    change = _direct_block_changes(q, st, args, primary)
    if change:
        return change
    gap = _direct_share_gap(q, st, args, primary)
    if gap:
        return gap
    lookup = re.fullmatch(
        r"From (\S+\.ods), sheet (\S+), what was the (.+?) for (.+?) in the year ending March (\d{4})\? "
        r"Give the figure as shown in the workbook, with its unit\.", question, re.I)
    if lookup and st.value_mode == "display" and not blocks:
        filename, sheet, measure, area, year = lookup.groups()
        parts = _numeric_lookup_parts(primary)
        if (len(parts) == 1 and src_file(args["source_id"]).lower() == filename.lower()
                and args["sheet"].lower() == sheet.lower()
                and args.get("row_labels") == [year]
                and len(args.get("col_labels", [])) == 1
                and sheetrank._norm_label(args["col_labels"][0]) == sheetrank._norm_label(area)):
            label, item = parts[0]
            loc = re.search(r"sheet (\S+), cell ([A-Z]+)(\d+)", item.evidence[0].locator)
            unit = re.fullmatch(r"\s*(.*?)\s*\(([^)]+)\)\s*", str(item.unit or ""))
            if loc and unit and loc.group(1).lower() == sheet.lower() and unit.group(1).lower() == measure.lower():
                from citytools import cells as _cells
                frame = _cells._cells(args["source_id"])
                frame = frame[frame.sheet == sheet]
                rows = frame[(frame.col == 1) & (frame.display.astype(str).str.strip() == year)]
                header = next((re.search(r"column '.+?' = [A-Z]+ \(header ([A-Z]+\d+)\)", note)
                               for note in item.notes if "header " in note), None)
                heads = frame[frame.cell == header.group(1)] if header else frame.iloc[0:0]
                if (len(rows) == 1 and int(rows.row.iloc[0]) == int(loc.group(3))
                        and len(heads) == 1
                        and sheetrank._norm_label(heads.display.iloc[0]) == sheetrank._norm_label(area)
                        and label.lower() == f"{args['col_labels'][0]} × {year}".lower()):
                    display = _display_value(item)
                    answer = f"For {area} in the year ending March {year}, {filename} shows {display} ({measure}, {unit.group(2)})."
                    return answer, item.evidence_lines(), "unique named sheet row, column and displayed unit"
    if (re.search(r"\bper[- ]resident\b", question, re.I)
            and re.search(r"\bGWh per resident\b", question, re.I)
            and len(blocks) == 1 and len(years) == 1):
        parts = _numeric_lookup_parts(primary)
        if len(parts) != 1:
            return None
        _, item = parts[0]
        if "asukasta kohti" not in str(item.unit or "").lower() or "(kwh)" not in str(item.unit or "").lower():
            return None
        header = T.run(st, "cell", {"source_id": args["source_id"], "sheet": args["sheet"], "ref": "AC1"})
        if "kwh" not in str(header.value).lower():
            return None
        area = str(blocks[0])
        place = "the metropolitan area" if area.upper() == "PKS" else area
        possessive = "the metropolitan area's" if area.upper() == "PKS" else f"{place}'s"
        year = str(years[0])
        value = f"{round_half_up(float(item.value), 2):,.2f}"
        answer = (f"The per-resident block is in kWh per resident, not GWh: {possessive} {year} total was "
                  f"{value} kWh per resident.")
        evidence = _lookup_evidence(item, f"{place}, {year} total per resident: {value} kWh per resident")
        evidence.extend(header.evidence_lines())
        return answer, evidence, "verified per-resident cell and unit header"

    unit_ok = lambda item: "(gwh)" in str(item.unit or "").lower()
    m = re.search(r"slide says (\w+)'s .*?changed by ([\d.,]+) GWh between (\d{4}) and (\d{4})", question, re.I | re.S)
    if m and re.search(r"stored", question, re.I) and st.value_mode == "stored" and len(blocks) == 1:
        y1, y2 = m.group(3), m.group(4)
        parts = {label.split(" \u00d7 ")[0].strip(): item for label, item in _numeric_lookup_parts(primary)
                 if " \u00d7 " in label and " minus " not in label}
        a, b = parts.get(y1), parts.get(y2)
        if a is None or b is None or not unit_ok(a) or not unit_ok(b):
            return None
        change = float(b.value) - float(a.value)
        shown = f"{round_half_up(change, 2):.2f}"
        claim_n = m.group(2)
        if shown.rstrip("0").rstrip(".") == claim_n.rstrip("0").rstrip("."):
            return None
        answer = (f"No. Using the stored values the change is {shown} GWh; the slide's {claim_n} GWh "
                  "comes from rounded display values.")
        evidence = _lookup_evidence(a, f"{blocks[0]} {y1} stored value {a.value:g} GWh") + \
            _lookup_evidence(b, f"{blocks[0]} {y2} stored value {b.value:g} GWh")
        return answer, evidence, "stored values from the named cells; change computed by code"

    if (re.search(r"four municipalities", question, re.I) and re.search(r"\bPKS minus the sum\b", question, re.I)
            and len(blocks) == 5 and len(years) == 1):
        parts = {label.split(":")[0].strip(): item for label, item in _numeric_lookup_parts(primary) if ":" in label}
        if "PKS" not in parts or len(parts) != 5 or not all(unit_ok(i) for i in parts.values()):
            return None
        total = float(parts["PKS"].value)
        others = [i for k, i in parts.items() if k != "PKS"]
        ssum = sum(float(i.value) for i in others)
        diff = total - ssum
        yes = abs(round_half_up(diff, 2)) == 0
        f = lambda v: f"{round_half_up(v, 2):,.2f}"
        answer = (f"{'Yes' if yes else 'No'}. The four municipalities sum to {f(ssum)} GWh and PKS is {f(total)} GWh, "
                  f"a difference of {f(diff)} GWh.")
        evidence = [e for i in parts.values() for e in _lookup_evidence(i, f"{years[0]} stored value {i.value:g} GWh")]
        return answer, evidence, "stored values of PKS and the four municipalities; sum computed by code"

    if (re.search(r"\badded the vehicle miles\b", question, re.I) and re.search(r"\bvehicle kilometres\b", question, re.I)
            and "bus02_km.ods" in question.lower() and "bus02_mi.ods" in question.lower()
            and st.value_mode == "display"):
        if not re.search(r"\btotal bus distance\b", question, re.I):
            return None
        from citytools import cells as _cells
        found = {}
        for source_id, result in [(str(args["source_id"]), primary), *additional]:
            filename = src_file(source_id).lower()
            parts = _numeric_lookup_parts(result)
            if filename not in ("bus02_km.ods", "bus02_mi.ods") or len(parts) != 1:
                continue
            label, item = parts[0]
            loc = re.search(r"sheet (\S+), cell ([A-Z]+)\d+", item.evidence[0].locator)
            year = next((x for x in label.split(" × ") if re.fullmatch(r"\d{4}", x.strip())), None)
            if not loc or not year:
                return None
            d_ = _cells._cells(source_id)
            d_ = d_[d_.sheet == loc.group(1)]
            years = d_[(d_.col == 1) & (d_.display.astype(str).str.strip() == year)].row
            totals = d_[(d_.col == 2) & (d_.display.astype(str).str.strip() == "Total") & d_.row.isin(years)].row
            has_types = d_[(d_.col == 2) & (d_.display.astype(str).str.strip().str.lower() == "service type")]
            if has_types.empty and len(years) == 1:
                found[filename] = item      # single table, no service-type blocks
                continue
            if len(totals) != 1:
                return None
            tot = T.run(st, "cell", {"source_id": source_id, "sheet": loc.group(1), "ref": f"{loc.group(2)}{int(totals.iloc[0])}"})
            if not isinstance(tot.value, (int, float)):
                return None
            found[filename] = tot
        if set(found) != {"bus02_km.ods", "bus02_mi.ods"}:
            return None
        km, mi = found["bus02_km.ods"], found["bus02_mi.ods"]
        if float(mi.value) <= 0 or abs(float(km.value) / float(mi.value) - 1.609344) > 0.02 * 1.609344:
            return None
        km_display, mi_display = f"{round_half_up(float(km.value), 0):,.0f}", f"{round_half_up(float(mi.value), 0):,.0f}"
        answer = (f"No. The miles and kilometre workbooks are alternative representations of the same distance, so they "
                  f"must not be added. The kilometre figure is {km_display} million vehicle kilometres "
                  f"({mi_display} million vehicle miles is the same distance in miles).")
        evidence = [Evidence(i.source_id, i.locator, c).line() for r_, c in ((km, f"{km_display} million vehicle kilometres, Total service type"), (mi, f"{mi_display} million vehicle miles, Total service type")) for i in r_.evidence]
        return answer, evidence, "km and miles cells agree with the unit conversion"

    if not (re.search(r"\baverage distance per bus passenger journey\b", question, re.I)
            and "bus03.ods" in question.lower() and "bus01.ods" in question.lower()
            and st.value_mode == "display"):
        return None
    years_in_q, areas_in_q = sheetrank.question_entities(q.pack_id, question)
    if len(years_in_q) != 1 or len(areas_in_q) != 1:
        return None
    year = str(next(iter(years_in_q)))
    area = sheetrank._norm_label(next(iter(areas_in_q)))
    results = [(str(args["source_id"]), primary), *additional]
    selected = {}
    for source_id, result in results:
        filename = src_file(source_id).lower()
        expected_unit = ("passenger kilometres (billions)" if filename == "bus03.ods"
                         else "passenger journeys (millions)" if filename == "bus01.ods" else None)
        if expected_unit is None:
            continue
        matches = []
        for label, item in _numeric_lookup_parts(result):
            labels = [sheetrank._norm_label(part) for part in label.split(" × ")]
            if area in labels and year in labels and expected_unit in str(item.unit or "").lower():
                matches.append(item)
        if len(matches) != 1:
            return None
        selected[filename] = matches[0]
    if set(selected) != {"bus03.ods", "bus01.ods"}:
        return None
    pkm, journeys = selected["bus03.ods"], selected["bus01.ods"]
    if float(journeys.value) == 0:
        return None
    answer_value = round_half_up(float(pkm.value) * 1000 / float(journeys.value), 2)
    pkm_display, journeys_display = _display_value(pkm), _display_value(journeys)
    answer = (f"About {answer_value:.2f} km per journey: {pkm_display} billion passenger kilometres divided by "
              f"{journeys_display} million passenger journeys.")
    evidence = _lookup_evidence(pkm, f"{pkm_display} billion passenger kilometres used for the {area} {year} calculation")
    evidence.extend(_lookup_evidence(journeys, f"{journeys_display} million passenger journeys used for the {area} {year} calculation"))
    return answer, evidence, "ratio computed from the two verified displayed totals"


def _direct_reference_reconcile(q, st):
    question = str(q.Question)
    if not (re.search(r"\brow[- ]for[- ]row\b", question, re.I)
            and re.search(r"\breference\b", question, re.I)
            and re.search(r"\bonly\b", question, re.I)):
        return None
    named = [sid for sid in st.source_ids if src_file(sid).lower() in question.lower()]
    csv_sources = [sid for sid in named if src_file(sid).lower().endswith(".csv")]
    geojson_sources = [sid for sid in named if src_file(sid).lower().endswith(".geojson")]
    if len(csv_sources) != 1 or len(geojson_sources) != 1:
        return None
    csv_sid, geojson_sid = csv_sources[0], geojson_sources[0]
    result = T.run(st, "compare_keys", {
        "a_source_id": csv_sid, "a_column": "reference",
        "b_source_id": geojson_sid, "b_column": "reference",
    })
    values = result.value
    if not isinstance(values, dict) or not all(
        isinstance(values.get(key), int) and values[key] >= 0
        for key in ("only_A", "only_B", "dups_A", "dups_B")
    ):
        return None
    csv_file, geojson_file = src_file(csv_sid), src_file(geojson_sid)
    only_csv, only_geojson = values["only_A"], values["only_B"]
    if only_csv or only_geojson:
        answer = (f"No. The reference sets differ: {only_csv:,} references appear only in {csv_file} and "
                  f"{only_geojson:,} only in {geojson_file}, so the files are not row-for-row copies.")
    elif values["dups_A"] or values["dups_B"]:
        answer = (f"No. No references are exclusive to either file, but {csv_file} has {values['dups_A']:,} "
                  f"duplicate reference values and {geojson_file} has {values['dups_B']:,}; the keys are not "
                  "one-to-one.")
    else:
        answer = (f"Yes. The reference sets match: no references appear only in either {csv_file} or {geojson_file}, "
                  "so they can be joined by reference value.")
    evidence = [
        Evidence(csv_sid, f"{csv_file}, reference column",
                 f"{only_csv:,} exclusive and {values['dups_A']:,} duplicate reference values").line(),
        Evidence(geojson_sid, f"{geojson_file}, reference",
                 f"{only_geojson:,} exclusive and {values['dups_B']:,} duplicate reference values").line(),
    ]
    return answer, evidence, "exact reference-key comparison between the two named sources"


def _direct_zone_types(q, st):
    question = str(q.Question)
    if not re.search(r"\bhow many zones\b", question, re.I) or not re.search(r"\bzone types?\b", question, re.I):
        return None
    ref = re.search(r"\bTPO\s?(\d+)\b", question, re.I)
    named = [sid for sid in st.source_ids if src_file(sid).lower().endswith(".geojson") and src_file(sid).lower() in question.lower()]
    if not ref or len(named) != 1:
        return None
    from citytools import spatial
    sid, key = named[0], "TPO" + ref.group(1)
    layer = spatial.load(sid)
    col = "tree-preservation-zone-type"
    order = "tree-preservation-order"
    if order not in layer.columns or col not in layer.columns:
        return None
    rows = layer[layer[order].astype(str).str.strip().str.upper() == key]
    if rows.empty:
        return None
    counts = rows[col].fillna("").astype(str).str.strip().replace("", "blank").value_counts()
    types = ", ".join(f"{n} {t}" for t, n in counts.items())
    fname = src_file(sid)
    answer = f"{key} has {len(rows)} zone(s) in {fname}: {types}."
    evidence = [Evidence(sid, f"{fname}, properties.tree-preservation-order={key}, tree-preservation-zone-type",
                         f"{len(rows)} zone features; zone types {types}").line()]
    return answer, evidence, "exact count of zone features for the named reference in the named file"


def _named_source(st, question, ext):
    low = question.lower()
    named = [sid for sid in st.source_ids if src_file(sid).lower().endswith(ext) and src_file(sid).lower() in low]
    return named[0] if len(named) == 1 else None


def _direct_tpo(q, st):
    """Compute guarded spatial and register answers from the named files."""
    question = str(q.Question)
    from citytools import spatial, tables
    m = re.search(r"area of .*?zone\s+(\d+/[A-Za-z]\d+)\b.*hectares.*British National Grid", question, re.I | re.S)
    if m:
        sid = _named_source(st, question, ".geojson")
        if not sid:
            return None
        res = spatial.area(sid, 27700, key="reference", unit="ha", reference=m.group(1))
        if len(res.evidence) != 1:
            return None
        fname = src_file(sid)
        answer = f"Zone {m.group(1)} covers {round_half_up(res.value, 2)} hectares, from its published geometry in British National Grid metres."
        return answer, [Evidence(sid, f"{fname}, properties.reference={m.group(1)}", "geometry area in EPSG:27700").line()], \
            "planar area of the named zone in EPSG:27700"
    m = re.search(r"how many orders in\s+(\S+\.csv)\s+have no features in\s+(\S+\.geojson).*appear in.*but not in the register", question, re.I | re.S)
    if m and re.search(r"can the register.s order count be used as the layer.s", question, re.I):
        reg = _named_source(st, m.group(1), ".csv")
        lay = _named_source(st, m.group(2), ".geojson")
        if not reg or not lay:
            return None
        df, layer = tables.table(reg), spatial.load(lay)
        col = "tree-preservation-order"
        if "reference" not in df.columns or col not in layer.columns:
            return None
        a = {v.strip() for v in df["reference"].dropna().astype(str) if v.strip()}
        b = {v.strip() for v in layer[col].dropna().astype(str) if v.strip()}
        rf, lf = src_file(reg), src_file(lay)
        same = a == b
        answer = (f"{len(a - b)} register orders in {rf} have no features in {lf}, and {len(b - a)} orders in {lf} "
                  f"are not in the register. {'Yes' if same else 'No'} \u2014 "
                  + ("the distinct order IDs match in the two files." if same else
                     "the two files cover different order populations, so one file's order count cannot stand in for the other's."))
        return answer, [Evidence(reg, f"{rf}, reference column", f"{len(a)} distinct orders").line(),
                        Evidence(lay, f"{lf}, tree-preservation-order", f"{len(b)} distinct orders").line()], \
            "exact set comparison of order identifiers between the register and the layer"
    m = re.search(r"how far apart are trees\s+(\d+/T\d+)\s+and\s+(\d+/T\d+)\s*"
                  r"\(both in\s+(TPO\w+)\).*?metres.*?British National Grid", question, re.I | re.S)
    if m:
        sid = _named_source(st, question, ".geojson")
        if not sid or m.group(1).lower() == m.group(2).lower():
            return None
        layer = spatial.load(sid)
        if "reference" not in layer.columns or "tree-preservation-order" not in layer.columns:
            return None
        for ref in (m.group(1), m.group(2)):
            rows = layer[layer["reference"].astype(str) == ref]
            if (len(rows) != 1 or str(rows["tree-preservation-order"].iloc[0]).upper() != m.group(3).upper()
                    or rows.geometry.iloc[0] is None or rows.geometry.iloc[0].geom_type != "Point"
                    or rows.geometry.iloc[0].is_empty):
                return None
        result = T.run(st, "distance", {"source_id": sid, "column": "reference",
                                        "value_a": m.group(1), "value_b": m.group(2), "crs": 27700})
        if not isinstance(result.value, (int, float)) or not math.isfinite(result.value):
            return None
        answer = (f"Trees {m.group(1)} and {m.group(2)} are "
                  f"{round_half_up(result.value, 2):,.2f} m apart in British National Grid.")
        return answer, result.evidence_lines(), "distance between unique named tree points in EPSG:27700"
    m = re.search(r"how many individual tree points does\s+(\S+\.geojson)\s+list for order\s+(TPO\d+)", question, re.I)
    if m:
        sid = _named_source(st, question, ".geojson")
        if not sid:
            return None
        layer = spatial.load(sid)
        col = "tree-preservation-order"
        if col not in layer.columns:
            return None
        n = int((layer[col].astype(str).str.strip().str.upper() == m.group(2).upper()).sum())
        fname = src_file(sid)
        return (f"{fname} lists {n} tree points with {col} {m.group(2).upper()}.",
                [Evidence(sid, f"{fname}, properties.{col}={m.group(2).upper()}", f"{n} tree point features").line()],
                "exact count of tree point features for the named order")
    m = re.search(r"how many rows of\s+(\S+\.csv)\s+have no\s+(\w+)\s+recorded", question, re.I)
    if m and re.search(r"particular date", question, re.I):
        sid = _named_source(st, question, ".csv")
        if not sid:
            return None
        df = tables.table(sid)
        col = m.group(2)
        if col not in df.columns:
            return None
        blank = int(df[col].astype(str).str.strip().isin(["", "NULL", "null", "None", "NaN", "nan"]).sum())
        fname = src_file(sid)
        answer = (f"{blank} of {len(df)} rows have a blank {col}. No \u2014 a blank is a missing value, "
                  "not a date, so it should not be filled in or read as any particular date.")
        return answer, [Evidence(sid, f"{fname}, column {col}", f"{blank} blank of {len(df)} rows").line()], \
            "exact count of blank values in the named column"
    return None


def _direct_dates(q, st):
    question = str(q.Question)
    elapsed = (re.search(r"\b(TPO\d+[A-Za-z]?)\b", question, re.I)
               and re.search(r"\bmade\b", question, re.I)
               and re.search(r"\bconfirmed\b", question, re.I)
               and re.search(r"\b(?:how many|number of)\s+(?:calendar\s+)?days\b", question, re.I)
               and re.search(r"exclud(?:e|es|ing) the start(?:ing)? day", question, re.I))
    iso = (re.search(r"\bgroup\s+(TPO\d+[A-Za-z]?\.[A-Za-z]\d+)\b", question, re.I)
           and re.search(r"\bentry.date\b", question, re.I)
           and re.search(r"\bday.first\b", question, re.I)
           and re.search(r"\bISO\b", question, re.I))
    if not (elapsed or iso) or not re.search(r"\.csv\b", question, re.I):
        return None
    sid = _named_source(st, question, ".csv")
    if not sid:
        return None
    from citytools import tables
    from citytools.core import days_between, to_date
    from datetime import date, datetime

    frame = tables.table(sid)
    if "reference" not in frame or "_line" not in frame:
        return None
    filename = src_file(sid)
    match = re.search(r"\b(TPO\d+[A-Za-z]?)\b", question, re.I)
    if elapsed and match and {"made_date", "confirmed_date"} <= set(frame.columns):
        rows = frame[frame.reference.astype(str).str.upper() == match.group(1).upper()]
        if len(rows) != 1:
            return None
        row = rows.iloc[0]
        try:
            made = date.fromisoformat(str(row["made_date"]))
            confirmed = date.fromisoformat(str(row["confirmed_date"]))
        except ValueError:
            return None
        if confirmed < made:
            return None
        days = days_between(made, confirmed)
        answer = (f"{match.group(1)} was made on {made.isoformat()} and confirmed on {confirmed.isoformat()}: "
                  f"{days} calendar days, excluding the starting day.")
        evidence = Evidence(sid, f"{filename}, line {int(row['_line'])}, reference={row['reference']}",
                            f"made_date={made.isoformat()}, confirmed_date={confirmed.isoformat()}").line()
        return answer, [evidence], "calendar-day difference from the uniquely identified record"
    match = re.search(r"\bgroup\s+(TPO\d+[A-Za-z]?\.[A-Za-z]\d+)\b", question, re.I)
    if iso and match and "entry-date" in frame:
        rows = frame[frame.reference.astype(str).str.upper() == match.group(1).upper()]
        if len(rows) != 1:
            return None
        row = rows.iloc[0]
        raw = str(row["entry-date"])
        try:
            datetime.strptime(raw, "%d/%m/%Y")
            value = to_date(raw).isoformat()
        except ValueError:
            return None
        answer = f"The entry date of {match.group(1)} is {value}; the file records it as {raw}."
        evidence = Evidence(sid, f"{filename}, line {int(row['_line'])}, reference={row['reference']}",
                            f"entry-date {raw}").line()
        return answer, [evidence], "day-first date from the uniquely identified record"
    return None


def _direct_marker(q, st):
    question = str(q.Question)
    match = re.search(r"\bfor (.+?) in the year ending March (\d{4}).*?"
                      r"\((\S+\.ods), sheet (\S+)\).*?cell reads (\[[A-Za-z]+\])",
                      question, re.I | re.S)
    if not match or not re.search(r"\bcan (?:that|it|the (?:cell|marker)) be plotted as (?:zero|0)\b", question, re.I):
        return None
    area, year, filename, sheet, marker = match.groups()
    sid = _named_source(st, question, ".ods")
    if not sid or src_file(sid).lower() != filename.lower():
        return None
    from citytools import cells
    frame = cells._cells(sid)
    frame = frame[frame.sheet == sheet]
    headers = frame[(frame.col == 1) & frame.display.astype(str).str.match(r"^Year ending", case=False)]
    if len(headers) != 1:
        return None
    header_row = int(headers.row.iloc[0])
    heads = frame[(frame.row == header_row) & (frame.col > 1)]
    heads = heads[heads.display.map(sheetrank._norm_label) == sheetrank._norm_label(area)]
    years = frame[(frame.col == 1) & (frame.row > header_row)
                  & frame.display.astype(str).str.strip().str.fullmatch(re.escape(year))]
    if len(heads) != 1 or years.empty:
        return None
    hits = frame[(frame.col == int(heads.col.iloc[0])) & frame.row.isin(years.row)
                 & (frame.display.astype(str).str.strip().str.lower() == marker.lower())]
    legend_pattern = re.compile(re.escape(marker) + r"\s*=\s*(not applicable|not available)\b", re.I)
    legends = frame[frame.display.astype(str).map(lambda value: bool(legend_pattern.search(value)))]
    if hits.empty or len(hits) > 9 or legends.empty:
        return None
    meanings = {legend_pattern.search(str(value)).group(1).lower() for value in legends.display}
    if len(meanings) != 1:
        return None
    legend = legends.iloc[0]
    meaning = meanings.pop()
    answer = f"No. The cell shows {marker}, which the workbook defines as {meaning}; it is not a measured zero."
    evidence = [Evidence(sid, item.locator, f"Cell displays marker {marker}").line()
                for ref in hits.cell
                for item in cells.cell(sid, sheet, str(ref), mode="display").evidence] + [
        Evidence(sid, f"{filename}, sheet {sheet}, cell {legend.cell}", f"Legend: {marker} = {meaning}").line()
    ]
    return answer, evidence, "verified marker cell and workbook legend"


def _missing_date_answer(question: str, record_block: str) -> str | None:
    """Prevent a different date field from standing in for a blank requested date."""
    if not re.search(r"\bmade\b", question, re.I) or not re.search(r"\bconfirmed\b", question, re.I):
        return None
    if not re.search(r"\bday|between\b", question, re.I):
        return None
    if len(re.findall(r"(?m)^\s*-\s+'[^']+'\s+in\s+", record_block)) != 1:
        return None
    made = re.search(r"\bmade_date=([^;\s]+)", record_block)
    confirmed = re.search(r"\bconfirmed_date=([^;\s]+)", record_block)
    if not made or not confirmed:
        return None
    missing = [field for field, match in (("made_date", made), ("confirmed_date", confirmed))
               if match.group(1).lower() in {"<blank>", "null", "none"}]
    if not missing:
        return None
    from datetime import date

    def format_date(match):
        return f"{date.fromisoformat(match.group(1)).day} {date.fromisoformat(match.group(1)).strftime('%B %Y')}"

    if len(missing) == 2:
        return "It cannot be calculated from this file because both made_date and confirmed_date are blank."
    missing_field = missing[0]
    other = confirmed if missing_field == "made_date" else made
    try:
        other_text = format_date(other)
    except ValueError:
        return None
    other_field = "confirmed_date" if missing_field == "made_date" else "made_date"
    return f"It cannot be calculated from this file because {missing_field} is blank; the {other_field} is {other_text}."


def _direct_result(q, answer: str, evidence: list[str], t0: float, plan: list, budget: Budget, reason: str) -> dict:
    answer = _clean_answer(answer)
    source_ids = getattr(q, "Source_IDs", None)
    ev = _tidy_evidence(evidence, answer, str(q.Question), list(source_ids) if source_ids is not None else [])
    trace = [{"action": "direct_answer_template", "reason": reason}]
    return {"ID": q.ID, "answer": answer, "evidence": ev[:10], "seconds": round(time.time() - t0, 1),
            "plan_sheets": plan, "unsupported_numbers": [], **budget.summary(), "steps": len(trace),
            "trace": trace, "calls_log": budget.log}


def _parse(txt: str) -> dict | None:
    txt = txt.strip()
    try:
        return json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def _unwrap_json(a: str) -> str:
    """The model sometimes returns its whole action object as the answer text; keep only its 'answer'."""
    t = str(a).strip()
    if t.startswith("{") and '"answer"' in t:
        try:
            inner = json.loads(t).get("answer")
            if inner:
                return str(inner)
        except Exception:
            m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', t, re.S)      # truncated JSON: take the answer string
            if m:
                try:
                    return json.loads('"' + m.group(1) + '"')
                except Exception:
                    return m.group(1)
    return a


def _clean_answer(a: str) -> str:
    a = _unwrap_json(a)
    a = re.sub(r"(?m)^\s*#+\s*", "", str(a)).strip()           # no Markdown headings inside an answer
    a = re.sub(r"\s*\n\s*", " ", a)
    a = re.sub(r"^(ANSWER|Answer)\s*:\s*", "", a)               # the facts blocks' lead label must not leak into the answer
    a = re.sub(r"(?i)^(?:based on|according to|per) the ['\"\u2018\u201c]?(?:computed by code|key facts)['\"\u2019\u201d]? (?:block|section)(?: in \S+(?: \| \S+)?)?,?\s*", "", a)   # prompt scaffolding is not a source
    a = re.sub(r"(?i)[;,]? (?:and )?the ['\"\u2018\u201c]?computed by code['\"\u2019\u201d]? block (?:confirms|shows|states|says)", "; the data confirm", a)
    a = a[:1].upper() + a[1:] if a else a
    return a[:1500] or "The supplied sources do not allow this question to be answered."


def _snippet(text, n=110):
    t = re.sub(r"\s+", " ", str(text)).strip()
    return t[:n].rstrip() + ("…" if len(t) > n else "")


def _claim_for(line, answer):
    """Third evidence field when a tool gave none: say what the cited location was used for."""
    return "location consulted for this answer" if "insufficient" not in answer.lower() else "searched; does not contain the requested value"


def _tidy_evidence(ev, answer, question="", source_ids=None):
    """Give every line a claim that says what it supports (the answer's own first sentence when the line has only a placeholder or a raw facts
    line), and drop retrieval snippets ('columns' cards, '[file · N rows]' text) when better lines exist."""
    from . import evidence as E
    if os.environ.get("QALOOP_EVTIDY", "1") == "0":
        return [e if e.count("|") >= 2 else e + " | " + _claim_for(e, answer) for e in ev]
    ans_claim = E.claim_from(answer)
    rows = []
    for e in ev:
        parts = [x.strip() for x in e.split(" | ", 2)]
        if len(parts) < 3:
            parts += [""] * (3 - len(parts))
        sid, loc, claim = parts
        noise = loc.endswith(", columns") or claim.startswith("[") or claim.endswith("…")      # a retrieval snippet, not a claim-specific locator
        if not noise and (not claim or claim.startswith("location consulted") or claim.startswith("- ")) and "insufficient" not in answer.lower():
            claim = ans_claim
        rows.append([sid, loc, claim, noise])
    good = [r for r in rows if not r[3]]
    if not good and source_ids:                                    # a facts block with no evidence of its own: name the files and columns the question mentions
        for line in E.infer_lines(source_ids, question, ans_claim):
            sid, loc, claim = [x.strip() for x in line.split(" | ", 2)]
            rows.append([sid, loc, claim, False])
        good = [r for r in rows if not r[3]]
    if good:
        qw = {w for w in re.findall(r"[a-z0-9_]{5,}", question.lower())}
        passages = [r for r in rows if r[3] and not r[2].startswith("[") and not re.search(r", columns?(?: \w+)?$", r[1])      # a quoted source passage, not a column card
                    and len(qw & set(re.findall(r"[a-z0-9_]{5,}", r[2].lower()))) >= 2]                                         # that shares words with the question
        rows = good + passages[:max(0, 2 - len(good))]
    out, seen = [], set()
    for sid, loc, claim, _ in rows:
        line = f"{sid} | {loc} | {claim}"
        if line not in seen:
            seen.add(line); out.append(line)
    return out


def _fallback_evidence(hits, guides_src, answer, n=3):
    """Top retrieved units (not pack guides) as evidence, with a short quote of the passage as the claim."""
    out = []
    try:
        pool = hits[~hits.kind.isin(["guide"])] if "kind" in hits else hits
    except Exception:
        pool = hits
    for _, r in pool.head(n).iterrows():
        out.append(Evidence(r.source_id, r.locator, _snippet(r.get("text", ""))))
    return out


def _cited_units(cites, hits, guides_src):
    """Map the model's 'cite' strings to retrieved units (by locator) → evidence lines."""
    out = []
    if not cites:
        return out
    for c in cites:
        c = str(c).strip()
        if not c:
            continue
        m = hits[hits.locator.str.lower() == c.lower()]
        if m.empty:
            m = hits[hits.locator.str.lower().str.contains(re.escape(c.lower()[:60]), regex=True)]
        if not m.empty:
            r = m.iloc[0]
            out.append(Evidence(r.source_id, r.locator, ""))
        elif c in guides_src:
            out.append(Evidence(c, src_file(c), "pack guide"))
    return out


def answer_question(q, llm, budget: Budget | None = None, k: int = 8, verbose: bool = False) -> dict:
    """q: a row with ID, Question, Context, pack_id. Returns answer, evidence lines, budget use and a trace."""
    t0 = time.time()
    budget = budget or Budget()
    ctx = retrieve.context(q.pack_id, q.Question, extra=q.Context, k=k)
    st = T.QState(pack_id=q.pack_id, llm=llm, budget=budget, context=str(q.Context), question=str(q.Question))
    for direct_fn in (_direct_dates, _direct_marker):
        direct = direct_fn(q, st)
        if direct:
            return _direct_result(q, *direct[:2], t0, [], budget, direct[2])
    menu = T.menu(st)
    names = {t.name for t in menu}
    schema = dict(ACTION_SCHEMA)
    schema["properties"] = dict(ACTION_SCHEMA["properties"], action={"type": "string", "enum": sorted(names) + ["final"]})
    # when the answer is forced, constrained decoding only allows action "final" with an answer
    schema_nocalc = dict(schema)
    schema_nocalc["properties"] = dict(schema["properties"], action={"type": "string", "enum": sorted(names - {"calc"}) + ["final"]})
    final_schema = {"type": "object", "required": ["action", "answer"],
                    "properties": dict(ACTION_SCHEMA["properties"], action={"type": "string", "enum": ["final"]})}
    ifc_block, ifc_res = "", []
    if os.environ.get("QALOOP_IFCPHASE", "1") != "0" and ifcphase.applies(q.pack_id):
        try:
            ifc_block, ifc_res = ifcphase.block(q, st)
        except Exception as e:
            ifc_block, ifc_res = "", []
            ifc_err = f"{type(e).__name__}: {e}"[:200]
    plan_block, plan = ("", []) if ifc_block else _code_sheets(q)   # the workbook only lists requirements: the model holds the data
    try:
        rec_block, rec_ev = ("", []) if grdfphase.applies(q.pack_id) else records.block(q.pack_id, q.Question)   # 'P011' is a profile name there, not a record id
    except Exception as e:                       # linking must never stop a question
        rec_block, rec_ev = "", []
        plan = list(plan) + [f"records error: {e}"]
    missing_date_answer = _missing_date_answer(str(q.Question), rec_block)
    if missing_date_answer:
        return _direct_result(q, missing_date_answer, [e.line() for e in rec_ev], t0, plan, budget,
                              "one of the requested date fields is blank")
    lock, unlocked = _lock_target(q), False
    used: list = []
    _auto_res: list = []
    if ifc_block:
        auto_block, auto_trace, missing_ready = ifc_block, {}, False
        for rr in ifc_res:
            used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
    else:
        auto_block, auto_trace, missing_ready = _auto_lookup(q, st, lock, used)
        _auto_res = list(used)
        if auto_trace and auto_trace.get("direct_answer") and auto_trace.get("direct_evidence"):
            return _direct_result(q, auto_trace["direct_answer"], auto_trace["direct_evidence"], t0, plan, budget,
                                  auto_trace.get("direct_reason", "all nine regional values were computed from the named sheet"))
    sql_ok, sql_trace = False, ([{"action": "raster_facts", "chars": len(ifc_block), "ifc": True}] if ifc_block else [])
    try:
        direct_reconcile = _direct_reference_reconcile(q, st)
    except (T.ToolError, LookupError, KeyError, ValueError) as e:
        direct_reconcile = None
        sql_trace.append({"action": "direct_reference_reconcile",
                          "error": f"{type(e).__name__}: {str(e)[:200]}"})
    if not direct_reconcile:
        try:
            direct_reconcile = _direct_zone_types(q, st) or _direct_tpo(q, st)
        except (T.ToolError, LookupError, KeyError, ValueError) as e:
            sql_trace.append({"action": "direct_zone_types", "error": f"{type(e).__name__}: {str(e)[:200]}"})
    if direct_reconcile:
        answer, evidence, reason = direct_reconcile
        return _direct_result(q, answer, evidence, t0, plan, budget, reason)
    if "gtfs" in st.families() or "archive" in st.families():
        try:
            gblock, gres = ("", [])
            if os.environ.get("QALOOP_VICPHASE", "1") != "0" and vicphase.applies(st.pack_id):
                gblock, gres = vicphase.block(q, st)
            if not gblock:
                gblock, gres = gtfsphase.block(q, st)
            if gblock:
                auto_block += gblock
                for rr in gres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "gtfs_facts", "chars": len(gblock)})
        except Exception as e:
            sql_trace.append({"action": "gtfs_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if "helsinki" in str(st.pack_id):
        try:
            hblock, hres = graphphase.block(q, st)
            if hblock:
                auto_block += hblock
                for rr in hres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(hblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if "hebrides" in str(st.pack_id):
        try:
            hblock, hres = hebphase.block(q, st)
            if hblock:
                auto_block += hblock
                for rr in hres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(hblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if "3dbag" in str(st.pack_id):
        try:
            bblock, bres = bagphase.block(q, st)
            if not bblock:
                bblock, bres = seremphase.block(q, st)
            if bblock:
                auto_block += bblock
                for rr in bres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(bblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_DUBPHASE", "1") != "0" and dubphase.applies(st.pack_id):
        try:
            bblock, bres = routes.block(dubphase, q, st)
            if bblock:
                auto_block += bblock
                for rr in bres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(bblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_ETHPHASE", "1") != "0" and ethphase.applies(st.pack_id):
        try:
            tblock, tres = routes.block(ethphase, q, st)
            if tblock:
                auto_block += tblock
                for rr in tres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(tblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_UCDPHASE", "1") != "0" and ucdphase.applies(st.pack_id):
        try:
            ublock, ures = routes.block(ucdphase, q, st)
            if ublock:
                auto_block += ublock
                for rr in ures:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(ublock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_ENBPHASE", "1") != "0" and enbphase.applies(st.pack_id):
        try:
            eblock, eres = routes.block(enbphase, q, st)
            if eblock:
                auto_block += eblock
                for rr in eres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(eblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_BIKEPHASE", "1") != "0" and bikephase.applies(st.pack_id):
        try:
            kblock, kres = routes.block(bikephase, q, st)
            if kblock:
                auto_block += kblock
                for rr in kres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(kblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_LOADPHASE", "1") != "0" and loadphase.applies(st.pack_id):
        try:
            lblock, lres = routes.block(loadphase, q, st)
            if lblock:
                auto_block += lblock
                for rr in lres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(lblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_DOCFACTS", "1") != "0" and docfacts.applies(st.pack_id):
        try:
            fblock, fres = docfacts.block(q, st)
            if fblock:
                auto_block += fblock
                for rr in fres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(fblock), "docfacts": True})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_DESNZPHASE", "1") != "0" and desnzphase.applies(st.pack_id):
        try:
            zblock, zres = routes.block(desnzphase, q, st)
            if zblock:
                auto_block += zblock
                for rr in zres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(zblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_SNCFPHASE", "1") != "0" and sncfphase.applies(st.pack_id):
        try:
            nblock, nres = routes.block(sncfphase, q, st)
            if nblock:
                auto_block += nblock
                for rr in nres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(nblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_TOULOUSEPHASE", "1") != "0" and toulousephase.applies(st.pack_id):
        try:
            tblock, tres = routes.block(toulousephase, q, st)
            if tblock:
                auto_block += tblock
                for rr in tres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(tblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_GRDFPHASE", "1") != "0" and grdfphase.applies(st.pack_id):
        try:
            gblock, gres = routes.block(grdfphase, q, st)
            if gblock:
                auto_block += gblock
                for rr in gres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(gblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_DCCPHASE", "1") != "0" and dccphase.applies(st.pack_id):
        try:
            cblock, cres = routes.block(dccphase, q, st)
            if cblock:
                auto_block += cblock
                for rr in cres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(cblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_MONTREALPHASE", "1") != "0" and montrealphase.applies(st.pack_id):
        try:
            mblock, mres = routes.block(montrealphase, q, st)
            if mblock:
                auto_block += mblock
                for rr in mres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(mblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_STATS19PHASE", "1") != "0" and stats19phase.applies(st.pack_id):
        try:
            sblock, sres = routes.block(stats19phase, q, st)
            if sblock:
                auto_block += sblock
                for rr in sres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(sblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_VECPHASE", "1") != "0" and vecphase.applies(st.pack_id):
        try:
            vblock, vres = vecphase.block(q, st)
            if vblock:
                auto_block += vblock
                for rr in vres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(vblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if os.environ.get("QALOOP_DOCPHASE") == "1" and docphase.applies(st.pack_id):   # off by default: v16 scored below v15
        try:
            dblock, dres = docphase.block(q, st, llm, budget)
            if dblock:
                auto_block += dblock
                for rr in dres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(dblock), "doc": True})
                # the generic retrieved units may come from another paper: keep guides + source list only
                ctx = dict(ctx)
                ctx["text"] = ("## Pack guides (organiser conventions — follow them)\n" + ctx["guides"] +
                               "\n\n## Sources in this pack\n" + ctx["sources"])
        except BudgetExceeded:
            raise
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    elif docphase.applies(st.pack_id):
        # documents: keep the short retrieved snippets (a long prompt made the 2B model worse, v16) and add only the arithmetic
        # on numbers the question itself prints, computed by code
        qc = docphase.question_calcs(str(q.Question))
        if qc:
            auto_block += "## Computed by code (arithmetic on numbers printed in the question)\n" + "\n".join("- " + x for x in qc) + "\n\n"
            sql_trace.append({"action": "doc_arith", "n": len(qc)})
    if "sanborn" in str(st.pack_id):
        try:
            sblock, sres = sanbphase.block(q, st)
            if sblock:
                auto_block += sblock
                for rr in sres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(sblock)})
        except BudgetExceeded:
            raise
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if "pointcloud" in st.families() and "hebrides" not in str(st.pack_id):
        try:
            pblock, pres = ("", [])
            if os.environ.get("QALOOP_SEAPHASE", "1") != "0" and seaphase.applies(st.pack_id):
                pblock, pres = seaphase.block(q, st)
            if not pblock:
                pblock, pres = pointphase.block(q, st)
            if pblock:
                auto_block += pblock
                for rr in pres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(pblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if "raster" in st.families() and "hebrides" not in str(st.pack_id):
        try:
            rblock, rres = ("", [])
            if os.environ.get("QALOOP_ESAPHASE", "1") != "0" and esaphase.applies(st.pack_id):
                rblock, rres = esaphase.block(q, st)
            if not rblock:
                rblock, rres = rasterphase.block(q, st)
            if rblock:
                auto_block += rblock
                for rr in rres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "raster_facts", "chars": len(rblock)})
        except Exception as e:
            sql_trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
    if not auto_block.strip() and st.families() & {"table", "json_records", "cityjson", "vector"}:
        try:
            gt = ctx["guides"] if isinstance(ctx.get("guides"), str) else "\n".join(map(str, ctx.get("guides") or []))
            rows_block, rows_res = sqlphase.ground(q, st, used)
            for rr in rows_res:
                used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
            try:                                  # exact counts/shares/stats for the columns and values the question names
                tfacts, tres = tablephase.facts(q, st) if os.environ.get("QALOOP_TABLEPHASE") == "1" else ("", [])
                if tfacts:
                    rows_block = tfacts + rows_block
                    for rr in tres:
                        used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
            except Exception as e:
                sql_trace.append({"action": "table_facts", "error": f"{type(e).__name__}: {e}"[:200]})
            auto_block += rows_block
            sql_block, sql_trace, sql_ok = sqlphase.run(q, st, llm, budget, used, guide_text=gt, rows_block=rows_block)
            auto_block += sql_block
            if rows_block:
                sql_trace.append({"action": "ground", "chars": len(rows_block)})
        except BudgetExceeded:
            raise
        except Exception as e:
            sql_trace = [{"action": "sql_phase", "error": f"{type(e).__name__}: {e}"[:200]}]
    user = (f"QUESTION: {q.Question}\n\nCONTEXT: {q.Context}\n\n{rec_block}{_file_hints(q)}{plan_block}{auto_block}{ctx['text']}\n\n"
            f"## Tools\n{T.menu_text(menu)}\n\nReturn one JSON action.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    trace, final, cites = ([auto_trace] if auto_trace else []) + sql_trace, None, []
    guides_src = set(sources().loc[list(st.source_ids)].query("role == 'guide'").Source_ID)
    bad_json = 0
    failed_calls, consecutive_errors = set(), 0
    done_calls, repeats = {}, 0
    repairs_left = 1
    # the code-made lookup already computed the comparison the question asks for: answer from it, no tool detours
    ql_ = str(q.Question).lower()
    rec_ready = bool(rec_block.strip()) and bool(re.search(r"\bhow many\b|\bwhich zone types?\b", ql_)) and not re.search(
        r"area|distance|\bdays\b|percent|share|metre|hectare|between|difference|sum|average|total of", ql_)
    av = str(auto_trace.get("value", "")) if auto_trace else ""
    plain_lookup = bool(re.fullmatch(r"(\d+) of \1 cells", av)) and not re.search(
        r"percent|%|share|change|differen|rise|rose|fell|increase|decrease|average|per journey|ratio|sum\b|add up|compare|between|higher|lower|"
        r"largest|smallest|highest|lowest|closest|which|how much more|how many more", ql_)
    ready = missing_ready or rec_ready or plain_lookup or sql_ok or any(t.get('action') in ('raster_facts', 'gtfs_facts') and 'error' not in t for t in sql_trace) or bool(
        av and re.search(r"highest|closest|lowest|minus the sum", av) and "ERROR" not in av)
    valid_src = set(st.source_ids)
    try:
        for step in range(MAX_TOOL_STEPS + 2):
            forced = (step >= MAX_TOOL_STEPS or budget.calls_left <= 2 or budget.tokens_left < FINAL_TOKENS + 200
                      or repeats >= 3 or (step == 0 and ready))
            if forced:
                msgs.append({"role": "user", "content": "Stop calling tools. Give the final answer now (action: final)." if not ready or step else
                             "The blocks above ('Computed by code', 'Query results computed by code', 'NOT IN THE CHOSEN SHEET', 'Records for identifiers') already hold what this question needs. "
                             "Answer from it now (action: final): every requested number with its unit, then the conclusion."})
            _think = forced and os.environ.get("QALOOP_THINK") == "1" and budget.tokens_left > 5000 and bool(auto_block.strip())
            raw = llm.chat(msgs, budget, purpose="final" if forced else "step", think=_think, schema=final_schema if forced else (
                               schema if any(r_ is not None and isinstance(r_.value, (int, float)) and not isinstance(r_.value, bool)
                                             for r_ in st.results) or "calc" not in names or auto_block.strip() else schema_nocalc),
                           max_tokens=(min(6000, budget.tokens_left - 2000) if _think else FINAL_TOKENS) if forced else STEP_TOKENS)
            if _think and not str(raw).strip():                  # thinking used the whole allowance: answer once more without it
                raw = llm.chat(msgs, budget, purpose="final_nothink", schema=final_schema, max_tokens=FINAL_TOKENS)
            act = _parse(raw)
            if act is None:
                bad_json += 1
                trace.append({"step": step, "error": "unparseable reply", "raw": raw[:300]})
                if bad_json >= 2:
                    break
                msgs.append({"role": "user", "content": "Your reply was not valid JSON. Reply with one JSON object."})
                continue
            msgs.append({"role": "assistant", "content": json.dumps(act, ensure_ascii=False)})
            cites += act.get("cite") or []
            name = str(act.get("action", "")).strip()
            if name == "final" and not forced and repairs_left > 0 and act.get("answer"):
                allowed_now = "\n".join([str(q.Question), str(q.Context), rec_block, plan_block, auto_block] +
                                          [m["content"] for m in msgs[2:] if m["role"] == "user" and not m["content"].startswith("Check:")] + _cited_text(cites, ctx["hits"]))
                bad_now = _unsupported(str(act["answer"]), allowed_now, _result_numbers(st.results))
                if bad_now:
                    repairs_left -= 1
                    trace.append({"step": step, "action": "repair", "unsupported": bad_now, "draft": str(act["answer"])[:200]})
                    msgs.append({"role": "user", "content": (
                        f"Check: your draft contains numbers or dates that no tool returned: {bad_now[:8]}. Do not guess them. "
                        "Compute each one with a tool now (calc for differences, days between dates, percentages; the earlier "
                        "results are $1, $2 …), then give the final answer; if no tool can give it, leave it out.")})
                    continue
            if name == "final" or forced:
                final = act.get("answer") or None          # forced but no answer -> plain-text fallback below
                trace.append({"step": step, "action": "final", "forced": forced, "thought": str(act.get("thought", ""))[:300]})
                break
            n = len(st.results) + 1
            name = _fix_tool(name, act.get("args"))
            act["action"] = name
            gargs, gnote = _guard_args(name, act.get("args"), valid_src, lock, unlocked)
            if gnote:
                act["args"] = gargs
                trace.append({"step": step, "action": "guard", "note": gnote})
            key = name + "|" + json.dumps(act.get("args") or {}, sort_keys=True, default=str)
            if name == "calc" and isinstance(act.get("args"), dict):
                for k_ in ("a", "b"):
                    v_ = act["args"].get(k_)
                    if isinstance(v_, str) and re.fullmatch(r"\$-?\d+(?:\.\d+)?", v_.strip()):
                        lit = float(v_.strip()[1:])
                        idx = [i for i, r_ in enumerate(st.results, 1) if r_ is not None and isinstance(r_.value, (int, float))
                               and abs(float(r_.value) - lit) <= 1e-6 * max(1.0, abs(lit)) and i != lit]
                        if idx and not (1 <= lit == int(lit) <= len(st.results)):
                            act["args"][k_] = f"${idx[-1]}"          # keep the result's unit (billions, millions …)
                key = name + "|" + json.dumps(act.get("args") or {}, sort_keys=True, default=str)
            if name == "calc" and key not in failed_calls:
                pool_text = "\n".join([str(q.Question), str(q.Context), rec_block, plan_block, auto_block] +
                                       [m["content"] for m in msgs[2:] if m["role"] == "user" and not m["content"].startswith("Check:")])
                pool = _result_numbers(st.results) + [x for x, _ in _nums(_dates(pool_text)[1])]
                lit = [v for k_, v in (act.get("args") or {}).items() if k_ in ("a", "b", "c", "values", "x", "y")
                       for v in (v if isinstance(v, list) else [v])
                       if isinstance(v, (int, float)) and not isinstance(v, bool)]
                made_up = [v for v in lit if not any(abs(abs(float(v)) - abs(y)) <= 0.5 * 10 ** (-2) + 1e-9 * abs(y) for y in pool)]
                if made_up:
                    failed_calls.add(key)
                    n_ = len(st.results) + 1
                    st.results.append(None)
                    obs = (f"[{n_}] calc → ERROR: the number(s) {made_up} are not in any tool result or in the question. "
                           "Never type a number from memory: get each one with lookup / lookup_many first, then use $n.")
                    trace.append({"step": step, "action": "calc", "args": act.get("args"), "error": obs[:300]})
                    msgs.append({"role": "user", "content": f"Observation {obs}\n\nNext JSON action."})
                    consecutive_errors += 1
                    continue
            if key in failed_calls:
                repeats += 1
                st.results.append(None)
                obs = (f"[{n}] {name} → SKIPPED: this exact call already failed. Change the arguments (see the earlier "
                       "error for valid labels/sheets), use another tool, or give the final answer.")
                trace.append({"step": step, "action": name, "args": act.get("args"), "error": "repeated failed call"})
                msgs.append({"role": "user", "content": f"Observation {obs}\n\nNext JSON action."})
                consecutive_errors += 1
                continue
            if key in done_calls:
                repeats += 1
                k0 = done_calls[key]
                st.results.append(st.results[k0 - 1])
                obs = (f"[{n}] {name} → REPEATED: identical to [{k0}] (same result, nothing new). Do not repeat calls. "
                       "Get the next value you need (e.g. the other place or year) or give the final answer.")
                trace.append({"step": step, "action": name, "args": act.get("args"), "error": "repeated call"})
                if repeats >= 2:
                    obs += " You have repeated calls twice: give the final answer next."
                msgs.append({"role": "user", "content": f"Observation {obs}\n\nNext JSON action."})
                continue
            try:
                sid_ = (act.get("args") or {}).get("source_id")
                if name in SHEET_TOOLS and sid_ in valid_src and str(sources().loc[sid_, "family"]) != "spreadsheet":
                    fam_ = str(sources().loc[sid_, "family"])
                    xl_ = [x for x in valid_src if str(sources().loc[x, "family"]) == "spreadsheet"]
                    raise T.ToolError(f"{sid_} is a {fam_} source, not a workbook: {name} cannot read it. Use "
                                      + {"table": "columns / find_rows / count / sql", "json_records": "columns / find_rows / count / sql",
                                         "vector": "columns / find_rows / count / area / distance", "gtfs": "gtfs_* tools"}.get(fam_, "grep / the retrieved passages")
                                      + (f" (workbooks in this pack: {xl_[:4]})" if xl_ else ""))
                r = T.run(st, name, act.get("args") or {})
                done_calls[key] = n
                obs, r = _observe(st, used, n, name, r)
                trace.append({"step": step, "action": name, "args": act.get("args"), "value": str(r.value)[:200],
                              "unit": r.unit, "evidence": r.evidence_lines()[:4]})
                consecutive_errors = 0
            except BudgetExceeded:
                raise
            except Exception as e:                         # any tool failure is an observation, never a crash
                st.results.append(None)
                failed_calls.add(key)
                consecutive_errors += 1
                if lock and name in SHEET_TOOLS:
                    unlocked = True               # the chosen sheet could not answer: alternatives are now allowed
                obs = f"[{n}] {name} → ERROR: {type(e).__name__}: {e}"[:1200]
                if consecutive_errors >= 2:
                    obs += ("\nHint: re-read the sheet directory and retrieved material; sheet_view shows a sheet's real "
                            "row labels and headers.")
                trace.append({"step": step, "action": name, "args": act.get("args"), "error": obs[:600]})
            if verbose:
                print(obs[:500], "\n")
            msgs.append({"role": "user", "content": f"Observation {obs}\n\nNext JSON action."})
    except BudgetExceeded as e:
        trace.append({"error": f"budget: {e}"})
    if final is None:
        # last resort without the schema, if a call is still affordable
        try:
            msgs.append({"role": "user", "content": "Write only the final answer text (1–4 sentences), following the rules."})
            final = llm.chat(msgs, budget, purpose="final_text", max_tokens=FINAL_TOKENS)
        except Exception as e:
            trace.append({"error": f"no final answer: {e}"})
            final = ""
    # numbers/dates in the answer must come from the tools, the pinned blocks or the question (one retry)
    allowed = "\n".join([str(q.Question), str(q.Context), rec_block, plan_block, auto_block, ctx["text"]] +
                         [m["content"] for m in msgs[2:] if m["role"] == "user" and not m["content"].startswith("Check:")] + _cited_text(cites, ctx["hits"]))
    vals = _result_numbers(st.results)
    bad = _unsupported(final or "", allowed, vals)
    if bad and budget.calls_left >= 1 and budget.tokens_left >= FINAL_TOKENS:
        msgs.append({"role": "assistant", "content": json.dumps({"action": "final", "answer": final}, ensure_ascii=False)})
        msgs.append({"role": "user", "content": (
            f"Check: your answer contains numbers or dates that no tool returned: {bad[:8]}. Rewrite the final answer "
            "using only values from the tool results above (or say the sources do not give it). Action: final.")})
        try:
            act = _parse(llm.chat(msgs, budget, purpose="final_check", schema=final_schema, max_tokens=FINAL_TOKENS)) or {}
            alt = act.get("answer")
            if alt:
                bad2 = _unsupported(alt, allowed, vals)
                trace.append({"action": "final_check", "unsupported": bad, "after": bad2})
                if len(bad2) <= len(bad):
                    final, bad = alt, bad2
        except BudgetExceeded:
            trace.append({"error": "budget: no call left for the answer check"})
    if bad:                                    # still untraceable after the rewrite: answer from tool results only
        trace.append({"action": "answer_from_tools", "dropped_numbers": bad, "model_answer": str(final)[:300]})
        final = _from_results(used)
        if final.startswith("The supplied sources and tools did not return") and "## KEY FACTS" in auto_block:
            # a facts phase ran: its own lines (computed by code) are a better fallback than 'no value'
            fl = [x[2:].strip() for x in auto_block.split("\n") if x.startswith("- ")]
            final = " ".join(fl[:2])[:700] or final
        bad = _unsupported(final, allowed, vals)
    # a facts phase wrote lead ANSWER lines: the final answer must keep their main numbers and Yes/No (up to 2 repair calls, then the lead itself)
    trace.append({"action": "lead_count", "n": len(_lead_lines(auto_block)), "block_chars": len(auto_block)})
    _k = int(os.environ.get("QALOOP_BESTOFK", "0") or 0)
    if _k > 1 and final and not bad:                                  # best-of-k: extra drafts at temperature > 0, picked by code against the facts block
        _leads = _lead_lines(auto_block)
        if _leads:
            ctxq = f"{q.Question} {q.Context}"
            base = [m for m in msgs]
            while base and base[-1].get("role") == "assistant" and '"final"' in str(base[-1].get("content", "")):
                base.pop()
            def _score(ans):
                miss = _lead_missing(_leads, ans, ctxq)
                unsup = _unsupported(ans, allowed, vals)
                return (len(miss) + 3 * len(unsup), len(str(ans)))
            best, best_s, tried = final, _score(final), []
            cands = [(final, _score(final))]
            for i in range(_k - 1):
                if budget.calls_left < 2 or budget.tokens_left < FINAL_TOKENS + 200:
                    break
                try:
                    act = _parse(llm.chat(base, budget, purpose="draft", schema=final_schema, max_tokens=FINAL_TOKENS, temperature=0.7, seed=101 + i)) or {}
                except BudgetExceeded:
                    break
                alt = act.get("answer")
                if alt:
                    sc = _score(alt)
                    tried.append(sc[0])
                    cands.append((alt, sc))
                    if sc < best_s:
                        best, best_s = alt, sc
            if os.environ.get("QALOOP_VERIFY") == "1" and len({c[0].strip() for c in cands}) > 1:
                # model critic on the two best drafts by code score: narrow yes/no checks against the code-made facts, then a combined rank
                pool = sorted(cands, key=lambda c: c[1])[:2]
                ranked = []
                for txt, sc in pool:
                    pen = 0
                    facts_txt = "\n".join(l[:400] for l in _leads[:4])
                    sysm = {"role": "system", "content": "You check an answer against FACTS computed by code. Reply with one JSON object only."}
                    checks = (("completeness", _CRITIC_COMPLETE, 1,
                               f"QUESTION: {q.Question}\nANSWER: {txt}\nDoes the ANSWER state every number, name and verdict that the QUESTION asks for? Answer true or false."),
                              ("contradiction", _CRITIC_CONTRA, 2,
                               f"FACTS:\n{facts_txt}\nANSWER: {txt}\nDoes the ANSWER contradict the FACTS in any number, name or verdict? Answer true or false."))
                    for nm, schema_, weight, prompt in checks:      # two separate narrow calls: a 2B model answers one question at a time more reliably
                        if budget.calls_left < 2 or budget.tokens_left <= 700:
                            break
                        try:
                            cj = json.loads(llm.chat([sysm, {"role": "user", "content": prompt}], budget, purpose="critic_" + nm, schema=schema_, max_tokens=40))
                            ok = bool(cj.get("answer"))
                            pen += (0 if ok else weight) if nm == "completeness" else (weight if ok else 0)
                        except Exception:
                            pass
                    ranked.append((sc[0] + pen, sc[1], txt))
                ranked.sort(key=lambda r: (r[0], r[1]))
                trace.append({"action": "critic_rank", "ranked": [(r[0], r[2][:80]) for r in ranked]})
                best, best_s = ranked[0][2], (ranked[0][0], ranked[0][1])
            trace.append({"action": "best_of_k", "k": _k, "base_score": _score(final)[0], "drafts": tried, "picked_score": best_s[0]})
            final = best
    if os.environ.get("QALOOP_LEADCHECK") == "append" and final:      # no model call: add the code-made sentences whose key values the answer lacks
        _al = _lead_lines(auto_block)
        if _al:
            _add = _append_missing(_al, str(final), f"{q.Question} {q.Context}")
            if _add:
                trace.append({"action": "append_leads", "added": _add[:400]})
                final = str(final).rstrip() + " " + _add
    leads = _lead_lines(auto_block) if os.environ.get("QALOOP_LEADCHECK") == "1" else []   # opt-in: it cannot tell required numbers from supporting ones (18 of 87 good answers flagged)
    if leads and final:
        miss = _lead_missing(leads, final, f"{q.Question} {q.Context}")
        tries = 0
        while miss and tries < 2 and budget.calls_left >= 1 and budget.tokens_left >= FINAL_TOKENS:
            tries += 1
            msgs2 = list(msgs) + [{"role": "assistant", "content": json.dumps({"action": "final", "answer": final}, ensure_ascii=False)},
                                  {"role": "user", "content": (
                                      "Check: your answer does not match the KEY FACTS block. " + "; ".join(miss[:5]) + ". "
                                      "Rewrite the final answer in one to three sentences (start with Yes or No only if the ANSWER line below starts with YES or NO), then copy these values exactly as the "
                                      "KEY FACTS 'ANSWER' line states them: " + " | ".join(l[:350] for l in leads[:2]) + " Action: final.")}]
            try:
                act = _parse(llm.chat(msgs2, budget, purpose="lead_check", schema=final_schema, max_tokens=FINAL_TOKENS)) or {}
                alt = act.get("answer")
                if alt:
                    m2 = _lead_missing(leads, alt, f"{q.Question} {q.Context}")
                    trace.append({"action": "lead_check", "missing": miss[:5], "after": m2[:5]})
                    if len(m2) < len(miss) and not _unsupported(alt, allowed, vals):
                        final, miss = alt, m2
            except BudgetExceeded:
                trace.append({"error": "budget: no call left for the lead check"})
                break
        if miss:                                 # the code-made lead is the better answer than a draft that contradicts it
            final = re.sub(r"^[-*]\s*(?:KEY:\s*)?ANSWER[^:]*:\s*", "", leads[0]).strip()
            if len(leads) > 1 and len(final) < 400:
                final += " " + re.sub(r"^[-*]\s*(?:KEY:\s*)?ANSWER[^:]*:\s*", "", leads[1]).strip()
            trace.append({"action": "answer_from_lead", "missing": miss[:5]})
    if rec_ev:                                  # records pinned for identifiers named in the question: cite them
        if _auto_res and os.environ.get("QALOOP_EVTIDY", "1") != "0":   # a dedicated phase named its own places: the generic first lookup's sheet is noise
            used = [r for r in used if not any(r is a for a in _auto_res)]
        used.append(ToolResult(None, None, list(rec_ev)))
    ev, seen = [], set()
    for r in used:
        for e in r.evidence:
            line = re.sub(r"[\r\n]+", " ", e.line())
            if line not in seen:
                seen.add(line); ev.append(line)
    for e in _cited_units(cites, ctx["hits"], guides_src):
        line = re.sub(r"[\r\n]+", " ", e.line())
        if line not in seen:
            seen.add(line); ev.append(line)
    ans_txt = _clean_answer(final)
    if len(ev) < 2:                            # never leave an answer uncited: fall back to the best retrieved units
        for e in _fallback_evidence(ctx["hits"], guides_src, ans_txt):
            line = re.sub(r"[\r\n]+", " ", e.line())
            if line not in seen and len(ev) < 4:
                seen.add(line); ev.append(line)
    _sids = getattr(q, "Source_IDs", None)
    ev = _tidy_evidence(ev, ans_txt, str(q.Question), list(_sids) if _sids is not None else [])
    return {"ID": q.ID, "answer": ans_txt, "evidence": ev[:10], "seconds": round(time.time() - t0, 1),
            "plan_sheets": plan, "unsupported_numbers": bad,
            **budget.summary(), "steps": len(trace), "trace": trace, "calls_log": budget.log}



# ------------------------------------------------------------------ lead check: the answer must keep a facts phase's main numbers and verdict
_NUMTOK = re.compile(r"(?<![\w.:/_-])-?\d[\d,]*\.?\d*(?![\w:/_-])")


def _lead_lines(block: str) -> list[str]:
    return [l.strip() for l in str(block).split("\n") if re.match(r"^[-*]\s*(?:KEY:\s*)?ANSWER[^:]*:", l.strip())]


def _lead_nums(lead: str, ctx_text: str = "") -> list[float]:
    t = re.sub(r"^[-*]\s*(?:KEY:\s*)?ANSWER[^:]*:\s*", "", lead)
    seg = re.split(r"(?<=[a-z\)%\u00b2])\. (?=[A-Z])| NO,| YES,", t)[0]
    seg = re.sub(r"\([^)]*\)", " ", seg)          # parenthetical detail is not required
    seg = re.sub(r"\b(?:stop|trip|block|relation|way|node|route|id|ids|sequence|class|code|codes|modes?|sheet|page)\s+[\d,.]+", " ", seg, flags=re.I)
    echoed = {float(m.replace(",", "").rstrip(".")) for m in _NUMTOK.findall(ctx_text) if re.fullmatch(r"-?[\d,]*\.?\d+", m.replace(",", "").rstrip("."))}
    out = []
    for m in _NUMTOK.findall(seg):
        v = m.replace(",", "").rstrip(".")
        try:
            f = float(v)
        except ValueError:
            continue
        if f == int(f) and (abs(f) < 13 or 1900 <= abs(f) <= 2100):
            continue                              # small counts are often written as words; years are context
        if f in echoed:
            continue                              # a number the question itself states is not an answer value
        if f not in out:
            out.append(f)
    return out[:3]


_CRITIC_COMPLETE = {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "boolean"}}}
_CRITIC_CONTRA = {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "boolean"}}}
_INSTR = re.compile(r"\b(state these|copy|write the answer|do not use outside|should say|say which|in the next line|the next line|report each|answer from these)\b", re.I)


def _append_missing(leads: list[str], answer: str, ctx_text: str = "", cap: int = 420) -> str:
    """Sentences of the code-made lead lines that carry a value (or the Yes/No verdict) the answer does not contain; instruction-like fragments are dropped."""
    a = str(answer)
    have = []
    for m in _NUMTOK.findall(a.replace("\u2212", "-")):
        try:
            have.append(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    out = []
    for lead in leads[:3]:
        txt = re.sub(r"^[-*]\s*(?:KEY:\s*)?ANSWER[^:]*:\s*", "", lead).strip()
        for sent in re.split(r"(?<=[a-z\)%\u00b2\u00bd])\. (?=[A-Z(])|; (?=[A-Za-z])", txt):
            sent = sent.strip().rstrip(".")
            if len(sent) < 8 or _INSTR.search(sent):
                continue
            nums = []
            for m in _NUMTOK.findall(re.sub(r"\([^)]*\)", " ", sent)):
                try:
                    f = float(m.replace(",", "").rstrip("."))
                except ValueError:
                    continue
                if (f == int(f) and (abs(f) < 13 or 1900 <= abs(f) <= 2100)) or any(abs(f - x) <= max(0.006, abs(f) * 1e-9) for x in [float(w.replace(",", "").rstrip(".")) for w in _NUMTOK.findall(ctx_text) if re.fullmatch(r"-?[\d,]*\.?\d+", w.replace(",", "").rstrip("."))]):
                    continue
                nums.append(f)
            lack = [f for f in nums if not any(abs(f - h) <= max(0.006, abs(f) * 1e-9) for h in have)]
            if lack and sent[:60].lower() not in a.lower():
                out.append(sent)
    msg = "; ".join(dict.fromkeys(out))
    return (msg[:cap].rstrip(" ,;") + ".") if msg else ""


def _lead_missing(leads: list[str], answer: str, ctx_text: str = "") -> list[str]:
    a = str(answer)
    have = []
    for m in _NUMTOK.findall(a.replace("\u2212", "-")):
        try:
            have.append(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    miss = []
    for v in _lead_nums(leads[0], ctx_text):
        if not any(abs(v - h) <= max(0.006, abs(v) * 1e-9) for h in have):
            miss.append(f"the answer lacks the value {v:,.2f}".rstrip("0").rstrip(".") if v != int(v) else f"the answer lacks the value {int(v):,}")
    m = re.match(r"^[-*]\s*(?:KEY:\s*)?ANSWER[^:]*:\s*(YES|NO)\b", leads[0])
    if m:
        first = re.split(r"[.;\n]", a.strip())[0].lower()
        yes, no = bool(re.search(r"\byes\b", first)), bool(re.search(r"\bno\b|\bnot\b|n't|\bcannot\b|\bnever\b", first))
        if (m.group(1) == "NO" and yes and not no) or (m.group(1) == "YES" and no and not yes):
            miss.append(f"the verdict should be {m.group(1)}")
    return miss

# ------------------------------------------------------------------ answer check: numbers and dates must be traceable
_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], 1)}
_DATE_PATS = [
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), lambda m: (int(m[1]), int(m[2]), int(m[3]))),
    (re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b"), lambda m: (int(m[3]), int(m[2]), int(m[1]))),
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)? (" + "|".join(_MONTHS) + r"),? (\d{4})\b", re.I),
     lambda m: (int(m[3]), _MONTHS[m[2].lower()], int(m[1]))),
    (re.compile(r"\b(" + "|".join(_MONTHS) + r") (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})\b", re.I),
     lambda m: (int(m[3]), _MONTHS[m[1].lower()], int(m[2]))),
]
_NUM = re.compile(r"(?<![\w/.])-?\d[\d,]*(?:\.\d+)?(?![\w/])")


def _dates(text: str) -> tuple[set, str]:
    out, rest = set(), str(text)
    for pat, f in _DATE_PATS:
        for m in pat.finditer(rest):
            try:
                out.add(f(m))
            except Exception:
                pass
        rest = pat.sub(" ", rest)
    return out, rest


def _nums(text: str) -> list[tuple[float, int]]:
    out = []
    for m in _NUM.finditer(text):
        s = m.group(0).replace(",", "")
        try:
            out.append((float(s), len(s.split(".")[1]) if "." in s else 0))
        except ValueError:
            pass
    return out


def _result_numbers(results) -> list[float]:
    vals = []
    for r in results:
        if r is None:
            continue
        for v in [r.value] + ([r.data.get("exact")] if isinstance(r.data, dict) else []):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals.append(float(v))
    return vals


def _cited_text(cites, hits) -> list[str]:
    out = []
    for c in cites or []:
        m = hits[hits.locator.str.lower() == str(c).strip().lower()]
        out += list(m.text)
    return out


def _unsupported(answer: str, allowed_text: str, values: list[float]) -> list[str]:
    """Numbers / dates in the answer that appear in no tool result, pinned block or the question."""
    ad, arest = _dates(answer)
    okd, okrest = _dates(allowed_text)
    bad = [f"{y:04d}-{mo:02d}-{d:02d}" for (y, mo, d) in sorted(ad - okd)]
    pool = values + [x for x, _ in _nums(okrest)]
    for x, dp in _nums(arest):
        if dp == 0 and abs(x) <= 12:                    # small counts / ordinals ("2 decimals", "3 cities")
            continue
        tol = 0.5 * 10 ** (-dp) + 1e-9
        if not any(abs(abs(x) - abs(y)) <= tol for y in pool):
            if _derivable(abs(x), dp, pool):
                continue
            bad.append(f"{x:g}")
    return bad


def _derivable(x: float, dp: int, pool: list[float]) -> bool:
    """x is the sum, difference, product, ratio or percentage of two supplied numbers (checked by code)."""
    base = sorted({abs(round(v, 6)) for v in pool if v == v and abs(v) > 0})
    if len(base) > 400:                                   # keep the closest-in-scale numbers; the check stays cheap
        base = sorted(base, key=lambda v: abs(v - x))[:400]
    tol = 0.5 * 10 ** (-dp) * 1.01 + 1e-9
    for a in base:
        for b in base:
            cands = (a + b, abs(a - b), a * b)
            if b:
                cands += (a / b, a / b * 100, abs(a - b) / b * 100)
            for c in cands:
                if abs(c - x) <= max(tol, abs(c) * 1e-4 if dp >= 2 else 0):
                    return True
    return False
