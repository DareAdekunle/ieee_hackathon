"""The answering loop for one question.

  context (guides, sources, sheet directory, retrieved units)  ← citytools.retrieve
  → up to MAX_TOOL_STEPS model calls, each returning one JSON action: a tool call or the final answer
  → tools compute exact values (the model never does arithmetic)
  → final answer text + evidence lines assembled from the tools actually used and the units the model cited

Every model call is charged to the per-question Budget (≤ 15 calls, ≤ 12,000 generated tokens).
"""
from __future__ import annotations

import json
import os
import re
import time

from citytools import records, retrieve, sheetrank
from . import bagphase, bikephase, dccphase, desnzphase, docphase, dubphase, enbphase, ethphase, grdfphase, ucdphase, ifcphase, loadphase, montrealphase, stats19phase, toulousephase, vecphase, sanbphase, sncfphase, seremphase, gtfsphase, vicphase, esaphase, seaphase, graphphase, hebphase, pointphase, rasterphase, sqlphase, routes
from citytools.core import Evidence, ToolResult, sources, src_file

from . import tools as T
from .llm import Budget, BudgetExceeded

MAX_TOOL_STEPS = 9          # tool calls before the answer is forced (leaves room for final + retries + vision)
STEP_TOKENS = 600
FINAL_TOKENS = 600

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


DOC_COT = os.environ.get("QALOOP_DOCCOT", "0") == "1"      # opt-in: document packs write a short WORKING field before the answer
DOC_COT_TEXT = ("## HOW TO ANSWER (FOLLOW EXACTLY)\n"
                "1. WORKING: LIST EACH FIGURE THE QUESTION ASKS FOR AND COPY ITS VALUE, WITH UNIT, FROM THE TABLE ROWS OR PASSAGES ABOVE.\n"
                "2. IF THE QUESTION NAMES TWO ITEMS, GIVE BOTH VALUES. IF IT ASKS FOR A COUNT, GIVE THE COUNT, NOT ONLY A PERCENTAGE.\n"
                "3. USE THE 'COMPUTED BY CODE' LINES FOR ANY ARITHMETIC. DO NOT CALCULATE YOURSELF.\n"
                "4. THE ANSWER MUST REPEAT EVERY FIGURE FROM YOUR WORKING. IF A FIGURE IS NOT IN THE SOURCES, SAY WHICH ONE IS MISSING.\n\n")


def _with_working(schema: dict) -> dict:
    props = {}
    for k, v in schema["properties"].items():
        props[k] = v
        if k == "args":
            props["working"] = {"type": "string", "maxLength": 700}
    return dict(schema, properties=props)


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


ENGLISH_REGIONS = ["North East", "North West", "Yorkshire and the Humber", "East Midlands", "West Midlands", "East of England",
                   "London", "South East", "South West"]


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
        have = _sheet_years(sid, sheet)
        missing = [y for y in years if have and int(y) not in have]
        head = ""
        if missing:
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
            if re.search(r"\b(?:nine|9)\b[^.?]{0,15}regions|\bEnglish regions\b|\beach (?:English )?region\b|\ball (?:the )?(?:English )?regions\b", q.Question, re.I):
                present = [r_ for r_ in ENGLISH_REGIONS if any(r_.lower() == str(t_).strip().lower() for t_ in texts)]
                if len(present) >= 5:                                 # 'the nine English regions' = the region columns of this sheet, nothing else
                    labels = present
            if not years or not labels:
                return head, ({"action": "auto_lookup", "note": "missing year"} if head else None), bool(head)
            args = {"source_id": sid, "sheet": sheet, "row_labels": years, "col_labels": labels[:9]}
        n = len(st.results) + 1
        r = T.run(st, "lookup_many", args)
        obs, _ = _observe(st, used, n, "lookup_many", r)
        blocks_txt = obs[:2500]
        lead_ = (r.data or {}).get("lead") if isinstance(getattr(r, "data", None), dict) else ""
        if lead_ and getattr(st, "lead_fix", None) is None:
            st.lead_fix = {"lead": lead_, "req": (r.data or {}).get("lead_req") or {}}
        if lead_:                                            # short code-made ANSWER line first (the 2B model quotes it instead of re-deriving)
            blocks_txt = f"ANSWER (computed by code; state every item in it with its unit, in this order): {lead_}\n" + blocks_txt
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
                        blocks_txt += f"\n(also on {f}, sheet {row.sheet})\n" + o2[:1200]
                    except Exception:
                        pass
        block = head + ("## Computed by code (verified lookups on the chosen sheet from the question's own years and labels; "
                        "use these values — look up more only if something else is needed)\n" + blocks_txt + "\n\n")
        return block, {"action": "auto_lookup", "args": args, "value": str(r.value)[:200]}, False
    except Exception as e:
        return "", {"action": "auto_lookup", "error": f"{type(e).__name__}: {str(e)[:200]}"}, False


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
        if os.environ.get("QALOOP_CLAIMENRICH", "0") == "1":
            line = E.enrich_claim(line)
        if line not in seen:
            seen.add(line); out.append(line)
    return out


def _with_guide(ev, q):
    """Add the pack's best-matching guide / publisher-metadata passage as one more evidence line (opt-in: QALOOP_GUIDELINE=1; off by default since the evidence-format test scored worse)."""
    if os.environ.get("QALOOP_GUIDELINE", "0") != "1":
        return ev
    from . import evidence as E
    try:
        extra = E.guide_lines(str(q.pack_id), str(q.Question), str(q.Context), list(ev))
    except Exception:
        return ev
    return list(ev) + [x for x in extra if x not in ev]


_EV_STOP = set("this that these those with from were have been which what when where does than then there their they also into only same each both about would could should".split())


def _evwords(s):
    return {w for w in re.findall(r"[a-z0-9][a-z0-9.%]*", str(s).lower()) if (len(w) > 3 and w not in _EV_STOP) or w[:1].isdigit()}


def _best_sentence(text, ref, n=200):
    """The sentence of a passage that shares most words with the answer (numbers count double), as a verbatim claim."""
    t = re.sub(r"\s+", " ", str(text)).strip()
    sents = [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", t) if x] or [t]
    rw = _evwords(ref)
    def score(x):
        ws = _evwords(x)
        return sum(2 if w[:1].isdigit() else 1 for w in ws & rw) / (1 + 0.02 * len(x))
    best = max(sents, key=score)
    return (best if score(best) > 0 else sents[0])[:n].rstrip()


def _fallback_evidence(hits, guides_src, answer, n=3, question=""):
    """Top retrieved units (not pack guides) as evidence, with a short quote of the passage as the claim.
    QALOOP_EVSENT=1 (opt-in): for passages from documents the quote is the sentence that best matches the answer, and the passages whose
    sentence matches best come first."""
    out = []
    try:
        pool = hits[~hits.kind.isin(["guide"])] if "kind" in hits else hits
    except Exception:
        pool = hits
    if os.environ.get("QALOOP_EVSENT") == "1" and len(pool):
        ref = f"{answer} {question}"
        rows = []
        for _, r in pool.iterrows():
            doc = r.get("kind") == "text"
            sent = _best_sentence(r.get("text", ""), ref) if doc else _snippet(r.get("text", ""))
            sc = (sum(2 if w[:1].isdigit() else 1 for w in _evwords(sent) & _evwords(answer)) if doc else 0)
            rows.append((sc, r.source_id, r.locator, sent))
        rows = sorted(rows, key=lambda x: -x[0])[:n]          # stable: ties keep retrieval order
        return [Evidence(a, b, c) for _, a, b, c in rows]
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
    # opt-in experiment switches (defaults unchanged): QALOOP_K = units retrieved, QALOOP_CTXCHARS = character budget for them
    ctx = retrieve.context(q.pack_id, q.Question, extra=q.Context, k=int(os.environ.get("QALOOP_K") or k),
                           budget_chars=int(os.environ.get("QALOOP_CTXCHARS") or 9000))
    st = T.QState(pack_id=q.pack_id, llm=llm, budget=budget, context=str(q.Context), question=str(q.Question))
    menu = T.menu(st)
    names = {t.name for t in menu}
    _base = _with_working(ACTION_SCHEMA) if (DOC_COT and docphase.applies(q.pack_id)) else ACTION_SCHEMA
    schema = dict(_base)
    schema["properties"] = dict(_base["properties"], action={"type": "string", "enum": sorted(names) + ["final"]})
    # when the answer is forced, constrained decoding only allows action "final" with an answer
    schema_nocalc = dict(schema)
    schema_nocalc["properties"] = dict(schema["properties"], action={"type": "string", "enum": sorted(names - {"calc"}) + ["final"]})
    final_schema = {"type": "object", "required": ["action", "answer"],
                    "properties": dict(_base["properties"], action={"type": "string", "enum": ["final"]})}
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
    sql_ok, sql_trace = False, ([{"action": "raster_facts", "chars": len(ifc_block), "ifc": True}] if ifc_block else [])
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
    if docphase.applies(st.pack_id) and os.environ.get("QALOOP_DOCSTORE", "0") == "1":
        try:
            from citytools import docstore
            dblock, dres = docstore.block(st.pack_id, str(q.Question))
            if dblock:
                auto_block += dblock
                for rr in dres:
                    used.append(rr); rec_ev = list(rec_ev) + list(rr.evidence)
                sql_trace.append({"action": "doc_store", "chars": len(dblock)})
                if os.environ.get("QALOOP_DOCSHOT", "0") in ("1", "2"):      # opt-in: worked examples from invented tables
                    from . import docshots
                    shots = docshots.pick(dblock, steps=os.environ.get("QALOOP_DOCSHOT") == "2")
                    if shots:
                        auto_block += shots
                        sql_trace.append({"action": "doc_shots", "chars": len(shots)})
        except Exception as e:
            sql_trace.append({"action": "doc_store", "error": f"{type(e).__name__}: {e}"[:200]})
    if docphase.applies(st.pack_id):
        # documents: keep the short retrieved snippets (a long prompt made the 2B model worse, v16) and add only the arithmetic
        # on numbers the question itself prints, computed by code
        qc = docphase.question_calcs(str(q.Question))
        if qc:
            auto_block += "## Computed by code (arithmetic on numbers printed in the question)\n" + "\n".join("- " + x for x in qc) + "\n\n"
            sql_trace.append({"action": "doc_arith", "n": len(qc)})
    if DOC_COT and docphase.applies(st.pack_id):
        auto_block += DOC_COT_TEXT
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
            auto_block += rows_block
            if sqlphase.has_lead(rows_block):                  # counts/areas of the named IDs are already computed: no model-written SQL
                sql_block, sql_ok = "", True
                sql_trace.append({"action": "sql_skipped", "reason": "ground lead"})
            else:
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
        av and re.search(r"highest|closest|lowest|minus the sum|combined total of|verdict for|claim check", av) and "ERROR" not in av)
    valid_src = set(st.source_ids)
    try:
        for step in range(MAX_TOOL_STEPS + 2):
            forced = (step >= MAX_TOOL_STEPS or budget.calls_left <= 2 or budget.tokens_left < FINAL_TOKENS + 200
                      or repeats >= 3 or (step == 0 and ready))
            if forced:
                msgs.append({"role": "user", "content": "Stop calling tools. Give the final answer now (action: final)." if not ready or step else
                             "The blocks above ('Computed by code', 'Query results computed by code', 'NOT IN THE CHOSEN SHEET', 'Records for identifiers') already hold what this question needs. "
                             "Answer from it now (action: final): every requested number with its unit, then the conclusion."})
            _think = forced and os.environ.get("QALOOP_THINK") == "1" and budget.tokens_left > 9000 and bool(auto_block.strip())
            raw = llm.chat(msgs, budget, purpose="final" if forced else "step", think=_think, schema=(None if _think else final_schema) if forced else (
                               schema if any(r_ is not None and isinstance(r_.value, (int, float)) and not isinstance(r_.value, bool)
                                             for r_ in st.results) or "calc" not in names or auto_block.strip() else schema_nocalc),
                           max_tokens=(min(8000, budget.tokens_left - 2500) if _think else FINAL_TOKENS) if forced else STEP_TOKENS)
            if _think and not str(raw).strip():                  # thinking used the whole allowance: answer once more without it
                raw = llm.chat(msgs, budget, purpose="final_nothink", schema=final_schema, max_tokens=FINAL_TOKENS)
            act = _parse(raw)
            if act is None and _think and str(raw).strip():      # thinking ran without the JSON schema: take plain text as the answer
                act = {"action": "final", "answer": str(raw).strip()}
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
    final = _apply_lead_fix(st, final, trace, auto_block)
    final = _doc_append(st, str(q.Question), final, trace)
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
    if os.environ.get("QALOOP_LEADCHECK", "append") == "append" and final:      # no model call: add the code-made sentences whose key values the answer lacks
        _al = _lead_lines(auto_block)
        if _al:
            _add = _append_missing(_al, str(final), f"{q.Question} {q.Context}", question=str(q.Question))
            if _add:
                trace.append({"action": "append_leads", "added": _add})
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
    for t in trace:                                       # a rendered document answer cites the table rows its numbers were computed from
        for line in (t.get("evidence") or []) if t.get("action") == "doc_render" else []:
            if line not in seen:
                seen.add(line); ev.append(line)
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
        for e in _fallback_evidence(ctx["hits"], guides_src, ans_txt, question=str(q.Question)):
            line = re.sub(r"[\r\n]+", " ", e.line())
            if line not in seen and len(ev) < 4:
                seen.add(line); ev.append(line)
    _sids = getattr(q, "Source_IDs", None)
    ev = _with_guide(_tidy_evidence(ev, ans_txt, str(q.Question), list(_sids) if _sids is not None else []), q)
    return {"ID": q.ID, "answer": ans_txt, "evidence": ev[:10], "seconds": round(time.time() - t0, 1),
            "plan_sheets": plan, "unsupported_numbers": bad,
            **budget.summary(), "steps": len(trace), "trace": trace, "calls_log": budget.log}



# ------------------------------------------------------------------ lead check: the answer must keep a facts phase's main numbers and verdict
_NUMTOK = re.compile(r"(?<![\w.:/_-])-?\d[\d,]*\.?\d*(?![\w:/_-])")


def _doc_append(st, question: str, final: str, trace: list) -> str:
    """Document packs: add table figures for the rows/columns the question names when the answer leaves them out (switch QALOOP_DOCAPPEND=0)."""
    do_append = os.environ.get("QALOOP_DOCAPPEND", "0") == "1"
    do_render = os.environ.get("QALOOP_DOCRENDER", "0") == "1"
    if not (do_append or do_render) or not final or not docphase.applies(st.pack_id):
        return final
    try:
        from citytools import docstore
        if do_render:
            ren, kind = docstore.render(st.pack_id, question, final)
            if kind:                         # the calculators decide this case completely: the answer is the code's sentence
                trace.append({"action": "doc_render", "kind": kind, "model_answer": str(final)[:300], "evidence": docstore.last_evidence()})
                return ren
        if not do_append:
            return final
        new = docstore.append_missing(st.pack_id, question, final)
        if new != final:
            trace.append({"action": "doc_append", "added_chars": len(new) - len(final)})
        return new
    except Exception as e:
        trace.append({"action": "doc_append", "error": f"{type(e).__name__}: {e}"[:200]})
        return final


def _apply_lead_fix(st, final: str, trace: list, auto_block: str = "") -> str:
    """The code-made lookup lead holds arithmetic on exactly the cells the question names. If the model's answer lacks a derived number
    (total, difference, change) the lead requires, or contradicts its Yes/No, the answer is the lead itself; a missing Yes/No is prepended."""
    lf = getattr(st, "lead_fix", None)
    if not lf or not final or "## KEY FACTS" in str(auto_block):          # a dedicated dataset phase wrote the facts: leave its answer alone
        return final
    req, lead = lf.get("req") or {}, lf["lead"]
    req = dict(req, nums=[n for n in (req.get("nums") or []) if abs(n) > 1e-9])   # a required value of 0 is a degenerate lookup, not a requirement
    have = [abs(float(x.replace(",", "").rstrip("."))) for x in _NUMTOK.findall(str(final).replace("\u2212", "-"))
            if re.fullmatch(r"-?[\d,]*\.?\d+", x.replace(",", "").rstrip("."))]
    miss = [n for n in req.get("nums", []) if not any(abs(abs(n) - h) <= max(0.005, abs(n) * 1e-4) for h in have)]
    verdict = req.get("verdict")
    head = re.match(r"\s*(yes|no)\b", str(final), re.I)
    wrong_verdict = bool(verdict and head and head.group(1).lower() != verdict.lower())
    if miss or wrong_verdict:
        trace.append({"action": "lead_fix", "reason": "missing %s" % miss if miss else "verdict flipped", "model_answer": str(final)[:200]})
        out = lead[0].upper() + lead[1:]
        return out.rstrip(".") + "."
    if verdict and not head:
        trace.append({"action": "lead_fix", "reason": "verdict prepended"})
        return f"{verdict}. {str(final).lstrip()}"
    return final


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


def _shares_words(sent: str, question: str, k: int = 2) -> bool:
    """A lead sentence is only appended when it shares at least k content words with the question (unrelated leads add noise)."""
    return len(_evwords(sent) & _evwords(question)) >= k


def _append_missing(leads: list[str], answer: str, ctx_text: str = "", cap: int = 420, question: str = "") -> str:
    """Sentences of the code-made lead lines that carry a value (or the Yes/No verdict) the answer does not contain; instruction-like fragments are dropped,
    and with a question given only sentences that share two content words with it are kept."""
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
            if lack and sent[:60].lower() not in a.lower() and (not question or _shares_words(sent, question)):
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
