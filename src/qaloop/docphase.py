"""Code-made facts for document packs (papers and reports: PVGIS status report, Kenya road safety, PLOS papers).

What goes wrong with generic retrieval on these packs: (1) a pack holds several papers and the 900-character passages came
from the wrong one ("no data found"); (2) tables survive only in the PDF text and a snippet cuts them; (3) the 2B model
does the arithmetic itself and gets it wrong (819 vs 1 billion -> "-19%").

So: code picks the paper (idf over the pack's papers, names in the question), ranks PDF pages and sentences, shows the best
pages in full plus the most relevant sentences with their physical page numbers; one model call may then propose the
calculations the question asks for (operands copied from the text; code checks every operand is printed in the question or
the excerpts) and code does the arithmetic. No generative model is used beyond the one allowed model.

PDF pages are physical pages (the guides say to cite those). HTML twins are ignored when a PDF exists.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

from citytools import retrieve
from citytools.core import Evidence, ToolResult, project_root, round_half_up, sources, src_file, src_path
from .llm import Budget

PAGE_CHARS = 3600
N_FULL_PAGES = 2
N_SENT = 6
CALC_CUE = re.compile(
    r"percent|%|how many|how much|share|proportion|ratio|differ|change|increase|decrease|longer|shorter|apart|gap|\bsum\b|"
    r"total|add up|adds up|combined|times|\bper\b|average|half|decimal|arithmetic|denominator|consistent|compar|"
    r"unaccounted|outside|within|remain|proportionally|minus|reduction|fell|rose|grew|up from|down from", re.I)


# ---------------------------------------------------------------------------------------------------- pages
def _pages(sid: str) -> list[str]:
    cache = Path(project_root()) / "data" / "index" / f"docpages_{sid}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from pypdf import PdfReader
    pages = [(p.extract_text() or "") for p in PdfReader(str(src_path(sid))).pages]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(pages))
    return pages


def articles(pack_id: str) -> dict[str, dict]:
    """{stem: {'sid': SRC (pdf preferred), 'file': name, 'pages': [...]}} for the pack's data documents."""
    from citytools.core import pack_sources
    d = pack_sources(pack_id, "data")
    ids = list(d[d.family == "document"].Source_ID)
    out: dict[str, dict] = {}
    for s in ids:
        fn = str(src_file(s))
        stem = re.sub(r"\.[A-Za-z0-9]+$", "", fn).lower()
        ext = fn.rsplit(".", 1)[-1].lower()
        if ext != "pdf":
            continue
        out[stem] = {"sid": s, "file": fn, "pages": _pages(s)}
    return out


def applies(pack_id: str) -> bool:
    from citytools.core import pack_sources
    d = pack_sources(pack_id, "data")
    return len(d) > 0 and bool((d.family == "document").all()) and any(
        str(f).lower().endswith(".pdf") for f in d.Original_File)


# ------------------------------------------------------------------------------------------------- ranking
def _idf(term_pages: dict[str, int], n: int, t: str) -> float:
    return math.log(1 + (n + 0.5) / (term_pages.get(t, 0) + 0.5))


def _norm(text: str) -> str:
    """Drop thousands separators so '1,914' is one token like on the page."""
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(text))


def _toks(text: str) -> list[str]:
    return retrieve.tokens(_norm(text))


def _w(t: str) -> float:
    """Numbers (50.4, 1914) are far more discriminative than words."""
    return 2.0 if re.search(r"\d", t) and len(t) >= 3 else 1.0


def _query_terms(q: str, ctx: str = "") -> list[str]:
    return list(dict.fromkeys(_toks(q)))


def _choose_articles(arts: dict, q: str) -> list[str]:
    if len(arts) <= 1:
        return list(arts)
    qt = _query_terms(q)
    ql = q.lower()
    docs = {}
    for k, a in arts.items():
        from collections import Counter
        docs[k] = Counter(_toks(" ".join(a["pages"])))
    n = len(arts)
    df = {t: sum(1 for c in docs.values() if t in c) for t in qt}
    score = {}
    for k, c in docs.items():
        s = 0.0
        for t in qt:
            if c.get(t):
                s += _w(t) * math.log(1 + (n + 0.5) / (df[t] + 0.5)) * min(c[t], 6) ** 0.5
        if re.search(rf"\b{re.escape(k)}\b", ql):
            s *= 3
        score[k] = s
    order = sorted(score, key=score.get, reverse=True)
    if len(order) > 1 and score[order[1]] >= 0.92 * score[order[0]]:
        return order[:2]
    return order[:1]


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“‘(\[])")


def _sentences(page: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", page)
    out = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        if not lines:
            continue
        # table-like lines stay separate; prose lines are joined and split into sentences
        prose = " ".join(l for l in lines if not re.search(r"\d\s*\(\d", l) and len(l) > 40)
        out += [s.strip() for s in _SENT.split(prose) if len(s.strip()) > 30]
        out += [l for l in lines if re.search(r"\d\s*\(\d|\d+\s+\d+|\d+(\.\d+)?%", l) and len(l) <= 120]
    return out


def _named_pages(pages: list[str], q: str) -> set[int]:
    """1-based pages that carry the Table/Figure/Section the question names (caption or heading at a line start)."""
    out = set()
    for kind, num in re.findall(r"\b(Table|Figure|Fig\.?|Section|section)\s+(\d+(?:\.\d+)?)", q):
        k = "Fig" if kind.lower().startswith("fig") else kind.capitalize()
        if k == "Section":
            pat = re.compile(rf"(?m)^\s*{re.escape(num)}\s+[A-Z][A-Za-z ]+\s*$(?![^\n]*\.{{4}})")
        else:
            pat = re.compile(rf"(?m)^\s*{k}\w*\.?\s+{re.escape(num)}\b(?!\.\d)[.:]?\s+[A-Za-z0-9][^\n]{{8,}}(?<!\.{{4}})$")
        for i, p in enumerate(pages, 1):
            if pat.search(p):
                out.add(i)
    return out


def _page_scores(pages: list[str], qt: list[str], q: str) -> list[float]:
    from collections import Counter
    n = len(pages)
    cnts = [Counter(_toks(p)) for p in pages]
    df = {t: sum(1 for c in cnts if t in c) for t in qt}
    sc = []
    for c, p in zip(cnts, pages):
        L = max(1, sum(c.values()))
        s = 0.0
        for t in qt:
            f = c.get(t, 0)
            if f:
                s += _w(t) * math.log(1 + (n + 0.5) / (df[t] + 0.5)) * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * L / 450))
        sc.append(s)
    for i in _named_pages(pages, q):                     # "Table 3", "Figure 2", "section 3.1" named in the question
        sc[i - 1] += 4.0
    return sc


def _num_forms(text: str) -> set[float]:
    out = set()
    for m in re.finditer(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?", text):
        try:
            out.add(float((m.group(1) + (m.group(2) or "")).replace(",", "")))
        except ValueError:
            pass
    return out


def _snippet(s: str, n=110) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[:n - 1] + "…"


# -------------------------------------------------------------------------------------------- calculations
# The model never types a number: code lists the numbers printed in the best sentences / the question (n1, n2 ...), code decides
# which operations the question asks for from its wording, and the model only says which listed numbers go into which operation.
SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "bn": 1e9, "m": 1e6}
NUM_CTX = re.compile(r"(?<![\w.\-])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(\s*%|\s+(?:thousand|million|billion)\b)?(?![\d\-])", re.I)

OP_CUES = [
    ("pct_change", r"percentage change|percent change|relative (?:percentage )?change|how much (?:longer|shorter|higher|lower|more|less)|"
                   r"(?:longer|shorter|higher|lower) (?:as|in) (?:a )?percent|% (?:longer|shorter|higher|lower)|percentage (?:increase|decrease|reduction)"),
    ("pp_diff", r"percentage points?|how far apart|gap between"),
    ("share", r"what (?:percentage|share|proportion|percent)|share of|proportion of|percent of|percentage of|what proportion"),
    ("remainder", r"unaccounted|how many .{0,40}(?:outside|without|did not|were not|remain)|not in the|left over|remaining"),
    ("ratio", r"\bratio\b|per distinct|reports per|times (?:as|higher|more)|how many times"),
    ("diff", r"how many more|how many fewer|difference between|how much (?:shorter|longer)\b.*minutes"),
    ("sum", r"\btotal\b|combined|add up|adds up|sum of"),
]


def wanted_ops(question: str) -> list[str]:
    return [op for op, pat in OP_CUES if re.search(pat, question, re.I)]


def list_numbers(sentences: list[tuple[str, str]], question: str) -> list[dict]:
    """[{'id','value','scale','pct','src','text'}] numbers printed in the question and the best sentences."""
    out, seen = [], set()
    for src, text in [("question", re.sub(r"(?i)\b(?:section|table|figure|fig\.?|page|pages|scenario|band|v)\s*\d+(?:\.\d+)?", " ", question))] + list(sentences):
        for m in NUM_CTX.finditer(text):
            raw = m.group(1).replace(",", "")
            suffix = (m.group(2) or "").strip().lower()
            v = float(raw)
            if re.search(r"Telephone|Fax|ISBN|ISSN|\bdoi\b|JRC\d{5}", text):
                continue
            if not suffix and "." not in raw and len(raw) == 4 and 1900 <= v <= 2035:
                continue                                               # a year, not a quantity
            if not suffix and v < 3 and "." not in raw:
                continue
            key = (v, suffix, src)
            if key in seen:
                continue
            seen.add(key)
            ctx = re.sub(r"\s+", " ", text[max(0, m.start() - 50): m.end() + 75]).strip()
            out.append({"id": f"n{len(out) + 1}", "value": v, "scale": SCALE.get(suffix, 1.0), "pct": suffix == "%",
                        "src": src, "text": ctx})
        for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*billion\b", text):
            pass
        if len(out) >= 22:
            break
    return out[:22]


def plan_schema(ops: list[str], ids: list[str]) -> dict:
    return {"type": "object", "required": ["calcs"], "properties": {"calcs": {"type": "array", "maxItems": 3, "items": {
        "type": "object", "required": ["label", "op", "a", "b"],
        "properties": {"label": {"type": "string"}, "op": {"type": "string", "enum": ops},
                       "a": {"type": "string", "enum": ids}, "b": {"type": "string", "enum": ids}}}}}}


PLAN_SYS = """You choose which printed numbers go into the calculations a question asks for. Reply with one JSON object.
Numbers are listed as n1, n2 ... with the words around them; pick ids, never type a number.
Operations (the ones allowed are limited to what the question asks):
- pct_change: a = the value of the EARLIER period (the first year in "from X to Y"), b = the value of the LATER period (Y)
- pp_diff: a and b are two percentages; result b - a in percentage points
- share: a = the part, b = the whole  (a as % of b)
- remainder: a = the part, b = the whole  (b - a)
- ratio: a / b.   diff: a - b.   sum: a + b.
Use the numbers that belong to the thing the question asks about (right year, right place, right measure), not others.
Return {"calcs": []} if no listed numbers fit. Example: question "Hits went from 500 million to 450 million; percentage change?"
numbers n1 = 500 million, n2 = 450 million -> {"calcs": [{"label": "change in hits", "op": "pct_change", "a": "n1", "b": "n2"}]}"""


def _compute(calcs: list[dict], nums: dict[str, dict]) -> list[str]:
    lines = []
    for c in calcs:
        A, B = nums.get(str(c.get("a"))), nums.get(str(c.get("b")))
        if not A or not B or A["id"] == B["id"]:
            continue
        op, lab = c.get("op"), re.sub(r"\s+", " ", str(c.get("label", ""))).strip()[:90]
        a, b = A["value"], B["value"]
        if A["value"] == B["value"] and A["scale"] == B["scale"]:
            continue                                       # the same number twice is not a calculation
        if A["pct"] != B["pct"] or (op == "pp_diff" and not A["pct"]):
            continue                                       # a percentage and a count cannot be combined
        if op in ("share", "remainder") and a > b:
            continue
        if A["scale"] != B["scale"] and not (A["pct"] or B["pct"]):
            a, b = a * A["scale"], b * B["scale"]
            sc = min(A["scale"], B["scale"]); a, b = a / sc, b / sc    # common (smaller) unit; ratios do not depend on it
        try:
            if op == "pct_change":   r, f, u = (b - a) / a * 100, f"({_fmt(b)} - {_fmt(a)}) / {_fmt(a)} x 100", "%"
            elif op == "pp_diff":    r, f, u = b - a, f"{_fmt(b)} - {_fmt(a)}", " percentage points"
            elif op == "share":      r, f, u = a / b * 100, f"{_fmt(a)} / {_fmt(b)} x 100", "%"
            elif op == "ratio":      r, f, u = a / b, f"{_fmt(a)} / {_fmt(b)}", ""
            elif op == "diff":       r, f, u = a - b, f"{_fmt(a)} - {_fmt(b)}", ""
            elif op == "sum":        r, f, u = a + b, f"{_fmt(a)} + {_fmt(b)}", ""
            elif op == "remainder":  r, f, u = b - a, f"{_fmt(b)} - {_fmt(a)}", ""
            else:
                continue
        except ZeroDivisionError:
            continue
        lines.append(f"[{len(lines) + 1}] {lab}: {f} = {round_half_up(r, 2):,.2f}{u}   "
                     f"(from \"{A['text'][:60]}\" and \"{B['text'][:60]}\")")
    return lines


def _fmt(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1e15 else str(x)


_NUM = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"


def question_calcs(question: str) -> list[str]:
    """Arithmetic on numbers the QUESTION itself prints (no model): 'from 69% to 54%', '125 of its 255', 'X% and Y%'."""
    q = question.replace("\u2019", "'")
    out = []
    num = lambda s: float(s.replace(",", ""))
    # a % to b %  -> percentage points and relative change
    m = re.search(rf"{_NUM}\s*%\s*(?:to|->|→)\s*{_NUM}\s*%", q)
    if m:
        a, b = num(m.group(1)), num(m.group(2))
        out.append(f"{_fmt(a)}% to {_fmt(b)}%: change = {_fmt(round_half_up(b - a, 2))} percentage points; "
                   f"relative change = ({_fmt(b)} - {_fmt(a)}) / {_fmt(a)} x 100 = {round_half_up((b - a) / a * 100, 2):,.2f}%")
    # N of (its|the|these)? M noun -> share and remainder
    m = re.search(rf"\b{_NUM}\s+of\s+(?:its|the|these|those|our|all)?\s*{_NUM}\b", q)
    if m:
        a, b = num(m.group(1)), num(m.group(2))
        if b > a > 0:
            out.append(f"{_fmt(a)} of {_fmt(b)}: share = {_fmt(a)} / {_fmt(b)} x 100 = {round_half_up(a / b * 100, 2):,.2f}%; "
                       f"remainder = {_fmt(b)} - {_fmt(a)} = {_fmt(b - a)}")
    # two percentages ... apart / differ / gap -> absolute gap in percentage points
    pcts = re.findall(rf"{_NUM}\s*%", q)
    if len(pcts) == 2 and re.search(r"apart|differ|gap|difference|contradict", q, re.I) and not re.search(rf"{_NUM}\s*%\s*(?:to|->|→)", q):
        a, b = num(pcts[0]), num(pcts[1])
        out.append(f"{_fmt(a)}% and {_fmt(b)}%: gap = |{_fmt(a)} - {_fmt(b)}| = {round_half_up(abs(a - b), 2):,.2f} percentage points")
    # N and M (counts) in a 'can I add / combine / total' question -> sum
    m = re.search(rf"{_NUM}\s+[A-Za-z][\w ]{{0,40}}?\s+and\s+{_NUM}\s+[A-Za-z]", q)
    if m and re.search(r"add|combin|total|sum|together|45,000|put", q, re.I) and not re.search("%", m.group(0)):
        a, b = num(m.group(1)), num(m.group(2))
        out.append(f"{_fmt(a)} + {_fmt(b)} = {_fmt(a + b)}")
    return out


# ------------------------------------------------------------------------------------------------- block
RULES = """ANSWER RULES (documents)
- Answer every part of the question, in the order asked. Start with the direct answer (Yes / No when it is a yes-no question).
- Quote each number exactly as printed, with its unit, place, year and what it counts (households, stops, users, hits ...).
- If the question's premise or a quoted number is wrong, say what the source actually states instead, and where.
- Keep apart what the source states and what it does not establish (causation, other years, other places, a different measure).
- Use the CALCULATIONS lines for every derived number; do not do arithmetic yourself. Never say "no data" when the excerpts print the figure.
- Name the table, figure or section when the excerpt does. 2-5 sentences."""


def block(q, st, llm=None, budget: Budget | None = None):
    """Return (prompt block, [ToolResult]) for a document pack; the first model call then writes the final answer."""
    arts = articles(q.pack_id)
    if not arts:
        return "", []
    question = str(q.Question)
    keys = _choose_articles(arts, question)
    qt = _query_terms(question + " " + (str(q.Context) if len(arts) == 1 else ""))
    cands = []                                                     # (score, stem, page_no)
    for k in keys:
        pg = arts[k]["pages"]
        for i, s in enumerate(_page_scores(pg, qt, question), 1):
            cands.append((s, k, i))
    cands.sort(reverse=True)
    top = [c for c in cands if c[0] > 0][:N_FULL_PAGES]
    if not top:
        return "", []
    # sentences from the best 6 pages
    sent = []
    pool = [c for c in cands if c[0] > 0][:6]
    named = {(k, i) for k in keys for i in _named_pages(arts[k]["pages"], question)}
    if named:                                              # the question names a table / figure / section: stay on it
        pool = [c for c in cands if (c[1], c[2]) in named][:4] or pool
    from collections import Counter
    allp = [p for k in keys for p in arts[k]["pages"]]
    df = Counter(t for p in allp for t in set(_toks(p)))
    n = max(1, len(allp))
    qset = set(qt)
    qnums = _num_forms(question)
    for s_, k, i in pool:
        for snt in _sentences(arts[k]["pages"][i - 1]):
            if re.search(r"https?://|doi\.org|How to cite", snt):
                continue
            toks = set(_toks(snt)) & qset
            if not toks:
                continue
            snt = snt if len(snt) <= 420 else snt[:417] + "…"
            sc = sum(_w(t) * math.log(1 + (n + 0.5) / (df[t] + 0.5)) for t in toks)
            sc += 2.0 * len(_num_forms(snt) & qnums)
            sent.append((sc, k, i, snt))
    sent.sort(key=lambda x: -x[0])
    seen, picked = set(), []
    for sc, k, i, snt in sent:
        key = snt[:60]
        if key in seen:
            continue
        seen.add(key); picked.append((k, i, snt))
        if len(picked) >= N_SENT:
            break
    shown_pages = [(k, i) for _, k, i in top]
    text_for_check = "\n".join([question, str(q.Context)] + [arts[k]["pages"][i - 1] for k, i in shown_pages] + [s for _, _, s in picked])
    # calculations
    calc_lines: list[str] = question_calcs(question)
    ops = wanted_ops(question)
    # the model-picked calculation is only trusted when the question names a table/figure/section (numbers then come from one place)
    if llm is not None and budget is not None and ops and named and budget.calls_left > 4 and not calc_lines:
        nl = list_numbers([(f"{arts[k]['file']} p{i}", s) for k, i, s in picked], question)
        if len(nl) >= 2:
            listing = "\n".join(f"{n['id']} = {_fmt(n['value'])}{'%' if n['pct'] else ''}"
                                 f"{' ' + next(w for w, v in SCALE.items() if v == n['scale'] and len(w) > 2) if n['scale'] != 1 else ''}"
                                 f"  [{n['src']}] \"{n['text']}\"" for n in nl)
            my = re.search(r"\bfrom (?:the )?(\d{4}|[A-Za-z ]{3,20}?) (?:to|until) (?:the )?(\d{4}|[A-Za-z ]{3,20}?)\b[ ,.?]", question)
            periods = f"\nEarlier period = {my.group(1)}; later period = {my.group(2)}." if my else ""
            msgs = [{"role": "system", "content": PLAN_SYS},
                    {"role": "user", "content": f"QUESTION: {question}\nOperations allowed: {', '.join(ops)}{periods}\n\nNUMBERS:\n{listing}\n\nReturn the calcs JSON."}]
            try:
                raw = llm.chat(msgs, budget, purpose="plan", schema=plan_schema(ops, [n["id"] for n in nl]), max_tokens=300)
                calc_lines += _compute(json.loads(raw).get("calcs") or [], {n["id"]: n for n in nl})
            except Exception as e:                                   # a bad plan must never stop the answer
                if "Budget" in type(e).__name__:
                    raise
    parts = ["## Computed by code — DOCUMENT FACTS (answer from this block)"]
    if calc_lines:
        parts.append("CALCULATIONS (operands copied from the text, arithmetic by code):\n" + "\n".join(calc_lines))
    parts.append(RULES)
    if picked:
        parts.append("MOST RELEVANT SENTENCES (paper, physical PDF page):\n" + "\n".join(
            f"- [{arts[k]['file']}, page {i}] {s}" for k, i, s in picked))
    for k, i in shown_pages:
        parts.append(f"FULL PAGE — {arts[k]['file']}, page {i}\n{arts[k]['pages'][i - 1].strip()[:PAGE_CHARS]}")
    ev = []
    pages_cited = list(dict.fromkeys([(k, i) for k, i, _ in picked[:3]] + shown_pages))[:4]
    for k, i in pages_cited:
        best = next((s for kk, ii, s in picked if kk == k and ii == i), "")
        ev.append(Evidence(arts[k]["sid"], f"{arts[k]['file']}, page {i}", _snippet(best or arts[k]["pages"][i - 1][:200])))
    tr = ToolResult(value="document facts: " + ", ".join(f"{arts[k]['file']} p{i}" for k, i in shown_pages), evidence=ev,
                    notes=calc_lines)
    return "\n\n".join(parts) + "\n\n", [tr]


# ------------------------------------------------------------------------------------- window retrieval (generic)
RULES2 = """ANSWER RULES (documents)
- Answer every part of the question, in the order asked. Start with the direct answer (Yes / No when it is a yes-no question).
- Use ONLY the excerpts below. State each number the question asks for exactly as printed, with its unit, place, year and what it counts; \
when a table row is shown, read the value from the column the question names. Give both numbers when two are compared.
- If the question's premise or a quoted number is wrong, say what the source actually states, and where.
- Keep apart what the source states and what it does not establish (causation, other years, other places).
- Use the CALCULATIONS lines for derived numbers; do not do arithmetic yourself. Say "not stated" only if no excerpt prints the figure.
- Name the page (and table or figure) the number comes from. 2-5 sentences."""


PART_SYS = """You read a few excerpts from a paper or report and answer ONE request using only them.
Copy numbers exactly as printed, with unit, place and year. When a table row is shown, read the value from the column that the request names
(the line 'columns:' lists the column order). If two things are compared, give both values. If the excerpts do not print what is asked,
write NOT FOUND. One or two sentences, no preamble."""


def part_notes(llm, budget, pages, parts, file_of, max_parts=4):
    """One short model call per part of the question, each over a small excerpt set for that part alone (a 2B model reads
    1,500 characters far better than 4,000). Returns [(part, note, windows)]."""
    from . import docretrieve
    out = []
    for part in parts[:max_parts]:
        if budget.calls_left <= 4:
            break
        wins = docretrieve.retrieve_windows(pages, part, "", budget=1800, per_part=2)
        if not wins:
            continue
        msgs = [{"role": "system", "content": PART_SYS},
                {"role": "user", "content": f"REQUEST: {part}\n\nEXCERPTS:\n{docretrieve.render(wins, file_of)}\n\nAnswer the request."}]
        try:
            note = llm.chat(msgs, budget, purpose="doc_part", max_tokens=170).strip()
        except Exception as e:
            if "Budget" in type(e).__name__:
                raise
            continue
        out.append((part, note, wins))
    return out


def block2(q, st=None, llm=None, budget=None):
    """Window-based document facts: per-part retrieval over the pack's papers (docretrieve), code arithmetic on numbers the question prints."""
    from . import docretrieve
    arts = articles(q.pack_id)
    if not arts:
        return "", []
    question = str(q.Question)
    keys = list(arts)
    pages = {k: arts[k]["pages"] for k in keys}
    wins = docretrieve.retrieve_windows(pages, question, str(q.Context) if len(arts) == 1 else "")
    if not wins:
        return "", []
    parts = ["## Computed by code — DOCUMENT FACTS (answer from this block)"]
    calc_lines = question_calcs(question)
    if calc_lines:
        parts.append("CALCULATIONS (arithmetic by code):\n" + "\n".join("- " + x for x in calc_lines))
    parts.append(RULES2)
    notes = []
    if llm is not None and budget is not None and os.environ.get("QALOOP_DOCPARTS", "1") != "0":
        pl = docretrieve.split_parts(question)
        if len(pl) >= 1:
            notes = part_notes(llm, budget, pages, pl, {k: arts[k]["file"] for k in keys})
    if notes:
        parts.append("READINGS OF THE EXCERPTS, one per part of the question (use them; a part marked NOT FOUND may still appear in the excerpts below):\n" +
                     "\n".join(f"- PART: {a}\n  READING: {re.sub(chr(10), ' ', b)}" for a, b, _ in notes))
    parts.append("EXCERPTS (paper, physical PDF page):\n" + docretrieve.render(wins, {k: arts[k]["file"] for k in keys}))
    ev = []
    seen = set()
    for w in wins:
        key = (w["doc"], w["page"])
        if key in seen:
            continue
        seen.add(key)
        first = next((l for l in w["text"].split("\n") if len(l) > 25), w["text"][:120])
        ev.append(Evidence(arts[w["doc"]]["sid"], f"{arts[w['doc']]['file']}, page {w['page']}", _snippet(first)))
        if len(ev) >= 4:
            break
    tr = ToolResult(value="document excerpts: " + ", ".join(f"{arts[k]['file']} p{p}" for k, p in sorted(seen)), evidence=ev, notes=calc_lines)
    return "\n\n".join(parts) + "\n\n", [tr]
