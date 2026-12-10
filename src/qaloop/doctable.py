"""Generic table calculator for PDF document packs (papers, reports). No question text, ID or answer is stored here.

  1. `pdftotext -layout` (poppler, non-generative) keeps table columns aligned; each page is parsed into tables:
     caption ("Table N. ..."), column header, group headings and rows (label + value cells). Parsed once, cached in data/index.
  2. For a question, rows whose label / group / caption share rare words with the question are matched (BM25-style idf over all
     rows of the pack's papers); each value is printed with its table, group and column header, so the model never has to align columns.
  3. Code computes what a reader would otherwise do by eye: the implied denominator of an 'n (p%)' cell, the sum of a group's rows
     against the caption's N, and the same-column difference / ratio of two matched rows.
  4. `answer_format(question)` picks a short answer-format instruction by question type (yes/no, count, comparison, percentage,
     premise check), decided from the wording by rules.
Everything is computed from the PDFs at inference time.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

from citytools.core import Evidence, ToolResult, project_root, src_path

from . import docphase, docretrieve

NUM = re.compile(r"^[<>≤≥~]?\s*-?\d[\d,]*(?:\.\d+)?\s*%?$")
CAP = re.compile(r"^\s*(Table)\s+(S?\d+)[.:]?\s*(.*)$")
MAX_ROWS = 10


# ------------------------------------------------------------------------------------------------ parsing
def _layout_pages(sid: str) -> list[str]:
    out = subprocess.run(["pdftotext", "-layout", str(src_path(sid)), "-"], capture_output=True, text=True).stdout
    return out.split("\f")


def _cells(line: str) -> list[str]:
    return [c for c in re.split(r"\s{2,}", line.strip()) if c]


def _has_num(c: str) -> bool:
    return bool(re.search(r"\d", c))


def parse_tables(pages: list[str]) -> list[dict]:
    tables = []
    for pno, text in enumerate(pages, 1):
        cur = None
        blank = 0
        group = ""
        for raw in text.split("\n"):
            line = raw.rstrip()
            if not line.strip():
                blank += 1
                if cur and blank >= 3:
                    tables.append(cur)
                    cur = None
                continue
            blank = 0
            m = CAP.match(line)
            if m and len(_cells(line)) <= 2:
                if cur:
                    tables.append(cur)
                cur = {"page": pno, "no": m.group(2), "caption": (m.group(1) + " " + m.group(2) + ". " + m.group(3)).strip(),
                       "header": [], "rows": []}
                group = ""
                continue
            if cur is None:
                continue
            cells = _cells(line)
            if len(cells) == 1:
                c = cells[0]
                if len(c) > 95 or c.endswith("."):          # prose or a wrapped caption/footnote: the table ended
                    if cur["rows"]:
                        tables.append(cur)
                        cur = None
                    else:
                        cur["caption"] += " " + c
                    continue
                if not _has_num(c) or len(c) < 40:
                    group = c if not cur["rows"] or not NUM.match(c) else group
                    continue
            if len(cells) >= 2 and any(_has_num(c) for c in cells[1:]):
                cur["rows"].append({"group": group, "label": cells[0], "values": cells[1:]})
            elif len(cells) >= 2 and not cur["rows"]:
                cur["header"] = cells
        if cur:
            tables.append(cur)
            cur = None
    return [t for t in tables if len(t["rows"]) >= 2]


def tables_of(sid: str) -> list[dict]:
    cache = Path(project_root()) / "data" / "index" / f"doctables_{sid}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    t = parse_tables(_layout_pages(sid))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(t))
    return t


# ------------------------------------------------------------------------------------------------ matching
_STOP = docretrieve._STOP


def _toks(s: str) -> list[str]:
    return [t for t in docretrieve._toks(s) if t not in _STOP]


def _first_int(v: str):
    m = re.match(r"^\D*(\d[\d,]*)(?:\.\d+)?", v)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _fmt(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1e5 else f"{x:,.0f}"


def _row_line(art: dict, t: dict, r: dict) -> str:
    head = t["header"]
    vals = r["values"]
    if head and len(head) in (len(vals), len(vals) + 1):
        hh = head[-len(vals):]
        cellstr = "; ".join(f"{h} = {v}" for h, v in zip(hh, vals))
    else:
        cellstr = " | ".join(vals)
        if head:
            cellstr += f"   (columns: {' | '.join(head)})"
    g = f" [{r['group']}]" if r["group"] else ""
    extra = ""
    for v in vals[:1]:
        m = re.match(r"^\D*(\d[\d,]*)\s*\(\s*(\d+(?:\.\d+)?)\s*%?\s*\)", v)
        if m:
            n, p = float(m.group(1).replace(",", "")), float(m.group(2))
            if p > 0:
                extra = f"   [implied denominator: {_fmt(n)} / {p / 100:g} = {_fmt(n / (p / 100))}]"
    return f"{art['file']}, page {t['page']}, {t['caption'][:90]}{g} | {r['label']} | {cellstr}{extra}"


def facts(question: str, pack_id: str):
    arts = docphase.articles(pack_id)
    if not arts:
        return [], []
    rows = []
    for k, a in arts.items():
        for t in tables_of(a["sid"]):
            for r in t["rows"]:
                rows.append((a, t, r, Counter(_toks(f"{r['label']} {r['group']}")), Counter(_toks(t["caption"] + " " + " ".join(t["header"])))))
    if not rows:
        return [], []
    df: Counter = Counter()
    for _, _, _, lt, ct in rows:
        df.update(set(lt) | set(ct))
    n = len(rows)
    qt = list(dict.fromkeys(_toks(question)))
    qnum = set(re.findall(r"\d+(?:\.\d+)?", question.replace(",", "")))
    scored = []
    for i, (a, t, r, lt, ct) in enumerate(rows):
        s = 0.0
        hit_label = 0
        for w in qt:
            if w in lt:
                s += 1.6 * math.log(1 + n / (df[w] + 0.5)); hit_label += 1
            elif w in ct:
                s += 0.35 * math.log(1 + n / (df[w] + 0.5))
        cellnums = set(re.findall(r"\d+(?:\.\d+)?", " ".join(r["values"]).replace(",", "")))
        s += 1.0 * len(qnum & cellnums)
        if hit_label and s > 2.0:
            scored.append((s, i))
    scored.sort(reverse=True)
    pick = [rows[i] for _, i in scored[:MAX_ROWS]]
    if not pick:
        return [], []
    lines, ev = [], []
    seen_groups = set()
    for a, t, r, _, _ in pick:
        lines.append(_row_line(a, t, r))
        ev.append(Evidence(a["sid"], f"{a['file']}, page {t['page']}, {t['caption'][:60]}", f"row {r['label']}: {' | '.join(r['values'])[:80]}"))
        key = (a["sid"], t["page"], t["no"], r["group"])
        if key in seen_groups:
            continue
        seen_groups.add(key)
        grp = [x for x in t["rows"] if x["group"] == r["group"] and _first_int(x["values"][0]) is not None]
        if len(grp) >= 2:
            ns = [_first_int(x["values"][0]) for x in grp]
            tot = sum(ns)
            nmatch = re.search(r"\b[Nn]\s*=\s*(\d[\d,]*)", t["caption"])
            cap = f"; caption N = {nmatch.group(1)}; N minus sum = {_fmt(float(nmatch.group(1).replace(',', '')) - tot)}" if nmatch else ""
            lines.append(f"{a['file']}, page {t['page']}, {t['caption'][:60]} [{r['group'] or 'rows'}] | SUM of the first value column over "
                         f"{', '.join(x['label'] for x in grp)} = {_fmt(tot)}{cap}")
    # same-column difference / ratio for the two best rows in one table
    if len(pick) >= 2 and pick[0][1] is pick[1][1]:
        r1, r2 = pick[0][2], pick[1][2]
        v1, v2 = _first_num(r1["values"]), _first_num(r2["values"])
        if v1 is not None and v2 is not None:
            lines.append(f"{pick[0][0]['file']}, page {pick[0][1]['page']} | first value column: {r1['label']} {_fmt(v1)} vs {r2['label']} {_fmt(v2)}; "
                         f"difference {_fmt(abs(v1 - v2))}" + (f"; ratio {_fmt(max(v1, v2) / min(v1, v2))}" if min(v1, v2) else ""))
    return lines, ev


def _first_num(vals: list[str]):
    for v in vals:
        m = re.match(r"^\D*?(-?\d[\d,]*(?:\.\d+)?)", v)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                return None
    return None


# ------------------------------------------------------------------------------------------------ answer format by question type
def qtype(question: str) -> str:
    q = question.strip().lower()
    if re.search(r"\b(how many|number of|count of)\b", q):
        return "count"
    if re.search(r"\b(denominator|add up|adds up|consistent with|inconsistent|reconcile|unaccounted)\b", q):
        return "reconcile"
    if re.match(r"^(is|are|does|do|did|can|could|would|should|was|were|has|have|will)\b", q) or re.search(r"\b(is it correct|is that right|true that|justify|supports?)\b", q):
        return "yesno"
    if re.search(r"\b(percent|percentage|share|proportion|%)", q):
        return "percent"
    if re.search(r"\b(higher|lower|larger|smaller|more than|less than|compare|versus|vs\.?|difference|gap|greater|fewer|than)\b", q):
        return "compare"
    return "lookup"


FORMATS = {
    "yesno": "Open with Yes or No, then give the printed figure(s) that decide it and the page. If a quoted figure is wrong or only partly supported, say what the paper prints.",
    "count": "Give the count as a number first, then say what was counted and where (table / page). Use the sums computed by code.",
    "reconcile": "State the shortfall or the implied denominator from the 'computed by code' lines, then the printed figure it is compared with.",
    "percent": "Give each percentage exactly as printed (with its denominator if stated), and any code-computed gap in percentage points.",
    "compare": "Give BOTH values being compared, each with its unit and place, then which is higher/lower and the difference from the code lines.",
    "lookup": "Give the asked value exactly as printed, with unit, row and column, and the page.",
}


KEEP = " Also state each source figure you rely on (value, unit, page), including percentages and totals the question mentions; never drop a figure that the printed text gives."


def answer_format(question: str) -> str:
    return FORMATS[qtype(question)] + KEEP


def block(q, st=None, llm=None, budget=None):
    question = str(q.Question)
    lines, ev = facts(question, q.pack_id)
    parts = ["## Computed by code — TABLE FACTS (parsed from the paper's tables; every value is labelled with its table, group and column)"]
    if lines:
        parts.append("\n".join("- " + l for l in lines))
    parts.append("ANSWER FORMAT: " + answer_format(question))
    tr = ToolResult(value=f"table facts: {len(lines)} lines", evidence=ev, notes=lines)
    return "\n\n".join(parts) + "\n\n", [tr] if ev else []
