"""Fact store for document packs: every PDF table row as one short, self-contained line, plus reusable calculators.

Built once per PDF by code (`doclayout`, `pdftotext -layout`) and cached in data/index/docstore_<SRC>.json; rebuild with
`scripts/build_docstore.py`. Nothing is written by hand and no question is read while building.

At question time `search` returns the rows closest to the question (BM25 candidates, cross-encoder order) and `calcs` runs
generic calculators on rows the QUESTION names: the rows whose label appears in the question, the columns whose header
appears in the question. Calculators: values side by side, difference and ratio, the complement of a percentage, count and
percentage splits with their implied denominator, and the sum of a group's counts against its stated n.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .core import project_root, round_half_up

import os
FACT_MIN = float(os.getenv("CITYTOOLS_FACT_MIN", "0.05"))     # cross-encoder relevance (0-1) a table row needs to be shown
_STOP = {"the", "and", "of", "in", "for", "a", "an", "to", "with", "by", "at", "or", "on", "is", "are", "per", "total"}


def _dir() -> Path:
    return Path(project_root()) / "data" / "index"


def build(sid: str, file: str, path: str, force: bool = False) -> list[dict]:
    out = _dir() / f"docstore_{sid}.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    from . import doclayout
    facts = doclayout.tables_and_facts(path, file)
    for f in facts:
        f["source_id"] = sid
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(facts))
    return facts


@lru_cache(maxsize=32)
def facts(pack_id: str) -> list[dict]:
    from citytools.core import pack_sources, src_file, src_path
    d = pack_sources(pack_id, "data")
    res: list[dict] = []
    for s in d[d.family == "document"].Source_ID:
        fn = str(src_file(s))
        if fn.lower().endswith(".pdf"):
            res.extend(build(s, fn, str(src_path(s))))
    return res


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower().replace("–", " ").replace("-", " "))


def search(pack_id: str, question: str, k: int = 8, pool: int = 30) -> list[dict]:
    fs = facts(pack_id)
    if not fs:
        return []
    from . import retrieve, unitrerank
    bm = retrieve._BM25([retrieve.tokens(f["text"]) for f in fs])
    sc = bm.scores(retrieve.tokens(question))
    order = sc.argsort()[::-1][:pool]
    cand = pd.DataFrame([dict(fs[i], score=float(sc[i])) for i in order if sc[i] > 0])
    if cand.empty:
        return []
    cand = unitrerank.rerank(question, cand) if len(cand) > 1 else cand
    cand = cand[cand.get("rerank_score", 1.0) >= FACT_MIN] if "rerank_score" in cand else cand   # irrelevant rows only add noise
    top = cand.head(k).to_dict("records")
    keys = {(t["source_id"], t["locator"]) for t in top}
    for f in _named_rows(fs, question)[:6]:                      # rows the question names always go in
        if (f["source_id"], f["locator"]) not in keys:
            top.insert(0, f); keys.add((f["source_id"], f["locator"]))
    return top[:k + 4]


def _num(s: str) -> float | None:
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", s.replace(" ", ""))
    return float(m.group(0).replace(",", "")) if m else None


def _fmt(x: float) -> str:
    x = round_half_up(x, 2)
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1e15 else str(x)


def _named_rows(fs: list[dict], question: str) -> list[dict]:
    """Rows whose label (every alphabetic word of it) appears in the question."""
    qw = set(_words(question))
    out = []
    for f in fs:
        lw = [w for w in _words(f["label"]) if not w.isdigit()]
        lw = [w for w in lw if w not in _STOP]
        if lw and len(" ".join(lw)) >= 3 and all(w in qw for w in lw) and (len(lw) > 1 or len(lw[0]) >= 4):
            out.append(f)
    return out


def _named_cols(f: dict, qtext: str) -> list[int]:
    qn = " ".join(_words(qtext))
    idx = []
    for i, (col, _) in enumerate(f["cols"]):
        cw = [w for w in _words(col) if w not in _STOP]
        cw = [w for w in _words(col) if w not in _STOP - {"total"}]
        if cw and " ".join(cw) in qn and not set(cw) <= {"n", "ci", "95"}:
            idx.append(i)
    return idx


_RANGE = re.compile(r"[\[(]\s*(-?\d[\d,]*(?:\.\d+)?)\s*(?:[–\-]|,|to)\s*(-?\d[\d,]*(?:\.\d+)?)\s*[\])]")
_THRESH = re.compile(r"\b(below|under|less than|lower than|above|over|more than|greater than|at least|at most|no more than)\s+(-?\d[\d,]*(?:\.\d+)?)\s*%?", re.I)


def _threshold_lines(items: list, question: str) -> list[str]:
    """'below 30% even at the upper end of the published range' -> the bound used and pass/fail per named row."""
    m = _THRESH.search(question)
    if not m:
        return []
    op, t = m.group(1).lower(), float(m.group(2).replace(",", ""))
    low = op in ("below", "under", "less than", "lower than", "at most", "no more than")
    ql = question.lower()
    which = "upper" if "upper" in ql else ("lower" if "lower end" in ql or "lower bound" in ql else "point")
    out = []
    for lab, (col, raw, v) in items:
        r = _RANGE.search(raw)
        x = v
        if r and which != "point":
            a, b = float(r.group(1).replace(",", "")), float(r.group(2).replace(",", ""))
            x = max(a, b) if which == "upper" else min(a, b)
        ok = x < t if op in ("below", "under", "less than", "lower than") else (x <= t if op in ("at most", "no more than") else (x > t if op in ("above", "over", "more than", "greater than") else x >= t))
        out.append(f"  {lab}: {which} value {_fmt(x)} vs threshold {op} {_fmt(t)} -> {'MEETS' if ok else 'does NOT meet'} the condition")
    return out


_COMPLEMENT = re.compile(r"\b(outside|beyond|not within|remaining|excluded|left out|more than)\b", re.I)
_SUMCHK = re.compile(r"\b(add up|adds up|sum|account|consistent|unaccounted|missing|reconcil|denominator|do not match|doesn't match)\b", re.I)


def calcs(pack_id: str, question: str) -> tuple[list[str], list[dict]]:
    """Generic calculators on rows/columns the question names. Returns (lines, rows used)."""
    fs = facts(pack_id)
    lines, used = [], []
    if not fs:
        return lines, used
    named = _named_rows(fs, question)
    by_table: dict[tuple, list[dict]] = {}
    for f in named:
        by_table.setdefault((f["source_id"], f["table"]), []).append(f)
    for (_, tb), rows in by_table.items():
        cols = sorted({i for r in rows for i in _named_cols(r, question)})

        # complement ("outside the one-hour zone") for a single named row
        for ci in cols:
            vals = []
            for r in rows:
                if ci < len(r["cols"]):
                    v = _num(r["cols"][ci][1])
                    if v is not None:
                        vals.append((r, r["cols"][ci][0], r["cols"][ci][1], v))
            if not vals:
                continue
            used += [v[0] for v in vals]
            seen = {}
            for r, col, raw, v in vals:
                seen.setdefault(r["label"], (col, raw, v))
            items = list(seen.items())
            lines.append(f"{tb[:70]} - column {items[0][1][0]}: " + "; ".join(f"{lab} = {raw}" for lab, (_, raw, _) in items))
            if len(items) >= 2:
                (la, (_, _, va)), (lb, (_, _, vb)) = items[0], items[1]
                lo, hi = (la, lb) if va < vb else (lb, la)
                lines.append(f"  lower: {lo}; higher: {hi}; difference = {_fmt(abs(va - vb))}; ratio {la}/{lb} = {_fmt(va / vb) if vb else 'n/a'}")
            lines += _threshold_lines(items, question)
            if _COMPLEMENT.search(question):
                for lab, (col, raw, v) in items:
                    if 0 <= v <= 100:
                        rg = _RANGE.search(raw)
                        extra = ""
                        if rg:
                            a, b = float(rg.group(1).replace(",", "")), float(rg.group(2).replace(",", ""))
                            extra = f"; at the bounds: 100 - {_fmt(b)} = {_fmt(100 - b)} and 100 - {_fmt(a)} = {_fmt(100 - a)}"
                        lines.append(f"  {lab}: 100 - {_fmt(v)} = {_fmt(100 - v)} (the share outside, taking {raw.split('[')[0].strip()} as the share inside){extra}")
    # group sums against the stated n
    if _SUMCHK.search(question):
        qw = set(_words(question))
        groups: dict[tuple, list[dict]] = {}
        for f in fs:
            if f["cols"] and re.match(r"^\d[\d,]*\s*\(", f["cols"][0][1]):
                groups.setdefault((f["source_id"], f["table"], f["group"]), []).append(f)
        for (sid, tb, gp), rows in groups.items():
            hit = [r for r in rows if r in named] or ([r for r in rows if set(w for w in _words(gp) if w not in _STOP) & qw and len(_words(gp)) <= 6])
            if not hit or len(rows) < 2:
                continue
            counts = [(r["label"], _num(r["cols"][0][1])) for r in rows]
            S = sum(c for _, c in counts if c is not None)
            n = rows[0].get("n")
            line = f"{tb[:60]} - {gp or 'rows'}: " + " + ".join(f"{lab} {_fmt(c)}" for lab, c in counts) + f" = {_fmt(S)}"
            if n:
                line += f"; stated n = {n:,}; unaccounted = {n:,} - {_fmt(S)} = {_fmt(n - S)}"
            lines.append(line)
            used += rows[:1]
    return lines, used


def block(pack_id: str, question: str, k: int = 8):
    """('## ...' prompt block, [ToolResult]) with the nearest table rows and the calculator lines."""
    from .core import Evidence, ToolResult
    hits = search(pack_id, question, k=k)
    cl, used = calcs(pack_id, question)
    if not hits and not cl:
        return "", []
    txt = ""
    if hits:
        txt += "## Table rows from the PDFs (one line per row; header and group attached)\n" + "\n".join(
            f"- [{h['locator']}] {h['text']}" for h in hits) + "\n\n"
    if cl:
        txt += "## Computed by code (calculators on the table rows the question names)\n" + "\n".join("- " + x for x in cl) + "\n\n"
    ev, seen = [], set()
    for h in (used[:3] + hits[:2]):
        key = (h["source_id"], h["locator"])
        if key in seen:
            continue
        seen.add(key)
        ev.append(Evidence(h["source_id"], h["locator"], h["text"][:170]))
    return txt, [ToolResult(None, None, ev)]


_KEYNUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def _nums_of(text: str) -> list[str]:
    out = []
    for m in _KEYNUM.findall(text):
        t = m.replace(",", "")
        if len(t.replace(".", "").lstrip("-")) >= 2:
            out.append(t)
    return out


def append_missing(pack_id: str, question: str, answer: str) -> str:
    """Add the figures the calculators computed for rows/columns the QUESTION names, when the answer leaves them out.
    Each added sentence comes straight from the table (value, range bounds, pass/fail, complement, unaccounted count)."""
    lines, used = calcs(pack_id, question)
    have = set(_nums_of(answer))
    add = []
    for ln in lines:
        t = ln.strip()
        if not (t.startswith("lower:") or "MEETS" in t or "does NOT meet" in t or "unaccounted" in t or "100 -" in t):
            if " - column " in t:                                   # 'Table 3 ... - column Scenario 7: 8 Wajir = 24.21[21.47-27.23]; ...'
                body = t.split(": ", 1)[1] if ": " in t else t
                if any(n not in have for n in _nums_of(body)):
                    add.append(body.rstrip("."))
            continue
        if t.startswith("lower:"):
            continue
        body = t if "unaccounted" not in t else t.split(": ", 1)[-1]
        if any(n not in have for n in _nums_of(body)):
            add.append(body.rstrip("."))
    if not add:
        return answer
    return answer.rstrip() + " Figures from the table: " + "; ".join(add) + "."
