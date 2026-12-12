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
            res.extend(f for f in build(s, fn, str(src_path(s))) if len(f.get("label", "")) <= 70)   # a long 'label' is prose the layout parser absorbed
    return res


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower().replace("–", " ").replace("-", " "))


def scoped_facts(pack_id: str, question: str) -> list[dict]:
    """The pack's row facts, limited to the one paper the question is about when that can be told (pagejson.scope)."""
    fs = facts(pack_id)
    if os.getenv("CITYTOOLS_DOCSCOPE", "1") != "1":
        return fs
    from . import pagejson
    sp = pagejson.scope(pack_id, question)
    return [f for f in fs if f["source_id"] in sp] if sp else fs


def search(pack_id: str, question: str, k: int = 8, pool: int = 30) -> list[dict]:
    fs = scoped_facts(pack_id, question)
    if not fs:
        return []
    from . import retrieve, unitrerank
    bm = retrieve._BM25([retrieve.tokens(f["text"]) for f in fs])
    sc = bm.scores(retrieve.tokens(question))
    order = sc.argsort()[::-1][:pool]
    cand = pd.DataFrame([dict(fs[i], score=float(sc[i])) for i in order if sc[i] > 0])
    if cand.empty:
        return []
    cand = unitrerank.rerank(question, cand, min_pool=1)
    cand = cand[cand.get("rerank_score", 1.0) >= FACT_MIN] if "rerank_score" in cand else cand   # irrelevant rows only add noise
    top = cand.head(k).to_dict("records")
    keys = {(t["source_id"], t["locator"]) for t in top}
    named = _named_rows(fs, question)[:6]                        # rows the question names go in, unless the reranker finds them unrelated
    if named:
        nd = unitrerank.rerank(question, pd.DataFrame(named), min_pool=1)
        if "rerank_score" in nd:
            nd = nd[nd["rerank_score"] >= FACT_MIN / 5]
        for f in nd.to_dict("records"):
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
        if cw and f" {' '.join(cw)} " in f" {qn} " and not set(cw) <= {"n", "ci", "95"}:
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
_SUMCHK = re.compile(r"\b(add up|adds up|sum|account\w*|consistent|unaccounted|missing|reconcil\w*|denominator|do not match|doesn't match|total across)\b", re.I)


def calcs(pack_id: str, question: str) -> tuple[list[str], list[dict]]:
    """Generic calculators on rows/columns the question names. Returns (lines, rows used)."""
    fs = scoped_facts(pack_id, question)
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
        top = [h for h in search(pack_id, question, k=8) if h.get("rerank_score", 0.0) >= 0.3]
        hitgroups = {(h["source_id"], h["table"], h["group"]) for h in top}
        groups: dict[tuple, list[dict]] = {}
        for f in fs:
            if f["cols"] and re.match(r"^\d[\d,]*\s*\(", f["cols"][0][1]):
                groups.setdefault((f["source_id"], f["table"], f["group"]), []).append(f)
        for (sid, tb, gp), rows in groups.items():
            hit = [r for r in rows if r in named] or ([r for r in rows if set(w for w in _words(gp) if w not in _STOP) & qw and len(_words(gp)) <= 6]) \
                or (rows if (sid, tb, gp) in hitgroups else [])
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


_COUNTPCT = re.compile(r"^\s*(\d[\d,]*)\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*$")
LEAD_MIN = float(os.getenv("CITYTOOLS_LEAD_MIN", "0.3"))          # cross-encoder relevance (0-1) a row needs to lead the answer


def lead_lines(hits: list[dict], question: str, n: int = 2) -> list[str]:
    """Plain 'count N = P % of n = M' lines for the best-matching count rows, so the answer's numbers come first and labelled.
    Only rows the cross-encoder rates as relevant (>= LEAD_MIN) lead; the row's own table, group and label are named."""
    out, seen = [], set()
    for h in hits:
        if h.get("rerank_score", 0.0) < LEAD_MIN or len(out) >= n:
            continue
        cols = h.get("cols") or []
        m = _COUNTPCT.match(cols[0][1]) if cols else None
        if not m:
            continue
        key = (h["source_id"], h["table"], h["group"], h["label"])
        if key in seen:
            continue
        seen.add(key)
        c, p = m.group(1), m.group(2)
        nn = h.get("n")
        grp = f" / {h['group']}" if h.get("group") else ""
        out.append(f"{h['table'].split('.')[0]}{grp} / {h['label']}: count {c} = {p}%" + (f" of n = {int(nn):,}" if nn else "") + f" (page {h['page']})")
    return out


def order_lines(cl: list[str], question: str) -> list[str]:
    """When the question asks for an order ('prioritise', 'rank', 'largest first') and complements were computed for several rows,
    state the order by value: 'ORDER (largest first): Wajir 75.79 > Garissa 64.65 > Mandera 59.28'."""
    if not re.search(r"\b(order|rank|prioriti[sz]e|largest|highest|lowest|smallest|first)\b", question, re.I):
        return []
    vals = []
    for ln in cl:
        m = re.match(r"\s*(.+?): 100 - [\d.,]+ = ([\d.,]+) \(the share outside", ln)
        if m:
            lab = re.sub(r"^(north|south|east|west)?\s*\d+\s*", "", m.group(1), flags=re.I).strip() or m.group(1)
            vals.append((lab, float(m.group(2).replace(",", ""))))
    if len(vals) < 2:
        return []
    vals.sort(key=lambda t: -t[1])
    return ["ORDER (largest first): " + " > ".join(f"{a} {_fmt(b)}" for a, b in vals)]


def block(pack_id: str, question: str, k: int = 8):
    """('## ...' prompt block, [ToolResult]) with the nearest table rows and the calculator lines."""
    from .core import Evidence, ToolResult
    hits = search(pack_id, question, k=k)
    cl, used = calcs(pack_id, question)
    if not hits and not cl:
        return "", []
    txt = ""
    if os.getenv("CITYTOOLS_DOCLEADS", "0") == "1":                # opt-in: code-made lead lines first
        ld = lead_lines(hits, question) + order_lines(cl, question)
        if ld:
            txt += "## ANSWER LEADS (numbers read from the tables by code; use these first)\n" + "\n".join("- " + x for x in ld) + "\n\n"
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


# ---- deterministic answer sentences ----------------------------------------------------------------------------------------------
_PASSQ = re.compile(r"qualif|\bpass|\bfail|\bmeets?\b|accept|eligib|satisf|exceed", re.I)
_THLINE = re.compile(r"\s*(.+?): (upper|lower|point) value (\S+) vs threshold (.+?) (\S+) -> (MEETS|does NOT meet) the condition")
_OUTSIDE = re.compile(r"\b(outside|beyond|not within|remaining)\b", re.I)
_CMPLINE = re.compile(r"\s*(.+?): 100 - ([\d.,]+) = ([\d.,]+) \(the share outside[^)]*\)(?:; at the bounds: 100 - ([\d.,]+) = ([\d.,]+) and 100 - ([\d.,]+) = ([\d.,]+))?")


def _short(lab: str) -> str:
    return re.sub(r"^(north|south|east|west)?\s*\d+\s*", "", lab, flags=re.I).strip() or lab


_LAST_ROWS: list[dict] = []


def last_evidence() -> list[str]:
    """Evidence lines ('SRC | file, page N, Table row | group - label: value') for the table rows the last `render` call used."""
    out, seen = [], set()
    for r in _LAST_ROWS:
        key = (r["source_id"], r["locator"])
        if key in seen:
            continue
        seen.add(key)
        vals = "; ".join(f"{c + ' ' if c else ''}{v}" for c, v in r.get("cols", [])[:4])
        g = (r.get("group") or "").strip()
        out.append(f"{r['source_id']} | {r['locator']} | {(g + ' - ') if g else ''}{r['label']}: {vals}"[:230])
    return out[:4]


def render(pack_id: str, question: str, answer: str) -> tuple[str, str | None]:
    """Deterministic wording for the cases the calculators decide completely. Returns (answer, kind); kind is None when the answer is kept.
    threshold ('who qualifies'): always the code's verdict; order ('prioritise by the share outside'): always the code's order;
    complement / group sum: the code's sentence when the answer lacks its key number."""
    _LAST_ROWS.clear()
    lines, used_rows = calcs(pack_id, question)
    _LAST_ROWS.extend(used_rows)
    if not lines:
        return _count_share(pack_id, question, answer)
    # 1) thresholds
    th = [m for m in (_THLINE.match(l) for l in lines) if m]
    if th and _PASSQ.search(question):
        which = th[0].group(2)
        what = {"upper": "upper end of the range", "lower": "lower end of the range", "point": "value"}[which]
        op, t = th[0].group(4), th[0].group(5)
        ok = [(_short(m.group(1)), m.group(3)) for m in th if m.group(6) == "MEETS"]
        bad = [(_short(m.group(1)), m.group(3)) for m in th if m.group(6) != "MEETS"]
        a = (f"Only {ok[0][0]} qualifies" if len(ok) == 1 else ("Qualifying: " + ", ".join(n for n, _ in ok)) if ok else "None qualifies")
        if ok:
            a += f": its {what} is {ok[0][1]}" if len(ok) == 1 else ""
            a += f", {op} {t}" if len(ok) == 1 else ""
        a += "." if not bad else ". Does not qualify: " + "; ".join(f"{n} ({what} {v})" for n, v in bad) + "."
        return a, "threshold"
    # 2) complements
    cm = [m for m in (_CMPLINE.match(l) for l in lines) if m]
    if cm and _OUTSIDE.search(question):
        vals = [(_short(m.group(1)), m.group(3)) for m in cm]
        if len(vals) >= 2 and re.search(r"\b(order|rank|prioriti[sz]e|largest|highest)\b", question, re.I) and not re.search(r"\b(smallest|lowest|least)\b", question, re.I):
            vs = sorted(vals, key=lambda t: -float(t[1].replace(",", "")))
            return "Order by the share outside, largest first: " + ", ".join(f"{n} {v}%" for n, v in vs) + ".", "order"
        if len(vals) == 1:
            n, v = vals[0]
            m0 = cm[0]
            sent = f"{n}: {v}% are outside (100 minus the {m0.group(2)}%)"
            if m0.group(4) and re.search(r"range|interval|uncertain|bound", question, re.I):
                lo_, hi_ = sorted([m0.group(5), m0.group(7)], key=lambda t: float(t.replace(",", "")))
                sent += f"; carrying the printed range through gives {lo_}% to {hi_}%"
                if re.search(r"confidence", question, re.I):
                    sent += " (the printed bracket is an uncertainty range, not a 95% confidence interval)"
            sent += "."
            if v not in _nums_of(answer) and v.replace(",", "") not in _nums_of(answer):
                return sent, "complement"
        return answer, None
    # 3) group sums
    for l in lines:
        m = re.search(r": (.+?) = ([\d,.]+); stated n = ([\d,]+); unaccounted = [\d,]+ - [\d,.]+ = ([\d,.]+)", l)
        if m and _SUMCHK.search(question):
            parts, S, n, miss = m.group(1), m.group(2), m.group(3), m.group(4)
            if miss.replace(",", "") in ("0", "0.0"):
                return answer, None
            sent = f"{parts} = {S}, against a stated n of {n}, so {miss} {'is' if miss.replace(',', '') == '1' else 'are'} unaccounted for"
            if re.search(r"denominator", question, re.I):
                sent += f"; the printed percentages are consistent with a denominator of {S}, not {n}"
            sent += "."
            have = _nums_of(answer)
            if miss.replace(",", "") not in have or (re.search(r"denominator", question, re.I) and S.replace(",", "") not in have):
                return sent, "sum"
            return answer, None
    return _count_share(pack_id, question, answer)


_HOWMANY = re.compile(r"\b(how many|what (?:share|percent\w*|proportion|fraction)|count and percent\w*)\b", re.I)
_DECLINE = re.compile(r"\b(not (?:provided|available|reported|stated|given|specified|found|included|listed|identified)|no (?:data|information|figure|value|count|number)|"
                      r"cannot|can't|unable|does not (?:state|provide|report|give|specify|contain)|insufficient|unclear)\b", re.I)
_NOCS = re.compile(r"\b(at least|at most|combined|in total|altogether|or more|or fewer|whole|entire|overall|all respondents|full sample)\b", re.I)   # sums or other denominators: not one printed row
CS_MIN = float(os.getenv("CITYTOOLS_CS_MIN", "0.85"))               # cross-encoder relevance a row needs to be read out as the answer


def _count_share(pack_id: str, question: str, answer: str) -> tuple[str, str | None]:
    """'How many ... and what share': read the best-matching 'count (percent)' rows of one table group out as 'N of n = P %'.
    The code's sentence replaces the model's answer only when the model declined or left out the count; otherwise the answer stays."""
    if not _HOWMANY.search(question) or _NOCS.search(question):
        return answer, None
    hits = [h for h in search(pack_id, question, k=8) if h.get("rerank_score", 0.0) >= CS_MIN and h.get("cols") and _COUNTPCT.match(h["cols"][0][1])]
    if not hits:
        return answer, None
    key = (hits[0]["source_id"], hits[0]["table"], hits[0]["group"])
    rows = [h for h in hits if (h["source_id"], h["table"], h["group"]) == key][:3]
    parts, counts = [], []
    for h in rows:
        m = _COUNTPCT.match(h["cols"][0][1])
        c, pp = float(m.group(1).replace(",", "")), m.group(2)
        n = h.get("n")
        counts.append(_fmt(c))
        seg = f"{(h.get('group') or '').split('(n')[0].strip()} - {h['label']}: {m.group(1)}" if h.get("group") else f"{h['label']}: {m.group(1)}"
        if n:
            seg += f" of {int(n):,} = {_fmt(100 * c / n)}% (printed {pp}%)"
        else:
            seg += f" (printed {pp}%)"
        parts.append(seg)
    have = set(_nums_of(answer))
    if not (_DECLINE.search(answer) or any(c.replace(",", "") not in have for c in counts[:1])):
        return answer, None
    _LAST_ROWS.clear(); _LAST_ROWS.extend(rows)
    return "; ".join(parts) + f" (page {rows[0]['page']}, {rows[0]['table'].split('.')[0]}).", "count_share"

