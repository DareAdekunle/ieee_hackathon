"""Generic passage retrieval for document packs (papers, reports): finer windows, one retrieval per part of the question.

No question text, ID or answer is stored here. The steps are plain information retrieval:
  1. pages -> overlapping line windows (about 600 characters; table rows stay together with the lines around them);
  2. the question is split into parts (sentences, 'and'-joined asks); every part is ranked against the windows (BM25 with
     inverse document frequency taken from the pack's own papers; numbers and rare words weigh more);
  3. windows are taken round-robin from the parts so that every part of the question gets its own evidence, and a short
     'table header' (the nearest caption/column line above a table row) is attached to windows that look like table rows;
  4. neighbouring windows from the same page are merged and the result is cut to a character budget.
Physical PDF page numbers are kept for citing.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from citytools import retrieve

WIN_LINES = 9
STRIDE = 4
ROW_LINES = 4
CARRY = 3
RARE_ROWS = 12
MAX_ENTITY_ROWS = 6
BUDGET = 4200
PER_PART = 3

_STOP = set("the a an of to in on for and or is are was were be been it its this that these those with as at by from "
            "what which who how many much does do did can could would should i we you my our your me please just also than "
            "then there their they them not no yes if any all each both between per into about over under up down out "
            "say said says paper study report table figure section page".split())


def _norm(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(text))


def _toks(text: str) -> list[str]:
    return [t for t in retrieve.tokens(_norm(text)) if t not in _STOP]


def split_parts(question: str) -> list[str]:
    """Parts of a question: sentences, and clauses joined by 'and also' / ';' / '?' ; short fragments are dropped."""
    q = re.sub(r"\s+", " ", question.replace("’", "'")).strip()
    parts = [p.strip() for p in re.split(r"(?<=[.?!;])\s+(?=[A-Z0-9“\"'(])", q) if p.strip()]
    out = []
    for p in parts:
        sub = [s.strip() for s in re.split(r",?\s+\b(?:and also|and then|as well as|and how|and what|and which|and whether|and who|and when|and where)\b\s*", p) if s.strip()]
        out += sub if len(sub) > 1 else [p]
    out = [p for p in out if len(_toks(p)) >= 3]
    return out or [q]


def _is_header(l: str) -> bool:
    toks = l.split()
    if not (3 <= len(toks) <= 30) or len(l) > 170 or l.endswith("."):
        return False
    alpha = sum(1 for t in toks if re.search(r"[A-Za-z]", t))
    return alpha / len(toks) >= 0.6 and not re.search(r"\d+\.\d+|\d{3,}", l)


def windows(pages: list[str]) -> list[dict]:
    """Overlapping line windows with their physical page number (1-based), the nearest caption above, and for table rows the
    column-header line of the table. The last lines of a page are repeated at the start of the next page (sentences split by a page break)."""
    out = []
    page_lines = []
    for text in pages:
        page_lines.append([l for l in (re.sub(r"[ \t]+", " ", x).strip() for x in text.split("\n")) if l])
    for pno, lines in enumerate(page_lines, 1):
        carry = page_lines[pno][:CARRY] if pno < len(page_lines) else []
        lines = lines + carry
        head, colhead, since = "", "", 999
        heads, cols = [], []
        for l in lines:
            if re.match(r"^(Table|Figure|Fig\.?)\s+\d+", l) or re.match(r"^\d+(\.\d+)*\s+[A-Z][A-Za-z ,\-]{3,60}$", l):
                head = l[:140]
                if l.startswith("Table"):
                    colhead, since = "", 0
            elif since < 80 and _is_header(l):
                colhead = l
            since += 1
            heads.append(head)
            cols.append(colhead if since < 120 else "")
        n = len(lines)
        i = 0
        while i < max(1, n):
            seg = lines[i:i + WIN_LINES]
            if not seg:
                break
            out.append({"page": pno, "start": i, "end": i + len(seg), "text": "\n".join(seg), "head": heads[i] if i < len(heads) else "",
                        "cols": "", "toks": Counter(_toks(" ".join(seg)))})
            if i + WIN_LINES >= n:
                break
            i += STRIDE
        # table-row windows: a line with two or more numbers plus the next lines (wrapped cells), ranked on its own
        for i, l in enumerate(lines):
            if len(re.findall(r"\d+(?:[.,]\d+)?", l)) >= 2 and len(l) <= 160:
                seg = lines[i:i + ROW_LINES]
                out.append({"page": pno, "start": i, "end": i + len(seg), "text": "\n".join(seg), "head": heads[i] if i < len(heads) else "",
                            "cols": cols[i] if i < len(cols) else "", "toks": Counter(_toks(" ".join(seg))), "row": True})
    return out


def _idf_tables(wins: list[dict]):
    df: Counter = Counter()
    for w in wins:
        df.update(w["toks"].keys())
    return df, len(wins)


def _score(w: dict, qt: list[str], df: Counter, n: int) -> float:
    L = max(1, sum(w["toks"].values()))
    s = 0.0
    for t in qt:
        f = w["toks"].get(t, 0)
        if not f:
            continue
        wt = 2.0 if (re.search(r"\d", t) and len(t) >= 2) else 1.0
        s += wt * math.log(1 + (n + 0.5) / (df.get(t, 0) + 0.5)) * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * L / 60))
    return s


def retrieve_windows(pages_by_doc: dict[str, list[str]], question: str, context: str = "", budget: int = BUDGET,
                     per_part: int = PER_PART) -> list[dict]:
    """Best windows over all given documents: [{'doc','page','text','head','score'}] in page order within each document."""
    allw = []
    for doc, pages in pages_by_doc.items():
        for w in windows(pages):
            w["doc"] = doc
            allw.append(w)
    if not allw:
        return []
    df, n = _idf_tables(allw)
    parts = split_parts(question)
    qparts = [list(dict.fromkeys(_toks(p))) for p in parts]
    whole = list(dict.fromkeys(_toks(question + " " + context)))
    ranked = []
    for qi, qt in enumerate(qparts + [whole]):
        sc = sorted(((_score(w, qt, df, n), j) for j, w in enumerate(allw)), reverse=True)
        ranked.append([j for s, j in sc if s > 0])
    chosen: list[int] = []
    # rows that name a rare term of the question (an entity, a code) and carry numbers: taken first, best match first
    line_df: Counter = Counter()
    for w in allw:
        if w.get("row"):
            line_df.update(set(_toks(w["text"].split("\n")[0])))
    qrare = [t for t in whole if 0 < line_df.get(t, 0) <= RARE_ROWS and (len(t) >= 4 or re.search(r"\d", t))]
    if qrare:
        rows = []
        for j, w in enumerate(allw):
            if not w.get("row"):
                continue
            first = set(_toks(w["text"].split("\n")[0]))
            hit = [t for t in qrare if t in first]
            if hit:
                rows.append((sum(math.log(1 + n / (line_df[t] + 0.5)) for t in hit), j))
        for _, j in sorted(rows, reverse=True)[:MAX_ENTITY_ROWS]:
            chosen.append(j)

    def overlaps(j: int) -> bool:
        a = allw[j]
        if a.get("row"):
            return False
        return any(allw[k]["doc"] == a["doc"] and allw[k]["page"] == a["page"] and not (a["end"] <= allw[k]["start"] or a["start"] >= allw[k]["end"])
                   for k in chosen)
    for rnd in range(per_part):
        for lst in ranked:
            c = 0
            for j in lst:
                if j in chosen or overlaps(j):
                    continue
                chosen.append(j)
                c += 1
                break
        if sum(len(allw[j]["text"]) for j in chosen) >= budget:
            break
    # merge neighbours on the same page, keep within the budget (best-ranked first)
    spans: dict[tuple, list[tuple[int, int]]] = {}
    heads: dict[tuple, str] = {}
    colsd: dict[tuple, str] = {}
    used = 0
    rank_of: dict[tuple, int] = {}
    for pos, j in enumerate(chosen):
        w = allw[j]
        size = len(w["text"])
        if used + size > budget and used > 0:
            continue
        used += size
        spans.setdefault((w["doc"], w["page"]), []).append((w["start"], w["end"]))
        rank_of[(w["doc"], w["page"], w["start"], w["end"])] = pos
        heads.setdefault((w["doc"], w["page"], w["start"]), w["head"])
        if w.get("cols"):
            colsd.setdefault((w["doc"], w["page"], w["start"]), w["cols"])
    out = []
    page_lines = {}
    for (doc, page), sp in spans.items():
        if (doc, page) not in page_lines:
            txt = pages_by_doc[doc][page - 1]
            nxt = pages_by_doc[doc][page] if page < len(pages_by_doc[doc]) else ""
            base = [l for l in (re.sub(r"[ \t]+", " ", x).strip() for x in txt.split("\n")) if l]
            page_lines[(doc, page)] = base + [l for l in (re.sub(r"[ \t]+", " ", x).strip() for x in nxt.split("\n")) if l][:CARRY]
        sp = sorted(sp)
        merged = [list(sp[0])]
        for a, b in sp[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            lines = page_lines[(doc, page)][a:b]
            head = next((heads[(doc, page, s)] for s, e in sp if s == a and heads.get((doc, page, s))), "")
            cols = next((colsd[(doc, page, s)] for s, e in sp if a <= s < b and colsd.get((doc, page, s))), "")
            rk = min([r for (d2, p2, s2, e2), r in rank_of.items() if d2 == doc and p2 == page and s2 >= a and e2 <= b] or [999])
            out.append({"doc": doc, "page": page, "start": a, "text": "\n".join(lines), "head": head, "cols": cols, "rank": rk})
    out.sort(key=lambda x: (x["doc"], x["page"], x["start"]))
    return out


def render(wins: list[dict], file_of: dict[str, str]) -> str:
    parts = []
    for w in wins:
        head = f" — {w['head']}" if w.get("head") and w["head"] not in w["text"] else ""
        cols = f"\ncolumns: {w['cols']}" if w.get("cols") and w["cols"] not in w["text"] else ""
        parts.append(f"[{file_of.get(w['doc'], w['doc'])}, page {w['page']}{head}]{cols}\n{w['text']}")
    return "\n\n".join(parts)
