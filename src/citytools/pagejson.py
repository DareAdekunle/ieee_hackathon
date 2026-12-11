"""Page-level JSON of the document packs' PDFs, and sentence retrieval over it (opt-in: CITYTOOLS_DOCPAGES=1).

Built once per PDF by code and cached in data/index/pagejson_<SRC>.json; rebuild with `scripts/build_pagejson.py`. Nothing is written by
hand and no question is read while building. Structure:

    {"source_id", "file", "pages": [{"page": 9,
        "sections": [{"section": "Results", "subsection": "Critical requirements",
                      "paragraphs": [{"id": "p9.2", "sentences": ["…", "…"]}]}],
        "captions": ["Fig 2. Results for critical requirements at bus stops."],
        "table_text": ["raw lines of table-like blocks (the table rows themselves live in docstore)"]}]}

The text comes from `pdftotext` in reading order (two-column pages are read column by column), running headers/footers are dropped,
line-end hyphens are repaired, headings are found by shape, and the reference list is left out. `search` ranks SENTENCES (BM25 candidates,
cross-encoder order, `unitrerank`) and `passages` prints the best ones grouped by paragraph in reading order with page and section, so the
prompt carries a few exact sentences instead of 900-character blocks.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .core import project_root

HEADINGS = {"abstract", "introduction", "background", "methods", "materials and methods", "method", "results", "discussion",
            "conclusion", "conclusions", "results and discussion", "limitations", "acknowledgments", "acknowledgements",
            "references", "supporting information", "author contributions", "funding", "data availability statement",
            "study area", "study design", "data collection", "data analysis", "statistical analysis", "ethical considerations"}
_RUNNING = re.compile(r"^(PLOS ONE?\s*\|.*|https?://doi\.org/\S+|\d+\s*/\s*\d+|[A-Z][a-z]+ \d{1,2}, \d{4}.*\d+\s*/\s*\d+)$", re.I)
_CAPTION = re.compile(r"^((Fig|Figure|Table)\s*\d+[A-Za-z]?|S\d+ (Fig|Table))\s*[.:]\s", re.I)           # 'Fig 2. …' but not 'Fig 2 shows …'
_ABBR = ("et al", "e.g", "i.e", "vs", "fig", "no", "approx", "cf", "al", "ca", "dr", "mr", "mrs", "st", "inc", "p", "n", "etc")


def _dir() -> Path:
    return Path(project_root()) / "data" / "index"


def _pages_text(path: str) -> list[str]:
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", path], capture_output=True, text=True).stdout).group(1))
    return [subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), path, "-"], capture_output=True, text=True).stdout
            for i in range(1, n + 1)]


def _tabular(lines: list[str]) -> bool:
    if not lines:
        return False
    short_num = sum(1 for ln in lines if len(ln) < 40 and sum(c.isdigit() for c in ln) >= 0.25 * max(len(ln), 1))
    return short_num >= 0.5 * len(lines) and len(lines) >= 3


def _join(lines: list[str], page_text: str) -> str:
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not out:
            out = ln
        elif out.endswith("-") and ln[:1].islower():
            head = re.search(r"([A-Za-z]+)-$", out)
            joined = (head.group(1) + re.match(r"[a-z]+", ln).group(0)) if head and re.match(r"[a-z]+", ln) else ""
            out = out[:-1] + ln if joined and joined in page_text else out + ln          # 'accessi-bility' -> 'accessibility'; 'non-slip' stays
        else:
            out += " " + ln
    return re.sub(r"\s+", " ", out).strip()


def _sentences(par: str) -> list[str]:
    parts, start = [], 0
    for m in re.finditer(r"(?<=[.!?])[\"')\]’”]?\s+(?=[A-Z0-9(‘“\[])", par):
        head = par[start:m.start() + 1]
        last = re.findall(r"([A-Za-z]+)\.$", head)
        if last and last[-1].lower() in _ABBR and len(head) < 400:
            continue
        if re.search(r"\b\d\.$", head) and re.match(r"\d", par[m.end():]):                    # '2. 5' inside a number list
            continue
        parts.append(par[start:m.end()].strip())
        start = m.end()
    parts.append(par[start:].strip())
    return [s for s in parts if len(s) > 2]


def _is_heading(block: list[str]) -> bool:
    if len(block) != 1:
        return False
    t = block[0].strip()
    if t.lower().rstrip(":") in HEADINGS:
        return True
    return (len(t.split()) <= 8 and not t.endswith((".", ",", ";", ":")) and t[:1].isupper() and not _CAPTION.match(t)
            and not re.search(r"\d{2,}", t) and sum(1 for w in t.split() if w[:1].isupper()) >= 1)


def _split_heading_lines(block: list[str]) -> list[list[str]]:
    """Cut a block at heading-like lines: a known section word, or a short unpunctuated line that follows a sentence end and is
    followed by a line starting with a capital letter (a sub-heading printed without a blank line)."""
    out, cur = [], []
    for i, ln in enumerate(block):
        t = ln.strip()
        known = t.lower().rstrip(":") in HEADINGS
        sub = (cur and cur[-1].rstrip().endswith((".", "?", "!")) and 1 <= len(t.split()) <= 7 and not t.endswith((".", ",", ";", ":"))
               and t[:1].isupper() and i + 1 < len(block) and block[i + 1].strip()[:1].isupper() and not re.search(r"\d", t)
               and not _CAPTION.match(t))
        if known or sub:
            if cur:
                out.append(cur)
            out.append([t])
            cur = []
        else:
            cur.append(ln)
    if cur:
        out.append(cur)
    return out


def build(sid: str, file: str, path: str, force: bool = False) -> dict:
    out = _dir() / f"pagejson_{sid}.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    pages, section, sub, in_refs = [], "", "", False
    texts = _pages_text(path)
    for pno, text in enumerate(texts, 1):
        blocks = [[ln for ln in b.split("\n") if ln.strip() and not _RUNNING.match(ln.strip())] for b in re.split(r"\n\s*\n", text)]
        blocks = [x for b in blocks if b for x in _split_heading_lines(b)]
        page = {"page": pno, "sections": [], "captions": [], "table_text": []}
        cur = None
        for bi, b in enumerate(blocks):
            if _is_heading(b) and bi + 1 < len(blocks) + 1:
                h = b[0].strip().rstrip(":")
                if h.lower() in HEADINGS:
                    section, sub = h, ""
                    in_refs = h.lower() == "references" and pno > 0.4 * len(texts)      # a contents-page entry must not switch the text off
                else:
                    sub = h
                cur = None
                continue
            if in_refs:
                continue
            if _CAPTION.match(b[0]):
                page["captions"].append(_join(b, text))
                continue
            if _tabular(b):
                page["table_text"].append("\n".join(b))
                continue
            par = _join(b, text)
            if len(par) < 25:
                continue
            if cur is None or cur["section"] != section or cur["subsection"] != sub:
                cur = {"section": section, "subsection": sub, "paragraphs": []}
                page["sections"].append(cur)
            prev = cur["paragraphs"][-1] if cur["paragraphs"] else None
            if prev is not None and (not prev["_t"].rstrip().endswith((".", "!", "?", ":", ")", "”", '"', "]")) or par[:1].islower()):
                prev["_t"] += " " + par                      # narrow columns break a sentence across blocks: join them
            else:
                cur["paragraphs"].append({"id": f"p{pno}.{len(cur['paragraphs']) + 1}", "_t": par})
        for sec in page["sections"]:
            for pr in sec["paragraphs"]:
                pr["sentences"] = _sentences(pr.pop("_t"))
        pages.append(page)
    doc = {"source_id": sid, "file": file, "pages": pages}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False))
    return doc


@lru_cache(maxsize=32)
def sentence_table(pack_id: str) -> list[dict]:
    """One record per sentence (and per caption) of the pack's PDFs, in reading order, with its page, section and paragraph id."""
    from .core import pack_sources, src_file, src_path
    d = pack_sources(pack_id, "data")
    rows: list[dict] = []
    for s in d[d.family == "document"].Source_ID:
        fn = str(src_file(s))
        if not fn.lower().endswith(".pdf"):
            continue
        doc = build(s, os.path.basename(fn), str(src_path(s)))
        for pg in doc["pages"]:
            for cap in pg["captions"]:
                rows.append({"source_id": s, "file": doc["file"], "page": pg["page"], "section": "caption", "sub": "", "par": f"c{len(rows)}",
                             "i": 0, "text": cap})
            for sec in pg["sections"]:
                for par in sec["paragraphs"]:
                    for i, sen in enumerate(par["sentences"]):
                        rows.append({"source_id": s, "file": doc["file"], "page": pg["page"], "section": sec["section"], "sub": sec["subsection"],
                                     "par": par["id"], "i": i, "text": sen})
    return rows


def search(pack_id: str, question: str, k: int = 10, pool: int = 40) -> list[dict]:
    rows = sentence_table(pack_id)
    if not rows:
        return []
    from . import retrieve, unitrerank
    bm = retrieve._BM25([retrieve.tokens(f"{r['sub']} {r['text']}") for r in rows])
    sc = bm.scores(retrieve.tokens(question))
    sp = scope(pack_id, question) if os.getenv("CITYTOOLS_DOCSCOPE", "1") == "1" else None
    if sp:
        sc = sc * [1.0 if r["source_id"] in sp else 0.0 for r in rows]
    order = sc.argsort()[::-1][:pool]
    cand = pd.DataFrame([dict(rows[i], score=float(sc[i]), idx=int(i)) for i in order if sc[i] > 0])
    if cand.empty:
        return []
    cand = unitrerank.rerank(question, cand) if len(cand) > 1 else cand
    return cand.head(k).to_dict("records")


_PRONOUN = re.compile(r"^(This|These|That|Those|It|They|Of these|Of those|However|Therefore|Thus|Moreover|In contrast|Also|Both|Such)\b")


def passages(pack_id: str, question: str, k: int = 10) -> list[dict]:
    """Best sentences grouped by paragraph, in reading order. Each: {source_id, file, page, section, locator, text}.
    A hit that opens with a back-reference ('This', 'Of these') brings the sentence before it."""
    rows = sentence_table(pack_id)
    hits = search(pack_id, question, k=k)
    take: dict[tuple, set] = {}
    where: dict[tuple, int] = {}
    for h in hits:
        key = (h["source_id"], h["par"], h["page"])
        take.setdefault(key, set()).add(h["idx"])
        if _PRONOUN.match(h["text"]) and h["idx"] > 0 and rows[h["idx"] - 1]["par"] == h["par"]:
            take[key].add(h["idx"] - 1)
        where.setdefault(key, h["idx"])
    out = []
    for key, idxs in sorted(take.items(), key=lambda kv: min(kv[1])):
        idxs = sorted(idxs)
        r0 = rows[idxs[0]]
        txt, prev = "", None
        for i in idxs:
            txt += (" … " if prev is not None and i != prev + 1 else (" " if txt else "")) + rows[i]["text"]
            prev = i
        sec = r0["section"] + (f" > {r0['sub']}" if r0["sub"] else "")
        out.append({"source_id": r0["source_id"], "file": r0["file"], "page": r0["page"], "section": sec,
                    "locator": f"{r0['file']}, page {r0['page']}" + (f", section '{sec}'" if sec and sec != "caption" else ""), "text": txt})
    return out


def block(pack_id: str, question: str, k: int = 10):
    """('## ...' prompt block, [ToolResult]) with the best sentences, grouped by paragraph, in reading order."""
    from .core import Evidence, ToolResult
    ps = passages(pack_id, question, k=k)
    if not ps:
        return "", []
    txt = "## Sentences from the papers (reading order; file, page, section)\n" + "\n".join(f"- [{p['locator']}] {p['text']}" for p in ps) + "\n\n"
    ev = [Evidence(p["source_id"], p["locator"], p["text"][:170]) for p in ps[:3]]
    return txt, [ToolResult(None, None, ev)]


# ---- paper scoping -------------------------------------------------------------------------------------------------------------
_SCOPE_STOP = {"what", "which", "that", "this", "these", "those", "does", "have", "with", "from", "about", "paper", "study", "table",
               "figure", "report", "authors", "result", "results", "should", "would", "could", "there", "their", "they", "than", "then",
               "were", "when", "where", "while", "give", "many", "much", "also", "more", "most", "into", "only", "same", "each", "both",
               "hypothetical", "suppose", "scenario", "percentage", "percent", "number", "count", "share", "total", "between"}


@lru_cache(maxsize=32)
def _paper_vocab(pack_id: str) -> dict:
    """{source_id: Counter of lower-case words} over every sentence and table fact of the pack's PDFs (built from the papers only)."""
    from collections import Counter
    from . import docstore
    voc: dict = {}
    for r in sentence_table(pack_id):
        voc.setdefault(r["source_id"], Counter()).update(re.findall(r"[a-z][a-z\-]{3,}", r["text"].lower()))
    for f in docstore.facts(pack_id):
        voc.setdefault(f["source_id"], Counter()).update(re.findall(r"[a-z][a-z\-]{3,}", (f["text"] or "").lower()))
    return voc


def _stem(pack_id: str, sid: str) -> str:
    for r in sentence_table(pack_id):
        if r["source_id"] == sid:
            return os.path.splitext(r["file"])[0].lower()
    return ""


def scope(pack_id: str, question: str, ratio: float = 1.5) -> set | None:
    """The one paper a question is about, or None when it cannot be told. Score of a paper = sum over the question's content words that
    occur in it of idf (rarer across the pack's papers = heavier); a paper wins only when it beats the runner-up by `ratio`."""
    import math
    voc = _paper_vocab(pack_id)
    if len(voc) < 2:
        return None
    words = {w for w in re.findall(r"[a-z][a-z\-]{3,}", question.lower()) if w not in _SCOPE_STOP}
    n = len(voc)
    score = {}
    for sid, c in voc.items():
        s = 0.0
        for w in words:
            if c.get(w):
                df = sum(1 for cc in voc.values() if cc.get(w))
                s += math.log(1 + n / df) * (1.0 + min(math.log(1 + c[w]), 2.0))
        score[sid] = s
    named = {sid for sid in voc if _stem(pack_id, sid) and re.search(r"\b" + re.escape(_stem(pack_id, sid)) + r"\b", question.lower())}
    for sid in named:                                         # the question names the paper's own file stem ('the Kenya study', 'Burgos stops')
        score[sid] = score[sid] + 50.0
    ranked = sorted(score.items(), key=lambda kv: -kv[1])
    if ranked[0][1] <= 0 or (len(ranked) > 1 and ranked[0][1] < ratio * ranked[1][1]):
        return None
    return {ranked[0][0]}
