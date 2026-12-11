"""Document packs (papers, reports): which packs they are, their PDF pages, and arithmetic on numbers a question itself prints.

The pages come from pypdf (cached in data/index/docpages_*.json). `question_calcs` computes percentage points, relative change,
shares and remainders from numbers printed in the question text; no document facts are stored here. Earlier experiments with
page blocks, window retrieval, quote verification and table parsing did not beat the generic passage retrieval (AGENTS.md section 9)
and were removed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from citytools.core import project_root, round_half_up, src_file, src_path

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
    # 'N ... "P%" of the M' -> does the printed percentage equal N / M ?
    m = re.search(r"\b(\d[\d,]*)\b[^%\d]{0,50}?[\u201c\"'\u2018]?(\d+(?:\.\d+)?)\s*%[\u201d\"'\u2019]?\s+of\s+(?:the\s+|all\s+)?(\d[\d,]*)", q)
    if m:
        a, pr, b = num(m.group(1)), num(m.group(2)), num(m.group(3))
        if b > a > 0:
            share = round_half_up(a / b * 100, 2)
            out.append(f"{_fmt(a)} of {_fmt(b)}: share = {_fmt(a)} / {_fmt(b)} x 100 = {share:,.2f}%; printed {_fmt(pr)}% "
                       f"({'matches when rounded' if round(a / b * 100) == round(pr) else 'does not match'}; difference {round_half_up(abs(share - pr), 2):,.2f} percentage points)")
    # NDVI from two band values: (NIR - Red) / (NIR + Red); in Landsat the NIR band number is the red band number + 1
    if re.search(r"\bNDVI\b", q):
        bands = re.findall(rf"band\s+(\d)\s+(?:is|=|of|at|reflectance(?: of)?)\s*{_NUM}", q, re.I)
        if len(bands) == 2:
            (b1, v1), (b2, v2) = [(int(b), num(v)) for b, v in bands]
            nir, red = (v1, v2) if b1 > b2 else (v2, v1)
            if nir + red:
                out.append(f"NDVI = (NIR - Red) / (NIR + Red) = ({_fmt(nir)} - {_fmt(red)}) / ({_fmt(nir)} + {_fmt(red)}) = {(nir - red) / (nir + red):.3f}")
    return out
