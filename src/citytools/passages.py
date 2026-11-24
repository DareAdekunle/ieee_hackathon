"""Single-locator passages for retrieval.

The notebook-01 chunks (`processed/text/*.jsonl`) are ~1500 characters and may span two pages
('page 12 to page 13'), so a retrieved chunk cannot be cited precisely. Here the raw document is re-read and cut so that
**every passage has exactly one locator**: one PDF page, one DOCX section/paragraph run, one HTML section, one line block.
Long locators are split at paragraph/sentence boundaries into passages of ≤ MAX_CHARS with a small overlap, and the
locator stays the same ('page 12'), so the evidence line is always exact.

Same extractors and locator wording as notebook 01 (PDF `page N`, DOCX `section '…', paragraph N`, HTML `section '…'`,
text/JSON/XML `lines a-b ('heading')`). Non-generative; no model involved.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

MAX_CHARS = 900
OVERLAP = 120
MIN_CHARS = 40


def _read_text(p) -> str:
    raw = Path(p).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def units_pdf(p):
    from pypdf import PdfReader
    return [(f"page {i}", pg.extract_text() or "") for i, pg in enumerate(PdfReader(p).pages, 1)]


def units_docx(p):
    import docx as docx_lib
    d, units, heading = docx_lib.Document(p), [], "start"
    for i, para in enumerate(d.paragraphs, 1):
        if para.style.name.lower().startswith("heading") and para.text.strip():
            heading = para.text.strip()
        units.append((f"section '{heading}', paragraph {i}", para.text))
    for t, table in enumerate(d.tables, 1):
        units.append((f"table {t}", "\n".join(" | ".join(c.text.strip() for c in r.cells) for r in table.rows)))
    return units


def units_html(p):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(_read_text(p), "lxml")
    for s in soup(["script", "style", "nav", "footer"]):
        s.decompose()
    units, heading = [], (soup.title.get_text(strip=True) if soup.title else "start")
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "caption", "figcaption", "pre"]):
        txt = el.get_text(" ", strip=True)
        if el.name in {"h1", "h2", "h3", "h4"} and txt:
            heading = txt
        units.append((f"section '{heading[:80]}'", txt))
    return units


def units_lines(p, block=40, text=None):
    lines, units, start, heading, buf = (text if text is not None else _read_text(p)).splitlines(), [], 1, None, []
    for i, line in enumerate(lines, 1):
        if line.startswith("#") and buf:
            units.append((f"lines {start}-{i - 1}" + (f" ('{heading}')" if heading else ""), "\n".join(buf)))
            buf, start = [], i
        if line.startswith("#"):
            heading = line.lstrip("# ").strip()[:80]
        buf.append(line)
        if len(buf) >= block:
            units.append((f"lines {start}-{i}" + (f" ('{heading}')" if heading else ""), "\n".join(buf)))
            buf, start = [], i + 1
    if buf:
        units.append((f"lines {start}-{len(lines)}" + (f" ('{heading}')" if heading else ""), "\n".join(buf)))
    return units


def units_json(p):
    try:
        txt = json.dumps(json.loads(_read_text(p)), indent=1, ensure_ascii=False)
    except Exception:
        txt = _read_text(p)
    return units_lines(p, text=txt)


EXTRACTORS = {"pdf": units_pdf, "docx": units_docx, "html": units_html, "json": units_json}


def raw_units(path, ext):
    return EXTRACTORS.get(ext, units_lines)(path)


def _split(text: str) -> list[str]:
    """Cut one locator's text into passages ≤ MAX_CHARS at paragraph, then sentence, then word boundaries."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= MAX_CHARS:
        return [text] if text else []
    parts = []
    for para in re.split(r"\n\s*\n|\n(?=[A-Z0-9•\-–])", text):
        para = para.strip()
        while len(para) > MAX_CHARS:
            cut = max(para.rfind(". ", 0, MAX_CHARS), para.rfind("; ", 0, MAX_CHARS), para.rfind(" ", 0, MAX_CHARS))
            cut = cut + 1 if cut > MAX_CHARS // 2 else MAX_CHARS
            parts.append(para[:cut].strip()); para = para[cut:].strip()
        if para:
            parts.append(para)
    out, buf = [], ""
    for p in parts:                                   # pack paragraphs greedily, never past MAX_CHARS
        if buf and len(buf) + len(p) + 1 > MAX_CHARS:
            out.append(buf); buf = buf[-OVERLAP:].split(" ", 1)[-1] + " " + p if OVERLAP else p
            if len(buf) > MAX_CHARS:
                buf = p
        else:
            buf = (buf + "\n" + p) if buf else p
    if buf:
        out.append(buf)
    return out


def passages(path, ext) -> list[tuple[str, str]]:
    """[(locator, text)] — one locator per passage; consecutive tiny units with the SAME locator are merged first."""
    merged: list[list] = []
    for loc, text in raw_units(path, ext):
        text = (text or "").strip()
        if not text:
            continue
        if merged and merged[-1][0] == loc:
            merged[-1][1] += "\n" + text
        else:
            merged.append([loc, text])
    out = []
    for loc, text in merged:
        for piece in _split(text):
            if len(piece) >= MIN_CHARS or len(merged) == 1:
                out.append((loc, piece))
    return out
