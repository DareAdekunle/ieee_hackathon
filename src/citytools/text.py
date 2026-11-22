"""Text tools over data/processed/text/<SRC>.jsonl and the raw documents.

- guides(pack_id): every organiser guide in a pack, concatenated — always include in prompts.
- grep(): keyword / regex search across a pack's chunks, returning chunk locators.
- pdf_page(): exact text of one PDF page (excerpt page numbering).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import pandas as pd

from .core import Evidence, ToolResult, pack_sources, processed, src_file, src_path


@lru_cache(maxsize=256)
def chunks(source_id: str) -> pd.DataFrame:
    p = processed("text", f"{source_id}.jsonl")
    if not p.exists():
        return pd.DataFrame(columns=["source_id", "file", "chunk", "locator", "role", "text"])
    return pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8")])


def full_text(source_id: str) -> str:
    """Raw text of a guide/markdown/txt file, unchunked."""
    raw = src_path(source_id).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue


def guides(pack_id: str, max_chars: int = 20000) -> str:
    """All organiser guide files in a pack, labelled with their Source_ID and filename."""
    parts = []
    for r in pack_sources(pack_id, role="guide").itertuples():
        txt = full_text(r.Source_ID) if r.ext in ("md", "txt") else "\n".join(chunks(r.Source_ID).text)
        parts.append(f"=== {r.Source_ID} · {r.Original_File} ===\n{txt.strip()}")
    return "\n\n".join(parts)[:max_chars]


def grep(source_ids, pattern: str, regex: bool = True, case: bool = False, window: int = 160) -> pd.DataFrame:
    """Matches across chunks of the given sources: source_id, file, locator, snippet."""
    rows = []
    flags = 0 if case else re.I
    pat = re.compile(pattern if regex else re.escape(pattern), flags)
    for sid in ([source_ids] if isinstance(source_ids, str) else source_ids):
        for r in chunks(sid).itertuples():
            for m in pat.finditer(r.text):
                a, b = max(0, m.start() - window), min(len(r.text), m.end() + window)
                rows.append({"source_id": sid, "file": r.file, "locator": r.locator, "snippet": r.text[a:b].replace("\n", " ")})
    return pd.DataFrame(rows)


def pdf_page(source_id: str, page: int) -> ToolResult:
    """Exact extracted text of a 1-based physical PDF page."""
    from pypdf import PdfReader
    txt = PdfReader(str(src_path(source_id))).pages[page - 1].extract_text() or ""
    return ToolResult(txt, None, [Evidence(source_id, f"{src_file(source_id)}, page {page}")])
