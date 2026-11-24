"""Record linking: rows/features of the pack's tables and map layers that carry an identifier named in the question.

A question such as "How many days between the made and confirmed dates of TPO005 in trees-dataset-2026-06-23.csv?"
names an identifier (TPO005, 175/T1, 1772/G1, TPO226.A1). Code finds the matching rows in every table / layer of the pack
(or only in the file the question names) and shows them, blanks marked, with citeable locators — so the model reads the
real record instead of guessing. Deterministic; no model call.
"""
from __future__ import annotations

import re

import pandas as pd

from .core import Evidence, packs, sources, src_file

FAMILIES = {"table", "json_records", "vector"}
_EXT = re.compile(r"\.(?:csv|geojson|json|gpkg|xlsx?|ods|shp|parquet|txt|pdf|html?|zip|tif+|laz|ifc)$", re.I)
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[/._-][A-Za-z0-9]+)*")
BLANK = {"", "none", "nan", "null", "nat", "<na>"}


def identifiers(question: str) -> list[str]:
    """Identifier-like tokens: letters and digits mixed, or digit groups joined by '/' (not years, dates, file names)."""
    out = []
    for t in _TOKEN.findall(question):
        if _EXT.search(t) or len(t) < 3 or len(t) > 40:
            continue
        if not re.search(r"\d", t):
            continue
        if re.fullmatch(r"[\d.,-]+", t):                       # numbers, years, ISO dates
            continue
        if re.fullmatch(r"\d+(?:st|nd|rd|th|s|m|km|ha|m2|dp|gwh|mwh|kwh)", t, re.I):   # 2nd, 1990s, 25m, 2dp
            continue
        if re.fullmatch(r"(?:EPSG|epsg)\d+", t):
            continue
        out.append(t)
    return list(dict.fromkeys(out))


def _frames(sid: str):
    """(label, DataFrame) for each table / layer of a source."""
    from . import spatial, tables
    fam = sources().loc[sid, "family"]
    if fam == "vector":
        for lay in spatial.layers(sid) or [None]:
            try:
                g = spatial.load(sid, lay)
            except Exception:
                continue
            yield lay, pd.DataFrame(g.drop(columns=[c for c in ("geometry",) if c in g.columns]))
    else:
        from .core import processed
        for p in sorted(processed("tables").glob(f"{sid}*.parquet")):
            try:
                yield (p.stem.split("__", 1)[1] if "__" in p.stem else None), tables.table(p.stem)
            except Exception:
                continue


def find(pack_id: str, question: str, max_rows: int = 3) -> list[dict]:
    ids = identifiers(question)
    if not ids:
        return []
    srcs = [s for s in packs().loc[pack_id, "source_ids"] if sources().loc[s, "family"] in FAMILIES]
    ql = question.lower()
    named = [s for s in srcs if src_file(s).lower() in ql]
    if named:
        srcs = named
    hits = []
    for sid in srcs:
        for lay, df in _frames(sid):
            cols = [c for c in df.columns if not str(c).startswith("_")]
            low = {c: df[c].astype(str).str.strip().str.lower() for c in cols}
            for ident in ids:
                key = ident.lower()
                for c in cols:
                    m = low[c] == key
                    if not m.any():
                        continue
                    for i, r in df[m].head(max_rows).iterrows():
                        if "_line" in df.columns:
                            loc = f"{src_file(sid)}, line {int(r['_line'])}"
                        elif "_record" in df.columns:
                            loc = f"{src_file(sid)}, record {int(r['_record'])}"
                        else:
                            loc = f"{src_file(sid)}" + (f", layer {lay}" if lay else "") + f", feature {c}={r[c]}"
                        fields = {k: ("<blank>" if str(r[k]).strip().lower() in BLANK else str(r[k])[:60]) for k in cols}
                        hits.append({"id": ident, "source_id": sid, "column": c, "locator": loc, "fields": fields,
                                     "n_matches": int(m.sum())})
                    break                                        # first column that holds the id
    return hits


def block(pack_id: str, question: str, max_chars: int = 3500) -> tuple[str, list]:
    """Prompt block + Evidence for records whose identifiers the question names. ('', []) when none."""
    ids = identifiers(question)
    if not ids:
        return "", []
    hits = find(pack_id, question)
    lines, ev = [], []
    for ident in ids:
        hs = [h for h in hits if h["id"] == ident]
        if not hs:
            lines.append(f"- '{ident}': not found in any table or layer of this pack")
            continue
        for h in hs:
            kv = "; ".join(f"{k}={v}" for k, v in h["fields"].items())
            more = f" ({h['n_matches']} rows match)" if h["n_matches"] > 1 else ""
            lines.append(f"- '{ident}' in {h['source_id']} | {h['locator']} (column '{h['column']}'){more}:\n  {kv[:700]}")
            ev.append(Evidence(h["source_id"], h["locator"], f"{h['column']}={ident}"))
    if not lines:
        return "", []
    txt = ("## Records for identifiers named in the question (exact field values; <blank> = empty in the file)\n"
           + "\n".join(lines))[:max_chars] + "\n\n"
    return txt, ev
