"""Evidence helpers shared by the phases and the agent.

A good evidence line names the file, the exact place inside it (field, cell, line, id, band + region) and the claim it supports.
`claim_from(answer)` makes the claim from the answer's first sentence, so that no line says only 'location consulted'.
`CLASSES` maps words in a question to the WorldCover class code and name they refer to.
"""
from __future__ import annotations

import re

CLASSES = [(r"tree", "10 Tree cover"), (r"built", "50 Built-up"), (r"mangrove", "95 Mangroves"), (r"water", "80 Permanent water bodies"),
           (r"crop|farm", "40 Cropland"), (r"grass", "30 Grassland"), (r"shrub", "20 Shrubland")]


def claim_from(text: str, n: int = 150) -> str:
    t = re.sub(r"\s+", " ", re.sub(r"^[-*]?\s*ANSWER[^:]*:\s*", "", str(text))).strip()
    m = re.match(r"(.{20,%d}?[.;])(?:\s|$)" % n, t)
    s = m.group(1) if m else t[:n]
    return s.rstrip(" ;") + ("…" if len(s) < len(t) and not m else "")


def class_words(ql: str) -> str:
    hit = [name for pat, name in CLASSES if re.search(pat, ql)]
    return ", ".join(hit) if hit else "all class codes"


def _cols_of(row):
    """Column / sheet names of a data source (from the parsed outputs), or []"""
    import pandas as pd
    from citytools.core import processed
    sid, fam = row["Source_ID"], row["family"]
    try:
        if fam in ("table", "gtfs", "json_records", "cityjson"):
            f = processed("tables") / f"{sid}.parquet"
            return [c for c in pd.read_parquet(f).columns if not str(c).startswith("_")] if f.exists() else []
        if fam == "vector":
            out = []
            for f in processed("vector").glob(f"{sid}__*.parquet"):
                out += [c for c in pd.read_parquet(f).columns if c != "geometry" and not str(c).startswith("_")]
            return list(dict.fromkeys(out))
        if fam == "spreadsheet":
            f = processed("cells") / f"{sid}.parquet"
            return list(pd.read_parquet(f, columns=["sheet"]).sheet.unique()) if f.exists() else []
    except Exception:
        return []
    return []


def infer_lines(source_ids, question: str, claim: str, limit: int = 3) -> list[str]:
    """Evidence for a facts block that carried none: the data files whose column names (or file name) the question mentions, with those columns.
    Used only as a fallback; it names the file and the fields, not the rows."""
    from citytools.core import sources, src_file
    q = str(question).lower()
    qwords = set(re.findall(r"[a-z0-9_]+", q))
    S = sources()
    scored = []
    for sid in source_ids:
        if sid not in S.index:
            continue
        row = S.loc[sid]
        if row["role"] != "data":
            continue
        fam = row["family"]
        cols = _cols_of(row)
        hit = [c for c in cols if str(c).lower() in qwords or (len(str(c)) > 4 and re.search(rf"(?<![a-z0-9_]){re.escape(str(c).lower())}(?![a-z0-9_])", q))]
        stem = re.sub(r"\W+", " ", src_file(sid).rsplit(".", 1)[0]).strip().lower()
        named = bool(stem) and (stem in re.sub(r"\W+", " ", q) or src_file(sid).lower() in q)
        score = len(hit) + (3 if named else 0)
        if score:
            scored.append((score, sid, fam, hit, named))
    out = []
    for score, sid, fam, hit, named in sorted(scored, key=lambda t: -t[0])[:limit]:
        what = ("sheet " if fam == "spreadsheet" else "column(s) ") + ", ".join(map(str, hit[:6])) if hit else "data records"
        out.append(f"{sid} | {src_file(sid)}, {what} | {claim}")
    return out
