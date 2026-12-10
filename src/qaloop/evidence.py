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


def guide_lines(pack_id: str, question: str, context: str, existing: list[str], limit: int = 1, min_ratio: float = 0.55) -> list[str]:
    """The pack's guide / publisher-metadata passage that best matches the question (a convention, a definition, a note), as an evidence line.
    Verdict and 'what does the source support' answers rest on such passages, and the organisers' evidence cites them (Analysis.md, a note, a
    code list). Retrieval over the pack's own text units only; the claim is the passage's first words. Skipped when the same place is already cited."""
    try:
        from citytools import retrieve
        h = retrieve.search(pack_id, question, k=16, extra=context, exclude_guides=False)
    except Exception:
        return []
    if h is None or len(h) == 0:
        return []
    top = float(h.score.max()) or 1.0
    pool = h[h.role.isin(["guide", "metadata", "schema"]) & (h.score >= min_ratio * top)]
    have = " ".join(existing).lower()
    out = []
    for _, r in pool.iterrows():
        loc = str(r.locator)
        if loc.lower() in have:
            continue
        snippet = re.sub(r"\s+", " ", str(r.get("text", ""))).strip()
        out.append(f"{r.source_id} | {loc} | {snippet[:110] + ('…' if len(snippet) > 110 else '')}")
        if len(out) >= limit:
            break
    return out


from functools import lru_cache

_CELL_LOC = re.compile(r"sheet (?P<sheet>.+?), cell (?P<cell>[A-Z]{1,3}\d+)\s*$")


@lru_cache(maxsize=16)
def _cells(sid: str):
    import pandas as pd
    from citytools.core import processed
    f = processed("cells") / f"{sid}.parquet"
    return pd.read_parquet(f, columns=["sheet", "cell", "row", "col", "value", "display", "type"]) if f.exists() else None


def enrich_claim(line: str) -> str:
    """`SRC | file, sheet S, cell C | claim` -> the claim also states what the cell holds: the row label (first cell of its row), the column header
    (nearest text cell above it in the same column) and the value as shown. The organisers' template asks for a *supported claim*; a bare
    label such as 'mean all dwellings' does not say what the cited cell supports. Lines that are not single-cell citations are returned unchanged."""
    parts = [x.strip() for x in line.split(" | ", 2)]
    if len(parts) < 3:
        return line
    sid, loc, claim = parts
    m = _CELL_LOC.search(loc)
    if not m or len(claim) > 60 or "=" in claim:
        return line
    try:
        d = _cells(sid)
        if d is None:
            return line
        sh = d[d.sheet == m.group("sheet")]
        c = sh[sh.cell == m.group("cell")]
        if c.empty:
            return line
        r = c.iloc[0]
        val = str(r["display"] if str(r["display"]) not in ("", "None", "nan") else r["value"])
        rowcells = sh[sh.row == r["row"]].sort_values("col")
        rlab = rowcells.iloc[0]
        row_label = str(rlab["display"]) if rlab["cell"] != r["cell"] else ""
        up = sh[(sh.col == r["col"]) & (sh.row < r["row"])].sort_values("row")
        is_txt = up.type.astype(str).isin(["str", "string", "text"])
        is_year = up.value.astype(str).str.fullmatch(r"(19|20)\d\d(\.0)?") & ~is_txt
        above = up[is_txt | is_year]
        col_head = re.sub(r"\.0$", "", str(above.iloc[-1]["value"]))[:50] if len(above) else ""
        bits = [b for b in (f"row {row_label}" if row_label else "", f"column {col_head}" if col_head else "") if b]
        label = "" if re.fullmatch(r"-?[\d.,]+", claim) else claim + ": "
        return f"{sid} | {loc} | {label}" + ", ".join(bits) + (" = " if bits else "= ") + val
    except Exception:
        return line
