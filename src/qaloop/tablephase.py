"""Code-made facts for table / JSON-record packs: exact counts and shares for the values the question names, and exact
statistics for the columns it names. No model; the facts go in front of the SQL results.

Why: the 2B model writes SQL that often fails on casts or filters, and the final answer garbles dense output. The lever that
paid every time before was a short, labelled block of exact numbers at the top of the prompt.

Matching is generic: a column is "named" when all its word parts (Act_height -> act, height) appear in the question or its
exact name does; a value is "named" when a whole-word, case-insensitive match of a categorical value (<= 300 distinct
values, >= 3 characters) appears in the question. Counts exclude the header (rows are data rows).
"""
from __future__ import annotations

import re

import pandas as pd

from citytools import core, tables
from citytools.core import Evidence, ToolResult, sources, src_file
from .sqlphase import TABULAR, _typed_table

MAX_COLS = 4
MAX_VALUES = 6


def _words(name: str) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 1]


def _qwords(q: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", q).lower()))


def _fmt(x: float) -> str:
    if pd.isna(x):
        return "n/a"
    if float(x).is_integer() and abs(x) < 1e15:
        return f"{int(x):,}"
    return f"{x:,.4f}".rstrip("0").rstrip(".")


def _named_columns(df: pd.DataFrame, question: str) -> list[str]:
    qw, ql = _qwords(question), question.lower()
    hits = []
    for c in df.columns:
        if str(c).startswith("_") or c == "geometry":
            continue
        cl = str(c).lower()
        if len(cl) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(cl)}(?![a-z0-9])", ql):
            hits.append((2.0 + len(cl) / 50, c)); continue
        w = _words(c)
        if len(w) >= 3 and re.search(rf"\b{''.join(x[0] for x in w).upper()}\b", question):   # EUI = Energy_Use_Intensity (written in capitals)
            hits.append((1.2, c)); continue
        if len(w) >= 2 and all(x in qw for x in w):
            hits.append((1.0 + len(w) / 10, c))
        elif len(w) == 1 and len(w[0]) >= 5 and w[0] in qw and w[0] not in {"total", "value", "number", "count", "type", "name", "date"}:
            hits.append((0.8, c))
    hits.sort(key=lambda x: -x[0])
    return [c for _, c in hits[:MAX_COLS]]


def _is_blank(s: pd.Series) -> pd.Series:
    return s.isna() | (s.astype(str).str.strip().isin(["", "None", "nan", "NaN", "NULL", "null"]))


def facts(q, st) -> tuple[str, list[ToolResult]]:
    question = str(q.Question)
    lines, evs = [], []
    for sid in st.source_ids:
        if sources().loc[sid, "family"] not in TABULAR or sources().loc[sid, "role"] != "data":
            continue
        for p in sorted(core.processed("tables").glob(f"{sid}*.parquet"))[:3]:
            try:
                df = _typed_table(p.stem)
            except Exception:
                continue
            if len(df) == 0 or len(df) > 3_000_000:
                continue
            fn = src_file(sid)
            label = p.stem.split("__", 1)[-1] if "__" in p.stem else ""
            head = f"{fn}{' / ' + label if label else ''}"
            loc = next((c for c in ("_line", "_record", "_fid") if c in df.columns), None)
            key = {"_line": "line", "_record": "record", "_fid": "feature"}.get(loc, "row")
            block = [f"- {head}: {len(df):,} data rows (header excluded)."]
            # --- named columns
            cols = _named_columns(df, question)
            for c in cols:
                s = df[c]
                blank = _is_blank(s)
                nb = int((~blank).sum())
                if pd.api.types.is_numeric_dtype(s):
                    x = pd.to_numeric(s, errors="coerce")
                    if x.notna().sum() == 0:
                        continue
                    mx, mn = x.max(), x.min()
                    block.append(f"  column '{c}' (number): {int(x.notna().sum()):,} values, {int(blank.sum()):,} blank; sum {_fmt(x.sum())}, "
                                 f"mean {_fmt(x.mean())}, median {_fmt(x.median())}, min {_fmt(mn)}, max {_fmt(mx)}.")
                    for nm, v in (("max", mx), ("min", mn)):
                        rows = df[x == v]
                        ids = ", ".join(str(r) for r in rows[loc].head(5)) if loc else ""
                        block.append(f"    {nm} {_fmt(v)} occurs in {len(rows):,} row(s)" + (f" ({key} {ids}{'…' if len(rows) > 5 else ''})" if ids else "") + ".")
                        for r in rows[loc].head(3) if loc else []:
                            evs.append(Evidence(sid, f"{fn}, {key} {r}", f"{nm} of {c} = {_fmt(v)}"))
                else:
                    vc = s[~blank].astype(str).str.strip().value_counts()
                    top = ", ".join(f"{k} ({n:,})" for k, n in vc.head(6).items())
                    block.append(f"  column '{c}' (text): {nb:,} filled, {int(blank.sum()):,} blank, {len(vc):,} distinct values; most frequent: {top}.")
                evs.append(Evidence(sid, f"{fn}, column {c}", "column named in the question"))
            # --- named values (categorical columns)
            ql = question.lower()
            found = []
            for c in df.columns:
                if str(c).startswith("_") or c == "geometry" or pd.api.types.is_numeric_dtype(df[c]):
                    continue
                s = df[c].astype(str).str.strip()
                nun = s.nunique()
                if nun > 300 or nun < 1:
                    continue
                for v in s.unique():
                    if len(v) < 3 or re.fullmatch(r"[\d.\-/: ]+", v) or v.lower() in {"none", "nan", "null", "yes", "no", "true", "false", "other", "unknown"}:
                        continue
                    alias = re.split(r"\s*[(\[]", v)[0].strip()                  # 'Poor (Low Vitality…)' is called 'Poor'
                    for form in {v, alias}:
                        if len(form) >= 3 and re.search(rf"(?<![A-Za-z0-9]){re.escape(form.lower())}(?![A-Za-z0-9])", ql):
                            found.append((len(form), c, v)); break
            found.sort(key=lambda x: -x[0])
            seen_v = set()
            masks = []
            for _, c, v in found:
                if v.lower() in seen_v or len(masks) >= MAX_VALUES:
                    continue
                seen_v.add(v.lower())
                s = df[c].astype(str).str.strip()
                m = s == v
                blankc = _is_blank(df[c])
                n, nb = int(m.sum()), int((~blankc).sum())
                ids = ", ".join(str(r) for r in df.loc[m, loc].head(3)) if loc else ""
                block.append(f"  {c} = '{v}': {n:,} rows = {n / len(df) * 100:.2f}% of all {len(df):,} rows"
                             + (f", {n / nb * 100:.2f}% of the {nb:,} rows with a recorded {c}" if nb != len(df) else "")
                             + (f" (e.g. {key} {ids})" if ids and n <= 400 else "") + ".")
                masks.append(m)
                evs.append(Evidence(sid, f"{fn}, column {c}", f"{n:,} rows with {c} = {v}"))
                for r in df.loc[m, loc].head(2) if loc else []:
                    evs.append(Evidence(sid, f"{fn}, {key} {r}", f"row with {c} = {v}"))
            pmask = None
            for m_ in re.finditer(r"(?:starts?|begins?) with\s+['\"“‘]?([A-Za-z][\w-]*)", question):
                pre = m_.group(1)
                for c in df.columns:
                    if str(c).startswith("_") or pd.api.types.is_numeric_dtype(df[c]) or c == "geometry":
                        continue
                    if c in cols or re.search(rf"\b{re.escape(str(c).lower())}\b", ql):
                        pm = df[c].astype(str).str.strip().str.lower().str.startswith(pre.lower())
                        n = int(pm.sum())
                        if n:
                            block.append(f"  {c} starting with '{pre}': {n:,} rows.")
                            evs.append(Evidence(sid, f"{fn}, column {c}", f"{n:,} rows start with {pre}"))
                            pmask = pm
                            break
            if pmask is not None:                                   # named values inside the prefix group
                for m, (_, c, v) in zip(masks, [f for f in found if f[2].lower() in seen_v][:len(masks)]):
                    k = int((m & pmask).sum())
                    block.append(f"  within that group, {c} = '{v}': {k:,} rows = {k / max(1, int(pmask.sum())) * 100:.2f}% of the {int(pmask.sum()):,} rows in the group.")
            if len(masks) >= 2:                                   # rows satisfying all named values at once
                both = masks[0]
                for m in masks[1:]:
                    both = both & m
                block.append(f"  rows matching ALL the values above together: {int(both.sum()):,}.")
            # "lines 3 and 4" / "record 5": named numeric columns at those rows, with the change between them
            lm = re.search(r"\b(?:csv )?(?:lines?|records?|rows?)\s+#?(\d+)\s*(?:and|,|&|to)\s*(?:lines?|records?|rows?)?\s*#?(\d+)", question, re.I)
            if lm and loc:
                l1, l2 = int(lm.group(1)), int(lm.group(2))
                r1, r2 = df[df[loc].astype(str) == str(l1)], df[df[loc].astype(str) == str(l2)]
                if len(r1) == 1 and len(r2) == 1:
                    for c in cols:
                        if pd.api.types.is_numeric_dtype(df[c]):
                            a_, b_ = float(r1[c].iloc[0]), float(r2[c].iloc[0])
                            ch = f"; change from {key} {l2} to {key} {l1} = {(a_ - b_) / b_ * 100:.2f}%  (from {key} {l1} to {key} {l2} = {(b_ - a_) / a_ * 100:.2f}%)" if a_ and b_ else ""
                            block.append(f"  {c}: {key} {l1} = {_fmt(a_)}, {key} {l2} = {_fmt(b_)}; difference ({key} {l1} - {key} {l2}) = {_fmt(a_ - b_)}{ch}")
                            evs += [Evidence(sid, f"{fn}, {key} {l1}", f"{c} = {_fmt(a_)}"), Evidence(sid, f"{fn}, {key} {l2}", f"{c} = {_fmt(b_)}")]
            if len(block) > 1:
                lines += block
    if len(lines) <= 1:
        return "", []
    txt = "## Table facts computed by code (exact; data rows only, header excluded; answer from these numbers)\n" + "\n".join(lines)[:3800] + "\n\n"
    return txt, [ToolResult(None, None, evs[:10])]
