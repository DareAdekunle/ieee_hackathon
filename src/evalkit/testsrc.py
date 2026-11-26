"""EVALUATION-ONLY question set over Test-source tables (never train or tune any model on it).

Generated from the Test sources' *structure* (column names, values) by templates; references come from pandas reading
the RAW file directly — a different code path from the agent's DuckDB views, parsers and SQL phase, so a wrong agent
answer cannot be 'correct by construction'. Question wording is ours, not copied from Test questions. Contexts reuse the
pack's own convention text. Locator anchors are file-level only (the evidence check is therefore lenient).
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd

from citytools.core import src_file, src_path
from .schema import Element, anchor

VERSION = "testsrc-1"


def _load(sid: str) -> pd.DataFrame:
    p = src_path(sid)
    if str(p).lower().endswith(".json"):
        d = json.load(open(p, encoding="utf-8"))
        d = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list))
        return pd.json_normalize(d).astype(str).replace({"None": "", "nan": ""})
    head = open(p, encoding="utf-8", errors="replace").readline()
    sep = max((",", ";", "\t", "|"), key=head.count)
    return pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8", sep=sep, quotechar='"')


def _num(s: pd.Series):
    x = pd.to_numeric(s.str.replace(",", ".", regex=False).str.strip(), errors="coerce")
    nb = (s.str.strip() != "").sum()
    return x if nb and x.notna().sum() >= 0.95 * nb else None


def gen(sources, seed=20261126):
    """sources: list of (pack_id, domain, source_id, context). Returns list of record dicts."""
    out = []
    for pack_id, domain, sid, ctx in sources:
        rng = np.random.default_rng(int(hashlib.sha256(f"{seed}{sid}".encode()).hexdigest()[:8], 16))
        try:
            df = _load(sid)
        except Exception:
            continue
        if len(df) < 20:
            continue
        fn = src_file(sid).split("__", 1)[-1]
        A = [anchor(sid, fn, fn)]
        nums, cats = {}, {}
        for c in df.columns:
            if str(c).startswith("_") or re.search(r"(^|[^a-z])(id|index|number|no|num|code|postcode|zip|year|lat|lon|latitude|longitude|x|y|phone|ref|reference)([^a-z]|$)", str(c).lower()):
                continue
            s = df[c]
            x = _num(s)
            nz = s[s.str.strip() != ""]
            if x is not None and x.nunique() > 10 and nz.nunique() > 10:
                nums[c] = x
            elif 2 <= nz.nunique() <= 12 and len(nz) >= 0.5 * len(df):
                cats[c] = nz.value_counts()
        recs = []
        def add(tid, q, els, qtype):
            recs.append(dict(pack_id=pack_id, Domain=domain, Question=q, Context=ctx, Source_IDs=[sid], tid=tid, els=els, qtype=qtype))
        add("count_rows", f"How many data records (rows, excluding the header) are in {fn}?", [Element("rows", "number", len(df), None, 0.5, anchors=A)], "count")
        if cats:
            c = list(cats)[int(rng.integers(len(cats)))]; v = cats[c].index[int(rng.integers(min(3, len(cats[c]))))]
            n = int((df[c] == v).sum())
            add("count_eq", f"In {fn}, how many records have {c} equal to '{v}'?", [Element("count", "number", n, None, 0.5, anchors=A)], "count")
            add("share", f"In {fn}, what percentage of all records have {c} equal to '{v}'? Round to two decimals.",
                [Element("share", "number", round(n / len(df) * 100, 2), "%", 0.01, anchors=A)], "calc")
            if nums:
                nc = list(nums)[int(rng.integers(len(nums)))]
                tot = float(nums[nc][df[c] == v].sum())
                add("sum_where", f"In {fn}, what is the total of {nc} over records where {c} is '{v}'? Round to two decimals.",
                    [Element("total", "number", round(tot, 2), None, 0.01 + abs(tot) * 1e-6, anchors=A)], "calc")
        if nums:
            nc = list(nums)[int(rng.integers(len(nums)))]; x = nums[nc].dropna()
            add("mean", f"What is the mean of {nc} across all records in {fn} that have a value? Round to two decimals.",
                [Element("mean", "number", round(float(x.mean()), 2), None, 0.01 + abs(x.mean()) * 1e-6, anchors=A)], "calc")
            add("max_count", f"What is the maximum value of {nc} in {fn}, and in how many records does that maximum occur?",
                [Element("max", "number", float(x.max()), None, 0.01 + abs(x.max()) * 1e-6, anchors=A),
                 Element("n_at_max", "number", int((x == x.max()).sum()), None, 0.5, anchors=A)], "lookup")
        c2 = [c for c in df.columns if not str(c).startswith("_")]
        c = c2[int(rng.integers(len(c2)))]
        nzv = df[c][df[c].str.strip() != ""]
        add("distinct", f"How many distinct non-blank values does the column {c} have in {fn}?", [Element("distinct", "number", int(nzv.nunique()), None, 0.5, anchors=A)], "count")
        out += recs
    rows = []
    for i, r in enumerate(out):
        rid = f"TS{i:04d}"
        rows.append(dict(ID=rid, Case_ID=r["pack_id"], Domain=r["Domain"], pack_id=r["pack_id"], Question=r["Question"], Context=r["Context"],
                         Source_IDs=r["Source_IDs"], Answer="", Evidence=[], elements=[e.to_dict() for e in r["els"]], qtype=r["qtype"],
                         template_id=r["tid"], seed=seed, generator_version=VERSION, Split="EvalTestSrc", audit_type=r["qtype"]))
    return pd.DataFrame(rows)
