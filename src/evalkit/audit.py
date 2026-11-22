"""Question-type audit: a rule-based, multi-label classifier for question wording.

Used (a) to describe the Test question mix (types only — no answers are computed) and (b) to label generated
questions so the eval set can be weighted like Test. `primary` is the first matching type in PRIORITY order.
"""
from __future__ import annotations

import re

import pandas as pd

RULES = {
    "trap": r"\b(can (i|we)|could (i|we)|should (i|we)|may (i|we)|is it (safe|fair|ok|valid|right)|is that (valid|right|correct)|"
            r"does (it|this|that|the \w+) (support|mean|establish|prove|show|allow)|just because|treat .* as|safe to|"
            r"someone (has|says|said|added|reads|used|treated)|a colleague|a slide|why should|are those|enough to|"
            r"can that|instead of|rather than estimat)\b",
    "insufficient": r"\b(if (either|any|it is) .*missing|say so|not (available|recorded)|missing|blank|no data|unknown)\b",
    "spatial": r"\b(area|hectares?|km²|m²|square met|distance|apart|within|overlap|intersect|buffer|polygon|crs|epsg|"
               r"bounding|elevation|metres from|inside|boundary|cells?|easting|northing|radius|footprint|geometry|raster|grid)\b",
    "reconcile": r"\b(duplicate|only in|only one file|present in|join|reconcile|both files|differ|mismatch|row-for-row|add up|"
                 r"sum to|consistent|same records)\b",
    "date": r"\b(dates?|days|month|elapsed|calendar|iso|between \d{4} and|from \d{4} to|service day|timetable)\b",
    "calc": r"\b(percent(age)?|%|share|total|sum|average|mean|rate|increase|decrease|change|ratio|how many|how much|count|"
            r"round|difference|estimate|per (journey|resident|head))\b",
}
PRIORITY = ["trap", "insufficient", "spatial", "reconcile", "date", "calc"]


def labels(question: str) -> list[str]:
    q = question.lower()
    return [t for t in PRIORITY if re.search(RULES[t], q)]


def primary(question: str) -> str:
    l = labels(question)
    if not l:
        return "lookup"
    if l[0] == "insufficient":           # 'insufficient' cues usually sit inside trap-style questions
        return "trap"
    return l[0]


def mix(df: pd.DataFrame, text_col: str = "Question", by: str = "Domain") -> pd.DataFrame:
    t = df.assign(qtype=df[text_col].map(primary))
    tab = pd.crosstab(t.qtype, t[by], margins=True)
    tab["share_%"] = (tab["All"] / tab.loc["All", "All"] * 100).round(1)
    return tab.sort_values("All", ascending=False)
