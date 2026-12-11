"""Few-shot worked examples for document questions, generated from invented tables (opt-in, QALOOP_DOCSHOT=1).

Every example is made at run time by a seeded random generator: invented topics (orchards, schools, clinics), invented labels and
random numbers, in the same line format as the table-row block and the calculator lines. Nothing here comes from the Test
sources, their questions or their answers. The examples show the answer *shape* only: verdict first, every figure the question
asks for with its unit, the count next to the percentage, and the code-made value copied rather than recalculated.
"""
from __future__ import annotations

import random

SEED = 20261211

TOPICS = [
    ("Table 3", "Orchard survey, share of trees by pest status", ["Apple", "Pear", "Plum", "Cherry"], "Infested (%)"),
    ("Table 5", "School bus survey, pupils by travel time", ["Ridgeway", "Fenmoor", "Calder", "Harwick"], "Over 45 min (%)"),
    ("Table 2", "Clinic audit, patients by waiting time", ["North clinic", "Lake clinic", "Hill clinic", "Dock clinic"], "Waited over 2 h (%)"),
    ("Table 4", "Market stall survey, stalls by licence status", ["Fruit", "Fish", "Textile", "Hardware"], "Unlicensed (%)"),
]


def _topic(rng: random.Random):
    return TOPICS[rng.randrange(len(TOPICS))]


def _fmt(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1000 else f"{x:,.0f}"


def _compare(rng):
    tb, cap, labels, col = _topic(rng)
    a, b = rng.sample(labels, 2)
    va, vb = round(rng.uniform(8, 70), 1), round(rng.uniform(8, 70), 1)
    while abs(va - vb) < 3:
        vb = round(rng.uniform(8, 70), 1)
    lo, hi = (a, b) if va < vb else (b, a)
    q = f"In {tb}, which of {a} and {b} has the larger '{col.split(' (')[0]}' figure, and by how many percentage points?"
    block = (f"- [{tb} row {a}] {cap} | {a} | {col}: {_fmt(va)}\n- [{tb} row {b}] {cap} | {b} | {col}: {_fmt(vb)}\n"
             f"Computed by code: {tb} - column {col}: {a} = {_fmt(va)}; {b} = {_fmt(vb)}\n"
             f"  lower: {lo}; higher: {hi}; difference = {_fmt(abs(va - vb))}")
    ans = (f"{hi} is larger: {_fmt(max(va, vb))}% against {_fmt(min(va, vb))}% for {lo}, a difference of "
           f"{_fmt(abs(va - vb))} percentage points ({tb}).")
    steps = (f"1. The question names {a} and {b} in {tb}: find those two rows. 2. Read the '{col}' value of each: {_fmt(va)} and {_fmt(vb)}. "
             f"3. The 'Computed by code' line says higher = {hi}, difference = {_fmt(abs(va - vb))}: copy it, do not subtract again. "
             f"4. Answer with the larger one first, both values with their unit, then the difference in percentage points.")
    return "compare", q, block, ans, steps


def _complement(rng):
    tb, cap, labels, col = _topic(rng)
    a = rng.choice(labels)
    v = round(rng.uniform(55, 95), 1)
    lo, hi = round(v - rng.uniform(1, 3), 1), round(v + rng.uniform(1, 3), 1)
    q = f"In {tb}, what share of {a} falls outside the stated group, and what are its bounds?"
    raw = f"{_fmt(v)}[{_fmt(lo)}-{_fmt(hi)}]"
    block = (f"- [{tb} row {a}] {cap} | {a} | {col}: {raw}\n"
             f"Computed by code: {a}: 100 - {_fmt(v)} = {_fmt(100 - v)} (the share outside); at the bounds: "
             f"100 - {_fmt(hi)} = {_fmt(100 - hi)} and 100 - {_fmt(lo)} = {_fmt(100 - lo)}")
    ans = (f"For {a} the stated share is {_fmt(v)}% (range {_fmt(lo)}-{_fmt(hi)}%), so the share outside is "
           f"{_fmt(100 - v)}%, between {_fmt(100 - hi)}% and {_fmt(100 - lo)}% at the bounds ({tb}).")
    steps = (f"1. Find the {a} row in {tb} and read the stated share {_fmt(v)} and its range {_fmt(lo)}-{_fmt(hi)}. "
             f"2. 'Outside' means 100 minus the share: take {_fmt(100 - v)} from the 'Computed by code' line. "
             f"3. The question also asks for bounds: copy both bound values {_fmt(100 - hi)} and {_fmt(100 - lo)}. "
             f"4. Answer with the stated share, the share outside and the two bounds, with the % unit.")
    return "complement", q, block, ans, steps


def _threshold(rng):
    tb, cap, labels, col = _topic(rng)
    a, b = rng.sample(labels, 2)
    t = rng.choice([30, 40, 50])
    va, vb = round(t - rng.uniform(4, 12), 1), round(t + rng.uniform(1, 10), 1)
    ra = f"{_fmt(va)}[{_fmt(va - 2)}-{_fmt(va + 2)}]"
    rb = f"{_fmt(vb)}[{_fmt(vb - 2)}-{_fmt(vb + 2)}]"
    ua, ub = va + 2, vb + 2
    q = f"In {tb}, is the figure for {a} and for {b} below {t}% even at the upper end of the stated range?"
    block = (f"- [{tb} row {a}] {cap} | {a} | {col}: {ra}\n- [{tb} row {b}] {cap} | {b} | {col}: {rb}\n"
             f"Computed by code:   {a}: upper value {_fmt(ua)} vs threshold below {t} -> {'MEETS' if ua < t else 'does NOT meet'} the condition\n"
             f"  {b}: upper value {_fmt(ub)} vs threshold below {t} -> {'MEETS' if ub < t else 'does NOT meet'} the condition")
    ans = (f"{a}: {'Yes' if ua < t else 'No'}. Its upper bound is {_fmt(ua)}% ({'under' if ua < t else 'over'} {t}%). "
           f"{b}: {'Yes' if ub < t else 'No'}. Its upper bound is {_fmt(ub)}% ({'under' if ub < t else 'over'} {t}%) ({tb}).")
    steps = (f"1. The question names {a} and {b}: find both rows in {tb}. 2. The condition is 'below {t}% at the upper end', so use the "
             f"upper bound of each range ({_fmt(ua)} and {_fmt(ub)}), not the central value. 3. Copy MEETS / does NOT meet from the "
             f"'Computed by code' lines. 4. Give one verdict per item (Yes or No first), each with its upper bound and the threshold.")
    return "threshold", q, block, ans, steps


def _sumcheck(rng):
    tb, cap, labels, col = _topic(rng)
    g1, g2 = rng.sample(labels, 2)
    c1, c2 = rng.randrange(300, 900), rng.randrange(300, 900)
    n = c1 + c2 + rng.randrange(20, 120)
    q = f"In {tb}, do the {g1} and {g2} counts add up to the stated total, and how many are unaccounted for?"
    block = (f"- [{tb} row {g1}] {cap} | {g1} | count: {_fmt(c1)} (x%)\n- [{tb} row {g2}] {cap} | {g2} | count: {_fmt(c2)} (y%)\n"
             f"Computed by code: {tb} - rows: {g1} {_fmt(c1)} + {g2} {_fmt(c2)} = {_fmt(c1 + c2)}; "
             f"stated n = {n:,}; unaccounted = {n:,} - {_fmt(c1 + c2)} = {_fmt(n - c1 - c2)}")
    ans = (f"No. {g1} {_fmt(c1)} + {g2} {_fmt(c2)} = {_fmt(c1 + c2)}, against a stated total of {n:,}, "
           f"so {_fmt(n - c1 - c2)} respondents are unaccounted for ({tb}).")
    steps = (f"1. Find the {g1} and {g2} rows in {tb} and read their counts {_fmt(c1)} and {_fmt(c2)} (the number before the bracket, "
             f"not the percentage). 2. The stated total n = {n:,} is in the 'Computed by code' line. 3. Copy the sum {_fmt(c1 + c2)} and "
             f"the gap {_fmt(n - c1 - c2)} from that line, do not add again. 4. Answer No (they do not add up), then the sum, the total and the gap.")
    return "sumcheck", q, block, ans, steps


KINDS = {"compare": _compare, "complement": _complement, "threshold": _threshold, "sumcheck": _sumcheck}


def kinds_in(block_text: str) -> list[str]:
    """Which calculator types fired in the doc-store block (by the markers the calculators print)."""
    out = []
    if "does NOT meet" in block_text or "MEETS" in block_text:
        out.append("threshold")
    if "unaccounted =" in block_text or "stated n =" in block_text:
        out.append("sumcheck")
    if "100 - " in block_text and "the share outside" in block_text:
        out.append("complement")
    if "difference = " in block_text and "lower:" in block_text:
        out.append("compare")
    return out


def pick(block_text: str, max_examples: int = 2, steps: bool = False) -> str:
    """Prompt text with at most `max_examples` worked examples of the calculator types that fired; '' when none did."""
    ks = kinds_in(block_text)[:max_examples]
    if not ks:
        return ""
    rng = random.Random(SEED)
    parts = ["## WORKED EXAMPLES (invented data on other topics; copy the " + ("STEPS and the SHAPE of the answer" if steps else "SHAPE of the answer") + ", not the figures)"]
    for i, k in enumerate(ks, 1):
        kind, q, blk, ans, stp = KINDS[k](rng)
        parts.append(f"Example {i}\nQuestion: {q}\n{blk}\n" + (f"Steps: {stp}\n" if steps else "") + f"Answer: {ans}")
    parts.append("Rules shown above: verdict first; every figure the question asks for, with its unit; the count next to the "
                 "percentage; values from 'Computed by code' copied exactly.\n")
    return "\n\n".join(parts) + "\n"
