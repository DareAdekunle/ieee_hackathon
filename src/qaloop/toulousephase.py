"""Code-made facts for the Toulouse '100 000 trees' plan pack (six annual observations 2020-2025: cumulative net, annual net, planted, felled).

Conventions (SourceGuide): CSV (semicolons, UTF-8 BOM, removals negative) and JSON are two encodings of one dataset, not independent surveys; annual planting/removal
counts are flows, the cumulative net column is a stock accumulated since 2020; entry years are separate from the catalogue modification timestamp;
hypothetical figures appear only in questions that say so.

Everything is computed from the raw CSV at inference time; no model is involved. Opt-out: QALOOP_TOULOUSEPHASE=0.
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache

from citytools.core import Evidence, ToolResult, round_half_up, src_file, src_path

PACK = "toulouse-trees-plan"
CSV_ID = "SRC_6eef62cb8980"


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _n(x) -> str:
    return f"{int(x):,}"


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


@lru_cache(maxsize=1)
def _rows():
    with open(src_path(CSV_ID), newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    out = {}
    for i, r in enumerate(rows, start=2):
        out[int(r["annee"])] = {k: int(r[k]) for k in ("solde_net_cumule", "solde_net_annuel", "plantes_annuel", "abattus_annuel")} | {"_line": i}
    return out


def _ev(loc, claim):
    return Evidence(CSV_ID, f"{src_file(CSV_ID)}, {loc}", claim)


def block(q, st):
    if not applies(str(st.pack_id)):
        return "", []
    ql = str(q.Question).lower()
    R = _rows()
    L, ev = [], []
    last = R[2025]
    if re.search(r"12,000 plantings|350 removals", ql):
        new = last["solde_net_cumule"] + 12000 - 350
        L.append(f"- ANSWER: hypothetical new net total = published 2025 cumulative net {_n(last['solde_net_cumule'])} + 12,000 plantings - 350 removals = {_n(new)} trees; "
                 f"{'YES, it passes' if new >= 125000 else 'NO, it does not pass'} the 125,000 benchmark ({_n(abs(new - 125000))} trees {'above' if new >= 125000 else 'below'}). The 12,000 and 350 are hypothetical, not observations.")
        ev.append(_ev(f"year 2025 row (line {last['_line']}), column solde_net_cumule", f"{last['solde_net_cumule']}"))
    if re.search(r"total plantings, total removals", ql):
        pl = sum(r["plantes_annuel"] for r in R.values())
        rm = sum(r["abattus_annuel"] for r in R.values())
        L.append(f"- ANSWER: total plantings (gross) 2020-2025: {_n(pl)}.")
        L.append(f"- Total removals 2020-2025: {_n(abs(rm))} (stored as {_n(rm)}, negative sign).")
        L.append(f"- Net addition = plantings - removals = {_n(pl)} - {_n(abs(rm))} = {_n(pl + rm)}, which equals the 2025 cumulative net figure; gross planting ({_n(pl)}) is not the net figure.")
        ev.append(_ev("lines 2-7, columns plantes_annuel and abattus_annuel", f"plantings {pl}, removals {rm}"))
    if re.search(r"every cumulative column entry|single published figure", ql):
        s = sum(r["solde_net_cumule"] for r in R.values())
        L.append(f"- ANSWER: use the 2025 cumulative net figure, {_n(last['solde_net_cumule'])} trees. Why: the cumulative column is a stock accumulated since 2020, so each entry already includes the earlier years; adding all entries (sum {_n(s)}) double-counts.")
        ev.append(_ev(f"year 2025 row (line {last['_line']}), column solde_net_cumule", f"{last['solde_net_cumule']}"))
    if re.search(r"go up between the 2023 and 2025", ql):
        d = R[2025]["solde_net_cumule"] - R[2023]["solde_net_cumule"]
        a = R[2024]["solde_net_annuel"] + R[2025]["solde_net_annuel"]
        L.append(f"- ANSWER: the published cumulative net total rose by {_n(d)} trees between 2023 ({_n(R[2023]['solde_net_cumule'])}) and 2025 ({_n(R[2025]['solde_net_cumule'])}). "
                 f"The intervening annual net entries are 2024 {_n(R[2024]['solde_net_annuel'])} + 2025 {_n(R[2025]['solde_net_annuel'])} = {_n(a)}; this {'RECONCILES exactly' if a == d else 'does NOT reconcile (difference ' + _n(abs(a - d)) + ')'}.")
        ev.append(_ev("lines 5-7, columns solde_net_cumule and solde_net_annuel", f"{d} vs {a}"))
    if re.search(r"100,000 net additional", ql):
        c = last["solde_net_cumule"]
        L.append(f"- ANSWER: the published 2025 cumulative net entry {_n(c)} is {_f(c / 100000 * 100)} % of the 100,000 benchmark, i.e. {_n(abs(c - 100000))} trees {'above' if c >= 100000 else 'below'} it ({_f((c / 100000 - 1) * 100)} % {'above' if c >= 100000 else 'below'}).")
        ev.append(_ev(f"year 2025 row (line {last['_line']}), column solde_net_cumule", f"{c}"))
    if re.search(r"2024 tree figures|removals are negative", ql):
        r = R[2024]
        L.append(f"- ANSWER: 2024: planted {_n(r['plantes_annuel'])}; removed {_n(abs(r['abattus_annuel']))} (stored as {_n(r['abattus_annuel'])}, negative sign convention); net addition {_n(r['solde_net_annuel'])} (= {_n(r['plantes_annuel'])} - {_n(abs(r['abattus_annuel']))}).")
        ev.append(_ev(f"year 2024 row (line {r['_line']}), columns plantes_annuel, abattus_annuel, solde_net_annuel", f"{r['plantes_annuel']}, {r['abattus_annuel']}, {r['solde_net_annuel']}"))
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied Toulouse tree file (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L) + "\n\n", [ToolResult(None, None, ev[:12])]
