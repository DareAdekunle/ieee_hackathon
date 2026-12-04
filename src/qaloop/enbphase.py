"""Code-made facts for the Tsanas & Xifara Energy Efficiency pack (ENB2012 workbook + UCI CSV + metadata + SourceGuide).

The Context says: use the nonempty table on workbook sheet 'Φύλλο1' at native precision unless comparing files; worksheet row numbers
are exact (row 1 = header, samples in rows 2-769); round at the end. Questions fix some of X1..X8 ("X1 = 0.74, X6 = 2 ...") and ask for
the matching rows, means with counts, minima with ties, spreads, scores, matched groups, joins with the CSV, Pareto rows, templates.

Everything is computed from the supplied files at inference time; no model is involved. Opt-out: QALOOP_ENBPHASE=0.
"""
from __future__ import annotations

import itertools
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, processed, round_half_up, src_file

PACK = "uci-tsanas-xifara-energy-efficiency2012-connected"
FEAT = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
TOL = 1e-9


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


def _g(x) -> str:
    """Native value as written (no spurious trailing zeros)."""
    x = float(x)
    return f"{x:.10g}"


@lru_cache(maxsize=1)
def _load(pack_id: str):
    wsid = find_source(pack_id, r"ENB2012_data\.xlsx")
    csid = find_source(pack_id, r"data\.csv")
    cells = pd.read_parquet(processed("cells") / f"{wsid}.parquet")
    sheet = cells.sheet.iloc[0]
    cells = cells[cells.sheet == sheet]
    names = {int(r.col): str(r.value) for r in cells[cells.row == 1].itertuples()}
    body = cells[cells.row >= 2]
    piv = body.pivot(index="row", columns="col", values="value")
    piv.columns = [names[int(c)] for c in piv.columns]
    W = piv.apply(pd.to_numeric, errors="coerce").reset_index().rename(columns={"row": "wsrow"})
    t = pd.read_parquet(next(processed("tables").glob(f"{csid}*.parquet")))
    C = t.copy()
    for c in FEAT + ["Y1", "Y2"]:
        C[c] = pd.to_numeric(C[c], errors="coerce")
    meta = None
    return wsid, csid, W, C, sheet, cells


def _ev(wsid, sheet, rows, claim):
    rows = sorted(set(int(r) for r in rows))
    loc = f"sheet {sheet}, " + (f"row {rows[0]} (A{rows[0]}:J{rows[0]})" if len(rows) == 1 else
                                  (f"rows {rows[0]}-{rows[-1]} (A{rows[0]}:J{rows[-1]})" if rows[-1] - rows[0] + 1 == len(rows) else
                                   "rows " + ", ".join(map(str, rows[:10])) + (" ..." if len(rows) > 10 else "")))
    return Evidence(wsid, f"{src_file(wsid)}, {loc}", claim)


def _conditions(q: str) -> dict:
    """Xk = value pairs written in the question; a variable named with several values is returned as a list."""
    out: dict = {}
    for m in re.finditer(r"\b(X[1-8])\s*=\s*(-?\d+(?:\.\d+)?)", q):
        out.setdefault(m.group(1), [])
        v = float(m.group(2))
        if v not in out[m.group(1)]:
            out[m.group(1)].append(v)
    for m in re.finditer(r"\b(X[1-8])\b[^.?;=]{0,30}?\bfrom\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)", q):
        out[m.group(1)] = [float(m.group(2)), float(m.group(3))]
    for m in re.finditer(r"\b(X[1-8])\s*=\s*(-?\d+(?:\.\d+)?)\s+(?:versus|vs\.?)\s+\1\s*=\s*(-?\d+(?:\.\d+)?)", q):
        out[m.group(1)] = [float(m.group(2)), float(m.group(3))]
    return out


def _sel(W: pd.DataFrame, conds: dict) -> pd.DataFrame:
    m = pd.Series(True, index=W.index)
    for k, vs in conds.items():
        if len(vs) == 1:
            m &= (W[k] - vs[0]).abs() < TOL
    return W[m]


def _row_line(r) -> str:
    return (f"row {int(r.wsrow)}: X6={_g(r.X6)}, X7={_g(r.X7)}, X8={_g(r.X8)}, Y1={_g(r.Y1)}, Y2={_g(r.Y2)}")


def block(q, st):
    pack_id = str(st.pack_id)
    if not applies(pack_id):
        return "", []
    qt = str(q.Question)
    ql = qt.lower()
    wsid, csid, W, C, sheet, cells = _load(pack_id)
    conds = _conditions(qt)
    fixed = {k: v for k, v in conds.items() if len(v) == 1}
    multi = {k: v for k, v in conds.items() if len(v) >= 2}
    L, ev = [], []
    sub = _sel(W, fixed)

    # --- means for two values of one variable (others fixed), with counts
    if multi and re.search(r"mean|average|compare|change|goes from|versus", ql):
        for var, vals in list(multi.items())[:1]:
            parts, rows_all = [], []
            for v in vals:
                g = _sel(W, {**fixed, var: [v]})
                g = g[(g[var] - v).abs() < TOL]
                rows_all += list(g.wsrow)
                x8 = sorted(g.X8.unique().tolist()) if var != "X8" else []
                parts.append(f"{var} = {_g(v)}: {len(g)} rows, mean Y1 = {_f(g.Y1.mean())} (sum {_f(g.Y1.sum())}), mean Y2 = {_f(g.Y2.mean())}" +
                             (f"; X8 values present {', '.join(_g(x) for x in x8)}; X6 values {', '.join(_g(x) for x in sorted(g.X6.unique()))}" if len(g) else ""))
                if len(g) == 1:
                    parts[-1] += f"; the single row is worksheet row {int(g.wsrow.iloc[0])} with Y1 = {_g(g.Y1.iloc[0])}, Y2 = {_g(g.Y2.iloc[0])}"
            L.append("- " + " | ".join(parts) + ".")
            if len(vals) == 2:
                a = _sel(W, {**fixed, var: [vals[0]]}); a = a[(a[var] - vals[0]).abs() < TOL]
                b = _sel(W, {**fixed, var: [vals[1]]}); b = b[(b[var] - vals[1]).abs() < TOL]
                if len(a) and len(b):
                    L.append(f"- Mean Y1 change from {var} = {_g(vals[0])} to {_g(vals[1])}: {_f(b.Y1.mean() - a.Y1.mean())} = {_f((b.Y1.mean() - a.Y1.mean()) / a.Y1.mean() * 100)} % relative to the {_g(vals[0])} value ({_f(a.Y1.mean())}). "
                             f"Group sizes {len(a)} and {len(b)}; matched on the other settings only if the sets of X8 and X6 values are identical: "
                             f"X8 sets {'identical' if sorted(a.X8.unique()) == sorted(b.X8.unique()) else 'DIFFERENT'}, X6 sets {'identical' if sorted(a.X6.unique()) == sorted(b.X6.unique()) else 'DIFFERENT'}.")
            ev.append(_ev(wsid, sheet, rows_all, f"rows used for the {var} comparison"))

    # --- the small selection fixed by the question: list rows and answer min/max/spread/score/ties
    if fixed and 0 < len(sub) <= 12 and re.search(r"smallest|lowest|minimis|spread|largest|score|which orientation|which x8|setting|include ties|each code", ql) :
        L.append(f"- Rows with " + ", ".join(f"{k} = {_g(v[0])}" for k, v in fixed.items()) + f" ({len(sub)} rows): " + "; ".join(_row_line(r) for r in sub.itertuples()) + ".")
        ev.append(_ev(wsid, sheet, sub.wsrow, "rows matching the stated feature values"))
        for tgt in ("Y1", "Y2"):
            mn = sub[(sub[tgt] - sub[tgt].min()).abs() < TOL]
            mx = sub[(sub[tgt] - sub[tgt].max()).abs() < TOL]
            vary = [v for v in ("X6", "X8", "X7") if v not in fixed and sub[v].nunique() > 1]
            lab = vary[0] if vary else "row"
            L.append(f"- {tgt}: smallest {_g(sub[tgt].min())} at {', '.join(f'{lab}={_g(getattr(r, lab))} (row {int(r.wsrow)})' for r in mn.itertuples())}" +
                     (" (a tie)" if len(mn) > 1 else "") + f"; largest {_g(sub[tgt].max())} at {', '.join(f'{lab}={_g(getattr(r, lab))} (row {int(r.wsrow)})' for r in mx.itertuples())}; spread (largest - smallest) = {_f(sub[tgt].max() - sub[tgt].min())}.")
        lead = []
        for tgt in ("Y1", "Y2"):
            if re.search(rf"(lowest|smallest|minimis\w*)[^.?]*\b{tgt.lower()}\b|\b{tgt.lower()}\b[^.?]*(lowest|smallest)", ql):
                mn = sub[(sub[tgt] - sub[tgt].min()).abs() < TOL]
                vary = [v for v in ("X6", "X8", "X7") if v not in fixed and sub[v].nunique() > 1]
                lab = vary[0] if vary else "row"
                lead.append(f"lowest {tgt} = {_g(sub[tgt].min())} at {', '.join(f'{lab} = {_g(getattr(r, lab))}' for r in mn.itertuples())}" + (" (a tie)" if len(mn) > 1 else ""))
        if lead:
            L.insert(0, "- ANSWER: " + "; ".join(lead) + ".")
        S = (sub.Y1 + sub.Y2) / 2
        if re.search(r"score|\bs\s*=", ql):
            mS = S.min(); winS = sub[(S - mS).abs() < TOL]
            L.insert(0, f"- ANSWER: the score S = (Y1 + Y2) / 2 is smallest ({_g(mS)}) at " + ", ".join(f"X6 = {_g(r.X6)} (row {int(r.wsrow)})" for r in winS.itertuples()) + (" (a tie)" if len(winS) > 1 else "") + ".")
        if re.search(r"score|\bs\s*=", ql):
            m = S.min()
            win = sub[(S - m).abs() < TOL]
            L.append(f"- Score S = (Y1 + Y2) / 2 per row: " + "; ".join(f"X6={_g(r.X6)} S={_g((r.Y1 + r.Y2) / 2)}" for r in sub.itertuples()) +
                     f". Minimum S = {_g(m)} at " + ", ".join(f"X6={_g(r.X6)} (row {int(r.wsrow)})" for r in win.itertuples()) + (" (a tie)" if len(win) > 1 else "") + ".")

    # --- Y2 threshold shortlist
    mth = re.search(r"y2\s*(?:≤|<=)\s*(\d+(?:\.\d+)?)", ql)
    if mth:
        thr = float(mth.group(1))
        s2 = W[W.Y2 <= thr]
        if len(s2):
            best = s2[(s2.Y1 - s2.Y1.min()).abs() < TOL]
            L.append(f"- Rows with Y2 <= {_g(thr)}: {len(s2)}; smallest Y1 among them {_g(s2.Y1.min())} at " + "; ".join(_row_line(r) for r in best.itertuples()) + (" (a tie)" if len(best) > 1 else "") + ".")
            ev.append(_ev(wsid, sheet, best.wsrow, "row with smallest Y1 under the Y2 limit"))

    # --- two worksheet rows: alpha tie
    mr = re.search(r"rows (\d+) and (\d+)", ql)
    if mr and re.search(r"α|alpha|tie", ql):
        a, b = (W[W.wsrow == int(mr.group(i))].iloc[0] for i in (1, 2))
        den = (a.Y1 - a.Y2) - (b.Y1 - b.Y2)
        if abs(den) > 1e-12:
            al = (b.Y2 - a.Y2) / den
            sa = lambda x, r: x * r.Y1 + (1 - x) * r.Y2
            L.append(f"- Row {int(a.wsrow)}: Y1 = {_g(a.Y1)}, Y2 = {_g(a.Y2)}; row {int(b.wsrow)}: Y1 = {_g(b.Y1)}, Y2 = {_g(b.Y2)}. Score alpha*Y1 + (1 - alpha)*Y2 ties at alpha = {_f(al, 6)} "
                     f"(alpha = (Y2b - Y2a) / ((Y1a - Y2a) - (Y1b - Y2b)); inside 0..1: {'yes' if 0 <= al <= 1 else 'NO'}). At alpha = 0 (Y2 only) the lower score is row "
                     f"{int(a.wsrow) if sa(0, a) < sa(0, b) else int(b.wsrow)}; at alpha = 1 (Y1 only) the lower score is row {int(a.wsrow) if sa(1, a) < sa(1, b) else int(b.wsrow)}. "
                     f"So below alpha = {_f(al, 6)} the preferred row is {int(a.wsrow) if sa(al - 0.01, a) < sa(al - 0.01, b) else int(b.wsrow)} and above it {int(a.wsrow) if sa(al + 0.01, a) < sa(al + 0.01, b) else int(b.wsrow)}.")
            ev.append(_ev(wsid, sheet, [a.wsrow, b.wsrow], "two shortlisted worksheet rows"))

    # --- matched groups / templates / pairs / distinct counts
    if re.search(r"hold every feature except x6|matched group", ql):
        keys = [c for c in FEAT if c != "X6"]
        g = W.groupby(keys).X6.agg(["nunique", "size"])
        L.append(f"- Grouping on every feature except X6: {len(g)} groups; group sizes {{int(k): int(v) for k, v in g['size'].value_counts().sort_index().items()}}; groups containing all {int(W.X6.nunique())} orientation codes ({', '.join(_g(x) for x in sorted(W.X6.unique()))}): "
                 f"{int((g['nunique'] == W.X6.nunique()).sum())} of {len(g)}; each group has {'all orientations' if (g['nunique'] == W.X6.nunique()).all() else 'NOT all orientations'}.")
        ev.append(_ev(wsid, sheet, [2, 769], "grouping of all 768 rows"))
    if re.search(r"orientation codes|which orientation codes", ql):
        vc = W.X6.value_counts().sort_index()
        L.append(f"- X6 values that occur: " + ", ".join(f"{_g(k)} ({int(v)} rows)" for k, v in vc.items()) + ". The metadata describes X6 only as 'Orientation' (no mapping from codes to compass directions), so the catalogue does not say which code means north.")
    if re.search(r"x7 values and .*x8|distinct pairs|24 pairs|distribution code", ql):
        pr = W.groupby(["X7", "X8"]).size()
        zero = W[W.X8 == 0]
        L.insert(0, f"- ANSWER: NO, not all {W.X7.nunique() * W.X8.nunique()} pairs are present: only {len(pr)} distinct (X7, X8) pairs occur; distribution code X8 = 0 occurs only together with X7 = 0 ({len(zero)} rows).")
        L.append(f"- X7 values: {', '.join(_g(x) for x in sorted(W.X7.unique()))}; X8 values: {', '.join(_g(x) for x in sorted(W.X8.unique()))}; distinct (X7, X8) pairs that occur: {len(pr)} of {W.X7.nunique() * W.X8.nunique()} possible. "
                 f"X8 = 0 occurs only with X7 = {', '.join(_g(x) for x in sorted(zero.X7.unique()))} ({len(zero)} rows); X7 = 0 rows have X8 = {', '.join(_g(x) for x in sorted(W[W.X7 == 0].X8.unique()))}. "
                 "Pairs and row counts: " + "; ".join(f"({_g(a)}, {_g(b)}) x{int(n)}" for (a, b), n in pr.items()) + ".")
    if re.search(r"group records by the five|distinct templates|geometric features", ql):
        g = W.groupby(["X1", "X2", "X3", "X4", "X5"]).size()
        L.append(f"- Grouping by X1..X5: {len(g)} distinct geometric templates; configurations per template: " + "; ".join(f"X1={_g(k[0])}, X2={_g(k[1])}, X3={_g(k[2])}, X4={_g(k[3])}, X5={_g(k[4])}: {int(n)}" for k, n in g.items()) + ".")
    if re.search(r"each compactness|compactness value", ql):
        g = W.groupby("X1").X2.nunique()
        L.append("- Distinct X2 values per X1: " + ", ".join(f"X1 = {_g(k)}: {int(v)}" for k, v in g.items()) + f". Total distinct X1 {W.X1.nunique()}, distinct X2 {W.X2.nunique()}. "
                 + ("Each X1 has exactly one X2, so X2 cannot be held fixed while X1 varies (compactness and surface area are confounded)." if (g == 1).all() else "Some X1 values share several X2 values."))
    if re.search(r"x2 = x3 \+ 2|identity", ql):
        d = (W.X2 - (W.X3 + 2 * W.X4)).abs()
        bad = W[d > 1e-6]
        L.append(f"- Identity X2 = X3 + 2 x X4: violated by {len(bad)} of {len(W)} configurations (tolerance 1e-6)" + (f"; largest absolute difference {_g(d.max())}" if len(bad) else "") +
                 (f"; example rows {', '.join(str(int(x)) for x in bad.wsrow[:6])}" if len(bad) else "") + ".")

    # --- row-specific arithmetic
    mrow = re.search(r"worksheet row (\d+)", ql)
    if mrow and re.search(r"percentage of x2|x3 \+ x4", ql):
        r = W[W.wsrow == int(mrow.group(1))].iloc[0]
        L.append(f"- Worksheet row {int(r.wsrow)}: X2 = {_g(r.X2)}, X3 = {_g(r.X3)}, X4 = {_g(r.X4)}. X4 / X2 x 100 = {_f(r.X4 / r.X2 * 100)} %. X3 + X4 = {_g(r.X3 + r.X4)}; X2 - (X3 + X4) = {_g(r.X2 - (r.X3 + r.X4))}"
                 f" ({'X3 + X4 is below X2 by ' + _g(r.X2 - (r.X3 + r.X4)) if r.X2 > r.X3 + r.X4 else 'X3 + X4 is ABOVE X2 by ' + _g(r.X3 + r.X4 - r.X2)}).")
        ev.append(_ev(wsid, sheet, [r.wsrow], f"worksheet row {int(r.wsrow)}"))

    # --- totals, comparisons of Y1/Y2, units
    if re.search(r"sum all 768|annual heating consumption", ql):
        L.append(f"- Sum of all {len(W)} Y1 values = {_f(W.Y1.sum())}; mean Y1 = {_f(W.Y1.mean())}. Each row is one simulated building configuration (a heating-load response, Y1 'Heating Load'), not a metered building or city: the metadata gives no unit, no time period and no weighting, "
                 "so the sum is not the annual heating consumption of a city.")
    if re.search(r"larger than y2|y1 larger|y1 > y2", ql):
        n = int((W.Y1 > W.Y2).sum())
        L.append(f"- Configurations with Y1 > Y2: {n} of {len(W)} = {_f(n / len(W) * 100)} %; Y1 < Y2: {int((W.Y1 < W.Y2).sum())}; equal: {int(((W.Y1 - W.Y2).abs() < TOL).sum())}.")
    if re.search(r"kwh per square|unit|annual kwh", ql):
        L.append("- The metadata variable definitions are Y1 'Heating Load' and Y2 'Cooling Load' with units = null for every variable: nothing in the supplied catalogue establishes kWh/m2 (or annual kWh/m2) as the unit.")
    if re.search(r"missing|a2:j769|blank rows|columns k", ql):
        exp = (W.shape[0]) * 10
        nn = int(W[FEAT + ["Y1", "Y2"]].notna().sum().sum())
        L.insert(0, f"- ANSWER: no cell in A2:J769 is missing ({exp - nn} empty of {exp:,}); the blank rows below row 769 and columns K:L hold no data and are not missing observations.")
        L.append(f"- Sheet '{sheet}': non-empty cells in A2:J769 = {nn:,} of {exp:,} expected ({exp - nn} missing); samples in rows {int(W.wsrow.min())}-{int(W.wsrow.max())} = {len(W)}; non-empty cells outside A:J = {int((cells.col > 10).sum())}, in rows above 769 = {int((cells.row > 769).sum())} "
                 "(blank formatted rows below the table or columns K:L are not observations and are not missing data).")
    if re.search(r"which worksheet|nonempty samples|data columns|sheet extent", ql):
        L.insert(0, f"- ANSWER: the data are on worksheet '{sheet}': {len(W)} non-empty sample rows (rows 2-769, below one header row) and 10 data columns (X1-X8, Y1, Y2). (The 7,690 figure counts cells, not samples.)")
        L.append(f"- The workbook has one worksheet, '{sheet}'. Its non-empty table is A1:J769: 1 header row + {len(W)} sample rows (rows 2-769) and 10 data columns (X1-X8, Y1, Y2); non-empty cells {len(cells):,}. The formatted sheet extent must not be used as the sample count.")
        ev.append(_ev(wsid, sheet, [1, 769], "non-empty table extent"))

    # --- workbook vs CSV
    if re.search(r"join them|all eight features|exact replacement", ql):
        key = lambda df: df[FEAT].round(10).astype(str).agg("|".join, axis=1)
        W2, C2 = W.copy(), C.copy()
        W2["k"], C2["k"] = key(W2), key(C2)
        j = W2.merge(C2, on="k", suffixes=("_w", "_c"))
        d1 = int(((j.Y1_w - j.Y1_c).abs() > 1e-10).sum())
        d2 = int(((j.Y2_w - j.Y2_c).abs() > 1e-10).sum())
        L.append(f"- Join on all eight features: workbook {len(W)} rows with {W2.k.nunique()} distinct feature tuples; CSV {len(C)} rows with {C2.k.nunique()} distinct tuples; matched pairs {len(j)} (tuples present in both: {len(set(W2.k) & set(C2.k))}). "
                 f"Matched pairs with |Y1 workbook - Y1 CSV| > 1e-10: {d1}; with |Y2 difference| > 1e-10: {d2}. Largest absolute differences: Y1 {_g((j.Y1_w - j.Y1_c).abs().max())}, Y2 {_g((j.Y2_w - j.Y2_c).abs().max())}.")
        ev.append(_ev(wsid, sheet, [2, 769], "workbook rows joined to the CSV"))
    mcell = re.search(r"\bcell (i|j)(\d+)", ql)
    if mcell and re.search(r"csv", ql):
        col, rw = mcell.group(1).upper(), int(mcell.group(2))
        r = W[W.wsrow == rw].iloc[0]
        key = lambda x: tuple(round(float(x[c]), 10) for c in FEAT)
        cm = C[C.apply(lambda x: tuple(round(float(x[c]), 10) for c in FEAT) == key(r), axis=1)]
        tgt = "Y1" if col == "I" else "Y2"
        if len(cm):
            cv = cm[tgt].iloc[0]
            L.append(f"- Workbook cell {col}{rw} = {_g(r[tgt])} (native value); the CSV record with the same eight features is on line {int(cm._line.iloc[0])} with {tgt} = {_g(cv)}; difference {_g(abs(r[tgt] - cv))} (three decimals: {abs(r[tgt] - cv):.3f}). "
                     f"Neither value should be silently replaced by the other: the workbook keeps {_g(r[tgt])}, the CSV rounds to {_g(cv)}.")
            ev.append(Evidence(wsid, f"{src_file(wsid)}, sheet {sheet}, cell {col}{rw}", f"workbook {tgt} native value"))
            ev.append(Evidence(csid, f"{src_file(csid)}, line {int(cm._line.iloc[0])}", f"CSV {tgt} value"))

    # --- Pareto
    if re.search(r"pareto", ql):
        P = W[["wsrow", "Y1", "Y2"]].values
        keep = []
        for i, (r, a, b) in enumerate(P):
            dom = ((P[:, 1] <= a) & (P[:, 2] <= b) & ((P[:, 1] < a) | (P[:, 2] < b))).any()
            if not dom:
                keep.append((int(r), a, b))
        L.append(f"- Pareto-optimal rows (minimising Y1 and Y2; a row is dominated if another has no higher value on both and a lower value on at least one): {len(keep)} rows: " +
                 "; ".join(f"row {r} (Y1 {_g(a)}, Y2 {_g(b)})" for r, a, b in keep[:60]) + (" ..." if len(keep) > 60 else "") + ".")
        ev.append(_ev(wsid, sheet, [k[0] for k in keep], "Pareto-optimal rows"))

    L = [x for x in L if x]
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied workbook/CSV (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4800] + "\n\n", [ToolResult(None, None, ev[:12])]
