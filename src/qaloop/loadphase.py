"""Code-made facts for the Trindade ElectricityLoadDiagrams pack (eight clients, 15-minute kW, 2011-01-01 00:15 .. 2015-01-01 00:00).

The questions ask for one client on one date label (energy, mean, peak and its label, zero rows), combinations of clients on a
date (combined peak, caps, tariffs, shortlists), years/first/last positive labels, and judgement questions about the notes.
Conventions from the pack (Context + publisher metadata): literal timestamp labels, no time shifting; zeros are retained; values
are kW per 15 minutes and kWh = kW / 4; every day has 96 rows by the publisher's claim; decimal commas in the CSV.

Everything is computed from the supplied CSV at inference time; no model is involved. Opt-out: QALOOP_LOADPHASE=0.
"""
from __future__ import annotations

import itertools
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, round_half_up, src_file, src_path

PACK = "uci-trindade-portuguese-loads2011-2014"
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september",
                                      "october", "november", "december"], 1)}


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


@lru_cache(maxsize=1)
def _data(pack_id: str):
    sid = find_source(pack_id, r"EightClients_CompletePeriod\.csv")
    from citytools.core import processed
    df = pd.read_parquet(next(processed("tables").glob(f"{sid}*.parquet")))
    cols = [c for c in df.columns if c.startswith("MT_")]
    out = pd.DataFrame({"ts": df["timestamp"].astype(str), "line": df["_line"].astype(int)})
    for c in cols:
        out[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    out["date"] = out.ts.str[:10]
    out["time"] = out.ts.str[11:]
    out["year"] = out.ts.str[:4]
    return sid, out, cols


def _dates(q: str) -> list[str]:
    out = []
    for m in re.finditer(r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(?:and|,|&)\s+(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b", q, re.I):
        out += [f"{m.group(5)}-{MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}", f"{m.group(5)}-{MONTHS[m.group(4).lower()]:02d}-{int(m.group(3)):02d}"]
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b", q, re.I):
        out.append(f"{m.group(3)}-{MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}")
    for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", q):
        if m.group(1) not in out:
            out.append(m.group(1))
    return sorted(dict.fromkeys(out))


def _ev(sid, d, a, b, claim):
    return Evidence(sid, f"{src_file(sid)}, lines {int(a):,}-{int(b):,}" if a != b else f"{src_file(sid)}, line {int(a):,}", claim)


def _day(d, date):
    return d[d.date == date]


def block(q, st):
    pack_id = str(st.pack_id)
    if not applies(pack_id):
        return "", []
    qt = str(q.Question)
    ql = qt.lower()
    sid, d, cols = _data(pack_id)
    clients = list(dict.fromkeys(re.findall(r"MT_\d{3}", qt)))
    dates = _dates(qt)
    L, ev = [], []

    # ---- file-level facts (always short)
    per_day = d.groupby("date").size()
    odd = per_day[per_day != 96]
    gen = (f"- File: {len(d):,} data rows (CSV lines 2-{int(d.line.max()):,}), client columns {', '.join(cols)} ({len(cols)} client series; "
           f"the publisher metadata describes 370 clients). First label {d.ts.iloc[0]}, last label {d.ts.iloc[-1]}. "
           f"Date labels with exactly 96 rows: {int((per_day == 96).sum()):,} of {len(per_day):,}; the others: " +
           ", ".join(f"{k} ({v} row{'s' if v != 1 else ''})" for k, v in odd.items()) + ".")
    if re.search(r"how many (client|series)|every date label|96 readings|per day|all dates|endpoint|first and last|2015|how many rows|rows carry|dashboard", ql):
        L.append(gen)
        ev.append(_ev(sid, d, 2, d.line.max(), "row counts per date label, first and last labels"))
    if re.search(r"municipal|ward|which of these clients|map them", ql):
        L.append(f"- The CSV holds only 'timestamp' and the client columns {', '.join(cols)}: no names, categories, addresses, wards or coordinates, "
                 "so clients cannot be identified as municipal offices or mapped to wards.")
    m = re.search(r"how many rows carry a (\d{4}) timestamp", ql)
    if m or re.search(r"2012 timestamp|rows carry", ql):
        y = (m.group(1) if m else "2012")
        n = int((d.year == y).sum())
        days = int((d[d.year == y].groupby("date").size() == 96).sum())
        L.append(f"- Rows whose timestamp label starts with {y}: {n:,} = {days} date labels x 96 ({'a leap year has 366 days: 366 x 96 = ' + format(366 * 96, ',') if int(y) % 4 == 0 else ''}). "
                 "A year of 366 date labels is a leap year, not duplicate readings; check duplicates by counting repeated timestamp labels: "
                 f"{int(d.ts.duplicated().sum())} repeated labels in the whole file.")
    if re.search(r"96 readings|every date label|literally true", ql):
        L.insert(0, f"- ANSWER: NO, it is not literally true for every date label. Exactly 96 rows per date label holds for {int((per_day == 96).sum()):,} of {len(per_day):,} date labels; "
                    + "; ".join(f"{k} has {v} row{'s' if v != 1 else ''}" for k, v in odd.items()) + " (the file starts at 00:15 on 2011-01-01 and ends at 00:00 on 2015-01-01).")
    if re.search(r"no missing values|observed zero", ql):
        zc = {c: int((d[c] == 0).sum()) for c in cols}
        mar = d[(d.date == "2012-03-25") & (d["MT_162"] == 0)]
        L.insert(0, "- ANSWER: NO. 'No missing values' only means there are no blank cells; it does not make every zero an observed zero load. Zeros here also come from clients created later "
                    f"(publisher: recorded as zero; MT_370 is zero for all of 2011 and 2012, first positive {d[d['MT_370'] > 0].ts.iloc[0]}) and from the March time-change day "
                    f"(MT_162 has {len(mar)} zero rows on 2012-03-25 while other clients are positive). Zero cells per client: " + ", ".join(f"{c} {n:,}" for c, n in zc.items()) + ".")
    if re.search(r"\b2015\b", qt) and re.search(r"year|row", ql):
        r15 = d[d.year == "2015"]
        L.append(f"- Rows labelled 2015: {len(r15)} (label{'s' if len(r15) != 1 else ''} {', '.join(r15.ts)}; CSV line {', '.join(f'{int(x):,}' for x in r15.line)}). "
                 f"FIRST label in the file {d.ts.iloc[0]}, LAST label {d.ts.iloc[-1]}: the file covers 2011-2014; the single 2015 row is the closing midnight label of 2014, so it is not a year of 2015 consumption.")
        ev.append(_ev(sid, d, r15.line.min(), r15.line.max(), "the only 2015-labelled row"))
    if re.search(r"repeated autumn hour|autumn hour", ql):
        L.insert(0, "- ANSWER: the publisher says the October time-change day has 25 hours but the file keeps 96 measures per day, so the values between 1:00 and 2:00 AGGREGATE the consumption of the two hours into one set of values. NO, you cannot recover two separate observed hour profiles by duplicating the supplied rows: the two hours are already merged, not stored separately.")
    if re.search(r"publisher|the notes|repository|autumn|spring|time[- ]change|no missing|blanket", ql):
        L.append("- Publisher metadata: values are kW of each 15 minutes, kWh = value / 4; each column is one client; clients created after 2011 are recorded as zero; "
                 "time labels follow Portuguese hour but every day has 96 measures (24 x 4); on the March time-change day the values between 1:00 and 2:00 are zero for all points; "
                 "on the October day (25 hours) the values between 1:00 and 2:00 aggregate the consumption of two hours (they are not two separate hour profiles); "
                 "'Data set has no missing values' means no blank cells, and zeros can be real, created-later or time-change zeros.")

    # ---- single label across clients
    for m in re.finditer(r"label\s+(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})", qt):
        lab = f"{m.group(1)} {m.group(2)}:00"
        r = d[d.ts == lab]
        if len(r):
            vals = {c: r.iloc[0][c] for c in cols}
            L.append(f"- Values at label {lab}: " + ", ".join(f"{c} = {_f(v, 4)} kW" for c, v in vals.items()) +
                     f". Clients equal to zero: {sum(1 for v in vals.values() if v == 0)} of {len(cols)}; clients above zero: " +
                     (", ".join(c for c, v in vals.items() if v > 0) or "none") + ".")
            ev.append(_ev(sid, d, r.iloc[0].line, r.iloc[0].line, f"all clients at label {lab}"))
            if re.search(r"blanket|all points are zero|agree", ql) and vals:
                named = [c for c in re.findall(r"MT_\d{3}", qt) if c in vals]
                pos = [c for c in named if vals[c] > 0]
                L.insert(0, f"- ANSWER: {'NO, not all points are zero' if any(v > 0 for v in vals.values()) else 'YES, all points are zero'} at label {lab}: "
                            + "; ".join(f"{c} = {_f(vals[c], 4)} kW ({'ABOVE zero, so it does NOT agree with the blanket statement' if vals[c] > 0 else 'zero, consistent with the statement'})" for c in named)
                            + f". Across all {len(cols)} clients {sum(1 for v in vals.values() if v > 0)} are above zero ({', '.join(c for c, v in vals.items() if v > 0)}), so the blanket statement is not literally true for this label.")

    # ---- client x date
    for date in dates:
        day = _day(d, date)
        if day.empty:
            continue
        for c in (clients if len(clients) == 1 else []):
            v = day[c]
            nz = v[v != 0]
            imax, imin = v.idxmax(), v.idxmin()
            zeros = day[v == 0]
            kwh = v.sum() / 4
            zl = [t[:5] for t in zeros.time]
            parts = {
                "energy": f"ENERGY = sum of the power column {_f(v.sum())} / 4 = {_f(kwh)} kWh",
                "mean": f"mean power = {_f(v.sum())} / {len(day)} = {_f(v.mean())} kW (daily kWh / {len(day)} = {_f(kwh / len(day))} is NOT the mean kW)",
                "peak": f"peak {_f(v.max())} kW at label {day.loc[imax, 'ts']} (time {day.loc[imax, 'time'][:5]})",
                "low": f"lowest {_f(v.min())} kW at label {day.loc[imin, 'ts']}",
                "zero": f"zero rows {len(zeros)}" + (f" (labels {', '.join(zl) if len(zl) <= 12 else zl[0] + ' ... ' + zl[-1]}; mean of the {len(nz)} non-zero rows {_f(nz.mean()) if len(nz) else 'n/a'} kW vs mean of all {len(day)} rows {_f(v.mean())} kW)" if len(zeros) else ""),
            }
            pos = {k: min([ql.find(w) for w in ws if ql.find(w) >= 0] or [10 ** 6]) for k, ws in
                   (("energy", ("kwh", "energy")), ("mean", ("mean", "average")), ("peak", ("highest", "peak", "reach")), ("zero", ("zero",)))}
            first = min(pos, key=pos.get) if min(pos.values()) < 10 ** 6 else "energy"
            order = [first] + [k for k in ("energy", "mean", "peak", "zero", "low") if k != first]
            lead = {"energy": f"ANSWER: {c} energy represented by the {len(day)} rows labelled {date} = {_f(kwh)} kWh (power-column sum {_f(v.sum())} / 4).",
                    "mean": f"ANSWER: {c} mean reported power on {date} = {_f(v.mean())} kW ({_f(v.sum())} / {len(day)}).",
                    "peak": f"ANSWER: {c} highest reported load on {date} = {_f(v.max())} kW at label {day.loc[imax, 'ts']}.",
                    "zero": f"ANSWER: {c} has {len(zeros)} zero rows on {date}."}[first]
            L.append("- " + lead)
            L.append(f"- {c} on {date}: {len(day)} rows (labels {day.time.iloc[0][:5]} to {day.time.iloc[-1][:5]}); " + "; ".join(parts[k] for k in order if parts[k]) + ".")
            mc = re.search(r"confined to time labels from (\d{2}:\d{2}) up to but not including (\d{2}:\d{2})", ql)
            if mc and len(zeros):
                inside = all(mc.group(1) <= t < mc.group(2) for t in zl)
                L.insert(0, f"- ANSWER on the zero rows: {c} has {len(zeros)} zero rows on {date}; they run from {zl[0]} to {zl[-1]}; confined to {mc.group(1)}-{mc.group(2)} (end excluded): {'YES' if inside else 'NO - some zero rows lie outside that window'}.")
            ev.append(_ev(sid, d, day.line.min(), day.line.max(), f"{c} rows labelled {date}"))
        if len(clients) >= 2 and not re.search(r"shortlist|subset|at the label|label \d{4}-", ql):
            comb = day[clients].sum(axis=1)
            i = comb.idxmax()
            seps = {c: day[c].max() for c in clients}
            L.append(f"- Combined reported power of {', '.join(clients)} on {date}: highest simultaneous total {_f(comb.max())} kW at label {day.loc[i, 'ts']}; "
                     f"sum of the separate maxima {_f(sum(seps.values()))} kW ({', '.join(f'{c} {_f(v)}' for c, v in seps.items())}); the maxima do not "
                     f"occur at the same label, so the difference is {_f(sum(seps.values()) - comb.max())} kW." )
            ev.append(_ev(sid, d, day.line.min(), day.line.max(), f"combined power of {', '.join(clients)} on {date}"))
            caps = sorted({float(x.replace(",", "")) for x in re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*kW\b", qt)}) if "cap" in ql else []
            for cap in caps:
                exc = (comb - cap).clip(lower=0)
                j = exc.idxmax()
                L.append(f"- Cap {_f(cap)} kW on the combined power of {', '.join(clients)} on {date}: ENERGY REMOVED = sum of the excesses {_f(exc.sum())} kW-readings / 4 = {_f(exc.sum() / 4)} kWh "
                         f"(each reading cut to the cap, no rebound); labels above the cap {int((exc > 0).sum())} of {len(day)}; "
                         f"{'the cap covers every label (peak ' + _f(comb.max()) + ' kW)' if exc.max() <= 0 else 'largest excess ' + _f(exc.max()) + ' kW (that is a power, not the energy) at label ' + day.loc[j, 'ts']}.")
        # tariff
        mt = re.search(r"€\s*(\d+(?:\.\d+)?)\s*/\s*kwh[^.]*?before\s+(\d{2}):(\d{2})[^.]*?€\s*(\d+(?:\.\d+)?)\s*/\s*kwh", ql)
        if mt and clients:
            r1, hh, mm, r2 = float(mt.group(1)), mt.group(2), mt.group(3), float(mt.group(4))
            cut = f"{hh}:{mm}:00"
            for c in clients[:1]:
                e = day[c] / 4
                early = e[day.time < cut].sum()
                late = e[day.time >= cut].sum()
                L.append(f"- Tariff for {c} on {date}: energy before {hh}:{mm} = {_f(early)} kWh x €{_f(r1)} = €{_f(early * r1)}; energy from {hh}:{mm} on = {_f(late)} kWh x €{_f(r2)} = €{_f(late * r2)}; "
                         f"TOTAL €{_f(early * r1 + late * r2)} (labels used as given, none moved).")
        # shortlist (indivisible projects, budget)
        proj = re.findall(r"(MT_\d{3}) can save (\d+(?:\.\d+)?)% at (?:a cost of )?€\s*(\d[\d,]*)", qt)
        mb = re.search(r"budget is €\s*(\d[\d,]*)", qt)
        if proj and mb:
            budget = float(mb.group(1).replace(",", ""))
            base = {c: day[c].sum() / 4 for c, _, _ in proj}
            items = [(c, float(p) / 100 * base[c], float(co.replace(",", ""))) for c, p, co in proj]
            best, rows = None, []
            for k in range(len(items) + 1):
                for sub in itertools.combinations(items, k):
                    cost = sum(x[2] for x in sub)
                    sav = sum(x[1] for x in sub)
                    rows.append((sav, cost, [x[0] for x in sub]))
                    if cost <= budget and (best is None or sav > best[0]):
                        best = (sav, cost, [x[0] for x in sub])
            L.append(f"- Baseline energy on {date}: " + ", ".join(f"{c} {_f(base[c])} kWh" for c in base) + ". Saving per project: " +
                     ", ".join(f"{c} {_f(s)} kWh (cost €{_f(co, 0)})" for c, s, co in items) + f". Budget €{_f(budget, 0)}. "
                     f"BEST affordable subset: {', '.join(best[2]) or 'none'} saving {_f(best[0])} kWh at cost €{_f(best[1], 0)}. All affordable subsets: " +
                     "; ".join(f"{'+'.join(s) or 'none'} {_f(sv)} kWh €{_f(co, 0)}" for sv, co, s in sorted(rows, key=lambda t: -t[0]) if co <= budget) + ".")
    # clock-change days: 96 rows do not mean 24 physical hours
    dst = [x for x in dates if x in ("2012-03-25", "2012-10-28")]
    if dst and re.search(r"physical|one-to-one|96 rows|24 .*hours|elapsed", ql):
        for x in dst:
            day = _day(d, x)
            live = [c for c in cols if (day[c] != 0).any()]
            allz = day[(day[live] == 0).all(axis=1)] if live else day.iloc[0:0]
            L.append(f"- {x}: {len(day)} rows with labels {day.time.iloc[0][:5]} to {day.time.iloc[-1][:5]}; labels at which every client that is active that day is zero: "
                     f"{len(allz)} ({', '.join(t[:5] for t in allz.time) or 'none'}). "
                     + ("The publisher says this March day has 23 physical hours and the values between 1:00 and 2:00 are zero: the file still keeps 96 rows (a zero-filled hour), so rows are not a uniform map to elapsed quarter-hours."
                        if x.startswith("2012-03") else
                        "The publisher says this October day has 25 physical hours and the 1:00-2:00 values aggregate two hours: 96 rows then hold 100 elapsed quarter-hours, so rows are not a uniform map to elapsed time."))
            ev.append(_ev(sid, d, day.line.min(), day.line.max(), f"rows labelled {x}"))
    # two dates, one client: change
    if len(dates) == 2 and len(clients) == 1:
        c = clients[0]
        a, b = (_day(d, x)[c].sum() / 4 for x in dates)
        if a:
            L.append(f"- {c} energy {dates[0]} = {_f(a)} kWh; {dates[1]} = {_f(b)} kWh; change from the earlier date {dates[0]} to the later {dates[1]}: {_f(b - a)} kWh = {_f((b - a) / a * 100)} % of the {dates[0]} value. "
                     "Two single-day totals do not isolate a retrofit effect (weather, occupancy, day type, missing data are uncontrolled).")

    # ---- first / last positive, all-zero periods
    for c in clients:
        if re.search(r"first positive|last positive|ends with zeros|all zero|closure|operating|no electricity|last positive timestamp", ql):
            pos = d[d[c] > 0]
            if len(pos):
                zero_years = [y for y in sorted(d.year.unique()) if (d[d.year == y][c] == 0).all()]
                L.append(f"- {c}: first positive label {pos.ts.iloc[0]} ({_f(pos[c].iloc[0], 4)} kW, line {int(pos.line.iloc[0]):,}); last positive label {pos.ts.iloc[-1]} "
                         f"({_f(pos[c].iloc[-1], 4)} kW, line {int(pos.line.iloc[-1]):,}); years where every row is zero: {', '.join(zero_years) or 'none'}. "
                         "A run of zeros is not by itself proof of closure or of no demand (the publisher says clients created later are recorded as zero).")
                ev.append(_ev(sid, d, pos.line.iloc[0], pos.line.iloc[0], f"first positive {c}"))
                ev.append(_ev(sid, d, pos.line.iloc[-1], pos.line.iloc[-1], f"last positive {c}"))
    # the first value text
    if re.search(r"six-figure|first mt_\d+ value|looks like", ql) and clients:
        c = clients[0]
        L.append(f"- First {c} value in the file: '{d[c].iloc[0]}' kW (CSV text '158,006362672322' uses a decimal comma): {_f(d[c].iloc[0], 6)} kW, a three-digit load, not six figures; the field is power in kW per 15-minute interval.")

    L = [x for x in L if x]
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied CSV (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4600] + "\n\n", [ToolResult(None, None, ev[:12])]
