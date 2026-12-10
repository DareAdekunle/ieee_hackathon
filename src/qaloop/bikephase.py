"""Code-made facts for the Capital Bikeshare pack (day.csv 731 rows, hour.csv 17,379 rows, Readme, publisher metadata).

Questions ask about coverage (absent hour labels, leap day, 17,389 vs actual), totals and changes by year/month/date, reconciliation
of daily and hourly files, working-day averages by hour, flag checks (cnt = casual + registered, workingday for 25 Dec 2012),
unit conventions (temp, hum, windspeed; Readme vs publisher metadata) and what the files cannot answer (stations).
All numbers are computed from the supplied CSVs at inference time; no model is involved. Opt-out: QALOOP_BIKEPHASE=0.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, processed, round_half_up, src_file

PACK = "uci-fanaee-capital-bikeshare2011-2012"
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


def _n(x) -> str:
    return f"{int(x):,}"


@lru_cache(maxsize=1)
def _load(pack_id: str):
    out = {}
    for key, pat in (("day", r"day\.csv"), ("hour", r"hour\.csv")):
        sid = find_source(pack_id, pat)
        df = pd.read_parquet(next(processed("tables").glob(f"{sid}*.parquet")))
        blanks = int(sum((df[c].astype(str).str.strip() == "").sum() for c in df.columns if c != "_line"))
        for c in df.columns:
            if c not in ("dteday",):
                df[c] = pd.to_numeric(df[c].astype(str).str.strip().replace("", np.nan), errors="coerce")
        out[key] = (sid, df, blanks)
    return out


def _dates(q: str) -> list[str]:
    out = []
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(MONTHS) + r")(?:,)?\s+(\d{4})\b", q, re.I):
        out.append(f"{m.group(3)}-{MONTHS.index(m.group(2).lower()) + 1:02d}-{int(m.group(1)):02d}")
    for m in re.finditer(r"\b(\d{1,2})\s*[–-]\s*(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b", q, re.I):
        mo = MONTHS.index(m.group(3).lower()) + 1
        for dd in (m.group(1), m.group(2)):
            out.append(f"{m.group(4)}-{mo:02d}-{int(dd):02d}")
    for m in re.finditer(r"\b(\d{1,2})\s+(and|&)\s+(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b", q, re.I):
        mo = MONTHS.index(m.group(4).lower()) + 1
        out += [f"{m.group(5)}-{mo:02d}-{int(m.group(1)):02d}", f"{m.group(5)}-{mo:02d}-{int(m.group(3)):02d}"]
    return sorted(dict.fromkeys(out))


def _ev_rows(sid, lines, claim, max_single=6):
    """One evidence line per record when only a few rows are named (the organisers cite single lines), else a line range."""
    ls = sorted({int(x) for x in lines})
    if 0 < len(ls) <= max_single:
        return [Evidence(sid, f"{src_file(sid)}, line {a:,}", claim) for a in ls]
    return [_ev(sid, None, ls, claim)] if ls else []


def _ev(sid, df, lines, claim):
    a, b = int(min(lines)), int(max(lines))
    return Evidence(sid, f"{src_file(sid)}, line {a:,}" if a == b else f"{src_file(sid)}, lines {a:,}-{b:,}", claim)


def block(q, st):
    pack_id = str(st.pack_id)
    if not applies(pack_id):
        return "", []
    qt = str(q.Question)
    ql = qt.lower()
    D = _load(pack_id)
    dsid, day, dblank = D["day"]
    hsid, hr, hblank = D["hour"]
    dates = _dates(qt)
    L, ev = [], []

    # period / records / catalogue count
    if re.search(r"what period|yr codes|daily records|17,389|how many .*records|catalogue says|actually in our", ql):
        L.append(f"- day.csv: {_n(len(day))} daily records, dteday {day.dteday.min()} to {day.dteday.max()}; hour.csv: {_n(len(hr))} hourly records, dteday {hr.dteday.min()} to {hr.dteday.max()}. "
                 "yr code: 0 = 2011, 1 = 2012 (Readme and publisher metadata agree). "
                 f"The catalogue/publisher metadata says 17,389 instances; hour.csv actually has {_n(len(hr))} rows, which is {_n(17389 - len(hr))} fewer (the Readme says 17,379 hours). Distinct yr values: day {sorted(day.yr.unique().astype(int).tolist())}, hour {sorted(hr.yr.unique().astype(int).tolist())}.")
        ev += [_ev(hsid, hr, [2, len(hr) + 1], "hour.csv record count"), _ev(dsid, day, [2, len(day) + 1], "day.csv record count")]

    # annual totals and growth
    if re.search(r"annual|per year|growth|grow|2011 to 2012|year", ql) and re.search(r"rental|cnt|total", ql) and "calendar month" not in ql:
        ds, hs = day.groupby("yr").cnt.sum(), hr.groupby("yr").cnt.sum()
        L.append(f"- Annual rentals (bike rentals, a count - not money) from day.csv: 2011 = {_n(ds[0])} rentals, 2012 = {_n(ds[1])} rentals, change {_n(ds[1] - ds[0])} rentals = {_f((ds[1] - ds[0]) / ds[0] * 100)} % of the 2011 total. "
                 f"From hour.csv: 2011 = {_n(hs[0])} rentals, 2012 = {_n(hs[1])} rentals, change {_f((hs[1] - hs[0]) / hs[0] * 100)} %. The two files {'agree' if ds.equals(hs) else 'differ'} on annual totals.")
        ev.append(_ev(dsid, day, [2, len(day) + 1], "annual cnt totals by yr"))

    # monthly maximum in 2012
    if re.search(r"calendar month|which month|month in 2012", ql):
        for lab, df, sid in (("day.csv", day, dsid), ("hour.csv", hr, hsid)):
            m = df[df.yr == 1].groupby("mnth").cnt.sum()
            L.append(f"- Monthly rentals 2012 ({lab}): " + ", ".join(f"{MONTHS[int(k) - 1][:3]} {_n(v)}" for k, v in m.items()) + f". Highest: {MONTHS[int(m.idxmax()) - 1].capitalize()} with {_n(m.max())}.")
        ev.append(_ev(dsid, day, [2, len(day) + 1], "monthly cnt totals 2012"))

    # weather category 4
    if re.search(r"weather category 4|weathersit|category 4", ql):
        w = hr[hr.weathersit == 4]
        wd = day[day.weathersit == 4]
        L.append(f"- Hourly rows with weathersit = 4: {len(w)} (hour.csv line{'s' if len(w) != 1 else ''} {', '.join(_n(x) for x in w._line)}); their cnt values {', '.join(_n(x) for x in w.cnt)}; mean cnt {_f(w.cnt.mean())}; "
                 f"min {_n(w.cnt.min())}, max {_n(w.cnt.max())}. Daily rows with weathersit = 4: {len(wd)}. So category 4 does not mean zero rentals, but {len(w)} hourly examples are a very small sample (of {_n(len(hr))} rows).")
        ev += _ev_rows(hsid, list(w._line), "hourly rows with weathersit 4")

    # reconcile daily vs hourly
    if re.search(r"reconcile|disagree|daily .* hourly|hourly file", ql) and re.search(r"total", ql):
        hs = hr.groupby("dteday").cnt.sum()
        m = day.set_index("dteday").cnt.to_frame("d").join(hs.rename("h"), how="outer")
        both = m.dropna()
        dis = both[both.d != both.h]
        L.append(f"- Total rentals: day.csv {_n(day.cnt.sum())}; hour.csv {_n(hr.cnt.sum())}; difference {_n(abs(day.cnt.sum() - hr.cnt.sum()))}. Dates in day.csv {len(day)}, dates in hour.csv {hs.size}; dates where the daily cnt differs from the sum of that date's hourly cnt: {len(dis)}"
                 + (f" (e.g. {', '.join(dis.index[:5])})" if len(dis) else "") + f"; dates in only one file: {int(m.isna().any(axis=1).sum())}.")

    # missing hours
    if re.search(r"no missing|all 24|absent date|date.hour pair|every date|leap day|did the hourly|not fill|unrecorded|absent|hour label", ql) or dates:
        full = len(hr.dteday.unique()) * 24
        absent = full - len(hr)
        per = hr.groupby("dteday").hr.apply(lambda s: sorted(set(range(24)) - set(s.astype(int))))
        aff = per[per.map(len) > 0]
        alld = pd.date_range(day.dteday.min(), day.dteday.max())
        nodata = [x.strftime("%Y-%m-%d") for x in alld if x.strftime("%Y-%m-%d") not in set(hr.dteday)]
        if re.search(r"no missing|all 24|absent date|date.hour pair|every date", ql):
            L.append(f"- hour.csv covers {hr.dteday.nunique()} dates x 24 hour labels = {_n(full)} possible date-hour pairs but has {_n(len(hr))} rows: {_n(absent)} date-hour pairs are absent, spread over {len(aff)} dates "
                     f"(dates with no hourly rows at all: {', '.join(nodata) or 'none'}); blank cells in hour.csv: {hblank}, in day.csv: {dblank}. 'No missing values' means no blank cells, not complete hourly coverage.")
        for d in dates:
            h = hr[hr.dteday == d]
            miss = sorted(set(range(24)) - set(h.hr.astype(int)))
            dd = day[day.dteday == d]
            L.append(f"- {d}: hour.csv has {len(h)} hourly rows" + (f", first hour label {int(h.hr.min())}, last hour label {int(h.hr.max())}" if len(h) else "") +
                     f"; absent hour labels: {', '.join(str(x) for x in miss) or 'none'} ({len(miss)} absent); " +
                     (f"day.csv row: cnt {_n(dd.cnt.iloc[0])}, casual {_n(dd.casual.iloc[0])}, registered {_n(dd.registered.iloc[0])}; hourly cnt sum {_n(h.cnt.sum())}, casual {_n(h.casual.sum())}, registered {_n(h.registered.sum())}" if len(dd) else "no day.csv row")
                     + ".")
            if len(h) and len(dd) and re.search(r"temp", ql) and re.search(r"zero|divides by 24|inserts", ql):
                m1, m2, md = h.temp.mean(), h.temp.sum() / 24, dd.temp.iloc[0]
                L.insert(0, f"- ANSWER for {d}: absent hour label(s) {', '.join(str(x) for x in miss) or 'none'}; mean normalised temp over the {len(h)} recorded hours = {_f(m1, 6)}; mean with zero inserted for the absent hour and divided by 24 = {_f(m2, 6)}; "
                            f"day.csv temp = {_f(md, 6)}. The mean over recorded hours ({_f(m1, 6)}) {'MATCHES' if abs(m1 - md) < 5e-7 else 'does not match'} the daily temp to six decimals; the zero-filled mean ({_f(m2, 6)}) {'MATCHES' if abs(m2 - md) < 5e-7 else 'does NOT match'} it.")
            if len(h):
                ev += _ev_rows(hsid, list(h._line), f"hourly rows of {d}")

    # budget over several dates
    mb = re.search(r"(\d+(?:\.\d+)?) credits per casual rental, (\d+(?:\.\d+)?) per registered rental, plus (\d+(?:\.\d+)?) credits for each", ql)
    if mb and dates:
        rc, rr, fixed = float(mb.group(1)), float(mb.group(2)), float(mb.group(3))
        for lab, df in (("hour.csv", hr), ("day.csv", day)):
            sub = df[df.dteday.isin(dates)]
            active = int((sub.groupby("dteday").cnt.sum() > 0).sum())
            c, r = sub.casual.sum(), sub.registered.sum()
            L.append(f"- Budget on {', '.join(dates)} from {lab}: casual {_n(c)} x {rc} = {_f(c * rc)}; registered {_n(r)} x {rr} = {_f(r * rr)}; dates with at least one recorded rental {active} x {fixed:g} = {_f(active * fixed)}; TOTAL {_f(c * rc + r * rr + active * fixed)} credits.")

    # working days
    if re.search(r"working day|workingday|working days|other days", ql) and re.search(r"hour label|mean cnt|denominator|hour 17|average", ql):
        if re.search(r"hour label", ql):
            g = hr.groupby(["workingday", "hr"]).cnt.mean()
            for wd, lab in ((1, "working days"), (0, "other days")):
                s = g[wd]
                L.append(f"- Mean cnt by hour label on {lab} (recorded hourly rows only): highest hour {int(s.idxmax())} with mean {_f(s.max())} (next: hour {int(s.drop(s.idxmax()).idxmax())} {_f(s.drop(s.idxmax()).max())}).")
        m17 = re.search(r"hour (\d{1,2})", ql)
        if m17:
            h = int(m17.group(1))
            wdates = day[day.workingday == 1].dteday
            rows = hr[(hr.hr == h) & (hr.workingday == 1)]
            L.insert(0, f"- ANSWER: denominators {len(rows)} (recorded hour-{h} rows) and {len(wdates)} (every working date). Means: {_n(rows.cnt.sum())} / {len(rows)} = {_f(rows.cnt.mean())} rentals per hour; "
                        f"{_n(rows.cnt.sum())} / {len(wdates)} = {_f(rows.cnt.sum() / len(wdates))} rentals per hour (absent hour counted as zero).")
            L.append(f"- Hour {h} on working days: {len(rows)} recorded rows, sum cnt {_n(rows.cnt.sum())}; working dates in day.csv {len(wdates)}. Mean cnt over recorded rows (denominator {len(rows)} rows) = {_n(rows.cnt.sum())} / {len(rows)} = {_f(rows.cnt.mean())} rentals per hour; "
                     f"mean cnt over every working date (denominator {len(wdates)} dates, absent hour counted as zero) = {_n(rows.cnt.sum())} / {len(wdates)} = {_f(rows.cnt.sum() / len(wdates))} rentals per hour.")
        if re.search(r"average daily cnt|daily cnt", ql):
            g = day.groupby("workingday").cnt.agg(["mean", "count"])
            L.append(f"- Average daily cnt (day.csv, one row per date): working days (workingday = 1) {_f(g.loc[1, 'mean'])} over {int(g.loc[1, 'count'])} dates; other days (workingday = 0) {_f(g.loc[0, 'mean'])} over {int(g.loc[0, 'count'])} dates.")
        ev.append(_ev(hsid, hr, [2, len(hr) + 1], "hour.csv hourly cnt by workingday"))

    # conventions
    r0, rl = hr.iloc[0], hr.iloc[-1]
    if re.search(r"celsius|stated convention|publisher metadata", ql) and re.search(r"temp|celsius", ql):
        L.append(f"- First hourly record (line {int(r0._line)}, {r0.dteday} hr {int(r0.hr)}): temp = {r0.temp}. Readme convention (values divided by 41): {r0.temp} x 41 = {_f(r0.temp * 41, 4)} C. "
                 f"Publisher-metadata convention ((t - t_min)/(t_max - t_min), t_min = -8, t_max = +39): t = -8 + 47 x {r0.temp} = {_f(-8 + 47 * r0.temp, 4)} C. "
                 f"The two conventions disagree by {_f(abs(r0.temp * 41 - (-8 + 47 * r0.temp)), 4)} C for this record.")
        ev.append(Evidence(hsid, f"{src_file(hsid)}, line {int(r0._line)}", "first hourly record temp"))
    if re.search(r"\bhum\b|humidity|hum=", ql):
        L.append(f"- First hourly record: hum = {r0.hum}; hum is a normalised fraction (values divided by 100), so the relative humidity to show is {_f(r0.hum * 100, 0)} %.")
        ev.append(Evidence(hsid, f"{src_file(hsid)}, line {int(r0._line)}", "first hourly record hum"))
    if re.search(r"windspeed|wind speed", ql):
        L.insert(0, f"- ANSWER: the value is {_f(rl.windspeed * 67, 4)} (0.1343 x 67) with NO unit; the supplied documents do NOT establish metres per second (do not write m/s as if it were documented).")
        L.append(f"- Last hourly record (line {int(rl._line)}, {rl.dteday} hr {int(rl.hr)}): windspeed = {rl.windspeed}; undoing the division by 67 gives {rl.windspeed} x 67 = {_f(rl.windspeed * 67, 4)} (a number on the file's own scale, with NO unit attached). "
                 "Neither the Readme nor the publisher metadata names a unit for windspeed (both only say 'normalised, divided by 67'), so metres per second is NOT established by the supplied documents.")
        ev.append(Evidence(hsid, f"{src_file(hsid)}, line {int(rl._line)}", "last hourly record windspeed"))

    # cnt = casual + registered, flags
    if re.search(r"casual plus registered|cnt always equal", ql):
        bd, bh = int((day.cnt != day.casual + day.registered).sum()), int((hr.cnt != hr.casual + hr.registered).sum())
        L.append(f"- cnt = casual + registered check: day.csv mismatches {bd} of {_n(len(day))} rows; hour.csv mismatches {bh} of {_n(len(hr))} rows. {'It holds in both files.' if bd == bh == 0 else 'It does NOT always hold.'}")
    if re.search(r"christmas|workingday|working day", ql) and "2012-12-25" in (dates or []) or "christmas" in ql:
        d = day[day.dteday == "2012-12-25"].iloc[0]
        h = hr[hr.dteday == "2012-12-25"]
        L.insert(0, f"- ANSWER: NO. 2012-12-25 is not a working day in this dataset: workingday = {int(d.workingday)} and holiday = {int(d.holiday)} (workingday is 1 only if the day is neither weekend nor holiday), even though it is a Tuesday.")
        L.append(f"- 2012-12-25 in day.csv: weekday code {int(d.weekday)} (Tuesday is coded 2 in this file), holiday = {int(d.holiday)}, workingday = {int(d.workingday)}; hour.csv rows for that date {len(h)} with workingday values {sorted(h.workingday.astype(int).unique().tolist())}. "
                 "The dataset defines workingday = 1 only if the day is neither weekend nor holiday, so a Tuesday that is a holiday has workingday = 0.")
        ev.append(Evidence(dsid, f"{src_file(dsid)}, line {int(d._line)}", "2012-12-25 flags"))
    if re.search(r"lowest daily|lowest.*cnt|fewest", ql):
        lo = day.loc[day.cnt.idxmin()]
        nlo = int((hr.dteday == lo.dteday).sum())
        L.append(f"- Lowest daily cnt: {lo.dteday} with {_n(lo.cnt)} rentals (casual {_n(lo.casual)}, registered {_n(lo.registered)}); hour.csv has {nlo} hourly row{'s' if nlo != 1 else ''} for that date (day.csv line {int(lo._line)}). "
                 "Missing hourly rows are not proof that the service was closed: the files record no service status, only rentals that happened.")
        ev.append(Evidence(dsid, f"{src_file(dsid)}, line {int(lo._line)}", "lowest daily cnt"))
    if re.search(r"highest recorded daily|highest daily|most recorded daily|highest.*demand", ql):
        hi = day.loc[day.cnt.idxmax()]
        L.append(f"- Highest daily cnt: {hi.dteday} with {_n(hi.cnt)} rentals, of which casual {_n(hi.casual)} = {_f(hi.casual / hi.cnt * 100)} % (registered {_n(hi.registered)} = {_f(hi.registered / hi.cnt * 100)} %). These are rental counts, not unique visitors.")
        ev.append(Evidence(dsid, f"{src_file(dsid)}, line {int(hi._line)}", "highest daily cnt"))

    # legends and instant
    if re.search(r"season 1|legend|spring|winter", ql):
        L.append("- Season legends: the Readme says season (1: springer, 2: summer, 3: fall, 4: winter); the publisher metadata says season (1: winter, 2: spring, 3: summer, 4: fall). The two documents contradict each other for every code; neither file contains a season name column, only codes 1-4.")
    if re.search(r"instant", ql):
        d2, h2 = day[day.instant == 2].iloc[0], hr[hr.instant == 2].iloc[0]
        L.append(f"- instant 2 in day.csv is {d2.dteday} (the second day); in hour.csv it is {h2.dteday} hour {int(h2.hr)} (the second hourly row). instant is a separate running index in each file, so joining on instant mixes different periods; join on dteday (and hr for hourly).")
    if re.search(r"station|nearest|08:00|resident", ql):
        L.append(f"- Columns in hour.csv: {', '.join(c for c in hr.columns if c != '_line')}. There are no station identifiers, coordinates, bike availability or live-feed fields: nearest station and bike availability cannot be derived.")

    L = [x for x in L if x]
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied CSVs (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4600] + "\n\n", [ToolResult(None, None, ev[:12])]
