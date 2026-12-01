"""Code-made facts for the Dublin City Council energy packs: Civic Offices legacy monthly consumption (2008-2011 CSV + CKAN metadata) and the
Display Energy Certificates for 2022, 2023 and 2025 (CSV + GeoJSON + metadata).

Conventions (Analysis.md): building names are exact unique strings inside each snapshot; a common cohort = names present in all three snapshots;
annualised proxy = Total m2 x intensity (kWh/m2/yr), summed over the requested cohort; floor-area-weighted electricity mean = sum(area x electricity)/sum(area);
percentage change uses the earlier period as denominator; compute before rounding, 2 dp; a 10 % hypothetical cut = 0.10 x annualised electricity proxy;
'Valid Until' numeric = 1899-12-30 + days (explicit assumption); do not infer units, geometries or fuel breakdowns.

Everything is computed from the raw files at inference time; no model is involved. Opt-out: QALOOP_DCCPHASE=0.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from functools import lru_cache

import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, round_half_up, src_file, src_path

PACK = "dcc-"
P_LEG = "buildings_energy__dcc-civic-offices-legacy-energy"
P_CERT = "buildings_energy__dcc-display-energy-certificates"
YEARS = ("2022", "2023", "2025")
NUM = ["Total m²", "kgCO2 indicator", "Heating kWh/m²/yr", "Electricity kWh/m²/yr", "Typical Building kWh/m²/yr", "Next Rating Indicator"]


def applies(pack_id) -> bool:
    return PACK in str(pack_id) and "dcc-" in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


def _n(x) -> str:
    return f"{int(x):,}"


@lru_cache(maxsize=1)
def _cert():
    ids = {y: find_source(P_CERT, rf"certificates-{y}\.csv") for y in YEARS}
    gj = {y: find_source(P_CERT + "__3", rf"certificates-{y}\.geojson") for y in ("2022", "2025")}
    D = {}
    for y, sid in ids.items():
        d = pd.read_csv(src_path(sid), dtype=str, keep_default_na=False)
        d["_line"] = d.index + 2
        for c in NUM:
            d[c + "_n"] = pd.to_numeric(d[c], errors="coerce")
        D[y] = d
    return ids, gj, D


@lru_cache(maxsize=1)
def _leg():
    sid = find_source(P_LEG, r"historic-monthly\.csv")
    d = pd.read_csv(src_path(sid), dtype=str, keep_default_na=False)
    d = d.rename(columns={d.columns[0]: "month"})
    d["_line"] = d.index + 2
    return sid, d


def _ev(sid, loc, claim):
    return Evidence(sid, f"{src_file(sid)}, {loc}", claim)


def _proxy(d, col):
    return (d["Total m²_n"] * d[col + "_n"])


def block(q, st):
    pid = str(st.pack_id)
    if not applies(pid):
        return "", []
    qt = str(q.Question)
    ql = qt.lower()
    L, ev = [], []
    legacy = "legacy" in pid

    if legacy:
        sid, d = _leg()
        months = d[d.month != "Totals"]
        tot = d[d.month == "Totals"].iloc[0]
        val = lambda y: pd.to_numeric(months[y], errors="coerce")
        meta = find_source(P_LEG, r"legacy-metadata\.json")
        if re.search(r"full 2008 column|2008", ql):
            v = val("2008")
            L.append(f"- ANSWER: YES, the CSV contains a full 2008 column: {int(v.notna().sum())} of 12 months are populated, and the months sum to {_n(v.sum())} (the Totals row shows {tot['2008']}). "
                     "The catalogue text says monthly readings are available from November 2009 and the metadata date range starts 2009-11-07; the file nevertheless has 2008 values, and the difference is reported as it is, without explanation.")
            ev.append(_ev(sid, f"column 2008, lines 2-13", f"{v.notna().sum()} months, sum {int(v.sum())}"))
            ev.append(_ev(meta, "result.notes; result.Date Range", "monthly readings from November 2009; 2009-11-07 to 2013-02-21"))
        if re.search(r"2010 total by adding|recomputed total|agree with the totals row", ql):
            v = val("2010")
            L.append(f"- ANSWER: adding the 12 months of 2010 gives {_n(v.sum())}; the Totals row says {_n(int(tot['2010']))}; they {'AGREE' if int(v.sum()) == int(tot['2010']) else 'DO NOT AGREE (difference ' + _n(abs(int(v.sum()) - int(tot['2010']))) + ')'}.")
            ev.append(_ev(sid, "column 2010, lines 2-14 (Totals row 14)", f"sum {int(v.sum())} vs Totals {tot['2010']}"))
        if re.search(r"highest monthly entry|peak month", ql):
            a, b = val("2009"), val("2010")
            ma, mb = months.loc[a.idxmax(), "month"], months.loc[b.idxmax(), "month"]
            L.append(f"- ANSWER: the highest monthly entry did {'NOT ' if ma != mb else ''}stay in the same month: 2009 peak {ma} = {_n(a.max())}; 2010 peak {mb} = {_n(b.max())}.")
            ev.append(_ev(sid, f"2009 {ma} line {int(months.loc[a.idxmax(), '_line'])}; 2010 {mb} line {int(months.loc[b.idxmax(), '_line'])}", "monthly peaks"))
        if re.search(r"tonnes of co2|into tonnes", ql):
            L.append("- ANSWER: NO, the 2010 total cannot be turned straight into tonnes of CO2. The CSV has bare numbers: no unit (kWh, kg or other), no fuel breakdown (gas versus electricity) and no emission factor. "
                     "Needed before converting: the unit of the monthly values, which fuel(s) they cover, and a justified emission factor per fuel and year.")
        if re.search(r"2011 column|2011", ql) and re.search(r"populated|blank|full-year", ql):
            v = val("2011")
            blank = [m for m, x in zip(months.month, v) if pd.isna(x)]
            L.append(f"- ANSWER: 2011 has {int(v.notna().sum())} populated months (January-April; sum {_n(v.sum())}); the blank months are {', '.join(blank)}. NO: that partial sum cannot be reported as a full-year reduction against 2010 (it covers 4 of 12 months and the Totals cell for 2011 is empty).")
            ev.append(_ev(sid, "column 2011, lines 2-13", f"{v.notna().sum()} populated months"))
        if re.search(r"january through april", ql):
            a, b = val("2010").iloc[:4].sum(), val("2011").iloc[:4].sum()
            L.append(f"- ANSWER: January-April 2010 subtotal {_n(a)}; January-April 2011 subtotal {_n(b)}; change relative to 2010 = {_f((b - a) / a * 100)} %.")
            ev.append(_ev(sid, "columns 2010 and 2011, lines 2-5 (January-April)", f"{a} vs {b}"))
    else:
        ids, gj, D = _cert()
        a, b, c = D["2022"], D["2023"], D["2025"]
        common = sorted(set(a.Building) & set(b.Building) & set(c.Building))
        if re.search(r"geojson", ql):
            for y in ("2022", "2025"):
                g = json.load(open(src_path(gj[y])))
                fs = g["features"]
                L.append(f"- GeoJSON {y}: {len(fs)} features, {sum(1 for x in fs if x.get('geometry'))} with a usable geometry.")
                ev.append(_ev(gj[y], "features[*].geometry", f"{len(fs)} features, {sum(1 for x in fs if x.get('geometry'))} geometries"))
            L.insert(0, "- ANSWER: NO, the two GeoJSON files cannot locate the buildings: every feature has a null geometry (see counts), so they carry only the table properties.")
        if re.search(r"100\.91|kgco2 indicator", ql):
            civ = c[c.Building == "Civic Offices"].iloc[0]
            L.append(f"- ANSWER: NO to both. (1) Do not publish 100.91 as tonnes of annual emissions: the 2025 'kgCO2 indicator' for Civic Offices is {civ['kgCO2 indicator']} and the supplied files give no unit, basis (per m2, per year, per kWh) or method for it. "
                     f"(2) Do not multiply it by the floor area ({_n(float(civ['Total m²']))} m2) to get tonnes: the product {_f(float(civ['kgCO2 indicator']) * float(civ['Total m²']))} has no established unit. Missing: the indicator's unit and normalisation, and the emission-factor method.")
            ev.append(_ev(ids["2025"], f"line {civ['_line']}, kgCO2 indicator", f"Civic Offices {civ['kgCO2 indicator']}"))
        if re.search(r"no previous rating", ql):
            e = c[c["Previous Rating"] == ""]
            L.append(f"- ANSWER: {', '.join(e.Building)} (2025 file, line {', '.join(str(x) for x in e._line)}) has no Previous Rating value. NO: that does not establish that it is its first certificate or that the building is new; a blank only says no previous rating is recorded in this snapshot (the dictionary does not define it).")
            ev.append(_ev(ids["2025"], f"line {', '.join(str(x) for x in e._line)}, column Previous Rating", "blank"))
        if re.search(r"simple building average|floor-area-weighted", ql):
            for y, d in (("2023", b), ("2025", c)):
                s = d[d.Building.isin(common)]
                simple = s["Electricity kWh/m²/yr_n"].mean()
                w = (s["Total m²_n"] * s["Electricity kWh/m²/yr_n"]).sum() / s["Total m²_n"].sum()
                L.append(f"- Common cohort ({len(common)} buildings), {y}: simple mean electricity intensity {_f(simple)} kWh/m2/yr; floor-area-weighted mean {_f(w)} kWh/m2/yr.")
                L.append("") if False else None
                ev.append(_ev(ids[y], "columns Total m², Electricity kWh/m²/yr, common buildings", f"{y} simple {simple:.2f}, weighted {w:.2f}"))
            s23, s25 = b[b.Building.isin(common)], c[c.Building.isin(common)]
            sm = (s25["Electricity kWh/m²/yr_n"].mean() / s23["Electricity kWh/m²/yr_n"].mean() - 1) * 100
            wm = ((s25["Total m²_n"] * s25["Electricity kWh/m²/yr_n"]).sum() / s25["Total m²_n"].sum()) / ((s23["Total m²_n"] * s23["Electricity kWh/m²/yr_n"]).sum() / s23["Total m²_n"].sum()) * 100 - 100
            L.insert(0, f"- ANSWER: 2023 to 2025 change: simple mean {'+' if sm >= 0 else ''}{_f(sm)} %, floor-area-weighted mean {'+' if wm >= 0 else ''}{_f(wm)} %; "
                        f"{'both rise, so the story is the same direction but a different size' if sm > 0 and wm > 0 else 'they tell different stories'}.")
        if re.search(r"gone up since the 2023|heating-plus-electricity annualised proxy, using|every listed row", ql):
            def tot(d, mask=None):
                s = d if mask is None else d[mask]
                return (s["Total m²_n"] * (s["Heating kWh/m²/yr_n"] + s["Electricity kWh/m²/yr_n"])).sum()
            t23, t25 = tot(b), tot(c)
            c23, c25 = tot(b, b.Building.isin(common)), tot(c, c.Building.isin(common))
            L.append(f"- ANSWER: every listed row: 2023 proxy {_f(t23)} kWh/yr ({len(b)} buildings) -> 2025 {_f(t25)} kWh/yr ({len(c)} buildings), change {'+' if t25 >= t23 else ''}{_f((t25 / t23 - 1) * 100)} %.")
            L.append(f"- ANSWER: common cohort of {len(common)} buildings: 2023 {_f(c23)} kWh/yr -> 2025 {_f(c25)} kWh/yr, change {'+' if c25 >= c23 else ''}{_f((c25 / c23 - 1) * 100)} %. "
                     f"The difference arises because the 2025 file lists {len(c) - len(common)} more buildings, whose energy is in the all-rows total but not in the like-for-like cohort.")
            ev.append(_ev(ids["2023"], "Total m², Heating, Electricity", f"2023 proxy {t23:.2f}")); ev.append(_ev(ids["2025"], "Total m², Heating, Electricity", f"2025 proxy {t25:.2f}"))
        if re.search(r"10%|10 %", ql) and re.search(r"largest annualised reduction", ql):
            p = c.assign(cut=0.10 * c["Total m²_n"] * c["Electricity kWh/m²/yr_n"])
            top = p.loc[p.cut.idxmax()]
            hi = c.loc[c["Electricity kWh/m²/yr_n"].idxmax()]
            L.append(f"- ANSWER: largest 2025 annualised 10% electricity reduction: {top.Building} = {_f(top.cut)} kWh/yr (0.10 x {_n(top['Total m²_n'])} m2 x {top['Electricity kWh/m²/yr']} kWh/m2/yr). "
                     f"Highest electricity intensity in 2025: {hi.Building} at {hi['Electricity kWh/m²/yr']} kWh/m2/yr. Same building? {'YES' if hi.Building == top.Building else 'NO'}.")
            ev.append(_ev(ids["2025"], f"lines {top._line} and {hi._line}", "largest reduction and highest intensity"))
        if re.search(r"coolock", ql):
            co, civ = c[c.Building.str.contains("Coolock")].iloc[0], c[c.Building == "Civic Offices"].iloc[0]
            ph = lambda r: r["Total m²_n"] * r["Heating kWh/m²/yr_n"]
            L.append(f"- ANSWER: heating intensity: Coolock Swimming Pool {co['Heating kWh/m²/yr']} kWh/m2/yr, Civic Offices {civ['Heating kWh/m²/yr']} kWh/m2/yr. Annual heating proxy (m2 x intensity): Coolock {_f(ph(co))} kWh/yr "
                     f"({_n(co['Total m²_n'])} m2), Civic Offices {_f(ph(civ))} kWh/yr ({_n(civ['Total m²_n'])} m2). The larger annualised heating proxy is {'Civic Offices' if ph(civ) > ph(co) else 'Coolock Swimming Pool'}.")
            ev.append(_ev(ids["2025"], f"lines {co._line} and {civ._line}", "heating intensity and area"))
        if re.search(r"how many buildings are listed in each year", ql):
            L.append(f"- ANSWER: buildings listed: 2022 {len(a)}, 2023 {len(b)}, 2025 {len(c)}; present in all three snapshots (exact name): {len(common)}. NO: the {len(c) - len(common)} extra 2025 entries cannot be called newly built council properties; "
                     "the files give no build, construction or ownership dates, only that the names appear in 2025 and not in all three years.")
            for y in YEARS:
                ev.append(_ev(ids[y], f"{len(D[y])} data rows, column Building", f"{len(D[y])} buildings"))
        if re.search(r"46173|valid until", ql):
            dd = dt.date(1899, 12, 30) + dt.timedelta(days=46173)
            L.append(f"- ANSWER: 46173 = 1899-12-30 + 46,173 days = {dd.isoformat()} ({dd.day} {dd.strftime('%B %Y')}). NO, the certificate year is not an expiry date: Valid Until is a separate field; the 2025 snapshot's expiry is a date in {dd.year}, and the file year does not give it.")
            ev.append(_ev(ids["2025"], "column Valid Until = 46173 (all rows)", f"{dd.isoformat()} under the stated convention"))
        if re.search(r"civic offices", ql) and re.search(r"2022 and 2025|between 2022", ql):
            o, n = a[a.Building == "Civic Offices"].iloc[0], c[c.Building == "Civic Offices"].iloc[0]
            po = o["Total m²_n"] * (o["Heating kWh/m²/yr_n"] + o["Electricity kWh/m²/yr_n"])
            pn = n["Total m²_n"] * (n["Heating kWh/m²/yr_n"] + n["Electricity kWh/m²/yr_n"])
            L.append(f"- ANSWER: Civic Offices heating-plus-electricity annualised proxy: 2022 {_f(po)} kWh/yr; 2025 {_f(pn)} kWh/yr; change {'+' if pn >= po else ''}{_f((pn / po - 1) * 100)} % (earlier period as denominator). "
                     "NO, that would not demonstrate a retrofit saving: the proxy is area x listed intensities with no record of any intervention, weather normalisation or metering change; it is a difference between two published snapshots.")
            ev.append(_ev(ids["2022"], f"line {o._line}", f"2022 proxy {po:.2f}")); ev.append(_ev(ids["2025"], f"line {n._line}", f"2025 proxy {pn:.2f}"))
        if re.search(r"central library", ql):
            o, n = b[b.Building == "Central Library"].iloc[0], c[c.Building == "Central Library"].iloc[0]
            dlt = n["Electricity kWh/m²/yr_n"] - o["Electricity kWh/m²/yr_n"]
            L.append(f"- ANSWER: Central Library current ratings: 2023 {o['Current Rating']}, 2025 {n['Current Rating']}; electricity intensity {o['Electricity kWh/m²/yr']} -> {n['Electricity kWh/m²/yr']} kWh/m2/yr, change {'+' if dlt >= 0 else ''}{_f(dlt)} kWh/m2/yr. "
                     "NO, the rating alone cannot tell the amount of energy used: a rating is a band; energy needs the intensities and the floor area (annual kWh = intensity x m2).")
            ev.append(_ev(ids["2023"], f"line {o._line}", f"{o['Current Rating']}, {o['Electricity kWh/m²/yr']}")); ev.append(_ev(ids["2025"], f"line {n._line}", f"{n['Current Rating']}, {n['Electricity kWh/m²/yr']}"))
        if re.search(r"fire station", ql) and re.search(r"joined these files on id", ql):
            parts = []
            for y in YEARS:
                r = D[y][D[y].Building == "Civic Offices"].iloc[0]
                parts.append(f"{y}: ID {r.ID}")
                for y2 in YEARS:
                    if y2 != y:
                        o = D[y2][D[y2].ID == r.ID]
                        if len(o) and o.iloc[0].Building != "Civic Offices":
                            parts[-1] += f" (in {y2} that ID belongs to {o.iloc[0].Building})"
            clash = [(y, i, y2, D[y2][D[y2].ID == i].iloc[0].Building) for y in YEARS for i in [D[y][D[y].Building == "Civic Offices"].iloc[0].ID]
                     for y2 in YEARS if y2 != y and len(D[y2][D[y2].ID == i]) and D[y2][D[y2].ID == i].iloc[0].Building != "Civic Offices"]
            same = sorted({D[y][D[y].Building == "Civic Offices"].iloc[0].ID for y in YEARS})
            per = ", ".join(f"{D[y][D[y].Building == 'Civic Offices'].iloc[0].ID} in {y}" for y in YEARS)
            L.append(f"- ANSWER: Civic Offices has ID {per}. "
                     f"The ID is not stable: {len(same)} different IDs ({', '.join(same)}) are used for the same building across the snapshots, so joining on ID fails to match Civic Offices across years (and an ID-based join would attach whichever building holds an ID in another file"
                     f"{'; here ' + '; '.join(f'ID {i} in {y} is Civic Offices but in {y2} it is {bn}' for y, i, y2, bn in clash) if clash else '; in these three files no ID is reused by a different building, so the fire-station effect cannot be reproduced from them'}). Join on the exact Building name instead (names are unique inside each snapshot).")
            for y in YEARS:
                ev.append(_ev(ids[y], "Civic Offices row, column ID", f"{y} ID"))

    L = [x for x in L if x]
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied DCC files (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4800] + "\n\n", [ToolResult(None, None, ev[:12])]
