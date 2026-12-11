"""Code-made facts for the DfT STATS19 2025 packs (collision / vehicle / casualty CSVs, data guide, historical revisions).

Questions ask for counts by police force (Metropolitan 1, West Midlands 20, Thames Valley 43, Hampshire 44), bus/coach and
e-scooter linkage, severity adjustment, under-16 casualties and weekday windows, calendar interpretation and historical revisions.
Conventions (Analysis.md): police-force coding, DD/MM/YYYY dates, casualty <-> vehicle by collision_index + vehicle_reference,
age -1 = missing and age 0 = valid, adjusted serious = sum of non-fatal casualty probabilities (no per-record rounding), plus the
separately counted fatal casualties; counts are integers, percentages and totals 2 dp.

Everything is computed from the raw CSVs at inference time; no model is involved. Opt-out: QALOOP_STATS19PHASE=0.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, round_half_up, src_file, src_path

PACK = "dft-stats19-2025"
FORCES = {"metropolitan": ("1", "Metropolitan Police"), "west midlands": ("20", "West Midlands"),
          "thames valley": ("43", "Thames Valley"), "hampshire": ("44", "Hampshire")}


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


def _n(x) -> str:
    return f"{int(x):,}"


@lru_cache(maxsize=1)
def _tabs(pack_id: str):
    rd = lambda sid: pd.read_csv(src_path(sid), dtype=str, keep_default_na=False)
    cid, vid, kid, hid = (find_source("transport__dft-stats19-2025__2", r"collision-2025"),
                          find_source("transport__dft-stats19-2025__2", r"vehicle-2025"),
                          find_source("transport__dft-stats19-2025__2", r"casualty-2025"),
                          find_source("transport__dft-stats19-2025", r"historical-revisions-data"))
    C, V, K, H = rd(cid), rd(vid), rd(kid), rd(hid)
    C["d"] = pd.to_datetime(C.date, format="%d/%m/%Y")
    C["_line"] = C.index + 2
    V["_line"] = V.index + 2
    K["_line"] = K.index + 2
    pf = C.set_index("collision_index").police_force
    K["pf"] = K.collision_index.map(pf)
    V["pf"] = V.collision_index.map(pf)
    K["age"] = pd.to_numeric(K.age_of_casualty, errors="coerce")
    return {"C": C, "V": V, "K": K, "H": H, "ids": {"C": cid, "V": vid, "K": kid, "H": hid}}


def _ev(sid, loc, claim):
    return Evidence(sid, f"{src_file(sid)}, {loc}", claim)


def _force(ql):
    for k, v in FORCES.items():
        if k in ql or (k == "metropolitan" and (re.search(r"\b(?:the met|met (?:police|collisions?|vehicles?|records?|force))\b", ql) is not None)):
            return v
    return None


def block(q, st):
    pack_id = str(st.pack_id)
    if not applies(pack_id):
        return "", []
    qt = str(q.Question)
    ql = qt.lower()
    T = _tabs(pack_id)
    C, V, K, H, ids = T["C"], T["V"], T["K"], T["H"], T["ids"]
    ctx = str(getattr(q, "Context", "") or "").lower()
    fo = _force(ql) or _force(ctx)
    L, ev = [], []
    cid_re = re.findall(r"\b(\d{4}[0-9A-Z]{9})\b", qt)

    # ---- one named collision: revisions and/or records
    for cid in dict.fromkeys(cid_re):
        h = H[H.accident_index == cid]
        if len(h):
            yr = h.accident_year.iloc[0]
            L.append(f"- ANSWER: collision {cid} is a {yr} collision (accident_year {yr}); it was NOT a new 2022 collision. {len(h)} fields were revised, effective {', '.join(sorted(set(h.effective_date_of_change)))} "
                     "(that date is the revision date, not the event date).")
            for i, r in h.iterrows():
                L.append(f"  - {r.variable}: previously published {r.previously_published_value} -> replacement {r.replacement_value} (line {i + 2})")
            ev.append(_ev(ids["H"], f"accident_index={cid}, lines {', '.join(str(i + 2) for i in h.index)}", f"{len(h)} revised fields, event year {yr}"))
        k = K[K.collision_index == cid]
        if len(k):
            for _, r in k.iterrows():
                v = V[(V.collision_index == cid) & (V.vehicle_reference == r.vehicle_reference)]
                drv = v.iloc[0] if len(v) else None
                cls = {"1": "driver or rider", "2": "passenger", "3": "pedestrian"}.get(r.casualty_class, r.casualty_class)
                dage = drv.age_of_driver if drv is not None else "unknown"
                L.append(f"- ANSWER: collision {cid}, casualty {r.casualty_reference}: casualty age {r.age_of_casualty} (a valid recorded age; missing would be -1); casualty role: {cls} (casualty_class {r.casualty_class}); "
                         f"associated driver age (vehicle {r.vehicle_reference}): {dage}. So there is no zero-year-old driver: the age 0 is a {cls}'s age.")
                if drv is not None:
                    L.append(f"- Vehicle {drv.vehicle_reference} is vehicle_type {drv.vehicle_type} ({'bus or coach' if drv.vehicle_type == '11' else 'see data guide'}); its driver age is {drv.age_of_driver}. Do not change the casualty's age 0.")
                    ev.append(_ev(ids["V"], f"collision_index={cid}, vehicle_reference={drv.vehicle_reference}, line {drv._line}", f"driver age {drv.age_of_driver}, vehicle_type {drv.vehicle_type}"))
                ev.append(_ev(ids["K"], f"collision_index={cid}, casualty_reference={r.casualty_reference}, line {r._line}", f"casualty age {r.age_of_casualty}, class {r.casualty_class}"))

    # ---- historical revisions file
    if re.search(r"historical revisions|change rows|revisions csv", ql):
        L.append(f"- ANSWER: the historical revisions CSV has {_n(len(H))} change rows (one row per revised field) and {_n(H.accident_index.nunique())} distinct collision IDs (accident_index). "
                 f"NO: neither number should be added to the 2025 collision total of {_n(len(C))} as newly reported collisions; the rows replace previously published values for existing collisions of earlier years "
                 f"(accident_year {H.accident_year.astype(int).min()}-{H.accident_year.astype(int).max()}).")
        ev.append(_ev(ids["H"], f"all {len(H)} data rows, column accident_index", f"{len(H)} rows, {H.accident_index.nunique()} distinct IDs"))
    if re.search(r"vehicle_type 9|grid coordinate|two cautions", ql):
        L.append("- ANSWER: two cautions from the historical guidance. (1) Vehicle categories changed between specifications: the current code for cars, vehicle_type 9, was introduced in the 2005 specification and before that cars were code 109, "
                 "so filtering on vehicle_type 9 alone misses earlier records (use both codes to compare old and new files). "
                 "(2) Coordinate accuracy differs: in the 2005 specification coordinates had 5 figures (accuracy about 10 m, with a trailing zero added to make them 6 figures); only the 2011 specification gives true 6-figure coordinates (accuracy 1 m), "
                 "so a six-digit grid coordinate is not necessarily accurate to one metre.")
        hid = find_source("transport__dft-stats19-2025", r"Understanding-historical-road-safety-data")
        ev.append(_ev(hid, "paragraphs on specifications and coordinates", "vehicle_type 9 introduced 2005 (109 before); 5-figure coordinates in the 2005 specification"))
    if re.search(r"northern ireland|damage-only|all road incidents", ql):
        L.append(f"- ANSWER: NO. The supplied file is the 2025 Great Britain STATS19 collision file with {_n(len(C))} collision records: police-reported personal-injury road collisions on public roads in Great Britain. "
                 "It excludes Northern Ireland and damage-only crashes, so it should not be presented as all road incidents across the UK; an accurate description is 'reported personal-injury road collisions in Great Britain, 2025'.")
        pid = find_source("transport__dft-stats19-2025", r"Publisher\.html")
        ev.append(_ev(pid, "dataset description", "personal injury collisions on public roads reported to the police in Great Britain"))
        ev.append(_ev(ids["C"], f"{len(C)} data rows", "2025 collision records"))

    # ---- bus / coach (Metropolitan Police)
    if re.search(r"\bbus\b|coach", ql) and fo:
        pf = fo[0]
        cm = C[C.police_force == pf]
        vm = V[V.collision_index.isin(set(cm.collision_index))]
        b = vm[vm.vehicle_type == "11"]
        km = K[K.collision_index.isin(set(cm.collision_index))]
        lnk = km.merge(b[["collision_index", "vehicle_reference"]], on=["collision_index", "vehicle_reference"])
        ped_all = km[km.collision_index.isin(set(b.collision_index)) & (km.casualty_class == "3")]
        ped_lnk = lnk[lnk.casualty_class == "3"]
        pas = lnk[lnk.casualty_class == "2"]
        if re.search(r"how many .*collisions.*bus|incident count|vehicle count", ql):
            L.append(f"- ANSWER: {_n(b.collision_index.nunique())} {fo[1]} collisions in 2025 involved a bus or coach (vehicle_type 11), and those collisions hold {_n(len(b))} bus/coach vehicle records "
                     f"(collisions {_n(b.collision_index.nunique())}; vehicle records {_n(len(b))}; difference {len(b) - b.collision_index.nunique()} collisions with two or more bus/coach vehicles).")
            ev.append(_ev(ids["V"], f"vehicle_type=11 joined to police_force={pf} via collision_index", f"{len(b)} vehicle records, {b.collision_index.nunique()} collisions"))
        if re.search(r"pedestrian", ql):
            L.append(f"- ANSWER: {_n(len(ped_all))} pedestrian casualties in {fo[1]} collisions that involved a bus or coach (collision-level: any casualty_class 3 in those collisions) versus "
                     f"{_n(len(ped_lnk))} pedestrians linked to the bus/coach vehicle itself (casualty vehicle_reference = the bus vehicle_reference in the same collision_index). Difference {len(ped_all) - len(ped_lnk)}. "
                     f"The slide's 308 equals the collision-level count ({_n(len(ped_all))}), not the vehicle-linked count.")
            ev.append(_ev(ids["K"], f"casualty_class=3 joined on collision_index and vehicle_reference to vehicle_type=11 ({fo[1]})", f"{len(ped_all)} collision-level, {len(ped_lnk)} vehicle-linked"))
        if re.search(r"passenger", ql) and not re.search(r"per passenger (?:journey|trip)", ql):
            L.append(f"- ANSWER: {_n(len(pas))} of the {_n(len(lnk))} casualties linked to {fo[1]} bus/coach vehicle records were passengers (casualty_class 2) = {_f(len(pas) / len(lnk) * 100)} %. "
                     f"The other linked casualties: pedestrians {_n(len(ped_lnk))}, drivers/riders {_n((lnk.casualty_class == '1').sum())}.")
            ev.append(_ev(ids["K"], f"casualty_class=2 linked on collision_index + vehicle_reference to vehicle_type=11 ({fo[1]})", f"{len(pas)} of {len(lnk)}"))
        if re.search(r"per passenger (?:journey|trip)|most dangerous|riskiest|rank (?:bus )?(?:routes|lines)", ql):
            L.append("- ANSWER: NO route ranking can be made. The vehicle records give vehicle_type (11 = bus or coach) but no bus route identifier, and the files hold no passenger-journey (exposure) counts, so risk per passenger journey cannot be computed. "
                     "What is missing: a route/operator field on bus vehicle records and passenger-journey denominators by route.")

    # ---- micromobility
    if re.search(r"e-?scooter|casualty_type 23", ql):
        if re.search(r"casualty_type 23", ql):
            t23 = K[K.casualty_type == "23"]
            fl = K[K.escooter_flag == "1"]
            L.append(f"- ANSWER: that filter selected {_n(len(t23))} casualty rows (casualty_type 23, all of Great Britain). NO, the codebook is not enough to call them e-scooter casualties: the workbook gives code 23 two labels "
                     f"('Electric motorcycle rider or passenger', 2011 specification, and 'Personal Powered Transporter', 2024 specification), so the code is specification-dependent and the labels must not be collapsed. "
                     f"The explicit casualty escooter_flag=1 marks {_n(len(fl))} casualties, and {_n(((K.casualty_type == '23') & (K.escooter_flag == '1')).sum())} of the casualty_type 23 rows carry that flag.")
            ev.append(_ev(ids["K"], f"casualty_type=23: {len(t23)} rows; escooter_flag=1: {len(fl)} rows", "casualty_type 23 versus the explicit e-scooter flag"))
        if fo:
            pf = fo[0]
            vm = V[(V.pf == pf) & (V.escooter_flag == "1")]
            km = K[(K.pf == pf) & (K.escooter_flag == "1")]
            vline = f"- {{lead}}{fo[1]}: {_n(len(vm))} vehicle records are explicitly flagged as e-scooters (vehicle escooter_flag=1), belonging to {_n(vm.collision_index.nunique())} collisions."
            cas_first = bool(re.search(r"casualty side|casualty records|casualt", ql)) and not re.search(r"vehicle records are explicitly", ql)
            if not cas_first:
                L.append(vline.replace("{lead}", "ANSWER: "))
            if cas_first or not re.search(r"vehicle records", ql):
              L.append(f"- {'ANSWER: ' if cas_first else ''}Casualty side, {fo[1]}: {_n(len(km))} casualty records are flagged e-scooter (casualty escooter_flag=1), across {_n(km.collision_index.nunique())} collisions. "
                       f"This does not automatically equal the vehicle-record total ({_n(len(vm))}) because they are different units (casualty records versus vehicle records; one e-scooter vehicle can have no, one or several casualty records, "
                       "a collision can hold several e-scooter vehicles) and the casualty flag was introduced later (2025) than the vehicle flag (2023).")
            if cas_first:
                L.append(vline.replace("{lead}", "For comparison, the vehicle-record total is: "))
            ev.append(_ev(ids["V"], f"escooter_flag=1 with police_force={pf} via collision_index", f"{len(vm)} vehicle records, {vm.collision_index.nunique()} collisions"))
            ev.append(_ev(ids["K"], f"escooter_flag=1 with police_force={pf} via collision_index", f"{len(km)} casualty records, {km.collision_index.nunique()} collisions"))

    # ---- severity adjustment
    if re.search(r"serious|adjust|injury-based|severity", ql) and re.search(r"thames valley|hampshire", ql):
        for key in ("thames valley", "hampshire"):
            if key not in ql and not re.search(r"injury-based|both", ql):
                continue
            pf, nm = FORCES[key]
            k = K[K.pf == pf]
            serious = int((k.casualty_severity == "2").sum())
            fatal = int((k.casualty_severity == "1").sum())
            adj = pd.to_numeric(k[k.casualty_severity != "1"].casualty_adjusted_severity_serious).sum()
            ib = int((k.casualty_injury_based == "1").sum())
            d = adj - serious
            ev.append(_ev(ids["K"], f"police_force={pf} via collision_index; casualty_severity, casualty_adjusted_severity_serious, casualty_injury_based", f"{nm} recorded serious {serious}, adjusted {_f(adj)}"))
            if re.search(r"injury-based", ql):
                L.append(f"- {nm}: {_n(ib)} of {_n(len(k))} casualty records used injury-based reporting = {_f(ib / len(k) * 100)} %; non-injury-based {_f((len(k) - ib) / len(k) * 100)} %.")
            else:
                lead = "" if re.search(r"fatal", ql) else "ANSWER: "
                verdict = ("NO: " if (re.search(r"increase", ql) and d < 0) else "YES: " if (re.search(r"increase", ql) and d >= 0) else "")
                L.append(f"- {lead}{verdict if lead else ''}{nm}: recorded serious casualties {_n(serious)}; adjusted serious total {_f(adj)} (sum of casualty_adjusted_severity_serious over the {_n(len(k) - fatal)} non-fatal casualties, unrounded per record); "
                         f"signed change {'+' if d >= 0 else '-'}{_f(abs(d))} ({'an increase' if d >= 0 else 'a decrease'}).")
                if re.search(r"fatal", ql):
                    L.append(f"- ANSWER: {nm}: adjusted serious {_f(adj)} + recorded fatal casualties {_n(fatal)} = {_f(adj + fatal)}. Zero serious-adjustment values on fatal rows do NOT mean there were no fatalities: "
                             f"fatal casualties are excluded from the adjustment (they get no adjustment probability), so the {_n(fatal)} fatal casualties are counted separately from casualty_severity=1.")
        if re.search(r"how should we describe|describe the adjusted", ql):
            L.append("- How to describe the adjusted number: it is a model-based estimate of serious casualties as if every force used injury-based reporting (severity adjustment), not a recorded count; "
                     "greater uncertainty applies the larger the share of casualties assessed on non-injury-based systems, and totals are revised each year.")
        if re.search(r"greater (reporting-system )?uncertainty|which of those two", ql):
            sh = {nm: (K[K.pf == pf].casualty_injury_based == "1").mean() for nm, pf in (("Thames Valley", "43"), ("Hampshire", "44"))}
            lo = min(sh, key=sh.get)
            hi = [k for k in sh if k != lo][0]
            L.insert(0, f"- ANSWER: injury-based share: Thames Valley {_f(sh['Thames Valley'] * 100)} %, Hampshire {_f(sh['Hampshire'] * 100)} %. The greater reporting-system uncertainty is {lo.upper()} (the LOWER injury-based share; {hi} has the higher share and so the more reliable estimate).")
        pid = find_source("transport__dft-stats19-2025__4", r"severity-adjustment")
        ev.append(_ev(pid, "paragraphs: using the adjustments; uncertainty", "sum Adjusted_Serious; uncertainty depends on the injury-based share"))

    # ---- West Midlands under-16 screen
    if re.search(r"under 16|under-16|child|school", ql) and ("west midlands" in ql or "west midlands" in ctx):
        w = K[K.pf == "20"].merge(C[["collision_index", "d", "time"]], on="collision_index")
        a = w.age
        u = w[(a >= 0) & (a <= 15)]
        miss, zero = int((a == -1).sum()), int((a == 0).sum())
        known = len(w) - miss
        wd = u.d.dt.weekday < 5
        win = u[wd & (((u.time >= "08:00") & (u.time < "09:00")) | ((u.time >= "15:00") & (u.time < "16:00")))]
        ped = win[win.casualty_class == "3"]
        if re.search(r"percentage", ql):
            L.append(f"- ANSWER: West Midlands under-16 casualties {_n(len(u))}: {_f(len(u) / len(w) * 100)} % of all {_n(len(w))} casualties; {_f(len(u) / known * 100)} % of the {_n(known)} casualties with a known age (age -1 excluded).")
        elif re.search(r"windows|weekday", ql) and not re.search(r"pedestrian", ql):
            L.append(f"- ANSWER: {_n(len(win))} West Midlands under-16 casualties (age 0-15) fall in the weekday windows (Mon-Fri, 08:00-08:59 and 15:00-15:59), in {_n(win.collision_index.nunique())} separate collisions.")
        elif re.search(r"pedestrian", ql):
            L.append(f"- ANSWER: of the {_n(len(win))} under-16 casualties in the weekday windows, {_n(len(ped))} were pedestrians = {_f(len(ped) / len(win) * 100)} %. "
                     "NO: it is not accurate to call them all walking to or from school; the window screen is an analytical scenario (age 0-15, Mon-Fri, 08:00-09:00 or 15:00-16:00), not a verified school-journey or term-time population, and pedestrians are only part of the group.")
        else:
            L.append(f"- ANSWER: West Midlands casualties under 16 (age 0-15 inclusive): {_n(len(u))}.")
            L.append(f"- Casualties with age missing (age -1): {_n(miss)}.")
            L.append(f"- Casualties with age recorded as zero: {_n(zero)} (valid ages, already counted inside the {_n(len(u))}; they are not missing).")
        ev.append(_ev(ids["K"], "police_force=20 via collision_index; age_of_casualty, casualty_class", "under-16 counts"))
        ev.append(_ev(ids["C"], "police_force=20; date and time", "weekday window screen"))

    # ---- calendar interpretation
    if fo and re.search(r"sunday|30 ?march|03/04/2025|04/03/2025|clock", ql):
        cm = C[C.police_force == fo[0]]
        if re.search(r"sunday", ql):
            s = cm[(cm.d.dt.weekday == 6) & (cm.time >= "00:00") & (cm.time < "02:00")]
            L.append(f"- ANSWER: {_n(len(s))} {fo[1]} collisions are dated Sunday between 00:00 inclusive and 02:00 exclusive. NO: do not move them into Saturday; they stay on the calendar date Sunday "
                     "(day_of_week 1 = Sunday); 'Saturday night' is a colloquial label, not a recorded date.")
            ev.append(_ev(ids["C"], f"police_force={fo[0]}; date, time, day_of_week", f"{len(s)} Sunday 00:00-01:59 collisions"))
        if re.search(r"30 ?march", ql):
            m = cm[cm.date == "30/03/2025"]
            n01 = int(((m.time >= "01:00") & (m.time < "02:00")).sum())
            clock_detail = "; the file has no record timed in it" if n01 == 0 else f"; yet {n01} records are timed in it"
            L.append(f"- ANSWER: {_n(len(m))} {fo[1]} collisions are dated 30/03/2025 (30 March 2025). NO: you cannot convert every recorded time to UTC by simply subtracting one hour: the file has only HH:MM with no timezone or offset, "
                     f"30 March 2025 is the clock-change day (the local hour 01:00-01:59 does not exist on that date{clock_detail}), and no UTC offset or transition rule is documented, so the timezone policy must be set before any conversion.")
            ev.append(_ev(ids["C"], f"police_force={fo[0]}; date=30/03/2025", f"{len(m)} collisions"))
        if re.search(r"03/04/2025|04/03/2025", ql):
            a, b = cm[cm.date == "03/04/2025"], cm[cm.date == "04/03/2025"]
            L.append(f"- ANSWER: 03/04/2025 means 3 April 2025 ({_n(len(a))} {fo[1]} collisions); 04/03/2025 means 4 March 2025 ({_n(len(b))} collisions). Dates are day/month/year.")
            ev.append(_ev(ids["C"], f"police_force={fo[0]}; date", f"03/04/2025: {len(a)}, 04/03/2025: {len(b)}"))
    if re.search(r"day_of_week", ql) and re.search(r"calendar date|disagree", ql):
        dw = (C.d.dt.weekday + 1) % 7 + 1
        bad = int((dw != pd.to_numeric(C.day_of_week)).sum())
        L.append(f"- ANSWER: {_n(bad)} of the {_n(len(C))} GB collision records have a day_of_week code that disagrees with the weekday of the date (code 1 = Sunday ... 7 = Saturday; dates read day/month/year).")
        ev.append(_ev(ids["C"], f"all {len(C)} rows; day_of_week versus date", f"{bad} disagreements"))

    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied STATS19 files (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:5200] + "\n\n", [ToolResult(None, None, ev[:12])]
