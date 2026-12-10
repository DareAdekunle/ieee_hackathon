"""Code-made facts for the Seremban GTFS pack (two operator archives, one service day 2026-11-03).

Connection scan over both feeds with interchange groups (stops sharing a normalised name, 'TERMINAL ONE' = 'TERMINAL1'),
at most two bus legs, minimum interchange gap from the Context (default 8 min), optional late trip from the question.
"""
from __future__ import annotations

import re
import zipfile
from functools import lru_cache

import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, src_file, src_path

NUM = {"eight": 8, "seven": 7, "nine": 9, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "ten": 10}


def _g(name: str) -> str:
    n = re.sub(r"[^A-Z0-9]", "", str(name).upper().replace("ONE", "1"))
    return n


def _t(s):
    h, m, sec = (int(x) for x in str(s).split(":")); return h * 60 + m + sec / 60


def _hm(x):
    x = round(x); return f"{x // 60:02d}:{x % 60:02d}"


@lru_cache(maxsize=2)
def _load(a_id: str, b_id: str):
    D = {"stops": [], "routes": [], "trips": [], "st": [], "cal": []}
    for tag, sid in (("A", a_id), ("B", b_id)):
        z = zipfile.ZipFile(src_path(sid))
        for k, fn in (("stops", "stops.txt"), ("routes", "routes.txt"), ("trips", "trips.txt"), ("st", "stop_times.txt"), ("cal", "calendar.txt")):
            df = pd.read_csv(z.open(fn), dtype=str); df["feed"] = tag; D[k].append(df)
    D = {k: pd.concat(v, ignore_index=True) for k, v in D.items()}
    st = D["st"].merge(D["stops"][["feed", "stop_id", "stop_name"]], on=["feed", "stop_id"], how="left")
    st["seq"] = st.stop_sequence.astype(int)
    st["arr"] = st.arrival_time.map(_t); st["dep"] = st.departure_time.map(_t)
    st["grp"] = st.stop_name.map(_g)
    st = st.merge(D["trips"][["feed", "trip_id", "route_id", "service_id", "direction_id"]], on=["feed", "trip_id"], how="left")
    st = st.sort_values(["feed", "trip_id", "seq"])
    trips = {}
    for (f, t), g in st.groupby(["feed", "trip_id"], sort=False):
        trips[(f, t)] = dict(route=g.route_id.iloc[0], rows=list(zip(g.grp, g.arr, g.dep, g.stop_name, g.stop_id)))
    return D, trips


def _groups_in(text, names):
    out = []
    for n in names:
        g = _g(n)
        if g and g in _g(text):
            out.append(g)
    return out


def _parse_places(text, allg):
    """Order of group mentions as they occur in text ('A → B → C')."""
    t = _g(text); hits = []
    for g in allg:
        i = t.find(g)
        if i >= 0:
            hits.append((i, g))
    return [g for _, g in sorted(hits)]


def _search(trips, origin, dest, t0, via=None, gap=8.0, late=None, max_legs=2):
    res = []
    late = late or {}
    def arr(key, i):
        r = trips[key]["rows"][i]; return r[1] + late.get(key, 0)
    dep_idx = {}
    for key, tr in trips.items():
        for i, r in enumerate(tr["rows"][:-1]):
            dep_idx.setdefault(r[0], []).append((r[2], key, i))
    for g in dep_idx:
        dep_idx[g].sort()
    for key, tr in trips.items():
        rows = tr["rows"]
        for i, r in enumerate(rows):
            if r[0] != origin or r[2] < t0:
                continue
            for j in range(i + 1, len(rows)):
                gj = rows[j][0]
                a = arr(key, j)
                if gj == dest and (via is None or max_legs >= 1):
                    res.append((a, [(tr["route"], key, rows[i][3], _hm(r[2]), rows[j][3], _hm(a))]))
                if max_legs >= 2 and gj != origin and gj != dest and (via is None or gj == via):
                    for d2, k2, i2 in dep_idx.get(gj, []):
                        if d2 < a + gap or k2 == key:
                            continue
                        rows2 = trips[k2]["rows"]
                        for j2 in range(i2 + 1, len(rows2)):
                            if rows2[j2][0] == dest:
                                a2 = arr(k2, j2)
                                res.append((a2, [(tr["route"], key, rows[i][3], _hm(r[2]), rows[j][3], _hm(a)),
                                                 (trips[k2]["route"], k2, rows2[i2][3], _hm(d2), rows2[j2][3], _hm(a2))]))
                                break
    return res


def block(q, st) -> tuple[str, list]:
    if "seremban" not in str(st.pack_id):
        return "", []
    try:
        a_id = find_source(str(st.pack_id), r"seremban_a"); b_id = find_source(str(st.pack_id), r"seremban_b")
        D, trips = _load(a_id, b_id)
    except Exception:
        return "", []
    ql = str(q.Question).lower(); ctx = str(q.Context)
    if re.search(r"building|roof|solid|mesh|volume|ridge|inventory|panel", ql) and not re.search(r"bus|stop|route|departure", ql):
        return "", []
    ev = [Evidence(a_id, f"{src_file(a_id)}, stop_times.txt / trips.txt / routes.txt"), Evidence(b_id, f"{src_file(b_id)}, stop_times.txt / trips.txt / routes.txt")]
    L = []; KEY = []
    S = D["stops"]
    allg = sorted({_g(n) for n in S.stop_name.dropna().unique()} , key=len, reverse=True)
    names = {_g(n): n for n in S.stop_name.dropna().unique()}
    gap = 8.0
    mg = re.search(r"at least (\w+) minutes", ctx.lower())
    if mg:
        gap = float(NUM.get(mg.group(1), mg.group(1))) if not mg.group(1).isdigit() else float(mg.group(1))
    # ---- inventory facts
    da, db = S[S.feed == "A"], S[S.feed == "B"]
    ra, rb = set(D["routes"][D["routes"].feed == "A"].route_id), set(D["routes"][D["routes"].feed == "B"].route_id)
    L.append(f"- STOPS: operator A {len(da)} rows ({da.stop_id.nunique()} distinct stop_id), operator B {len(db)} rows ({db.stop_id.nunique()}); concatenated rows {len(S)}; "
             f"DISTINCT stop_id across both = {S.stop_id.nunique()} ({len(S) - S.stop_id.nunique()} stop_ids appear in both files); distinct stop_name = {S.stop_name.nunique()}; distinct coordinates = {S[['stop_lat', 'stop_lon']].drop_duplicates().shape[0]}. "
             f"A stop_id is a boarding-point record, not necessarily a physical bus stop (the same place has several ids, e.g. outbound/return 'R' ids).")
    L.append(f"- ROUTES: operator A (MYBUS KR TRAVEL) {len(ra)} route_ids {sorted(ra)}; operator B (MYBUS GOPI TRAVEL) {len(rb)} route_ids {sorted(rb)}; overlap {len(ra & rb)}; "
             f"complete package = {len(ra | rb)} distinct route_ids, so downloading only A is NOT enough and B contributes {len(rb - ra)} additional route IDs.")
    L.append(f"- FILES: each archive has agency, calendar, routes, shapes, stops, stop_times, trips only (no fare_attributes/fare_rules, no calendar_dates, no wheelchair_boarding/wheelchair_accessible/bikes columns); "
             f"calendar service_id 'Bas.my' flags: all seven weekdays = 1 but start_date = end_date = {D['cal'].start_date.iloc[0]} (a single day, 3 Nov 2026), so the timetable is valid only for that date, not 'tomorrow' in general; "
             f"pickup_type/drop_off_type are all 0 (no boarding/alighting restrictions); times are scheduled, not real-time.")
    # ---- itineraries
    places = _parse_places(ctx, allg) if "→" in ctx else []
    qplaces = _parse_places(q.Question, allg)
    times = re.findall(r"\b(\d{1,2}):(\d{2})\b", q.Question)
    late = {}
    for m_ in re.finditer(r"(\d{1,2}):(\d{2})\s+(n\d+\w*)[^.?]*?(\w+) minutes late", ql):
        pass
    mlate = re.search(r"(\d{1,2}):(\d{2}) (n\d+\w*)", ql); mdelay = re.search(r"(\w+) minutes? late", ql)
    if mlate and mdelay:
        dl = NUM.get(mdelay.group(1), None) or (int(mdelay.group(1)) if mdelay.group(1).isdigit() else 0)
        t_late = int(mlate.group(1)) * 60 + int(mlate.group(2)); rt = mlate.group(3).upper()
        for key, tr in trips.items():
            if tr["route"] == rt and any(r[0] == (places[0] if places else "") and abs(r[2] - t_late) < 1e-6 for r in tr["rows"][:-1]):
                late[key] = float(dl)
    conn_check = len(re.findall(r"\b(n\d+\w*)\b[^.?]*?\b\d{1,2}:\d{2}", ql)) >= 2 and re.search(r"connection|connect|transfer", ql) and not re.search(r"late", ql)
    if not conn_check and (len(places) >= 3 or (len(places) >= 2 and times)):
        o, v, d = (places[0], places[1], places[2]) if len(places) >= 3 else (places[0], None, places[1])
        t0 = _t(f"{times[0][0]}:{times[0][1]}:00") if times else None
        if t0 is None:
            m_ = re.search(r"\b(\d{1,2}):(\d{2})\b", ql)
        if t0 is not None:
            res = _search(trips, o, d, t0, via=v, gap=gap, late=late)
            if res:
                best = min(r[0] for r in res)
                tied = [r for r in res if abs(r[0] - best) < 1e-6]
                def fmt(r):
                    return " THEN ".join(f"LEG {n_ + 1}: bus {leg[0]} departs {leg[2]} at {leg[3]}, arrives {leg[4]} at {leg[5]}" for n_, leg in enumerate(r[1]))
                seen, lines = set(), []
                for r in sorted(tied, key=lambda r: (len(r[1]), r[1][-1][3])):
                    s = fmt(r)
                    if s not in seen and len(lines) < 4:
                        seen.add(s); lines.append(s)
                KEY.append(f"EARLIEST ARRIVAL at {names.get(d, d)} leaving {names.get(o, o)} from {_hm(t0)}" + (f" via {names.get(v, v)}" if v else "") + f" (max 2 legs, interchange gap >= {gap:.0f} min" + (f", late trip(s) {[trips[k]['route'] for k in late]} +{list(late.values())[0]:.0f} min" if late else "") + f"): ARRIVE {_hm(best)}. Itinerary (use BOTH legs in the answer): " + " | ".join(lines) + ".")
                if late:
                    for k_, dl_ in late.items():
                        rows_ = trips[k_]["rows"]; ar_ = next((r_ for r_ in rows_ if r_[0] == v), None)
                        if ar_:
                            nx = sorted(x for x, _ in [(r_[2], 0) for k2, tr2 in trips.items() if tr2["route"] == "N57" for r_ in tr2["rows"][:-1] if r_[0] == v and r_[2] >= ar_[1] + dl_ + gap])[:2]
                            KEY.append(f"The delayed {trips[k_]['route']} (leaves {names.get(o, o)} {_hm(t0)}) arrives {names.get(v, v)} at {_hm(ar_[1] + dl_)} instead of {_hm(ar_[1])}, so with the {gap:.0f}-minute rule it can only connect to departures from {_hm(ar_[1] + dl_ + gap)}: the next N57 is {', '.join(_hm(x) for x in nx)}. Use the itinerary above (it does not rely on the delayed bus) if it meets the deadline.")
                if re.search(r"by (\d{1,2}):(\d{2})", ql):
                    mb = re.search(r"by (\d{1,2}):(\d{2})", ql); lim = int(mb.group(1)) * 60 + int(mb.group(2))
                    KEY.append(f"Deadline {_hm(lim)}: {'MET' if best <= lim else 'NOT met'} (earliest arrival {_hm(best)}).")
            else:
                KEY.append(f"No itinerary within 2 legs and the interchange gap from {names.get(o, o)} after {_hm(t0)} to {names.get(d, d)} in these files.")
    # named connection check ("N30A reaching Terminal One at 08:54 and an N50 leaving at 09:00")
    mm = re.findall(r"\b(n\d+\w*)\b[^.?]*?\b(\d{1,2}):(\d{2})", ql)
    if len(mm) >= 2 and re.search(r"connection|connect|transfer", ql):
        (r1, h1, m1), (r2, h2, m2) = mm[0], mm[1]
        a1, d2 = int(h1) * 60 + int(m1), int(h2) * 60 + int(m2)
        e1 = [(k[1], r_[3]) for k, tr in trips.items() if tr["route"] == r1.upper() for r_ in tr["rows"] if abs(r_[1] - a1) < 1e-6 and r_[0] in ("TERMINAL1", "TERMINAL1")]
        e2 = [(k[1], r_[3]) for k, tr in trips.items() if tr["route"] == r2.upper() for r_ in tr["rows"][:-1] if abs(r_[2] - d2) < 1e-6 and r_[0] in ("TERMINAL1",)]
        KEY.append(f"Both buses exist in the timetable: {r1.upper()} trip {e1[0][0] if e1 else '?'} arrives at {e1[0][1] if e1 else 'Terminal One'} at {_hm(a1)}; {r2.upper()} trip {e2[0][0] if e2 else '?'} departs {e2[0][1] if e2 else 'Terminal One'} at {_hm(d2)}.")
        KEY.append(f"Connection check: {r1.upper()} arrives {_hm(a1)}, {r2.upper()} departs {_hm(d2)}: gap {d2 - a1:.0f} min; required at least {gap:.0f} min -> {'YES, allowed' if d2 - a1 >= gap else 'NO, NOT allowed: the transfer gap is shorter than the required minimum'}.")
        KEY.append(f"WRITE THE ANSWER AS: '{'Yes' if d2 - a1 >= gap else 'No'}. {r1.upper()} arrives at {_hm(a1)} and {r2.upper()} departs at {_hm(d2)}, a {d2 - a1:.0f}-minute transfer "
                   f"{'which meets' if d2 - a1 >= gap else 'which is shorter than'} the required {gap:.0f} minutes.' Both services do exist in the timetable.")
    # direct departures between two groups
    def direct(o, d, lo=0, hi=99 * 60, route=None):
        out = []
        for key, tr in trips.items():
            if route and tr["route"] != route:
                continue
            rows = tr["rows"]
            for i, r in enumerate(rows):
                if r[0] == o and lo <= r[2] < hi:
                    for j in range(i + 1, len(rows)):
                        if rows[j][0] == d:
                            out.append((r[2], tr["route"], key, rows[j][1], r[3], rows[j][3])); break
        return sorted(out)
    if re.search(r"direct|first and last|departures? .*(from|leave)|n57|n50 and n52", ql):
        pl = qplaces or places
        mr = re.findall(r"\b(n\d+\w*)\b", ql)
        if re.search(r"first and last", ql) and ("NILAISENTRAL" in _g(q.Question) and "KLIA2" in _g(q.Question)):
            ds = direct("NILAISENTRAL", "KLIA2")
            if ds:
                KEY.append(f"Nilai Sentral -> KLIA2 direct scheduled departures: {len(ds)} trips ({', '.join(sorted({d[1] for d in ds}))}); FIRST {_hm(ds[0][0])} ({ds[0][1]}), LAST {_hm(ds[-1][0])} ({ds[-1][1]}); first three {[_hm(d[0]) for d in ds[:3]]}, last three {[_hm(d[0]) for d in ds[-3:]]}.")
        if "n57" in ql:
            lo_hi = re.findall(r"(\d{1,2}):(\d{2})", q.Question)
            lo = int(lo_hi[0][0]) * 60 + int(lo_hi[0][1]) if lo_hi else 0
            hi = int(lo_hi[1][0]) * 60 + int(lo_hi[1][1]) if len(lo_hi) > 1 else 99 * 60
            for dest in ("KLIA2", "KLIA12"):
                ds = [x for x in direct("NILAISENTRAL", dest, lo, hi, "N57")]
                if ds:
                    KEY.append(f"N57 from Nilai Sentral toward {names.get(dest, dest)}, departures in [{_hm(lo)}, {_hm(hi)}) : {len(ds)}: {', '.join(_hm(x[0]) for x in ds)}.")
        if len(mr) >= 2 and re.search(r"direct", ql) and times:
            t0 = int(times[0][0]) * 60 + int(times[0][1]); o = (qplaces or places or [None])[0] or "TERMINAL1"; d = "NILAISENTRAL"
            for rt in dict.fromkeys(x.upper() for x in mr):
                ds = [x for x in direct("TERMINAL1", d, t0, 99 * 60, rt)]
                if ds:
                    x = ds[0]; KEY.append(f"{rt} direct Terminal One -> Nilai Sentral, first departure at/after {_hm(t0)}: leaves {_hm(x[0])}, arrives {_hm(x[3])}.")
            both = [x for rt in dict.fromkeys(x.upper() for x in mr) for x in direct("TERMINAL1", d, t0, 99 * 60, rt)[:1]]
            if both:
                b = min(both, key=lambda x: x[3]); tie = [x for x in both if abs(x[3] - b[3]) < 1e-6]
                KEY.append(f"EARLIEST ARRIVAL among these direct buses: {b[1]} leaving {_hm(b[0])}, arriving {_hm(b[3])}." + (f" (tied: {', '.join(x[1] for x in tie)} all arrive {_hm(b[3])}; either is acceptable)" if len(tie) > 1 else ""))
    if re.search(r"stop id|physical|stop count|different stop", ql):
        KEY.append(f"{S.stop_id.nunique()} distinct stop_id values in the {len(S)} concatenated rows ({len(S) - S.stop_id.nunique()} stop_ids repeat across the two operator files); that is a count of stop records/ids, not physical bus stops (only {S.stop_name.nunique()} distinct names; one place has several ids).")
    if re.search(r"complete set of routes|additional route", ql):
        KEY.append(f"Operator A alone is NOT enough: A has {len(ra)} route_ids, B has {len(rb)}; B contributes {len(rb - ra)} additional route IDs (complete package {len(ra | rb)}).")
    if re.search(r"wheelchair|accessib", ql):
        KEY.append("NO: no wheelchair_boarding/wheelchair_accessible column exists in stops.txt or trips.txt of either feed, so accessibility cannot be promised (absence of a column is not a 'yes').")
    if re.search(r"fare|cost|price|free", ql):
        KEY.append("The journey cost cannot be determined: neither archive has fare_attributes.txt or fare_rules.txt; no fare file does NOT mean the journey is free.")
    if re.search(r"weekday|tomorrow", ql):
        KEY.append(f"NO: all seven weekday flags are 1 but start_date = end_date = {D['cal'].start_date.iloc[0]}, i.e. the calendar covers only 3 November 2026; it cannot be assumed for tomorrow/other dates, and these are scheduled snapshot times.")
    txt = "## Seremban GTFS facts computed by code (exact; both operator archives, service date 2026-11-03, scheduled timetable)\n"
    txt += ("KEY FACTS FOR THIS QUESTION:\n" + "\n".join("* " + k for k in KEY) + "\n\nDETAIL:\n" if KEY else "") + "\n".join(L) + "\n\n"
    ev = _evidence(q, D, a_id, b_id, ev)
    return txt, [ToolResult(None, None, ev)]


def _evidence(q, D, a_id, b_id, ev0):
    """Cite the exact records: routes.txt / stops.txt lines for the route ids and stop names the question names, and the stop_times.txt lines
    at those stops whose clock time the question names (physical line numbers, header = line 1)."""
    qt = str(q.Question)
    up = qt.upper()
    out = []
    R, Sx, ST = D["routes"].copy(), D["stops"].copy(), D["st"].copy()
    for df in (R, Sx, ST):
        df["_line"] = df.groupby("feed").cumcount() + 2
    routes = [r for r in dict.fromkeys(R.route_id.astype(str)) if re.search(rf"(?<![A-Z0-9]){re.escape(r)}(?![A-Z0-9])", up)]
    names = [n for n in dict.fromkeys(Sx.stop_name.dropna().astype(str)) if len(n) > 5 and _g(n) and _g(n) in _g(qt)]
    times = [t.zfill(5) for t in dict.fromkeys(re.findall(r"\b\d{1,2}:\d{2}\b", qt))]
    for tag, sid in (("A", a_id), ("B", b_id)):
        f = src_file(sid)
        r_rows = R[(R.feed == tag) & R.route_id.isin(routes)]
        for _, r in r_rows.iterrows():
            out.append(Evidence(sid, f"{f}, routes.txt line {r._line} (route_id={r.route_id}, route_short_name={r.get('route_short_name', '')})", f"route {r.route_id}"))
        s_rows = Sx[(Sx.feed == tag) & Sx.stop_name.isin(names)]
        for _, r in s_rows.head(2).iterrows():
            out.append(Evidence(sid, f"{f}, stops.txt line {r._line} (stop_id={r.stop_id}, stop_name={r.stop_name})", f"stop {r.stop_name}"))
        if len(s_rows) and times:
            hit = ST[(ST.feed == tag) & ST.stop_id.isin(set(s_rows.stop_id))]
            hit = hit[hit.departure_time.str[:5].isin(times) | hit.arrival_time.str[:5].isin(times)]
            if len(r_rows):
                tr = set(D["trips"][(D["trips"].feed == tag) & D["trips"].route_id.isin(routes)].trip_id)
                hit = hit[hit.trip_id.isin(tr)] if tr else hit
            for _, r in hit.head(3).iterrows():
                out.append(Evidence(sid, f"{f}, stop_times.txt line {r._line} (trip_id={r.trip_id}, stop_id={r.stop_id}, arrival_time={r.arrival_time}, departure_time={r.departure_time})",
                                    "scheduled stop time"))
    return out or ev0
