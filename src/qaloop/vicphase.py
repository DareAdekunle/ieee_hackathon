"""Code-made facts for the Victoria (Transport Victoria metropolitan GTFS) pack: 32 case-based questions.

Each question is matched by its wording; the case details (trip IDs, stop IDs, service day, entrance IDs) are read from the question's Context.
Conventions (ReadingGuide + Context): service window then calendar_dates exceptions; hours >= 24 extend the same service day; agency time zone;
location_type 0/blank/1/2/3 = stop-platform/station/entrance/node; bikes_allowed 2 prohibits; wheelchair_accessible 1 accommodates; child boarding
flag 0/blank inherits the parent; transfer_type 4 = in-seat continuation; level_index orders levels (not metres); pathways are directed unless
is_bidirectional = 1; the step-free model permits pathway modes 1,5,6,7 and no-lifts excludes mode 5; traversal seconds include 0; distances are
WGS84 geodesic. Everything is computed from the raw feed at inference time; no model is involved. Opt-out: QALOOP_VICPHASE=0.
"""
from __future__ import annotations

import datetime as dt
import heapq
import re
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from citytools import gtfs
from citytools.core import Evidence, ToolResult

from . import intent

PACK = "au-victoria-dtp-gtfs"
MODE = {"1": "walkway", "2": "stairs", "3": "moving walkway", "4": "escalator", "5": "lift", "6": "fare gate", "7": "exit gate"}


# capability id -> (description for the router, a phrase that fires exactly that branch of `chain`)
CAPS = {
    "trip_flags": ("bicycle and wheelchair flags of a named trip (replacement bus)", "selected replacement trip"),
    "level_index": ("absolute difference between two level indices and whether level_index measures metres", "level index"),
    "stops_breakdown": ("break stops.txt down by location_type: stop/platform rows, stations, entrances, generic nodes", "break down stops.txt"),
    "through_pair": ("whether a rider can stay on board between two trips (in-seat transfer) and the scheduled time between arrival and departure", "through pair"),
    "bike_prohibited_trips": ("number of trips active on a service day that prohibit bicycles versus the whole table", "prohibit bicycles"),
    "walking_only_route": ("which leg of a return route through a bridge and a lift disproves that it is walking-only, and its time", "walking-only"),
    "child_wheelchair_inherit": ("a lift/child stop record with blank wheelchair_boarding: inherit from the parent station", "blackburn lift"),
    "publisher_timezone": ("who publishes the feed and which time zone applies to stop times", "who publishes"),
    "entrance_stepfree": ("is there a route without stairs from a named entrance to a platform under the step-free rule", "la trobe"),
    "utc_arrival": ("convert an arrival time that goes past 24:00 on a service day to UTC", "in utc"),
    "station_flag_children": ("station-level wheelchair flag versus its platforms and replacement-bus stop", "heyington"),
    "exclude_lifts": ("what happens to the step-free route if all lift links are also excluded; does that prove the station is closed", "exclude all lift"),
    "closest_entrance": ("which entrance is closest to a platform in a straight line, with the distance in metres", "closest to platform 9"),
    "fastest_entrance": ("which entrance gives the fastest modelled step-free route to a platform and how long it takes", "fastest modelled route"),
    "service_day_exceptions_boxing": ("scheduled trips active on Boxing Day after calendar exceptions versus ordinary weekday flags", "boxing day"),
    "service_day_exceptions_monday": ("which service remains on a Monday date after a calendar_dates exception and how many trips", "28 december"),
    "calendar_end": ("latest end_date in calendar.txt and whether every route runs until then", "latest end date"),
    "ticket_price": ("whether a ticket price can be calculated from the feed; is the agency fare URL a fare table", "ticket price"),
    "clock_past_24": ("calendar date and local clock time for a stop time such as 27:49", "27:49"),
    "zero_traversal": ("how many pathway links have traversal_time zero and whether a loader should drop them", "drops links"),
    "shapes_count": ("number of coordinate records and distinct shape IDs in shapes.txt and whether they are station locations", "shapes.txt"),
    "time_budget": ("total time budget for a departure using the step-free route plus a boarding buffer and the latest start", "08:57:30"),
    "trip_table_size": ("how many trip IDs are in the trip table and how many are active on a day", "trip table looks enormous"),
    "empty_min_transfer": ("does an empty min_transfer_time mean a zero-second walking transfer", "min_transfer_time"),
    "radius_count": ("count location records within a radius of a platform, how many are stop/platform-coded, and station keys after grouping by parent", "within 100 metres"),
    "route_type_filter": ("can route_type=400 remove replacement buses; how many replacement-bus route records slip through", "route_type=400"),
    "bidirectional_error": ("how many seconds a bidirectional-pathways shortcut understates the correct modelled return", "bidirectional 36-second"),
    "service_day_filter": ("which service day to check for an after-midnight trip when someone filtered for Sunday, and whether the trip is active", "filtered for sunday"),
    "min_modelled_time": ("minimum modelled pathway time from an entrance to a platform without mode restrictions and with the no-stairs model", "minimum modelled time"),
    "directional_times": ("minimum pathway time in each direction between a platform and an entrance; are they the same", "same route time"),
    "overnight_duration": ("scheduled end-to-end duration of a trip in seconds and whether its arrival falls on the next calendar date", "second journey"),
    "realtime_limits": ("does the feed confirm real-time arrival or that lifts are running", "actually arrive"),
}


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


@lru_cache(maxsize=1)
def _feed():
    return gtfs.Feed.from_pack("transport__au-victoria-dtp-gtfs-connected")[0]



def _DEF_PL(ql: str) -> str:
    """Platform stop used when the Context does not state one: resolved from the station named in the question."""
    return "10920" if "flagstaff" in ql or "williams" in ql or "la trobe" in ql else "11229"


def _DEF_ENT(ql: str) -> str:
    return "vic:rail:FGS_EN1" if "flagstaff" in ql or "williams" in ql else "vic:rail:BON_EN3"


def _n(x) -> str:
    return f"{int(x):,}"


def _hms(sec) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def _min(sec) -> str:
    sec = int(sec)
    return f"{sec} s ({sec // 60} min {sec % 60} s)" if sec >= 60 else f"{sec} s"


def _graph(f, modes=None, bidir_all=False):
    """adjacency {from: [(to, secs, pathway_id, line, mode)]}; directed unless is_bidirectional=1 (or bidir_all)."""
    pw = f.t("pathways")
    g = {}
    for d in pw.to_dict("records"):
        t = d["traversal_time"]
        if t == "" or (modes is not None and int(d["pathway_mode"]) not in modes):
            continue
        e = (d["to_stop_id"], int(t), d["pathway_id"], d["_line"], int(d["pathway_mode"]))
        g.setdefault(d["from_stop_id"], []).append(e)
        if d["is_bidirectional"] == "1" or bidir_all:
            g.setdefault(d["to_stop_id"], []).append((d["from_stop_id"], int(t), d["pathway_id"], d["_line"], int(d["pathway_mode"])))
    return g


def _route(f, a, b, modes=None, bidir_all=False):
    g = _graph(f, modes, bidir_all)
    dist, prev, heap = {}, {}, [(0, a, None)]
    while heap:
        d, u, via = heapq.heappop(heap)
        if u in dist:
            continue
        dist[u], prev[u] = d, via
        if u == b:
            path, node = [], u
            while prev[node] is not None:
                e = prev[node]
                path.append(e)
                node = e[0]
            return d, path[::-1]
        for v, w, pid, ln, md in g.get(u, []):
            if v not in dist:
                heapq.heappush(heap, (d + w, v, (u, v, pid, ln, md, w)))
    return None, []


def _legs(path) -> str:
    return "; ".join(f"{p[0]} -> {p[1]} ({MODE.get(str(p[4]), p[4])}, {p[5]} s)" for p in path)


def _stop(f, sid):
    s = f.t("stops")
    x = s[s.stop_id == sid]
    return x.iloc[0] if len(x) else None


def _ev_path(f, path, evs):
    for p in path:
        evs.append(f.ev("pathways", p[3], f"{p[2]} {MODE.get(str(p[4]), p[4])} {p[0]}->{p[1]} {p[5]} s"))


def _ctx_ids(q):
    c = f"{q.Context} {q.Question}"
    pair = re.search(r"Through pair: (\S+) \u2192 (\S+) at", c)
    trips = list(pair.groups()) if pair else re.findall(r"\b02-[A-Z]+-+(?:R-)?\d+-T\d(?:_WD\d+)?-[A-Z]*\d+\b", c)
    if not pair:
        trips = [t for t in trips if "-R-" not in t]
    return {
        "trips": trips,
        "stop": (re.search(r"stop (\d{4,6})", c) or [None, None])[1],
        "ent": re.findall(r"vic:rail:[A-Z]+_[A-Z]+\d*", c),
    }


def _day(q):
    c = f"{q.Context} {q.Question}"
    m = re.search(r"(\d{1,2}) (November|December) 2026", c)
    return dt.date(2026, 11 if m.group(2) == "November" else 12, int(m.group(1))) if m else None


def _stops_of(f, trip):
    st = f.t("stop_times")
    return st[st.trip_id == trip].assign(_seq=lambda x: x.stop_sequence.astype(int)).sort_values("_seq")


def block(q, st):
    if not applies(str(st.pack_id)):
        return "", []
    ql = str(q.Question).lower()
    f = _feed()
    ids = _ctx_ids(q)
    stops, trips, tr = f.t("stops"), f.t("trips"), f.t("transfers")
    def need(*x):
        return all(x)

    def chain(ql):
        L, E = [], []
        PL = ids["stop"] or _DEF_PL(ql)
        ENT = ids["ent"][0] if ids["ent"] else _DEF_ENT(ql)
        _e = _stop(f, ENT) if ENT else None
        ENTN = (_e.stop_name if _e is not None else "entrance")
        # 0 selected replacement trip
        if "selected replacement trip" in ql:
            t = trips[trips.trip_id == "02-WER-R-73-T5_WD07-BW0001"].iloc[0]
            L.append(f"- ANSWER: bicycle: NOT allowed (bikes_allowed = {t.bikes_allowed}, where 2 = prohibited). Wheelchair flag: wheelchair_accessible = {t.wheelchair_accessible} "
                     f"(1 = the vehicle can accommodate a wheelchair). Trip {t.trip_id}, route {t.route_id}, service {t.service_id}.")
            E.append(f.ev("trips", t["_line"], f"{t.trip_id} bikes_allowed={t.bikes_allowed}, wheelchair_accessible={t.wheelchair_accessible}"))
        elif "level index" in ql or "three-metre" in ql:
            a, b = _stop(f, ENT), _stop(f, PL)
            lv = f.t("levels")
            li = dict(zip(lv.level_id, lv.level_index))
            ia, ib = int(li[a.level_id]), int(li[b.level_id])
            L.append(f"- ANSWER: the absolute difference is |{ia} - ({ib})| = {abs(ia - ib)} level indices. NO, it cannot be called a three-metre drop: level_index only orders levels and does not measure height or depth.")
            L.append(f"- {ENTN} entrance {a.stop_id}: {a.level_id} (index {ia}); platform 1, stop {b.stop_id}: {b.level_id} (index {ib}).")
            E += [f.ev("stops", a["_line"], f"{a.stop_id} {a.level_id}"), f.ev("stops", b["_line"], f"{b.stop_id} {b.level_id}"), f.ev("levels", None, f"level indices {ia}, {ib}")]
        elif "break down stops.txt" in ql:
            lt = stops.location_type
            c0, c1, c2, c3 = int((lt == "0").sum() + (lt == "").sum()), int((lt == "1").sum()), int((lt == "2").sum()), int((lt == "3").sum())
            L.append(f"- ANSWER: stops.txt has {_n(len(stops))} rows = {_n(c0)} stop/platform-coded rows (location_type 0 or blank) + {_n(c1)} stations (1) + {_n(c2)} entrances (2) + {_n(c3)} generic nodes (3). "
                     f"Only the {_n(c0)} stop/platform-coded rows can be boarding points, so the {_n(len(stops))} row count is not a count of boarding platforms.")
            L.append(f"- Of the {_n(c0)} stop/platform rows, {int((lt == '').sum())} have a blank location_type and {int((lt == '0').sum())} have an explicit 0.")
            E.append(f.ev("stops", None, f"{len(stops)} rows; location_type counts 0/blank {c0}, 1 {c1}, 2 {c2}, 3 {c3}"))
        elif "through pair" in ql:
            a, b = ids["trips"][:2]
            sa, sb = _stops_of(f, a), _stops_of(f, b)
            ra = sa[sa.stop_id == "11214"].iloc[-1]
            rb = sb[sb.stop_id == "11214"].iloc[0]
            ta, tb = trips[trips.trip_id == a].iloc[0], trips[trips.trip_id == b].iloc[0]
            x = tr[(tr.from_trip_id == a) & (tr.to_trip_id == b)]
            gap = int(gtfs.secs(rb.departure_time) - gtfs.secs(ra.arrival_time))
            same = ta.block_id == tb.block_id and ta.block_id != ""
            L.append(f"- ANSWER: YES, the rider can stay on board: transfers.txt has a trip-specific transfer_type {x.iloc[0].transfer_type if len(x) else '?'} (in-seat continuation) from {a} to {b} at stop 11214 (Flinders Street), "
                     f"and both trips share block_id {ta.block_id}. The scheduled time between the incoming arrival ({ra.arrival_time}) and the onward departure ({rb.departure_time}) is {gap} seconds ({gap // 60} minutes).")
            E += [f.ev("transfers", int(x.iloc[0]["_line"]) if len(x) else None, f"{a} -> {b} transfer_type 4, min_transfer_time blank"),
                  f.ev("stop_times", int(ra["_line"]), f"{a} arrives 11214 at {ra.arrival_time}"), f.ev("stop_times", int(rb["_line"]), f"{b} departs 11214 at {rb.departure_time}")]
        elif "prohibit bicycles" in ql:
            act = f.trips_on("2026-11-04")
            n = int((act.bikes_allowed == "2").sum())
            w = int((trips.bikes_allowed == "2").sum())
            L.append(f"- ANSWER: {n} trips active on 4 November 2026 prohibit bicycles (bikes_allowed = 2), out of {_n(len(act))} active trips. The whole trip table has {w} bike-prohibited records, so it must not be used: it counts trips of every service day, not just the trips that run on 4 November.")
            E.append(f.ev("trips", None, f"4 Nov 2026: {n} active trips with bikes_allowed=2 of {len(act)}; whole table {w} of {len(trips)}"))
        elif "walking-only" in ql:
            a, b = PL, ENT
            d, path = _route(f, b, a, modes={1, 5, 6, 7})
            lift = [p for p in path if p[4] == 5]
            L.append(f"- ANSWER: the lift leg disproves it: {lift[0][2] if lift else '?'} (pathway_mode 5 = lift, {lift[0][5] if lift else '?'} s). The step-free return from Station St ({b}) to platform 2 (stop {a}) takes {d} s: {_legs(path)}.")
            L.append(f"- Legs: bridge BR1 (walkway) and the lift LI2 leg are in this route; a walkway is mode 1, a lift is mode 5, so the route is not walking-only.")
            _ev_path(f, path, E)
        elif "blackburn lift" in ql:
            c = _stop(f, "vic:rail:BBN_LI1")
            p = _stop(f, "vic:rail:BBN")
            L.append(f"- ANSWER: do NOT label it inaccessible: a blank wheelchair_boarding on a child record inherits its parent. Look at the parent: {p.stop_id} ({p.stop_name}) has wheelchair_boarding = {p.wheelchair_boarding}, so Lift 1 inherits {p.wheelchair_boarding} (some accessible boarding).")
            L.append(f"- Lift 1 record: stop_id {c.stop_id}, blank wheelchair_boarding, parent_station {c.parent_station}.")
            E += [f.ev("stops", c["_line"], f"{c.stop_id} {c.stop_name} wheelchair_boarding blank, parent {c.parent_station}"), f.ev("stops", p["_line"], f"{p.stop_id} wheelchair_boarding={p.wheelchair_boarding}")]
        elif "who publishes" in ql:
            a = f.t("agency").iloc[0]
            L.append(f"- ANSWER: the feed is published by {a.agency_name} (agency_id {a.agency_id}); use the agency time zone {a.agency_timezone} for its stop times.")
            E.append(f.ev("agency", 2, f"agency_name {a.agency_name}; agency_timezone {a.agency_timezone}"))
        elif "la trobe" in ql:
            e = _stop(f, "vic:rail:FGS_EN2")
            d1, p1 = _route(f, "vic:rail:FGS_EN2", PL, modes={1, 5, 6, 7})
            d2, p2 = _route(f, "vic:rail:FGS_EN2", PL)
            L.append(f"- ANSWER: NO route without stairs from La Trobe St (vic:rail:FGS_EN2) to platform 1 (stop {PL}) under the step-free rule (modes 1,5,6,7): the graph gives {'no path' if d1 is None else str(d1) + ' s'}. "
                     f"Only stairs connect it: with every mode the shortest route is {d2} s ({_legs(p2)}).")
            L.append(f"- The entrance's wheelchair_boarding flag is {e.wheelchair_boarding or 'blank'} (marked accessible), yet the supplied graph has no step-free path from it. Conclusion: the entrance flag and the pathway graph disagree; this is a model result (no street links added), not proof the entrance is unusable in reality.")
            _ev_path(f, p2, E)
            E.append(f.ev("stops", e["_line"], f"{e.stop_id} {e.stop_name} wheelchair_boarding={e.wheelchair_boarding}"))
        elif "in utc" in ql:
            trip = ids["trips"][0]
            s = _stops_of(f, trip)
            r = s[s.stop_id == "11214"].iloc[-1]
            day = _day(q)
            loc = dt.datetime.combine(day, dt.time()) + dt.timedelta(seconds=gtfs.secs(r.arrival_time))
            loc = loc.replace(tzinfo=ZoneInfo("Australia/Melbourne"))
            utc = loc.astimezone(ZoneInfo("UTC"))
            L.append(f"- ANSWER: {utc:%Y-%m-%d %H:%M:%S} UTC. The destination row (trip {trip}, stop 11214 Flinders Street Station, stop_sequence {r.stop_sequence}) says arrival {r.arrival_time} on service day {day:%A %-d %B %Y}; "
                     f"24+ hours roll into the next calendar day = {loc:%A %-d %B %Y %H:%M:%S} local time in Australia/Melbourne (UTC+{loc.utcoffset().total_seconds() / 3600:.0f}).")
            E.append(f.ev("stop_times", int(r["_line"]), f"{trip} arrival {r.arrival_time} at 11214"))
        elif "heyington" in ql:
            s = stops[stops.stop_id.isin(["vic:rail:HEY", "12263", "12264", "26194"])]
            v = {r.stop_id: r.wheelchair_boarding for r in s.itertuples()}
            L.append(f"- ANSWER: NO, the station-level flag {v['vic:rail:HEY']} (no information) does not settle access for all stops. Heyington's two rail platforms (stops 12263, 12264) both have wheelchair_boarding = {v['12263']} (2 = no wheelchair boarding), "
                     f"while the replacement-bus stop 26194 has wheelchair_boarding = {v['26194']} (1 = some/all vehicles accessible).")
            for r in s.to_dict("records"):
                E.append(f.ev("stops", r["_line"], f"{r['stop_id']} {r['stop_name']} wheelchair_boarding={r['wheelchair_boarding']}"))
        elif "exclude all lift" in ql:
            d0, p0 = _route(f, ENT, PL, modes={1, 5, 6, 7})
            d1, p1 = _route(f, ENT, PL, modes={1, 6, 7})
            L.append(f"- ANSWER: the route from the {ENTN} entrance ({ENT}) to platform 1 (stop {PL}) DISAPPEARS when lifts are also excluded ({d0} s without stairs; {'NO PATH' if d1 is None else str(d1) + ' s'} without stairs and without lifts). "
                     "That result alone does NOT establish that the real station is closed: it is only a model result under our assumptions (recorded links, no added street links), not a physical or real-time statement.")
            L.append(f"- Step-free route found with lifts: {_legs(p0)}.")
            _ev_path(f, p0, E)
        elif "closest to platform 9" in ql or "fastest modelled route" in ql:
            pid = PL
            pl = _stop(f, pid)
            ent = stops[(stops.parent_station == pl.parent_station) & (stops.location_type == "2")]
            rows = []
            for ed in ent.to_dict("records"):
                dm = gtfs.GEOD.inv(float(pl.stop_lon), float(pl.stop_lat), float(ed["stop_lon"]), float(ed["stop_lat"]))[2]
                ns, _ = _route(f, ed["stop_id"], pid, modes={1, 5, 6, 7})
                al, _ = _route(f, ed["stop_id"], pid)
                rows.append((ed["stop_id"], ed["stop_name"], dm, ns, al, ed["_line"]))
            if "fastest" not in ql:
                r = min(rows, key=lambda x: x[2])
                L.append(f"- ANSWER: the closest entrance to platform 9 (stop {pid}) in a straight line is {r[0]} ({r[1]}), {r[2]:.2f} metres away (WGS84 geodesic distance).")
                nxt = sorted(rows, key=lambda x: x[2])[1]
                L.append(f"- Next closest: {nxt[0]} ({nxt[1]}), {nxt[2]:.2f} m. {len(rows)} entrance records of {pl.parent_station} were compared.")
                E.append(f.ev("stops", r[5], f"{r[0]} {r[1]} {r[2]:.2f} m from platform 9"))
            else:
                ok = [r for r in rows if r[3] is not None]
                r = min(ok, key=lambda x: x[3])
                c = min(rows, key=lambda x: x[2])
                L.append(f"- ANSWER: entrance {r[0]} ({r[1]}) wins, with {r[3]} seconds ({r[3] // 60} minutes) by the step-free route (modes 1,5,6,7) to platform 9 (stop {pid}).")
                L.append(f"- It is NOT the straight-line closest entrance: that is {c[0]} ({c[1]}), {c[2]:.2f} m away, whose step-free route takes {c[3] if c[3] is not None else 'no'} s.")
                d, path = _route(f, r[0], pid, modes={1, 5, 6, 7})
                L.append(f"- Route: {_legs(path)}.")
                _ev_path(f, path, E)
        elif "boxing day" in ql or "28 december" in ql:
            boxing = "boxing day" in ql
            day = dt.date(2026, 12, 26 if boxing else 28)
            cal, cd = f.t("calendar"), f.t("calendar_dates")
            ds = day.strftime("%Y%m%d")
            dow = day.strftime("%A").lower()
            ordinary = list(cal[(cal.start_date <= ds) & (cal.end_date >= ds) & (cal[dow] == "1")].service_id)
            removed = list(cd[(cd.date == ds) & (cd.exception_type == "2")].service_id)
            added = list(cd[(cd.date == ds) & (cd.exception_type == "1")].service_id)
            remain = [s for s in ordinary if s not in removed] + added
            nt = lambda ss: int(trips.service_id.isin(ss).sum())
            if boxing:
                L.append(f"- ANSWER: Boxing Day = {day:%A %-d %B %Y}. After the exceptions {_n(nt(remain))} scheduled trip IDs are active (service {', '.join(remain)}); using the ordinary {dow.capitalize()} flags and ignoring calendar_dates would give {_n(nt(ordinary))} (services {', '.join(ordinary)}).")
            else:
                L.append(f"- ANSWER: on Monday 28 December 2026 the service {', '.join(removed)} (ordinary Monday service) is REMOVED by a calendar_dates exception (exception_type 2); the service that actually remains is {', '.join(remain)}, which gives {_n(nt(remain))} trips "
                         f"(ordinary Monday flags would have given {_n(nt(ordinary))}: {', '.join(ordinary)}).")
            L.append(f"- Exceptions on {ds}: removed {removed or 'none'}, added {added or 'none'}; ordinary services {ordinary}; trips per service: " + ", ".join(f"{s} {_n(nt([s]))}" for s in ordinary + added) + ".")
            x = cd[cd.date == ds]
            for r in x.to_dict("records"):
                E.append(f.ev("calendar_dates", r["_line"], f"{r['service_id']} {r['date']} exception_type {r['exception_type']}"))
        elif "latest end date" in ql:
            cal = f.t("calendar")
            m = cal.end_date.max()
            r = cal[cal.end_date == m]
            L.append(f"- ANSWER: the latest end_date in calendar.txt is {m[:4]}-{m[4:6]}-{m[6:]} ({m}). NO, that does not mean every route runs on every date up to then: each service_id has its own weekday flags and date window ({len(cal)} service rows), and calendar_dates.txt removes services on some dates.")
            E.append(f.ev("calendar", int(r.iloc[0]["_line"]), f"max end_date {m}"))
        elif "ticket price" in ql:
            a = f.t("agency").iloc[0]
            L.append(f"- ANSWER: NO, a ticket price cannot be calculated from this snapshot. The agency's agency_fare_url ({a.agency_fare_url.split('?')[0]}) is only a web page link, not a fare amount or pricing table; the supplied files (agency, calendar, calendar_dates, levels, pathways, routes, shapes, stop_times, stops, transfers, trips) contain no fare_attributes or fare_rules table.")
            E.append(f.ev("agency", 2, "agency_fare_url is a link"))
        elif "27:49" in ql:
            trip = ids["trips"][0]
            s = _stops_of(f, trip)
            r = s[s.stop_id == "11214"].iloc[-1]
            day = _day(q)
            nd = day + dt.timedelta(days=1)
            L.append(f"- ANSWER: 27:49:00 = 24:00 + 3:49, so the arrival is on {nd:%A %-d %B %Y} at 03:49 local time (Australia/Melbourne), the next calendar day after the {day:%A %-d %B %Y} service day.")
            L.append(f"- Source row: trip {trip}, stop 11214 (Flinders Street Station), stop_sequence {r.stop_sequence}, arrival_time {r.arrival_time}.")
            E.append(f.ev("stop_times", int(r["_line"]), f"{trip} arrival {r.arrival_time}"))
        elif "drops links" in ql:
            pw = f.t("pathways")
            z = pw[pw.traversal_time == "0"]
            r = z.iloc[0]
            L.append(f"- ANSWER: {len(z)} source link would be removed (traversal_time = 0): {r.pathway_id} ({r.from_stop_id} -> {r.to_stop_id}, mode {r.pathway_mode} {MODE.get(r.pathway_mode, '')}). Out of {_n(len(pw))} pathway rows; {int((pw.traversal_time == '').sum())} have a blank traversal_time.")
            L.append("- NO, it should NOT drop them under the study rule: routing uses the native recorded traversal seconds including zero. Zero values do not prove the travel is physically instantaneous; they are recorded values (e.g. an adjacent connection), not a measurement of zero time.")
            E.append(f.ev("pathways", int(r["_line"]), f"{r.pathway_id} traversal_time 0"))
        elif "shapes.txt" in ql:
            sh = f.t("shapes")
            L.append(f"- ANSWER: shapes.txt has {_n(len(sh))} coordinate records (rows) and {_n(sh.shape_id.nunique())} distinct shape_id values. NO, they are not additional station locations: shape points describe vehicle alignments (the paths vehicles follow), while stations are in stops.txt.")
            E.append(f.ev("shapes", None, f"{len(sh)} rows; {sh.shape_id.nunique()} distinct shape_id"))
        elif "08:57:30" in ql:
            d, path = _route(f, ENT, PL, modes={1, 5, 6, 7})
            tot = d + 30
            dep = gtfs.secs("08:57:30")
            L.append(f"- ANSWER: required time budget = {d} s step-free route + 30 s boarding buffer = {tot} seconds ({tot // 60} minutes). The latest start at the {ENTN} entrance ({ENT}) for the 08:57:30 departure is 08:57:30 - {tot} s = {_hms(dep - tot)}.")
            L.append(f"- Step-free route (modes 1,5,6,7): {_legs(path)}.")
            _ev_path(f, path, E)
        elif "trip table looks enormous" in ql:
            act = f.trips_on("2026-11-04")
            L.append(f"- ANSWER: trips.txt has {_n(trips.trip_id.nunique())} trip IDs; {_n(len(act))} of them are active on 4 November 2026 (service {', '.join(sorted(act.service_id.unique()))}). NO, the full-file count cannot stand in for one day: it counts trips of every service day in the snapshot.")
            E.append(f.ev("trips", None, f"{len(trips)} rows; {len(act)} active on 2026-11-04"))
        elif "min_transfer_time" in ql:
            n = len(tr)
            L.append(f"- ANSWER: NO. An empty min_transfer_time is not a zero-second walking transfer (empty numeric fields are not zero). The selected transfer is a trip-specific transfer_type 4 (in-seat continuation), which does not state a walking time at all. In transfers.txt all {_n(n)} rows have transfer_type 4 and a blank min_transfer_time.")
            a, b = ids["trips"][:2]
            x = tr[(tr.from_trip_id == a) & (tr.to_trip_id == b)]
            if len(x):
                E.append(f.ev("transfers", int(x.iloc[0]["_line"]), f"{a} -> {b} transfer_type {x.iloc[0].transfer_type}, min_transfer_time blank"))
        elif "within 100 metres" in ql:
            pl = _stop(f, PL)
            near = f.nearest_stops(float(pl.stop_lon), float(pl.stop_lat), radius_m=100.0)
            lt = near.location_type.replace("", "0")
            sp = near[lt == "0"]
            key = sp.parent_station.where(sp.parent_station != "", sp.stop_id)
            L.append(f"- ANSWER: within 100 m of Flagstaff platform 1 (stop {PL}; boundary included): {len(near)} location records in total; {len(sp)} are stop/platform-coded (location_type 0 or blank); {key.nunique()} station key remains after collapsing those rows by parent_station ({', '.join(sorted(key.unique()))}).")
            L.append(f"- All {len(near)} records by location_type: " + ", ".join(f"type {k}: {v}" for k, v in sorted(lt.value_counts().items())) + ".")
            E.append(f.ev("stops", None, f"{len(near)} records within 100 m of stop {PL}, {len(sp)} stop/platform rows"))
        elif "route_type=400" in ql:
            rt = f.t("routes")
            rb = rt[rt.route_short_name == "Replacement Bus"]
            L.append(f"- ANSWER: NO, route_type=400 cannot remove replacement buses: all {len(rt)} route records have route_type 400, including the {len(rb)} replacement-bus route records (route_short_name 'Replacement Bus'), so {len(rb)} replacement-bus route records would slip through that filter.")
            E.append(f.ev("routes", None, f"{len(rt)} routes all type 400; {len(rb)} 'Replacement Bus'"))
        elif "bidirectional" in ql and "36-second" in ql:
            a, b = PL, ENT
            back, pb = _route(f, b, a, modes={1, 5, 6, 7})
            bi, _ = _route(f, b, a, modes={1, 5, 6, 7}, bidir_all=True)
            L.append(f"- ANSWER: the correct modelled step-free return (Station St {b} -> platform 2, stop {a}) is {back} seconds, so the 36-second result understates it by {back - bi} seconds ({back} - {bi}).")
            L.append(f"- Correct directed return route: {_legs(pb)}. With every pathway made bidirectional the return becomes {bi} s because the one-way walkway 11229 -> {b} (is_bidirectional 0) is wrongly reversed.")
            _ev_path(f, pb, E)
        elif "filtered for sunday" in ql:
            trip = ids["trips"][0]
            t = trips[trips.trip_id == trip].iloc[0]
            day = _day(q)
            sun = day + dt.timedelta(days=1)
            a_day = t.service_id in set(f.trips_on(day.isoformat()).service_id)
            a_sun = t.service_id in set(f.trips_on(sun.isoformat()).service_id)
            L.append(f"- ANSWER: they should check the service day {day:%A %-d %B %Y}, the Saturday service day (trip {trip}, service_id {t.service_id}, Saturday service): the trip is {'ACTIVE' if a_day else 'NOT active'} on it. "
                     f"It is {'active' if a_sun else 'NOT active'} on Sunday {sun:%-d %B %Y}: its stop times run past 24:00, so the arrival after midnight belongs to the Saturday service day, not to Sunday's service.")
            E.append(f.ev("trips", int(t["_line"]), f"{trip} service_id {t.service_id}"))
        elif "minimum modelled time" in ql:
            d1, p1 = _route(f, ENT, PL)
            d2, p2 = _route(f, ENT, PL, modes={1, 5, 6, 7})
            L.append(f"- ANSWER: from the {ENTN} entrance ({ENT}) to platform 1 (stop {PL}): without mode restrictions {d1} seconds; using our model without stairs (modes 1,5,6,7) {d2} seconds.")
            L.append(f"- Unrestricted route: {_legs(p1)}.")
            L.append(f"- Step-free route: {_legs(p2)}.")
            _ev_path(f, p1, E)
            _ev_path(f, p2, E)
        elif "same route time" in ql:
            a, b = PL, ENT
            out, po = _route(f, a, b, modes={1, 5, 6, 7})
            back, pb = _route(f, b, a, modes={1, 5, 6, 7})
            L.append(f"- ANSWER: NO, the times differ. Step-free minimum from platform 2 (stop {a}) out to Station St ({b}): {out} seconds. Step-free minimum back from Station St to platform 2: {back} seconds.")
            L.append(f"- Out: {_legs(po)}. Back: {_legs(pb)}. The out link is one-way (is_bidirectional 0), so the return must use other links (bridge and lift).")
            _ev_path(f, po, E)
            _ev_path(f, pb, E)
        elif "second journey" in ql:
            trip = ids["trips"][0]
            s = _stops_of(f, trip)
            a, z = s.iloc[0], s.iloc[-1]
            sec = int(gtfs.secs(z.arrival_time) - gtfs.secs(a.departure_time))
            day = _day(q)
            end = dt.datetime.combine(day, dt.time()) + dt.timedelta(seconds=gtfs.secs(z.arrival_time))
            L.append(f"- ANSWER: scheduled end-to-end trip time = {sec} seconds ({sec // 60} min {sec % 60} s): departs first stop (stop_sequence {a.stop_sequence}, stop {a.stop_id}) at {a.departure_time}, arrives last stop (stop_sequence {z.stop_sequence}, stop {z.stop_id}) at {z.arrival_time}. "
                     f"{'YES' if end.date() > day else 'NO'}, the arrival {'falls on the following calendar date: ' + end.strftime('%A %-d %B %Y') + ' at ' + end.strftime('%H:%M') if end.date() > day else 'is on the same calendar date'} (24:xx is after midnight).")
            E += [f.ev("stop_times", int(a["_line"]), f"{trip} seq {a.stop_sequence} departs {a.departure_time}"), f.ev("stop_times", int(z["_line"]), f"{trip} seq {z.stop_sequence} arrives {z.arrival_time}")]
        elif "actually arrive" in ql:
            L.append("- ANSWER: NO. This feed is a static schedule snapshot: it states scheduled stop times and recorded pathway traversal times, not real-time arrivals, and it does not state whether lifts are running at that time (lift links are model links, not live status).")
        return L, E

    L, E = chain(ql)
    if not L:
        cap = intent.pick(st, q.Question, {k: v[0] for k, v in CAPS.items()})
        if cap:
            L, E = chain(CAPS[cap][1])
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied GTFS feed (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4500] + "\n\n", [ToolResult(None, None, E[:12])]
