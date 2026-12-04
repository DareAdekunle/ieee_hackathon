"""Independent checks of `qaloop.vicphase` (evaluation only; never used to train or tune a model).

The feed is read with `csv`; service days, counts, times and shortest paths (Bellman-Ford, not Dijkstra) are recomputed with plain loops.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_vicphase
"""
from __future__ import annotations

import csv
import datetime as dt
import re
import sys
import types
from zoneinfo import ZoneInfo

import pandas as pd

from citytools.core import find_source, src_path

P = "transport__au-victoria-dtp-gtfs-connected"


def _rows(name):
    fn = src_path(find_source(P, rf"^{name}\.txt$"))
    with open(fn, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _facts(question, context=""):
    from qaloop import vicphase
    q = types.SimpleNamespace(Question=question, Context=context)
    return vicphase.block(q, types.SimpleNamespace(pack_id=P))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:800]}")
    return float(m.group(1).replace(",", ""))


def _bf(edges, a, b, modes=None, bidir_all=False):
    """Bellman-Ford over directed pathway rows (is_bidirectional=1 also reversed)."""
    arcs = []
    for r in edges:
        if r["traversal_time"] == "" or (modes and int(r["pathway_mode"]) not in modes):
            continue
        w = int(r["traversal_time"])
        arcs.append((r["from_stop_id"], r["to_stop_id"], w))
        if r["is_bidirectional"] == "1" or bidir_all:
            arcs.append((r["to_stop_id"], r["from_stop_id"], w))
    d = {a: 0}
    for _ in range(len(arcs)):
        ch = False
        for u, v, w in arcs:
            if u in d and d[u] + w < d.get(v, 10 ** 9):
                d[v] = d[u] + w
                ch = True
        if not ch:
            break
    return d.get(b)


def run():
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, (got is None and want is None) or (got is not None and want is not None and abs(got - want) <= tol), f"qaloop {got} vs independent {want}"))

    stops, trips, pw, cal, cd = _rows("stops"), _rows("trips"), _rows("pathways"), _rows("calendar"), _rows("calendar_dates")
    ctx = "Through pair: 02-ALM--73-T5-2212 → 02-BEG--73-T5-3613 at Flinders Street."

    t = _facts("Could you break down stops.txt into stop/platform-coded rows, stations, entrances and generic nodes?")
    lt = [r["location_type"] for r in stops]
    check("stops rows", _num(t, r"has ([\d,]+) rows"), len(stops), 0)
    check("platform rows", _num(t, r"= ([\d,]+) stop/platform-coded"), sum(1 for x in lt if x in ("", "0")), 0)
    check("entrances", _num(t, r"\+ ([\d,]+) entrances"), lt.count("2"), 0)
    check("nodes", _num(t, r"\+ ([\d,]+) generic nodes"), lt.count("3"), 0)

    def active(day):
        ds = day.strftime("%Y%m%d")
        dow = day.strftime("%A").lower()
        base = {r["service_id"] for r in cal if r["start_date"] <= ds <= r["end_date"] and r[dow] == "1"}
        ex = [(r["service_id"], r["exception_type"]) for r in cd if r["date"] == ds]
        s = (base - {a for a, b in ex if b == "2"}) | {a for a, b in ex if b == "1"}
        return s, base

    n = lambda s: sum(1 for r in trips if r["service_id"] in s)
    s4, _ = active(dt.date(2026, 11, 4))
    t = _facts("How many active trips on 4 November prohibit bicycles? Why not use the whole trip table?")
    check("bikes 4 Nov", _num(t, r"ANSWER: (\d+) trips"), sum(1 for r in trips if r["service_id"] in s4 and r["bikes_allowed"] == "2"), 0)
    check("bikes whole", _num(t, r"has (\d+) bike-prohibited"), sum(1 for r in trips if r["bikes_allowed"] == "2"), 0)
    t = _facts("The trip table looks enormous. How many trip IDs are in it, and how many are active on 4 November? Can the full-file count stand in?")
    check("trip ids", _num(t, r"has ([\d,]+) trip IDs"), len({r["trip_id"] for r in trips}), 0)
    check("active 4 Nov", _num(t, r"; ([\d,]+) of them"), n(s4), 0)
    s, base = active(dt.date(2026, 12, 26))
    t = _facts("For Boxing Day, how many scheduled trip IDs are active after exceptions? Also show the ordinary weekday flags count.")
    check("boxing after", _num(t, r"exceptions ([\d,]+) scheduled"), n(s), 0)
    check("boxing ordinary", _num(t, r"would give ([\d,]+)"), n(base), 0)
    s, base = active(dt.date(2026, 12, 28))
    t = _facts("I treated 28 December as an ordinary Monday. Which service actually remains after the exception, and how many trips does it give?")
    check("28 Dec remaining", _num(t, r"gives ([\d,]+) trips"), n(s), 0)
    check("28 Dec ordinary", _num(t, r"would have given ([\d,]+)"), n(base), 0)
    t = _facts("What is the latest end date in calendar.txt?")
    out.append(("latest end", max(r["end_date"] for r in cal) in t.replace("-", ""), "20261231"))

    sh = _rows("shapes")
    t = _facts("How many coordinate records and distinct shape IDs are in shapes.txt? Are those coordinate records additional station locations?")
    check("shape rows", _num(t, r"has ([\d,]+) coordinate"), len(sh), 0)
    check("shape ids", _num(t, r"and ([\d,]+) distinct"), len({r["shape_id"] for r in sh}), 0)
    t = _facts("Our graph loader drops links whose traversal_time is zero. How many source links would that remove?")
    check("zero links", _num(t, r"ANSWER: (\d+) source link"), sum(1 for r in pw if r["traversal_time"] == "0"), 0)
    rt = _rows("routes")
    t = _facts("Can I keep only route_type=400 to remove replacement buses? How many replacement-bus route records would slip through that filter?")
    check("routes slip", _num(t, r"including the (\d+) replacement"), sum(1 for r in rt if r["route_short_name"] == "Replacement Bus"), 0)

    # pathway routes (Bellman-Ford)
    ent = "Flagstaff: Williams St entrance vic:rail:FGS_EN1 to platform 1, stop 10920."
    t = _facts("What is the minimum modelled time from the specified Williams St entrance to platform 1, first without mode restrictions and then using our model without stairs?", ent)
    check("FGS any", _num(t, r"without mode restrictions (\d+) seconds"), _bf(pw, "vic:rail:FGS_EN1", "10920"), 0)
    check("FGS nostairs", _num(t, r"without stairs \(modes 1,5,6,7\) (\d+) seconds"), _bf(pw, "vic:rail:FGS_EN1", "10920", {1, 5, 6, 7}), 0)
    t = _facts("For a hypothetical 08:57:30 departure, use our model without stairs and add a 30-second boarding buffer. What total time budget is required, and what is the latest start at the Williams St entrance?", ent)
    tot = _bf(pw, "vic:rail:FGS_EN1", "10920", {1, 5, 6, 7}) + 30
    check("budget", _num(t, r"= (\d+) seconds \("), tot, 0)
    want = (dt.datetime(2026, 1, 1, 8, 57, 30) - dt.timedelta(seconds=tot)).strftime("%H:%M:%S")
    out.append(("latest start", want in t, want))
    t = _facts("Starting from our model without stairs, what happens to the route if we also exclude all lift links?", ent)
    out.append(("no lifts -> no path", _bf(pw, "vic:rail:FGS_EN1", "10920", {1, 6, 7}) is None and "NO PATH" in t, "None"))
    t = _facts("La Trobe St is marked accessible. Does the supplied graph give us a route without stairs from that entrance to platform 1 under our rule?", ent)
    out.append(("La Trobe no step-free", _bf(pw, "vic:rail:FGS_EN2", "10920", {1, 5, 6, 7}) is None and "no path" in t, "None"))
    check("La Trobe any", _num(t, r"shortest route is (\d+) s"), _bf(pw, "vic:rail:FGS_EN2", "10920"), 0)
    bon = "Bonbeach: platform 2, stop 11229; Station St entrance vic:rail:BON_EN3."
    t = _facts("Can I use the same route time going from platform 2 out to Station St and coming back? Give the minimum in each direction.", bon)
    check("BON out", _num(t, r"Station St \(vic:rail:BON_EN3\): (\d+) seconds"), _bf(pw, "11229", "vic:rail:BON_EN3", {1, 5, 6, 7}), 0)
    check("BON back", _num(t, r"back from Station St to platform 2: (\d+) seconds"), _bf(pw, "vic:rail:BON_EN3", "11229", {1, 5, 6, 7}), 0)
    t = _facts("Our developer made every pathway bidirectional and now gets a 36-second return. By how many seconds does that understate the correct modelled return?", bon)
    back, bi = _bf(pw, "vic:rail:BON_EN3", "11229", {1, 5, 6, 7}), _bf(pw, "vic:rail:BON_EN3", "11229", {1, 5, 6, 7}, True)
    check("understate", _num(t, r"understates it by (\d+) seconds"), back - bi, 0)

    # Southern Cross entrances (straight line via pyproj, fastest via Bellman-Ford)
    from pyproj import Geod
    g = Geod(ellps="WGS84")
    sc = {r["stop_id"]: r for r in stops}
    p9 = sc["22188"]
    es = [r for r in stops if r["parent_station"] == p9["parent_station"] and r["location_type"] == "2"]
    dd = {r["stop_id"]: g.inv(float(p9["stop_lon"]), float(p9["stop_lat"]), float(r["stop_lon"]), float(r["stop_lat"]))[2] for r in es}
    t = _facts("Which entrance is closest to platform 9 in a straight line? Give the entrance identifier and the distance in metres.", "Southern Cross: platform 9, stop 22188.")
    best = min(dd, key=dd.get)
    out.append(("closest entrance id", best in t, best))
    check("closest distance", _num(t, r"([\d\.]+) metres away"), dd[best])
    t = _facts("I want the fastest modelled route without stairs to platform 9, rather than the closest entrance on a map. Which entrance wins, and how long does it take?", "Southern Cross: platform 9, stop 22188.")
    tt = {e: _bf(pw, e, "22188", {1, 5, 6, 7}) for e in dd}
    win = min((e for e in tt if tt[e] is not None), key=lambda e: tt[e])
    out.append(("fastest entrance id", win in t, win))
    check("fastest seconds", _num(t, r"with (\d+) seconds \("), tt[win], 0)

    # times
    st = _rows("stop_times")
    seq = lambda tid: sorted((r for r in st if r["trip_id"] == tid), key=lambda r: int(r["stop_sequence"]))
    sec = lambda h: int(h[:2]) * 3600 + int(h[3:5]) * 60 + int(h[6:8])
    s2 = seq("02-BEG--74-T2-3076")
    c7 = "Second overnight journey: trip 02-BEG--74-T2-3076, service day 7 November 2026; use its first and last stop-sequence positions."
    t = _facts("For the second journey in this case, how long is the scheduled end-to-end trip in seconds? Does its arrival fall on the following calendar date?", c7)
    check("journey seconds", _num(t, r"= (\d+) seconds"), sec(s2[-1]["arrival_time"]) - sec(s2[0]["departure_time"]), 0)
    c4 = "Overnight case: trip 02-BEG--74-T2-3084, service day Saturday 7 November 2026; destination Flinders Street Station, stop 11214."
    s1 = seq("02-BEG--74-T2-3084")
    last = s1[-1]
    local = dt.datetime(2026, 11, 7, tzinfo=ZoneInfo("Australia/Melbourne")) + dt.timedelta(seconds=sec(last["arrival_time"]))
    utc = local.astimezone(ZoneInfo("UTC"))
    t = _facts("My colleague needs that arrival in UTC. What UTC date and time corresponds to the destination row?", c4)
    out.append(("UTC", utc.strftime("%Y-%m-%d %H:%M:%S") in t, utc.strftime("%Y-%m-%d %H:%M:%S")))
    t = _facts("The destination time says 27:49. What calendar date and local clock time should I tell someone meeting this train?", c4)
    out.append(("27:49 local", f"{local:%-d %B %Y} at {local:%H:%M}" in t, f"{local:%-d %B %Y} at {local:%H:%M}"))
    tr = _rows("transfers")
    x = [r for r in tr if r["from_trip_id"] == "02-ALM--73-T5-2212" and r["to_trip_id"] == "02-BEG--73-T5-3613"]
    a = [r for r in seq("02-ALM--73-T5-2212") if r["stop_id"] == "11214"][-1]
    b = [r for r in seq("02-BEG--73-T5-3613") if r["stop_id"] == "11214"][0]
    t = _facts("For the selected through pair, does the feed let the rider remain on board? How much scheduled time separates the incoming arrival and onward departure?", ctx)
    check("through gap", _num(t, r"is (\d+) seconds"), sec(b["departure_time"]) - sec(a["arrival_time"]), 0)
    out.append(("through transfer_type", len(x) == 1 and x[0]["transfer_type"] == "4" and "YES" in t, "4"))
    # within 100 m of Flagstaff platform 1
    f1 = sc["10920"]
    near = [r for r in stops if r["stop_lat"] and g.inv(float(f1["stop_lon"]), float(f1["stop_lat"]), float(r["stop_lon"]), float(r["stop_lat"]))[2] <= 100.0]
    t = _facts("Within 100 metres of Flagstaff platform 1, how many location records are there in total, how many are stop/platform-coded, and how many station keys remain?", "Radius centre: stop 10920.")
    check("100 m total", _num(t, r"boundary included\): (\d+) location records"), len(near), 0)
    pl = [r for r in near if r["location_type"] in ("", "0")]
    check("100 m platforms", _num(t, r"; (\d+) are stop/platform-coded"), len(pl), 0)
    check("100 m keys", _num(t, r"; (\d+) station key"), len({r["parent_station"] or r["stop_id"] for r in pl}), 0)
    return out


if __name__ == "__main__":
    res = run()
    for nme, ok, d in res:
        print(("PASS " if ok else "FAIL ") + nme + "  " + str(d))
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
