"""Code-made GTFS facts for questions about a transit feed (stations, entrances, platforms, service days, flags).

No model involved. Reads the question for a date, a station name, "platform N", a radius ("within 100 metres of …"),
bike / wheelchair wording and entrance names; computes with citytools.gtfs (calendar window + exceptions, straight-line
geodesic distance, pathway Dijkstra with the guide's no-stairs modes) and returns a prompt block plus evidence.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from citytools import gtfs
from citytools.core import Evidence, ToolResult

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def _stop_fields(stops):
    stops = stops.copy()
    for column in ("location_type", "parent_station", "platform_code", "level_id"):
        if column not in stops:
            stops[column] = ""
        else:
            stops[column] = stops[column].fillna("")
    return stops


def _dates(text: str, default_year: int | None):
    out = []
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        out.append(f"{m[1]}-{m[2]}-{m[3]}")
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)? (" + "|".join(MONTHS) + r")(?:,? (\d{4}))?\b", text, re.I):
        y = int(m[3]) if m[3] else default_year
        if y:
            out.append(f"{y}-{MONTHS.index(m[2].lower()) + 1:02d}-{int(m[1]):02d}")
    for name, (mo, dd) in {"boxing day": (12, 26), "christmas day": (12, 25), "christmas eve": (12, 24), "new year's day": (1, 1),
                           "new year's eve": (12, 31), "anzac day": (4, 25), "australia day": (1, 26)}.items():
        if name in text.lower() and default_year:
            out.append(f"{default_year}-{mo:02d}-{dd:02d}")
    return list(dict.fromkeys(out))[:2]


def block(q, st) -> tuple[str, list]:
    """(prompt block, [ToolResult with evidence]) — empty when the pack has no GTFS feed or nothing applies."""
    try:
        feeds = gtfs.Feed.from_pack(st.pack_id)
    except Exception:
        return "", []
    if not feeds:
        return "", []
    f = feeds[0]
    text = f"{q.Question} {q.Context}"
    lines, evs = [], []
    try:
        stops = _stop_fields(f.t("stops"))
    except Exception:
        return "", []
    ql = str(q.Question).lower()
    # ---- service day
    try:
        cal = f.t("calendar")
        years = pd.to_numeric(cal.get("start_date", pd.Series(dtype=str)).astype(str).str[:4], errors="coerce").dropna()
        default_year = int(years.mode().iloc[0]) if len(years) else None
    except Exception:
        default_year = None
    for d in _dates(text, default_year):
        try:
            r = f.active_services(d)
            sv = list(r.value) if isinstance(r.value, (list, set, tuple)) else r.value
            trips = f.trips_on(d)
            lines.append(f"- {d}: {len(sv) if isinstance(sv, list) else sv} active service_id(s); {len(trips)} active trips of "
                         f"{len(f.t('trips'))} trip rows in the whole table.")
            evs += list(r.evidence)[:2]
            for col, label in (("bikes_allowed", "bikes_allowed"), ("wheelchair_accessible", "wheelchair_accessible")):
                if col in trips.columns and re.search(r"bicycle|bike|wheelchair", ql):
                    vc = trips[col].replace("", "(blank)").value_counts().to_dict()
                    allv = f.t("trips")[col].replace("", "(blank)").value_counts().to_dict()
                    lines.append(f"  {label} on active trips: {vc}; whole trip table: {allv}  (0/blank = no information, 1 = allowed, 2 = not allowed)")
        except Exception as e:
            lines.append(f"- {d}: service-day lookup failed ({type(e).__name__}).")
    # ---- station + platform + entrances
    # station: a parent-station name (location_type 1) that the question — or, failing that, its Context — mentions
    st_rows = stops[stops.location_type == "1"]
    st_name = None
    for src_text in (str(q.Question), str(q.Context)):
        for nm in sorted(st_rows.stop_name.unique(), key=len, reverse=True):
            base = re.sub(r"\s+(Railway )?Station$", "", nm).strip()
            if len(base) >= 4 and re.search(rf"\b{re.escape(base)}\b", src_text, re.I):
                st_name = base
                break
        if st_name:
            break
    plat = re.findall(r"platform\s+(\d+)", ql)
    if st_name:
        cand = stops[stops.stop_name.str.contains(st_name, case=False, regex=False, na=False)]
        lt = cand.location_type.replace("", "0")
        lines.append(f"- stops matching '{st_name}': {len(cand)} rows; location_type counts {lt.value_counts().to_dict()}; "
                     f"{cand.parent_station.replace('', '(none)').nunique()} distinct parent_station values.")
        for _, r in cand.head(6).iterrows():
            evs.append(f.ev("stops", r["_line"], f"{r['stop_id']} {r['stop_name']} location_type={r['location_type'] or 0}"))
    if plat:
        pn = plat[0]
        pl = stops[(stops.location_type.replace("", "0") == "0") & ((stops.platform_code == pn) |
                   stops.stop_name.str.contains(rf"platform {pn}\b", case=False, regex=True, na=False))]
        if st_name:
            sn = stops[stops.stop_name.str.contains(st_name, case=False, regex=False, na=False)]
            par = set(sn.stop_id) | set(sn.parent_station)
            pl2 = pl[pl.parent_station.isin(par) | pl.stop_id.isin(par)]
            pl = pl2 if len(pl2) else pl
        if len(pl):
            p = pl.iloc[0]
            lines.append(f"- platform {pn}: stop_id {p['stop_id']} '{p['stop_name']}' (parent {p['parent_station'] or 'none'}, "
                         f"level {p['level_id'] or '?'}) at {p['stop_lat']}, {p['stop_lon']}.")
            evs.append(f.ev("stops", p["_line"], f"platform {pn} {p['stop_id']}"))
            ent = stops[stops.location_type.replace("", "0") == "2"]
            if p["parent_station"]:
                ent = ent[ent.parent_station == p["parent_station"]]
            if len(ent):
                lon, lat = float(p["stop_lon"]), float(p["stop_lat"])
                lo = pd.to_numeric(ent.stop_lon, errors="coerce").values
                la = pd.to_numeric(ent.stop_lat, errors="coerce").values
                dist = gtfs.GEOD.inv(np.full(len(ent), lon), np.full(len(ent), lat), lo, la)[2]
                rows = []
                for (_, e), dm in zip(ent.iterrows(), dist):
                    ns = f.pathway_route([e["stop_id"]], [p["stop_id"]], allowed_modes=(1, 5, 6, 7))
                    al = f.pathway_route([e["stop_id"]], [p["stop_id"]], allowed_modes=None)
                    rows.append((e["stop_id"], e["stop_name"], float(dm), ns.value, al.value, e["_line"]))
                    if ns.evidence:
                        evs += list(ns.evidence)[:3]
                    evs.append(f.ev("stops", e["_line"], f"entrance {e['stop_id']} {e['stop_name']}"))
                rows.sort(key=lambda r: r[2])
                lines.append(f"- entrances to platform {pn} (straight-line metres on the WGS84 ellipsoid; pathway seconds without stairs = "
                             f"modes 1,5,6,7; with every mode):")
                for sid, nm, dm, ns_, al_, ln in rows:
                    lines.append(f"    {sid} | {nm} | {dm:.1f} m | no-stairs {ns_ if ns_ is not None else 'no path'} s | any-mode {al_ if al_ is not None else 'no path'} s")
                best = [r for r in rows if r[3] is not None]
                if best:
                    b = min(best, key=lambda r: r[3])
                    lines.append(f"  closest in a straight line: {rows[0][0]} ({rows[0][1]}, {rows[0][2]:.1f} m); "
                                 f"fastest without stairs: {b[0]} ({b[1]}, {b[3]} s).")
            rad = re.search(r"within (\d+)\s*(?:m|metres|meters)\b", ql)
            if rad:
                near = _stop_fields(f.nearest_stops(float(p["stop_lon"]), float(p["stop_lat"]), radius_m=float(rad.group(1))))
                ltn = near.location_type.replace("", "0")
                lines.append(f"- within {rad.group(1)} m of platform {pn}: {len(near)} location records; location_type {ltn.value_counts().to_dict()}; "
                             f"stop/platform rows {int((ltn == '0').sum())}, distinct parent_station among them "
                             f"{near[ltn == '0'].parent_station.replace('', np.nan).dropna().nunique()}.")
    # ---- file-level counts the questions ask for
    for name, pat in (("shapes", r"shapes?\.txt|shape ids?"), ("trips", r"trip ids?|trip table"), ("routes", r"route_type|routes?\.txt")):
        if re.search(pat, ql):
            try:
                t = f.t(name)
                extra = ""
                if name == "shapes" and "shape_id" in t.columns:
                    extra = f", {t.shape_id.nunique()} distinct shape_id"
                if name == "trips" and "trip_id" in t.columns:
                    extra = f", {t.trip_id.nunique()} distinct trip_id"
                if name == "routes" and "route_type" in t.columns:
                    extra = f", route_type counts {t.route_type.value_counts().to_dict()}"
                lines.append(f"- {name}.txt: {len(t)} rows{extra}.")
                evs.append(f.ev(name, None, f"{len(t)} rows"))
            except Exception:
                pass
    if not lines:
        return "", []
    return ("## GTFS facts computed by code (exact; cite the file and line)\n" + "\n".join(lines)[:3800] + "\n\n",
            [ToolResult(None, None, evs[:10])])
