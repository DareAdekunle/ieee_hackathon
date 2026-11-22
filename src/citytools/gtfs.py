"""GTFS tools. A Feed is built from a pack (Victoria: one source per .txt file) or from a zip archive (Seremban).

Conventions (pack reading guide, GTFS reference):
- Service on a date: weekday flag + start/end window from calendar.txt, then calendar_dates additions (1)
  and removals (2). Times beyond 24:00:00 belong to the same service day. Agency time zone applies.
- location_type 0/blank stop/platform, 1 station, 2 entrance/exit, 3 generic node, 4 boarding area.
- Empty numeric fields are not zero.
- Pathways: directed; reverse only records with is_bidirectional=1; native traversal_time seconds incl. 0;
  modes 1 walkway, 2 stairs, 3 moving walkway, 4 escalator, 5 lift, 6 fare gate, 7 exit gate.
- Radius / nearest queries use WGS84 geodesic distances.
"""
from __future__ import annotations

import heapq
from datetime import date
from functools import cached_property

import numpy as np
import pandas as pd
from pyproj import Geod

from .core import Evidence, ToolResult, packs, processed, sources, src_file, to_date
from .tables import table

GEOD = Geod(ellps="WGS84")
PATHWAY_MODES = {1: "walkway", 2: "stairs", 3: "moving walkway", 4: "escalator", 5: "lift", 6: "fare gate", 7: "exit gate"}


def secs(hms: str) -> int | None:
    """'25:10:30' -> 90630 seconds since service-day noon-minus-12h. Blank -> None."""
    s = str(hms).strip()
    if not s:
        return None
    h, m, sec = (int(x) for x in s.split(":"))
    return h * 3600 + m * 60 + sec


def hms(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class Feed:
    def __init__(self, members: dict[str, tuple[str, str]], label: str):
        """members: GTFS file name (e.g. 'stops') -> (table stem, source_id)."""
        self.members, self.label = members, label

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_pack(cls, pack_id: str) -> list["Feed"]:
        ids = list(packs().loc[pack_id, "source_ids"])
        src = sources().loc[ids]
        feeds = []
        loose = src[src.family == "gtfs"]
        if len(loose):
            feeds.append(cls({r.Original_File.rsplit(".", 1)[0]: (r.Source_ID, r.Source_ID) for r in loose.itertuples()},
                             label=pack_id))
        for r in src[src.family == "archive"].itertuples():
            feeds.append(cls.from_archive(r.Source_ID))
        return feeds

    @classmethod
    def from_archive(cls, source_id: str) -> "Feed":
        members = {p.stem.split("__", 1)[1]: (p.stem, source_id)
                   for p in processed("tables").glob(f"{source_id}__*.parquet")}
        return cls(members, label=src_file(source_id))

    def __repr__(self):
        return f"Feed({self.label}: {sorted(self.members)})"

    # ---------------------------------------------------------------- access
    def has(self, name):
        return name in self.members

    def t(self, name: str) -> pd.DataFrame:
        return table(self.members[name][0])

    def ev(self, name: str, line=None, claim="") -> Evidence:
        stem, src = self.members[name]
        f = f"{name}.txt" + (f" in {src_file(src)}" if stem != src else "")
        return Evidence(src, f + (f", line {int(line)}" if line is not None else ""), claim)

    @cached_property
    def timezone(self) -> str | None:
        return self.t("agency").agency_timezone.iloc[0] if self.has("agency") else None

    # ---------------------------------------------------------------- service calendar
    def active_services(self, day) -> ToolResult:
        d = to_date(day)
        ymd = d.strftime("%Y%m%d")
        wd = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][d.weekday()]
        active, ev, notes = set(), [], []
        if self.has("calendar"):
            cal = self.t("calendar")
            on = cal[(cal[wd] == "1") & (cal.start_date <= ymd) & (cal.end_date >= ymd)]
            active |= set(on.service_id)
            ev += [self.ev("calendar", l, f"{s} runs {wd}s") for s, l in zip(on["service_id"], on["_line"])]
        if self.has("calendar_dates"):
            cd = self.t("calendar_dates")
            cd = cd[cd.date == ymd]
            for r in cd.to_dict("records"):          # itertuples would rename the _line column
                if r["exception_type"] == "1":
                    active.add(r["service_id"]); ev.append(self.ev("calendar_dates", r["_line"], f"{r['service_id']} added {ymd}"))
                elif r["exception_type"] == "2" and r["service_id"] in active:
                    active.discard(r["service_id"]); ev.append(self.ev("calendar_dates", r["_line"], f"{r['service_id']} removed {ymd}"))
        notes.append(f"{d.isoformat()} is a {wd}; calendar window then calendar_dates exceptions")
        return ToolResult(sorted(active), "service_ids", ev, notes)

    def trips_on(self, day, route_ids=None) -> pd.DataFrame:
        svc = set(self.active_services(day).value)
        tr = self.t("trips")
        tr = tr[tr.service_id.isin(svc)]
        if route_ids is not None:
            tr = tr[tr.route_id.isin(list(np.atleast_1d(route_ids)))]
        return tr

    # ---------------------------------------------------------------- stops
    def stops(self, name: str | None = None, location_types=None) -> pd.DataFrame:
        s = self.t("stops")
        if name:
            s = s[s.stop_name.str.contains(name, case=False, regex=False, na=False)]
        if location_types is not None:
            lt = s.location_type.replace("", "0")
            s = s[lt.isin([str(x) for x in location_types])]
        return s

    def children(self, parent_station: str) -> pd.DataFrame:
        s = self.t("stops")
        return s[s.parent_station == parent_station]

    def nearest_stops(self, lon: float, lat: float, radius_m: float | None = None, k: int | None = None,
                      location_types=None) -> pd.DataFrame:
        s = self.stops(location_types=location_types)
        lons = pd.to_numeric(s.stop_lon, errors="coerce").values
        lats = pd.to_numeric(s.stop_lat, errors="coerce").values
        ok = np.isfinite(lons) & np.isfinite(lats)
        d = np.full(len(s), np.nan)
        d[ok] = GEOD.inv(np.full(ok.sum(), lon), np.full(ok.sum(), lat), lons[ok], lats[ok])[2]
        out = s.assign(dist_m=d).dropna(subset=["dist_m"]).sort_values("dist_m")
        if radius_m is not None:
            out = out[out.dist_m <= radius_m]
        return out.head(k) if k else out

    # ---------------------------------------------------------------- timetable
    @cached_property
    def stop_times(self) -> pd.DataFrame:
        st = self.t("stop_times").copy()
        st["arr_s"] = st.arrival_time.map(secs)
        st["dep_s"] = st.departure_time.map(secs)
        st["seq"] = pd.to_numeric(st.stop_sequence)
        return st

    def departures(self, stop_ids, day, start="00:00:00", end="48:00:00") -> pd.DataFrame:
        trips = self.trips_on(day)
        st = self.stop_times
        st = st[st.stop_id.isin(list(np.atleast_1d(stop_ids))) & st.trip_id.isin(trips.trip_id)]
        st = st[(st.dep_s >= secs(start)) & (st.dep_s <= secs(end))]
        return st.merge(trips[["trip_id", "route_id", "trip_headsign"]], on="trip_id").sort_values("dep_s")

    def direct_journey(self, from_stops, to_stops, day, depart_after="00:00:00") -> ToolResult:
        """Earliest arrival on a single trip (no transfer) from any of from_stops to any of to_stops."""
        trips = set(self.trips_on(day).trip_id)
        st = self.stop_times[self.stop_times.trip_id.isin(trips)]
        a = st[st.stop_id.isin(list(np.atleast_1d(from_stops))) & (st.dep_s >= secs(depart_after))]
        b = st[st.stop_id.isin(list(np.atleast_1d(to_stops)))]
        j = a.merge(b, on="trip_id", suffixes=("_o", "_d"))
        j = j[j.seq_d > j.seq_o].sort_values(["arr_s_d", "dep_s_o"])
        if j.empty:
            return ToolResult(None, notes=["no direct trip found"])
        r = j.iloc[0]
        ev = [self.ev("stop_times", r["_line_o"], f"trip {r.trip_id} departs {r.stop_id_o} {r.departure_time_o}"),
              self.ev("stop_times", r["_line_d"], f"trip {r.trip_id} arrives {r.stop_id_d} {r.arrival_time_d}")]
        return ToolResult(int(r.arr_s_d - r.dep_s_o), "s", ev, [f"departs {r.departure_time_o}, arrives {r.arrival_time_d}"],
                          data=j.head(10))

    # ---------------------------------------------------------------- station pathways
    def pathway_graph(self, allowed_modes=None, excluded_modes=()) -> dict:
        pw = self.t("pathways")
        g: dict[str, list] = {}
        skipped = 0
        for r in pw.to_dict("records"):
            mode = int(r["pathway_mode"]) if str(r["pathway_mode"]).strip() else None
            if mode is None or (allowed_modes is not None and mode not in allowed_modes) or mode in excluded_modes:
                continue
            if not str(r["traversal_time"]).strip():
                skipped += 1               # empty numeric field is not zero
                continue
            w = int(float(r["traversal_time"]))
            g.setdefault(r["from_stop_id"], []).append((r["to_stop_id"], w, r["pathway_id"], r["_line"], mode))
            if str(r["is_bidirectional"]).strip() == "1":
                g.setdefault(r["to_stop_id"], []).append((r["from_stop_id"], w, r["pathway_id"], r["_line"], mode))
        g["__skipped_blank_time__"] = skipped
        return g

    def pathway_route(self, from_ids, to_ids, allowed_modes=(1, 5, 6, 7), excluded_modes=()) -> ToolResult:
        """Shortest traversal time through station pathways (Dijkstra). Default = the guide's no-stairs model."""
        g = self.pathway_graph(None if allowed_modes is None else set(allowed_modes), set(excluded_modes))
        skipped = g.pop("__skipped_blank_time__")
        targets = set(np.atleast_1d(to_ids))
        dist, prev = {}, {}
        heap = [(0, s, None) for s in np.atleast_1d(from_ids)]
        while heap:
            d, u, via = heapq.heappop(heap)
            if u in dist:
                continue
            dist[u], prev[u] = d, via
            if u in targets:
                path, node = [], u
                while prev[node] is not None:
                    edge = prev[node]; path.append(edge); node = edge[0]
                path.reverse()
                # edge = (from, to, line, pathway_id, mode, seconds)
                ev = [self.ev("pathways", e[2], f"{e[3]} {PATHWAY_MODES.get(e[4], e[4])} {e[0]}->{e[1]} {e[5]} s")
                      for e in path]
                return ToolResult(d, "s", ev, [f"allowed modes {allowed_modes}", f"excluded {excluded_modes}",
                                               f"{skipped} links with blank traversal_time ignored",
                                               f"{len(path)} links"], data=path)
            for v, w, pid, line, mode in g.get(u, []):  # graph tuple order
                if v not in dist:
                    heapq.heappush(heap, (d + w, v, (u, v, line, pid, mode, w)))
        return ToolResult(None, notes=["no path under the selected modes", f"{skipped} blank-time links ignored"])
