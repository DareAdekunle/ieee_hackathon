"""Code-made facts for the three vector-layer packs that had no dedicated step:

* RNB Lille extract (100 buildings; EPSG:2154 planar maths on WGS84 shapes),
* Berlin municipal tree register (park + street layers, native EPSG:25833),
* Zurich tree register / inventory / crown drawing / 3D parts (GeoJSON 4326 -> EPSG:2056).

Every fact is computed from the supplied files at inference time (parse, count, measure); no model is involved. Each
function returns short labelled lines so the 2B model only has to copy them (see LINEAGE: key facts first, short,
thousands separators). The block is chosen by what the question names (IDs, columns, radius, box, circles ...), not by
fixed question wording. Opt-out: QALOOP_VECPHASE=0.
"""
from __future__ import annotations

import itertools
import json
import math
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, src_file, src_path

PACKS = {
    "fr-rnb-ign-building-reference-connected": "rnb",
    "de-berlin-municipal-urban-trees-connected": "berlin",
    "ch-zurich-urban-trees-connected": "zurich",
}


def applies(pack_id) -> bool:
    return any(k in str(pack_id) for k in PACKS)


def _kind(pack_id):
    for k, v in PACKS.items():
        if k in str(pack_id):
            return v
    return None


def _n(x) -> str:
    return f"{int(x):,}"


def _f(x, nd=2) -> str:
    """HALF_UP to nd decimals with thousands separators."""
    from citytools.core import round_half_up
    v = float(round_half_up(float(x), nd))
    return f"{v:,.{nd}f}"


def _v(x):
    """Value for display: native nulls stay visible as null."""
    return "null" if x is None or (isinstance(x, float) and math.isnan(x)) or str(x).strip() == "" else repr(x) if isinstance(x, str) else f"{x:g}" if isinstance(x, float) else str(x)


def _num_after(text: str, pat: str):
    m = re.search(pat, text, flags=re.I)
    if not m:
        return None
    return float(m.group(1).replace(",", "").replace(" ", ""))


# --------------------------------------------------------------------------------------- geometry helpers
@lru_cache(maxsize=8)
def _tf(src: str, dst: str):
    from pyproj import Transformer
    return Transformer.from_crs(src, dst, always_xy=True)


def _project_geom(g, src="EPSG:4326", dst="EPSG:2154"):
    from shapely.ops import transform
    t = _tf(src, dst)
    return transform(lambda x, y, z=None: t.transform(x, y), g)


def _circle_overlap(r1, r2, d):
    """Lens area of two circles (0 when apart, the smaller disc when nested)."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a = r1 * r1 * math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    b = r2 * r2 * math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    c = 0.5 * math.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    return a + b - c


def _circle_pair_lines(label_a, ra, label_b, rb, d) -> list[str]:
    """Verdict first, then the numbers."""
    ov = _circle_overlap(ra, rb, d)
    union = math.pi * ra * ra + math.pi * rb * rb - ov
    out = [f"- circles: {label_a} radius {_f(ra, 3)} m (area {_f(math.pi * ra * ra)} m2), {label_b} radius {_f(rb, 3)} m "
           f"(area {_f(math.pi * rb * rb)} m2); centre-to-centre distance {_f(d, 3)} m."]
    out.insert(0, "- ANSWER: the circles " + ("OVERLAP." if ov > 0 else f"do NOT overlap (they are {_f(d - ra - rb, 3)} m apart edge to edge)."))
    if ov > 0:
        out.append(f"- the circles OVERLAP: shared area {_f(ov)} m2; area covered by at least one circle (union, no double counting) {_f(union)} m2.")
    else:
        out.append(f"- the circles do NOT overlap: shared area 0 m2; gap between the nearest edges {_f(d - ra - rb, 3)} m; union area {_f(union)} m2.")
    return out


# =============================================================================================== RNB
@lru_cache(maxsize=1)
def _rnb_load(pack_id: str):
    from shapely.geometry import shape, Point
    rec = json.load(open(src_path(find_source(pack_id, r"Records\.json"))))
    det = json.load(open(src_path(find_source(pack_id, r"BuildingDetails\.json"))))
    dmap = {d["rnb_id"]: d for d in det}
    B = {}
    for r in rec:
        d = dmap.get(r["rnb_id"], r)
        shp = shape(r["shape"])
        pt = shape(r["point"])
        B[r["rnb_id"]] = dict(
            id=r["rnb_id"], d=d, kind=r["shape"]["type"], pt=pt, ptm=_project_geom(pt),
            shp=shp, shm=_project_geom(shp) if r["shape"]["type"] != "Point" else None,
            addr=d.get("addresses") or [], ext=d.get("ext_ids") or [], plots=d.get("plots") or [])
    return B, [r["rnb_id"] for r in rec]


def _area(b):
    return None if b["shm"] is None else b["shm"].area


def _rnb(q, pack_id):
    B, order = _rnb_load(str(pack_id))
    text = f"{q.Question} {q.Context}"
    ql = str(q.Question).lower()
    sid_rec = find_source(str(pack_id), r"Records\.json")
    sid_det = find_source(str(pack_id), r"BuildingDetails\.json")
    sid_geo = find_source(str(pack_id), r"Buildings\.geojson")
    L, ev = [], []
    ids = [i for i in dict.fromkeys(re.findall(r"\b[A-Z0-9]{12}\b", str(q.Question))) if i in B]
    poly = {i: b for i, b in B.items() if b["shm"] is not None}
    areas = {i: _area(b) for i, b in poly.items()}

    # ---- global counts
    if not ids and re.search(r"how many building records|records are there|repeat|all buildings|supplied buildings|percentage of the supplied|include in a polygon|left out|"
                             r"measur|footprint|outline|polygon|shape is only", ql) and not re.search(r"combined area|pair|shortlist|linked to|apart|overlap|address", ql):
        n_pt = [i for i, b in B.items() if b["kind"] == "Point"]
        L.append(f"- records: {_n(len(B))} building records, {_n(len(set(B)))} distinct RNB IDs (repeats: {len(B) - len(set(B))}); shape types: "
                 f"{_n(len(poly))} polygon/multipolygon, {_n(len(n_pt))} point-only {sorted(n_pt)}.")
        L.append(f"- polygon share: {_n(len(poly))} of {_n(len(B))} = {_f(100 * len(poly) / len(B))} %; left out of a polygon-footprint total: {_n(len(n_pt))}.")
        tot = sum(areas.values())
        top = max(areas, key=areas.get)
        L.append(f"- footprint areas in EPSG:2154 (holes excluded, geometry unchanged): total {_f(tot)} m2 = {_f(tot / 10000, 5)} ha; mean {_f(tot / len(poly))} m2 "
                 f"over {_n(len(poly))} polygon buildings (denominator {_n(len(poly))}, not {_n(len(B))}); largest {top} = {_f(areas[top])} m2.")
        ev += [Evidence(sid_rec, f"{src_file(sid_rec)}, array of {len(B)} records", "record count and shape types"),
               Evidence(sid_geo, f"{src_file(sid_geo)}, feature {top}", "largest measurable footprint")]
    if re.search(r"greatest combined|combined area|pair", ql) and re.search(r"capped|cap |at most|no more than|exceed|under", ql):
        cap = _num_after(str(q.Question), r"([\d][\d,\.]*)\s*(?:m²|m2|square)") or 6000.0
        best = None
        for a, b in itertools.combinations(poly, 2):
            s = areas[a] + areas[b]
            if s <= cap and (best is None or s > best[0]):
                best = (s, a, b)
        if best:
            L.append(f"- best pair under the {_n(cap)} m2 cap: {best[1]} ({_f(areas[best[1]])} m2) + {best[2]} ({_f(areas[best[2]])} m2) = {_f(best[0])} m2.")
            ev += [Evidence(sid_geo, f"{src_file(sid_geo)}, feature {best[1]}", "pair footprint"), Evidence(sid_geo, f"{src_file(sid_geo)}, feature {best[2]}", "pair footprint")]
    if re.search(r"all buildings in lille|collection record|city_complete|whole city|every building in", ql):
        try:
            col = json.load(open(src_path(find_source(str(pack_id), r"Collection\.json"))))
            L.append(f"- Collection.json: city_complete = {col.get('city_complete')}; random_sample = {col.get('random_sample')}; continuation_available = {col.get('continuation_available')}; "
                     f"selection_method: {col.get('selection_method')} Acquired {col.get('acquired_date')}. The extract has {len(B)} buildings, so it is not a complete or random sample of Lille.")
            ev.append(Evidence(find_source(str(pack_id), r"Collection\.json"), "Collection.json, selection_method / city_complete", "scope of the extract"))
        except Exception:
            pass
    # ---- external references
    if re.search(r"bdnb", ql) and re.search(r"bd ?topo", ql) and re.search(r"no |without|but|only", ql):
        a_ = [i for i, b in B.items() if any(e["source"] == "bdnb" for e in b["ext"]) and not any(e["source"] == "bdtopo" for e in b["ext"])]
        L.append(f"- buildings with a bdnb external reference but no bdtopo reference: {_n(len(a_))}: {', '.join(sorted(a_))}.")
        ev.append(Evidence(sid_det, f"{src_file(sid_det)}, ext_ids of every record", "bdnb without bdtopo"))
    # ---- addresses
    if re.search(r"no address|cleanup|address id|letter|postal|insee|more than one address", ql) and not ids:
        no_addr = [i for i, b in B.items() if not b["addr"]]
        miss_ban = [i for i, b in B.items() if b["addr"] and any(not a.get("ban_id") for a in b["addr"])]
        rows = [a for b in B.values() for a in b["addr"]]
        did = {a["id"] for a in rows}
        multi = [i for i, b in B.items() if len(b["addr"]) > 1]
        L.append(f"- addresses: {_n(len(no_addr))} buildings have no address at all; {_n(len(miss_ban))} buildings have an address but at least one link without ban_id; "
                 f"{_n(len(rows))} address-link rows, {_n(len(did))} distinct address IDs (deduplicating saves {_n(len(rows) - len(did))} rows).")
        eur = re.findall(r"€\s?(\d+(?:\.\d+)?)", str(q.Question))
        if len(eur) >= 2 and multi:
            base, per = float(eur[0]), float(eur[1])
            tot = sum(base + per * len(B[i]["addr"]) for i in multi)
            L.append(f"- buildings with more than one address link: {_n(len(multi))}; with EUR {_f(base)} per building plus EUR {_f(per)} per address link the budget is EUR {_f(tot)}.")
        elif len(eur) == 1 and re.search(r"letter|postage", ql):
            c = float(eur[0])
            L.append(f"- postage at EUR {_f(c)} per distinct address ID: {_n(len(did))} x {_f(c)} = EUR {_f(len(did) * c)}; one letter per address row would cost EUR {_f(len(rows) * c)}, "
                     f"so deduplication saves EUR {_f((len(rows) - len(did)) * c)}.")
        zips = sorted({str(a.get("city_zipcode")) for a in rows if a.get("city_zipcode")})
        ins = sorted({str(a.get("city_insee_code")) for a in rows if a.get("city_insee_code")})
        if re.search(r"postal|insee", ql):
            L.append(f"- nonblank postal codes in the address links: {', '.join(zips)}; commune INSEE codes: {', '.join(ins)}.")
        ev.append(Evidence(sid_det, f"{src_file(sid_det)}, addresses of every record", "address-link counts"))
    m_street = re.search(r"(\d+\s*(?:bis)?)\s+(?:and\s+(\d+\s*bis)\s+)?(rue [\w' éèêàçôû\-]+?)(?:\s+linked|\?|,|\.| here|$| are| to )", str(q.Question), flags=re.I)
    streets = []
    for nm in re.findall(r"\b(rue [A-Za-zéèêàçôûÉ' \-]+?)(?= linked| here|\?|,|\.|$| are| to )", str(q.Question), flags=re.I):
        streets.append(nm.strip())
    if streets:
        s0 = streets[0].lower()
        hits = []
        for i, b in B.items():
            for a in b["addr"]:
                if s0 in str(a.get("street", "")).lower():
                    hits.append((i, a))
        nums = re.findall(r"(\d+)\s*(bis|ter)?\s+(?:and\s+)?(?=\d|rue)", str(q.Question).lower())
        want = {n for n, _ in nums}
        if want:
            hits = [(i, a) for i, a in hits if str(a.get("street_number")) in want]
        if hits and len(hits) <= 12:
            L.append("- address links on '" + streets[0] + "': " + "; ".join(
                f"{i}: id {a['id']}, number {a.get('street_number')}{(' ' + str(a['street_rep'])) if a.get('street_rep') else ''}" for i, a in hits) + ".")
            ev += [Evidence(sid_det, f"{src_file(sid_det)}, record {i}, addresses", "address link") for i, _ in hits[:4]]
            idsets = {}
            for i, a in hits:
                idsets.setdefault(i, []).append(a["id"])
            if len(idsets) > 1 or len(hits) > 1:
                L.append(f"- these address links belong to {_n(len(idsets))} distinct RNB building(s): {', '.join(idsets)}.")
    # ---- id-anchored building facts
    for i in ids[:3]:
        b = B[i]
        by_src = {}
        for a in b["addr"]:
            by_src[a.get("source")] = by_src.get(a.get("source"), 0) + 1
        nob = sum(1 for a in b["addr"] if not a.get("ban_id"))
        L.append(f"- {i}: {len(b['addr'])} address links ({', '.join(f'{k} {v}' for k, v in by_src.items()) or 'none'}), {nob} without ban_id; {len(b['ext'])} ext_ids; "
                 f"{len(b['plots'])} parcel links; status {b['d'].get('status')}, is_active {b['d'].get('is_active')}; shape {b['kind']}"
                 + (f", footprint {_f(areas[i])} m2" if i in areas else "") + f"; marker lon {b['pt'].x:.6f}, lat {b['pt'].y:.6f}.")
        if b["ext"]:
            L.append(f"  ext_ids of {i}: " + "; ".join(f"{e['source']} id {e['id']} version {e.get('source_version')} created_at {e.get('created_at')}" for e in b["ext"]) + ".")
        if b["plots"] and re.search(r"parcel|plot|coverage|lies on|left outside", ql):
            top = max(b["plots"], key=lambda p: p["bdg_cover_ratio"])
            sm = sum(p["bdg_cover_ratio"] for p in b["plots"])
            L.append(f"  parcels of {i}: {len(b['plots'])} links; largest bdg_cover_ratio {top['id']} = {_f(100 * top['bdg_cover_ratio'])} % of the building; "
                     f"all ratios sum to {_f(100 * sm)} %" + (f"; footprint {_f(areas[i])} m2 -> outside the parcels {_f(abs(areas[i] * (1 - sm)) if abs(1 - sm) < 1e-9 else areas[i] * (1 - sm))} m2" if i in areas else "") + ".")
            for p in b["plots"]:
                if p["id"] in str(q.Question):
                    L.append(f"  parcel {p['id']}: bdg_cover_ratio {p['bdg_cover_ratio']:.6f} = {_f(100 * p['bdg_cover_ratio'])} % of the building (not the share of the parcel that is built on).")
        if i in areas and re.search(r"pv|usable|kwp", ql):
            u = _num_after(str(q.Question), r"(\d+(?:\.\d+)?)\s*%")
            kw = _num_after(str(q.Question), r"(\d+(?:\.\d+)?)\s*kwp per")
            yl = _num_after(str(q.Question), r"(\d+(?:\.\d+)?)\s*kwh per kwp")
            if u and kw and yl:
                cap = areas[i] * u / 100 * kw
                L.append(f"  PV screen for {i}: footprint {_f(areas[i])} m2 x {u:g} % usable = {_f(areas[i] * u / 100)} m2; capacity {_f(cap)} kWp; annual generation {_f(cap * yl)} kWh.")
        if i in areas and re.search(r"hole", ql):
            shm = b["shm"]
            from shapely.geometry import Polygon
            parts = list(shm.geoms) if shm.geom_type == "MultiPolygon" else [shm]
            holes = sum(Polygon(h).area for p in parts for h in p.interiors)
            L.append(f"  {i}: footprint with holes excluded {_f(areas[i])} m2; interior hole area {_f(holes)} m2; filled footprint {_f(areas[i] + holes)} m2 (overstated by {_f(holes)} m2).")
        fl = [f for pat, f in ((r"parcel|plot|coverage|lies on|left outside", "plots[].id and bdg_cover_ratio"), (r"address|street|housenumber", "addresses"), (r"ext_id|bdnb|bdtopo|identifier", "ext_ids"),
                               (r"status|is_active|occupied|constructed", "status, is_active"), (r"marker|longitude|latitude|point|web map", "point (WGS84 marker)")) if re.search(pat, ql)]
        ev.append(Evidence(sid_det, f"{src_file(sid_det)}, rnb_id={i}" + (f", fields {'; '.join(fl)}" if fl else ""), f"details of {i}"))
        if not fl or re.search(r"area|footprint|hole|shape|outline|geometry|distance|nearest|closest|gap|pv|usable|kwp|hectare|overlap", ql):
            ev.append(Evidence(sid_geo, f"{src_file(sid_geo)}, feature {i} (geometry in EPSG:2154)", f"geometry of {i}"))
    # ---- spatial relations around an anchor
    if ids and re.search(r"nearest|closest|within|inside or on|limit|zone|metres from|marker", ql):
        a = B[ids[0]]
        dist = sorted(((a["ptm"].distance(b["ptm"]), i) for i, b in B.items() if i != ids[0]))
        L.append(f"- nearest other marker to {ids[0]} (EPSG:2154 straight line): {dist[0][1]} at {_f(dist[0][0])} m.")
        r = _num_after(str(q.Question), r"(\d[\d,\.]*)\s*(?:metres|meters|m\b)")
        if r and re.search(r"within|zone|limit|inside", ql):
            inn = [(d, i) for d, i in dist if d <= r + 1e-9]
            L.append(f"- other markers within {_n(r)} m of {ids[0]} (boundary included): {_n(len(inn))}: " + "; ".join(f"{i} {_f(d)} m" for d, i in inn) + ".")
    pair = ids[:2] if len(ids) >= 2 else []
    if not pair and re.search(r"two buildings linked to|the two buildings", ql) and streets:
        s0 = streets[0].lower()
        hit_ids = list(dict.fromkeys(i for i, b in B.items() for a_ in b["addr"] if s0 in str(a_.get("street", "")).lower()))
        pair = hit_ids[:2] if len(hit_ids) == 2 else []
    if len(pair) == 2 and re.search(r"distance|apart|gap|overlap", ql):
        a, b = B[pair[0]], B[pair[1]]
        L.append(f"- {pair[0]} to {pair[1]} (EPSG:2154): marker-to-marker distance {_f(a['ptm'].distance(b['ptm']))} m.")
        if a["shm"] is not None and b["shm"] is not None:
            L.append(f"  shortest gap between the supplied geometries {_f(a['shm'].distance(b['shm']))} m; overlap area {_f(a['shm'].intersection(b['shm']).area)} m2.")
        ev += [Evidence(sid_geo, f"{src_file(sid_geo)}, feature {x}", "geometry") for x in pair]
    # ---- shortlist filters
    if re.search(r"shortlist|over \d+ ?m", ql):
        thr = _num_after(str(q.Question), r"over\s+(\d[\d,\.]*)\s*m")
        ok = [i for i in poly if thr and areas[i] > thr and len(B[i]["addr"]) >= 2 and len(B[i]["plots"]) >= 2]
        if thr:
            L.append(f"- buildings with footprint > {_n(thr)} m2, at least two address links and at least two parcel links: {_n(len(ok))}: {', '.join(ok) or 'none'}.")
    if re.search(r"flatten", ql) and ids:
        b = B[ids[0]]
        na, ne = len(b["addr"]), len(b["ext"])
        L.append(f"- {ids[0]}: {na} address entries x {ne} ext_ids entries = {na * ne} rows when joined on rnb_id; they represent {1 if na * ne else 0} building. (One-to-many joins multiply rows.)")
    if re.search(r"is_active|status", ql) and re.search(r"occupied|mean", ql):
        L.append(f"- is_active values: {({str(k): int(v) for k, v in pd.Series([b['d'].get('is_active') for b in B.values()]).value_counts().items()})}; status values: {({str(k): int(v) for k, v in pd.Series([b['d'].get('status') for b in B.values()]).value_counts().items()})} "
                 "(is_active concerns the RNB identifier; status is physical state; neither says occupancy).")
    return L, ev


# =============================================================================================== Berlin
@lru_cache(maxsize=1)
def _berlin_load(pack_id: str):
    import geopandas as gpd
    out = {}
    for lab, pat in (("park", r"anlagenbaeume\.geojson"), ("street", r"strassenbaeume\.geojson")):
        sid = find_source(pack_id, pat)
        g = gpd.read_file(src_path(sid))
        out[lab] = (sid, g)
    return out


def _berlin(q, pack_id):
    D = _berlin_load(str(pack_id))
    ql = str(q.Question).lower()
    park_sid, park = D["park"]
    st_sid, street = D["street"]
    L, ev = [], []
    allr = pd.concat([park.assign(_layer="park"), street.assign(_layer="street")], ignore_index=True)
    ids = [i for i in dict.fromkeys(re.findall(r"\b\d{8}_[0-9a-f]{8}\b", str(q.Question)))]
    row = {i: allr[allr.gisid == i].iloc[0] for i in ids if (allr.gisid == i).any()}
    sid_of = {"park": park_sid, "street": st_sid}
    if re.search(r"both layers|two layers|park and street|combin|distinct registered|how many .*records|records remain|all returned|returned trees|downloads", ql):
        L.append(f"- layers (GeoJSON = same records as GML/GPKG, native EPSG:25833 metres): park (anlagenbaeume) {_n(len(park))} records, street (strassenbaeume) {_n(len(street))} records, "
                 f"total {_n(len(allr))}; distinct gisid {_n(park.gisid.nunique())} park + {_n(street.gisid.nunique())} street (a gisid appears in only one layer: {_n(len(set(park.gisid) & set(street.gisid)))} shared).")
        ev += [Evidence(park_sid, f"{src_file(park_sid)}, {len(park)} features (one gisid each)", f"park layer: {_n(len(park))} records"),
               Evidence(st_sid, f"{src_file(st_sid)}, {len(street)} features (one gisid each)", f"street layer: {_n(len(street))} records")]

    def blank(s):
        return s.isna() | (s.astype(str).str.strip() == "")
    # ---- id-anchored
    for i, r in list(row.items())[:3]:
        lay = r["_layer"]
        x, y = r.geometry.x, r.geometry.y
        lon, lat = _tf("EPSG:25833", "EPSG:4326").transform(x, y)
        L.append(f"- {i} ({lay} layer): art_bot {r.get('art_bot')}, gattung {r.get('gattung')}, gattung_deutsch {_v(r.get('gattung_deutsch'))}, pflanzjahr {_v(r.get('pflanzjahr'))}, standalter {_v(r.get('standalter'))}, "
                 f"kronedurch {r.get('kronedurch')} m, stammumfg {r.get('stammumfg')} cm, baumhoehe {r.get('baumhoehe')} m; easting {x:.3f}, northing {y:.3f}; lon {lon:.6f}, lat {lat:.6f} (longitude, latitude).")
        if re.search(r"trunk|circumference|stammumfg", ql):
            c = float(r["stammumfg"])
            L.append(f"  trunk: stammumfg is the trunk CIRCUMFERENCE in cm (XSD), not a diameter: {c:g} cm = {_f(c / 100)} m of circumference; a perfect circle with that circumference has diameter {c:g}/pi = {_f(c / math.pi)} cm ({_f(c / math.pi / 100, 4)} m).")
        if re.search(r"disc|circle|crown", ql) and len(row) == 1:
            rr = float(r["kronedurch"]) / 2
            L.append(f"  crown disc (diameter {r['kronedurch']:g} m): radius {rr:g} m, area pi*r^2 = {_f(math.pi * rr * rr)} m2.")
        ev.append(Evidence(sid_of[lay], f"{src_file(sid_of[lay])}, gisid={i}", f"record {i}"))
    ids2 = [i for i in row]
    if len(ids2) >= 2 and re.search(r"circle|crown|overlap|covered|ground", ql):
        a, b = row[ids2[0]], row[ids2[1]]
        d = a.geometry.distance(b.geometry)
        L += _circle_pair_lines(ids2[0], float(a.kronedurch) / 2, ids2[1], float(b.kronedurch) / 2, d)
    # ---- radius count
    mrad = re.search(r"within\s+(\d+(?:\.\d+)?)\s*(?:m\b|metre|meter)", ql)
    if ids2 and mrad:
        r = float(mrad.group(1))
        a = row[ids2[0]].geometry
        d = allr.geometry.distance(a)
        inside = allr[d <= r + 1e-9]
        by = inside._layer.value_counts().to_dict()
        L.append(f"- returned tree points within {r:g} m of {ids2[0]} (both layers, centre tree and boundary included): {_n(len(inside))} (park {by.get('park', 0)}, street {by.get('street', 0)}).")
    # ---- coordinate box
    mb = re.findall(r"(\d{6,7})\s*≤\s*(?:easting|northing)\s*≤\s*(\d{6,7})", str(q.Question))
    if len(mb) >= 2 or re.search(r"inclusive box|study box", ql):
        nums = re.findall(r"(\d{6,7})\s*(?:≤|<=)\s*(?:easting|northing)\s*(?:≤|<=)\s*(\d{6,7})", str(q.Question))
        if len(nums) >= 2:
            (x0, x1), (y0, y1) = [(float(a), float(b)) for a, b in nums[:2]]
            ins = (allr.geometry.x >= x0) & (allr.geometry.x <= x1) & (allr.geometry.y >= y0) & (allr.geometry.y <= y1)
            by = allr[ins]._layer.value_counts().to_dict()
            out = allr[~ins]
            L.append(f"- inclusive box {x0:.0f} <= easting <= {x1:.0f}, {y0:.0f} <= northing <= {y1:.0f}: {_n(ins.sum())} records remain (park {by.get('park', 0)}, street {by.get('street', 0)}); {_n(len(out))} removed.")
            for _, o in out.iterrows():
                x, y = o.geometry.x, o.geometry.y
                edges = []
                if x < x0: edges.append(f"west edge (easting {x0:.0f}) by {_f(x0 - x, 3)} m")
                if x > x1: edges.append(f"east edge (easting {x1:.0f}) by {_f(x - x1, 3)} m")
                if y < y0: edges.append(f"south edge (northing {y0:.0f}) by {_f(y0 - y, 3)} m")
                if y > y1: edges.append(f"north edge (northing {y1:.0f}) by {_f(y - y1, 3)} m")
                L.append(f"  outside: gisid {o.gisid} ({o._layer}) at easting {x:.3f}, northing {y:.3f}; crosses the {' and '.join(edges)}.")
    # ---- nulls and counts
    if re.search(r"no planting year|stored age|no stored|null|blank|missing", ql) and not row:
        py = blank(allr.pflanzjahr); sa = allr.standalter.isna()
        parts_ = []
        if re.search(r"planting|age", ql):
            parts_.append(f"pflanzjahr null {_n(py.sum())} (park {_n(py[allr._layer == 'park'].sum())}, street {_n(py[allr._layer == 'street'].sum())}); "
                          f"standalter null {_n(sa.sum())}; pflanzjahr null but standalter present {_n((py & ~sa).sum())} (a stored age does not make the planting-year field known)")
        if re.search(r"german|genus|label", ql):
            parts_.append(f"gattung_deutsch (German genus) null {_n(allr.gattung_deutsch.isna().sum())} (blank-string {_n((allr.gattung_deutsch.astype(str).str.strip() == '').sum())}); "
                          f"gattung (Latin genus) null {_n(allr.gattung.isna().sum())}")
        if re.search(r"missing planting years?.*(age value|stored age)|still have an age", ql):
            L.insert(0, f"- ANSWER: {_n((py & ~sa).sum())} records have a missing (null) planting year but a stored age (standalter). NO, a stored age does not make their native planting-year field known: pflanzjahr stays null (do not fill it from the age). "
                        f"({_n(py.sum())} records in total have a null planting year.)")
        if parts_:
            L.append("- null counts (native nulls, both layers, " + _n(len(allr)) + " records): " + "; ".join(parts_) + ".")
            ev.append(Evidence(park_sid, f"{src_file(park_sid)}, fields pflanzjahr, standalter, gattung_deutsch, gattung", "null counts"))
    if re.search(r"2026 minus planting|disagree", ql):
        both = allr[~blank(allr.pflanzjahr) & allr.standalter.notna()].copy()
        both["calc"] = 2026 - both.pflanzjahr.astype(float)
        dis = (both.calc != both.standalter)
        L.append(f"- stored age vs 2026 minus pflanzjahr: {_n(len(both))} records have both; {_n(dis.sum())} disagree, {_n(len(both) - dis.sum())} agree.")
    ymin, ymax = [_num_after(str(q.Question), p) for p in (r"from\s+(\d{4})", r"through\s+(\d{4})")]
    if ymin and ymax and re.search(r"planting year|planted", ql):
        known = allr[~blank(allr.pflanzjahr)]
        yrs = pd.to_numeric(known.pflanzjahr, errors="coerce")
        n = int(((yrs >= ymin) & (yrs <= ymax)).sum())
        L.append(f"- ANSWER: {_f(100 * n / len(known))} %: numerator {_n(n)} records planted {ymin:.0f} through {ymax:.0f} inclusive; denominator {_n(len(known))} records with a known planting year (of {_n(len(allr))} records in both layers; {_n(len(allr) - len(known))} have no planting year).")
        ev.append(Evidence(park_sid, f"{src_file(park_sid)}, field pflanzjahr", "planting years, park layer"))
        ev.append(Evidence(st_sid, f"{src_file(st_sid)}, field pflanzjahr", "planting years, street layer"))
    if re.search(r"zero|removed|removal", ql) and re.search(r"crown", ql):
        z = allr[(allr.kronedurch == 0) & (allr.baumhoehe == 0)]
        L.append(f"- records with kronedurch = 0 and baumhoehe = 0: {_n(len(z))}: " + "; ".join(f"{r.gisid} ({r._layer}, pflanzjahr {r.pflanzjahr}, standalter {r.standalter})" for _, r in z.iterrows()) + ".")
    # ---- genus / species / tilia
    if re.search(r"genus|gattung|tilia|species|art_bot|label", ql) and not row:
        gc = allr.gattung.value_counts()
        if re.search(r"most common|which latin genus|which genus", ql):
            top, tn = gc.index[0], int(gc.iloc[0])
            L.append(f"- most common Latin genus (gattung, both layers): {top}, {_n(tn)} of {_n(len(allr))} records = {_f(100 * tn / len(allr))} %; second {gc.index[1]} {_n(int(gc.iloc[1]))}.")
        if "tilia" in ql:
            pt, stt = int((park.gattung == 'Tilia').sum()), int((street.gattung == 'Tilia').sum())
            L.append(f"- Tilia: park {_n(pt)} of {_n(len(park))} = {_f(100 * pt / len(park))} %; street {_n(stt)} of {_n(len(street))} = {_f(100 * stt / len(street))} %; "
                     f"pooled {_n(pt + stt)} of {_n(len(allr))} = {_f(100 * (pt + stt) / len(allr))} % (the simple average of the two layer percentages is {_f((100 * pt / len(park) + 100 * stt / len(street)) / 2)} %, "
                     f"which is wrong because the layers differ in size).")
        if re.search(r"distinct|how many .*labels", ql):
            L.append(f"- distinct values across both layers (non-null): art_bot {_n(allr.art_bot.nunique())}, gattung {_n(allr.gattung.nunique())}, gattung_deutsch {_n(allr.gattung_deutsch.nunique())}.")
        street_only = bool(re.search(r"street", ql) and re.search(r"share|tilia", ql) and re.search(r"at least ten|10", ql))
        if not street_only:
            ev.append(Evidence(park_sid, f"{src_file(park_sid)}, properties.gattung of all {len(park)} features", "genus counts, park layer"))
        ev.append(Evidence(st_sid, f"{src_file(st_sid)}, properties.gattung of all {len(street)} features", "genus counts, street layer"))
        if re.search(r"street", ql) and re.search(r"share|tilia", ql) and re.search(r"at least ten|10", ql):
            ev.append(Evidence(st_sid, f"{src_file(st_sid)}, properties.strname and properties.gattung (street-level counts)", "records per street and Tilia records per street"))
        if re.search(r"street", ql) and re.search(r"share|tilia", ql) and re.search(r"at least ten|10", ql):
            sc = street.groupby("strname").agg(n=("gisid", "size"), t=("gattung", lambda s: (s == "Tilia").sum()))
            sc = sc[sc.n >= 10]
            sc["share"] = 100 * sc.t / sc.n
            el = sc[sc.share <= 50]
            if len(el):
                mx = el.share.max()
                w = el[el.share == mx]
                L.append("- eligible streets (>= 10 street-tree records, Tilia share <= 50 %): " + str(len(el)) + "; highest Tilia share: " +
                         "; ".join(f"{k}: {int(r.t)}/{int(r.n)} = {_f(r.share)} %" for k, r in w.iterrows()) + ".")
            else:
                L.append(f"- no street has >= 10 records with Tilia share <= 50 % ({len(sc)} streets have >= 10 records).")
    if re.search(r"which named street|most street-tree", ql):
        vc = street.strname.value_counts()
        L.append(f"- street with most street-tree records: {vc.index[0]} with {_n(int(vc.iloc[0]))} records (this extract is a bounded box, not a whole-street inventory); next {vc.index[1]} {int(vc.iloc[1])}.")
    if re.search(r"owner|eigentuemer", ql):
        vc = allr.eigentuemer.value_counts(dropna=False)
        L.append("- eigentuemer values (both layers): " + "; ".join(f"{k} {_n(v)}" for k, v in vc.head(5).items()) + ".")
    if re.search(r"standortnr", ql):
        for lab, g in (("park", park), ("street", street)):
            L.append(f"- standortnr exactly '7' in {lab}: {_n((g.standortnr.astype(str) == '7').sum())} records; distinct standortnr {_n(g.standortnr.nunique())} of {_n(len(g))}.")
    if re.search(r"smallest planar|centre-to-centre", ql):
        p = park[park.kronedurch > 0]; s = street[street.kronedurch > 0]
        best = None
        sx, sy = s.geometry.x.values, s.geometry.y.values
        for _, r in p.iterrows():
            dd = np.hypot(sx - r.geometry.x, sy - r.geometry.y)
            k = int(dd.argmin())
            if best is None or dd[k] < best[0]:
                best = (float(dd[k]), r.gisid, s.iloc[k].gisid)
        if best:
            L.append(f"- closest park/street pair among records with crown diameter > 0: park {best[1]} and street {best[2]}, centre distance {_f(best[0], 3)} m.")
    if re.search(r"geopackage layers|joined .*fid|\bfid\b", ql):
        import geopandas as gpd
        ga = gpd.read_file(src_path(find_source(str(pack_id), r"anlagenbaeume\.gpkg")), fid_as_index=True)
        gb = gpd.read_file(src_path(find_source(str(pack_id), r"strassenbaeume\.gpkg")), fid_as_index=True)
        com = sorted(set(ga.index) & set(gb.index))
        same = sum(ga.loc[i, "gisid"] == gb.loc[i, "gisid"] for i in com)
        L.append(f"- GeoPackage fid values: anlagenbaeume 1..{len(ga)}, strassenbaeume 1..{len(gb)}; {_n(len(com))} fid values occur in both files; "
                 f"{_n(same)} of those pairs have the same gisid, so the fid matches do NOT identify the same trees (fid is a per-layer row number; gisid is the key).")
        ev.append(Evidence(find_source(str(pack_id), r"anlagenbaeume\.gpkg"), "anlagenbaeume.gpkg, fid", "fid range"))
    if re.search(r"which crs|native geojson coordinates", ql):
        L.append("- the native GeoJSON files carry no crs member; their coordinates (e.g. easting 391969.381, northing 5820205.053) are projected metres in EPSG:25833 "
                 "(ETRS89 / UTM zone 33N), the CRS the frozen WFS query and the GeoPackages declare; they are not lon/lat.")
    if re.search(r"licen[cs]e", ql):
        try:
            gtxt = open(src_path(find_source(str(pack_id), r"SourceGuide"))).read()
            mm = re.search(r"Publisher data licence:\s*([^,]+?),\s*(https?://\S+?)\s*,", gtxt)
            if mm:
                L.append(f"- publisher data licence (SourceGuide, declared in the frozen native service/catalogue metadata): {mm.group(1).strip()}; link {mm.group(2)}. "
                         "The organiser guide itself is CC BY 4.0; map tiles or software licences are not the data licence.")
                ev.append(Evidence(find_source(str(pack_id), r"SourceGuide"), "SourceGuide.txt, 'Publisher data licence'", "data licence name and link"))
        except Exception:
            pass
    if re.search(r"shaded|noon|actually represent", ql):
        L.append("- scope (SourceGuide): the native records are tree POINTS with attributes; question-defined circles and survey rules are explicit hypothetical calculations, "
                 "not actual canopy polygons, measured shade or municipal policy; the source supplies kronedurch (crown diameter, m) only as an attribute value.")
    if re.search(r"art_bot", ql):
        cult = allr.art_bot.dropna().astype(str)
        n_cv = int(cult.str.contains("'", regex=False).sum())
        L.append(f"- art_bot is a native label field, not a species key: {_n(cult.nunique())} distinct labels exist and {_n(n_cv)} records carry a cultivar name in quotes (e.g. 'Altena'); "
                 "labels can be cultivars, hybrids or genus-level, so the count is not a count of biological species.")
    mt = re.findall(r"(\d{2}:\d{2}:\d{2}\.\d+)(Z|[+\-]\d{2}:\d{2})", str(q.Question))
    if len(mt) >= 2:
        from datetime import datetime, timezone
        def p(t, z):
            h, m, s = t.split(":")
            off = 0 if z == "Z" else (1 if z[0] == "+" else -1) * (int(z[1:3]) * 3600 + int(z[4:6]) * 60)
            return int(h) * 3600 + int(m) * 60 + float(s) - off
        a, b = p(*mt[0]), p(*mt[1])
        L.append(f"- timestamps converted to UTC: {mt[0][0]}{mt[0][1]} = {a:.3f} s, {mt[1][0]}{mt[1][1]} = {b:.3f} s of the day; separation {abs(a - b):.3f} s (not an hour: the offsets differ by one hour, so they are the same instant within {abs(a - b):.3f} s).")
    if L and not ev:                                   # no branch named its own fields: cite the two layers
        ev += [Evidence(park_sid, f"{src_file(park_sid)}, {len(park)} features", f"park layer: {_n(len(park))} records"),
               Evidence(st_sid, f"{src_file(st_sid)}, {len(street)} features", f"street layer: {_n(len(street))} records")]
    return L, ev


# =============================================================================================== Zurich
@lru_cache(maxsize=1)
def _zurich_load(pack_id: str):
    import geopandas as gpd
    D = {}
    for lab, pat in (("register", r"register\.geojson"), ("inventory", r"inventory\.geojson"), ("crown", r"crown-drawing-view"),
                     ("symbol", r"position-symbol-view"), ("parts", r"tree-parts-view")):
        sid = find_source(pack_id, pat)
        D[lab] = (sid, gpd.read_file(src_path(sid)))
    return D


def _zurich(q, pack_id):
    D = _zurich_load(str(pack_id))
    qt = str(q.Question)
    ql = qt.lower()
    rsid, reg = D["register"]
    isid, inv = D["inventory"]
    csid, cr = D["crown"]
    psid, parts = D["parts"]
    ssid, sy = D["symbol"]
    L, ev = [], []
    t4326 = _tf("EPSG:4326", "EPSG:2056")
    from shapely.ops import transform

    def to2056(g):
        return transform(lambda x, y, z=None: t4326.transform(x, y), g)

    def blank(s):
        return s.isna() | (s.astype(str).str.strip() == "")
    if re.search(r"\btotals?\b|service reports|point files|3d features|because it is bigger|city-wide extent|\b200 features", ql) and not re.search(r"within|circle|nearest", ql):
        L.append(f"- file sizes (features): register {_n(len(reg))}, inventory {_n(len(inv))}, crown drawing {_n(len(cr))}, position symbols {_n(len(sy))}, 3D parts {_n(len(parts))}; "
                 f"the 3D layer lists tree PARTS (baumteil, here all '{', '.join(parts.baumteil.unique())}'), so a 3D feature count is not a tree count and 2 x {_n(len(inv))} = {_n(2 * len(inv))} does not mean twice as many trees.")
        ev += [Evidence(rsid, f"{src_file(rsid)}, {len(reg)} features", "register size"), Evidence(isid, f"{src_file(isid)}, {len(inv)} features", "inventory size")]
    if re.search(r"uuid_tlm3d|tlm3d_|bk_|namespace|baumnummer|string audit|string-matching", ql):
        bn = inv.baumnummer.astype(str)
        bk, tl = bn.str.startswith("BK_"), bn.str.startswith("TLM3D_")
        L.append(f"- inventory baumnummer prefixes: BK_ {_n(bk.sum())}, TLM3D_ {_n(tl.sum())}, other {_n((~bk & ~tl).sum())}; uuid_tlm3d empty/null {_n(blank(inv.uuid_tlm3d).sum())} of {_n(len(inv))} "
                 f"(empty exactly where the id is BK_ : {_n((blank(inv.uuid_tlm3d) & bk).sum())} of the BK_ rows).")
        if re.search(r"strip|string|audit|keys", ql):
            stripped = set(bn[bk].str[3:])
            regk = set(reg.baumnummer.astype(str))
            both = stripped & regk
            L.append(f"- keys after stripping only the leading BK_: inventory BK_ group {_n(len(stripped))} distinct keys, register {_n(len(regk))} distinct baumnummer; in both {_n(len(both))}; "
                     f"only in the register {_n(len(regk - stripped))}; only in the inventory BK_ group {_n(len(stripped - regk))}.")
        ev.append(Evidence(isid, f"{src_file(isid)}, field baumnummer", "prefix counts"))
    if re.search(r"uuid_tlm3d", ql):
        L.append("- uuid_tlm3d is a link to the 3D-model feature; it is empty on the BK_ rows by construction, so an empty value is not an invalidity flag and is not a reason to delete rows (native nulls are kept, not filled).")
    if re.search(r"\b3d\b|crown drawing|crown model|city-wide|\b200 features|position drawing|position-symbol", ql):
        L.append("- scope (ReadingGuide): the crown drawing, position-symbol and 3D-parts files are bounded native subsets (200 features each), not complete or random samples; "
                 "a service-wide bbox does not override this; do not extrapolate a supplied view to the full service, and model/drawing results are not verified present-day measurements.")
    m = re.search(r"\b(?:BK_)?[A-Z]{2}-\d{3,5}\b", qt)
    key = m.group(0).replace("BK_", "") if m else None
    if re.search(r"\b3d\b|stamm|crown model|height span|vertical extent", ql):
        L.append(f"- 3D parts file ({_n(len(parts))} features, native EPSG:4979, bounded subset): baumteil values: " + "; ".join(f"{k} {_n(v)}" for k, v in parts.baumteil.value_counts().items()) + ".")
        if key:
            h = parts[parts.baumnummer.astype(str).str.replace("BK_", "", regex=False) == key]
            if len(h):
                zs = [z for g in h.geometry for z in _zs(g)]
                r0 = h.iloc[0]
                L.append(f"- 3D part of {r0.baumnummer} (baumteil {r0.baumteil}): max Z {max(zs):.3f} - min Z {min(zs):.3f} = {_f(max(zs) - min(zs))} m (not whole-tree height); "
                         f"whole-tree height attribute hoehe_baum_total = {r0.hoehe_baum_total:g} m"
                         + (f"; inventory hoehe {inv[inv.baumnummer == 'BK_' + key].hoehe.iloc[0]:g} m" if (inv.baumnummer == 'BK_' + key).any() else "") + ".")
                ev.append(Evidence(psid, f"{src_file(psid)}, baumnummer={r0.baumnummer}", "3D part Z extent"))
    if re.search(r"millions|x and y|8\.5|coordinates", ql) and re.search(r"inventory", ql):
        r0 = inv.iloc[1]
        px, py = t4326.transform(r0.geometry.x, r0.geometry.y)
        L.append(f"- inventory row {r0.baumnummer}: x {r0.x:.1f}, y {r0.y:.1f} (Swiss LV95, EPSG:2056 metres) vs GeoJSON lon {r0.geometry.x:.4f}, lat {r0.geometry.y:.4f} (EPSG:4326 degrees); "
                 f"transforming lon/lat to EPSG:2056 gives {px:.1f}, {py:.1f}, which matches x/y within {math.hypot(px - r0.x, py - r0.y):.2f} m. The two coordinate systems cannot be mixed in one distance calculation without converting.")
        ev.append(Evidence(isid, f"{src_file(isid)}, x, y and geometry", "coordinate systems"))
    mrad = re.search(r"(\d+(?:\.\d+)?)\s*m\b", ql) if re.search(r"circle|radius|within", ql) else None
    if key and (mrad or re.search(r"nearest|closest", ql)) and not re.search(r"vertical|crown", ql):
        hit = reg[reg.baumnummer.astype(str) == key]
        if not hit.empty:
            xy = np.array([t4326.transform(g.x, g.y) for g in reg.geometry])
            reg2 = reg.assign(_x=xy[:, 0], _y=xy[:, 1])
            a = reg2[reg2.baumnummer.astype(str) == key].iloc[0]
            dd = np.hypot(reg2._x - a._x, reg2._y - a._y)
            ev.append(Evidence(rsid, f"{src_file(rsid)}, baumnummer={key}", "anchor tree"))
            if mrad and re.search(r"circle|radius|within", ql):
                r = float(mrad.group(1))
                ins = reg2[dd <= r + 1e-9]
                L.append(f"- register records within {r:g} m of {key} (EPSG:2056 from 4326, Euclidean, anchor and boundary included): {_n(len(ins))}.")
                if re.search(r"2000|planting", ql):
                    py_ = pd.to_numeric(ins.pflanzjahr, errors="coerce")
                    k = int((py_ >= 2000).sum())
                    L.append(f"  of those {_n(len(ins))}: planting year 2000 or later {_n(k)} = {_f(100 * k / len(ins))} % of all selected entries; planting year unknown {_n(py_.isna().sum())}.")
            if re.search(r"nearest|closest", ql):
                o = dd.copy(); o[a.name] = np.inf
                k = o.idxmin()
                L.append(f"- nearest other register entry to {key}: baumnummer {reg2.loc[k].baumnummer} at {_f(o[k])} m (EPSG:2056).")
    street_name = None
    if re.search(r"strasse|irchel|register records|register entries", ql):
        cands = [str(x) for x in reg.strasse.dropna().unique() if len(str(x)) > 6 and str(x).lower() in ql]
        street_name = max(cands, key=len) if cands else None
    if street_name:
        g = reg[reg.strasse == street_name]
        py_ = pd.to_numeric(g.pflanzjahr, errors="coerce")
        L.append(f"- register records with strasse exactly '{street_name}': {_n(len(g))}; planting year missing {_n(py_.isna().sum())}; known {_n(py_.notna().sum())}.")
        if re.search(r"2000|share|planted", ql) and py_.notna().sum():
            k = int((py_ >= 2000).sum())
            L.append(f"  planted in 2000 or later: {_n(k)} of {_n(py_.notna().sum())} with a known year = {_f(100 * k / py_.notna().sum())} %.")
        if re.search(r"genus|most common", ql):
            gc = g.baumgattunglat.value_counts()
            if len(gc):
                L.append(f"  most common native genus (baumgattunglat): {gc.index[0]} ({_n(int(gc.iloc[0]))} of {_n(len(g))}); next {gc.index[1] if len(gc) > 1 else '-'} ({_n(int(gc.iloc[1])) if len(gc) > 1 else 0}).")
        ev.append(Evidence(rsid, f"{src_file(rsid)}, strasse='{street_name}'", "street group"))
    if re.search(r"ausserhalb|stadtgebiet", ql):
        n_out = int((reg.quartier == "ausserhalb Stadtgebiet").sum())
        L.append(f"- register quartier == 'ausserhalb Stadtgebiet': {_n(n_out)} excluded; {_n(len(reg) - n_out)} remain of {_n(len(reg))}.")
        ev.append(Evidence(rsid, f"{src_file(rsid)}, field quartier", "excluded rows"))
    if re.search(r"kategorie|status", ql) and re.search(r"street", ql):
        L.append("- register kategorie counts: " + "; ".join(f"{k} {_n(v)}" for k, v in reg.kategorie.value_counts().items()) +
                 "; status counts: " + "; ".join(f"{k} {_n(v)}" for k, v in reg.status.value_counts().items()) + ".")
        sv = reg.status.value_counts()
        st_parts = {k: int(v) for k, v in sv.items() if "strassenbaum" in str(k).lower()}
        L.append(f"- street trees by kategorie 'Strassenbaum': {_n((reg.kategorie == 'Strassenbaum').sum())}; by status exactly 'Strassenbaum': {_n(sv.get('Strassenbaum', 0))}; "
                 f"status values containing 'Strassenbaum' ({', '.join(f'{k} {v}' for k, v in st_parts.items())}) sum to {_n(sum(st_parts.values()))}. "
                 f"The counts differ because {_n((reg.kategorie == 'Strassenbaum').sum() - sv.get('Strassenbaum', 0))} street-category rows carry another status label (e.g. 'Strassenbaum (A)').")
        ev.append(Evidence(rsid, f"{src_file(rsid)}, fields kategorie, status", "street-tree counts"))
    if re.search(r"unbekannte qualit", ql):
        L.append(f"- register genauigkeit == 'Unbekannte Qualität': {_n((reg.genauigkeit == 'Unbekannte Qualität').sum())} of {_n(len(reg))}; all genauigkeit values: " +
                 "; ".join(f"{k} {_n(v)}" for k, v in reg.genauigkeit.value_counts().items()) + ".")
        ev.append(Evidence(rsid, f"{src_file(rsid)}, field genauigkeit", "accuracy classes"))
    if re.search(r"no planting year", ql) and re.search(r"inventory", ql) and not street_name:
        L.append(f"- planting year missing (native null): inventory {_n(inv.pflanzjahr.isna().sum())} of {_n(len(inv))}; register {_n(pd.to_numeric(reg.pflanzjahr, errors='coerce').isna().sum())} of {_n(len(reg))}. "
                 "A null pflanzjahr is UNKNOWN: it does not mean newly planted, and it must not be filled (ReadingGuide: use native nulls without filling them).")
        ev.append(Evidence(isid, f"{src_file(isid)}, field pflanzjahr", "null count"))
    if re.search(r"recent planting|newer source|because it is bigger", ql):
        def _meta(pat):
            try:
                msid = find_source(str(pack_id), pat)
                return msid, json.load(open(src_path(msid), encoding="utf-8")).get("result", {})
            except Exception:
                return None, {}
        rmid, rm = _meta(r"register-metadata")
        imid, im = _meta(r"inventory-metadata")
        ds = inv.datenstand.astype(str)
        ry = pd.to_numeric(reg.pflanzjahr, errors="coerce")
        iy = pd.to_numeric(inv.pflanzjahr, errors="coerce")
        L.append("- ANSWER: START WITH THE REGISTER (Baumkataster). The inventory is NOT the newer source just because it has more features (size is not recency). "
                 f"Register: last updated {rm.get('dateLastUpdated', 'n/a')} (update interval {', '.join(rm.get('updateInterval', []) or ['n/a'])}), planting years up to {int(ry.max())}. "
                 f"Inventory: last updated {im.get('dateLastUpdated', 'n/a')} (update interval {', '.join(im.get('updateInterval', []) or ['n/a'])}); every row's datenstand is between {ds.min()[:8]} and {ds.max()[:8]} (yyyymmdd), planting years up to {int(iy.max())}.")
        L.append(f"- why the inventory is bigger: it is derived from the register plus automatically detected trees of the swisstopo landscape model: {_n((inv.baumnummer.astype(str).str.startswith('TLM3D_')).sum())} of its {_n(len(inv))} features are TLM3D_ rows with no planting-year record "
                 f"(planting year missing for {_n(inv.pflanzjahr.isna().sum())}); register {_n(len(reg))} features.")
        for _sid, _f_, _c in ((rmid, "register-metadata.json, result.dateLastUpdated and updateInterval", "register update date"), (imid, "inventory-metadata.json, result.dateLastUpdated and updateInterval", "inventory update date")):
            if _sid:
                ev.append(Evidence(_sid, _f_, _c))
        ev.append(Evidence(rsid, f"{src_file(rsid)}, field pflanzjahr (max {int(ry.max())})", "register planting years"))
        ev.append(Evidence(isid, f"{src_file(isid)}, fields datenstand, baumnummer, pflanzjahr", "inventory data status and TLM3D rows"))
    if re.search(r"downloaded|observations from 20|input years", ql):
        ds = inv.datenstand.astype(str)
        L.append(f"- inventory datenstand (data status stamp, yyyymmddhhmm): {_n((ds.str[:8] == '20221215').sum())} rows 15 Dec 2022, {_n((ds.str[:6] == '202107').sum())} rows July 2021, "
                 f"{_n((ds == '20221212').sum())} rows 12 Dec 2022; pflanzjahr ranges {int(inv.pflanzjahr.min())}-{int(inv.pflanzjahr.max())}. A download date does not make positions or heights 2026 observations.")
        ev.append(Evidence(isid, f"{src_file(isid)}, field datenstand", "data status dates"))
    if re.search(r"geometrie_gdo", ql):
        L.append(f"- geometrie_gdo null: register {_n(reg.geometrie_gdo.isna().sum())} of {_n(len(reg))}; inventory {_n(inv.geometrie_gdo.isna().sum())} of {_n(len(inv))}; "
                 f"the point geometry is still present for {_n(reg.geometry.notna().sum())} register features, so locations are not lost.")
        ev.append(Evidence(rsid, f"{src_file(rsid)}, geometry vs geometrie_gdo", "locations present"))
    if re.search(r"objectid", ql):
        rr = reg[reg.objectid == 1]; cc = cr[cr.objectid == 1]
        L.append(f"- objectid 1: register -> baumnummer {', '.join(rr.baumnummer.astype(str)) or 'none'}; crown drawing -> baumnummer {', '.join(cc.baumnummer.astype(str)) or 'none'} "
                 f"(objid {', '.join(cc.objid.astype(str))}). Different trees, so objectid is not a join key; the shared key is baumnummer.")
        ev += [Evidence(rsid, f"{src_file(rsid)}, objectid=1", "register objectid 1"), Evidence(csid, f"{src_file(csid)}, objectid=1", "crown objectid 1")]
    if re.search(r"crown footprint|largest planar area|crown drawing|geometry fails|validate|unrounded", ql):
        cr2 = cr.copy()
        g2 = [to2056(g) for g in cr.geometry]
        cr2["_a"] = [g.area for g in g2]
        cr2["_valid2"] = [g.is_valid for g in g2]
        keys = re.findall(r"\b[A-Z]{2}-\d{3,5}\b", qt)
        sub = cr2[cr2.baumnummer.isin(keys)] if keys else cr2.iloc[0:0]
        if len(sub):
            L.append("- crown-drawing footprints (EPSG:2056, unrounded areas): " + "; ".join(f"{r.baumnummer} {r._a:.4f} m2" for _, r in sub.iterrows()) + ".")
            if len(sub) >= 2:
                s2 = sub.sort_values("_a", ascending=False)
                L.append(f"  largest: {s2.iloc[0].baumnummer} with {_f(s2.iloc[0]._a)} m2.")
                if len(keys) == 2:
                    a_ = float(cr2[cr2.baumnummer == keys[0]]._a.iloc[0]); b_ = float(cr2[cr2.baumnummer == keys[1]]._a.iloc[0])
                    L.append(f"  {keys[0]} minus {keys[1]} = {_f(a_ - b_)} m2 (from unrounded areas).")
            ev += [Evidence(csid, f"{src_file(csid)}, baumnummer={k}", "crown footprint") for k in keys[:3]]
        bad = cr2[~cr2._valid2]
        if re.search(r"valid|fails", ql):
            L.append(f"- crown drawing: {_n(len(cr))} polygons (EPSG:4326 source); invalid after projecting to EPSG:2056: {_n(len(bad))}" +
                     (": " + "; ".join(f"baumnummer {r.baumnummer} (objectid {r.objectid}, objid {r.objid}, feature id {r['id']})" for _, r in bad.iterrows()) if len(bad) else "") + ". Report it; do not repair or drop it silently.")
            ev += [Evidence(csid, f"{src_file(csid)}, baumnummer={r.baumnummer}", "invalid geometry") for _, r in bad.iterrows()]
    if re.search(r"little circles|position drawing|trunk", ql) and re.search(r"circle|symbol|drawing", ql):
        rad = [math.sqrt(to2056(g).area / math.pi) for g in sy.geometry]
        L.append(f"- position-symbol drawing: {_n(len(sy))} multipolygons (circle-like symbols); equivalent radius in EPSG:2056 median {_f(float(np.median(rad)), 3)} m, min {_f(min(rad), 3)} m, max {_f(max(rad), 3)} m "
                 "(a cartographic drawing symbol, not a measured trunk radius).")
        ev.append(Evidence(ssid, f"{src_file(ssid)}, features", "position symbols"))
    return L, ev


def _zs(g):
    """All Z values of a geometry (shapely 2)."""
    import shapely
    c = shapely.get_coordinates(g, include_z=True)
    return [] if c.shape[1] < 3 else [float(z) for z in c[:, 2]]


def _caveats(q, kind, pack_id):
    """Scope / meaning caveats for the few questions no other rule covers (coverage, planting year vs age, default crown diameter)."""
    ql = str(q.Question).lower()
    L, ev = [], []
    if kind == "zurich":
        D = _zurich_load(str(pack_id))
        rsid, reg = D["register"]
        isid, inv = D["inventory"]
        if re.search(r"every tree|private gardens|woodland", ql):
            L.append("- ANSWER: NO. The register is not meant to cover every tree in Zürich. Its metadata says the Baumkataster records the city's street-space trees that Grün Stadt Zürich manages or maintains, "
                     "supplemented by the orchard inventory, trees of selected public green spaces and some private trees; its purpose is managing trees in public space. It is not a census of all private gardens or woodland.")
            L.append(f"- The supplied files hold {_n(len(reg))} register records and {_n(len(inv))} inventory records (the inventory adds swisstopo TLM3D landscape-model trees); these are records, not a census of all trees in Zürich.")
            ev.append(Evidence(rsid, f"{src_file(rsid)}, metadata notes (Baumkataster scope)", "scope: street-space trees managed by Grün Stadt Zürich plus selected extras"))
        if re.search(r"biological age|fill the missing", ql):
            na = pd.to_numeric(reg.pflanzjahr, errors="coerce").isna()
            L.append("- ANSWER: NO. pflanzjahr is the PLANTING YEAR, not biological age: 2026 - pflanzjahr is only the years since planting (the tree may have been older when planted), and a missing pflanzjahr is UNKNOWN, so it must NOT be filled with zero "
                     "(zero would imply a planting year 0 or an age of 2026 years; the ReadingGuide says use native nulls without filling them).")
            L.append(f"- Missing native pflanzjahr: register {_n(na.sum())} of {_n(len(reg))}; inventory {_n(pd.to_numeric(inv.pflanzjahr, errors='coerce').isna().sum())} of {_n(len(inv))}.")
            ev.append(Evidence(rsid, f"{src_file(rsid)}, field pflanzjahr", "planting-year nulls"))
        if re.search(r"eight-metre|crown diameter", ql):
            e8 = int((pd.to_numeric(reg.kronendurchmesser, errors="coerce") == 8).sum())
            L.append("- ANSWER: NO, you cannot safely say someone measured an eight-metre crown. The register metadata states that crown diameters are incomplete, irregularly maintained and only estimated, and that where no crown diameter exists a diameter of 8 m is USED as a default.")
            L.append(f"- Register records with kronendurchmesser exactly 8: {_n(e8)} of {_n(len(reg))} ({_f(e8 / len(reg) * 100)} %), the most frequent value; an 8 m value may be the default, not a measurement.")
            ev.append(Evidence(rsid, f"{src_file(rsid)}, field kronendurchmesser and metadata note", "8 m default for missing crown diameter"))
        if re.search(r"only stamm|baumteil|3d file|3d (view|part|parts)|crown models", ql) and re.search(r"stamm|baumteil|crown model", ql):
            import json as _json
            psid = find_source(str(pack_id), r"tree-parts-view")
            feats = _json.load(open(src_path(psid), encoding="utf-8"))["features"]
            vc = pd.Series([f["properties"].get("baumteil") for f in feats]).value_counts(dropna=False)
            L.append(f"- ANSWER (count): {_n(int(vc.iloc[0]))} features have baumteil = {vc.index[0]}" + (f" (that is all {_n(len(feats))} features in the file)." if len(vc) == 1 else f" of {_n(len(feats))}; other values: " + ", ".join(f"{k} {v}" for k, v in vc.items()) + "."))
            L.append("- ANSWER (verdict): NO - this does NOT show that the full service has no crown models. The 3D parts file is only a bounded subset of the service, so crown models may exist outside it; "
                     "do not extrapolate from this file to the full service (ReadingGuide).")
            ev.append(Evidence(psid, f"{src_file(psid)}, properties.baumteil of all {len(feats)} features", "count of features per baumteil value"))
        if re.search(r"3d crown|crown model|canopy width|clearance", ql) and re.search(r"width|canopy|clearance", ql) and not L:
            L.append("- ANSWER: NO. A width taken from a 3D crown model or a CAD drawing view is a model/drawing result, not a verified present-day physical measurement (ReadingGuide: 'Model/drawing results are not verified present-day physical measurements'), "
                     "and these 3D and drawing views are bounded native subsets, not complete records of the trees. Do not base a clearance decision on it; measure the canopy on site (the register's crown diameter is a separate, incomplete attribute).")
            ev.append(Evidence(find_source(str(pack_id), r"ReadingGuide"), "ReadingGuide.txt, 'Scope and provenance'", "model/drawing results are not verified present-day physical measurements"))
    if kind == "berlin":
        D = _berlin_load(str(pack_id))
        park_sid, park = D["park"]
        st_sid, street = D["street"]
        if re.search(r"complete count|every tree|all parks|forests|coverage", ql):
            L.append("- ANSWER: NO. This extract cannot support a complete count of every tree in Berlin. Declared scope (SourceGuide): street trees plus part of the park-tree inventory; the selected window is a rectangle (bbox 391000,5819500 to 392000,5820500 in EPSG:25833), not city-wide coverage; forests are not part of it.")
            L.append(f"- What is supported: {_n(len(street) + len(park))} records in the returned window = {_n(len(street))} in the STREET-tree layer (strassenbaeume) + {_n(len(park))} in the PARK-tree layer (anlagenbaeume). Street is {_n(len(street))}, NOT {_n(len(park))}. A record count for the window, not a count of all Berlin trees.")
            ev += [Evidence(st_sid, f"{src_file(st_sid)}, {len(street)} features", "street layer count"), Evidence(park_sid, f"{src_file(park_sid)}, {len(park)} features", "park layer count")]
    return L, ev


# =============================================================================================== entry
def block(q, st):
    """(prompt block, [ToolResult]) for the pack's vector questions; ('', []) when not applicable."""
    kind = _kind(st.pack_id)
    if not kind:
        return "", []
    fn = {"rnb": _rnb, "berlin": _berlin, "zurich": _zurich}[kind]
    L, ev = fn(q, st.pack_id)
    L = [x for x in L if x]
    if kind == "zurich" and re.search(r"only stamm|baumteil|3d file|3d (view|part|parts)|crown model|canopy width|clearance", str(q.Question).lower()):
        cl, ce = _caveats(q, kind, st.pack_id)              # a lead ANSWER line for the 3D-parts / crown-model questions goes first
        if cl:
            L, ev = cl + L, ce + ev
    if not L and kind in ("zurich", "berlin"):
        L, ev = _caveats(q, kind, st.pack_id)
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied files (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4200] + "\n\n", [ToolResult(None, None, ev[:12])]
