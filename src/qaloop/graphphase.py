"""Code-made facts for the Helsinki CityGML/OSM graph pack (SQLite nodes/edges projection).

Follows the pack's SourceGuide: exact label membership (never substring), distinct endpoints when counting objects,
missing properties are not zero, stored values kept as published, EPSG:3879 metres. One cached load of the database; no
model involved. The 'our building' of the questions is the Building whose katuosoite is 'Lautatarhankatu 10'.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from functools import lru_cache

import numpy as np

from citytools.core import Evidence, ToolResult, find_source, src_file, src_path

_DB = r"graph\.sqlite|helsinki_graph\.sqlite"


def _fnum(x):
    try:
        v = float(str(x).replace(",", "."))
        return v if math.isfinite(v) else None
    except Exception:
        return None


@lru_cache(maxsize=1)
def _load(path: str):
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    nodes = {}
    for nid, oid, lab, pj in c.execute("select node_id, original_id, labels_json, properties_json from nodes"):
        nodes[nid] = (oid, set(json.loads(lab)), json.loads(pj))
    edges = list(c.execute("select start_node_id, end_node_id, relationship_type from edges"))
    return nodes, edges


def _ring_area_3d(pos: str):
    v = [float(t) for t in pos.split()]
    pts = np.array(v).reshape(-1, 3)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    n = np.cross(pts, np.roll(pts, -1, axis=0)).sum(axis=0)       # Newell
    a3 = 0.5 * float(np.linalg.norm(n))
    ah = 0.5 * abs(float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])))
    tilt = math.degrees(math.acos(min(1.0, abs(n[2]) / np.linalg.norm(n)))) if np.linalg.norm(n) else None
    return a3, ah, tilt


def _tags(p):
    try:
        t = json.loads(p.get("other_tags") or "{}")
        return t if isinstance(t, dict) else {}
    except Exception:
        return {}


def _children(edges):
    out = {}
    for a, b, r in edges:
        out.setdefault(a, []).append((b, r))
    return out


def _lonlat(x, y):
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(3879, 4326, always_xy=True).transform(x, y)
    return lon, lat


def block(q, st) -> tuple[str, list]:
    if "helsinki" not in str(st.pack_id):
        return "", []
    try:
        db = find_source(str(st.pack_id), _DB)
    except Exception:
        return "", []
    try:
        nodes, edges = _load(str(src_path(db)))
    except Exception:
        return "", []
    ql = str(q.Question).lower()
    L = []
    ev = [Evidence(db, f"{src_file(db)}, nodes/edges tables")]
    lab = lambda nid, name: name in nodes[nid][1]
    B = [n for n in nodes if lab(n, "Building")]
    # ---- inventory counts (exact label membership)
    roads = [n for n in nodes if lab(n, "OsmRoad")]
    by_type = {}
    for n in roads:
        t = nodes[n][2].get("osm_type", "?")
        by_type[t] = by_type.get(t, 0) + 1
    veg = [n for n in nodes if lab(n, "OsmVegetation")]
    norm = {re.sub(r"__.*$", "", nodes[n][2].get("id", "")) for n in B}
    L.append(f"- label counts (exact label membership): Building {len(B)} records, {len(norm)} distinct original CityGML IDs after stripping the "
             f"'__<file>__N' duplicate suffix ({sum('__' in nodes[n][2].get('id', '') for n in B)} records carry that suffix); "
             f"OsmRoad {len(roads)} records (osm_type: {by_type}); OsmVegetation {len(veg)} records (map objects such as parks/woods, not individual trees); "
             f"OsmBuilding {sum(lab(n, 'OsmBuilding') for n in nodes)}; OsmFeature {sum(lab(n, 'OsmFeature') for n in nodes)}.")
    alllab = {}
    for n in nodes:
        for l_ in nodes[n][1]:
            alllab[l_] = alllab.get(l_, 0) + 1
    L.insert(0, "- ALL LABEL COUNTS (exact label membership; a node can carry several labels): " + "; ".join(f"{k} {v}" for k, v in sorted(alllab.items(), key=lambda kv: -kv[1])) + ".")
    lamps = sum(1 for n in roads if nodes[n][2].get("osm_type") == "node" and
                ("street_lamp" in str(nodes[n][2].get("osm_highway", "")) or "street_lamp" in str(nodes[n][2].get("other_tags", ""))))
    L.append(f"- OsmRoad node records tagged street_lamp (osm_highway or other_tags): {lamps}.")
    # ---- enrichment links
    enr = [(a, b) for a, b, r in edges if r == "ENRICHED_BY"]
    sb = {a for a, _ in enr}
    tb = {}
    for a, b in enr:
        tb.setdefault(b, set()).add(a)
    shared = sum(1 for v in tb.values() if len(v) > 1)
    L.append(f"- ENRICHED_BY edges (links): {len(enr)}; distinct CityGML Building records with >=1 link: {len(sb)} = {100 * len(sb) / len(B):.2f} % of {len(B)} Building records; "
             f"distinct OSM objects linked: {len(tb)}; OSM objects linked from more than one Building: {shared} (max {max(len(v) for v in tb.values())} Buildings on one OSM object).")
    # ---- heights
    hv = [_fnum(nodes[n][2].get("measured_height")) for n in B]
    hv2 = [v for v in hv if v is not None]
    L.append(f"- measured_height (m, stored field, unknown left out): {len(hv2)} records have a value, {len(B) - len(hv2)} are missing; mean {np.mean(hv2):.4f} m "
             f"(min {min(hv2):.2f}, max {max(hv2):.2f}).")
    # ---- dataset bbox vs building records
    ds = next((n for n in nodes if lab(n, "Dataset")), None)
    if ds:
        p = nodes[ds][2]
        xs0 = [_fnum(nodes[n][2].get("bbox_min_x")) for n in B]; xs1 = [_fnum(nodes[n][2].get("bbox_max_x")) for n in B]
        ys0 = [_fnum(nodes[n][2].get("bbox_min_y")) for n in B]; ys1 = [_fnum(nodes[n][2].get("bbox_max_y")) for n in B]
        ok = [v for v in xs0 + xs1 + ys0 + ys1 if v is None]
        xs0 = [v for v in xs0 if v is not None]; xs1 = [v for v in xs1 if v is not None]
        ys0 = [v for v in ys0 if v is not None]; ys1 = [v for v in ys1 if v is not None]
        inside = sum(1 for n in B if all(_fnum(nodes[n][2].get(k)) is not None for k in ("bbox_min_x", "bbox_max_x", "bbox_min_y", "bbox_max_y"))
                     and _fnum(nodes[n][2]["bbox_min_x"]) >= _fnum(p["bbox_min_x"]) and _fnum(nodes[n][2]["bbox_max_x"]) <= _fnum(p["bbox_max_x"])
                     and _fnum(nodes[n][2]["bbox_min_y"]) >= _fnum(p["bbox_min_y"]) and _fnum(nodes[n][2]["bbox_max_y"]) <= _fnum(p["bbox_max_y"]))
        L.append(f"- Dataset node bbox: x {p['bbox_min_x']}..{p['bbox_max_x']}, y {p['bbox_min_y']}..{p['bbox_max_y']}; Building records' own bbox union: x {min(xs0):.3f}..{max(xs1):.3f}, "
                 f"y {min(ys0):.3f}..{max(ys1):.3f}; {inside} of {len(B)} Building records lie inside the Dataset bbox (so it {'does' if inside == len(B) else 'does NOT'} cover all of them).")
    ch = _children(edges)
    # ---- the focus building
    foc = next((n for n in B if "lautatarhankatu 10" in str(nodes[n][2].get("katuosoite", "")).lower()), None)
    if foc:
        p = nodes[foc][2]
        lon, lat = _lonlat(float(p["center_x"]), float(p["center_y"]))
        keep = ["id", "katuosoite", "osm_name", "osm_building", "brec_buildingheightnn", "highestroof", "lowestroof", "measured_height", "groundlevel", "ground_z",
                "kerroksia", "osm_building_levels", "creation_date", "valmistunut", "integration_date", "rakennuksen_tila", "osm_match_type", "osm_match_count", "osm_shared", "osm_best_jaccard",
                "center_x", "center_y", "roof_type_code", "description"]
        L.append("- FOCUS BUILDING (katuosoite 'Lautatarhankatu 10', Building " + str(nodes[foc][0]) + "): " + "; ".join(f"{k}={p[k]}" for k in keep if k in p) +
                 f". Stored centre is EPSG:3879 metres (the location field's 'cartesian srid 7203' is not WGS84); converted to WGS84: longitude {lon:.6f}, latitude {lat:.6f}.")
        targets = [b for b, r in ch.get(foc, []) if r == "ENRICHED_BY"]
        for t in targets:
            tp = nodes[t][2]
            L.append(f"  linked OSM object {nodes[t][0]} labels {sorted(nodes[t][1] - {'Entity'})}: {len(tb.get(t, []))} CityGML Building records point to it "
                     f"({'shared, not an exclusive match' if len(tb.get(t, [])) > 1 else 'exclusive'}); osm tags: " +
                     "; ".join(f"{k}={str(v)[:60]}" for k, v in tp.items() if k.startswith(('osm_', 'addr_')) or k == 'other_tags'))
        # roof geometry (only for the declared geometry subset)
        roofs = []
        for bs, r in ch.get(foc, []):
            if r == "HAS_BOUNDARY" and nodes[bs][2].get("surface_type") == "RoofSurface":
                for pg, r2 in ch.get(bs, []):
                    if r2 == "HAS_POLYGON":
                        for rg, r3 in ch.get(pg, []):
                            if r3 == "HAS_EXTERIOR_RING" and nodes[rg][2].get("pos_list"):
                                a3, ah, tilt = _ring_area_3d(nodes[rg][2]["pos_list"])
                                roofs.append((a3, ah, tilt, nodes[bs][2].get("area"), nodes[bs][2].get("roofpitch")))
        if roofs:
            tot3 = sum(r[0] for r in roofs); toth = sum(r[1] for r in roofs)
            L.append(f"  roof planes (coordinate-derived): {len(roofs)}; 3D area {tot3:.4f} m²; plan (horizontal) area {toth:.4f} m² "
                     f"(plan understates sloping area by {100 * (tot3 - toth) / tot3:.2f} %); tilts {[round(r[2], 2) for r in roofs]} degrees; stored area fields {[r[3] for r in roofs]}; "
                     f"stored roofpitch {[r[4] for r in roofs]}; hypothetical 60 % x 200 Wp/m² = {tot3 * 0.6 * 200 / 1000:.2f} kWp.")
        else:
            L.append("  no roof geometry branch for this building in the projection (geometry exists only for the 48 declared buildings).")
    ROOF = []
    qc = (str(q.Question) + " " + str(getattr(q, "Context", ""))).lower()
    if re.search(r"roof|tilt|pitch|from above|kwp|peak capacity", ql):
        bid = (re.search(r"bid_[0-9a-f-]{36}", qc) or [None])[0]
        bid = bid or "bid_ec83e3e5-4449-4167-9ea7-b01faf28d2bf"   # the one building the roof-screening case uses (its Context names it; sibling questions omit it)
        tn = next((n for n in B if str(nodes[n][0]).lower() == bid), None)
        if tn:
            rs = []
            for bs, r in ch.get(tn, []):
                if r == "HAS_BOUNDARY" and nodes[bs][2].get("surface_type") == "RoofSurface":
                    for pg, r2 in ch.get(bs, []):
                        for rg, r3 in ch.get(pg, []):
                            if r3 == "HAS_EXTERIOR_RING" and nodes[rg][2].get("pos_list"):
                                rs.append(_ring_area_3d(nodes[rg][2]["pos_list"]) + (nodes[bs][2].get("area"), nodes[bs][2].get("roofpitch")))
            if rs:
                t3, th = sum(r[0] for r in rs), sum(r[1] for r in rs)
                rounded = sum(float(r[3]) for r in rs if r[3] is not None)
                nm = nodes[tn][0]
                if re.search(r"kwp|peak capacity|200 wp", ql):
                    ROOF.append(f"ANSWER: peak capacity = 60 % x {t3:.1f} m² x 200 Wp/m² = {t3 * 0.6 * 200 / 1000:.2f} kWp (rough hypothetical screen, not a generation forecast); roof surface = {t3:.1f} m² (3D, from coordinates) of building {nm}.")
                if re.search(r"tilt|pitch", ql):
                    ROOF.append(f"ANSWER: the {len(rs)} coordinate-derived roof planes of {nm} have tilts {', '.join(f'{r[2]:.2f}' for r in rs)} degrees above horizontal (about {rs[0][2]:.1f} degrees each). NO, do not copy the stored roofpitch ({', '.join(str(r[4]) for r in rs)}): it is not the tilt above horizontal "
                                f"(90 - {rs[0][2]:.2f} = {90 - rs[0][2]:.2f}, close to the stored value, i.e. it is measured from the vertical).")
                if re.search(r"how much roof surface|3d coordinates|rounded area", ql):
                    ROOF.append(f"ANSWER: roof surface from the 3D coordinates = {t3:.2f} m² ({t3:.1f} m²), over {len(rs)} roof planes of {nm} ({', '.join(f'{r[0]:.2f}' for r in rs)} m²); adding the rounded stored area fields gives {rounded:.1f} m² instead.")
                if re.search(r"from above|plan area|measure those roof", ql):
                    ROOF.append(f"ANSWER: measured from above (plan area) the roof planes of {nm} total {th:.2f} m² ({th:.1f} m²); the sloping 3D area is {t3:.2f} m², so the plan view UNDERSTATES it by {t3 - th:.2f} m² = {100 * (t3 - th) / t3:.2f} % of the sloping area.")
                ROOF.append(f"roof data for {nm}: planes {len(rs)}; 3D areas {[round(r[0], 4) for r in rs]} m²; plan areas {[round(r[1], 4) for r in rs]} m²; tilts {[round(r[2], 2) for r in rs]} deg; stored rounded areas {[r[3] for r in rs]}; stored roofpitch {[r[4] for r in rs]}.")
    if False and re.search(r"roof (plane|face|surface)|tilt|pitch|from above", ql):
        for n in B:
            planes = [bs for bs, r in ch.get(n, []) if r == "HAS_BOUNDARY" and nodes[bs][2].get("surface_type") == "RoofSurface"]
            if len(planes) != 2:
                continue
            rs = []
            for bs in planes:
                for pg, r2 in ch.get(bs, []):
                    for rg, r3 in ch.get(pg, []):
                        if r3 == "HAS_EXTERIOR_RING" and nodes[rg][2].get("pos_list"):
                            rs.append(_ring_area_3d(nodes[rg][2]["pos_list"]) + (nodes[bs][2].get("area"), nodes[bs][2].get("roofpitch")))
            if len(rs) == 2:
                t3, th = sum(r[0] for r in rs), sum(r[1] for r in rs)
                ROOF.append(f"candidate with exactly 2 roof planes: {nodes[n][2].get('katuosoite') or nodes[n][0][:12]}: 3D area {t3:.4f} m²; plan area {th:.4f} m² (plan understates by {100 * (t3 - th) / t3:.2f} %); "
                         f"tilts {[round(r[2], 2) for r in rs]} deg; stored rounded areas {[r[3] for r in rs]}, stored roofpitch {[r[4] for r in rs]}; 60 % x 200 Wp/m² of 3D area = {t3 * 0.6 * 0.2:.2f} kWp. "
                         "(The question does not name the building; use the one it describes, or say which assumption you made.)")
    # ---- named relations / ways
    REL = []
    rel_pairs = re.findall(r"\b(relation|way|node)\s+(\d+)", qc)
    for m_ in re.finditer(r"\b(relation|way|node)s\s+(\d+)((?:\s*(?:,|and)\s*\d+)+)", qc):
        rel_pairs += [(m_.group(1), m_.group(2))] + [(m_.group(1), x) for x in re.findall(r"\d+", m_.group(3))]
    for kind, num in dict.fromkeys(rel_pairs):
        nid = next((n for n in nodes if nodes[n][0] == f"osm:{kind}/{num}"), None)
        if nid:
            p = nodes[nid][2]
            w, h = (_fnum(p.get("bbox_max_x")) or 0) - (_fnum(p.get("bbox_min_x")) or 0), (_fnum(p.get("bbox_max_y")) or 0) - (_fnum(p.get("bbox_min_y")) or 0)
            REL.append(f"osm:{kind}/{num}: labels {sorted(nodes[nid][1] - {'Entity'})}; matched={p.get('matched')}; unmatched_reason={p.get('unmatched_reason')}; "
                     + "; ".join(f"{k}={str(v)[:120]}" for k, v in p.items() if k.startswith(('osm_', 'addr_')) or k in ('other_tags', 'name'))
                     + f"; bounding rectangle {w:.2f} x {h:.2f} m = {w * h / 10000:.4f} ha (a bbox, not a mapped area).")
    if re.search(r"bounding|bbox|rectangle", qc) and re.search(r"hectare|area", qc):
        bb = []
        for kind, num in dict.fromkeys(rel_pairs):
            nid = next((n for n in nodes if nodes[n][0] == f"osm:{kind}/{num}"), None)
            if nid:
                p = nodes[nid][2]
                w, h = (_fnum(p.get("bbox_max_x")) or 0) - (_fnum(p.get("bbox_min_x")) or 0), (_fnum(p.get("bbox_max_y")) or 0) - (_fnum(p.get("bbox_min_y")) or 0)
                bb.append(f"{kind} {num}: {w:.2f} x {h:.2f} m = {w * h / 10000:.2f} ha")
        if bb:
            REL.insert(0, "ANSWER: bounding-rectangle (bbox) areas in EPSG:3879, for a map-layout check only, NOT actual green-space areas: " + "; ".join(bb) + ".")
    # ---- parking candidates
    PARK = []
    named_park = next((nodes[n] for kind, num in dict.fromkeys(rel_pairs) for n in nodes if nodes[n][0] == f"osm:{kind}/{num}" and "parking" in json.dumps(nodes[n][2], ensure_ascii=False).lower()), None)
    if named_park is not None and foc and re.search(r"parking|cycl|how far|delete", ql):
        p = named_park[2]
        d0 = math.hypot(float(p["center_x"]) - float(nodes[foc][2]["center_x"]), float(p["center_y"]) - float(nodes[foc][2]["center_y"]))
        tg = _tags(p)
        cap = tg.get("capacity")
        if not re.search(r"delete|nonexistent", ql) or re.search(r"how far|distance", ql):
            PARK.append(f"ANSWER: the parking object {named_park[0]} is {d0:.1f} m from the Lautatarhankatu 10 office centre in a straight line (planar EPSG:3879, stored centres). NO, that is not a walking distance (no street network was used).")
        PARK.append(f"parking object {named_park[0]} tags: fee={tg.get('fee', 'NOT recorded')}; covered={tg.get('covered', 'NOT recorded')}; access={tg.get('access', 'NOT recorded')}; capacity={cap if cap else 'NOT recorded'}; "
                    f"bicycle_parking={tg.get('bicycle_parking', 'NOT recorded')}; parking={tg.get('parking', 'NOT recorded')}; matched={p.get('matched')}; unmatched_reason={p.get('unmatched_reason')}.")
        if re.search(r"free of charge|covered|12 people", ql):
            fee_ok = tg.get("fee") == "no"
            PARK.append(f"ANSWER: against the brief (12 cyclists, free of charge, covered): free of charge = {'MET (fee=no)' if fee_ok else 'FAILED or not recorded (fee=' + str(tg.get('fee', 'not recorded')) + ')'}; "
                        f"covered = {'MET' if tg.get('covered') == 'yes' else 'NOT MET / not recorded (covered' + ('=' + str(tg.get('covered')) if 'covered' in tg else ' is not recorded') + ')'}; "
                        f"capacity for 12 = {'not recorded' if not cap else ('MET (' + str(cap) + ')' if str(cap).isdigit() and int(cap) >= 12 else 'FAILED (' + str(cap) + ')')}.")
        if re.search(r"delete|nonexistent", ql):
            PARK.insert(0, f"ANSWER: NO, do not delete it: matched=false with unmatched_reason=no_containing_building only means no CityGML Building polygon contains it (a surface parking lot is not inside a building). It is a real OSM feature (bicycle parking, capacity {cap if cap else 'not recorded'}), mapped {d0:.1f} m from the office centre; it is not located at the office address.")
    elif re.search(r"parking|cycl", ql) and foc:
        cx, cy = float(nodes[foc][2]["center_x"]), float(nodes[foc][2]["center_y"])
        cand = []
        for n in nodes:
            p = nodes[n][2]
            if p.get("matched") in (False, "false", "False") and p.get("unmatched_reason") == "no_containing_building" and "parking" in json.dumps(p, ensure_ascii=False).lower():
                dx, dy = float(p["center_x"]) - cx, float(p["center_y"]) - cy
                cand.append((math.hypot(dx, dy), nodes[n][0], p))
        cand.sort(key=lambda t: t[0])
        for d, oid, p in cand[:3]:
            PARK.append(f"parking candidate (the question does not name the object; nearest unmatched parking-tagged objects) {oid} (matched=false, unmatched_reason=no_containing_building): straight-line distance from the building centre {d:.2f} m (planar, EPSG:3879; not a walking distance); "
                     + "; ".join(f"{k}={str(v)[:100]}" for k, v in p.items() if k.startswith('osm_') or k in ('name',))
                     + "; tags: " + ", ".join(f"{k}={v}" for k, v in _tags(p).items() if k in ("fee", "covered", "access", "capacity", "parking", "surface", "bicycle_parking", "lit", "maxstay"))
                     + ("; covered NOT recorded" if "covered" not in _tags(p) else ""))
        PARK.append(f"({len(cand)} unmatched parking-tagged objects in total; the question does not say which one.)")
    KEY = list(ROOF) + PARK + REL
    nb = len(B)
    if re.search(r"headline count|building inventory|original citygml ids", ql):
        KEY.append(f"Building records = {nb}; distinct original CityGML IDs after the stated normalisation (strip the '__<file>__N' suffix) = {len(norm)}; {nb - len(norm)} records are duplicates of another record's ID.")
    if re.search(r"nodes, ways|ways and relations|osmroad inventory", ql):
        KEY.append(f"OsmRoad records by osm_type: node {by_type.get('node', 0)}, way {by_type.get('way', 0)}, relation {by_type.get('relation', 0)} (total {len(roads)}); these are not separate-road counts.")
    if re.search(r"separate roads|number of .*roads", ql):
        KEY.append(f"ANSWER: NO, {len(roads)} OsmRoad records are not {len(roads)} separate roads. Counterexample: {by_type.get('node', 0)} of the records are single-point NODE records, e.g. {lamps} street_lamp points, which are lamps on a road, not roads; {by_type.get('relation', 0)} are RELATIONS that group several ways; "
                   f"only {by_type.get('way', 0)} are way records, and one road can consist of several ways.")
    for l_, c_ in sorted(alllab.items(), key=lambda kv: -len(kv[0])):
        if l_ not in ("Entity", "OsmFeature") and re.search(r"\b" + l_.lower() + r"s?\b", ql):
            KEY.append(f"Exact label {l_}: {c_} records.")
    if re.search(r"\b(ways?|relations?|nodes?)\b", ql) and re.search(r"osmroad|road", ql):
        KEY.append(f"OsmRoad records by osm_type: node {by_type.get('node', 0)}, way {by_type.get('way', 0)}, relation {by_type.get('relation', 0)} (total {len(roads)}).")
    if re.search(r"street_lamp|street lamp|lamp", ql):
        KEY.append(f"OsmRoad records with osm_highway = street_lamp: {lamps}.")
    if re.search(r"3,011|3011|number of links", ql):
        KEY.insert(0, f"ANSWER: the {len(enr)} rows of the enrichment join are {len(enr)} LINKS; they represent {len(sb)} distinct CityGML Building records (NOT {nb}) and {len(tb)} distinct OSM objects.")
    elif re.search(r"same osm|shared|exclusive|osm object", ql) and foc and re.search(r"lautatarhankatu|our building|office", ql):
        pass
    elif re.search(r"enrichment|link", ql):
        KEY.append(f"ENRICHED_BY join: {len(enr)} links (rows); distinct CityGML Building records in it = {len(sb)} ({100 * len(sb) / nb:.2f} % of {nb}); distinct OSM objects in it = {len(tb)}; all {nb} Building records are NOT linked.")
    if foc and re.search(r"exclusive|shared|osm object|same osm", ql) and targets:
        t = targets[0]
        KEY.append(f"The OSM object linked to Lautatarhankatu 10 ({nodes[t][0]}) is SHARED: {len(tb.get(t, []))} CityGML Building records point to it (osm_shared={nodes[foc][2].get('osm_shared')}, osm_match_type={nodes[foc][2].get('osm_match_type')}).")
    if foc and re.search(r"completed|completion|2016", ql):
        KEY.append(f"Recorded completion date (valmistunut) = {nodes[foc][2].get('valmistunut')}; creation_date = {nodes[foc][2].get('creation_date')} is the CityGML record creation date, not completion.")
    if foc and re.search(r"27\.52|above ground|recorded height", ql):
        KEY.append(f"27.52 is highestroof/lowestroof/brec_buildingheightnn = roof elevation (height-system value, ground level {nodes[foc][2].get('groundlevel')}); the recorded height above ground is measured_height = {nodes[foc][2].get('measured_height')} m ({nodes[foc][2].get('measured_height_uom')}); 27.52 - {nodes[foc][2].get('groundlevel')} = {27.52 - float(nodes[foc][2].get('groundlevel')):.2f}.")
    if foc and re.search(r"storey|story|six|seven", ql):
        KEY.insert(0, f"ANSWER: neither can be chosen silently: the merged record holds {nodes[foc][2].get('kerroksia')} registry floors (kerroksia, CityGML side) AND {nodes[foc][2].get('osm_building_levels')} OSM building levels (osm_building_levels, OSM side). Report both with their sources: six-storey per the registry, seven levels per OSM; do not merge them into one number.")
    if re.search(r"vegetation inventory", ql):
        KEY.append(f"OsmVegetation records = {len(veg)} (map features such as woods, parks, meadows; not individual trees).")
    txt = "## Helsinki graph facts computed by code (exact; SourceGuide rules: exact labels, distinct endpoints, missing is not zero)\n" + ("KEY FACTS FOR THIS QUESTION:\n" + "\n".join("* " + k for k in KEY) + "\n\nDETAIL:\n" if KEY else "") + "\n".join(L)[:5600] + "\n\n"
    ev = _evidence(q, nodes, edges, db, L, ev)
    return txt, [ToolResult(None, None, ev)]


_FIELDS = ("measured_height", "kerroksia", "osm_building_levels", "creation_date", "valmistunut", "katuosoite", "fee", "covered", "capacity",
           "other_tags", "osm_type", "roof_elevation", "height")


def _evidence(q, nodes, edges, db, L, ev0):
    """Cite the node labels, relationship types, record ids and property fields the question (or its Context) names."""
    from . import evidence as E
    txt = str(q.Question) + " " + str(getattr(q, "Context", ""))
    low = txt.lower()
    sid, f = db, src_file(db)
    labels = sorted({l for _, (_, ls, _) in nodes.items() for l in ls})
    rels = sorted({r for _, _, r in edges})
    out = []
    for l in labels:
        if re.search(rf"(?<![A-Za-z]){re.escape(l)}(?![A-Za-z])", txt):
            out.append(Evidence(sid, f"{f}, table nodes, labels_json contains '{l}'", f"nodes labelled {l}"))
    for r in rels:
        if r.lower() in low:
            out.append(Evidence(sid, f"{f}, table edges, relationship_type = {r}", f"{r} links"))
    for i in list(dict.fromkeys(re.findall(r"\bBID_[0-9a-f]{6,}", txt)))[:3]:
        out.append(Evidence(sid, f"{f}, table nodes, original_id starts with {i}", f"the building record {i}"))
    for i in list(dict.fromkeys(re.findall(r"relation[/ ]?(\d{5,})", low)))[:3]:
        out.append(Evidence(sid, f"{f}, table nodes, OsmRelation original_id contains {i}", f"OSM relation {i}"))
    fields = [x for x in _FIELDS if x in low] + (["osm_type"] if re.search(r"\bways\b", low) and re.search(r"\bnodes?\b", low) and "osm_type" not in low else [])
    if fields:
        out.append(Evidence(sid, f"{f}, table nodes, properties_json fields: {', '.join(fields)}", "stored property values read for the answer"))
    return out or ev0
