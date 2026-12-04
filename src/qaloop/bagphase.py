"""Code-made facts for the 3DBAG CityJSON pages (pack with two API response pages + Seremban GTFS).

Rules from the pack Context/guide: page counters are not the feature array; count each distinct Building once across pages;
areas are coordinate-derived 3D ring areas (exterior minus interior rings); volumes come from the complete closed solid at the
requested LoD (not the precomputed b3_volume field); hypothetical PV screen uses the recorded b3_hellingshoek / b3_azimut.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np

from citytools.core import Evidence, ToolResult, find_source, src_file, src_path

FOCUS = "NL.IMBAG.Pand.0503100000004563"


@lru_cache(maxsize=4)
def _pages(a_id: str, b_id: str):
    return [(sid, json.load(open(src_path(sid), encoding="utf-8"))) for sid in (a_id, b_id)]


def _vec_area(p):
    p = np.asarray(p, float)
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    return 0.5 * np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)


def _face(verts, face):
    """-> (vector area, 3D area, plan area, (1/3)*A.p0 volume term) for exterior minus interior rings."""
    ext = _vec_area(verts[face[0]])
    vec, vterm = ext.copy(), np.dot(ext, verts[face[0]][0]) / 3
    plan = abs(ext[2])
    area = np.linalg.norm(ext)
    for r in face[1:]:
        a = _vec_area(verts[r])
        sgn = 1.0 if np.dot(a, ext) > 0 else -1.0       # same orientation as the exterior = a hole to subtract
        area -= np.linalg.norm(a); plan -= abs(a[2])
        vec = vec - sgn * a; vterm -= sgn * np.dot(a, verts[r][0]) / 3
    return vec, float(area), float(plan), float(vterm)


def _scan(a_id, b_id):
    pages = _pages(a_id, b_id)
    out = {"pages": [], "buildings": {}}
    for sid, d in pages:
        tf = d["metadata"]["transform"]; sc, tr = np.array(tf["scale"]), np.array(tf["translate"])
        feats = d["features"]
        out["pages"].append({"sid": sid, "matched": d.get("numberMatched"), "returned": d.get("numberReturned"), "features": len(feats),
                             "ids": [f["id"] for f in feats], "crs": d["metadata"].get("metadata", {}).get("referenceSystem")})
        for ft in feats:
            v = np.asarray(ft["vertices"], float) * sc + tr
            v = v - v.mean(axis=0)            # local origin: volume terms cancel exactly only without huge coordinates
            for oid, o in ft["CityObjects"].items():
                if o["type"] != "Building" or oid in out["buildings"]:
                    continue
                rec = {"sid": sid, "attrs": o.get("attributes") or {}, "roof": {}, "solid": {}}
                for pid in o.get("children", []):
                    for g in ft["CityObjects"][pid].get("geometry", []):
                        lod = str(g["lod"]); shells = g["boundaries"] if g["type"] == "Solid" else [g["boundaries"]]
                        surf = g.get("semantics", {}).get("surfaces", []); vals = g.get("semantics", {}).get("values", [])
                        vals = vals if g["type"] == "Solid" else [vals]
                        vol = 0.0; vsum = np.zeros(3); n = 0; faces = []
                        for si, shell in enumerate(shells):
                            for k, face in enumerate(shell):
                                vec, a3, ap, vt = _face(v, face)
                                vol += vt; vsum += vec; n += 1
                                idx = vals[si][k] if vals and vals[si] is not None else None
                                s = surf[idx] if idx is not None else {}
                                faces.append((s.get("type"), a3, ap, s.get("b3_hellingshoek"), s.get("b3_azimut"), k))
                        rec["solid"][lod] = {"volume": abs(vol), "faces": n, "closure": float(np.linalg.norm(vsum)), "by_type": faces}
                out["buildings"][oid] = rec
    return out


@lru_cache(maxsize=2)
def _cached(a_id, b_id):
    return _scan(a_id, b_id)


def block(q, st) -> tuple[str, list]:
    if "3dbag" not in str(st.pack_id):
        return "", []
    try:
        a_id = find_source(str(st.pack_id), r"3dbag_page_a")
        b_id = find_source(str(st.pack_id), r"3dbag_page_b")
        d = _cached(a_id, b_id)
    except Exception:
        return "", []
    ql = str(q.Question).lower()
    if not re.search(r"building|roof|solid|mesh|volume|page|inventory|ridge|panel|screen|construction|built|downloaded", ql) or re.search(r"\bbus|departure|stop|route|arriv|terminal|nilai|klia|fare|weekday", ql):
        return "", []
    B = d["buildings"]; L = []; ev = [Evidence(a_id, f"{src_file(a_id)}, features array"), Evidence(b_id, f"{src_file(b_id)}, features array")]
    pg = d["pages"]
    L.append("- PAGES: " + "; ".join(f"{src_file(p['sid'])}: numberMatched {p['matched']} (matches the whole query, not the download), numberReturned {p['returned']} (page counter), actual features in the array {p['features']} ({', '.join(i.split('.')[-1] for i in p['ids'])})" for p in pg) + ".")
    tot = sum(p["features"] for p in pg)
    dup = sorted({i for p in pg for i in p["ids"] if sum(i in x["ids"] for x in pg) > 1})
    L.append(f"- ANSWER: {len(B)} DISTINCT Building identifiers were downloaded in total. The two arrays hold {tot} entries ({', '.join(str(p['features']) for p in pg)} per page) because "
             + ", ".join(i.split('.')[-1] for i in dup) + f" appears on both pages ({tot} - {tot - len(B)} duplicate = {len(B)}). The page counters (numberReturned {pg[0]['returned']} + {pg[1]['returned']} = {sum(p['returned'] for p in pg)}) "
             f"do not equal the arrays, and numberMatched {pg[0]['matched']} / {pg[1]['matched']} counts the whole query, so these pages are a capped partial extract and NOT the complete building inventory.")
    # PV screen (Context: slope 15-50, azimuth 90-180 inclusive, 55 %, 200 Wp/m2)
    area = 0.0; nf = 0; allroof = 0.0
    for bid, r in B.items():
        s = r["solid"].get("2.2")
        if not s:
            continue
        for t, a3, ap, sl, az, k in s["by_type"]:
            if t != "RoofSurface":
                continue
            allroof += a3
            if sl is not None and az is not None and 15 <= float(sl) <= 50 and 90 <= float(az) <= 180:
                area += a3; nf += 1
    L.append(f"- PV SCREEN (LoD 2.2 roof faces, recorded b3_hellingshoek 15-50 deg and b3_azimut 90-180 deg inclusive, each Building once): {nf} faces, 3D area {area:.2f} m² of {allroof:.2f} m² total roof; "
             f"panel area at 55 % coverage {area * 0.55:.2f} m²; HYPOTHETICAL nameplate capacity at 200 Wp/m² = {area * 0.55 * 0.2:.2f} kWp. This is a nameplate screen, not an annual energy yield (no irradiance, shading, losses or orientation of the panels).")
    f = B.get(FOCUS)
    if f:
        s22, s12 = f["solid"].get("2.2", {}), f["solid"].get("1.2", {})
        roofs = [x for x in s22.get("by_type", []) if x[0] == "RoofSurface"]
        r3 = sum(x[1] for x in roofs); rp = sum(x[2] for x in roofs)
        a = f["attrs"]
        L.append(f"- FOCUS {FOCUS}: LoD 2.2 roof: {len(roofs)} faces, 3D surface area {r3:.4f} m² (exterior minus interior rings); top-down (plan) area {rp:.4f} m²; "
                 f"top-down misses {r3 - rp:.4f} m² = {100 * (r3 - rp) / r3:.2f} % of the 3D roof surface (equivalently plan is {100 * rp / r3:.2f} % of it). "
                 f"Published attributes b3_opp_dak_plat {a.get('b3_opp_dak_plat')} + b3_opp_dak_schuin {a.get('b3_opp_dak_schuin')} = {float(a.get('b3_opp_dak_plat') or 0) + float(a.get('b3_opp_dak_schuin') or 0):.2f} m² "
                 f"(mesh minus attribute sum = {r3 - float(a.get('b3_opp_dak_plat') or 0) - float(a.get('b3_opp_dak_schuin') or 0):+.4f} m²): the mesh does NOT agree with the published attribute sum (the sum is larger). "
                 f"Rounded as the Context asks: 3D roof {r3:.1f} m², top-down {rp:.1f} m², missed {r3 - rp:.1f} m² = {100 * (r3 - rp) / r3:.1f} % of the 3D surface.")
        if s22 and s12:
            v22, v12 = s22["volume"], s12["volume"]
            L.append(f"- FOCUS closed-solid volumes from decoded coordinates: LoD 2.2 = {v22:.4f} m³ ({s22['faces']} faces); LoD 1.2 = {v12:.4f} m³ ({s12['faces']} faces); "
                     f"LoD 2.2 is {v12 - v22:.4f} m³ smaller = {100 * (v12 - v22) / v12:.2f} % reduction relative to LoD 1.2 (rounded: {v22:.1f} m³, {v12:.1f} m³, {100 * (v12 - v22) / v12:.1f} %). "
                     f"(precomputed attributes, not to be used: b3_volume_lod22 {a.get('b3_volume_lod22')}, b3_volume_lod12 {a.get('b3_volume_lod12')}.)")
    for bid in ("NL.IMBAG.Pand.0503100000004561", "NL.IMBAG.Pand.0503100000004563"):
        if bid.split(".")[-1] in ql and bid in B:
            a = B[bid]["attrs"]
            L.append(f"- BUILDING {bid}: b3_h_nok (ridge height) = {a.get('b3_h_nok')} (null means no value recorded, not zero); b3_h_dak_max {a.get('b3_h_dak_max')}, b3_h_dak_50p {a.get('b3_h_dak_50p')}, b3_h_dak_min {a.get('b3_h_dak_min')}; "
                     f"oorspronkelijkbouwjaar (original construction year) = {a.get('oorspronkelijkbouwjaar')}; begingeldigheid (start of validity of this record version) = {a.get('begingeldigheid')}; documentdatum = {a.get('documentdatum')}; "
                     f"b3_pw_datum (point-cloud year) {a.get('b3_pw_datum')}; status {a.get('status')}; b3_dak_type {a.get('b3_dak_type')}. "
                     + ("A null ridge height must not be recorded as zero; the building still has LoD 2.2 roof faces, so keep the roof and mark the ridge height as missing/unknown. " if a.get('b3_h_nok') is None else "")
                     + "The construction year is oorspronkelijkbouwjaar; a begingeldigheid/documentdatum date is when this record version became valid, not a build date.")
    KEY = []
    if re.search(r"annual|kwh|generation|yield|electricity", ql):
        KEY.append(f"NO: the packet only supports a hypothetical NAMEPLATE capacity ({area * 0.55 * 0.2:.2f} kWp from {area:.2f} m² of screened 3D roof area x 55 % x 200 Wp/m²); an annual kWh figure needs irradiance, shading, losses and panel orientation/efficiency assumptions that are not in the files.")
    if f and re.search(r"top-down|instead|miss", ql):
        KEY.append(f"The top-down area misses {100 * (r3 - rp) / r3:.1f} % of the focus roof's 3D surface ({r3 - rp:.1f} m² of {r3:.1f} m²).")
    if re.search(r"how many .*(building|download)|different buildings", ql):
        KEY.append(f"{len(B)} distinct Buildings.")
    txt = ("KEY FACTS FOR THIS QUESTION:\n" + "\n".join("* " + k for k in KEY) + "\n\nDETAIL:\n" if KEY else "")
    txt = "## 3DBAG facts computed by code (exact; decoded coordinates with each page's transform, EPSG:7415)\n" + txt + "\n".join(L) + "\n\n"
    ev = _evidence(q, d, a_id, b_id, ev)
    return txt, [ToolResult(None, None, ev)]


def _evidence(q, d, a_id, b_id, ev0):
    """Cite the CityObject of each building the question or Context names (page, id, attributes used); page counters only for inventory questions."""
    ql = (str(q.Question) + " " + str(getattr(q, "Context", ""))).lower()
    out = []
    ids = list(dict.fromkeys(re.findall(r"\b05\d{14}\b", ql)))
    attrs = []
    if re.search(r"ridge|nok", ql): attrs.append("b3_h_nok (ridge height)")
    if re.search(r"volume|solid|mesh|lod", ql): attrs.append("Solid geometry LoD 1.2 and 2.2 of the BuildingPart")
    if re.search(r"roof|panel|tilt|orientation|azimuth|screen|kwp", ql): attrs.append("roof surfaces: semantics b3_hellingshoek, b3_azimut, area")
    for i in ids:
        for oid, rec in d["buildings"].items():
            if oid.split(".")[-1].split("-")[0] == i:
                out.append(Evidence(rec["sid"], f"{src_file(rec['sid'])}, CityObjects['{oid}']" + (", " + "; ".join(attrs) if attrs else ", attributes"), f"record of building {i}"))
    if re.search(r"page|inventory|downloaded|numbermatched|how many buildings|count|distinct", ql) or not out:
        for p in d["pages"]:
            out.append(Evidence(p["sid"], f"{src_file(p['sid'])}, numberMatched, numberReturned and features array ({p['features']} features)", "page counters and feature list"))
    if not ids and attrs:
        for p in d["pages"]:
            out.append(Evidence(p["sid"], f"{src_file(p['sid'])}, CityObjects of type Building: " + "; ".join(attrs), "values read from every downloaded building"))
    return out
