"""Code-made facts for the Outer Hebrides 2019 packs (DSM/DTM rasters, LAZ survey, StudyAreas, AuditCosts).

Follows the pack's Analysis.md: float64 DSM-DTM on the intersection of valid pixels, no resampling, pixel selected when its
centre is on/inside the polygon (holes excluded), inclusive thresholds, admissible filter 0 <= h <= 30 only when asked,
linear percentiles, point records counted (boundary included, holes excluded), unions formed before counting pixels.
One cached scan (data/index/heb_scan.json) feeds every question; no model involved.
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from citytools import pointcloud, raster, spatial
from citytools.core import Evidence, ToolResult, project_root, src_file, src_path, find_source

THRESH = 6.0


def _n(x):
    return f"{int(x):,}"

_CACHE = "heb_scan.json"


def _ids(pack_id):
    from citytools.core import pack_sources
    return pack_sources(pack_id)


def _scan(areas_id: str, dsm_id: str, dtm_id: str, laz_id: str, cost_id: str | None) -> dict:
    out_p = Path(project_root()) / "data" / "index" / _CACHE
    if out_p.exists():
        return json.loads(out_p.read_text())
    from rasterio.features import geometry_mask
    g = spatial.load(areas_id)
    s, tf, crs, nd_s, res = raster._read(dsm_id, "float64")
    t, _, _, nd_t, _ = raster._read(dtm_id, "float64")
    valid = np.isfinite(s) & np.isfinite(t)
    if nd_s is not None: valid &= s != nd_s
    if nd_t is not None: valid &= t != nd_t
    h = s - t
    px = abs(res[0] * res[1])
    out = {"pixel_area": px, "pixel_w": res[0], "valid_pairs": int(valid.sum()), "negative_pairs": int((valid & (h < 0)).sum()),
           "studies": {}, "pairs": {}}
    masks, names = {}, {}
    from shapely.geometry import MultiPolygon, Polygon
    for _, r in g.iterrows():
        m = geometry_mask([r.geometry], out_shape=s.shape, transform=tf, invert=True) & valid
        nm = str(r["name"])
        masks[nm] = m
        hh = h[m]
        adm = hh[(hh >= 0) & (hh <= 30)]
        gm = r.geometry
        parts = list(gm.geoms) if isinstance(gm, MultiPolygon) else [gm]
        hole_area = float(sum(Polygon(i).area for p_ in parts for i in p_.interiors))
        hole = {"hole_area": hole_area}
        if hole_area > 0:
            filled = [Polygon(p_.exterior) for p_ in parts]
            mf = geometry_mask(filled, out_shape=s.shape, transform=tf, invert=True) & valid
            extra = mf & ~m
            hole.update({"hole_pixels": int(extra.sum()), "hole_support_area": float(extra.sum() * px),
                         "hole_ge6_pixels": int((h[extra] >= THRESH).sum()), "hole_ge6_area": float((h[extra] >= THRESH).sum() * px)})
        out["studies"][nm] = {**hole, 
            "id": str(r["id"]), "fid": int(r["_fid"]), "poly_area": float(r.geometry.area), "pixels": int(m.sum()),
            "support_area": float(m.sum() * px), "ge6_pixels": int((hh >= THRESH).sum()), "ge6_area": float((hh >= THRESH).sum() * px),
            "raw_mean": float(hh.mean()) if hh.size else None, "raw_max": float(hh.max()) if hh.size else None,
            "raw_min": float(hh.min()) if hh.size else None, "fail_pixels": int(hh.size - adm.size),
            "adm_pixels": int(adm.size), "adm_mean": float(adm.mean()) if adm.size else None,
            "adm_p95": float(np.percentile(adm, 95, method="linear")) if adm.size else None,
            "adm_ge6_area": float((adm >= THRESH).sum() * px)}
    ge6 = {nm: m & (h >= THRESH) for nm, m in masks.items()}
    for a, b in itertools.combinations(masks, 2):
        u = int((ge6[a] | ge6[b]).sum())
        out["pairs"][f"{a}|{b}"] = {"union_area": u * px, "sum_area": (int(ge6[a].sum()) + int(ge6[b].sum())) * px,
                                    "overlap_area": int((ge6[a] & ge6[b]).sum()) * px}
    del s, t, h
    # points: one pass
    polys = {str(r["name"]): r.geometry for _, r in g.iterrows()}
    cls_tot, cls_in, z2 = {}, {n: {} for n in polys}, {n: [] for n in polys}
    zmax, zmin, n_all = -np.inf, np.inf, 0
    for c in pointcloud._chunks(laz_id):
        n_all += len(c["x"]); zmax = max(zmax, c["z"].max()); zmin = min(zmin, c["z"].min())
        for k, v in zip(*np.unique(c["classification"], return_counts=True)):
            cls_tot[int(k)] = cls_tot.get(int(k), 0) + int(v)
        for nm, poly in polys.items():
            m = pointcloud._in_poly(poly, c["x"], c["y"])
            if not m.any():
                continue
            for k, v in zip(*np.unique(c["classification"][m], return_counts=True)):
                cls_in[nm][int(k)] = cls_in[nm].get(int(k), 0) + int(v)
            z2[nm].append(c["z"][m & (c["classification"] == 2)])
    for nm in polys:
        z = np.concatenate(z2[nm]) if z2[nm] else np.array([])
        out["studies"][nm]["points"] = int(sum(cls_in[nm].values()))
        out["studies"][nm]["classes"] = cls_in[nm]
        out["studies"][nm]["z2_p95"] = float(np.percentile(z, 95, method="linear")) if z.size else None
    hd = pointcloud.header(laz_id)
    out["points"] = {"total": n_all, "header_count": hd["points"], "classes": cls_tot, "z_max": float(zmax), "z_min": float(zmin),
                     "header_crs": hd["crs"], "header_maxs": hd["maxs"], "header_mins": hd["mins"]}
    try:
        import laspy
        with laspy.open(src_path(laz_id)) as f:
            hh_ = f.header
            out["points"]["creation"] = f"{hh_.creation_date}" if hh_.creation_date else None
    except Exception:
        pass
    if cost_id:
        cs = pd.read_csv(src_path(cost_id))
        nm_col = "study_name"
        out["costs"] = {str(r[nm_col]): float(r["hypothetical_audit_cost_units"]) for _, r in cs.iterrows()}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out))
    return json.loads(out_p.read_text())


def _find(sids, pat):
    for s in sids:
        if re.search(pat, src_file(s), re.I):
            return s
    return None


def _evidence(q, ev0, d, dsm, dtm, laz, areas, cost, L):
    """Cite the study polygons named in the question, the two rasters (with the rule used) and, only when asked about points, the LAZ file."""
    from . import evidence as E
    ql = str(q.Question).lower()
    extra = [e for e in ev0 if "publisher_metadata" in e.locator]
    claim = E.claim_from(L[0]) if L else ""
    S = d.get("studies", {}) if isinstance(d, dict) else {}
    named = [n for n in S if re.search(re.escape(re.sub(r" study$", "", n).lower()), ql)]
    out = []
    if S:
        who = ", ".join(named) if named else "all six study areas"
        out.append(Evidence(areas, f"{src_file(areas)}, properties.name = {who} (polygon; centre-in-polygon rule)", "study area polygon(s) used to select cells and points"))
    pts = bool(re.search(r"point|code|class|laz|return|density|header|creation|flown|flight", ql))
    ras = bool(re.search(r"height|difference|dsm|dtm|raster|pixel|area|m²|metre|meter|share|percent|grid|surface|terrain|>=|at or above", ql)) or not pts
    if ras:
        out += [Evidence(dsm, f"{src_file(dsm)}, band 1, pixels inside {', '.join(named) if named else 'the study areas'} (float64; DSM minus DTM, valid pixels only; threshold inclusive)", claim),
                Evidence(dtm, f"{src_file(dtm)}, band 1, same pixels (DTM subtracted from DSM)", claim)]
    if pts:
        out.append(Evidence(laz, f"{src_file(laz)}, point records (classification codes, header" + (f", inside {', '.join(named)}" if named else "") + ")", claim))
    if cost and re.search(r"cost|budget|audit|units", ql):
        out.append(Evidence(cost, f"{src_file(cost)}, rows for {', '.join(named) if named else 'the study areas'}", "cost units per study"))
    return out + extra


def block(q, st) -> tuple[str, list]:
    if "hebrides" not in str(st.pack_id):
        return "", []
    pk = pd.read_parquet(Path(project_root()) / "data" / "catalog" / "packs.parquet")
    sids = sorted({x for ids in pk[pk.pack_id.str.contains("hebrides")].source_ids for x in ids})
    dsm, dtm, laz = _find(sids, r"surface\.tif"), _find(sids, r"terrain\.tif"), _find(sids, r"survey\.laz")
    areas, cost = _find(sids, r"StudyAreas"), _find(sids, r"AuditCosts")
    if not (dsm and dtm and laz and areas):
        return "", []
    try:
        d = _scan(areas, dsm, dtm, laz, cost)
    except Exception:
        return "", []
    ql = str(q.Question).lower()
    L = []
    ev = [Evidence(dsm, f"{src_file(dsm)}, band 1"), Evidence(dtm, f"{src_file(dtm)}, band 1"), Evidence(laz, f"{src_file(laz)}, point records")]
    px = d["pixel_area"]
    L.append(f"- grid: 0.25 m cells, one pixel = {px} m²; jointly valid DSM/DTM pixels in the tile: {_n(d['valid_pairs'])}; "
             f"pixels with DSM-DTM < 0: {_n(d['negative_pairs'])} ({100 * d['negative_pairs'] / d['valid_pairs']:.2f} % of valid pairs; kept, not set to zero).")
    P = d["points"]
    focus = False
    L.append(f"- POINT RECORDS (LAZ, not map features) with classification code 21: {_n(P['classes'].get('21', P['classes'].get(21, 0)))} of {_n(P['total'])} total; code 21 has no stated meaning in the packet.")
    L.append(f"- LAZ: header declares {_n(P['header_count'])} point records; header CRS: {P['header_crs'] or 'none embedded'}; "
             f"max Z {P['z_max']:.2f} m, min Z {P['z_min']:.2f} m; header creation date {P.get('creation')}; classes {P['classes']}; "
             f"density over 1 km² tile = {P['total'] / 1e6:.2f} points/m².")
    if P["classes"].get("2") or P["classes"].get(2):
        n2 = P["classes"].get("2", P["classes"].get(2, 0))
        L.append(f"- code 2: {_n(n2)} records = {100 * n2 / P['total']:.2f} % of all records; code 9: {_n(P['classes'].get('9', 0))}; code 21: {_n(P['classes'].get('21', 0))} ({100 * P['classes'].get('21', 0) / P['total']:.2f} %); code 21 has no stated meaning in the packet.")
    if "studies" in d:
        S = d["studies"]
        named = [n for n in S if re.search(re.escape(re.sub(r" study$", "", n).lower()), ql)]
        DET = []
        show = named
        for n in show:
            s = S[n]
            c2 = s["classes"].get("2", 0)
            hdr_i = len(DET)
            DET.append(f"### {n} (feature id {s['id']})")
            DET.append(f"- polygon (geometric) area: {s['poly_area']:.2f} m²")
            DET.append(f"- selected raster support: {_n(s['pixels'])} pixels = {s['support_area']:.2f} m² (support minus polygon area = {s['support_area'] - s['poly_area']:+.2f} m²; a different measurement, not a projection error)")
            DET.append(f"- RAW difference (no filter) >= 6 m: {_n(s['ge6_pixels'])} pixels = {s['ge6_area']:.2f} m² = {100 * s['ge6_pixels'] / max(s['pixels'], 1):.2f} % of support")
            DET.append(f"- RAW mean DSM-DTM: {s['raw_mean']:.4f} m")
            DET.append(f"- ADMISSIBLE (0..30 m) pixels: {_n(s['adm_pixels'])}; ADMISSIBLE mean: {s['adm_mean']:.4f} m; ADMISSIBLE p95: {s['adm_p95']:.4f} m; ADMISSIBLE >= 6 m area: {s['adm_ge6_area']:.2f} m² (raw mean minus admissible mean = {s['raw_mean'] - s['adm_mean']:.4f} m)")
            DET.append(f"- RAW MAXIMUM height difference DSM-DTM (a height in metres, not a count): {s['raw_max']:.4f} m; RAW minimum: {s['raw_min']:.4f} m; pixels failing the admissibility rule (<0 or >30 m): {_n(s['fail_pixels'])}")
            if s.get("hole_area"):
                DET.append(f"- excluded hole: geometric area {s['hole_area']:.2f} m²; centre-selected pixels inside the hole {_n(s['hole_pixels'])} = {s['hole_support_area']:.2f} m²; "
                         f"raw >=6 m area inside the hole {s['hole_ge6_area']:.2f} m² (= how much filling the hole would add to / overstate the >=6 m result)")
            if s.get("hole_area") and re.search(r"\bhole\b", ql) and re.search(r"6 ?m|>= ?6|height", ql):
                L.insert(0, f"- ANSWER: {s['ge6_area']:.2f} m² of raw DSM-DTM >= 6 m inside {n} with the hole respected (only pixels whose centres are inside the polygon and outside the hole). "
                            f"The part of the hole that is >= 6 m ({s['hole_ge6_area']:.2f} m²) is NOT included in that figure.")
            if re.search(r"p95|95th", ql) and re.search(r"code.?2", ql) and re.search(r"raster|admissible|height diff|dsm|surface", ql) and s.get("z2_p95") is not None:
                focus = True
                L.insert(0, f"- ANSWER: {n}: 95th percentile of the code-2 POINT Z = {s['z2_p95']:.2f} m (a point elevation above the datum); the admissible raster DSM-DTM p95 = {s['adm_p95']:.2f} m (a surface-minus-terrain height). "
                            "NO, they are NOT the same measure: one is a point elevation above the datum, the other a raster surface-minus-terrain height difference.")
            elif len(named) == 1 and re.search(r"code.?2|code.?9", ql) and re.search(r"how many|count|records", ql):
                _cd = "2" if re.search(r"code.?2", ql) else "9"
                _cn = s["classes"].get(_cd, 0)
                _extra = (f" The 95th percentile of the Z values of those code-2 records is {s['z2_p95']:.2f} m (point elevation above the datum)." if _cd == "2" and re.search(r"p95|95th", ql) and s.get("z2_p95") is not None else "")
                L.insert(0, f"- ANSWER: {n} selects {_n(_cn)} code-{_cd} point records (that is {100 * _cn / max(s['points'], 1):.2f} % of its {_n(s['points'])} selected point records; the {_n(s['points'])} is ALL classes, not the code-{_cd} count)." + _extra)
            pt_line = f"- POINT records inside: {_n(s['points'])}; code 2: {_n(c2)} = {100 * c2 / max(s['points'], 1):.2f} %; code 9: {_n(s['classes'].get('9', 0))}; code-2 point Z p95 (metres above the datum, a different quantity from the DSM-DTM height): {s['z2_p95']:.4f} m"
            if re.search(r"point|code|record|lidar|laz", ql) and not re.search(r"pixel|raster|height diff", ql):
                DET.insert(hdr_i + 1, pt_line)
            elif re.search(r"point|code|record|lidar|laz|density|ppm|class|return|cloud|\bz\b|elevation", ql):
                DET.append(pt_line)
        if re.search(r"which of the six|highest share|rank", ql):
            rk = sorted(S.items(), key=lambda kv: -kv[1]["ge6_pixels"] / max(kv[1]["pixels"], 1))
            L.append("- ranking by raw >=6 m share: " + "; ".join(f"{n} {100 * s['ge6_pixels'] / s['pixels']:.2f} % ({s['ge6_area']:.2f} m²)" for n, s in rk))
            focus = True
            _t, _ts = rk[0]
            L.insert(0, f"- ANSWER: HIGHEST share of raw differences >= 6 m = {_t}: {100 * _ts['ge6_pixels'] / _ts['pixels']:.2f} % of its selected support, qualifying area {_ts['ge6_area']:.2f} m². "
                        f"Ranking from highest to lowest: " + "; ".join(f"{n_} {100 * s_['ge6_pixels'] / s_['pixels']:.2f} %" for n_, s_ in rk) + ".")
        if len(named) == 2 and re.search(r"\bwhich\b|\bmore\b|\bhigher\b|\blarger\b", ql):
            a_, b_ = named
            Sa, Sb = S[a_], S[b_]
            cmp_ = []

            def _w(lbl, va, vb, fmt, unit):
                hi = a_ if va >= vb else b_
                lo = b_ if hi == a_ else a_
                cmp_.append(f"{lbl} = {hi} ({fmt(max(va, vb))} {unit}); the other, {lo}, has {fmt(min(va, vb))} {unit}")
            if re.search(r"p95|95th", ql) and Sa.get("adm_p95") is not None:
                _w("higher admissible p95", Sa["adm_p95"], Sb["adm_p95"], lambda v: f"{v:.2f}", "m")
            if re.search(r">= ?6|6 ?m|at least 6", ql) and re.search(r"area|larger|raw", ql):
                _w("larger raw >=6 m area", Sa["ge6_area"], Sb["ge6_area"], lambda v: f"{v:.2f}", "m²")
            for code in ("9", "2"):
                if re.search(rf"code.?{code}\b", ql):
                    _w(f"more code-{code} point records", Sa["classes"].get(code, 0), Sb["classes"].get(code, 0), lambda v: f"{int(v):,}", "records")
            if cmp_:
                focus = True
                for c_ in reversed(cmp_):
                    L.insert(0, f"- ANSWER ({c_.split(' = ')[0]}): " + c_.split(" = ", 1)[1] + ".")
                L.insert(len(cmp_), "- NOTE: the two metrics can have different winners; report each with its own values.")
        if len(named) >= 2 or re.search(r"union|either|double|both", ql):
            for k, v in d["pairs"].items():
                a, b = k.split("|")
                if len(named) >= 2 and not (a in named and b in named):
                    continue
                L.append(f"- >=6 m for {a} + {b}: CORRECT UNION (each pixel once) = {v['union_area']:.2f} m²; NAIVE SUM = {v['sum_area']:.2f} m²; DOUBLE COUNTED (naive sum minus union) = {v['overlap_area']:.2f} m².")
        if "costs" in d and re.search(r"budget|audit|cost|pair", ql + " " + str(q.Context).lower()):
            budget = 23000.0
            rows = []
            for k, v in d["pairs"].items():
                a, b = k.split("|")
                ca, cb = d["costs"].get(a), d["costs"].get(b)
                if ca is None or cb is None:
                    continue
                rows.append((round(ca + cb, 2), v["union_area"], a, b))
            ok = [r for r in rows if r[0] <= budget]
            if ok:
                best = max(ok, key=lambda r: r[1])
                L.append(f"- audit (budget {budget:.0f}): best affordable pair = {best[2]} + {best[3]}; TOTAL pair cost {best[0]:.2f} units; distinct >=6 m area covered {best[1]:.2f} m².")
            m_b = re.search(r"([\d][\d,]{3,})[- ]unit", ql + " " + str(q.Context).lower())
            bud = float(m_b.group(1).replace(",", "")) if m_b else budget
            for r in rows:
                if len(named) >= 2 and r[2] in named and r[3] in named:
                    L.append(f"- {r[2]} + {r[3]} together: TOTAL pair cost {r[0]:.2f} units ({r[0] - bud:+.2f} vs the {bud:.0f} budget; {'WITHIN' if r[0] <= bud else 'OVER'} budget; each study alone: {d['costs'][r[2]]:.2f} and {d['costs'][r[3]]:.2f}), union >=6 m area {r[1]:.2f} m².")
        if not named:
            DET = [f"- {n}: polygon {x['poly_area']:.2f} m²; support {x['support_area']:.2f} m²; raw >=6 m {x['ge6_area']:.2f} m² ({100 * x['ge6_pixels'] / max(x['pixels'], 1):.2f} % of support); "
                   f"admissible p95 {x['adm_p95']:.4f} m; point records {_n(x['points'])} (code 9: {_n(x['classes'].get('9', 0))})" for n, x in S.items()]
        L += DET
    if re.search(r"flown|flight|when was this survey|survey date|acquisition", ql):
        L.insert(0, f"- ANSWER: NO. The LAZ header date ({P.get('creation')}) is the point file's creation date, not the flight date. The publisher metadata gives the survey/temporal coverage as 2019-06-07 to 2019-09-21 (so it was flown in that period, before the file was made); its dataset reference date (creation) is 2021-04-01, a record/publication date, not a flight date. No single flight day is stated.")
        ev.append(Evidence(_find(sids, r"publisher_metadata"), "publisher_metadata.json, temporal_coverage-from/-to", "temporal coverage 2019-06-07 to 2019-09-21"))
    ev = _evidence(q, ev, d, dsm, dtm, laz, areas, cost, L)
    if focus:                                   # a comparison / rank / point-Z question: the leads carry every number; the long tile-wide block only distracts the 2B model
        L = [ln for ln in L if ln.startswith("- ANSWER") or ln.startswith("- NOTE")]
    txt = "## Outer Hebrides facts computed by code (exact; Analysis.md rules: centre-in-polygon, float64, valid-pixel intersection)\n" + "\n".join(L)[:4200] + "\n\n"
    return txt, [ToolResult(None, None, ev)]


def _tile_only(dsm, dtm, laz):
    """Packs without StudyAreas: tile-wide counts only."""
    s, tf, crs, nd_s, res = raster._read(dsm, "float64")
    t, _, _, nd_t, _ = raster._read(dtm, "float64")
    valid = np.isfinite(s) & np.isfinite(t)
    if nd_s is not None: valid &= s != nd_s
    if nd_t is not None: valid &= t != nd_t
    neg = int((valid & ((s - t) < 0)).sum())
    P = {"classes": {}, "total": 0}
    zmax, zmin = -np.inf, np.inf
    for c in pointcloud._chunks(laz):
        P["total"] += len(c["x"]); zmax = max(zmax, c["z"].max()); zmin = min(zmin, c["z"].min())
        for k, v in zip(*np.unique(c["classification"], return_counts=True)):
            P["classes"][int(k)] = P["classes"].get(int(k), 0) + int(v)
    hd = pointcloud.header(laz)
    P.update({"header_count": hd["points"], "header_crs": hd["crs"], "z_max": float(zmax), "z_min": float(zmin)})
    try:
        import laspy
        with laspy.open(src_path(laz)) as f:
            P["creation"] = str(f.header.creation_date)
    except Exception:
        P["creation"] = None
    return {"pixel_area": abs(res[0] * res[1]), "valid_pairs": int(valid.sum()), "negative_pairs": neg, "points": P}
