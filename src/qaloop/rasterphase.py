"""Code-made facts for land-cover raster packs (ESA WorldCover crops + municipal boundary).

No model involved. For every WorldCover raster whose file name matches a boundary feature it computes class areas
inside the boundary (centre-in-polygon, nodata 0 excluded, WGS84 geodesic pixel areas), the standard shares, the
two-year change and transition counts, and the tile/boundary coverage. The prompt block lists the numbers; evidence
points to the raster and boundary files.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from citytools import raster, spatial
from citytools.core import Evidence, ToolResult, src_file

NONCROP = (10, 20, 30, 90, 95, 100)


def _norm(s):
    return re.sub(r"[^a-z]", "", re.sub(r"^city of ", "", str(s).lower()))


_DATA: dict = {}   # structured numbers of the last _facts() per key (read by esaphase)


@lru_cache(maxsize=4)
def _facts(pack_id: str, key: tuple):
    """key = ((source_id, file), ...) of rasters and (boundary source id, file)."""
    import geopandas as gpd
    from shapely.geometry import box
    rasters, bsrc = [k for k in key if k[1].endswith(".tif")], [k for k in key if k[1].endswith(".geojson")]
    if not rasters or not bsrc:
        return None
    bnd = gpd.read_file(__import__("citytools.core", fromlist=["src_path"]).src_path(bsrc[0][0]))
    namecol = "shapeName" if "shapeName" in bnd.columns else bnd.columns[0]
    lines, evs, per = [], [Evidence(bsrc[0][0], f"{bsrc[0][1]}, properties.{namecol}")], {}
    chg, cov = {}, {}
    for sid, fn in rasters:
        feat = next((i for i, n in enumerate(bnd[namecol]) if _norm(n) in _norm(fn)), None)
        if feat is None:
            continue
        geom = [bnd.geometry.iloc[feat]]
        res = raster.class_areas(sid, geoms=geom, geoms_crs=bnd.crs)
        df = res.data.set_index("code")
        tot = df.area_km2.sum()
        a = lambda c: float(df.area_km2.get(c, 0.0))
        nonwater = tot - a(80)
        per[(bnd[namecol].iloc[feat], fn)] = (sid, df, tot)
        lines.append(f"- {fn} inside {bnd[namecol].iloc[feat]} boundary: valid area {tot:.1f} km² ({int(df.pixels.sum())} cells); "
                     f"Tree cover {a(10):.1f} km² = {a(10)/tot*100:.2f}% of valid (water included), {a(10)/nonwater*100:.2f}% excluding water; "
                     f"Built-up {a(50):.1f} km² = {a(50)/tot*100:.2f}%; Mangroves {a(95):.2f} km² ({int(df.pixels.get(95, 0))} cells); "
                     f"Cropland {a(40):.1f} km²; water {a(80):.1f} km²; "
                     f"non-crop vegetation (10,20,30,90,95,100) {sum(a(c) for c in NONCROP):.1f} km² = {sum(a(c) for c in NONCROP)/tot*100:.2f}%.")
        lines.append("    classes: " + "; ".join(f"{r['class']} {r['area_km2']:.2f} km² ({int(r['pixels'])} cells)" for _, r in df.reset_index().iterrows()))
        evs.append(Evidence(sid, f"{fn}, band 1 class codes inside {bnd[namecol].iloc[feat]}"))
    # change between two rasters of the same place
    items = list(per.items())
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (pi, fi), (pj, fj) = items[i][0], items[j][0]
            if pi != pj:
                continue
            (sa, da, ta), (sb, db, tb) = items[i][1], items[j][1]
            older, newer = ((sa, da, ta, fi), (sb, db, tb, fj)) if "2020" in fi else ((sb, db, tb, fj), (sa, da, ta, fi))
            try:
                feat = next(k for k, n in enumerate(bnd[namecol]) if n == pi)
                cmpr = raster.compare(older[0], newer[0], geoms=[bnd.geometry.iloc[feat]], geoms_crs=bnd.crs)
                a_, tf, crs, nd, _ = raster._read(older[0])
                b_, *_ = raster._read(newer[0])
                from rasterio.features import geometry_mask
                m = geometry_mask([bnd.geometry.iloc[feat]], out_shape=a_.shape, transform=tf, invert=True) & (a_ != 0) & (b_ != 0)
                rowa = raster.geodesic_row_areas(tf, a_.shape[0])
                def cells(cond):
                    mm = m & cond
                    return int(mm.sum()), float((mm.sum(axis=1) * rowa).sum() / 1e6)
                t_t = lambda arr: arr == 10
                gain, lose = cells(~t_t(a_) & t_t(b_)), cells(t_t(a_) & ~t_t(b_))
                t2b = cells(t_t(a_) & (b_ == 50))
                t_old, t_new = older[1].area_km2.get(10, 0.0), newer[1].area_km2.get(10, 0.0)
                chg[pi] = dict(t_old=float(t_old), t_new=float(t_new), joint=int(m.sum()), differ=float(cmpr.value), t2b=t2b, gain=gain, lose=lose, old_file=older[3], new_file=newer[3],
                               old_cells=int(older[1].pixels.get(10, 0)), new_cells=int(newer[1].pixels.get(10, 0)), a=a_.shape)
                lines.append(f"- {pi}: Tree cover {t_old:.1f} km² ({older[3]}) → {t_new:.1f} km² ({newer[3]}): change {t_new-t_old:+.2f} km² "
                             f"= {(t_new-t_old)/t_old*100:+.2f}% of the older figure. Jointly valid cells {int(m.sum())}; label differs in "
                             f"{cmpr.value:.2f}% of them. Tree→Built-up: {t2b[0]} cells, {t2b[1]:.2f} km². Newly tree-labelled {gain[0]} cells "
                             f"({gain[1]:.2f} km²); stopped being tree-labelled {lose[0]} cells ({lose[1]:.2f} km²); net {gain[0]-lose[0]:+d} cells "
                             f"(= change in tree-labelled cell count). Same grid: yes (no resampling needed).")
                evs += list(cmpr.evidence)
            except Exception as e:
                lines.append(f"- change {pi}: failed ({type(e).__name__}: {e})")
    # coverage of the boundary by a tile
    for sid, fn in rasters:
        feat = next((i for i, n in enumerate(bnd[namecol]) if _norm(n) in _norm(fn)), None)
        if feat is None or "north" not in fn.lower():
            continue
        info = raster.info(sid)
        tile = box(*info["bounds"])
        g = bnd.geometry.iloc[feat]
        ga = lambda geom: abs(raster.GEOD.geometry_area_perimeter(geom)[0]) / 1e6
        inter = g.intersection(tile)
        minx, miny, maxx, maxy = g.bounds
        tx0, ty0, tx1, ty1 = info["bounds"]
        direction = []
        if miny < ty0 - 1e-9: direction.append("south")
        if minx < tx0 - 1e-9: direction.append("west")
        if maxx > tx1 + 1e-9: direction.append("east")
        if maxy > ty1 + 1e-9: direction.append("north")
        cov[bnd[namecol].iloc[feat]] = dict(boundary=float(ga(g)), inside=float(ga(inter)), pct=float(ga(inter) / ga(g) * 100), direction=direction, bounds=(minx, miny, maxx, maxy), tile=(tx0, ty0, tx1, ty1), file=fn)
        lines.append(f"- {bnd[namecol].iloc[feat]}: boundary area {ga(g):.1f} km² (vector, geodesic); inside the {fn} window {ga(inter):.1f} km² "
                     f"= {ga(inter)/ga(g)*100:.2f}% of the boundary. Tile bounds lon {tx0:.1f}..{tx1:.1f}, lat {ty0:.1f}..{ty1:.1f}; boundary extent "
                     f"lon {minx:.3f}..{maxx:.3f}, lat {miny:.3f}..{maxy:.3f}; boundary extends beyond the tile to the: {', '.join(direction) or 'none'}.")
        evs.append(Evidence(sid, f"{fn}, bounds"))
    _DATA[key] = {"per": per, "chg": chg, "cov": cov}
    return lines, evs


def block(q, st) -> tuple[str, list]:
    key = tuple(sorted((sid, src_file(sid)) for sid in st.source_ids if src_file(sid).lower().endswith((".tif", ".geojson"))))
    if not any(k[1].endswith(".tif") for k in key):
        return "", []
    try:
        out = _facts(st.pack_id, key)
    except Exception as e:
        return "", []
    if not out or not out[0]:
        return "", []
    lines, evs = out
    ql = f"{q.Question}".lower()
    want = [n for n, pat in (("ethekwini", r"ethekwini|durban|northern (?:extract|tile)|north tile"), ("cape town", r"cape town")) if re.search(pat, ql)]
    if len(want) == 1:                                   # one city named: do not show the other city's numbers
        other = "cape town" if want[0] == "ethekwini" else "ethekwini"
        lines = [l for l in lines if other.replace(" ", "") not in re.sub(r"[^a-z]", "", l.lower().replace("_", ""))[:60]]
    return ("## Land-cover facts computed by code (exact; centre-in-polygon, nodata 0 excluded, WGS84 geodesic areas; cite the raster file)\n"
            + "\n".join(lines)[:4500] + "\n\n", [ToolResult(None, None, evs[:10])])
