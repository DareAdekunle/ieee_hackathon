"""Code-made facts for LAZ point-cloud packs (USGS King County 2021 tile + the two supplied teaching grids).

One chunked pass over the LAZ records (cached on disk under data/index/), plus the supplied min/max grids.
No model involved; the block lists exact counts/extents so the model only words the answer.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import laspy
import numpy as np

from citytools import pointcloud
from citytools.core import Evidence, ToolResult, project_root, src_file, src_path

FT = 1200 / 3937                                          # US survey foot in metres
CACHE = Path(project_root()) / "data" / "index" if callable(project_root) else Path("data/index")


def _scan(sid: str) -> dict:
    f = CACHE / f"pc_{sid}.json"
    if f.exists():
        return json.loads(f.read_text())
    n = 0
    cls = {}
    d = dict(withheld=0, first=0, last=0, first_or_last=0, single=0, wh_noise=0, kept=0, z_min=1e18, z_max=-1e18,
             x_min=1e18, x_max=-1e18, y_min=1e18, y_max=-1e18, c2_min=1e18, c2_max=-1e18, z_min_cls=None, z_max_cls=None)
    with laspy.open(src_path(sid)) as r:
        for pts in r.chunk_iterator(2_000_000):
            c = np.asarray(pts.classification); z = np.asarray(pts.z); x = np.asarray(pts.x); y = np.asarray(pts.y)
            wh = np.asarray(pts.withheld).astype(bool)
            rn, nr = np.asarray(pts.return_number), np.asarray(pts.number_of_returns)
            n += len(c)
            for k, v in zip(*np.unique(c, return_counts=True)):
                cls[int(k)] = cls.get(int(k), 0) + int(v)
            noise = np.isin(c, (7, 18))
            d["withheld"] += int(wh.sum()); d["wh_noise"] += int((wh | noise).sum()); d["kept"] += int((~wh & ~noise).sum())
            fi, la = rn == 1, rn == nr
            d["first"] += int(fi.sum()); d["last"] += int(la.sum()); d["first_or_last"] += int((fi | la).sum()); d["single"] += int((fi & la).sum())
            for key, arr in (("x", x), ("y", y)):
                d[key + "_min"] = min(d[key + "_min"], float(arr.min())); d[key + "_max"] = max(d[key + "_max"], float(arr.max()))
            i = int(z.argmin())
            if z[i] < d["z_min"]: d["z_min"], d["z_min_cls"] = float(z[i]), int(c[i])
            i = int(z.argmax())
            if z[i] > d["z_max"]: d["z_max"], d["z_max_cls"] = float(z[i]), int(c[i])
            m2 = c == 2
            if m2.any():
                d["c2_min"] = min(d["c2_min"], float(z[m2].min())); d["c2_max"] = max(d["c2_max"], float(z[m2].max()))
    d.update(points=n, classes={str(k): v for k, v in sorted(cls.items())})
    try:
        CACHE.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(d))
    except OSError:
        pass
    return d


def _grids(tifs):
    import rasterio
    mx = mn = None
    for sid, fn in tifs:
        with rasterio.open(src_path(sid)) as r:
            a = r.read(1).astype("float64"); nd = r.nodata
            if nd is not None: a[a == nd] = np.nan
            res = r.res
        if "max" in fn.lower(): mx = a
        elif "min" in fn.lower(): mn = a
    return mx, mn, res


def block(q, st) -> tuple[str, list]:
    laz = [s for s in st.source_ids if src_file(s).lower().endswith((".laz", ".las"))]
    if len(laz) != 1:
        return "", []
    sid = laz[0]; fn = src_file(sid)
    h = pointcloud.header(sid)
    d = _scan(sid)
    ev = [Evidence(sid, f"{fn}, point records"), Evidence(sid, f"{fn}, header")]
    cl = d["classes"]
    L = [f"- {fn} header: {h['points']} point records declared; actual records read {d['points']}; CRS embedded in header: {(str(h['crs'])[:130] + '…') if h['crs'] else 'none'}; "
         f"scales {h['scales']}; header min {['%.2f' % v for v in h['mins']]} max {['%.2f' % v for v in h['maxs']]}.",
         f"- classification counts (codes, not objects): {cl}. withheld-flag records {d['withheld']}; withheld OR class 7/18 = {d['wh_noise']} removed, "
         f"{d['kept']} remain.",
         f"- return flags: first returns {d['first']} ({d['first']/d['points']*100:.2f}% of all records); last returns {d['last']}; "
         f"records that are first OR last, each counted once: {d['first_or_last']} (= first {d['first']} + last {d['last']} − both {d['single']}).",
         f"- elevation (source Z units): min {d['z_min']:.2f} (class {d['z_min_cls']}), max {d['z_max']:.2f} (class {d['z_max_cls']}) = {d['z_max']*FT:.2f} m if US survey feet; "
         f"class-2 (bare earth, {cl.get('2')} records) Z in METRES: min {d['c2_min']*FT:.2f} m, max {d['c2_max']*FT:.2f} m (in source feet {d['c2_min']:.2f} and {d['c2_max']:.2f}).",
         ]
    w, hgt = d["x_max"] - d["x_min"], d["y_max"] - d["y_min"]
    area_m2 = w * hgt * FT * FT
    L.append(f"- recorded x/y extrema: x {d['x_min']:.2f}..{d['x_max']:.2f}, y {d['y_min']:.2f}..{d['y_max']:.2f} (units as in the file, not lon/lat); "
             f"rectangle {w:.2f} × {hgt:.2f} = {w*hgt:.2f} native² = {area_m2:.2f} m² ({area_m2/1e4:.2f} ha); "
             f"mean record density {d['points']/area_m2:.4f} per m² ({d['points']/(w*hgt):.4f} per native²).")
    tifs = [(s, src_file(s)) for s in st.source_ids if src_file(s).lower().endswith(".tif")]
    if len(tifs) >= 2:
        try:
            mx, mn, res = _grids(tifs)
            cell = abs(res[0] * res[1])
            both = ~np.isnan(mx) & ~np.isnan(mn)
            diff = (mx - mn)[both]
            only_max = ~np.isnan(mx) & np.isnan(mn)
            L.append(f"- supplied teaching grids ({mx.shape[0]}×{mx.shape[1]} cells, cell {res[0]:g}×{res[1]:g} native units = {cell*FT*FT:.4f} m² per cell): "
                     f"cells with both values {int(both.sum())}; difference ≥30 ft in {int((diff >= 30).sum())} of them; cells with a max value but no class-2 value "
                     f"{int(only_max.sum())} = {only_max.sum()*cell*FT*FT/1e4:.2f} ha (blank class-2 = no ground return, not elevation 0).")
            for s, f_ in tifs: ev.append(Evidence(s, f"{f_}, band 1"))
        except Exception as e:
            L.append(f"- teaching grids failed ({type(e).__name__})")
    return ("## Point-cloud facts computed by code (exact; source units unless stated; US survey foot = 1200/3937 m)\n" + "\n".join(L)[:4500] + "\n\n",
            [ToolResult(None, None, ev)])
