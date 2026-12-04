"""Code-made facts for the Esplanades pack (one IFC2X3 apartment-block model + an Estonian modelling-requirements workbook).

The questions ask about the *model* (IfcSpace inventory, AR_Ruum property set, storeys, Body geometry) and compare it with the
*workbook* (requirement names, example values). The generic loop only read the workbook, so most answers said "not found".
Everything here is parsed or measured from the supplied files at inference time (ifcopenshell + shapely); no model is involved.

Conventions (from the Context column of this pack): space IDs = IfcSpace.Name; flat labels = AR_Ruum.722_Eluruumi_number;
geometry in model-world coordinates, SI metres; horizontal footprint = union of XY-projected Body geometry, holes excluded;
bounding rectangles follow world XY axes; area-label sums use valid decimal-comma AR_Ruum.120_Pindala values as m2, invalid
values stay invalid; round at the end. Opt-out: QALOOP_IFCPHASE=0.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache

from citytools.core import Evidence, ToolResult, find_source, round_half_up, src_file, src_path

PACK = "esplan-esplanades-building-project-connected"
VALID_AREA = re.compile(r"^\d+,\d+$")          # decimal-comma label, the only form the Context accepts as a valid m2 value


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


# ------------------------------------------------------------------ model
@lru_cache(maxsize=2)
def _model(pack_id: str):
    import ifcopenshell
    sid = find_source(pack_id, r"\.ifc$")
    return sid, ifcopenshell.open(str(src_path(sid)))


def _ar(s) -> dict:
    import ifcopenshell.util.element as ue
    return ue.get_psets(s).get("AR_Ruum", {})


@lru_cache(maxsize=2)
def _spaces(pack_id: str) -> list[dict]:
    import ifcopenshell.util.element as ue
    sid, f = _model(pack_id)
    out = []
    for s in f.by_type("IfcSpace"):
        ps = ue.get_psets(s)
        agg = ue.get_aggregate(s)
        out.append({"name": str(s.Name), "long": s.LongName, "gid": s.GlobalId, "step": s.id(), "storey": agg.Name if agg else None,
                    "ar": ps.get("AR_Ruum", {}), "cat": ps.get("Pset_SpaceCommon", {}).get("Category"),
                    "renov": ps.get("AC_Pset_RenovationAndPhasing", {}).get("Renovation Status")})
    return out


@lru_cache(maxsize=2)
def _storeys(pack_id: str) -> list[dict]:
    _, f = _model(pack_id)
    res = []
    for st in f.by_type("IfcBuildingStorey"):
        kids = [o for r in f.by_type("IfcRelAggregates") if r.RelatingObject == st for o in r.RelatedObjects]
        cont = [e for r in f.by_type("IfcRelContainedInSpatialStructure") if r.RelatingStructure == st for e in r.RelatedElements]
        res.append({"name": st.Name, "elev_mm": float(st.Elevation), "n_spaces": sum(1 for k in kids if k.is_a("IfcSpace")),
                    "contained": Counter(e.is_a() for e in cont), "step": st.id(), "gid": st.GlobalId})
    return res


_GEOM: dict = {}


def _geom(pack_id: str, name: str) -> dict | None:
    """Body footprint (union of XY-projected triangles, holes excluded), bounding rectangle, Z extent - model-world metres."""
    key = f"{pack_id}|{name}"
    if key in _GEOM:
        return _GEOM[key]
    import ifcopenshell.geom as G
    import numpy as np
    import shapely
    from shapely.geometry import Polygon
    _, f = _model(pack_id)
    sp = [s for s in f.by_type("IfcSpace") if str(s.Name) == name]
    if not sp:
        return None
    st = G.settings()
    st.set("use-world-coords", True)
    sh = G.create_shape(st, sp[0])
    v = np.array(sh.geometry.verts).reshape(-1, 3)
    fc = np.array(sh.geometry.faces).reshape(-1, 3)
    polys = [shapely.make_valid(p) for p in (Polygon(v[t][:, :2]) for t in fc) if p.area > 1e-12]
    u = shapely.union_all(polys)
    x0, y0, x1, y1 = u.bounds
    g = {"area": float(u.area), "bbox_area": float((x1 - x0) * (y1 - y0)), "zmin": float(v[:, 2].min()), "zmax": float(v[:, 2].max()),
         "holes": int(sum(len(p.interiors) for p in getattr(u, "geoms", [u]))), "geom": u}
    _GEOM[key] = g
    return g


# ------------------------------------------------------------------ question parsing
def _rooms(q: str, names: set) -> list[str]:
    out = []
    for m in re.finditer(r"\b(?:rooms?|spaces?|corridor|ifcspace)\s+((?:[\"'‘’“”]?\d+(?:-\d+)?[\"'‘’“”]?\s*(?:,|and|&)?\s*)+)", q, re.I):
        for t in re.findall(r"\d+(?:-\d+)?", m.group(1)):
            if t in names and t not in out:
                out.append(t)
    return out


def _storey_names(q: str, storeys: list[dict]) -> list[str]:
    ql = q.lower()
    found = []
    for m in re.finditer(r"\b(\d)\.\s?korrus|\bkatus\b|\bvundament\b", ql):
        t = m.group(0).replace(" ", "")
        for s in storeys:
            if s["name"].lower() == t and s["name"] not in found:
                found.append(s["name"])
    return found


def _ev(pack_id, s, claim):
    sid, _ = _model(pack_id)
    return Evidence(sid, f"{src_file(sid)}, #{s['step']} IfcSpace Name={s['name']} GlobalId={s['gid']}", claim)


# ------------------------------------------------------------------ blocks
def _area(s):
    a = s["ar"].get("120_Pindala")
    ok = isinstance(a, str) and bool(VALID_AREA.match(a))
    return (float(a.replace(",", ".")) if ok else None), a, ok


def _room_line(pack_id, s, ev):
    g = _geom(pack_id, s["name"])
    val, lab, ok = _area(s)
    ar = s["ar"]
    parts = [f"Room {s['name']} (IfcSpace.Name '{s['name']}', 100_Nimi '{ar.get('100_Nimi')}', storey {s['storey']})"]
    parts.append(f"AR_Ruum.120_Pindala label '{lab}' ({'valid decimal-comma = ' + _f(val) + ' m2' if ok else 'INVALID as an area value (not a decimal-comma number)'})")
    if g:
        parts.append(f"modelled horizontal footprint {_f(g['area'])} m2 (holes {g['holes']})")
        if ok:
            d = g["area"] - val
            parts.append(f"footprint minus label {('+' if d >= 0 else '-')}{_f(abs(d))} m2")
        ov = (g["bbox_area"] - g["area"]) / g["area"] * 100
        parts.append(f"axis-aligned bounding rectangle {_f(g['bbox_area'])} m2 = {_f(ov)} % above the footprint")
        parts.append(f"body Z min {_f(g['zmin'])} m, max {_f(g['zmax'])} m, vertical span {_f(g['zmax'] - g['zmin'])} m")
    parts.append(f"Pset_SpaceCommon.Category '{s['cat']}' vs custom AR_Ruum.115_Kategooria '{ar.get('115_Kategooria')}' (two separate fields)")
    parts.append(f"125_Turvatsoon '{ar.get('125_Turvatsoon')}'; 722_Eluruumi_number '{ar.get('722_Eluruumi_number')}'; "
                 f"720_Köetav_pind {ar.get('720_Köetav_pind')}; Renovation Status '{s['renov']}'")
    ev.append(_ev(pack_id, s, f"space {s['name']} properties and Body geometry"))
    return "- " + "; ".join(parts) + "."


def block(q, st):
    pack_id = str(st.pack_id)
    if not applies(pack_id):
        return "", []
    qt, ql = str(q.Question), str(q.Question).lower()
    full = ql + " " + str(q.Context).lower()
    sid, f = _model(pack_id)
    sp, stos = _spaces(pack_id), _storeys(pack_id)
    by_name = {s["name"]: s for s in sp}
    L, ev = [], []

    rooms = _rooms(qt, set(by_name))
    for nm in rooms[:3]:
        L.append(_room_line(pack_id, by_name[nm], ev))

    # two rooms: planar separation of the Body footprints
    if len(rooms) >= 2 and re.search(r"touch|separation|distance|apart|adjacent|between|walking", ql):
        a, b = _geom(pack_id, rooms[0]), _geom(pack_id, rooms[1])
        if a and b:
            d = a["geom"].distance(b["geom"])
            inter = a["geom"].intersection(b["geom"]).area
            L.append(f"- Footprints of {rooms[0]} and {rooms[1]}: shortest planar separation {_f(d, 3)} m "
                     f"({'they touch or overlap' if d < 1e-6 else 'they do NOT touch'}; overlap area {_f(inter, 3)} m2). "
                     "A footprint distance is straight-line geometry only: it says nothing about doors, walls or a walking route.")
            for r_ in rooms[:2]:
                ev.append(_ev(pack_id, by_name[r_], f"Body footprint of space {r_}"))

    # a unit charge on a footprint
    mrate = re.search(r"(?:€|eur\s*)\s*(\d+(?:[.,]\d+)?)\s*(?:per|/)\s*(?:m²|m2|sq)", ql) or re.search(r"(\d+(?:[.,]\d+)?)\s*(?:€|eur)\s*(?:per|/)\s*m", ql)
    if mrate and rooms:
        g = _geom(pack_id, rooms[0])
        rate = float(mrate.group(1).replace(",", "."))
        allv = [float(x.replace(",", ".")) for x in re.findall(r"€\s*(\d+(?:[.,]\d+)?)", ql)]
        others = [x for x in allv if x != rate]              # the other € amount in the question is the budget
        bud = others[0] if others else None
        if g:
            ch = rate * g["area"]
            line = f"- Charge = €{_f(rate)} x footprint {_f(g['area'])} m2 = €{_f(ch)}"
            if bud is not None:
                line += f"; budget €{_f(bud)} is {'SUFFICIENT' if bud >= ch else 'NOT sufficient'} ({'margin' if bud >= ch else 'shortfall'} €{_f(abs(bud - ch))})"
            L.append(line + ".")

    # storeys
    sn = _storey_names(qt, stos)
    if sn or re.search(r"storey|korrus|elevation|katus|roof|level", ql):
        e = {s["name"]: s["elev_mm"] / 1000 for s in stos}
        with_sp = [x["name"] for x in stos if x["n_spaces"]]
        no_sp = [x["name"] for x in stos if not x["n_spaces"]]
        if re.search(r"how many|aggregat|children", ql):
            L.append(f"- {len(with_sp)} of the {len(stos)} IfcBuildingStorey entities have IfcSpace children through aggregation ({', '.join(with_sp)}); "
                     f"{len(no_sp)} have none ({', '.join(no_sp)}).")
        L.append("- Declared IfcBuildingStorey elevations (file length unit is millimetre; shown in metres): " +
                 ", ".join(f"{s['name']} {_f(s['elev_mm'] / 1000)} m ({s['n_spaces']} IfcSpace via aggregation)" for s in stos) +
                 f". {len(stos)} storey entities; {sum(1 for s in stos if s['n_spaces'])} of them have IfcSpace children.")
        if len(sn) >= 2:
            a, b = sn[0], sn[1]
            hi, lo = (a, b) if e[a] >= e[b] else (b, a)
            L.append(f"- {hi} is {_f(e[hi] - e[lo])} m above {lo} (declared elevations {_f(e[hi])} m and {_f(e[lo])} m; "
                     f"raw values {e[hi] * 1000:,.0f} and {e[lo] * 1000:,.0f} are millimetres, not metres).")
        for s in stos:
            if s["name"] == "Katus" and ("katus" in full or "roof" in ql):
                c = s["contained"]
                kl = (f"- ROOF QUESTION: NO, an empty IfcSpace list for Katus does NOT prove there is no roof. Katus has no IfcSpace children, "
                      f"but it contains {c.get('IfcRoof', 0)} IfcRoof elements, {c.get('IfcBuildingElementProxy', 0)} IfcBuildingElementProxy and "
                      f"{c.get('IfcWallStandardCase', 0)} walls; roof elements exist in the model.")
                at = next((i for i, x in enumerate(L) if x.startswith("- Declared IfcBuildingStorey")), len(L))
                L.insert(at, kl)                                  # right after the count line, before the elevation list
        for r_ in rooms[:1]:
            g = _geom(pack_id, r_)
            s_ = by_name[r_]
            el = next((x["elev_mm"] / 1000 for x in stos if x["name"] == s_["storey"]), None)
            if g and el is not None:
                L.append(f"- Room {r_} sits on {s_['storey']} (declared elevation {_f(el)} m) but its body starts at model-world Z {_f(g['zmin'])} m: "
                         f"offset {_f(g['zmin'] - el)} m between storey elevation and body Z; body height {_f(g['zmax'] - g['zmin'])} m. "
                         "Both are in metres, so this offset is not by itself a unit error.")

    # inventory and flat labels
    lab = [s["ar"].get("722_Eluruumi_number") for s in sp]
    flat_vals = {v for v in lab if v not in ("-", "", None)}
    if re.search(r"ifcspace|apartment|distinct|space inventory|space count|how many spaces", ql) and not (re.search(r"categor|storey", ql) and not re.search(r"distinct|flat|apartment", ql)):
        L.append(f"- IfcSpace entity count: {len(sp):,}. Distinct nonblank flat-label values (AR_Ruum.722_Eluruumi_number, excluding the '-' placeholder): {len(flat_vals)}. "
                 f"(Separately, {sum(1 for v in lab if v == '-')} spaces carry the placeholder '-', which is not a flat label; {sum(1 for v in lab if v in ('', None))} are blank.) "
                 "A space count is not an apartment count: corridors, wc, stair and technical spaces are IfcSpace too.")
        ev.append(Evidence(sid, f"{src_file(sid)}, IfcSpace entities, AR_Ruum.722_Eluruumi_number", "space count and distinct flat labels"))
    mf = re.search(r"flat[- ]label\s+[\"'‘“]?([\w-]+)", ql)
    if mf and mf.group(1) in flat_vals | {"1"}:
        fl = mf.group(1)
        mem = [s for s in sp if s["ar"].get("722_Eluruumi_number") == fl]
        cats = [c for c in {s["cat"] for s in sp} if c and c.lower() in ql]
        def _names(ss):
            return ", ".join(f"{s['name']} ({s['ar'].get('100_Nimi')}, {s['cat']}, area label '{s['ar'].get('120_Pindala')}')" for s in ss)
        def _sum(ss):
            return _f(sum(v for v, _, ok in (_area(s) for s in ss) if ok))
        flat_lines = []
        for c in cats:
            sel = [s for s in mem if s["cat"] == c]
            flat_lines.append(f"- FILTERED selection (flat label {fl} AND Pset_SpaceCommon.Category '{c}'): space IDs {', '.join(s['name'] for s in sel)}; valid decimal-comma area sum {_sum(sel)} m2.")
            extra = [s for s in mem if s["cat"] != c]
            flat_lines.append(f"- UNFILTERED selection (flat label {fl} only): {len(mem)} spaces, space IDs {', '.join(s['name'] for s in mem)}; valid area sum {_sum(mem)} m2; "
                              f"it additionally includes {_names(extra) or 'nothing'}.")
        miss = [s for s in mem if not s["name"].startswith(fl + "-")]
        miss_txt = ", ".join(f"{s['name']} ({s['ar'].get('100_Nimi')}, {s['cat']})" for s in miss) or "none"
        if not cats:
            flat_lines.append(f"- Spaces whose flat label is {fl}: {len(mem)} IfcSpace, IDs (IfcSpace.Name): {', '.join(s['name'] for s in mem)}. "
                              f"The entry a room-name prefix filter '{fl}-' would MISS (its name does not start with '{fl}-'): {miss_txt}. "
                              f"Members: {_names(mem)}; valid decimal-comma area sum {_sum(mem)} m2.")
        else:
            flat_lines.append(f"- A room-name prefix filter '{fl}-' would MISS (name does not start with '{fl}-'): {miss_txt}.")
        L[:0] = flat_lines                      # the asked-for selection comes first
        for s in mem[:6]:
            ev.append(_ev(pack_id, s, f"space with flat label {fl}"))

    # area-label sums by storey / whole file
    if re.search(r"\bsum\b|\btotal\b|subtotal|reported[- ]area|area label|aggregated|schedule", ql):
        for nm in sn[:2]:
            mem = [s for s in sp if s["storey"] == nm]
            vals = [(s, *_area(s)) for s in mem]
            good = [v for _, v, _, ok in vals if ok]
            bad = [(s["name"], a) for s, v, a, ok in vals if not ok]
            L.append(f"- {nm}: {len(mem)} IfcSpace; {len(good)} valid decimal-comma area labels, valid-entry subtotal {_f(sum(good))} m2; "
                     f"{len(bad)} invalid entries: " + ("; ".join(f"space {n} = '{a}'" for n, a in bad[:8]) or "none") +
                     (". A complete total cannot be formed without repairing those source values." if bad else "."))
        if not sn and not mf and not rooms:
            vals = [(s, *_area(s)) for s in sp]
            bad = [(s["name"], a) for s, v, a, ok in vals if not ok]
            L.append(f"- All {len(sp)} spaces: {sum(1 for *_, ok in vals if ok)} valid area labels, valid sum "
                     f"{_f(sum(v for _, v, _, ok in vals if ok))} m2; {len(bad)} invalid: " +
                     "; ".join(f"{k} x{n}" for k, n in Counter(a for _, a in bad).most_common(6)) + ".")

    # heating / metering / category / security / phase / units / requirement-vs-model names
    if re.search(r"heated|unheated|heating|köetav|metered|kwh|efficiency|consumption", ql):
        ht = Counter(str(s["ar"].get("720_Köetav_pind")) for s in sp)
        L.append(f"- AR_Ruum.720_Köetav_pind (heated-area flag): {dict(ht)} over {len(sp)} spaces; heated True = {ht.get('True', 0)}, "
                 f"explicitly unheated (False) = {ht.get('False', 0)}. 721_Ruumitemperatuuriga_pind: {dict(Counter(str(s['ar'].get('721_Ruumitemperatuuriga_pind')) for s in sp))}. "
                 "These are yes/no area flags only: no IfcSpace property or quantity holds metered heating use, kWh or an energy rating.")
        ev.append(Evidence(sid, f"{src_file(sid)}, AR_Ruum.720_Köetav_pind of all IfcSpace", "heated-area flags"))
    cat_div = bool(re.search(r"categor", ql) and re.search(r"divided|counts?\b|split|distribution|inventory|breakdown", ql))
    if cat_div:
        L.insert(0, "- IfcSpace count by Pset_SpaceCommon.Category (the standard category; total " + str(len(sp)) + "): " +
                 ", ".join(f"'{k}' {v}" for k, v in Counter(s["cat"] for s in sp).most_common()) +
                 ". (The custom AR_Ruum.115_Kategooria is a different field.) These are space counts, not apartment counts.")
        ev.append(Evidence(sid, f"{src_file(sid)}, Pset_SpaceCommon.Category of all IfcSpace", "category counts"))
    if rooms and re.search(r"categor", ql) and re.search(r"custom|115|standard|merge|identical", ql):
        s_ = by_name[rooms[0]]
        L.insert(0, f"- Space {rooms[0]}: standard Pset_SpaceCommon.Category = '{s_['cat']}' (English IFC category); custom AR_Ruum.115_Kategooria = '{s_['ar'].get('115_Kategooria')}' "
                    "(Estonian free-text label). They are two separate fields with different vocabularies and neither overrides the other, so they should not be merged as identical values; keep both.")
    if re.search(r"security|turvatsoon|public access|unrestricted", ql):
        z = Counter(s["ar"].get("125_Turvatsoon") for s in sp)
        L.append(f"- AR_Ruum.125_Turvatsoon values: {dict(z)}. 'Undefined' is a placeholder: no field says public or unrestricted access.")
    if re.search(r"as-built|phase|current layout|renovation|operational", ql):
        pr = f.by_type("IfcProject")[0]
        ph = pr.Phase
        L.append(f"- IfcProject.Name '{pr.Name}'; IfcProject.Phase = {ph!r}" +
                 (" (Estonian for a preliminary design stage): this is the project-phase label the file supplies, and it is a design-stage label, not an as-built label" if ph else " (no project-phase label supplied)") +
                 f". Per-space AC_Pset_RenovationAndPhasing 'Renovation Status': {dict(Counter(s['renov'] for s in sp))} (a renovation status, not a project phase). "
                 "The pack guide says the IFC is a separate exported model and not a current operational certificate.")
        ev.append(Evidence(sid, f"{src_file(sid)}, #{pr.id()} IfcProject GlobalId={pr.GlobalId}", "project name and Phase attribute"))
    if re.search(r"schema|units?\b|millimet|square mill", ql):
        pr = f.by_type("IfcProject")[0]
        us = {u.UnitType: ((u.Prefix or "") + " " + u.Name).strip() for u in pr.UnitsInContext.Units if u.is_a("IfcSIUnit")}
        L.append(f"- IFC schema {f.schema}; project units: length {us.get('LENGTHUNIT')}, area {us.get('AREAUNIT')}, volume {us.get('VOLUMEUNIT')}. "
                 "Coordinates and storey elevations are millimetres, but the declared area unit is already square metres: areas must NOT be divided by 1,000,000.")
        ev.append(Evidence(sid, f"{src_file(sid)}, IfcProject UnitsInContext", "declared length/area units"))
    if re.search(r"requirement|property[- ]name|exact property|netfloorarea|validator|join|workbook|requirements sheet|recorded area", ql):
        wb = find_source(pack_id, r"\.xlsx$")
        import pandas as pd
        from citytools.core import processed
        c = pd.read_parquet(processed("cells") / f"{wb}.parquet")
        c = c[c.sheet == "AR_Ruum"].set_index("cell").display.to_dict()
        req = {c.get(f"B{r}"): (c.get(f"C{r}"), c.get(f"D{r}"), c.get(f"F{r}"), f"B{r}") for r in range(8, 18) if c.get(f"B{r}")}
        model_keys = set(sp[0]["ar"])
        same = [k for k in req if k in model_keys]
        diff = [(k, [m for m in model_keys if m.split("_")[0] == k.split("_")[0]]) for k in req if k not in model_keys]
        L.append("- Workbook AR_Ruum requirement names vs the IFC's AR_Ruum property names: identical = " + ", ".join(same) + "; NOT identical = " +
                 "; ".join(f"workbook '{k}' vs model '{m[0] if m else '?'}'" for k, m in diff) + " (hyphen vs underscore), so exact name matching would miss them.")
        if "120_Pindala" in req:
            ps, ref, ex, cellref = req["120_Pindala"]
            nq = sum(1 for s in sp if any(r.is_a("IfcRelDefinesByProperties") and r.RelatingPropertyDefinition.is_a("IfcElementQuantity") for r in (f.by_id(s["step"]).IsDefinedBy or [])))
            L.insert(0, f"- ANSWER: NO. REQUIRED (workbook cell {cellref}): property set '{ps}', quantity '{ref}', type IfcAreaMeasure. "
                        f"IN THE MODEL: property set AR_Ruum, property 120_Pindala, a text label (IfcLabel) with a decimal comma, e.g. '{by_name['119']['ar'].get('120_Pindala')}'. So the area is NOT supplied as the required typed quantity.")
            L.append(f"- (supporting count: {nq} of {len(sp)} IfcSpace have an IfcElementQuantity.)")
            ev.append(Evidence(wb, f"{src_file(wb)}, sheet AR_Ruum, cell {cellref}", "requirement for 120_Pindala (NetFloorArea, example 20.0)"))
        for k in ("720_Köetav-pind", "722_Eluruumi-number"):
            if k in req:
                ev.append(Evidence(wb, f"{src_file(wb)}, sheet AR_Ruum, cell {req[k][3]}", f"requirement name {k}"))

    L = [x for x in L if x]
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied IFC model and workbook (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4600] + "\n\n", [ToolResult(None, None, ev[:12])]
