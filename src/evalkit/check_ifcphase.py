"""Independent checks of the numbers `qaloop.ifcphase` puts in the prompt (evaluation only; never used to train or tune a model).

Footprint areas are recomputed from the raw extruded profile (shoelace formula on the IfcPolyline points, in the file's
millimetres) instead of the triangulated mesh; Z extents come from the placement matrices + extrusion depth; counts and sums
come from plain IfcSpace properties read with `ifcopenshell.util.element`, not from qaloop code.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_ifcphase
"""
from __future__ import annotations

import re
import sys
import types

import numpy as np

from citytools.core import find_source, src_path

PACK = "buildings_energy__esplan-esplanades-building-project-connected"


def _facts(question: str, context: str = "") -> str:
    from qaloop import ifcphase
    q = types.SimpleNamespace(Question=question, Context=context, pack_id=PACK)
    return ifcphase.block(q, types.SimpleNamespace(pack_id=PACK))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:500]}")
    return float(m.group(1).replace(",", ""))


def _shoelace_mm2(pts):
    x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2


def run():
    import ifcopenshell
    import ifcopenshell.util.element as ue
    import ifcopenshell.util.placement as up
    f = ifcopenshell.open(str(src_path(find_source(PACK, r"\.ifc$"))))
    sp = {str(s.Name): s for s in f.by_type("IfcSpace")}
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    def brep_faces(s):
        """World-mm corner points of every face loop of the space's faceted brep (placement matrix applied by hand)."""
        rep = next(r for r in s.Representation.Representations if r.RepresentationIdentifier == "Body")
        m = up.get_local_placement(s.ObjectPlacement)
        shell = rep.Items[0].Outer
        faces = []
        for fc in shell.CfsFaces:
            loops = []
            for b in fc.Bounds:
                pts = np.array([list(p.Coordinates) + [1.0] for p in b.Bound.Polygon])
                loops.append((b.is_a("IfcFaceOuterBound"), (m @ pts.T).T[:, :3]))
            faces.append(loops)
        return faces

    for nm in ("119", "3-1", "3-3", "23-2"):
        s = sp[nm]
        t = _facts(f"What is the modelled horizontal footprint and body Z range of room {nm}?")
        faces = brep_faces(s)
        zs = np.concatenate([lp[:, 2] for f_ in faces for _, lp in f_]) / 1000
        flat = [f_ for f_ in faces if all(np.ptp(lp[:, 2]) < 1e-6 for _, lp in f_)]          # horizontal faces
        low = min(flat, key=lambda f_: f_[0][1][0, 2])                                          # the floor face
        area = sum((1 if outer else -1) * _shoelace_mm2(lp[:, :2]) for outer, lp in low) / 1e6
        check(f"{nm} footprint area (shoelace on raw brep floor face)", _num(t, r"footprint ([\d,\.]+) m2"), area, 0.006)
        check(f"{nm} body Z min (raw points x placement)", _num(t, r"body Z min ([\d,\.\-]+) m"), float(zs.min()), 0.006)
        check(f"{nm} body Z max", _num(t, r"max ([\d,\.\-]+) m, vertical"), float(zs.max()), 0.006)

    # counts and sums straight from property sets
    ar = lambda s, k: ue.get_psets(s).get("AR_Ruum", {}).get(k)
    t = _facts("Does counting IfcSpace entities tell us the number of apartments? Give the space count and the number of distinct nonblank flat-label values, excluding the native \"-\" placeholder.")
    check("IfcSpace count", _num(t, r"IfcSpace entity count: ([\d,]+)"), len(f.by_type("IfcSpace")), 0)
    check("distinct flat labels", _num(t, r"excluding the '-' placeholder\): (\d+)\."), len({ar(s, "722_Eluruumi_number") for s in sp.values()} - {"-", "", None}), 0)
    storey_of = lambda s: ue.get_aggregate(s).Name
    good = [float(ar(s, "120_Pindala").replace(",", ".")) for s in sp.values() if storey_of(s) == "2.korrus" and re.fullmatch(r"\d+,\d+", str(ar(s, "120_Pindala")))]
    t = _facts("Can we produce a complete reported-area total for 2.korrus without repairing source values? Give the valid-entry subtotal.")
    check("2.korrus valid subtotal", _num(t, r"valid-entry subtotal ([\d,\.]+) m2"), sum(good), 0.006)
    fl = [s for s in sp.values() if ar(s, "722_Eluruumi_number") == "1" and ue.get_psets(s)["Pset_SpaceCommon"]["Category"] == "Residential and Recreation"]
    t = _facts("For an indicative residential-room area schedule for flat label 1, also require the standard category “Residential and Recreation”. What is the sum?")
    check("flat 1 filtered sum", _num(t, r"FILTERED selection[^\n]*area sum ([\d,\.]+) m2"),
          sum(float(ar(s, "120_Pindala").replace(",", ".")) for s in fl), 0.006)
    stor = {s.Name: s.Elevation for s in f.by_type("IfcBuildingStorey")}
    t = _facts("How far above 1.korrus is the declared 5.korrus level in metres?")
    check("5.korrus - 1.korrus (m)", _num(t, r"is ([\d,\.]+) m above"), (stor["5.korrus"] - stor["1.korrus"]) / 1000, 0.006)
    return out


if __name__ == "__main__":
    res = run()
    for name, ok, detail in res:
        print(("PASS " if ok else "FAIL ") + name + " | " + detail)
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
