"""IFC model tools (ifcopenshell). Locators cite the STEP id, entity type and GlobalId: '#123 IfcWall GlobalId=…'."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from .core import Evidence, ToolResult, src_file, src_path


@lru_cache(maxsize=2)
def model(source_id: str):
    import ifcopenshell
    return ifcopenshell.open(str(src_path(source_id)))


def schema(source_id: str) -> str:
    return model(source_id).schema


def available() -> bool:
    try:
        import ifcopenshell  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=2)
def _step_entities(source_id: str) -> pd.DataFrame:
    """Fallback STEP-text index (no ifcopenshell): step_id, TYPE (upper case), raw attribute text."""
    import re
    rows = []
    pat = re.compile(r"^#(\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*)\);\s*$")
    with open(src_path(source_id), encoding="utf-8", errors="replace") as f:
        buf = ""
        for line in f:
            buf += line.strip()
            if not buf.endswith(";"):
                continue
            m = pat.match(buf)
            if m:
                rows.append((int(m.group(1)), m.group(2), m.group(3)))
            buf = ""
    return pd.DataFrame(rows, columns=["step_id", "TYPE", "args"])


def count_text(source_id: str, ifc_type: str) -> ToolResult:
    """Exact-type entity count from the STEP text (no subtypes). Works without ifcopenshell."""
    df = _step_entities(source_id)
    n = int((df.TYPE == ifc_type.upper()).sum())
    return ToolResult(n, ifc_type, [Evidence(source_id, f"{src_file(source_id)}, {ifc_type.upper()} entities")],
                      ["STEP text count of the exact entity type; subtypes not included"])


def count(source_id: str, ifc_type: str, include_subtypes: bool = True) -> ToolResult:
    if not available():
        r = count_text(source_id, ifc_type)
        r.notes.append("ifcopenshell unavailable: text fallback used")
        return r
    m = model(source_id)
    items = m.by_type(ifc_type, include_subtypes=include_subtypes)
    by = pd.Series([e.is_a() for e in items]).value_counts().to_dict() if items else {}
    return ToolResult(len(items), ifc_type, [Evidence(source_id, f"{src_file(source_id)}, {ifc_type} entities", str(by))],
                      [f"include_subtypes={include_subtypes}"], data=by)


def _container(el):
    for rel in getattr(el, "ContainedInStructure", []) or []:
        return rel.RelatingStructure
    return None


def elements(source_id: str, ifc_type: str = "IfcProduct", psets: bool = True) -> pd.DataFrame:
    """One row per element: step id, type, GlobalId, Name, ObjectType, PredefinedType, container, property sets."""
    import ifcopenshell.util.element as ue
    rows = []
    for e in model(source_id).by_type(ifc_type):
        c = _container(e)
        r = {"step_id": e.id(), "type": e.is_a(), "GlobalId": getattr(e, "GlobalId", None), "Name": getattr(e, "Name", None),
             "ObjectType": getattr(e, "ObjectType", None), "PredefinedType": getattr(e, "PredefinedType", None),
             "container": f"{c.is_a()} {c.Name}" if c else None}
        if psets:
            for pset, props in (ue.get_psets(e) or {}).items():
                for k, v in props.items():
                    if k != "id":
                        r[f"{pset}.{k}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


def storeys(source_id: str) -> pd.DataFrame:
    rows = []
    for s in model(source_id).by_type("IfcBuildingStorey"):
        n = sum(len(rel.RelatedElements) for rel in (s.ContainsElements or []))
        rows.append({"step_id": s.id(), "GlobalId": s.GlobalId, "Name": s.Name, "Elevation": s.Elevation, "elements": n})
    return pd.DataFrame(rows).sort_values("Elevation")


def element_ev(source_id: str, row) -> Evidence:
    return Evidence(source_id, f"{src_file(source_id)}, #{row['step_id']} {row['type']} GlobalId={row['GlobalId']}",
                    str(row.get("Name") or ""))


def header(source_id: str) -> dict:
    if not available():
        import re
        head = open(src_path(source_id), encoding="utf-8", errors="replace").read(6000)
        m = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", head)
        return {"schema": m.group(1) if m else None, "note": "ifcopenshell unavailable: header read as text"}
    h = model(source_id).header
    return {"schema": model(source_id).schema, "file_name": str(h.file_name), "file_description": str(h.file_description)}
