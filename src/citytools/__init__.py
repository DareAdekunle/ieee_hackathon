"""citytools — deterministic, LLM-free tools for the GenAI for Good Challenge QA system.

Modules
-------
core        ToolResult/Evidence, catalogue access, exact rounding, percentages, dates, units
cells       spreadsheet cells (stored vs displayed), lookups by row/column label, sheet views
tables      DuckDB over CSV/GTFS/JSON tables, row finding, blanks, key reconciliation
spatial     vector layers: areas in a chosen CRS, geodesic distance/area, circle overlap, validity
raster      WorldCover class areas (geodesic), raster comparison, DSM-DTM statistics, grid stats
pointcloud  LAZ class counts, Z statistics, King County teaching grids
gtfs        service calendars, departures, direct journeys, station pathway routing, nearest stops
geometry3d  3D BAG roof surfaces (3D areas, PV screen), Helsinki CityGML/OSM graph
bim         IFC element counts, properties, storeys
maps        Sanborn sheet OCR boxes, label search, crops, colour sampling
text        pack guides, grep over chunks, exact PDF pages
retrieve    per-pack index of citeable units (BM25 + optional dense), prompt context builder

Every tool that answers something returns a ToolResult(value, unit, evidence, notes, data).
"""
from __future__ import annotations

import inspect

from . import bim, cells, core, geometry3d, gtfs, maps, pointcloud, raster, retrieve, spatial, tables, text  # noqa: F401
from .core import Evidence, ToolResult  # noqa: F401

__version__ = "0.2.0"
MODULES = [core, cells, tables, spatial, raster, pointcloud, gtfs, geometry3d, bim, maps, text, retrieve]


def tool_cards() -> list[dict]:
    """Name, signature and first docstring line of every public tool — for the LLM's tool menu."""
    cards = []
    for m in MODULES:
        for name, fn in inspect.getmembers(m, inspect.isfunction):
            if name.startswith("_") or fn.__module__ != m.__name__:
                continue
            doc = (inspect.getdoc(fn) or "").split("\n")[0]
            cards.append({"tool": f"{m.__name__.split('.')[-1]}.{name}", "signature": str(inspect.signature(fn)), "doc": doc})
        for name, cls in inspect.getmembers(m, inspect.isclass):
            if cls.__module__ != m.__name__ or name in ("Evidence", "ToolResult") or name.startswith("_"):
                continue
            for mn, fn in inspect.getmembers(cls, inspect.isfunction):
                if not mn.startswith("_"):
                    cards.append({"tool": f"{m.__name__.split('.')[-1]}.{name}.{mn}", "signature": str(inspect.signature(fn)),
                                  "doc": (inspect.getdoc(fn) or "").split("\n")[0]})
    return cards
