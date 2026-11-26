"""EVALUATION-ONLY smoke set on Test sources (ESA WorldCover pack). Never use to train or tune a model.

Reference values are computed by citytools.raster / geodesic tools (see qaloop.rasterphase) and rounded as the pack
Context says (areas 0.1 km², shares 0.01 pp). Because the agent's fact block uses the same functions, this set tests that
the model reads and states the numbers correctly and cites the right files — NOT independent correctness of the maths.
"""
from .schema import Element

N = lambda name, v, unit=None, tol=0.0, **k: Element(name, "number", v, unit, tol, **k)
B = lambda name, v: Element(name, "bool", v)

CASES = [
    ("what percentage of the supplied eThekwini boundary is actually covered", [N("coverage_pct", 79.99, "%", 0.01)]),
    ("any Mangroves-class cells", [B("has_mangroves", True), N("mangrove_km2", 0.41, "km²", 0.005)]),
    ("multiplied by 100", [N("tree_km2", 320.0, "km²", 0.05)]),
    ("How much larger is the mapped Tree cover", [N("diff_km2", 70.4, "km²", 0.05), N("diff_pct", 28.21, "%", 0.01)]),
    ("different label in the newer map", [N("changed_pct", 22.73, "%", 0.01)]),
    ("what area is labelled Tree cover, and what percentage", [N("tree_km2", 949.8, "km²", 0.05), N("tree_pct", 46.46, "%", 0.01)]),
    ("what percentage is Built-up", [N("built_pct", 18.71, "%", 0.01)]),
    ("move from Tree cover to Built-up", [N("cells", 202172, None, 0.5), N("area_km2", 14.4, "km²", 0.05)]),
    ("tree-cover percentage: one including mapped water", [N("with_water", 13.08, "%", 0.01), N("without_water", 13.19, "%", 0.01)]),
    ("How many Cape Town cells are labelled Tree cover in the 2021 map", [N("cells", 4492815, None, 0.5)]),
    ("newly tree-labelled cells", [N("gained", 1536061, None, 0.5), N("lost", 548425, None, 0.5), N("net", 987636, None, 0.5)]),
    ("which additional 2021 tile", [Element("direction", "text", "south")]),
]

CASES_SEATTLE = [
    ("rectangle area in square metres", [N("area_m2", 1881285.72, "m²", 1), N("density", 3.39, "per m²", 0.01)]),
    ("maximum-return grid value but no class-2", [N("ha", 175.94, "ha", 0.01), B("zero_elev", False)]),
    ("how many records are removed", [N("removed", 2178672, None, 0.5), N("remain", 4194400, None, 0.5)]),
    ("first returns, and give their share", [N("first", 6321269, None, 0.5), N("share", 99.19, "%", 0.01)]),
    ("bare-earth returns only", [N("c2", 419634, None, 0.5), N("min_m", 1.81, "m", 0.01), N("max_m", 9.63, "m", 0.01)]),
    ("each source record only once", [N("unique", 6369670, None, 0.5)]),
    ("How many point records are in this tile", [N("points", 6373072, None, 0.5)]),
    ("how much area does one cell cover", [N("m2", 9.29, "m²", 0.01)]),
    ("highest Z in the file is 848.75", [N("m", 258.70, "m", 0.01)]),
    ("every class-1 return", [N("c1", 1123896, None, 0.5)]),
    ("both teaching-grid values", [N("both", 12985, None, 0.5), N("ge30", 974, None, 0.5)]),
]
