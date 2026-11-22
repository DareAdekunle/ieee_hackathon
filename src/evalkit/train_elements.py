"""Answer elements for the 9 Train questions, written from their published reference answers and evidence.

Used to gate the scorer: reference answer + reference evidence must score ≈ 1.0; a blank answer must score 0.
Anchors use the filenames cited in Train evidence (Train evidence lines name files, not Source_IDs).
"""
from __future__ import annotations

from .schema import Element, anchor

HSY = ("SRC_d0ba40e73d2c", "Paakaupunkiseudun_energiankulutus_1990_ja_2000-2024.xlsx")
B01, B03, B04 = ("SRC_f9068c4ee468", "bus01.ods"), ("SRC_275feba90619", "bus03.ods"), ("SRC_8512b6d57ce4", "bus04ii.ods")
ZONES = ("SRC_4b81bb5b1c48", "zones-2026-06-23.geojson")
TPO_CSV, TPO_GPKG, REG = ("SRC_013eda19f72a", "tpo-trees.csv"), ("SRC_5ddbc42bcd4a", "trees.gpkg"), ("SRC_5b6ce878f23c", "trees-dataset-2026-06-23.csv")


def A(f, loc):
    return anchor(f[0], f[1], loc)


TRAIN_ELEMENTS = {
    "06ffb5b9-30b6-43e1-a4c5-ebbc9303402b": [Element("area_ha", "number", 3.48, "ha", 0.005, anchors=[A(ZONES, "1912/A1")])],
    "0840316b-4488-43bb-9a16-de9ffa445d7c": [
        Element("zero_share_ok", "bool", False, claim="a zero share can be published", anchors=[A(B04, "C26"), A(B04, "D26")]),
        Element("z_means_na", "text", "not applicable", aliases=["not applicable"], anchors=[A(B04, "row 3")]),
        Element("no_split", "regex", [r"(does not|doesn't|cannot|can't|no).{0,60}split|split.{0,40}(not|unavailable)"], anchors=[A(B04, "note 4")])],
    "0b7af6de-5f09-454e-827a-fd995c240b3a": [
        Element("total_gwh", "number", 1964.06, "GWh", 0.005, anchors=[A(HSY, "AA9"), A(HSY, "Z9")]),
        Element("total_pct", "number", 8.07, "%", 0.005, anchors=[A(HSY, "AA9"), A(HSY, "Z9")]),
        Element("same_gwh", "regex", [r"\bno\b|not the same|only|different"], anchors=[A(HSY, "AA11"), A(HSY, "Z11")]),
        Element("residential_gwh", "number", 31.02, "GWh", 0.005, anchors=[A(HSY, "AA11"), A(HSY, "Z11")])],
    "1bbb3964-4f4a-4f94-b78f-a722f8a3e14a": [
        Element("no_one_sided", "regex", [r"\bmatch", r"no .{0,30}only|none .{0,30}only"], anchors=[A(TPO_CSV, "reference"), A(TPO_GPKG, "reference")]),
        Element("no_duplicates", "regex", [r"(no|neither|none|not).{0,40}duplicat"], anchors=[A(TPO_CSV, "reference"), A(TPO_GPKG, "reference")])],
    "1d78cef6-83c0-4e41-8e92-6bc9b8857e41": [
        Element("made", "date", "2018-04-20", anchors=[A(REG, "TPO453")]),
        Element("confirmed", "date", "2018-05-25", anchors=[A(REG, "TPO453")]),
        Element("days", "number", 35, "days", 0, anchors=[A(REG, "TPO453")])],
    "2e0fb2b9-99d3-4f21-bf7a-a56489ce351a": [
        Element("london_pct", "number", 82.85, "%", 0.005, anchors=[A(B01, "H23"), A(B01, "H29")]),
        Element("rest_pct", "number", 87.60, "%", 0.005, anchors=[A(B01, "T23"), A(B01, "T29")]),
        Element("closer", "text", "England outside London", aliases=["England outside London", "rest of England"],
                anchors=[A(B01, "T23"), A(B01, "T29")])],
    "3d9a1704-e43d-4fa9-8a7c-e05bb64fd733": [
        Element("helsinki_share", "number", 45.45, "%", 0.005, anchors=[A(HSY, "AA24"), A(HSY, "AA22")]),
        Element("espoo_share", "number", 51.09, "%", 0.005, anchors=[A(HSY, "AA37"), A(HSY, "AA35")]),
        Element("higher", "text", "Espoo", aliases=["Espoo"], anchors=[A(HSY, "AA37")]),
        Element("gap_pp", "number", 5.64, "percentage points", 0.005, anchors=[A(HSY, "AA24"), A(HSY, "AA37")])],
    "41108499-f2b9-45d4-922b-4ad00a9216e3": [
        Element("km_per_journey", "number", 6.07, "km", 0.005, anchors=[A(B03, "E29"), A(B01, "P29")]),
        Element("nts_year", "number", 2024, None, 0, anchors=[A(B03, "note 1")])],
    "4abd19dd-1b4e-49c8-9463-bf030c2782bc": [
        Element("city", "text", "Helsinki", aliases=["Helsinki"], anchors=[A(HSY, "AA22"), A(HSY, "Z22")]),
        Element("gwh", "number", 1424.36, "GWh", 0.005, anchors=[A(HSY, "AA22"), A(HSY, "Z22")]),
        Element("pct", "number", 10.75, "%", 0.005, anchors=[A(HSY, "AA22"), A(HSY, "Z22")])],
}
