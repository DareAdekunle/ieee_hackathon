"""Eval-set records.

A question has one or more *elements* — the facts the judge checks. Each element carries the reference value,
how to recognise it in free text, and the evidence anchors that support it.

Element kinds
- number : value (float), unit (or None), tol (absolute). Matched against numbers in the answer text.
- bool   : value True/False — the answer's yes/no stance on the claim in `claim`.
- text   : value + aliases; matched as normalised substrings.
- date   : ISO date; matched in ISO, '20 April 2018', '20/04/2018' and similar forms.
- regex  : value = list of regex patterns (any must match); for qualitative claims.
- source_unit_consistency: value has `values` and `unit`; flags selected conflicting units near those values,
  while allowing the source values to be omitted. This is a limited heuristic, not general unit verification.
- crs_consistency: value is the expected EPSG code; flags a conflicting code explicitly attached to a
  British National Grid or BNG label. Other CRS wording is not checked.
  Consistency elements receive no credit when no numeric answer element is correct.

Anchors: list of {"src": SOURCE_ID, "file": original filename, "loc": token} — an evidence line supports the
anchor when it names the source (ID or filename) and contains the locator token (e.g. 'H23', 'line 308',
'1912/A1', 'TPO453'). When an anchor specifies `sheet`, a full match must also name that sheet.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Element:
    name: str
    kind: str
    value: Any
    unit: str | None = None
    tol: float | None = None
    aliases: list[str] = field(default_factory=list)
    claim: str | None = None
    anchors: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if self.kind == "bool":
            self.value = bool(self.value)          # numpy.bool_ -> bool (JSON-safe, identity-safe)
        elif self.kind == "number":
            self.value = float(self.value)

    def to_dict(self):
        return asdict(self)


@dataclass
class QA:
    ID: str
    Case_ID: str
    Domain: str
    pack_id: str
    Question: str
    Context: str
    Source_IDs: list[str]
    Answer: str
    Evidence: list[str]
    elements: list[Element]
    qtype: str
    template_id: str
    seed: int
    generator_version: str
    Split: str = "EvalCore"

    def to_record(self) -> dict:
        d = asdict(self)
        d["elements"] = [e if isinstance(e, dict) else e for e in d["elements"]]
        return d


def anchor(src: str, file: str, loc: str, sheet: str | None = None) -> dict:
    result = {"src": src, "file": file, "loc": loc}
    if sheet is not None:
        result["sheet"] = sheet
    return result
