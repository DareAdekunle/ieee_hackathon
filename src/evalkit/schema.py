"""Eval-set records.

A question has one or more *elements* — the facts the judge checks. Each element carries the reference value,
how to recognise it in free text, and the evidence anchors that support it.

Element kinds
- number : value (float), unit (or None), tol (absolute). Matched against numbers in the answer text.
- bool   : value True/False — the answer's yes/no stance on the claim in `claim`.
- text   : value + aliases; matched as normalised substrings.
- date   : ISO date; matched in ISO, '20 April 2018', '20/04/2018' and similar forms.
- regex  : value = list of regex patterns (any must match); for qualitative claims.

Anchors: list of {"src": SOURCE_ID, "file": original filename, "loc": token} — an evidence line supports the
anchor when it names the source (ID or filename) and contains the locator token (e.g. 'H23', 'line 308',
'1912/A1', 'TPO453').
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


def anchor(src: str, file: str, loc: str) -> dict:
    return {"src": src, "file": file, "loc": loc}
