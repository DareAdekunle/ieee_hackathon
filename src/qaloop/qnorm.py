"""Question-text normaliser shared by the code-made fact phases.

Phases read dates, ordinals and spellings with regexes written for one wording ("16 January 2012"). A reworded question ("Jan 16th, 2012",
"March 25, 2012", "16 Sept 2012") then loses its entities and the phase returns nothing. `norm` rewrites such forms to the canonical
"16 January 2012" (day, full month name, year) and nothing else; text without such forms is returned unchanged. Opt-out: QALOOP_QNORM=0.
"""
from __future__ import annotations

import os
import re

_M = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
_ABBR = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}
_NAME = {m: i + 1 for i, m in enumerate(_M)}
_NAME.update(_ABBR)
_MON = "|".join(sorted(_NAME, key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th)?"


def _full(k: str) -> str:
    return _M[_NAME[k.lower()] - 1].capitalize()


def norm(text: str) -> str:
    if os.environ.get("QALOOP_QNORM", "1") == "0" or not text:
        return text
    t = str(text)
    # "30March" -> "30 March"
    t = re.sub(rf"(?<=\d)(?=(?:{'|'.join(_M)})\b)", " ", t, flags=re.I)
    # "Month D[, ]YYYY" -> "D Month YYYY"
    t = re.sub(rf"\b({_MON})\.?\s+(\d{{1,2}}){_ORD},?\s+(\d{{4}})\b", lambda m: f"{int(m.group(2))} {_full(m.group(1))} {m.group(3)}", t, flags=re.I)
    # "D[th] Mon[.] YYYY" and "D[th] of Month YYYY" -> "D Month YYYY"
    t = re.sub(rf"\b(\d{{1,2}}){_ORD}\s+(?:of\s+)?({_MON})\.?,?\s+(\d{{4}})\b", lambda m: f"{int(m.group(1))} {_full(m.group(2))} {m.group(3)}", t, flags=re.I)
    # "Month YYYY" abbreviations only (full names stay as written)
    t = re.sub(rf"\b({'|'.join(sorted(_ABBR, key=len, reverse=True))})\.?\s+(\d{{4}})\b", lambda m: f"{_full(m.group(1))} {m.group(2)}", t, flags=re.I)
    # "X1 at 0.74", "X6 of 2", "Y1 equal to 3" -> "X1 = 0.74" (feature/response symbols of one-letter + digit)
    t = re.sub(r"\b([XY]\d)\s+(?:at|of|is|are|equals?|equal to|set to|fixed at|=)\s+(?=-?\d)", r"\1 = ", t)
    return t
