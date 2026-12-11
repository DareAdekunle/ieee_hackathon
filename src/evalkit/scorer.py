"""Local scorer mirroring the challenge rubric (AGENTS.md §3).

Per element:  score = 0.8·c + 0.2·c·e   with c, e ∈ {0, 0.5, 1}
- c (correctness): the element's value is stated in the answer text (numbers within tolerance and with the right
  unit; booleans by stance; text/date/regex by match). Right number but unit missing → 0.5.
- e (evidence): every anchor cited (source + locator) → 1; some anchor's source cited → 0.5; otherwise 0.
Question = mean of its elements; aggregate = mean over cases within a domain, then the mean of the three domains.

This is a rule-based approximation of an LLM judge. It is strict on numbers and lenient on phrasing; use it to
compare runs, and recalibrate against the public leaderboard (§12.5).
"""
from __future__ import annotations

import re
from datetime import date

import numpy as np
import pandas as pd

from citytools.core import to_date

UNIT_WORDS = {   # every regex group listed for a unit must appear somewhere in the answer
    "%": [r"%|per ?cent"], "percentage points": [r"percentage[- ]points?|\bpp\b|points"],
    "gwh": [r"gwh"], "kwh": [r"kwh"], "ha": [r"hectares?|\bha\b"], "m": [r"\bm\b|metres?|meters?"],
    "km": [r"\bkm\b|kilomet"], "days": [r"days?"], "rows": [r"rows?|records?"], "references": [r"references?|refs?"],
    "tree": [r"trees?|points?"], "zone": [r"zones?"], "orders": [r"orders?"], "million": [r"million|\bm\b"], "billion": [r"billion|\bbn\b"],
    "million vehicle kilometres": [r"million", r"kilomet|\bkm\b"], "£ million": [r"£", r"million"],
}
NEG = r"\b(no|not|cannot|can't|can not|shouldn't|should not|isn't|is not|doesn't|does not|don't|do not|incorrect|invalid|wrong|never|neither|nor)\b"
POS = r"\b(yes|correct|valid|can|does|do|is)\b"
MONTHS = "january february march april may june july august september october november december".split()


def numbers_in(text: str) -> list[float]:
    """All numbers in free text: 1,964.06 · -5.2 · 82.85% · 6.07 · 1 234,5 (space-thousands, decimal comma)."""
    t = text.replace("−", "-").replace(" ", " ")
    out = []
    for m in re.finditer(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?", t):
        s = m.group(0).replace(",", "")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def _has_unit(text: str, unit: str | None) -> bool:
    if not unit:
        return True
    groups = UNIT_WORDS.get(unit.lower(), [re.escape(unit.lower())])
    t = text.lower()
    return all(re.search(g, t) for g in groups)


def _stance(text: str) -> bool | None:
    """True = affirms, False = denies, None = unclear.

    An explicit Yes/No opening any sentence wins (compound answers often give a number first, then 'No — …');
    otherwise negation cues in the first sentence decide."""
    sentences = [x.strip().lower() for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x.strip()]
    for sent in sentences:
        if re.match(r"^\W*no\b", sent):
            return False
        if re.match(r"^\W*yes\b", sent):
            return True
    first = sentences[0] if sentences else ""
    if re.search(NEG, first):
        return False
    if re.search(POS, first):
        return True
    return None


def _dates_in(text: str) -> set[date]:
    found = set()
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        try: found.add(date(int(m[1]), int(m[2]), int(m[3])))
        except ValueError: pass
    for m in re.finditer(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b", text):          # day-first
        try: found.add(date(int(m[3]), int(m[2]), int(m[1])))
        except ValueError: pass
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b", text.lower()):
        found.add(date(int(m[3]), MONTHS.index(m[2]) + 1, int(m[1])))
    for m in re.finditer(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", text.lower()):
        found.add(date(int(m[3]), MONTHS.index(m[1]) + 1, int(m[2])))
    return found


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w%]+", " ", str(s).lower())).strip()


GENERIC_NAME = {"pct", "percent", "share", "total", "days", "day", "gap", "area", "distance", "count", "value", "gwh", "kwh", "km",
                "per", "journey", "journeys", "change", "diff", "rate", "number", "sum", "mean", "avg", "base", "year",
                "rows", "records", "ha", "m", "pp", "left", "kept", "after", "before", "first", "second", "new", "old"}
ENTITY_WINDOW = 70


def _attached(el: dict, answer: str, value: float, tol: float) -> bool:
    """When an element is named after an entity ('london_pct', 'helsinki_share') and the answer mentions that entity,
    the matching number must stand next to it (within ENTITY_WINDOW characters), not beside another entity's name.
    Elements without a distinctive name token, or answers that never mention the entity, are not checked here."""
    toks = [t for t in re.split(r"[_\W]+", str(el.get("name", "")).lower()) if len(t) >= 4 and t not in GENERIC_NAME]
    low = answer.lower().replace("−", "-")
    toks = [t for t in toks if t in low]
    if not toks:
        return True
    for m in re.finditer(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?", low):
        try:
            n = float(m.group(0).replace(",", ""))
        except ValueError:
            continue
        if abs(abs(n) - abs(value)) > tol + 1e-12:
            continue
        a, b = m.start(), m.end()
        if any(abs(lt.start() - a) <= ENTITY_WINDOW or abs(lt.end() - b) <= ENTITY_WINDOW
               for t in toks for lt in re.finditer(re.escape(t), low)
               if not re.search(r"(?:outside|excluding|except|other than|rest of|without)\s+(?:the\s+)?$", low[max(0, lt.start() - 14):lt.start()])):
            return True
    return False


def correctness(el: dict, answer: str) -> float:
    k, v = el["kind"], el["value"]
    if not answer or not answer.strip():
        return 0.0
    if k == "number":
        tol = el.get("tol") if el.get("tol") is not None else 0.005
        tol = max(tol, abs(float(v)) * 1e-9)
        # magnitude match: "fell by 5.20%" states -5.20 correctly; direction is checked by its own element
        hit = any(abs(abs(n) - abs(float(v))) <= tol + 1e-12 for n in numbers_in(answer))
        if not hit:
            return 0.0
        if not _attached(el, answer, float(v), tol):
            return 0.0                                   # right magnitude, but stated for another entity
        return 1.0 if _has_unit(answer, el.get("unit")) else 0.5
    if k == "bool":
        st = _stance(answer)
        return 1.0 if st is not None and st == bool(v) else 0.0
    if k == "text":
        a = _norm(answer)
        return 1.0 if any(_norm(x) in a for x in ([v] + list(el.get("aliases") or []))) else 0.0
    if k == "date":
        return 1.0 if to_date(v) in _dates_in(answer) else 0.0
    if k == "regex":
        pats = v if isinstance(v, (list, tuple)) else [v]
        return 1.0 if any(re.search(p, answer, re.I) for p in pats) else 0.0
    if k == "source_unit_consistency":
        expected = str(v["unit"]).lower().rstrip("s")
        allowed = {"million": "million", "billion": "billion", "pence": "pence"}
        if expected not in allowed:
            raise ValueError(f"Unsupported source unit: {expected}")
        number = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
        pattern = rf"(?<![\w.])(?P<prefix>£\s*)?(?P<value>{number})\s*(?P<unit>millions?|billions?|pence|pounds?)?\b"
        for match in re.finditer(pattern, answer, re.I):
            actual_value = float(match.group("value").replace(",", ""))
            if not any(abs(actual_value - float(x)) <= 1e-8 for x in v["values"]):
                continue
            unit = (match.group("unit") or "").lower().rstrip("s")
            if (unit and unit != expected) or (match.group("prefix") and expected == "pence"):
                return 0.0
        return 1.0
    if k == "crs_consistency":
        label = r"(?:British National Grid|BNG)"
        matches = re.findall(rf"\b{label}\s*\(\s*EPSG\s*:\s*(\d+)\s*\)", answer, re.I)
        return 0.0 if any(code != str(v) for code in matches) else 1.0
    raise ValueError(k)


def _cites(line: str, a: dict) -> tuple[bool, bool]:
    """(source cited, source + locator cited) for one evidence line and one anchor."""
    low = line.lower()
    src_ok = a["src"].lower() in low or a["file"].lower() in low
    if not src_ok:
        return False, False
    if a.get("sheet") and not re.search(
            rf"\bsheet\s+['\"]?{re.escape(str(a['sheet']).lower())}['\"]?(?=$|[\s,;|])", low):
        return True, False
    loc = str(a["loc"]).lower()
    # cell tokens must match as whole tokens (H2 must not match H23); ranges like C26:D26 count for both ends
    if re.fullmatch(r"[a-z]{1,3}\d+", loc):
        return True, bool(re.search(rf"(?<![a-z0-9]){re.escape(loc)}(?!\d)", low))
    return True, loc in low


def evidence_support(el: dict, evidence: list[str]) -> float:
    anchors = el.get("anchors") or []
    if not anchors:
        return 1.0
    full = [any(_cites(l, a)[1] for l in evidence) for a in anchors]
    src = [any(_cites(l, a)[0] for l in evidence) for a in anchors]
    if all(full):
        return 1.0
    return 0.5 if any(full) or any(src) else 0.0


def score_answer(elements: list[dict], answer: str, evidence: list[str]) -> dict:
    numeric_scores = [correctness(el, answer) for el in elements if el["kind"] == "number"]
    rows = []
    for el in elements:
        c = correctness(el, answer)
        if el["kind"] in {"source_unit_consistency", "crs_consistency"}:
            c = min(c, max(numeric_scores, default=0.0))
        e = evidence_support(el, evidence or [])
        rows.append({"element": el["name"], "kind": el["kind"], "c": c, "e": e, "score": 0.8 * c + 0.2 * c * e})
    df = pd.DataFrame(rows)
    return {"score": float(df.score.mean()) if len(df) else 0.0, "elements": df}


def score_set(qs: pd.DataFrame, answers: dict[str, tuple[str, list[str]]]) -> dict:
    """qs: eval records (ID, Case_ID, Domain, elements). answers: ID -> (answer text, evidence lines)."""
    per_q, per_el = [], []
    for r in qs.itertuples():
        ans, ev = answers.get(r.ID, ("", []))
        s = score_answer(list(r.elements), ans, list(ev))
        per_q.append({"ID": r.ID, "Case_ID": r.Case_ID, "Domain": r.Domain, "qtype": getattr(r, "qtype", None),
                      "template_id": getattr(r, "template_id", None), "score": s["score"]})
        per_el.append(s["elements"].assign(ID=r.ID))
    q = pd.DataFrame(per_q)
    case = q.groupby(["Domain", "Case_ID"]).score.mean().reset_index()
    dom = case.groupby("Domain").score.mean()
    return {"overall": float(dom.mean()), "by_domain": dom, "by_case": case, "by_question": q,
            "by_element": pd.concat(per_el, ignore_index=True) if per_el else pd.DataFrame()}


def parse_submission(md: str) -> dict[str, tuple[str, list[str]]]:
    """Parse a submission Markdown (## ID / answer / ### Evidence / - lines) into ID -> (answer, evidence)."""
    out = {}
    for block in re.split(r"(?m)^##\s+(?!#)", md)[1:]:
        head, _, body = block.partition("\n")
        qid = head.strip()
        ans, _, ev = body.partition("### Evidence")
        lines = [l.strip()[2:].strip() for l in ev.splitlines() if l.strip().startswith("- ")]
        out[qid] = (ans.strip(), lines)
    return out
