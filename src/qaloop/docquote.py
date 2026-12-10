"""Quote-then-verify reader for document packs (papers, reports). Generic: no question text, ID or answer is stored here.

  1. docretrieve ranks windows (page text with its table header) over the pack's papers for the question;
  2. for each of the best windows the model gets ONE small job: copy the exact lines that give the figure the question asks
     for (or say none) -> one constrained call per window, charged to the budget;
  3. code checks every quote against the window: the quoted words must be in the window text and every number of the
     model's 'value' must be printed in the matched lines; what is shown downstream is the document's own lines, never the
     model's paraphrase; items that fail are dropped;
  4. the final prompt holds only verified lines (plus arithmetic that code does on numbers the question prints).
"""
from __future__ import annotations

import json
import os
import re
from difflib import SequenceMatcher

from citytools.core import ToolResult
from citytools.core import Evidence

from . import docphase, docretrieve
from .llm import Budget, BudgetExceeded

MAX_WINDOWS = int(os.environ.get("QALOOP_DOCWIN", "10"))
KEEP_CALLS = 3                      # calls kept for the final answer, a repair and one spare
WIN_BUDGET = 9000

SCHEMA = {"type": "object", "properties": {"quote": {"type": "string"}, "value": {"type": "string"}},
          "required": ["quote", "value"], "additionalProperties": False}

SYS = """You read ONE excerpt from a paper or report. The user asks a question. Find the line(s) of the excerpt that print a figure or statement the question asks for.
Copy those line(s) word for word into "quote" (at most 300 characters; for a table row copy the whole row) and write the key value, with its unit, into "value".
If the excerpt prints nothing that the question asks for, use an empty "quote" and an empty "value". Never use words that are not in the excerpt."""

RULES = """ANSWER RULES (documents)
- Answer every part of the question, in the order asked. Start with the direct answer (Yes / No when it is a yes-no question).
- Use ONLY the verified lines below (copied from the paper). State each number exactly as printed, with its unit, place and year.
- If a quoted figure contradicts the question's premise, say what the paper prints and where (page).
- Use the CALCULATIONS lines for derived numbers; do not do arithmetic yourself. Say "not stated" only if no line prints the figure.
- Name the page (and table or figure) the number comes from. 2-5 sentences."""


def _words(s: str) -> list[str]:
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s.lower())
    s = re.sub(r"-\s*\n\s*", "", s)
    return re.findall(r"[a-z0-9]+(?:[.][0-9]+)?|[%±]", s)


def _nums(s: str) -> set[str]:
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    out = set()
    for m in re.findall(r"\d+(?:\.\d+)?", s):
        out.add(m)
        if "." in m:
            out.add(m.rstrip("0").rstrip("."))
    return out


def verify(quote: str, value: str, window_text: str):
    """Return the window's own lines that match the quote, or None. The quoted words must be found in the window, in order,
    and every number in 'value' must be printed in the matched lines."""
    qw = _words(quote)
    if len(qw) < 3:
        return None
    lines = [l for l in window_text.split("\n") if l.strip()]
    best = None
    for i in range(len(lines)):
        for j in range(i + 1, min(len(lines), i + 4) + 1):
            seg = " ".join(lines[i:j])
            sw = _words(seg)
            if not sw:
                continue
            m = SequenceMatcher(None, qw, sw, autojunk=False)
            matched = sum(b.size for b in m.get_matching_blocks())
            cov = matched / len(qw)
            prec = matched / max(1, len(sw))
            score = cov - 0.15 * max(0.0, 1 - prec) - 0.02 * (j - i)
            if cov >= 0.85 and (best is None or score > best[0]):
                best = (score, i, j)
    if best is None:
        return None
    seg = "\n".join(lines[best[1]:best[2]])
    vn = _nums(value)
    if vn and not vn <= _nums(seg):
        return None
    return seg


def _ask(llm, budget: Budget, question: str, w: dict, file_of: dict) -> dict | None:
    head = f"\n(under: {w['head']})" if w.get("head") and w["head"] not in w["text"] else ""
    cols = f"\ncolumns: {w['cols']}" if w.get("cols") and w["cols"] not in w["text"] else ""
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": f"QUESTION: {question}\n\nEXCERPT ({file_of.get(w['doc'], w['doc'])}, page {w['page']}){head}{cols}\n{w['text']}"}]
    try:
        raw = llm.chat(msgs, budget, purpose="doc_quote", schema=SCHEMA, max_tokens=140)
        d = json.loads(raw)
    except BudgetExceeded:
        raise
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    return {"quote": str(d.get("quote", "")), "value": str(d.get("value", ""))}


def block(q, st=None, llm=None, budget: Budget | None = None):
    arts = docphase.articles(q.pack_id)
    if not arts:
        return "", []
    question = str(q.Question)
    keys = list(arts)
    pages = {k: arts[k]["pages"] for k in keys}
    file_of = {k: arts[k]["file"] for k in keys}
    ctx = str(q.Context) if len(arts) == 1 else ""
    wins = docretrieve.retrieve_windows(pages, question, ctx, budget=WIN_BUDGET, per_part=4)
    wins = sorted(wins, key=lambda w: w.get("rank", 999))
    parts = ["## Computed by code — VERIFIED LINES FROM THE PAPERS (answer from this block)"]
    calc_lines = docphase.question_calcs(question)
    if calc_lines:
        parts.append("CALCULATIONS (arithmetic by code):\n" + "\n".join("- " + x for x in calc_lines))
    parts.append(RULES)
    found: list[dict] = []
    tried = 0
    if llm is not None and budget is not None:
        for w in wins[:MAX_WINDOWS]:
            if budget.calls_left <= KEEP_CALLS:
                break
            tried += 1
            r = _ask(llm, budget, question, w, file_of)
            if not r or not r["quote"].strip():
                continue
            seg = verify(r["quote"], r["value"], w["text"])
            if seg and not any(seg == f["lines"] and w["page"] == f["page"] for f in found):
                found.append({"doc": w["doc"], "page": w["page"], "lines": seg, "head": w.get("head", ""), "cols": w.get("cols", "")})
    if found:
        out = []
        for f in found:
            head = f" — {f['head']}" if f["head"] and f["head"] not in f["lines"] else ""
            cols = f"\n  columns: {f['cols']}" if f["cols"] and f["cols"] not in f["lines"] else ""
            out.append(f"[{file_of[f['doc']]}, page {f['page']}{head}]{cols}\n{f['lines']}")
        parts.append("VERIFIED LINES (copied from the paper, physical PDF page):\n" + "\n\n".join(out))
    else:
        # nothing verified: show the two best windows so the model still has the paper's own text
        parts.append("EXCERPTS (paper, physical PDF page; no line was verified):\n" + docretrieve.render(wins[:2], file_of))
    ev, seen = [], set()
    for f in found:
        key = (f["doc"], f["page"])
        if key in seen:
            continue
        seen.add(key)
        first = next((l for l in f["lines"].split("\n") if len(l) > 15), f["lines"][:120])
        ev.append(Evidence(arts[f["doc"]]["sid"], f"{arts[f['doc']]['file']}, page {f['page']}", docphase._snippet(first)))
        if len(ev) >= 4:
            break
    if not ev:
        for w in wins[:2]:
            first = next((l for l in w["text"].split("\n") if len(l) > 25), w["text"][:120])
            ev.append(Evidence(arts[w["doc"]]["sid"], f"{arts[w['doc']]['file']}, page {w['page']}", docphase._snippet(first)))
    tr = ToolResult(value=f"document quotes: {len(found)} verified of {tried} windows read", evidence=ev, notes=calc_lines)
    return "\n\n".join(parts) + "\n\n", [tr]
