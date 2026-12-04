"""Capability router: pick, by meaning, which of a phase's code functions a question asks for.

A phase first tries its exact phrase rules. When none fires (the question is worded differently), `pick` makes ONE constrained model call
(charged to the per-question budget) that chooses a capability id from a short menu of plain descriptions, or 'none'. The phase then runs the
code for that capability, so the numbers still come from the data; the model only chooses the function. Opt-out: QALOOP_INTENT=0.
"""
from __future__ import annotations

import json
import os

from .llm import BudgetExceeded

SYSTEM = ("You route a user question to ONE code function. Each function has an id and a description. Choose the function whose description "
          "matches what the question is asking for, judging by meaning and not by exact words. If none of the functions matches the question, "
          "answer none. Reply with JSON only.")


_CACHE: dict = {}
K = int(os.environ.get("QALOOP_INTENT_K", "5"))
MARGIN = float(os.environ.get("QALOOP_INTENT_MARGIN", "0.10"))
MIN_SIM = float(os.environ.get("QALOOP_INTENT_MIN", "0.56"))


def _words(t: str) -> set[str]:
    import re
    return {w[:6] for w in re.findall(r"[a-z0-9]{3,}", t.lower())}


def rank(question: str, menu: dict[str, str]) -> list[tuple[str, float]]:
    """Capabilities ordered by similarity to the question (bge-m3 embeddings when available, else word overlap)."""
    try:
        from citytools import retrieve
        if retrieve.dense_available():
            key = ("emb", tuple(menu.items()))
            if key not in _CACHE:
                _CACHE[key] = retrieve._encode(list(menu.values()), "passage")
            qe = retrieve._encode([question], "query")[0]
            sims = _CACHE[key] @ qe
            return sorted(zip(menu, map(float, sims)), key=lambda t: -t[1])
    except Exception:
        pass
    qw = _words(question)
    out = []
    for k, d in menu.items():
        dw = _words(d)
        out.append((k, len(qw & dw) / max(1, len(qw | dw)) * 3))
    return sorted(out, key=lambda t: -t[1])


def pick(st, question: str, menu: dict[str, str], purpose: str = "intent", min_sim: float | None = None) -> str | None:
    if os.environ.get("QALOOP_INTENT", "1") == "0":
        return None
    llm, budget = getattr(st, "llm", None), getattr(st, "budget", None)
    if llm is None or budget is None or budget.calls_left < 2:
        return None
    ranked = rank(question, menu)
    if not ranked or ranked[0][1] < (MIN_SIM if min_sim is None else min_sim):
        return None                                       # nothing in the menu is even close: do not force a function
    sim = dict(ranked)
    top = ranked[0][0]
    menu = {k: menu[k] for k, _ in ranked[:K]}             # the model chooses among the closest few only
    ids = list(menu) + ["none"]
    schema = {"type": "object", "properties": {"function": {"type": "string", "enum": ids}}, "required": ["function"]}
    listing = "\n".join(f"- {k}: {v}" for k, v in menu.items())
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Functions:\n{listing}\n- none: no function above matches the question\n\nQuestion: {question}\n\nWhich function? JSON: {{\"function\": \"<id>\"}}"}]
    try:
        raw = llm.chat(msgs, budget, purpose=purpose, schema=schema, max_tokens=40)
        v = json.loads(raw).get("function")
    except (BudgetExceeded, ValueError, AttributeError, TypeError):
        return None
    if v not in menu:
        return None
    # a model choice far less similar to the question than the closest function is more likely a slip than an insight: keep the closest
    return v if sim[v] >= sim[top] - MARGIN else top
