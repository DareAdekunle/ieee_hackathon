"""The answering pipeline as a LangGraph state graph.

Same behaviour as `agent.answer_question` (the reference implementation), split into nodes:

  retrieve → ifc → sheets → records → lookup → [one node per dataset phase, in the original order] → sql → prompt
  → decide ⇄ tool (the model's JSON action loop; conditional edges) → fallback → check → from_tools → polish → evidence

Every node reuses the code in `agent.py` and the dataset phases unchanged; only the orchestration is a graph. All model calls
still go through `llm.chat(..., budget=...)`, so the 15-call / 12,000-token limits are enforced in one place.
LangGraph is used as a plain in-process orchestrator: no checkpointer, no LangChain model wrappers, no tracing service.

Switch: `QALOOP_GRAPH=1` makes `runner.run` use this graph; the default stays the reference function.
"""
from __future__ import annotations

import os

for _k in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2"):   # never send traces anywhere
    os.environ[_k] = "false"

import json
import re
import time
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from citytools import records, retrieve
from citytools.core import ToolResult, sources
from . import agent as A
from . import tools as T
from . import (bagphase, bikephase, dccphase, desnzphase, docphase, docquote, doctable, dubphase, enbphase, esaphase, ethphase, gtfsphase, grdfphase,
               graphphase, hebphase, ifcphase, loadphase, montrealphase, pointphase, rasterphase, routes, sanbphase, seaphase,
               seremphase, sncfphase, sqlphase, stats19phase, tablephase, toulousephase, ucdphase, vecphase, vicphase)
from .llm import Budget, BudgetExceeded


class State(TypedDict, total=False):
    # inputs / services
    q: Any; llm: Any; budget: Any; k: int; verbose: bool; t0: float
    # question set-up
    ctx: dict; st: Any; menu: list; names: set; schema: dict; schema_nocalc: dict; final_schema: dict
    # facts
    ifc_block: str; ifc_res: list; plan_block: str; plan: list; rec_block: str; rec_ev: list; lock: Any; unlocked: bool
    used: list; auto_res: list; auto_block: str; auto_trace: dict; missing_ready: bool; sql_ok: bool; sql_trace: list; rows_block: str
    # model loop
    msgs: list; trace: list; final: Any; cites: list; guides_src: set; bad_json: int; failed_calls: set; consecutive_errors: int
    done_calls: dict; repeats: int; repairs_left: int; ready: bool; valid_src: set; step: int; cur_step: int; act: dict; route: str
    # after the loop
    allowed: str; vals: list; bad: list
    result: dict


def _env_on(name: str) -> bool:
    return os.environ.get(name, "1") != "0"


# ------------------------------------------------------------------ set-up nodes
def n_retrieve(s: State) -> dict:
    q, llm, budget = s["q"], s["llm"], s["budget"]
    k = s.get("k", 8)
    ctx = retrieve.context(q.pack_id, q.Question, extra=q.Context, k=int(os.environ.get("QALOOP_K") or k),
                           budget_chars=int(os.environ.get("QALOOP_CTXCHARS") or 9000))
    st = T.QState(pack_id=q.pack_id, llm=llm, budget=budget, context=str(q.Context), question=str(q.Question))
    menu = T.menu(st)
    names = {t.name for t in menu}
    schema = dict(A.ACTION_SCHEMA)
    schema["properties"] = dict(A.ACTION_SCHEMA["properties"], action={"type": "string", "enum": sorted(names) + ["final"]})
    schema_nocalc = dict(schema)
    schema_nocalc["properties"] = dict(schema["properties"], action={"type": "string", "enum": sorted(names - {"calc"}) + ["final"]})
    final_schema = {"type": "object", "required": ["action", "answer"],
                    "properties": dict(A.ACTION_SCHEMA["properties"], action={"type": "string", "enum": ["final"]})}
    return {"t0": time.time(), "ctx": ctx, "st": st, "menu": menu, "names": names, "schema": schema, "schema_nocalc": schema_nocalc,
            "final_schema": final_schema, "ifc_block": "", "ifc_res": [], "used": [], "auto_res": [], "unlocked": False,
            "sql_ok": False, "sql_trace": [], "auto_block": "", "auto_trace": {}, "missing_ready": False, "rows_block": ""}


def n_ifc(s: State) -> dict:
    q, st = s["q"], s["st"]
    if _env_on("QALOOP_IFCPHASE") and ifcphase.applies(q.pack_id):
        try:
            blk, res = ifcphase.block(q, st)
            return {"ifc_block": blk, "ifc_res": res}
        except Exception:
            return {"ifc_block": "", "ifc_res": []}
    return {}


def n_sheets(s: State) -> dict:
    plan_block, plan = ("", []) if s["ifc_block"] else A._code_sheets(s["q"])   # the workbook only lists requirements: the model holds the data
    return {"plan_block": plan_block, "plan": plan}


def n_records(s: State) -> dict:
    q = s["q"]
    plan = s["plan"]
    try:
        rec_block, rec_ev = ("", []) if grdfphase.applies(q.pack_id) else records.block(q.pack_id, q.Question)
    except Exception as e:                       # linking must never stop a question
        rec_block, rec_ev = "", []
        plan = list(plan) + [f"records error: {e}"]
    return {"rec_block": rec_block, "rec_ev": list(rec_ev), "plan": plan, "lock": A._lock_target(q)}


def n_lookup(s: State) -> dict:
    q, st, used = s["q"], s["st"], s["used"]
    rec_ev = list(s["rec_ev"])
    if s["ifc_block"]:
        for rr in s["ifc_res"]:
            used.append(rr); rec_ev = rec_ev + list(rr.evidence)
        return {"auto_block": s["ifc_block"], "auto_trace": {}, "missing_ready": False, "rec_ev": rec_ev,
                "sql_trace": [{"action": "raster_facts", "chars": len(s["ifc_block"]), "ifc": True}]}
    auto_block, auto_trace, missing_ready = A._auto_lookup(q, st, s["lock"], used)
    return {"auto_block": auto_block, "auto_trace": auto_trace, "missing_ready": missing_ready, "auto_res": list(used), "rec_ev": rec_ev}


# ------------------------------------------------------------------ dataset-phase nodes
def _phase(cond: Callable[[State], bool], run: Callable[[State], tuple[str, list]], action: str = "raster_facts",
           reraise: bool = False, extra: dict | None = None):
    """One dataset phase: skip unless it applies; append its facts block, results and evidence; errors become trace entries."""
    def node(s: State) -> dict:
        if not cond(s):
            return {}
        auto_block, rec_ev, used, trace = s["auto_block"], list(s["rec_ev"]), s["used"], s["sql_trace"]
        try:
            blk, res = run(s)
            if blk:
                auto_block += blk
                for rr in res:
                    used.append(rr); rec_ev = rec_ev + list(rr.evidence)
                trace.append({"action": action, "chars": len(blk), **(extra or {})})
        except BudgetExceeded:
            if reraise:
                raise
            trace.append({"action": action, "error": "BudgetExceeded"})
        except Exception as e:
            trace.append({"action": action, "error": f"{type(e).__name__}: {e}"[:200]})
        return {"auto_block": auto_block, "rec_ev": rec_ev}
    return node


def _routed(mod, env: str):
    return _phase(lambda s: _env_on(env) and mod.applies(s["q"].pack_id), lambda s: routes.block(mod, s["q"], s["st"]))


def _gtfs_run(s):
    q, st = s["q"], s["st"]
    gblock, gres = ("", [])
    if _env_on("QALOOP_VICPHASE") and vicphase.applies(st.pack_id):
        gblock, gres = vicphase.block(q, st)
    if not gblock:
        gblock, gres = gtfsphase.block(q, st)
    return gblock, gres


def _bag_run(s):
    q, st = s["q"], s["st"]
    b, r = bagphase.block(q, st)
    if not b:
        b, r = seremphase.block(q, st)
    return b, r


def _point_run(s):
    q, st = s["q"], s["st"]
    pblock, pres = ("", [])
    if _env_on("QALOOP_SEAPHASE") and seaphase.applies(st.pack_id):
        pblock, pres = seaphase.block(q, st)
    if not pblock:
        pblock, pres = pointphase.block(q, st)
    return pblock, pres


def _raster_run(s):
    q, st = s["q"], s["st"]
    rblock, rres = ("", [])
    if _env_on("QALOOP_ESAPHASE") and esaphase.applies(st.pack_id):
        rblock, rres = esaphase.block(q, st)
    if not rblock:
        rblock, rres = rasterphase.block(q, st)
    return rblock, rres


def n_doc(s: State) -> dict:
    """Documents: opt-in passage phase; otherwise only the arithmetic on numbers the question prints."""
    q, st = s["q"], s["st"]
    if os.environ.get("QALOOP_DOCPHASE") in ("1", "2", "3", "4") and docphase.applies(st.pack_id):
        auto_block, rec_ev, used, trace = s["auto_block"], list(s["rec_ev"]), s["used"], s["sql_trace"]
        ctx = s["ctx"]
        try:
            dblock, dres = (doctable.block(q, st) if os.environ.get("QALOOP_DOCPHASE") == "4" else ((docquote.block(q, st, s["llm"], s["budget"]) if os.environ.get("QALOOP_DOCPHASE") == "3" else docphase.block2(q, st, s["llm"], s["budget"])) if os.environ.get("QALOOP_DOCPHASE") in ("2", "3") else docphase.block(q, st, s["llm"], s["budget"])))
            if dblock:
                auto_block += dblock
                for rr in dres:
                    used.append(rr); rec_ev = rec_ev + list(rr.evidence)
                trace.append({"action": "raster_facts", "chars": len(dblock), "doc": True})
                if os.environ.get("QALOOP_DOCPHASE") != "4":      # mode 4 keeps the generic retrieved passages
                    ctx = dict(ctx)
                    ctx["text"] = ("## Pack guides (organiser conventions — follow them)\n" + ctx["guides"] +
                                   "\n\n## Sources in this pack\n" + ctx["sources"])
        except BudgetExceeded:
            raise
        except Exception as e:
            trace.append({"action": "raster_facts", "error": f"{type(e).__name__}: {e}"[:200]})
        return {"auto_block": auto_block, "rec_ev": rec_ev, "ctx": ctx}
    if docphase.applies(st.pack_id):
        qc = docphase.question_calcs(str(q.Question))
        if qc:
            s["sql_trace"].append({"action": "doc_arith", "n": len(qc)})
            return {"auto_block": s["auto_block"] + "## Computed by code (arithmetic on numbers printed in the question)\n" +
                    "\n".join("- " + x for x in qc) + "\n\n"}
    return {}


def n_sql(s: State) -> dict:
    """Table / JSON / vector packs with no dedicated facts: ground rows named in the question, then the model's read-only SQL."""
    q, st, ctx, used = s["q"], s["st"], s["ctx"], s["used"]
    if s["auto_block"].strip() or not (st.families() & {"table", "json_records", "cityjson", "vector"}):
        return {}
    auto_block, rec_ev, sql_trace = s["auto_block"], list(s["rec_ev"]), s["sql_trace"]
    sql_ok = False
    try:
        gt = ctx["guides"] if isinstance(ctx.get("guides"), str) else "\n".join(map(str, ctx.get("guides") or []))
        rows_block, rows_res = sqlphase.ground(q, st, used)
        for rr in rows_res:
            used.append(rr); rec_ev = rec_ev + list(rr.evidence)
        try:
            tfacts, tres = tablephase.facts(q, st) if os.environ.get("QALOOP_TABLEPHASE") == "1" else ("", [])
            if tfacts:
                rows_block = tfacts + rows_block
                for rr in tres:
                    used.append(rr); rec_ev = rec_ev + list(rr.evidence)
        except Exception as e:
            sql_trace.append({"action": "table_facts", "error": f"{type(e).__name__}: {e}"[:200]})
        auto_block += rows_block
        if sqlphase.has_lead(rows_block):                  # counts/areas of the named IDs are already computed: no model-written SQL
            sql_block, sql_ok = "", True
            sql_trace.append({"action": "sql_skipped", "reason": "ground lead"})
        else:
            sql_block, sql_trace, sql_ok = sqlphase.run(q, st, s["llm"], s["budget"], used, guide_text=gt, rows_block=rows_block)
        auto_block += sql_block
        if rows_block:
            sql_trace.append({"action": "ground", "chars": len(rows_block)})
    except BudgetExceeded:
        raise
    except Exception as e:
        sql_trace = [{"action": "sql_phase", "error": f"{type(e).__name__}: {e}"[:200]}]
    return {"auto_block": auto_block, "rec_ev": rec_ev, "sql_trace": sql_trace, "sql_ok": sql_ok}


# (node name, node function) in the order the reference implementation runs them
PHASE_NODES: list[tuple[str, Callable]] = [
    ("gtfs", _phase(lambda s: "gtfs" in s["st"].families() or "archive" in s["st"].families(), _gtfs_run, action="gtfs_facts")),
    ("helsinki", _phase(lambda s: "helsinki" in str(s["st"].pack_id), lambda s: graphphase.block(s["q"], s["st"]))),
    ("hebrides", _phase(lambda s: "hebrides" in str(s["st"].pack_id), lambda s: hebphase.block(s["q"], s["st"]))),
    ("bag_seremban", _phase(lambda s: "3dbag" in str(s["st"].pack_id), _bag_run)),
    ("dublin_trees", _routed(dubphase, "QALOOP_DUBPHASE")),
    ("ethekwini", _routed(ethphase, "QALOOP_ETHPHASE")),
    ("ucd", _routed(ucdphase, "QALOOP_UCDPHASE")),
    ("enb", _routed(enbphase, "QALOOP_ENBPHASE")),
    ("bikeshare", _routed(bikephase, "QALOOP_BIKEPHASE")),
    ("trindade", _routed(loadphase, "QALOOP_LOADPHASE")),
    ("desnz", _routed(desnzphase, "QALOOP_DESNZPHASE")),
    ("sncf", _routed(sncfphase, "QALOOP_SNCFPHASE")),
    ("toulouse", _routed(toulousephase, "QALOOP_TOULOUSEPHASE")),
    ("grdf", _routed(grdfphase, "QALOOP_GRDFPHASE")),
    ("dcc", _routed(dccphase, "QALOOP_DCCPHASE")),
    ("montreal", _routed(montrealphase, "QALOOP_MONTREALPHASE")),
    ("stats19", _routed(stats19phase, "QALOOP_STATS19PHASE")),
    ("vector", _phase(lambda s: _env_on("QALOOP_VECPHASE") and vecphase.applies(s["st"].pack_id), lambda s: vecphase.block(s["q"], s["st"]))),
    ("documents", n_doc),
    ("sanborn", _phase(lambda s: "sanborn" in str(s["st"].pack_id), lambda s: sanbphase.block(s["q"], s["st"]), reraise=True)),
    ("pointcloud", _phase(lambda s: "pointcloud" in s["st"].families() and "hebrides" not in str(s["st"].pack_id), _point_run)),
    ("raster", _phase(lambda s: "raster" in s["st"].families() and "hebrides" not in str(s["st"].pack_id), _raster_run)),
    ("sql", n_sql),
]


# ------------------------------------------------------------------ prompt
def n_prompt(s: State) -> dict:
    q, st, ctx, menu = s["q"], s["st"], s["ctx"], s["menu"]
    rec_block, plan_block, auto_block, auto_trace = s["rec_block"], s["plan_block"], s["auto_block"], s["auto_trace"]
    user = (f"QUESTION: {q.Question}\n\nCONTEXT: {q.Context}\n\n{rec_block}{A._file_hints(q)}{plan_block}{auto_block}{ctx['text']}\n\n"
            f"## Tools\n{T.menu_text(menu)}\n\nReturn one JSON action.")
    msgs = [{"role": "system", "content": A.SYSTEM}, {"role": "user", "content": user}]
    trace = ([auto_trace] if auto_trace else []) + s["sql_trace"]
    guides_src = set(sources().loc[list(st.source_ids)].query("role == 'guide'").Source_ID)
    ql_ = str(q.Question).lower()
    rec_ready = bool(rec_block.strip()) and bool(re.search(r"\bhow many\b|\bwhich zone types?\b", ql_)) and not re.search(
        r"area|distance|\bdays\b|percent|share|metre|hectare|between|difference|sum|average|total of", ql_)
    av = str(auto_trace.get("value", "")) if auto_trace else ""
    plain_lookup = bool(re.fullmatch(r"(\d+) of \1 cells", av)) and not re.search(
        r"percent|%|share|change|differen|rise|rose|fell|increase|decrease|average|per journey|ratio|sum\b|add up|compare|between|higher|lower|"
        r"largest|smallest|highest|lowest|closest|which|how much more|how many more", ql_)
    ready = s["missing_ready"] or rec_ready or plain_lookup or s["sql_ok"] or any(
        t.get('action') in ('raster_facts', 'gtfs_facts') and 'error' not in t for t in s["sql_trace"]) or bool(
        av and re.search(r"highest|closest|lowest|minus the sum|combined total of|verdict for|claim check", av) and "ERROR" not in av)
    return {"msgs": msgs, "trace": trace, "final": None, "cites": [], "guides_src": guides_src, "bad_json": 0, "failed_calls": set(),
            "consecutive_errors": 0, "done_calls": {}, "repeats": 0, "repairs_left": 1, "ready": ready,
            "valid_src": set(st.source_ids), "step": 0, "route": "decide"}


# ------------------------------------------------------------------ the action loop
def _loop_next(s: State) -> str:
    """Where to go after a loop node: the reference loop runs `range(MAX_TOOL_STEPS + 2)` iterations."""
    r = s.get("route", "decide")
    if r == "finish":
        return "fallback"
    if r == "decide" and s["step"] >= A.MAX_TOOL_STEPS + 2:       # the limit is checked when the loop would start another iteration
        return "fallback"
    return r


def n_decide(s: State) -> dict:
    q, llm, budget, trace, msgs = s["q"], s["llm"], s["budget"], s["trace"], s["msgs"]
    st, step = s["st"], s["step"]
    ready, auto_block = s["ready"], s["auto_block"]
    try:
        forced = (step >= A.MAX_TOOL_STEPS or budget.calls_left <= 2 or budget.tokens_left < A.FINAL_TOKENS + 200
                  or s["repeats"] >= 3 or (step == 0 and ready))
        if forced:
            msgs.append({"role": "user", "content": "Stop calling tools. Give the final answer now (action: final)." if not ready or step else
                         "The blocks above ('Computed by code', 'Query results computed by code', 'NOT IN THE CHOSEN SHEET', 'Records for identifiers') already hold what this question needs. "
                         "Answer from it now (action: final): every requested number with its unit, then the conclusion."})
        _think = forced and os.environ.get("QALOOP_THINK") == "1" and budget.tokens_left > 9000 and bool(auto_block.strip())
        schema, final_schema = s["schema"], s["final_schema"]
        raw = llm.chat(msgs, budget, purpose="final" if forced else "step", think=_think,
                       schema=(None if _think else final_schema) if forced else (
                           schema if any(r_ is not None and isinstance(r_.value, (int, float)) and not isinstance(r_.value, bool)
                                         for r_ in st.results) or "calc" not in s["names"] or auto_block.strip() else s["schema_nocalc"]),
                       max_tokens=(min(8000, budget.tokens_left - 2500) if _think else A.FINAL_TOKENS) if forced else A.STEP_TOKENS)
        if _think and not str(raw).strip():
            raw = llm.chat(msgs, budget, purpose="final_nothink", schema=final_schema, max_tokens=A.FINAL_TOKENS)
        act = A._parse(raw)
        if act is None and _think and str(raw).strip():
            act = {"action": "final", "answer": str(raw).strip()}
        if act is None:
            bad_json = s["bad_json"] + 1
            trace.append({"step": step, "error": "unparseable reply", "raw": raw[:300]})
            if bad_json >= 2:
                return {"bad_json": bad_json, "route": "finish", "step": step + 1}
            msgs.append({"role": "user", "content": "Your reply was not valid JSON. Reply with one JSON object."})
            return {"bad_json": bad_json, "route": "decide", "step": step + 1}
        msgs.append({"role": "assistant", "content": json.dumps(act, ensure_ascii=False)})
        cites = s["cites"] + (act.get("cite") or [])
        name = str(act.get("action", "")).strip()
        if name == "final" and not forced and s["repairs_left"] > 0 and act.get("answer"):
            allowed_now = "\n".join([str(q.Question), str(q.Context), s["rec_block"], s["plan_block"], auto_block] +
                                    [m["content"] for m in msgs[2:] if m["role"] == "user" and not m["content"].startswith("Check:")] +
                                    A._cited_text(cites, s["ctx"]["hits"]))
            bad_now = A._unsupported(str(act["answer"]), allowed_now, A._result_numbers(st.results))
            if bad_now:
                trace.append({"step": step, "action": "repair", "unsupported": bad_now, "draft": str(act["answer"])[:200]})
                msgs.append({"role": "user", "content": (
                    f"Check: your draft contains numbers or dates that no tool returned: {bad_now[:8]}. Do not guess them. "
                    "Compute each one with a tool now (calc for differences, days between dates, percentages; the earlier "
                    "results are $1, $2 …), then give the final answer; if no tool can give it, leave it out.")})
                return {"cites": cites, "repairs_left": s["repairs_left"] - 1, "route": "decide", "step": step + 1}
        if name == "final" or forced:
            final = act.get("answer") or None
            trace.append({"step": step, "action": "final", "forced": forced, "thought": str(act.get("thought", ""))[:300]})
            return {"cites": cites, "final": final, "route": "finish", "step": step + 1}
        return {"cites": cites, "act": act, "cur_step": step, "route": "tool", "step": step + 1}
    except BudgetExceeded as e:
        trace.append({"error": f"budget: {e}"})
        return {"route": "finish", "step": step + 1}


def n_tool(s: State) -> dict:
    q, budget, trace, msgs, st = s["q"], s["budget"], s["trace"], s["msgs"], s["st"]
    act, step = dict(s["act"]), s["cur_step"]
    failed_calls, done_calls = s["failed_calls"], s["done_calls"]
    repeats, consecutive_errors, unlocked, lock = s["repeats"], s["consecutive_errors"], s["unlocked"], s["lock"]
    valid_src = s["valid_src"]

    def out(**kw):
        base = {"repeats": repeats, "consecutive_errors": consecutive_errors, "unlocked": unlocked, "route": "decide"}
        base.update(kw)
        return base

    try:
        n = len(st.results) + 1
        name = A._fix_tool(str(act.get("action", "")).strip(), act.get("args"))
        act["action"] = name
        gargs, gnote = A._guard_args(name, act.get("args"), valid_src, lock, unlocked)
        if gnote:
            act["args"] = gargs
            trace.append({"step": step, "action": "guard", "note": gnote})
        key = name + "|" + json.dumps(act.get("args") or {}, sort_keys=True, default=str)
        if name == "calc" and isinstance(act.get("args"), dict):
            for k_ in ("a", "b"):
                v_ = act["args"].get(k_)
                if isinstance(v_, str) and re.fullmatch(r"\$-?\d+(?:\.\d+)?", v_.strip()):
                    lit = float(v_.strip()[1:])
                    idx = [i for i, r_ in enumerate(st.results, 1) if r_ is not None and isinstance(r_.value, (int, float))
                           and abs(float(r_.value) - lit) <= 1e-6 * max(1.0, abs(lit)) and i != lit]
                    if idx and not (1 <= lit == int(lit) <= len(st.results)):
                        act["args"][k_] = f"${idx[-1]}"
            key = name + "|" + json.dumps(act.get("args") or {}, sort_keys=True, default=str)
        if name == "calc" and key not in failed_calls:
            pool_text = "\n".join([str(q.Question), str(q.Context), s["rec_block"], s["plan_block"], s["auto_block"]] +
                                  [m["content"] for m in msgs[2:] if m["role"] == "user" and not m["content"].startswith("Check:")])
            pool = A._result_numbers(st.results) + [x for x, _ in A._nums(A._dates(pool_text)[1])]
            lit = [v for k_, v in (act.get("args") or {}).items() if k_ in ("a", "b", "c", "values", "x", "y")
                   for v in (v if isinstance(v, list) else [v])
                   if isinstance(v, (int, float)) and not isinstance(v, bool)]
            made_up = [v for v in lit if not any(abs(abs(float(v)) - abs(y)) <= 0.5 * 10 ** (-2) + 1e-9 * abs(y) for y in pool)]
            if made_up:
                failed_calls.add(key)
                n_ = len(st.results) + 1
                st.results.append(None)
                obs = (f"[{n_}] calc → ERROR: the number(s) {made_up} are not in any tool result or in the question. "
                       "Never type a number from memory: get each one with lookup / lookup_many first, then use $n.")
                trace.append({"step": step, "action": "calc", "args": act.get("args"), "error": obs[:300]})
                msgs.append({"role": "user", "content": f"Observation {obs}\n\nNext JSON action."})
                consecutive_errors += 1
                return out()
        if key in failed_calls:
            repeats += 1
            st.results.append(None)
            obs = (f"[{n}] {name} → SKIPPED: this exact call already failed. Change the arguments (see the earlier "
                   "error for valid labels/sheets), use another tool, or give the final answer.")
            trace.append({"step": step, "action": name, "args": act.get("args"), "error": "repeated failed call"})
            msgs.append({"role": "user", "content": f"Observation {obs}\n\nNext JSON action."})
            consecutive_errors += 1
            return out()
        if key in done_calls:
            repeats += 1
            k0 = done_calls[key]
            st.results.append(st.results[k0 - 1])
            obs = (f"[{n}] {name} → REPEATED: identical to [{k0}] (same result, nothing new). Do not repeat calls. "
                   "Get the next value you need (e.g. the other place or year) or give the final answer.")
            trace.append({"step": step, "action": name, "args": act.get("args"), "error": "repeated call"})
            if repeats >= 2:
                obs += " You have repeated calls twice: give the final answer next."
            msgs.append({"role": "user", "content": f"Observation {obs}\n\nNext JSON action."})
            return out()
        try:
            sid_ = (act.get("args") or {}).get("source_id")
            if name in A.SHEET_TOOLS and sid_ in valid_src and str(sources().loc[sid_, "family"]) != "spreadsheet":
                fam_ = str(sources().loc[sid_, "family"])
                xl_ = [x for x in valid_src if str(sources().loc[x, "family"]) == "spreadsheet"]
                raise T.ToolError(f"{sid_} is a {fam_} source, not a workbook: {name} cannot read it. Use "
                                  + {"table": "columns / find_rows / count / sql", "json_records": "columns / find_rows / count / sql",
                                     "vector": "columns / find_rows / count / area / distance", "gtfs": "gtfs_* tools"}.get(fam_, "grep / the retrieved passages")
                                  + (f" (workbooks in this pack: {xl_[:4]})" if xl_ else ""))
            r = T.run(st, name, act.get("args") or {})
            done_calls[key] = n
            obs, r = A._observe(st, s["used"], n, name, r)
            trace.append({"step": step, "action": name, "args": act.get("args"), "value": str(r.value)[:200],
                          "unit": r.unit, "evidence": r.evidence_lines()[:4]})
            consecutive_errors = 0
        except BudgetExceeded:
            raise
        except Exception as e:
            st.results.append(None)
            failed_calls.add(key)
            consecutive_errors += 1
            if lock and name in A.SHEET_TOOLS:
                unlocked = True
            obs = f"[{n}] {name} → ERROR: {type(e).__name__}: {e}"[:1200]
            if consecutive_errors >= 2:
                obs += ("\nHint: re-read the sheet directory and retrieved material; sheet_view shows a sheet's real "
                        "row labels and headers.")
            trace.append({"step": step, "action": name, "args": act.get("args"), "error": obs[:600]})
        if s.get("verbose"):
            print(obs[:500], "\n")
        msgs.append({"role": "user", "content": f"Observation {obs}\n\nNext JSON action."})
        return out()
    except BudgetExceeded as e:
        trace.append({"error": f"budget: {e}"})
        return out(route="finish")


# ------------------------------------------------------------------ after the loop
def n_fallback(s: State) -> dict:
    """No final answer from the loop: one plain-text call if a call is still affordable."""
    final = s["final"]
    if final is None:
        try:
            s["msgs"].append({"role": "user", "content": "Write only the final answer text (1–4 sentences), following the rules."})
            final = s["llm"].chat(s["msgs"], s["budget"], purpose="final_text", max_tokens=A.FINAL_TOKENS)
        except Exception as e:
            s["trace"].append({"error": f"no final answer: {e}"})
            final = ""
    return {"final": final}


def n_check(s: State) -> dict:
    """Numbers/dates in the answer must come from the tools, the pinned blocks or the question (one rewrite)."""
    q, budget, llm, msgs, trace, st = s["q"], s["budget"], s["llm"], s["msgs"], s["trace"], s["st"]
    final = s["final"]
    allowed = "\n".join([str(q.Question), str(q.Context), s["rec_block"], s["plan_block"], s["auto_block"], s["ctx"]["text"]] +
                        [m["content"] for m in msgs[2:] if m["role"] == "user" and not m["content"].startswith("Check:")] +
                        A._cited_text(s["cites"], s["ctx"]["hits"]))
    vals = A._result_numbers(st.results)
    bad = A._unsupported(final or "", allowed, vals)
    if bad and budget.calls_left >= 1 and budget.tokens_left >= A.FINAL_TOKENS:
        msgs.append({"role": "assistant", "content": json.dumps({"action": "final", "answer": final}, ensure_ascii=False)})
        msgs.append({"role": "user", "content": (
            f"Check: your answer contains numbers or dates that no tool returned: {bad[:8]}. Rewrite the final answer "
            "using only values from the tool results above (or say the sources do not give it). Action: final.")})
        try:
            act = A._parse(llm.chat(msgs, budget, purpose="final_check", schema=s["final_schema"], max_tokens=A.FINAL_TOKENS)) or {}
            alt = act.get("answer")
            if alt:
                bad2 = A._unsupported(alt, allowed, vals)
                trace.append({"action": "final_check", "unsupported": bad, "after": bad2})
                if len(bad2) <= len(bad):
                    final, bad = alt, bad2
        except BudgetExceeded:
            trace.append({"error": "budget: no call left for the answer check"})
    return {"final": final, "allowed": allowed, "vals": vals, "bad": bad}


def n_from_tools(s: State) -> dict:
    """Still untraceable after the rewrite: answer from tool results only (or the facts block's own lines)."""
    bad, final = s["bad"], s["final"]
    if bad:
        s["trace"].append({"action": "answer_from_tools", "dropped_numbers": bad, "model_answer": str(final)[:300]})
        final = A._from_results(s["used"])
        if final.startswith("The supplied sources and tools did not return") and "## KEY FACTS" in s["auto_block"]:
            fl = [x[2:].strip() for x in s["auto_block"].split("\n") if x.startswith("- ")]
            final = " ".join(fl[:2])[:700] or final
        bad = A._unsupported(final, s["allowed"], s["vals"])
    return {"final": final, "bad": bad}


def n_polish(s: State) -> dict:
    """Opt-in answer improvements (best-of-k, append-missing-leads, lead check); all off by default."""
    q, budget, llm, msgs, trace = s["q"], s["budget"], s["llm"], s["msgs"], s["trace"]
    final, bad, auto_block, allowed, vals = s["final"], s["bad"], s["auto_block"], s["allowed"], s["vals"]
    final_schema = s["final_schema"]
    trace.append({"action": "lead_count", "n": len(A._lead_lines(auto_block)), "block_chars": len(auto_block)})
    final = A._apply_lead_fix(s["st"], final, trace, auto_block)
    _k = int(os.environ.get("QALOOP_BESTOFK", "0") or 0)
    if _k > 1 and final and not bad:
        _leads = A._lead_lines(auto_block)
        if _leads:
            ctxq = f"{q.Question} {q.Context}"
            base = [m for m in msgs]
            while base and base[-1].get("role") == "assistant" and '"final"' in str(base[-1].get("content", "")):
                base.pop()

            def _score(ans):
                miss = A._lead_missing(_leads, ans, ctxq)
                unsup = A._unsupported(ans, allowed, vals)
                return (len(miss) + 3 * len(unsup), len(str(ans)))
            best, best_s, tried = final, _score(final), []
            cands = [(final, _score(final))]
            for i in range(_k - 1):
                if budget.calls_left < 2 or budget.tokens_left < A.FINAL_TOKENS + 200:
                    break
                try:
                    act = A._parse(llm.chat(base, budget, purpose="draft", schema=final_schema, max_tokens=A.FINAL_TOKENS, temperature=0.7, seed=101 + i)) or {}
                except BudgetExceeded:
                    break
                alt = act.get("answer")
                if alt:
                    sc = _score(alt)
                    tried.append(sc[0])
                    cands.append((alt, sc))
                    if sc < best_s:
                        best, best_s = alt, sc
            trace.append({"action": "best_of_k", "k": _k, "base_score": _score(final)[0], "drafts": tried, "picked_score": best_s[0]})
            final = best
    if os.environ.get("QALOOP_LEADCHECK") == "append" and final:
        _al = A._lead_lines(auto_block)
        if _al:
            _add = A._append_missing(_al, str(final), f"{q.Question} {q.Context}")
            if _add:
                trace.append({"action": "append_leads", "added": _add[:400]})
                final = str(final).rstrip() + " " + _add
    leads = A._lead_lines(auto_block) if os.environ.get("QALOOP_LEADCHECK") == "1" else []
    if leads and final:
        miss = A._lead_missing(leads, final, f"{q.Question} {q.Context}")
        tries = 0
        while miss and tries < 2 and budget.calls_left >= 1 and budget.tokens_left >= A.FINAL_TOKENS:
            tries += 1
            msgs2 = list(msgs) + [{"role": "assistant", "content": json.dumps({"action": "final", "answer": final}, ensure_ascii=False)},
                                  {"role": "user", "content": (
                                      "Check: your answer does not match the KEY FACTS block. " + "; ".join(miss[:5]) + ". "
                                      "Rewrite the final answer in one to three sentences (start with Yes or No only if the ANSWER line below starts with YES or NO), then copy these values exactly as the "
                                      "KEY FACTS 'ANSWER' line states them: " + " | ".join(l[:350] for l in leads[:2]) + " Action: final.")}]
            try:
                act = A._parse(llm.chat(msgs2, budget, purpose="lead_check", schema=final_schema, max_tokens=A.FINAL_TOKENS)) or {}
                alt = act.get("answer")
                if alt:
                    m2 = A._lead_missing(leads, alt, f"{q.Question} {q.Context}")
                    trace.append({"action": "lead_check", "missing": miss[:5], "after": m2[:5]})
                    if len(m2) < len(miss) and not A._unsupported(alt, allowed, vals):
                        final, miss = alt, m2
            except BudgetExceeded:
                trace.append({"error": "budget: no call left for the lead check"})
                break
        if miss:
            final = re.sub(r"^[-*]\s*(?:KEY:\s*)?ANSWER[^:]*:\s*", "", leads[0]).strip()
            if len(leads) > 1 and len(final) < 400:
                final += " " + re.sub(r"^[-*]\s*(?:KEY:\s*)?ANSWER[^:]*:\s*", "", leads[1]).strip()
            trace.append({"action": "answer_from_lead", "missing": miss[:5]})
    return {"final": final}


def n_evidence(s: State) -> dict:
    """Evidence lines from the tools actually used, the units the model cited and (if thin) the best retrieved units."""
    q, budget, trace, ctx, guides_src = s["q"], s["budget"], s["trace"], s["ctx"], s["guides_src"]
    used, rec_ev = list(s["used"]), list(s["rec_ev"])
    if rec_ev:
        if s["auto_res"] and os.environ.get("QALOOP_EVTIDY", "1") != "0":
            used = [r for r in used if not any(r is a for a in s["auto_res"])]
        used.append(ToolResult(None, None, list(rec_ev)))
    ev, seen = [], set()
    for r in used:
        for e in r.evidence:
            line = re.sub(r"[\r\n]+", " ", e.line())
            if line not in seen:
                seen.add(line); ev.append(line)
    for e in A._cited_units(s["cites"], ctx["hits"], guides_src):
        line = re.sub(r"[\r\n]+", " ", e.line())
        if line not in seen:
            seen.add(line); ev.append(line)
    ans_txt = A._clean_answer(s["final"])
    if len(ev) < 2:
        for e in A._fallback_evidence(ctx["hits"], guides_src, ans_txt):
            line = re.sub(r"[\r\n]+", " ", e.line())
            if line not in seen and len(ev) < 4:
                seen.add(line); ev.append(line)
    _sids = getattr(q, "Source_IDs", None)
    ev = A._with_guide(A._tidy_evidence(ev, ans_txt, str(q.Question), list(_sids) if _sids is not None else []), q)
    return {"result": {"ID": q.ID, "answer": ans_txt, "evidence": ev[:10], "seconds": round(time.time() - s["t0"], 1),
                       "plan_sheets": s["plan"], "unsupported_numbers": s["bad"],
                       **budget.summary(), "steps": len(trace), "trace": trace, "calls_log": budget.log}}


# ------------------------------------------------------------------ the graph
def build():
    g = StateGraph(State)
    chain = [("retrieve", n_retrieve), ("ifc", n_ifc), ("sheets", n_sheets), ("records", n_records), ("lookup", n_lookup)] + PHASE_NODES + [("prompt", n_prompt)]
    for name, fn in chain:
        g.add_node(name, fn)
    g.add_edge(START, chain[0][0])
    for (a, _), (b, _) in zip(chain, chain[1:]):
        g.add_edge(a, b)
    g.add_node("decide", n_decide)
    g.add_node("tool", n_tool)
    for name, fn in (("fallback", n_fallback), ("check", n_check), ("from_tools", n_from_tools), ("polish", n_polish), ("evidence", n_evidence)):
        g.add_node(name, fn)
    g.add_edge("prompt", "decide")
    g.add_conditional_edges("decide", _loop_next, {"decide": "decide", "tool": "tool", "fallback": "fallback"})
    g.add_conditional_edges("tool", _loop_next, {"decide": "decide", "fallback": "fallback"})
    g.add_edge("fallback", "check")
    g.add_edge("check", "from_tools")
    g.add_edge("from_tools", "polish")
    g.add_edge("polish", "evidence")
    g.add_edge("evidence", END)
    return g.compile()


GRAPH = build()


def answer_question(q, llm, budget: Budget | None = None, k: int = 8, verbose: bool = False) -> dict:
    """Same contract as `agent.answer_question`, run through the graph."""
    out = GRAPH.invoke({"q": q, "llm": llm, "budget": budget or Budget(), "k": k, "verbose": verbose},
                       config={"recursion_limit": 400})
    return out["result"]
