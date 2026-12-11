"""Run the agent over a set of questions, save everything, and score eval runs.

A run folder eval/runs/<name>/ holds:
  config.json      model provenance (digest, parameters, quantisation), options, code versions, question set
  answers.jsonl    one line per question: answer, evidence, calls, tokens, seconds, trace (resumable)
  scores.json      local-scorer results (eval sets only)
"""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from citytools.core import project_root

from . import agent
from .llm import Budget


def run_dir(name: str | None = None) -> Path:
    name = name or datetime.now().strftime("%Y%m%d-%H%M%S")
    d = project_root() / "eval" / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _orchestrator() -> dict:
    if os.environ.get("QALOOP_GRAPH") != "1":
        return {"name": "reference (agent.answer_question)"}
    from importlib.metadata import version
    return {"name": "langgraph (qaloop.graph)", "langgraph": version("langgraph"), "langchain-core": version("langchain-core")}


def _git_state() -> dict:
    import subprocess
    try:
        root = Path(__file__).resolve().parents[2]
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True, text=True).stdout.strip())
        return {"commit": c, "dirty": dirty}
    except Exception:
        return {}


def write_config(d: Path, llm, question_set: str, extra: dict | None = None) -> dict:
    import citytools, evalkit
    cfg = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "question_set": question_set,
           "model": llm.info(), "citytools": citytools.__version__, "evalkit": evalkit.__version__,
           "agent": {"max_tool_steps": agent.MAX_TOOL_STEPS, "step_tokens": agent.STEP_TOKENS,
                     "final_tokens": agent.FINAL_TOKENS}, "python": platform.python_version(),
           "orchestrator": _orchestrator(), "git": _git_state(), **(extra or {})}
    (d / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    return cfg


def done_ids(d: Path) -> set:
    p = d / "answers.jsonl"
    if not p.exists():
        return set()
    return {json.loads(l)["ID"] for l in open(p, encoding="utf-8") if l.strip()}


def run(df: pd.DataFrame, llm, d: Path, limit: int | None = None, verbose: bool = False, progress_every: int = 5) -> pd.DataFrame:
    """Answer every question in df not already in d/answers.jsonl (resume-safe). Returns all answers in the run."""
    todo = df[~df.ID.isin(done_ids(d))]
    if limit:
        todo = todo.head(limit)
    t0 = time.time()
    with open(d / "answers.jsonl", "a", encoding="utf-8") as f:
        for i, q in enumerate(todo.itertuples(), 1):
            bud = Budget()
            try:
                if os.environ.get("QALOOP_GRAPH") == "1":          # same pipeline as a LangGraph state graph (qaloop/graph.py)
                    from . import graph
                    rec = graph.answer_question(q, llm, bud, verbose=verbose)
                else:
                    rec = agent.answer_question(q, llm, bud, verbose=verbose)
            except Exception as e:                                 # never lose the run to one question
                rec = {"ID": q.ID, "answer": "", "evidence": [], "calls": bud.calls, "gen_tokens": bud.gen_tokens,
                       "prompt_tokens": bud.prompt_tokens, "within_limits": bud.calls <= bud.max_calls and bud.gen_tokens <= bud.max_tokens,
                       "seconds": 0, "steps": 0, "trace": [{"error": f"{type(e).__name__}: {e}"}]}
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); f.flush()
            if progress_every and i % progress_every == 0:
                el = time.time() - t0
                print(f"{i}/{len(todo)} done · {el / i:.1f}s per question · ~{el / i * (len(todo) - i) / 60:.0f} min left")
    return load(d)


def load(d: Path) -> pd.DataFrame:
    p = d / "answers.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []
    return pd.DataFrame(rows).drop_duplicates("ID", keep="last") if rows else pd.DataFrame()


def score(answers: pd.DataFrame, qs: pd.DataFrame, d: Path | None = None) -> dict:
    """Score a run against an eval set with the local scorer; also budget compliance and failure breakdowns."""
    from evalkit import scorer
    amap = {r.ID: (r.answer, list(r.evidence)) for r in answers.itertuples()}
    sub = qs[qs.ID.isin(amap)]
    res = scorer.score_set(sub, amap)
    by_q = res["by_question"].merge(answers[["ID", "calls", "gen_tokens", "seconds"]], on="ID")
    out = {"overall": res["overall"], "by_domain": res["by_domain"].round(4).to_dict(), "n": len(sub),
           "budget": {"max_calls": int(answers.calls.max()), "max_gen_tokens": int(answers.gen_tokens.max()),
                      "mean_calls": round(float(answers.calls.mean()), 2), "mean_gen_tokens": round(float(answers.gen_tokens.mean()), 1),
                      "all_within_limits": bool(answers.within_limits.all()), "mean_seconds": round(float(answers.seconds.mean()), 1)}}
    if "template_id" in by_q:
        out["by_template"] = by_q.groupby("template_id").score.mean().round(3).sort_values().to_dict()
    el = res["by_element"]
    if len(el):
        out["by_element_kind"] = el.groupby("kind")[["c", "e", "score"]].mean().round(3).to_dict(orient="index")
    if d is not None:
        (d / "scores.json").write_text(json.dumps(out, indent=1, default=str))
        by_q.to_csv(d / "scores_by_question.csv", index=False)
        el.to_csv(d / "scores_by_element.csv", index=False)
    out["_by_question"], out["_by_element"] = by_q, el
    return out
