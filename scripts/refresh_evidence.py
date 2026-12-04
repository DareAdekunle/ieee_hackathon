"""Rebuild the evidence of a submission without touching the answers.

    python scripts/refresh_evidence.py BASE OUT

For the packs whose phases now cite exact places (ESA WorldCover, Berlin, Outer Hebrides, 3DBAG/Seremban, Helsinki, Seattle) the evidence lines come straight from
the phase (deterministic, no model call). Every answer then goes through `agent._tidy_evidence` (claims = the answer's first sentence,
retrieval snippets dropped when better lines exist). Run from the repo root with `src` on PYTHONPATH and CITYTOOLS_PROJECT=.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pandas as pd

from evalkit.scorer import parse_submission
from qaloop import agent, bagphase, esaphase, graphphase, hebphase, pointphase, seaphase, seremphase, submission, vecphase


def phase_evidence(row):
    st = types.SimpleNamespace(pack_id=row.pack_id, source_ids=list(row.Source_IDs), llm=None, budget=None, context=str(row.Context), question=str(row.Question))
    pk = str(row.pack_id)
    mods = []
    if "esa-worldcover" in pk: mods = [esaphase]
    elif any(k in pk for k in ("berlin", "fr-rnb", "zurich")): mods = [vecphase]
    elif "hebrides" in pk: mods = [hebphase]
    elif "3dbag" in pk: mods = [bagphase, seremphase]
    elif "helsinki" in pk: mods = [graphphase]
    elif "seattle" in pk or "usgs-3dep" in pk: mods = [seaphase, pointphase]
    for m in mods:
        try:
            b, res = m.block(row, st)
        except Exception:
            continue
        ev = [e.line().replace("\n", " ") for r in res for e in r.evidence]
        if b and ev:
            return ev
    return None


def main(base: str, out: str) -> None:
    pred = {k: {"answer": a, "evidence": ev} for k, (a, ev) in parse_submission(Path(base).read_text(encoding="utf-8")).items()}
    q = pd.read_parquet("data/catalog/questions.parquet").set_index("ID", drop=False)
    changed = 0
    for qid, p in pred.items():
        new = phase_evidence(q.loc[qid])
        if new:
            p["evidence"] = list(dict.fromkeys(new))[:10]; changed += 1
        p["evidence"] = agent._tidy_evidence(p["evidence"], p["answer"], str(q.loc[qid, "Question"]), list(q.loc[qid, "Source_IDs"]))[:10]
    submission.write(pred, Path(out))
    Path(out).with_suffix(".json").write_text(json.dumps({"base": base, "evidence_from_phase": changed}, indent=2), encoding="utf-8")
    print("evidence rebuilt from phases for", changed, "answers;", submission.validate(Path(out)))


if __name__ == "__main__":
    main(*sys.argv[1:])
