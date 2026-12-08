"""Build eval/sets/eval_fail.parquet: failure-type questions from the three Train families (see evalkit/gen_fail.py).

Answers are computed by citytools; no language model writes any answer; no Test material is read.
Run from the repo root:  python scripts/build_eval_fail.py [seed]
Gates: every reference answer + reference evidence must score >= 0.99; a blank answer must score 0.
"""
import hashlib, json, os, random, sys, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["CITYTOOLS_PROJECT"] = str(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from evalkit import audit, build, gen_fail, scorer
from evalkit.schema import QA

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20261208
GEN_VERSION = "evalfail-0.1.0"


def main():
    rows, log = [], []
    for tid, (fn, dom, pack, ctx0, ftype, half, weight) in gen_fail.TEMPLATES.items():
        got, tries, seen = 0, 0, set()
        while got < weight and tries < weight * 12:
            s = SEED + tries + int(hashlib.md5(tid.encode()).hexdigest(), 16) % 100_000
            tries += 1
            try:
                out = fn(random.Random(s))
            except Exception as e:
                log.append((tid, s, f"skip {type(e).__name__}: {e}"[:100])); continue
            q, ans, ev, els, qtype, srcs = out[:6]
            ctx = out[6] if len(out) > 6 else ctx0
            if q in seen:
                continue
            seen.add(q)
            qa = QA(ID=str(uuid.uuid5(build.NS, tid + "|" + q)), Case_ID="", Domain=dom, pack_id=pack, Question=q, Context=ctx,
                    Source_IDs=sorted(set(srcs)), Answer=ans, Evidence=ev, elements=[e.to_dict() for e in els], qtype=qtype,
                    template_id=tid, seed=s, generator_version=GEN_VERSION, Split="EvalFail").to_record()
            qa["failure_type"], qa["half"] = ftype, half
            rows.append(qa); got += 1
        if got < weight:
            print(f"WARNING {tid}: only {got}/{weight} questions")
    df = pd.DataFrame(rows)
    df["Case_ID"] = [str(uuid.uuid5(build.NS, f"{d}|failcase|{i // 4}")) for d, i in zip(df.Domain, range(len(df)))]
    df["audit_type"] = df.Question.map(audit.primary)

    # gates --------------------------------------------------------------------------------------------------------
    ref = {r.ID: (r.Answer, list(r.Evidence)) for r in df.itertuples()}
    blank = {r.ID: ("", []) for r in df.itertuples()}
    g_ref, g_blank = scorer.score_set(df, ref)["overall"], scorer.score_set(df, blank)["overall"]
    print(f"gate: reference {g_ref:.3f} (need >= 0.99) · blank {g_blank:.3f} (need 0)")
    assert g_ref >= 0.99 and g_blank == 0, "scorer gate failed"

    out_dir = ROOT / "eval" / "sets"
    m = build.save(df, out_dir, SEED, name="eval_fail")
    m["built_from"] = "Train families only (dft-bus-2026, hsy-energy-2024, liverpool-tpo-2026); no Test material"
    m["failure_types"] = df.groupby(["failure_type", "half"]).size().rename(lambda x: x).reset_index().values.tolist()
    (out_dir / "eval_fail.manifest.json").write_text(json.dumps(m, indent=1, default=str))
    print(df.groupby(["half", "failure_type"]).size().unstack(0).fillna(0).astype(int))
    print(df.groupby(["half", "Domain"]).size().unstack(0))
    print("rows", len(df), "sha256", m["sha256"][:12])
    for t, s, why in log[:10]:
        print("  log", t, s, why)


main()
