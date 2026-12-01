"""Build a submission as BASE + overlays of run folders (keeps every merge explicit and repeatable).

    python scripts/overlay_submission.py outputs/submissions/test_20261201_v18.md outputs/submissions/test_20261201_v19.md \
        eval/runs/test_20261201_v19ifc3:all eval/runs/test_20261201_v19ifc19:all eval/runs/test_20261201_v19sql:malformed

Overlay modes: `all` replaces every answer in the run; `malformed` replaces an answer only when the base answer is a raw tool dump,
leaked JSON or "did not return a value" AND the new answer is not. A manifest (.json) next to the output lists what changed.
Run from the repo root with `src` on PYTHONPATH.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from evalkit.scorer import parse_submission
from qaloop import submission

MALFORMED = re.compile(r'^Per the supplied sources|\(\d+ rows\)|^\s*\{\s*"action"|did not return a value|^The supplied sources and tools did not')
DECLINE = re.compile(r"^The sources cannot provide|^The supplied sources and tools did not|did not return a value")


def main(base: str, out: str, *overlays: str) -> None:
    pred = {k: {"answer": a, "evidence": ev} for k, (a, ev) in parse_submission(Path(base).read_text(encoding="utf-8")).items()}
    manifest = {"base": base, "overlays": []}
    for spec in overlays:
        path, _, mode = spec.partition(":")
        mode = mode or "all"
        rows = [json.loads(l) for l in open(Path(path) / "answers.jsonl", encoding="utf-8") if l.strip()]
        changed = skipped = 0
        for r in rows:
            qid, new = r["ID"], str(r["answer"]).strip()
            if qid not in pred or not new:
                continue
            if mode == "malformed" and not (MALFORMED.search(pred[qid]["answer"]) and not MALFORMED.search(new) and not DECLINE.search(new)):
                skipped += 1
                continue
            if new != pred[qid]["answer"]:
                changed += 1
            pred[qid] = {"answer": new, "evidence": r["evidence"]}
        manifest["overlays"].append({"run": path, "mode": mode, "rows": len(rows), "replaced": changed, "kept_base": skipped})
        print(f"{path} [{mode}]: {len(rows)} rows, {changed} replaced, {skipped} kept from base")
    submission.write(pred, Path(out))
    Path(out).with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(submission.validate(Path(out)))


if __name__ == "__main__":
    main(*sys.argv[1:])
