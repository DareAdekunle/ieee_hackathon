"""Run or resume a committed-code Test inference and validate its submission."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from citytools.config import SOURCE_DATA_DIR
from citytools.core import catalog_dir, data_dir, project_root, questions
from qaloop import llm, runner, submission


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Unique run name; reuse it only to resume the same run.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.name):
        parser.error("run name may contain only letters, digits, underscores and hyphens")
    root = project_root()
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "src", "scripts"],
        cwd=root, text=True,
    )
    if status.strip():
        raise RuntimeError("Commit or remove source/script changes before the reproducible run:\n" + status)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    template = SOURCE_DATA_DIR / "SampleSubmission.md"
    ids = submission.template_ids(template)
    test = questions()
    test = test[test.Split == "Test"].reset_index(drop=True)
    if len(ids) != 600 or len(set(ids)) != 600 or set(test.ID) != set(ids):
        raise ValueError("The template and catalogue must contain the same 600 distinct Test IDs.")
    model = llm.OllamaLLM("qwen3.5:2b")
    if not model.available():
        raise RuntimeError("The required local qwen3.5:2b model is unavailable.")
    info = model.info()
    if not isinstance(info["parameter_count"], int) or info["parameter_count"] > 3_000_000_000:
        raise RuntimeError("Cannot verify that the model has at most 3 billion parameters.")
    retired_settings = (
        "QALOOP_IFCPHASE", "QALOOP_VICPHASE", "QALOOP_DUBPHASE", "QALOOP_ETHPHASE",
        "QALOOP_UCDPHASE", "QALOOP_ENBPHASE", "QALOOP_BIKEPHASE", "QALOOP_LOADPHASE", "QALOOP_DOCFACTS",
        "QALOOP_DESNZPHASE", "QALOOP_SNCFPHASE", "QALOOP_TOULOUSEPHASE", "QALOOP_GRDFPHASE",
        "QALOOP_DCCPHASE", "QALOOP_MONTREALPHASE", "QALOOP_STATS19PHASE", "QALOOP_VECPHASE",
        "QALOOP_SEAPHASE", "QALOOP_ESAPHASE", "QALOOP_INTENT", "QALOOP_INTENT_K",
        "QALOOP_INTENT_MARGIN", "QALOOP_INTENT_MIN", "QALOOP_QNORM",
    )
    retired = [name for name in retired_settings if name in os.environ]
    if retired:
        raise RuntimeError("Removed question-specific settings must be unset: " + ", ".join(retired))
    setting_names = (
        "QALOOP_EVTIDY", "QALOOP_DOCPHASE", "QALOOP_TABLEPHASE", "QALOOP_THINK",
        "QALOOP_BESTOFK", "QALOOP_VERIFY", "QALOOP_LEADCHECK", "CITYTOOLS_RETRIEVAL_MODE",
        "CITYTOOLS_EMBED_MODEL", "CITYTOOLS_EMBED_BACKEND", "CITYTOOLS_OLLAMA_EMBED",
        "CITYTOOLS_SHEETRANK", "CITYTOOLS_RERANKER",
    )
    settings = {k: os.environ[k] for k in setting_names if k in os.environ}
    fingerprints = {
        "git_revision": revision,
        "template_sha256": sha256(template),
        "questions_sha256": sha256(catalog_dir() / "questions.parquet"),
        "source_manifest_sha256": sha256(data_dir() / "raw" / "SourceManifest.csv"),
        "retrieval_index_sha256": sha256(data_dir() / "index" / "units.parquet"),
        "model_digest": info["digest"],
        "environment_settings": settings,
    }
    if not info["digest"]:
        raise RuntimeError("Cannot verify the model digest.")
    run = runner.run_dir(args.name)
    config = run / "config.json"
    if config.exists():
        previous = json.loads(config.read_text())
        if any(previous.get(k) != v for k, v in fingerprints.items()):
            raise RuntimeError("Run configuration changed; choose a new run name instead of resuming.")
    else:
        if (run / "answers.jsonl").exists():
            raise RuntimeError("Run answers exist without provenance; choose a new run name.")
        runner.write_config(run, model, "Test (600)", fingerprints)
    out = root / "outputs" / "submissions" / f"{args.name}.md"
    if out.exists():
        raise FileExistsError(f"Submission already exists: {out}")
    answers = runner.run(test, model, run, progress_every=25)
    if (len(answers) != 600 or set(answers.ID) != set(ids) or answers.answer.str.strip().eq("").any()
            or not answers.within_limits.all() or answers.evidence.map(len).eq(0).any()):
        raise RuntimeError(f"Run is incomplete or invalid; inspect {run / 'answers.jsonl'}.")
    predictions = {r.ID: {"answer": r.answer, "evidence": list(r.evidence)} for r in answers.itertuples()}
    submission.write(predictions, out, ids=ids)
    report = submission.validate(out, ids=ids)
    if not report["ok"] or report["empty_answers"] or report["no_evidence"]:
        raise RuntimeError(f"Submission validation failed: {report}")
    print(f"Submission: {out}\nValidation: {report}", flush=True)


if __name__ == "__main__":
    main()
