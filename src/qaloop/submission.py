"""Write and validate the Markdown submission.

Format (data/raw/SampleSubmission.md): '# Submission', then for every Test ID in the template's order
'## <ID>', the answer, '### Evidence' and lines '- SOURCE_ID | locator | supported claim'.
The validator refuses placeholders, missing or duplicate IDs, Markdown headings inside answers, and evidence lines
that do not start with a known Source_ID — so a structurally invalid file is caught before upload.
"""
from __future__ import annotations

import re
from pathlib import Path

from citytools.core import data_dir, sources

PLACEHOLDER = "Write your answer here."


def template_ids(path: Path | None = None) -> list[str]:
    p = path or data_dir() / "raw" / "SampleSubmission.md"
    return re.findall(r"(?m)^##\s+(?!#)(\S+)\s*$", p.read_text(encoding="utf-8"))


def write(predictions: dict, out: Path, ids: list[str] | None = None) -> Path:
    """predictions: {ID: {'answer': str, 'evidence': [str, ...]}} — must cover every template ID."""
    ids = ids or template_ids()
    missing = [i for i in ids if i not in predictions]
    if missing:
        raise ValueError(f"{len(missing)} IDs have no prediction (first: {missing[:3]}); refusing to write placeholders")
    chunks = ["# Submission\n"]
    for qid in ids:
        p = predictions[qid]
        ans = re.sub(r"(?m)^\s*#+\s*", "", str(p["answer"])).strip()
        ev = [re.sub(r"[\r\n]+", " ", str(e)).strip() for e in p.get("evidence", []) if str(e).strip()]
        chunks.append(f"\n## {qid}\n\n{ans}\n\n### Evidence\n" + "\n".join(f"- {e}" for e in ev) + "\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(chunks), encoding="utf-8")
    return out


def validate(path: Path, ids: list[str] | None = None) -> dict:
    ids = ids or template_ids()
    txt = path.read_text(encoding="utf-8")
    problems = []
    if not txt.startswith("# Submission"):
        problems.append("file must start with '# Submission'")
    blocks = re.split(r"(?m)^##\s+(?!#)", txt)[1:]
    got = [b.partition("\n")[0].strip() for b in blocks]
    if got != ids:
        dup = sorted({i for i in got if got.count(i) > 1})
        problems.append(f"IDs differ from template: {len(got)} found, {len(ids)} expected; "
                        f"missing {len(set(ids) - set(got))}, extra {len(set(got) - set(ids))}, duplicates {len(dup)}, "
                        f"order {'same' if [i for i in got if i in ids] == [i for i in ids if i in got] else 'differs'}")
    known = set(sources().Source_ID)
    empty, placeholder, bad_ev, no_ev = 0, 0, 0, 0
    for b in blocks:
        body = b.partition("\n")[2]
        ans, _, ev = body.partition("### Evidence")
        a = ans.strip()
        empty += not a
        placeholder += PLACEHOLDER in a
        lines = [l.strip()[2:] for l in ev.splitlines() if l.strip().startswith("- ")]
        no_ev += not lines
        bad_ev += sum(1 for l in lines if l.split("|")[0].strip() not in known)
    if empty:
        problems.append(f"{empty} empty answers")
    if no_ev:
        problems.append(f"{no_ev} answers without evidence lines")
    if placeholder:
        problems.append(f"{placeholder} placeholder answers")
    if bad_ev:
        problems.append(f"{bad_ev} evidence lines do not start with a known SOURCE_ID")
    return {"ok": not problems, "problems": problems, "questions": len(blocks), "empty_answers": empty,
            "no_evidence": no_ev, "bytes": len(txt.encode())}
