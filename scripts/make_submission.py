"""Turn a finished run folder into the Zindi submission file and validate it.

    python scripts/make_submission.py RUN_NAME [OUTPUT.md]

Reads eval/runs/RUN_NAME/answers.jsonl (written by scripts/run_test_full.py), writes
outputs/submissions/RUN_NAME.md in the order of Test.csv, and prints the validation result plus the per-question budget
(model calls and generated tokens). No answer is edited, selected or replaced.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["CITYTOOLS_PROJECT"] = str(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from qaloop import runner, submission  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    run_name = sys.argv[1]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs" / "submissions" / f"{run_name}.md"
    answers = runner.load(ROOT / "eval" / "runs" / run_name)
    predictions = {row.ID: {"answer": row.answer, "evidence": list(row.evidence)} for row in answers.itertuples()}
    out.parent.mkdir(parents=True, exist_ok=True)
    submission.write(predictions, out)
    report = submission.validate(out)
    print(report)
    print("max model calls per question:", int(answers.calls.max()),
          "| max generated tokens per question:", int(answers.gen_tokens.max()),
          "| questions over the limits:", int((~answers.within_limits).sum()),
          "| empty answers:", int((answers.answer.str.strip() == "").sum()))
    if not report.get("ok", False):
        sys.exit(1)


if __name__ == "__main__":
    main()
