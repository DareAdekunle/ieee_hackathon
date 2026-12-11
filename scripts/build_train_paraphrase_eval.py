"""Build a small, differently worded evaluation from Train-family generators."""
from __future__ import annotations

import argparse
import json
import re
import uuid
from pathlib import Path

from citytools.core import project_root
from evalkit import build


PATTERNS = {
    "hsy.largest_increase": (
        r"Across (.+?), which city had the largest change in total energy consumption from (\d{4}) "
        r"to (\d{4}) in GWh, and which had the largest percentage change\? Give the city and value for each\.",
        r"Among \1, compare total energy consumption between \2 and \3. Which city has the greatest "
        r"change in GWh, and which has the greatest percentage change? Report both cities and values.",
    ),
    "hsy.sector_share": (
        r"What share of (.+?)'s total energy consumption in (\d{4}) came from the (.+?) sector\?",
        r"In \2, what percentage of \1's total energy consumption came from the \3 sector?",
    ),
    "hsy.share_gap": (
        r"Compare the (.+?) sector's share of total energy use in (.+?) and (.+?) for (\d{4})\. "
        r"What was each share, and which city's was higher, by how many percentage points\?",
        r"For \4, compare the \1 sector's share of total energy use in \2 and \3. "
        r"What was each share, which city was higher, and what was the gap in percentage points?",
    ),
    "hsy.missing_year": (
        r"What was (.+?)'s total energy consumption in (\d{4}), according to the HSY workbook\?",
        r"Does the HSY workbook provide the total energy consumption for \1 in \2? "
        r"Give the value if the year is covered.",
    ),
    "bus.missing_year": (
        r"What was the (.+?) for (.+?) in the year ending March (\d{4}), according to (\S+\.ods) "
        r"\(sheet (\S+)\)\?",
        r"Using \4, sheet \5, give the \1 for \2 in the year ending March \3, "
        r"or say if that year is unavailable.",
    ),
}


def paraphrase(template_id: str, question: str) -> str:
    pattern, replacement = PATTERNS[template_id]
    answer, count = re.subn(pattern, replacement, question)
    if count != 1:
        raise ValueError(f"Unexpected {template_id} question: {question}")
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--name", default="eval_train_paraphrase_20261212")
    parser.add_argument("--out", type=Path, default=project_root() / "eval" / "sets")
    args = parser.parse_args()
    if (args.out / f"{args.name}.parquet").exists() or (args.out / f"{args.name}.manifest.json").exists():
        raise FileExistsError(f"Refusing to overwrite {args.name}")
    core = build.load(project_root() / "eval" / "sets")
    generated, _ = build.generate(seed=args.seed, scale=1.5)
    selected = generated[generated.template_id.isin(PATTERNS) & ~generated.Question.isin(set(core.Question))]
    selected = selected.groupby("template_id", group_keys=False).head(4).copy().reset_index(drop=True)
    counts = selected.template_id.value_counts().to_dict()
    if set(counts) != set(PATTERNS) or any(count != 4 for count in counts.values()):
        raise ValueError(f"Could not generate four distinct cases per template: {counts}")
    selected["Question"] = [paraphrase(t, q) for t, q in zip(selected.template_id, selected.Question)]
    selected["ID"] = [str(uuid.uuid5(build.NS, t + "|" + q))
                      for t, q in zip(selected.template_id, selected.Question)]
    if selected.ID.duplicated().any() or set(selected.Question) & set(core.Question):
        raise ValueError("Paraphrase questions are not distinct from one another or eval_core")
    manifest = build.save(selected, args.out, args.seed, args.name)
    manifest.update(selection="Four different-seed Train questions per template, manually reworded by this script.",
                    independence="Shares Train sources, generator structure and reference oracles with eval_core.")
    (args.out / f"{args.name}.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{args.name}: {len(selected)} questions, sha256 {manifest['sha256']}")


if __name__ == "__main__":
    main()
