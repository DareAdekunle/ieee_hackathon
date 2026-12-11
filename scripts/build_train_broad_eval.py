"""Build a broader, reworded evaluation from the three Train source families."""
from __future__ import annotations

import argparse
import json
import re
import uuid
from pathlib import Path

from citytools.core import project_root
from evalkit import build


PATTERNS = {
    "bus.missing_year": (
        r"What was the (.+?) for (.+?) in the year ending March (\d{4}), according to (\S+\.ods) \(sheet (\S+)\)\?",
        (r"Using \4, sheet \5, give the \1 for \2 in the year ending March \3, or say if that year is unavailable.",
         r"Does \4, sheet \5, contain \1 for \2 for the year ending March \3? If not, say so."),
    ),
    "bus.pct_change": (
        r"Using (\S+\.ods) \(sheet (\S+)\), by what percentage did the (.+?) for (.+?) change between the years ending "
        r"March (\d{4}) and (\d{4})\? Did it rise or fall\?",
        (r"In \1, sheet \2, compare \3 for \4 in the years ending March \5 and \6. "
         r"Give the percentage change and say whether it rose or fell.",
         r"Did \3 for \4 increase or decrease from the year ending March \5 to \6, "
         r"and by what percentage? Use \1, sheet \2."),
    ),
    "bus.marker_trap": (
        r"A colleague's chart shows a zero for (.+?) in the year ending March (\d{4}) for (.+?) "
        r"\((\S+\.ods), sheet (\S+)\)\. The workbook cell reads (\[[^]]+\])\. Can that be plotted as zero\?",
        (r"In \4, sheet \5, the \1 cell for \3 in the year ending March \2 is \6. "
         r"Is a chart justified in treating this marker as zero?",
         r"A chart treats \6 as zero for \1, \3, year ending March \2. "
         r"Is that valid according to \4, sheet \5?"),
    ),
    "hsy.largest_increase": (
        r"Across (.+?), which city had the largest change in total energy consumption from (\d{4}) "
        r"to (\d{4}) in GWh, and which had the largest percentage change\? Give the city and value for each\.",
        (r"Among \1, compare total energy consumption between \2 and \3. Which city has the greatest "
         r"change in GWh, and which has the greatest percentage change? Report both cities and values.",
         r"For \1, rank the signed changes in total energy consumption from \2 to \3. "
         r"Which city has the highest GWh change and which the highest percentage change? Give both values."),
    ),
    "hsy.share_gap": (
        r"Compare the (.+?) sector's share of total energy use in (.+?) and (.+?) for (\d{4})\. "
        r"What was each share, and which city's was higher, by how many percentage points\?",
        (r"For \4, compare the \1 sector's share of total energy use in \2 and \3. "
         r"What was each share, which city was higher, and what was the gap in percentage points?",
         r"In \4, what percentage of total energy use was the \1 sector in each of \2 and \3? "
         r"Which city's share was higher and by how many percentage points?"),
    ),
    "hsy.missing_year": (
        r"What was (.+?)'s total energy consumption in (\d{4}), according to the HSY workbook\?",
        (r"Does the HSY workbook provide the total energy consumption for \1 in \2? Give the value if the year is covered.",
         r"Using the HSY workbook, report \1's total energy consumption in \2 if the workbook covers that year."),
    ),
    "tpo.made_confirmed_days": (
        r"For (\S+) in (\S+\.csv), what were the made and confirmed dates, and how many calendar days "
        r"elapsed between them, excluding the starting day\?",
        (r"In \2, give the made date and confirmed date of \1, and the calendar days between them "
         r"excluding the start day.",
         r"How many calendar days elapsed from the made date to the confirmed date of \1 in \2? "
         r"Exclude the starting day and provide both dates."),
    ),
    "tpo.missing_confirmation": (
        r"How many days passed between the made and confirmed dates of (\S+) in (\S+\.csv)\? "
        r"If either date is missing, say so rather than estimating\.",
        (r"Using \2, calculate the days between the made and confirmed dates for \1. "
         r"If either date is missing, say so rather than estimating.",
         r"For \1 in \2, can the days between the made and confirmed dates be calculated? "
         r"If either date is missing, say so rather than estimating."),
    ),
    "tpo.tree_distance": (
        r"In (\S+\.geojson), how far apart are trees (\S+) and (\S+) \(both in (\S+)\), "
        r"in metres, measured in British National Grid\?",
        (r"Measure the distance in metres between trees \2 and \3 in \1, both in \4, using British National Grid.",
         r"Using British National Grid, how many metres separate \2 and \3 (both in \4) in \1?"),
    ),
}


def reword(template, question, variant):
    pattern, replacements = PATTERNS[template]
    changed, count = re.subn(pattern, replacements[variant], question)
    if count != 1:
        raise ValueError(f"Unexpected {template} question: {question}")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--name", default="eval_train_broad_20261213")
    parser.add_argument("--out", type=Path, default=project_root() / "eval" / "sets")
    parser.add_argument("--exclude-set", action="append", default=[],
                        help="Also exclude exact questions in this saved evaluation set; may be repeated.")
    args = parser.parse_args()
    if any((args.out / f"{args.name}.{suffix}").exists() for suffix in ("parquet", "manifest.json")):
        raise FileExistsError(f"Refusing to overwrite {args.name}")
    sets = project_root() / "eval" / "sets"
    previous = set()
    for name in ("eval_core", "eval_holdout_20261211", "eval_train_paraphrase_20261212", *args.exclude_set):
        previous.update(build.load(sets, name).Question)
    generated, _ = build.generate(seed=args.seed, scale=2)
    selected_rows = []
    for template in PATTERNS:
        candidates = generated[generated.template_id == template]
        used_originals = set()
        for variant in (0, 1):
            found = 0
            for _, row in candidates.iterrows():
                if row.Question in used_originals:
                    continue
                rewritten = reword(template, row.Question, variant)
                if rewritten in previous:
                    continue
                item = row.copy()
                item["Question"] = rewritten
                selected_rows.append(item)
                used_originals.add(row.Question)
                found += 1
                if found == 3:
                    break
            if found != 3:
                raise ValueError(f"Could not generate three new questions for {template} variant {variant}")
    import pandas as pd
    selected = pd.DataFrame(selected_rows).reset_index(drop=True)
    selected["ID"] = [str(uuid.uuid5(build.NS, t + "|" + q))
                      for t, q in zip(selected.template_id, selected.Question)]
    if selected.ID.duplicated().any() or set(selected.Question) & previous:
        raise ValueError("Reworded questions overlap an earlier set or each other")
    manifest = build.save(selected, args.out, args.seed, args.name)
    manifest.update(selection="Six different-seed cases per template, with two manual wording patterns per template.",
                    independence="Same Train sources and generator oracles as development sets; no independent dataset.",
                    additional_excluded_sets=args.exclude_set)
    (args.out / f"{args.name}.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{args.name}: {len(selected)} questions, sha256 {manifest['sha256']}")


if __name__ == "__main__":
    main()
