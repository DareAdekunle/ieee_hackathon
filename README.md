# GenAI for Good Challenge (Cities Edition) — Phase 1 QA system

A question-answering system over heterogeneous city data (reports, spreadsheets, GIS layers, rasters, LiDAR, GTFS,
IFC/CityJSON, scanned maps). For each of 600 Test questions it writes a plain-English answer plus evidence that points
to the exact source location (page, sheet + cell, record, feature). Questions span `transport`, `buildings_energy` and
`urban_greenery`.

Competition: <https://zindi.world/competitions/GenAI-for-Good-Challenge> (IEEE Humanitarian Technologies × UNDP, on Zindi).

> **Design in one line:** code computes every number and finds every locator; one ≤3B model only chooses what to look
> at and words the answer. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Status

**Final submission: `test_20261212_full_final2.md`, public score 0.775, private score 0.8005 (rank 115).** One complete run of
the code at commit `ee6e9b8`, no overlay and no per-question selection. Full documentation (architecture, ETL, run time,
how to reproduce, rules compliance and disclosures): [DOCUMENTATION.md](DOCUMENTATION.md).

| Date | Submission | Public score | What changed |
|---|---|---|---|
| 2026-11-24 | v1 | 0.1487 | First end-to-end run; 432/600 answers had no evidence |
| 2026-11-28 | v15 | 0.4730 | Code-made fact phases for the first datasets (Helsinki graph, Hebrides, 3DBAG, Seremban, Sanborn) |
| 2026-12-02 | v21 | 0.6280 | Fact phases for vector, IFC, load, bikeshare, ENB, UCD, STATS19 and other datasets |
| 2026-12-05 | v26 | 0.7902 | Per-dataset review and exact evidence locators (this file also used a module of hand-copied document answers, deleted on 2026-12-07, so it cannot be reproduced) |
| 2026-12-08 | c4 | 0.7627 | First reproducible full run after that module was removed |
| 2026-12-12 | full_final | about 0.75 | Same code and settings as `full_final2` |
| 2026-12-12 | **full_final2** | **0.775** | Final submission; also reranked document passages, table calculators for document questions |

Local scores overstated the leaderboard, and several changes that gained locally lost on the leaderboard (v16, v17, `final_clean`),
so the leaderboard was the final measure. Two full runs of identical code differ in about 11% of answers (Ollama output is not
bit-identical between runs), and scored 0.75 and 0.775 on the public leaderboard.

## Compliance (hard rules)

- **One generative model, ≤ 3B parameters:** `Qwen3.5-2B` via Ollama (`qwen3.5:2b`), thinking off, temperature 0, seed 7.
- **≤ 15 model calls and ≤ 12,000 generated tokens per question**, counted by `qaloop.llm.Budget`; every run logs both.
  Worst case in the final Test run: 7 calls, 651 tokens.
- **No learning from Test.** Test questions, sources and our own Test answers are never used to train, fine-tune or
  pseudo-label any model. Parsing, indexing, retrieval and calculation on Test sources at inference time are allowed.
  The Test-source evaluation sets (`evalkit/testsrc.py`, `evalkit/smoke_esa.py`) are **evaluation only**.
- Open-source only; no paid APIs. Each source keeps its own licence (`data/raw/SourceManifest.csv`).
- Dataset-specific fact phases choose their computation by matching question wording, and some carry hand-written lead
  sentences and a few typed source facts. These are listed in [DOCUMENTATION.md §11](DOCUMENTATION.md) and `docs/compliance_audit.md`.

## Repository layout

```
AGENTS.md          working brief for coding agents: rules, status log, decisions (read first)
ARCHITECTURE.md    how the system works
LINEAGE.md         day-by-day history: scores, fixes, lessons
notebooks/         01 data pipeline · 02 tools · 02b eval set · 03 retrieval · 04 QA loop
src/citytools/     deterministic tools (cells, tables, spatial, raster, pointcloud, gtfs, bim, maps, retrieval)
src/qaloop/        LLM client + budget, agent loop, fact phases, runner, submission writer/validator
src/evalkit/       eval-set generators and the local scorer
data/              raw (never edited), catalog, index, processed   (git-ignored)
eval/sets/         eval_core.parquet (Train families), eval_testsrc.parquet (Test sources, evaluation only)
eval/runs/         one folder per run: answers, scores, budget log   (git-ignored)
outputs/submissions/  validated submission Markdown files
```

## Setup

Python 3.10+. Notebook 01 installs the data stack (`pandas pyarrow openpyxl odfpy geopandas pyogrio shapely rasterio
"laspy[lazrs]" pypdf python-docx beautifulsoup4 lxml pillow duckdb`); notebook 02 adds `rapidocr-onnxruntime` and
optionally `ifcopenshell`. The LLM client uses only `urllib`.

```bash
ollama pull qwen3.5:2b            # ~3 GB; the Ollama app must be running
# data/raw/ must hold the competition files (Train.csv, Test.csv, SourceManifest.csv, sources/ …)
```

## Reproduce

Run the notebooks in order; each is idempotent (skips existing outputs unless `FORCE = True`).

1. `01_data_pipeline.ipynb` — organise, SHA256-verify, catalogue, profile and parse all 188 sources.
2. `02_tools.ipynb` — tool tour; Gate 1 (Train answers reproduced by tools alone), Gate 2 (tools run on Test formats).
3. `02b_eval_set.ipynb` — builds `eval_core` (219 questions, 26 templates) and checks the scorer.
4. `03_retrieval.ipynb` — builds the per-pack index and the retrieval gate.
5. `04_qa_loop.ipynb` — smoke question, Train, pilot, full Test run, then writes and validates the submission.

From Python:

```python
import sys, os; sys.path.insert(0, "src"); os.environ["CITYTOOLS_PROJECT"] = "."
from qaloop import llm, runner, submission
from citytools.core import questions
L = llm.OllamaLLM("qwen3.5:2b", temperature=0.0, seed=7, num_ctx=16384)
Q = questions().reset_index(drop=True); test = Q[Q.Split == "Test"].reset_index(drop=True)
d = runner.run_dir("test_run"); runner.write_config(d, L, "Test run")
ans = runner.run(test, L, d, progress_every=25)            # resumable: skips IDs already answered
preds = {r.ID: {"answer": r.answer, "evidence": list(r.evidence)} for r in ans.itertuples()}
submission.validate(submission.write(preds, "outputs/submissions/test_run.md"))
```

A full Test run takes about 70 minutes on an Apple M3 Pro (about 7 s per question). The final run is `scripts/run_final.sh RUN_NAME` (see DOCUMENTATION.md §10).

## Evaluating locally

| Set | Built from | Use |
|---|---|---|
| Train (9 Qs) | Train families | Gates; too small to measure changes |
| `eval_core` (219 Qs) | Train families, answers computed by `citytools` | Evaluation and tuning |
| `eval_testsrc` (159 Qs) | Test-source tables; references from pandas reading the raw files | **Evaluation only** — never train or tune a model on it |
| `smoke_esa` (23 Qs) | ESA WorldCover and Seattle LAZ; hand-checked | **Evaluation only**; references share code paths with the fact blocks, so they test wording and citing, not independent maths |

Score with `qaloop.runner.score` / `evalkit.scorer.score_set`. The local scorer is rule-based (numbers within a
tolerance and with the right unit, yes/no stance, text match, evidence = source plus locator).

## Known limitations

- Free-form SQL from a 2B model fails often on joins and casts; code-made table facts (a removed `tablephase` experiment) helped locally but scored lower on the leaderboard (v17). Weakest local templates are percentages (0.21) and
  distinct-value counts (0.42).
- Document questions use passage retrieval plus the model. A code-made document step (`docphase`, full pages + code arithmetic) scored lower (v16 0.4599 vs v15 0.4730) and is off by default.
- Sanborn map reading (v15) is partial: legend, notes, index and scale are read reliably; fill colour, storeys, roof marks and block membership depend on the vision model and a faded scan. Trap questions mix a computed number with a caveat, so no generic default exists; they depend on correct facts.
- Run-to-run noise: identical runs flip about 20% of table answers, so differences of ±0.04 on `eval_testsrc` are noise.
- Fixed deterministic facts exist for the GTFS (Victoria), ESA raster, Seattle LAZ, Outer Hebrides and Helsinki graph packs. GTFS is in v5 but has no reference set, so its effect is unmeasured; the holiday-name date fix (Boxing Day …) was re-run and changed little.

## Licence

Code is released under the [Apache License 2.0](LICENSE), a permissive licence that the competition accepts. Data
sources keep their own licences and attribution — see `data/raw/SourceManifest.csv`.
