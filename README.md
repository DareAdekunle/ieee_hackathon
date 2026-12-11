# GenAI for Good Challenge (Cities Edition) — Phase 1 QA system

A question-answering system over heterogeneous city data (reports, spreadsheets, GIS layers, rasters, LiDAR, GTFS,
IFC/CityJSON, scanned maps). For each of 600 Test questions it writes a plain-English answer plus evidence that points
to the exact source location (page, sheet + cell, record, feature). Questions span `transport`, `buildings_energy` and
`urban_greenery`.

Competition: <https://zindi.world/competitions/GenAI-for-Good-Challenge> (IEEE Humanitarian Technologies × UNDP, on Zindi).

> **Design in one line:** code computes every number and finds every locator; one ≤3B model only chooses what to look
> at and words the answer. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Status

| Date | Submission | Public score | What changed |
|---|---|---|---|
| 2026-11-24 | v1 | 0.1487 | First end-to-end run; 432/600 answers had no evidence |
| 2026-11-25 | v3 | 0.1715 | Answer check accepts retrieved context and derivable numbers (fallbacks 106 → 17) |
| 2026-11-25 | v5 | 0.2542 | Code-made facts for ESA WorldCover rasters and the Seattle LAZ tile; table/GTFS phases |
| 2026-11-26 | v10 | 0.2717 | + Outer Hebrides facts (24 Qs), share-query SQL repair, Victoria re-run (+0.017) |
| 2026-11-28 | v15 | 0.4730 | + Helsinki graph, generalised Hebrides/Helsinki key facts, 3DBAG + Seremban, Sanborn (v11–v14 were never submitted; +0.201 over v10) |
| 2026-12-02 | v21 | 0.6280 | + dataset-specific phases for vector, IFC, and multiple transport/energy/tree datasets |
| 2026-12-05 | v26 | 0.7902 | v23 per-dataset review, evidence rebuild, and verified fixes |
| 2026-12-11 | committed run `9af8234` | 0.793771219 | User-reported score for a fresh full run |
| 2026-12-06 | fullHEAD | 0.7670 | Fresh full run without overlays or hand edits; likely closer to reproducible performance |
| 2026-12-05 | v31 | 0.7645 | Small hand-edited variant; lower than v26 |
| 2026-11-30 | v17 | 0.4556 | v15 + table facts for 131 table/JSON questions (eval_testsrc 0.627 → 0.768 locally): **worse** (−0.017), table phase now opt-in; v15 remains the best |
| 2026-11-29 | v16 | 0.4599 | v15 + document phase (full pages, code arithmetic): **worse** (−0.013), reverted; v15 remains the best |

**Best reported submission: the committed-code run (0.793771219).** The score spread suggests substantial
leaderboard or run noise, so one-question improvements are not yet reliably measurable. Local numbers are orientation
only; Test packs contain formats the Train families lack. The leaderboard (1 submission/day, 20 total, closes 13 Dec
2026) is the independent measure.

**Current worktree differs substantially from that submission.** Question-specific fact phases and their routing were
removed in a compliance remediation; inference now uses generic retrieval, tools and source-derived calculations.
The prior revision remains in Git. Its score does not apply to the remediated pipeline, whose Test performance and
full compliance have not been independently established.

The corrected Train-only `eval_core` v0.1.1 run scored 0.704. Replacing 34 answers with deterministic, evidence-backed
code paths (regional ranks, missing dates, per-resident units, passenger-distance ratios, and reference-key
reconciliation) scored 0.788 on the same run. This is a same-run overlay, not a fresh full model run or a leaderboard
result; one regional rank was left unchanged because the winner could not be verified as unique.

A fresh full run on `eval_core` v0.1.3 scored **0.9592** locally (219 questions; max 5 calls and 862 generated tokens
per question). This corrected set rejects ambiguous bus lookups and selects total-service mileage cells. It differs from
earlier sets and helped guide implementation, so the score is optimistic and does not establish a leaderboard result.

## Compliance (hard rules)

- **One generative model, ≤ 3B parameters:** `Qwen3.5-2B` via Ollama (`qwen3.5:2b`), thinking off, temperature 0, seed 7.
- **≤ 15 model calls and ≤ 12,000 generated tokens per question**, counted by `qaloop.llm.Budget`; every run logs both.
  Worst case on the full Test run: 14 calls, 2,888 tokens.
- **No learning from Test.** Test questions, sources and our own Test answers must never be used to train, fine-tune or
  pseudo-label any model. Parsing, indexing, retrieval and calculation on Test sources at inference time are allowed.
  Do not embed Test questions or answers in agent logic. The Test-source evaluation sets (`evalkit/testsrc.py`,
  `evalkit/smoke_esa.py`) are **evaluation only**, never model training or learned adaptation.
- Open-source only; no paid APIs. Each source keeps its own licence (`data/raw/SourceManifest.csv`).

## Repository layout

```
AGENTS.md          working brief for coding agents: rules, status log, decisions (read first)
ARCHITECTURE.md    how the system works
LINEAGE.md         day-by-day history: scores, fixes, lessons
notebooks/         01 data pipeline · 02 tools · 02b eval set · 03 retrieval · 04 QA loop
src/citytools/     deterministic tools (cells, tables, spatial, raster, pointcloud, gtfs, bim, maps, retrieval)
src/qaloop/        LLM client + budget, agent loop, generic SQL/document helpers, runner, submission writer/validator
src/evalkit/       eval-set generators and the local scorer
data/              raw (never edited), catalog, index, processed   (git-ignored)
eval/sets/         eval_core.parquet (Train families), eval_testsrc.parquet (Test sources, evaluation only)
eval/runs/         one folder per run: answers, scores, budget log   (git-ignored)
outputs/submissions/  validated submission Markdown files
```

## Setup

Python 3.10+. Notebook 01 installs the data stack (`pandas pyarrow openpyxl odfpy geopandas pyogrio shapely rasterio
"laspy[lazrs]" pypdf python-docx beautifulsoup4 lxml pillow duckdb rapidocr-onnxruntime`); notebook 02 optionally
adds `ifcopenshell`. Image-based PDF OCR also needs Poppler's `pdftoppm` on `PATH`. The LLM client uses only `urllib`.

```bash
ollama pull qwen3.5:2b            # ~3 GB; the Ollama app must be running
# Set CITYTOOLS_SOURCE_DATA_DIR if the source download folder differs from the default.
# Notebook 01 copies its inputs into this worktree's ignored data/raw/ without modifying the originals.
```

## Reproduce

Run the notebooks in order. Notebook 01 reuses parsed outputs only when their source, parser and output fingerprints
match; `FORCE = True` rebuilds them. The updated parser requires one rebuild of older, unverified outputs before
notebook 03 can build or reuse the retrieval index.

1. `01_data_pipeline.ipynb` — organise, SHA256-verify, catalogue, profile and parse all 188 sources.
2. `02_tools.ipynb` — tool tour; Gate 1 (Train answers reproduced by tools alone), Gate 2 (tools run on Test formats).
3. `02b_eval_set.ipynb` — builds `eval_core` (219 questions, 26 templates) and checks the scorer.
4. `03_retrieval.ipynb` — builds the per-pack index and the retrieval gate.
5. `04_qa_loop.ipynb` — smoke question, Train, pilot, full Test run, then writes and validates the submission.

For a reproducible Test run using the configured source folder's `SampleSubmission.md`:

```bash
PYTHONPATH=src CITYTOOLS_PROJECT=. python -u scripts/run_test_submission.py --name test_run
```

The script requires committed `src/` and `scripts/`, records the revision and input hashes, and resumes only when the
configuration matches. It writes a validated file to `outputs/submissions/test_run.md`; upload it separately. Reuse
the name only to resume an interrupted run. A full Test run can take several hours.

## Evaluating locally

| Set | Built from | Use |
|---|---|---|
| Train (9 Qs) | Train families | Gates; too small to measure changes |
| `eval_core` (219 Qs) | Train families, answers computed by `citytools` | Evaluation and tuning |
| `eval_train_broad_20261213` (54 Qs) | All three Train families; nine templates, two wording patterns each | Broader wording check; reuses the generators and sources, so not an independent dataset |
| `eval_train_broad_20261214` (54 Qs) | Same Train families and templates, separate seed and no exact earlier question overlap | Further wording check; same sources and oracles, not an independent dataset |
| `eval_testsrc` (159 Qs) | Test-source tables; references from pandas reading the raw files | **Evaluation only** — never train or tune a model on it |
| `smoke_esa` (23 Qs) | ESA WorldCover and Seattle LAZ; hand-checked | **Evaluation only**; references share code paths with the fact blocks, so they test wording and citing, not independent maths |

Score with `qaloop.runner.score` / `evalkit.scorer.score_set`. The local scorer is rule-based (numbers within a
tolerance and with the right unit, yes/no stance, text match, evidence = source plus locator).
Build a broad Train-only set with `PYTHONPATH=src python scripts/build_train_broad_eval.py --seed <seed> --name <new-name> --exclude-set eval_train_broad_20261213`. Repeat `--exclude-set` for other saved sets to exclude.
The generator refuses to overwrite a saved set.

On the newer set, the local score was 0.918. On its 12 tree-distance and bus-percentage questions, the old agent
scored 0.905 and the guarded implementation 1.0 using the same updated scorer. This small, same-source comparison
does not establish a leaderboard gain.

## Known limitations

- Free-form SQL from a 2B model fails often on joins and casts; code-made table facts (`tablephase`, opt-in) helped locally but scored lower on the leaderboard (v17). Weakest local templates are percentages (0.21) and
  distinct-value counts (0.42).
- Document questions use passage retrieval plus the model. A code-made document step (`docphase`, full pages + code arithmetic) scored lower (v16 0.4599 vs v15 0.4730) and is off by default.
- The removed specialized paths previously covered GTFS, raster, point-cloud, graph, IFC and map questions. Generic
  tools remain, but the model must now select and use them; their end-to-end coverage has not been established.
- JSON null and absent fields are both stored as null, distinct from empty strings and literal `"None"`/`"nan"`.
  Blank-count tools deliberately also count blank-like strings; SQL `IS NULL` does not. JSON evidence uses pointers
  into the original document. Image-based PDF pages with little native text get non-generative OCR with page, pixel
  box, resolution and confidence locators; OCR can still misread text and needs manual checking.
- Parsing is staged and failures are logged; an index build refuses failed or stale parsed sources. Previously
  generated files remain on disk after a failed parse, so resolve errors before using other direct readers. Code-cell
  edits can conservatively invalidate all parser caches. In a long-running process, rerun notebook 01 or explicitly
  rebuild the index after inputs change. Dense caches identify the embedding model by name, not a weights digest.
- Existing source readers and derived artifacts still need a broader compliance and provenance audit. Run-to-run model
  variation makes small score differences difficult to interpret.

## Licence

Code is released under the [Apache License 2.0](LICENSE), a permissive licence that the competition accepts. Data
sources keep their own licences and attribution — see `data/raw/SourceManifest.csv`.
