# Documentation: GenAI for Good Challenge (Cities Edition), Phase 1 QA system

Final submission: `test_20261212_full_final2.md` (Zindi submission ID `qbjy2j8h`).
Public leaderboard 0.775, private leaderboard 0.8005 (0.800457175), rank 115.
SHA-256 of the submitted file: `94bb62f6e536010d8548e16fe795a5290ec5ce353f99d36e934e4915167f1037`.
Produced by the code in this package (git commit `ee6e9b8`; `src/`, `tests/`, `requirements.txt` and the run scripts are unchanged since; three helper scripts were added afterwards: `scripts/build_data.py`, `scripts/make_submission.py` and `scripts/run_final.sh`, which do not touch the pipeline) in one end-to-end run, with no overlay, merge, per-question selection or hand edit. The run's answers, per-question budget log and settings are in `run_final2/`.

Contents: 1 Overview · 2 Architecture · 3 ETL · 4 Data modelling · 5 Inference · 6 Coding environment and run time · 7 Performance · 8 Error handling and logging · 9 Maintenance · 10 How to reproduce · 11 Rules compliance and disclosures · 12 Known limits

## 1. Overview and objectives

The task is to answer 600 questions about 66 groups ("packs") of city data (reports, spreadsheets, GIS layers, rasters, LiDAR, GTFS and NeTEx transit feeds, IFC and CityJSON models, scanned maps, a graph database) and to give, for each answer, evidence lines that name the source and the exact place (page, sheet and cell, record, feature). An LLM judge compares each answer with reference answers: element score = 0.8·correct + 0.2·correct·evidence.

Design in one line: **code finds the evidence and computes every number; one small generative model chooses what to look at and words the answer.** A 2B model is poor at arithmetic, geometry and exact copying, so those parts are done by deterministic code (DuckDB, GeoPandas, rasterio, laspy, ifcopenshell, GTFS routing, pdftotext table parsing). The model reads the verified facts and writes a short answer; code checks that the numbers in it can be traced; evidence lines are written by code from the places the tools read, never by the model.

The only generative model is `qwen3.5:2b` (Qwen3.5-2B, 2.21 billion parameters, Apache-2.0), served locally by Ollama at temperature 0, seed 7, context 16,384, with thinking off. Nothing was trained or fine-tuned.

## 2. Architecture

```
  +--------------------------------------------------------------------------+
  | OFFLINE, ONCE   data/raw/ (competition files, never edited)              |
  | -> notebook 01 / scripts/build_data.py: organise, verify SHA-256,        |
  |    catalogue, profile, parse -> data/catalog/, data/processed/           |
  |    (caches under data/index/ are built on first use)                     |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | PER QUESTION   question + Context column + pack_id (uses the data above) |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | 1. RETRIEVE (inside the question's pack only)                            |
  | organiser guides (always), sheet directory, BM25 passages;               |
  | document packs also: bge-reranker-v2-m3 and the PDF table fact store     |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | 2. PINNED RECORDS                                                        |
  | rows / features for any identifier the question names                    |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | 3. DATASET FACT PHASE  (code, no model)                                  |
  | one of about 23 modules (qaloop/*phase.py) computes the numbers the      |
  | question needs from the raw files -> '## KEY FACTS' block, often with    |
  | a first 'ANSWER:' line                                                   |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | 4. SQL PHASE  (table / JSON / vector packs)                              |
  | code grounds the named rows; the model writes read-only DuckDB SQL       |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | 5. STEP LOOP  (<= 9 tool steps, schema-constrained JSON actions)         |
  | usually skipped: the facts already answer the question, so the first     |
  | model call is the final answer                                           |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | 6. FINAL ANSWER   qwen3.5:2b  (the only generative model)                |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | 7. ANSWER CHECK  (code)                                                  |
  | every number / date must trace to a tool result, the question or the     |
  | sources, or be derivable; one rewrite, else an answer built from the     |
  | tool results                                                             |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | 8. DOCUMENT PACKS ONLY  (code)                                           |
  | docstore.render: a sentence written by code where the table              |
  | calculators settle the question; append_missing: table figures the       |
  | answer left out                                                          |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | 9. EVIDENCE  (code, never written by the model)                          |
  | tool evidence + pinned records; fallback: best retrieved passages        |
  | with a quote as the claim                                                |
  +--------------------------------------------------------------------------+
                                        |
                                        v
  +--------------------------------------------------------------------------+
  | SUBMISSION WRITER + VALIDATOR  ->  one Markdown file, 600 questions      |
  +--------------------------------------------------------------------------+
```

Module map: `src/citytools/` deterministic tools and retrieval (no model); `src/qaloop/` model client and budget (`llm.py`), agent loop (`agent.py`), dataset fact phases (`*phase.py`), runner, evidence and submission writer; `src/evalkit/` evaluation sets and local scorer (evaluation only); `notebooks/` data pipeline and tool/retrieval/QA-loop notebooks; `scripts/` entry points; `tests/` unit tests. More detail: `ARCHITECTURE.md`.

## 3. ETL (extract, transform, load)

**Extract.** Input is only the competition download: `Train.csv`, `Test.csv`, `SourceManifest.csv`, `AllowedDatasets.csv`, `SampleSubmission.md` and the 188 source files (zip `SourceMaterials`). No external data, no other dataset. Every source file is checked against the SHA-256 in `SourceManifest.csv`.

**Transform.** `notebooks/01_data_pipeline.ipynb` classifies each file (format family and role: guide, metadata or data), groups questions by identical `Source_IDs` into 66 packs, profiles each file, and parses it keeping values exactly as published (all table values as text, `[z]`-style markers, blanks, leading zeros; geometry unrepaired in its original CRS; spreadsheets as one row per non-empty cell with stored and displayed value). All processing is code; no file was preprocessed by hand or in a spreadsheet program.

**Load.** Parsed outputs go to `data/processed/` (text chunks with page/section locators, tables, cells, GeoParquet layers, archive members) and a catalogue to `data/catalog/`. At run time, lazily and cached under `data/index/`: the passage index (`units.parquet`, built by `citytools.retrieve`), the PDF table fact store and page text (`docstore_*`, `pagejson_*`, built with `pdftotext -layout`), one scan of the Hebrides rasters and LAZ file (`heb_scan.json`), one scan of the Seattle LAZ file (`pc_*.json`) and OCR word boxes of the Sanborn maps. All of these are rebuilt automatically from the raw files if missing. **The passage index the submitted run used is shipped in this package as `data_index/units.parquet` and `units.manifest.json`; copy both to `data/index/` before running to retrieve exactly the same passages.** An index rebuilt from scratch with the pinned pandas 3 differs from it in 11 of 3,094 passages: the shipped one was built earlier under an older pandas, which counted JSON nulls as the text `None` and summarised the `records.json` and `DCC.json` table cards, whereas under pandas 3 the table summary raises an error for those two (and for the two 3DBAG pages, whose cards are stubs in both indexes), so a rebuild keeps four stubs instead of two and counts nulls differently in some value lists. The other caches (PDF stores, Hebrides scan) were rebuilt identically.

## 4. Data modelling

There is **no training**: no model was trained, fine-tuned, distilled or adapted, and no feature engineering or hyperparameter search was done. What is "modelled" is the pipeline:

- **Generative model:** Qwen3.5-2B via Ollama (`qwen3.5:2b`, digest `dfaf2605162e689c8cac330dc4a190c4c50ad30aa47814a8fe9b79fa5127e97e`, mxfp8), temperature 0, seed 7, `num_ctx` 16384.
- **Non-generative components:** BM25 retrieval (own code); `BAAI/bge-reranker-v2-m3` cross-encoder (revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, Apache-2.0, used as published, for the 64 document questions only); `rapidocr-onnxruntime` (OCR word boxes for the Sanborn map images); `pdftotext` (poppler) for PDF tables. A `bge-m3` embedding router exists (`intent.py`) for reworded questions but did not fire on any Test question.
- **Validation** (none of it used to fit a model): the 9 Train questions (reproduced by the tools alone); `eval_core`, 219 questions generated from the Train families with answers computed by the tools, scored by a rule-based local scorer; independent recomputation of selected Test answers from the raw files with plain pandas, sqlite, rasterio, laspy and pdftotext (`src/evalkit/check_*phase.py`). Local scores overstated the leaderboard and several local gains lost on the leaderboard, so the leaderboard was the final measure.

## 5. Inference

For each Test question the runner (`scripts/run_test_full.py` → `qaloop.runner`) calls the agent, which does the steps in section 2. Budget per question: at most 15 model calls and 12,000 generated tokens, enforced by `llm.Budget` for every call (steps, final answer, rewrite, vision). In the final run the maximum was **7 calls and 651 generated tokens** for any question; none exceeded a limit. The answers file `run_final2/answers.jsonl` logs calls, generated and prompt tokens, seconds and the full action trace per question.

Output: `scripts/make_submission.py` writes the Markdown file in the order of `Test.csv` (`## <ID>`, the answer, `### Evidence`, lines `- SOURCE_ID | locator | claim`) and validates it (600 IDs, no empty answer, every evidence line starts with a known Source_ID).

## 6. Coding environment and run time

**Where the code was run:** locally on one computer, not on Colab, Kaggle or any cloud service. All development, every full Test run and the final run were done on this machine, with no paid service and no external API.

| | |
|---|---|
| Computer | Apple Mac with an Apple M3 Pro chip: 11 CPU cores, 14-core GPU, 18 GB unified memory, 32 GB of free disk during the final runs |
| Operating system | macOS 27.0.1 |
| Python | 3.12.13 (conda environment `agent_env`, Anaconda), packages exactly as pinned in `requirements.txt` (checked: installed versions equal the pins) |
| Editor and notebooks | Visual Studio Code; Jupyter notebooks for the data pipeline, scripts for the Test runs |
| Generative model | `qwen3.5:2b` served by Ollama 0.40.17 on the Metal GPU (no CUDA GPU involved) |
| Reranker | `BAAI/bge-reranker-v2-m3` through sentence-transformers on Apple MPS (the CPU also works, more slowly) |
| System tool | poppler `pdftotext` 26.07.0 |

See section 10 for the commands.

| Step | Time |
|---|---|
| Data pipeline `scripts/build_data.py` (notebook 01), run on a clean copy of the code with the raw data copied in | 27 s (18 s of it parsing); result identical to the original catalogue (609 questions, 66 packs, 188 sources) |
| First-use caches during the Test run (passage index, PDF table store, Hebrides/Seattle scans, OCR) | included in the Test run on a clean machine, not timed separately |
| Test run, 600 questions (final run, caches already built) | 70.7 min of per-question time, about 7.1 s per question; 73.6 min for the full clean-machine re-run including first-use caches |
| Writing and validating the submission file | seconds |

## 7. Performance

| Run | Same code and settings | Public score |
|---|---|---|
| `full_final2` (this submission) | yes | **0.775** (private **0.8005**) |
| `full_final` | yes | about 0.75 |

Two full runs of identical code and settings differ by about 11% of answers (wording) and about 5% (numbers), because Ollama's output is not bit-identical between runs even with temperature 0 and a fixed seed. **A re-run of this code should be expected to score close to, but not exactly, the submitted file;** our two identical-code runs scored 0.75 and 0.775 on the public leaderboard. **Clean-machine check (full re-run).** To test the instructions in section 10, this package was unzipped into an empty directory, the raw files were copied in, and the documented steps were followed: `scripts/build_data.py` (27 s), the shipped passage index copied to `data/index/`, then `bash scripts/run_final.sh` for all 600 Test questions (73.6 minutes including the first-use caches). The re-run validates (600 questions, no empty answer, none without evidence), used at most 7 calls and 612 generated tokens per question, none over a limit. Compared with the submitted file: **571 of 600 answers are identical in text (95.2%), 588 have the same numbers (98.0%), 591 have an identical evidence block (98.5%) and all 600 cite the same sources.** The 12 answers with different numbers differ in rounding or in which supporting figure is quoted, not in the headline result (for example 16.07 m² against 16.1 m² for the same quantity). An earlier 60-question check made with a rebuilt passage index instead of the shipped one gave 53 of 60 identical, which is why the index is shipped.

Earlier history (score 0.1487 for the first end-to-end run to 0.775) is in `README.md`.

## 8. Error handling and logging

Every tool exception becomes an observation for the model instead of a crash; repeated identical calls are answered without being re-run and three repeats force the final answer; a failed question is logged and the run continues (runs are resumable: finished IDs are skipped). The budget log, action trace, unsupported numbers and elapsed seconds of every question are in `answers.jsonl`; `config.json` records the model digest and options, package versions, Python version, git commit and whether the tree was dirty. The submission validator fails on empty answers, missing evidence, missing or duplicate IDs.

## 9. Maintenance and monitoring

The pipeline is a batch job over a fixed question set. To add a dataset, add a `*phase.py` module that reads the raw files and returns a facts block and evidence, and an independent check in `src/evalkit/check_*phase.py`; every phase has a switch (`QALOOP_<NAME>PHASE=0`). `python -m unittest discover -s tests` runs the unit tests. Dependency versions are pinned in `requirements.txt`.

## 10. How to reproduce

Requirements: Python 3.12, internet access for the first run (pip, the Ollama model, the reranker weights from Hugging Face), `pdftotext` (poppler: `brew install poppler` or `apt install poppler-utils`) and [Ollama](https://ollama.com). Tested on macOS only (Apple M3 Pro, 18 GB). On Linux, `ifcopenshell` 0.9 wheels need glibc 2.38 or newer; without it the IFC questions (24) fall back to a text parser and their answers will differ.

```bash
# 1. environment
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. model (the only generative model)
ollama pull qwen3.5:2b              # Ollama must be running; digest dfaf2605162e…

# 3. data: put the competition download into data/raw/ (Train.csv, Test.csv, SourceManifest.csv,
#    AllowedDatasets.csv, SampleSubmission.md, and either sources/ or the SourceMaterials zip under archive/)
#    then build the catalogue and the parsed data (idempotent; checks SHA-256 of every source)
python scripts/build_data.py       # runs the code cells of notebooks/01_data_pipeline.ipynb

# 3b. recommended: use the exact passage index of the submitted run (section 3)
mkdir -p data/index && cp data_index/units.parquet data_index/units.manifest.json data/index/

# 4. the full Test run and the submission file (writes eval/runs/<NAME>/ and outputs/submissions/<NAME>.md)
bash scripts/run_final.sh my_rerun
```

`scripts/run_final.sh` sets the three switches the final run used (`CITYTOOLS_UNITRERANK=docs`, `QALOOP_DOCAPPEND=1`, `QALOOP_DOCRENDER=1`) and runs `scripts/run_test_full.py` then `scripts/make_submission.py`. The first run on a clean machine also builds the caches listed in section 3 and downloads the reranker weights.

`python scripts/make_submission.py test_20261212_full_final2` rebuilds the submitted file byte for byte from `run_final2/answers.jsonl` (checked: identical SHA-256).

## 11. Rules compliance and disclosures

| Rule | How it is met |
|---|---|
| One generative model, ≤ 3B parameters | Qwen3.5-2B, 2.21 B parameters (vision encoder included), Apache-2.0. Nothing else generates text. |
| ≤ 15 calls, ≤ 12,000 generated tokens per question | Enforced in code; maximum in the final run 7 calls and 651 tokens (`answers.jsonl`). |
| Other models non-generative | BM25, BGE reranker (cross-encoder), OCR, optional BGE-M3 embeddings (not used on Test). |
| Open source only | All packages and weights are open and free (`requirements.txt`). Code: Apache-2.0 (`LICENSE`). Each source keeps its own licence. |
| No learning from Test | No model was trained or tuned. Test questions and sources were read to design tools and to check outputs by hand against the raw files, which the organisers allowed for reusable calculators computed from the source data. No Test answer, question text or Test question ID is stored in the code or used as training data. |
| Seeds and versions | Temperature 0, seed 7; versions pinned; model digest and git commit recorded per run. Output is not bit-identical between runs (section 7). |

Facts a reviewer should know, stated plainly:

1. **Dataset-specific phases.** About 23 modules in `src/qaloop/*phase.py` compute the numbers for one dataset each (for example Victoria GTFS, Hebrides rasters, Helsinki graph, Trindade load curves). They read the raw files at run time. They choose which computation to run by matching the wording of the question (about 575 such tests) so they are written for the Test questions, and some fall back to generic code on reworded questions.
2. **Hand-written lead sentences.** About 155 text templates (for example `ANSWER: NO … because …`) were written by hand for question patterns (traps such as "does this source support the claim"); the numbers inside them are computed at run time from the data, the wording and the conclusion rule are hand-written. A few dozen source facts are typed into the text instead of read at run time (for example a few dates and ID lists in `esaphase.py`, `stats19phase.py`, `desnzphase.py`, `loadphase.py`).
3. **One hard-coded Test-source entity.** `src/qaloop/graphphase.py` defaults to one named building in the Helsinki graph when a roof question's Context does not give a building ID.
4. **Evaluation sets built on Test sources.** `src/evalkit/` contains evaluation-only question sets and independent oracles built on Test sources (`testsrc.py`, `smoke_*.py`, `check_*phase.py`). They were used to check outputs and were never used to train or tune a model.
5. **Earlier hard-coded module removed.** A module that held hand-copied answers for the 64 document questions (`docfacts.py`) was deleted on 2026-12-07 and is not part of the final run. The document questions use generic retrieval, a PDF table store and table calculators.
6. **How this file was chosen.** Several complete runs were made with the final code and settings; this file is one of them and was chosen by its leaderboard score. No answer was selected, merged or edited by question ID.

A full audit of items 1 to 3 is in `docs/compliance_audit.md`.

## 12. Known limits

The 2B model sometimes quotes the wrong one of two nearby numbers from a correct facts block; the document packs (PDF papers) score lowest because tables are hard to read as text; scanned-map answers (15 questions) rely on OCR and a vision call that is not deterministic. Detailed lessons are in `LINEAGE.md` (kept in the repository, not in this package). Table summaries (`citytools/tables.card`) fail on columns with missing values under pandas 3 for some tables (a rebuilt index keeps a stub for them); this is why the original index is shipped.
