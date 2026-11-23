# AGENTS.md — GenAI for Good Challenge (Cities Edition) · Phase 1 Technical Assessment

> Working brief for any coding agent in this repo. Read it fully before starting a task.
> **Keep it current:** when you finish a task, update **§8 Status** and, if you made a design decision, **§9 Decisions**.
> Last updated: 2026-11-22 (notebook 02b)

---

## 1. The task in one paragraph

Build a **question-answering system** over a heterogeneous set of city data sources (reports, spreadsheets, GIS
layers, rasters, LiDAR, GTFS, IFC, scanned historical maps). For each of **600 Test questions** it must produce a
plain-English answer **plus evidence** pointing to the exact source location (page, sheet + cell, record, feature).
Questions span three domains — `transport`, `buildings_energy`, `urban_greenery` — and many need calculation,
spatial analysis, record comparison or recognising that the information is insufficient.

Competition page: https://zindi.world/competitions/GenAI-for-Good-Challenge
Organisers: IEEE Humanitarian Technologies × UNDP, hosted on Zindi.

## 2. Hard rules (compliance — never break these)

| Rule | Detail |
|---|---|
| **One generative model** | Exactly one generative model, **≤ 3B parameters total** (vision encoder included; quantisation does not reduce the count). |
| **Per-question budget** | ≤ **15 model calls** and ≤ **12,000 generated tokens** per question, *including* thinking, retries and self-checks. Log both per question. |
| **Other models** | Non-generative tools are fine: embeddings, rerankers, OCR, classifiers, GIS, calculators — as long as they don't call another generative model. |
| **Open source only** | Open-source languages/packages/weights. No paid APIs, no free trials needing a card. No AutoML. |
| **No learning from Test** | Test questions, Test sources, their public copies/derivatives and our own Test answers must **never** be used for training, fine-tuning, distillation, self-training, pseudo-labelling or any learned adaptation — of *any* model (LLM, embedder, reranker, router). Parsing, indexing, retrieval and calculation on Test sources at inference time **are allowed**. |
| **Training data** | Only the 3 Train families (`dft-bus-2026`, `hsy-energy-2024`, `liverpool-tpo-2026`, 22 files) or datasets the organisers approve in `AllowedDatasets.csv`. Proposals by email, subject *"GenAI for Good Challenge: Dataset proposal"*, **deadline 30 Nov 2026**. |
| **Reproducibility** | Set seeds, pin versions, document model/settings/data sources. Top-100 teams get 48 h to hand over code that reproduces the score end to end. No custom pip packages. Code is released under a permissive licence (MIT/Apache-2.0). |
| **Licences** | Each source keeps its own licence (see `SourceManifest.csv`). Keep attribution. |

Submission limits: **1 per day, 20 total**. Close: **13 Dec 2026**. Select 2 submissions for final scoring.

## 3. Scoring (what to optimise)

LLM judge vs checked reference answers. Each question has required answer elements; per element:

- correctness `c` ∈ {0, 0.5, 1}; evidence support `e` ∈ {0, 0.5, 1}
- element score = `0.8·c + 0.2·c·e` → evidence only counts when the answer is right
- wrong unit or wrong geographic scope = incorrect; unsupported/contradictory statements block full credit
- averaged within case → across cases in a domain → **equally across the 3 domains**

Implications: exact numbers with units and scope; state assumptions the Context imposes; say "insufficient" when it is;
cite precise locators; never pad the answer with unsupported claims.

## 4. Submission format

`data/raw/SampleSubmission.md` — every Test ID exactly once, in the given order:

```markdown
# Submission

## <question ID>

<answer in natural English>

### Evidence
- SOURCE_ID | locator | supported claim
```

Train evidence examples (style to imitate in the locator):
`bus01.ods, sheet BUS01a, cell H23` · `zones-2026-06-23.geojson, properties.reference=1912/A1` ·
`trees-dataset-2026-06-23.csv, reference=TPO453, made_date and confirmed_date` · PDF evidence uses **excerpt PDF page numbers**.

## 5. Repository layout

```
ieee_hackathon/
├── AGENTS.md                      ← this file
├── notebooks/
│   ├── 01_data_pipeline.ipynb     ← organise → verify → catalogue → profile → parse (done)
│   ├── 02_tools.ipynb             ← tool tour + Gate 1 (Train answers) + Gate 2 (Test formats) (done)
│   ├── 02b_eval_set.ipynb         ← Test type audit, eval_core generation, scorer gates (done)
│   ├── 03_retrieval.ipynb         ← (next)
│   └── StarterNotebook.ipynb      ← organisers' starter (reference only)
├── data/
│   ├── raw/                       ← NEVER EDIT. As downloaded, canonical names.
│   │   ├── Train.csv  Test.csv  SourceManifest.csv  AllowedDatasets.csv  SampleSubmission.md
│   │   ├── sources/               ← 188 files, SHA256-verified against the manifest
│   │   ├── archive/SourceMaterials.zip   ← full source archive (was misnamed SRC_535…_3dbag_page_a.zip)
│   │   └── _duplicates/           ← byte-identical duplicate downloads (safe to delete)
│   ├── catalog/                   ← small lookup tables (parquet; CSV copies) + tool_cards.json (LLM tool menu)
│   └── processed/                 ← parsed outputs, one per Source_ID (see §6)
├── src/
│   ├── citytools/                 ← deterministic tools (see §13); import with sys.path.insert(0, "src")
│   └── evalkit/                   ← eval-set generators + local scorer (see §12, §14)
├── eval/                          ← data only; code is in src/evalkit (a package named `eval` would shadow the builtin)
│   ├── sets/                      ← eval_core.parquet + .manifest.json, test_type_mix.csv (eval_testsrc_smoke later, separate)
│   └── runs/                      ← one folder per QA-loop run: answers, scores, budget log
└── outputs/submissions/           ← (planned)
```

`_to_delete/` (if present) holds stray scratch files — safe to delete.

## 6. Data model

### 6.1 Facts
- **188 sources** (166 Test, 22 Train) · **609 questions** (600 Test, 9 Train) · **155 Test cases**.
- Questions sharing the same `Source_IDs` list form a **pack** (66 packs). Retrieve **only inside the question's pack**.
- 29 sources belong to more than one pack → files are never copied per pack; packs are a lookup.
- Every pack has organiser **guide** files (`SourceGuide`, `ReadingGuide`, `Analysis.md`, `Attribution`, …). They
  define conventions (CRS, stored vs displayed values, counting rules). **Always put a pack's guides in the prompt.**
- The question's `Context` column sets the snapshot, assumptions and rounding rules. Always pass it to the model.

### 6.2 Catalogue tables (`data/catalog/`)

| File | Key columns |
|---|---|
| `sources.parquet` | manifest columns (`Source_ID, File, Source_Set, Original_File, Publisher, Licence, …, SHA256, Bytes`) + `ext, family, role, path, MB, packs (list), n_packs` |
| `packs.parquet` | `pack_id, dataset, domain, splits, source_sets, source_ids (list), n_sources, n_questions, n_cases, contexts (list)` |
| `questions.parquet` | `ID, Case_ID, Domain, Question, Context, Source_IDs (list), Answer, Evidence, Split, pack_id` |
| `source_profile.parquet` | `Source_ID, family, role, MB, profile (JSON: rows/sheets/pages/CRS/bbox/raster size/points…), ok` |
| `integrity.parquet` | per-file existence, size and SHA256 check |
| `processing_log.parquet` | per-file parse `status` (ok / cached / on_demand / error), `detail`, `seconds` |

`family` values → parser: `document`, `metadata`, `schema`, `netex`, `table`, `gtfs`, `json_records`, `spreadsheet`,
`vector`, `cityjson`, `archive`, `raster`, `pointcloud`, `bim`, `image`, `database`.
`role` values: `guide` (organiser-written), `metadata` (publisher catalogue/licence/dictionary), `data`.

Family counts: document 53 · metadata 26 · table 29 · spreadsheet 22 · vector 19 · gtfs 11 · json_records 7 ·
raster 7 · archive 2 · cityjson 2 · netex 2 · pointcloud 2 · image 2 · schema 2 · bim 1 · database 1.

### 6.3 Processed outputs (`data/processed/`) and their locators

| Folder | Content | Locator to cite |
|---|---|---|
| `text/<SRC>.jsonl` | chunks `{source_id, file, chunk, locator, role, text}` (~1500 chars, 150 overlap) | `page N` (PDF), `section '…', paragraph N` (DOCX), `section '…'` (HTML), `lines a-b ('heading')` (MD/TXT/JSON/XML) |
| `tables/<SRC>.parquet` | CSV / GTFS / JSON records; **all values as text**, no NA conversion | `_line` = physical CSV line (header = 1); `_record` = 0-based JSON array index |
| `tables/<SRC>.parquet` (cityjson) | 3D BAG CityObjects flattened: `_fid, feature_id, object_id, object_type, lods, attr.*` | `_fid` + `attr.identificatie` |
| `cells/<SRC>.parquet` | one row per non-empty cell: `sheet, cell, row, col, value (stored), type, display (as shown), display_exact, number_format, formula` | `sheet` + `cell` |
| `cells/<SRC>__merged.parquet` | merged ranges | — |
| `vector/<SRC>__<layer>.parquet` | GeoParquet, **original CRS, unrepaired geometry**, `_fid` (feature index), `_valid` flag | `_fid` / key property, e.g. `properties.reference=…` |
| `archives/<SRC>/…` | extracted zip members (Seremban GTFS); parsed members in `tables/<SRC>__<member>.parquet` | member + `_line` |
| `images/<SRC>__ocr.parquet`, `images/crops/` | OCR word boxes for Sanborn sheets (cached by `maps.ocr`), saved crops | sheet + pixel box |

Note: some vector files are named `<SRC>__<SRC>__<stem>.parquet` (the layer name repeats the file stem). Always load
through `citytools.spatial.load(src)`, which globs `<SRC>__*.parquet`.

**On demand (profiled only, read by tools later):** rasters (`.tif`: WorldCover, DTM/DSM, elevation), point clouds
(`.laz`), IFC model, Sanborn map images (`tombstone-1/2.jpg`), Helsinki graph SQLite, NeTEx XML (>5 MB).

### 6.4 Data conventions
- Never modify `data/raw/`. Derived data goes to `data/processed/` or `data/catalog/`.
- Keep values as published (`[z]`, blanks, `NULL`, leading zeros). Convert types per question, not at ingest.
- **Stored vs displayed numbers:** some Contexts say "use stored cell values", others "use numbers as visibly
  formatted" — `cells` has both (`value`, `display`). ODS display text is exact; XLSX display is rendered
  (`display_exact` flags uncertain cases).
- Never repair, simplify or reproject geometry unless the question tells you to; compute in the CRS the
  Context/guide specifies.
- Different formats of the "same" dataset are **not** row-for-row copies (Train note). Reconcile by key.

## 7. Target architecture

```
question + Context + pack_id
  → router (rules / 1st LLM call): question type = lookup | calculation | spatial | comparison | insufficient
  → retrieval inside the pack: guides (always) + text chunks (embeddings + reranker) + table/column descriptions
  → tools (deterministic Python, no LLM): DuckDB over tables, cell lookup, GeoPandas/Shapely, rasterio, laspy,
     ifcopenshell, GTFS routing, date maths, unit conversion
  → LLM writes the tool plan / code, reads tool results, writes the answer + evidence
  → self-check call (claims vs evidence; units; scope) → submission writer + validator
```

- **LLM candidate:** `Qwen/Qwen3.5-2B` (2.3B total, Apache-2.0, natively multimodal → also reads Sanborn map crops).
  Thinking **off** by default (thinking tokens count toward the 12k budget).
- Small models should *not* do arithmetic; tools compute, the model explains.
- Sanborn map questions (15 Test Qs, pack `buildings_energy__sanborn-tombstone-1886-selected`): OCR word boxes to
  locate labels → crop → colour sampling against the legend key → VLM on the crop for storeys/symbols.

## 8. Status

**Done**
- [x] Raw files organised into `data/raw/`, all 188 sources SHA256-verified.
- [x] Catalogue: sources, packs (66), questions; Train/Test separation check passes.
- [x] Profiles for all 188 files (0 failures).
- [x] Parsers: text, tables, GTFS, JSON records, spreadsheets (cell-level), vector, CityJSON, archives → 173 parsed, 15 on demand, 0 errors.
- [x] Spot checks: Train-cited cells/records are findable (Helsinki `Tulokset!AA9`, `bus01.ods BUS01a!H23`, Liverpool `TPO453`).
- [x] `src/evalkit` + `02b_eval_set.ipynb`: **eval_core = 219 questions, 56 cases, 26 templates** (77 buildings_energy · 76 transport · 66 urban_greenery), Train sources only, answers computed by citytools. Scorer gate: Train references 1.000, blank 0, no evidence 0.800; generated references 1.000; numbers +7% → 0.70; deterministic for seed 20261122.
- [x] `src/citytools` (11 modules, 100 tool cards) + `02_tools.ipynb`. **Gate 1: 16/16** Train reference checks reproduced by tools alone. **Gate 2: 20/20** tools run on real Test formats; King County LAZ rebuilds the supplied min/max teaching grids cell for cell.

**Next (in order)**
1. [ ] Re-run `01_data_pipeline.ipynb` once end to end on this machine (a run was interrupted; the notebook is idempotent).
2. [x] **`02_tools.ipynb`** — done (see §13). Original spec kept for reference:
   - `cell(source_id, sheet, cell, mode="stored"|"display")`, `find_cells(source_id, text)` over `processed/cells`
   - DuckDB views over every `processed/tables` file (`tbl_<SRC>`); `sql(query)` helper; `row_locator(src, _line)`
   - spatial: load layer, `area(crs=…)`, `overlap`, `distance`, `within`, `bbox_filter`, validity report — no repair unless asked
   - raster: class counts / area per class (WorldCover), masked stats, compare two rasters cell-by-cell
   - point cloud (laspy): counts by classification, elevation stats in a polygon
   - GTFS: load feed into DuckDB, service-day resolution from calendar/calendar_dates, stop-to-stop travel time, route/trip counts
   - IFC (ifcopenshell): element counts/properties; CityJSON: roof-surface areas, slope/azimuth filters
   - Sanborn sheets: OCR word boxes (text, x, y, w, h), crop helper, dominant-colour sampler, legend key from the pack guide
   - generic: date difference (inclusive/exclusive), unit conversion, HALF_UP rounding at the end only
   - Unit tests: every Train reference answer must be reproducible from tools alone.
3. [x] **`02b_eval_set.ipynb`** — done (see §14). 219 questions / 56 cases / 26 templates; all gates pass.
4. [ ] **`03_retrieval.ipynb`** — per-pack index over `processed/text` + table/column cards; guides pinned.
5. [ ] **`04_qa_loop.ipynb`** — router → retrieve → tools → answer + evidence; call/token budget counter; scored on `eval_core` after every change.
6. [ ] Submission writer + validator against `SampleSubmission.md` (every ID once, order preserved).
7. [ ] **First leaderboard submission as soon as 04 runs end to end**, even if rough — it calibrates the local scorer against the real one.
8. [ ] Iterate on failure categories; decide on fine-tuning only after the baseline (see §9).
9. [ ] (Optional, by **30 Nov**) dataset proposals to organisers for same-type external data (other cities' tree inventories, another GTFS feed, other Sanborn sheets from LoC, another WorldCover tile).

**Open questions for organisers** (post on the Zindi discussion board)
- Do size limits apply to non-generative models (embedders, rerankers, OCR)?
- Does a VLM used to read scans/maps count as the single generative model? (We plan to use one natively multimodal model, so this matters less.)
- MoE: total or active parameters?
- May a larger model be used offline (e.g. synthetic data from Train/allowed sources) if only the ≤3B model runs at inference?
- Can one base model use multiple LoRA adapters selected per question?

## 9. Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-11-19 | Packs (shared `Source_IDs` lists) are the retrieval unit; files stay in one folder. | 29 files are shared across packs. |
| 2026-11-19 | All table values stored as text at ingest. | Preserve `[z]`, blanks, nulls, leading zeros exactly. |
| 2026-11-19 | Geometry stored unrepaired in original CRS. | Questions test the published geometry. |
| 2026-11-19 | Base LLM: Qwen3.5-2B (provisional). | ≤3B incl. vision encoder; one model for text + map images. Qwen2.5-VL-3B rejected (~3.75B total). |
| 2026-11-19 | Fine-tuning deferred; tools first. | Only 9 Train Qs / 3 families; score depends on exact locators and maths. If used later: one format/tool-use LoRA trained on template-generated examples from Train families only. |
| 2026-11-21 | Order: tools (02) → eval set (02b) → retrieval (03) → QA loop (04). | Generators need the tools to compute reference answers; building generators first would duplicate the tools. |
| 2026-11-21 | Local eval set is primarily for **testing** the agent, not training. `eval_core` (Train families) is safe for any use; `eval_testsrc_smoke` (Test sources) is evaluation-only and must never train or tune a model. | 9 Train Qs are too few to measure changes; leaderboard is 1/day. Keeps Test separation auditable. |
| 2026-11-21 | Tools live in `src/citytools/` (local package imported by path), not inside notebooks. | Notebook 04 must run exactly the tested code; reproducibility review. |
| 2026-11-21 | King County grids are anchored on the tile extent: floor(min X), ceil(max Y) (header max Y 224999.99 → 225000). | Only this reproduces the supplied grids exactly (all 202,361 max cells, identical NaN mask). |
| 2026-11-21 | `parse_number` treats `d,ddd` as thousands, decimal comma only for 1–2 or ≥4 decimals. | A first version read `3,672` as 3.672; ratios hid the bug, absolute values exposed it. |
| 2026-11-21 | IFC: `ifcopenshell` preferred; STEP-text fallback for header and exact-type counts. | ifcopenshell wheels need GLIBC ≥ 2.38 on Linux; fallback keeps IFC questions answerable. |
| 2026-11-22 | Eval code in `src/evalkit/`, data in `eval/`. | `eval` as a package name shadows Python's builtin. |
| 2026-11-22 | Local scorer is rule-based (no LLM judge yet): numbers by magnitude ± tolerance with a separate unit check; Yes/No from sentence openings, else first-sentence negation; text by normalised substring; regex for qualitative claims; evidence = source ID **or filename** + locator token. | Train evidence names files, not Source_IDs; deterministic and fast; recalibrate after first leaderboard score. |
| 2026-11-22 | Reference answers print through `round_half_up`. | Python's binary `format` rounding (2.675 → 2.67) disagreed with HALF_UP element values. |
| 2026-11-22 | `citytools.core.round_half_up` casts with `float()` first. | NumPy 2 `repr` is `np.float64(…)` and broke Decimal parsing — a real tool bug found by generation. |
| 2026-11-19 | Any synthetic training data must be template-generated from Train/approved sources, with provenance per example (source ID + locator, generator, seed, script, file hash). | Data-provenance and code-review requirements. |

## 10. Environment

Python 3.10+. Notebook 01 installs what it needs: `pandas pyarrow openpyxl odfpy geopandas pyogrio shapely rasterio
"laspy[lazrs]" pypdf python-docx beautifulsoup4 lxml pillow duckdb`. Planned: `ifcopenshell`, an OCR engine
(PaddleOCR or Tesseract), `sentence-transformers` (embeddings/reranker), `vllm` or `transformers` for Qwen3.5-2B.
Notebook 02 adds: `rapidocr-onnxruntime` (OCR, pip-only, no system binary) and `ifcopenshell` (optional, see §9).
Disk: processed data ≈ 135 MB on top of 1.2 GB raw.

## 11. Working rules for agents

- Read §2 before touching models or data. If a change could affect compliance, stop and flag it.
- Never write to `data/raw/`. Never train or tune any model on Test material.
- Keep notebooks idempotent (skip existing outputs unless `FORCE = True`); log failures instead of crashing.
- Every new extractor must emit a citeable locator.
- Validate against Train before claiming an improvement; record results in §8.
- Update §8 and §9 at the end of every task.
- Use `citytools` for any computation the answer depends on; never let the LLM do arithmetic or geometry.
- New tools return `ToolResult(value, unit, evidence, notes, data)` with a citeable locator, get a one-line docstring
  (it becomes the tool card), and a check in `02_tools.ipynb`.
- Pandas gotcha: `itertuples()` renames columns that start with `_` (`_line`, `_fid`); use `to_dict("records")` or `row["_line"]`.
- Python 3.10 target: no same-type quotes inside f-strings (`f"{r["x"]}"` is a SyntaxError on 3.10; use `r['x']`).
- `AGENTS.md` has been overwritten twice by a stale copy (an editor tab holding an old version). Reload it from disk before editing; never save an old buffer over it.

## 12. Eval set spec (`02b_eval_set.ipynb`)

**Purpose.** Measure the QA loop many times a day without spending leaderboard submissions. Mainly a *test* set.

### 12.1 Two sets, kept physically separate
| Set | Built from | Allowed use | Size target |
|---|---|---|---|
| `eval/sets/eval_core.parquet` | 3 Train families only (+ approved datasets later) | Evaluation, prompt tuning, and training if we ever fine-tune | 150–300 Qs |
| `eval/sets/eval_testsrc_smoke.parquet` | Test sources, **hand-checked** | Evaluation only — checks that tools work on real Test formats. Never train or tune any model on it; declare it at code review. Optional. | 30–60 Qs |

### 12.2 Match the Test question mix
Rough keyword audit of the 600 Test questions (first matching rule wins — refine it in 02b):

| Type | Share | buildings_energy | transport | urban_greenery |
|---|---|---|---|---|
| Trap / "can we treat X as Y?" / does the source support a claim | ~33% | 78 | 59 | 64 |
| Calculation (share, change, total, count, rounding) | ~25% | 61 | 38 | 51 |
| Lookup / other | ~16% | 45 | 28 | 25 |
| Spatial (area, overlap, distance, CRS, raster cells) | ~12% | 38 | 6 | 27 |
| Date / period | ~7% | 23 | 13 | 7 |
| Reconciliation (duplicates, keys in one file only, nulls) | ~6% | 16 | 4 | 17 |

~7% of questions are explicitly hypothetical ("suppose", "imagine"). Weight `eval_core` to roughly this mix and score
the three domains equally, like the real metric. Reading Test questions to learn their *types* is fine; never copy
Test sources' facts into `eval_core`.

### 12.3 Record schema (same columns as `questions.parquet`, plus)
`ID, Case_ID, Domain, pack_id, Question, Context, Source_IDs, Answer, Evidence (list of "SRC | locator | claim"),
elements (list of {name, value, unit, tolerance, kind: number|text|bool|date}), qtype, template_id, seed, generator_version`.

- **Answers are computed by tools, never written by an LLM.** Each generator calls the 02 tools to get value + locator.
- Each template has variants: wrong-unit trap, stored-vs-displayed trap, "insufficient information", hypothetical inputs.
- Provenance per row: `template_id`, `seed`, `generator_version`, source IDs + locators; the set file's SHA256 is logged.
- A model may only *rephrase* question wording (optional), never produce answers; record if it did.

### 12.4 Local scorer (`eval/scorer.py`)
Mirror §3: per element `c` ∈ {0, 0.5, 1} and `e` ∈ {0, 0.5, 1}, score `0.8c + 0.2ce`, averaged per question → case → domain → equal-weight domains.
- `c`: numbers within the element's tolerance **and** correct unit/scope; text/bool via normalised match or keyword rules; 0.5 for right value with missing qualifier.
- `e`: 1 if a cited locator matches a reference locator (same source + same cell/record/page), 0.5 if same source but imprecise locator, 0 otherwise.
- Optional second pass with an open LLM judge for wording-heavy answers — evaluation only, not part of the submitted solution.
- Output per run to `eval/runs/<timestamp>/`: answers, element scores, failure category, calls/tokens per question.

### 12.5 Gates
- Every Train reference answer reproduced by tools (02 unit tests).
- Scorer gives the 9 Train reference answers ≈ 1.0, and blank answers 0.
- After the first leaderboard submission, compare local vs public score; adjust the scorer if they diverge badly.

## 13. Tool layer (`src/citytools`)

```python
import sys, os; sys.path.insert(0, "src"); os.environ["CITYTOOLS_PROJECT"] = "."   # from the repo root
import citytools as ct
from citytools import cells, tables, spatial, raster, pointcloud, gtfs, geometry3d, bim, maps, text
from citytools.core import find_source, round_half_up, pct_change, share, days_between
```

| Module | Key functions | Conventions built in |
|---|---|---|
| `core` | `find_source(pack, regex)`, `src_file`, `src_path`, `pack_sources`, `parse_number`, `round_half_up`, `pct_change`, `share`, `pp_diff`, `days_between`, `convert_length/area` | `[z]`-style markers kept as markers; HALF_UP; US survey foot = 1200/3937 m; international foot = 0.3048 m |
| `cells` | `cell(src, sheet, ref, mode)`, `value`, `block`, `view`, `find`, `lookup(src, sheet, row_label, col_label, cols="B:AA")`, `note(src, n)`, `notes_sheet` | `mode="stored"` (full precision) vs `"display"` (as formatted); ambiguous headers flagged |
| `tables` | `sql`, `table`, `card`, `find_rows`, `blanks`, `compare_keys`, `value_counts` | DuckDB views `tbl_<SRC>`; all text; locators `file, line N` / `record N` |
| `spatial` | `load`, `feature`, `area(src, crs, unit, **where)`, `geodesic_area`, `geodesic_distance`, `within_radius`, `circle_overlap_area`, `validity`, `bbox_filter`, `points_from_xy`, `summary` | no repair; planar area needs explicit CRS; blank X/Y → missing, not 0 |
| `raster` | `info`, `class_areas`, `compare`, `surface_difference`, `grid_stats`, `geodesic_row_areas` | all_touched=False; nodata excluded; WGS84 geodesic pixel areas; DSM−DTM float64, joint valid mask, centre selection, inclusive thresholds, linear percentiles |
| `pointcloud` | `header`, `class_counts(src, polygon)`, `z_stats`, `teaching_grids` | chunked reads; boundary-inclusive, holes excluded; withheld & class 7/18 excluded for grids |
| `gtfs` | `Feed.from_pack(pack)` / `Feed.from_archive(src)`, `.active_services(day)`, `.trips_on`, `.stops`, `.children`, `.nearest_stops`, `.departures`, `.direct_journey`, `.pathway_route(..., allowed_modes=(1,5,6,7))` | calendar window + exceptions; >24h same service day; blank numerics ≠ 0; reverse only bidirectional pathways |
| `geometry3d` | `bag_surfaces`, `bag_buildings`, `bag_page_counters`, `bag_roof_screen`, `graph_nodes(label)`, `graph_edges`, `graph_metadata`, `ring_area_3d`, `pos_list_area` | each Building once across pages; 3D ring areas (Newell); exact label membership; read-only SQLite |
| `bim` | `available`, `header`, `count`, `count_text`, `elements`, `storeys`, `element_ev` | locator `#step IfcType GlobalId=…` |
| `maps` | `ocr(src)` (cached), `find_label(src, text)`, `crop(src, box)`, `colours(src, box)` | OCR locates evidence only; colour names are descriptive — the sheet's key gives meaning |
| `text` | `guides(pack)`, `grep(src_ids, pattern)`, `chunks`, `full_text`, `pdf_page(src, n)` | PDF pages are physical excerpt pages |

Gates (rerun `02_tools.ipynb` after any tool change): Gate 1 = Train answers reproduced; Gate 2 = tools run on Test formats.

## 14. Eval set and scorer (`src/evalkit`, `eval/sets`)

```python
from evalkit import build, scorer
eval_core = build.load(PROJECT / "eval" / "sets")                 # 219 rows; `elements` parsed from JSON
res = scorer.score_set(eval_core, {qid: (answer_text, evidence_lines)})   # or scorer.parse_submission(md)
res["overall"], res["by_domain"], res["by_case"], res["by_question"], res["by_element"]
```

| Domain | Templates (count) |
|---|---|
| transport (bus, displayed values) | lookup_value 9 · pct_change 10 · share_of_base 8 · rank_regions 7 · marker_trap 13 · miles_km_trap 11 · km_per_journey 8 · missing_year 10 |
| buildings_energy (HSY, stored values) | change 10 · sector_share 10 · share_gap 9 · largest_increase 7 · display_trap 12 · per_capita_unit 10 · missing_year 9 · pks_consistency 10 |
| urban_greenery (Liverpool TPO) | zone_area 11 · tree_distance 8 · made_confirmed_days 8 · missing_confirmation 12 · blanks_count 3 · trees_in_order 9 · zone_types 9 · csv_vs_geojson 1 · group_entry_iso 6 · register_vs_layer 2 |

Mix vs Test (audit types, %): trap 26.5 vs 33.3 · calc 30.1 vs 28.0 · lookup 11.9 vs 15.5 · spatial 17.8 vs 14.2 ·
date 13.2 vs 5.3 · reconcile 0.5 vs 3.7. The Train families limit reconcile/lookup variety; weights live in each
`gen_*.py` `TEMPLATES` dict. Record = `questions.parquet` columns + `elements` (name, kind, value, unit, tol,
aliases, claim, anchors[{src, file, loc}]), `qtype`, `template_id`, `seed`, `generator_version`, `audit_type`.

To add a template: write `fn(rng) -> (question, answer, evidence_lines, [Element], qtype, source_ids[, context])`
using citytools only, add it to `TEMPLATES` with a weight, rerun `02b_eval_set.ipynb` (all checks must pass).

