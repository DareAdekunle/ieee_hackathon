# Architecture

The active worktree uses generic inference after removal of question-specific phases. Historical scores describe older
revisions, not this pipeline. Rules and decision history live in [AGENTS.md](AGENTS.md).

## Principle

A ≤3B model is good at choosing and wording, bad at arithmetic, geometry and exact copying. So:

1. **Code finds the evidence and computes the numbers** (deterministic tools, DuckDB, GeoPandas, rasterio, laspy, GTFS).
2. **The model reads the verified facts and writes the answer** — one call when the facts already contain what is needed.
3. **Code checks the answer**: numbers and dates must trace to a tool result, the question, the retrieved sources, or be
   derivable from two supplied numbers. Otherwise one rewrite, then an answer built from tool results only.
4. **Evidence locators come from tools or retrieval**; their precision and support must still be checked.

## Data layer

```
data/raw/sources/   188 files, SHA256-verified (never edited)
data/catalog/       sources, packs (66), questions, profiles, tool_cards.json
data/processed/     text/ tables/ cells/ vector/ archives/ images/   one file per Source_ID, with citeable locators
data/index/         units.parquet (1,896 citeable units), pc_<SRC>.json (cached LAZ scans)
```

- A **pack** is a set of questions sharing the same `Source_IDs`. Retrieval and tools run only inside the question's pack.
- Every pack has organiser **guide** files that fix conventions (CRS, stored vs displayed values, counting rules). They
  are always in the prompt, together with the question's `Context` column.
- Values are stored as published (text, `[z]` markers, blanks); types are applied per question.
- JSON record nulls remain null (missing keys and explicit nulls are not distinguished); text values, including
  empty strings and literal `"None"`, remain strings. Numeric SQL views only convert columns whose nonblank values
  are all numeric. Blank-count helpers intentionally include blank-like strings.
- Shared text extractors emit JSON pointers or single PDF-page locators; image-based PDF pages with little native
  text get non-generative OCR with page, rendered pixel box, DPI and confidence. OCR requires Poppler `pdftoppm`
  and `rapidocr-onnxruntime`; adjacent boxes on a line are conservatively grouped, and output remains approximate.
- Notebook 01 stages each source's outputs and stores source, parser/dependency and output fingerprints in
  `catalog/parse_cache`. Notebook code-cell changes conservatively invalidate all parser caches. The index checks
  parser manifests and its own inputs and output, rejecting failed or stale sources. Existing pre-manifest outputs
  require a notebook 01 rebuild. OCR and embedding caches are separately content-keyed; embedding model names are
  not pinned to weight digests.

## Tool layer — `src/citytools`

Deterministic, no model. Each returns `ToolResult(value, unit, evidence, notes, data)` with a locator.

| Module | Purpose |
|---|---|
| `cells`, `sheetrank` | spreadsheet cells, stored vs displayed values; code-ranked sheet choice with label hints and aliases |
| `tables`, `records` | DuckDB views over parsed CSV/JSON/GTFS; rows pinned by an identifier named in the question |
| `spatial` | planar/geodesic area, distance, overlap, validity, in the CRS the question names; no geometry repair |
| `raster` | WorldCover class areas (centre-in-polygon, nodata excluded, geodesic pixel areas), cell-by-cell comparison, DSM−DTM |
| `pointcloud` | LAZ header, class counts, Z stats, King County teaching grids |
| `gtfs` | calendar + exceptions, service days, stops, pathway routing, departures |
| `geometry3d`, `bim`, `maps` | CityJSON/3DBAG roofs and counts, IFC elements, Sanborn OCR/crop/colour |
| `retrieve`, `passages` | BM25 over per-pack units (single-locator passages, source coverage, dedupe), context builder |

## Agent loop — `src/qaloop`

```
question + Context + pack_id
  │
  ├─ retrieve  ── pack guides + sheet directory + top passages (≈2.3k tokens median)
  ├─ pinned records   rows/features for identifiers named in the question (exact fields, blanks marked)
  │
  ├─ guarded source-derived facts
  │    spreadsheets       sheet ranking, cell lookup and comparisons
  │    tables/vectors      row grounding + model-written read-only SQL; tablephase is opt-in
  │    documents           retrieval and arithmetic on question values; extended docphase is opt-in
  │
  ├─ step loop (≤ 9 tool steps, schema-constrained JSON actions)
  │    tool menu filtered by the pack's file families; `calc` hidden until a numeric result exists;
  │    repeated/failed calls are answered without re-running; 3 repeats force the final answer
  │
  ├─ final answer — first call when "ready" (the facts already answer the question)
  ├─ answer check — numbers/dates traceable? one rewrite → else answer built from tool results
  └─ evidence — tool evidence + pinned records; if < 2 lines, top retrieved passages with a quote as the claim
```

### Model and budget

`llm.OllamaLLM("qwen3.5:2b")`, `think: false`, temperature 0, seed 7, `num_ctx` 16384, 120 s client timeout. Every call
(steps, forced final, answer-check rewrite, vision on a map crop) is charged to `llm.Budget`: ≤ 15 calls and ≤ 12,000
generated tokens; `num_predict` is capped by what is left. The model digest and parameter count are written to each
run's `config.json`.

### SQL phase details (`sqlphase.py`)

- Typed views: numeric-looking columns become DOUBLE, blanks NULL, decimal commas fixed; leading-zero IDs and marker
  columns stay text. Vector layers become `vec_<SRC>` with `_x, _y, _geom_type` and, for projected CRSs, `_area, _length`.
- Prompt rules: data rows only (never subtract 1 for the header), compute everything in the query, quote names that need it.
- Repair: wrong view names, `TRY_CAST(x) AS T` and file names used as tables; ≤ 3 retries, ≤ 2 successful queries;
  file reads blocked. Evidence and traces record the executed SQL, including repairs, rather than the model's draft.
- For narrowly recognized single counts of explicitly null or empty-string values, validate the count query and its
  named filters; correct only specific conflicting missing-value predicates, then return the computed count directly.
  If no valid query is obtained, report that the count was not established. Other questions use the usual model path.

### Answer check (`agent._unsupported`)

Allowed sources: question, Context, pinned blocks, the fact blocks, the retrieved context, tool results, cited units.
A number also passes when it is the sum, difference, product, ratio or percentage of two supplied numbers
(`_derivable`). Failure after one rewrite replaces the answer with the tool results (or "no value returned").

## Submission

`submission.write` emits `## <ID>` / answer / `### Evidence` lines `SOURCE_ID | locator | claim` for all 600 IDs in
template order; `submission.validate` refuses missing IDs, placeholders and evidence not starting with a known source.

## Evaluation

| Piece | Where | Notes |
|---|---|---|
| Local scorer | `evalkit/scorer.py` | per element `0.8c + 0.2ce`; averaged per question → case → domain → equal-weight domains |
| `eval_core` | `evalkit/gen_*.py` | 26 templates on Train families; answers computed by `citytools` |
| `eval_testsrc` | `evalkit/testsrc.py` | evaluation only; references from pandas on the raw files |
| smoke sets | `evalkit/smoke_esa.py` | evaluation only; hand-checked ESA and Seattle cases |
| Run folders | `eval/runs/<name>/` | `config.json`, `answers.jsonl` (answer, evidence, calls, tokens, trace), scores |

Local scores are sanity checks; only the leaderboard is independent. Test-source sets must never train or tune a model.

## Coverage today

Spreadsheet, table, document and spatial cases use the generic paths shown above. GTFS, rasters, point clouds,
IFC and map images have deterministic tools, but automatic end-to-end coverage after removing the specialized
phases has not been measured. Historical phase checks and evidence-refresh scripts are available in the prior Git
revision, not in this runtime.

## Roadmap

1. Code-made share/distinct/max templates for table questions (replace model-written SQL for the common patterns).
2. Document questions: table readers (rows of a PDF table as records) and better operand picking; then Sanborn colour/storey reading.
3. Default answers for trap questions ("can we treat X as Y"): state the limitation and cite the guide's wording.
4. Expand independent Train or approved-source tests for raster, GTFS, 3D and document processing.
