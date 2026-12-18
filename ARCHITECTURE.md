# Architecture

Status as of 2026-12-17: describes the final system (submission `test_20261212_full_final2.md`, public 0.775, private 0.8005). Run commands, run times, rules compliance and disclosures: [DOCUMENTATION.md](DOCUMENTATION.md). The list of phases below was written on 2026-11-28; later phases (vector, IFC, load curves, bikeshare, ENB, UCD, STATS19, Montréal, Dublin, GRDF, Toulouse, SNCF, DESNZ, Victoria, ESA, Seattle, Sanborn, PDF table store) follow the same pattern.

## Principle

A ≤3B model is good at choosing and wording, bad at arithmetic, geometry and exact copying. So:

1. **Code finds the evidence and computes the numbers** (deterministic tools, DuckDB, GeoPandas, rasterio, laspy, GTFS).
2. **The model reads the verified facts and writes the answer** — one call when the facts already contain what is needed.
3. **Code checks the answer**: numbers and dates must trace to a tool result, the question, the retrieved sources, or be
   derivable from two supplied numbers. Otherwise one rewrite, then an answer built from tool results only.
4. **Evidence comes from code**, never from model-written text, so every locator is real.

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
  ├─ code-made fact phases (first that applies; no model call)
  │    spreadsheet packs  _auto_lookup   sheet chosen by sheetrank, lookup_many from the question's years/labels,
  │                                      comparison already computed (highest/closest/share/change)
  │    GTFS packs         gtfsphase      service-day counts, station/platform, entrance distance and pathway time,
  │                                      radius counts, flag counts
  │    raster packs       rasterphase    class areas inside the boundary, shares with/without water, change,
  │                                      transitions, tile coverage and direction of the gap
  │    Helsinki graph     graphphase     label/link counts, focus building, named relations, key facts first
  │    Hebrides packs     hebphase       study-area raster/point facts, pair unions, audit budget
  │    point-cloud packs  pointphase     header, class/withheld/first-last counts, extents, Z in metres, density,
  │                                      teaching-grid counts
  │    document packs     docphase       (OFF, opt-in) paper choice, best PDF pages + sentences, arithmetic on question numbers
  │                       sqlphase       row grounding for names/IDs/dates + model-written read-only SQL on typed views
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
- Repair: wrong view names, `TRY_CAST(x) AS T`, numeric `= ''`, file names used as tables; ≤ 3 retries, ≤ 2 successful
  queries; file reads blocked. Results and row locators go into the final prompt.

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

| Family (Test questions) | Approach | State |
|---|---|---|
| Spreadsheets (~72) | auto lookup + sheet ranking + block-aware lookups | strongest |
| GTFS (32) | gtfsphase facts | in v5 (26 of 32 answers got a facts block); no reference set, so no isolated score; the holiday-date fix needs a re-run |
| ESA WorldCover (28), Seattle LAZ (16) | raster/point facts | built; smoke 0.88 / 0.75 |
| Tables, JSON, vector (~190) |  grounding + model SQL | eval_testsrc 0.627 → 0.76 locally but v17 scored 0.4556 vs v15 0.47308; v17 pending |
| Documents (64) | docphase: paper choice, PDF pages in full + best sentences with page numbers, code arithmetic on numbers the question prints | built (v16) but OFF: scored 0.4599 vs 0.4730 without it; enable with QALOOP_DOCPHASE=1 |
| Outer Hebrides DSM/DTM + LAZ (24) | hebphase facts: per-study areas, admissible stats, point counts, unions, hole, audit-budget pair | built (v10); checked against citytools on one study, no reference set |
| Helsinki CityGML/OSM graph (24) | graphphase facts: exact-label counts, ID normalisation, enrichment links, heights, Dataset bbox check, 'Lautatarhankatu 10' building, named relations, parking and roof candidates | built (v13); ~19 of 24 answers match the facts on a hand read, no reference set |
| 3DBAG + Seremban (22) | bagphase (counts, PV screen, roof area, closed-solid volumes) + seremphase (2-leg connection scan, departures, inventory/trap lines) | built (v14); hand-read 20 of 22 |
| Sanborn (15) | sanbphase: OCR-located crops read by the vision model / re-OCR, parsed scale, hose, index rows, notes; key-convention rules | built (v15); ~9 of 15 right on a hand read; fill colour, storeys and block membership weak |
| IFC, NeTEx | tools exist, no automatic facts yet | next |

## Roadmap

1. Code-made share/distinct/max templates for table questions (replace model-written SQL for the common patterns).
2. Document questions: table readers (rows of a PDF table as records) and better operand picking; then Sanborn colour/storey reading.
3. Default answers for trap questions ("can we treat X as Y"): state the limitation and cite the guide's wording.
4. Grow `eval_testsrc` to the raster, GTFS, 3DBAG and document families with independent oracles.
