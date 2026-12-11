# Lineage — how the system got from 0.15 to 0.47

A day-by-day record of the GenAI for Good Challenge (Cities Edition) Phase 1 QA system: where we started, what we
changed, what each change scored, and what we learned. Sources of truth: git history, the decision log in
[AGENTS.md](AGENTS.md) §9, and the run folders in `eval/runs/`.

Last updated: 2026-11-28 · best public score **0.4730** (v15) · 5 of 20 leaderboard submissions used.

## 1. Leaderboard at a glance

| Date | Submission | Public score | Change vs previous scored | What was new |
|---|---|---|---|---|
| 2026-11-24 | v1 | 0.1487 | — | First end-to-end Test run (agent loop + spreadsheet lookups). 432 of 600 answers had no evidence |
| 2026-11-25 | v3 | 0.1715 | +0.023 | Answer check fixed (retrieved text and derivable numbers count as support); fallbacks 106 → 17 |
| 2026-11-26 | v5 | 0.2542 | +0.083 | Code-made facts for ESA WorldCover rasters and the Seattle LAZ tile (44 Qs); GTFS and table phases |
| 2026-11-26/27 | v10 | 0.2717 | +0.017 | Outer Hebrides facts (24 Qs), SQL repairs for share queries, Victoria re-run |
| 2026-11-28 | **v15** | **0.4730** | **+0.201** | Helsinki graph facts, generalised key facts, 3DBAG, Seremban, Sanborn (v11–v14 were never uploaded) |

```
0.50 |                                                   ■ v15 0.473
0.40 |
0.30 |                                ■ v10 0.272
0.25 |                       ■ v5 0.254
0.20 |
0.15 |  ■ v1 0.149  ■ v3 0.172
     +--------------------------------------------------------------
        11-24       11-25    11-26        11-27         11-28
```

The submission file version (v1 … v15) counts internal builds, not uploads. Only v1, v3, v5, v10 and v15 were submitted.

## 2. Day by day

### 2026-11-19 — Data and ground rules
- Organised the raw download into `data/raw/` (188 sources, SHA256-verified against the manifest); built the catalogue
  (66 packs, 609 questions) and confirmed Train/Test separation.
- Profiled all 188 files and parsed 173 of them (text, tables, GTFS, spreadsheets cell-by-cell, vector, CityJSON,
  archives); 15 large files left to be read on demand (rasters, LAZ, IFC, scanned maps, SQLite).
- Decisions: packs are the retrieval unit; all table values stored as text; geometry stored unrepaired; base model
  Qwen3.5-2B (provisional); fine-tuning deferred, tools first.
- Score: none yet.

### 2026-11-21 to 11-22 — Tools, eval set, retrieval
- Built `src/citytools` (11 modules, 100 tool cards): cells, tables, spatial, raster, point cloud, GTFS, 3D geometry,
  IFC, maps/OCR, text. Gate 1: 16 of 16 Train reference checks reproduced by tools alone. Gate 2: 20 of 20 tools run on
  real Test formats; the King County LAZ rebuilt the supplied teaching grids cell for cell.
- Built `src/evalkit` and `eval_core`: 219 questions, 56 cases, 26 templates on the Train families, answers computed by
  the tools. Rule-based local scorer (Train references 1.000, blank answer 0).
- Built retrieval (BM25 per pack, 1,896 citeable units); gate: every gold sheet in the model's context.
- Lessons: a first number parser read `3,672` as 3.672 (ratios hid it, absolute values exposed it); NumPy 2 repr broke
  a Decimal round-trip. Both were tool bugs found by generating questions.
- Repository first committed (11-22).

### 2026-11-23 — The agent loop
- Chose the runtime: Ollama `qwen3.5:2b`, thinking off, temperature 0, seed 7. Schema-constrained JSON actions so the
  step limit cannot be broken; budget tracker for the 15-call / 12,000-token rule.
- First real runs: Train 0.18, pilot 0.36 (one question per template). The 2B model picked the wrong spreadsheet
  sheet, swapped arguments, repeated failed calculations and invented numbers.
- Fixes, in order: label hints and value-mode taken from the question Context; sheet choice moved from the model to
  code (`sheetrank`); `lookup_many` with per-place arithmetic; unit-aware `calc`; stacked-block sheets (HSY); records
  pinned by identifier; CRS taken from the question; final answer checked against tool results.
- Result by end of day: smoke question 1.0 in 2 calls with the correct cells.

### 2026-11-24 — Pilot-driven fixes, then the first submission
- Train 0.18 → 0.41 → 0.51 → 0.69 → 0.77 → 0.88 → 0.84; pilot 0.30 → 0.63 (nine rounds, each removing a failure seen
  in a trace). Treated the pilot as the honest number; Train is only 9 questions.
- Added `_auto_lookup` (code makes the first lookup; first model call is the final answer), sheet lock, answer built
  from tool results when numbers cannot be traced, retrieval pass 2 (one locator per unit, source coverage, de-duplication).
- Added the SQL phase for table / JSON / vector packs (row grounding + model-written read-only DuckDB SQL on typed views).
- **Submitted v1: 0.1487.** 432 of 600 answers had no evidence. Cause: evidence came only from tools, and most Test
  answers used no successful tool. Fix: fall back to the top-3 retrieved passages with an exact locator.
- Diagnosis from the 600 Test traces: 220+ questions opened with `calc` before any data; spreadsheet tools aimed at CSV
  sources; 22 of 30 sampled questions used no successful tool.
- Lesson: local scores (0.63 pilot, 0.84 Train) overstated the leaderboard because Test packs contain formats the
  Train families lack.

### 2026-11-25 — Answer check and the first non-spreadsheet fact phases
- Found the answer check ignored retrieved passages and derived numbers: 106 of 600 correct answers had become "did
  not return a value". Fixed. **Submitted v3: 0.1715** (+0.023). Far less than the 18% of answers recovered, so most
  recovered answers were partly or wholly wrong.
- Built code-made facts for the ESA WorldCover rasters (28 Qs) and the Seattle LAZ tile (16 Qs): class areas inside the
  boundary, shares with and without water, change, point-class counts, extents, density. Smoke sets on Test sources
  (evaluation only): ESA 0.08 → 0.88, Seattle 0.17 → 0.75.
- GTFS facts for the Victoria pack: service-day resolution, station and platform lookups, entrance distances,
  radius counts; holiday names resolve to dates.

### 2026-11-26 — Measuring tables, SQL repairs, Hebrides
- **Submitted v5: 0.2542** (+0.083). Exact tool numbers in the prompt helped five times more than un-dropping model
  answers.
- Built `eval_testsrc` (159 table questions on Test sources, evaluation only, independent pandas oracle). Baseline 0.585
  (count_eq 0.95, share 0.21 the weakest). An earlier 0.391 was an oracle bug on semicolon CSVs.
- SQL repairs: drop an outer WHERE that repeats a FILTER condition (shares were always 100%), re-point queries to the
  view that has the column, drop literals absent from the question: eval_testsrc 0.585 → 0.678. Run-to-run noise is
  about 20% of table answers flipping, so ±0.04 is not signal.
- Outer Hebrides facts (24 Qs): study-area DSM/DTM statistics per the pack's Analysis.md, point counts, pair unions,
  audit-budget best pair; the 2B model dropped digits of long integers, so counts are printed with thousands separators.
- Wrote README, ARCHITECTURE and the Apache-2.0 licence.

### 2026-11-27 — Helsinki, independent oracles, 3DBAG, Seremban
- **v10 scored 0.2717** (+0.017).
- Helsinki graph facts (24 Qs): label counts, ID normalisation (2,980 → 2,919), enrichment links, heights, bbox checks,
  the Lautatarhankatu 10 focus building.
- Built `eval_v13smoke` (32 new-wording questions) with oracles that share no code with the system. On the
  as-committed v13 it scored **0.538**: the key facts were keyword-gated to the Test wordings. Generic fixes (full
  label-count table first, one key fact per label named in the question, pair cost for any two named studies) brought it
  to 0.923, but those fixes were made while looking at that set, so 0.923 is optimistic and 0.538 is the honest
  pre-fix number.
- 3DBAG facts (10 Qs): pages decoded with their transform, distinct buildings (4 of 5 entries), solar screen
  (3 faces, 107.63 m², 11.84 kWp), roof area from 3D vector area vs top-down (misses 18.9%), closed-solid volumes
  (LoD 2.2 582.1 m³ vs LoD 1.2 675.0 m³).
- Seremban GTFS facts (12 Qs): connection scan over two operator feeds (interchange group, 8-minute gap), direct
  departures, distinct stop ids, routes per operator.
- Built v11 to v14 as internal builds. None uploaded.

### 2026-11-28 — Sanborn and the 0.4730 submission
- Sanborn map phase (15 Qs): cached OCR boxes locate the water/fire note, the KEY, the title block, the index footnote
  and named places; crops are read by the vision model or re-OCR'd at 2x; code parses scale, hose and index rows.
  Fixes made on the way: label matching (skip the notes block and index unless asked), pick the label nearest the
  street named in the question, strip the key text from the vision prompt (it echoed it), and parse
  KEY / index / asterisk / surface / water facts into short lines with explicit reading rules.
- Seremban connection question: right verdict, wrong reason in v14. Added a "WRITE THE ANSWER AS" line; the answer now
  states the 6-minute gap against the 8-minute minimum.
- **Submitted v15: 0.4730** (+0.201 over v10).
- Environment incident: a stray `pip install` into the anaconda base upgraded NumPy to 2 and broke pandas. Restored
  NumPy 1.26.4 and OpenCV; the scratch virtual environment had been partly emptied by the temp-dir cleaner and was
  rebuilt (`scratchpad/v2`).

## 3. Local evaluation history (orientation only)

| Set | Questions | Start | Latest | Note |
|---|---|---|---|---|
| Train | 9 | 0.18 | 0.81–0.84 | Tuned on; too small to measure change |
| `eval_core` pilot | 26 | 0.30 | 0.63 | One question per template, ±0.04 per flipped question |
| ESA / Seattle smoke | 12 / 9 | 0.08 / 0.17 | 0.88 / 0.75 | References share code with the fact blocks |
| `eval_testsrc` | 159 | 0.585 | 0.678 | Independent pandas oracle; tables only |
| `eval_v13smoke` | 32 | 0.538 | 0.923 | Second figure is optimistic (tuned on the same set) |

Local scores never predicted the leaderboard well: Train 0.84 and pilot 0.63 sat beside a public 0.15, and my own
estimate for v14/v15 (0.29–0.31) was far below the real 0.4730.

## 4. What drove the score

| Lever | Evidence |
|---|---|
| Code computes the numbers and puts the few needed ones first, labelled, with thousands separators; the first model call is the final answer | v5 (+0.083 from 44 Qs), v15 (+0.201 from about 85 Qs) |
| Evidence comes from code (exact locators), never from model text | v1 → fixed with retrieval fallback |
| Answer check that checks without throwing correct answers away | v3 |
| Independent oracles on new wording | Exposed the 0.538 vs 0.923 gap |
| Keyword-gated key facts tuned to Test wordings | Failed on new wording; made generic |
| Free-form SQL from the 2B model | Still weak (shares, distinct counts); repaired, not solved |

## 5. Compliance through the work
- One generative model throughout: `qwen3.5:2b` (about 2.3B), every call charged to `llm.Budget`; worst case on a full
  Test run 14 calls and 2,888 tokens per question (limits 15 and 12,000).
- Test sources were only parsed, indexed and computed on at inference time. The Test-source evaluation sets
  (`eval_testsrc`, `smoke_esa`, `eval_v13smoke`) are evaluation only and never used to train or tune a model.
- Sanborn vision calls are made per question and counted in the same budget; no transcripts are cached across questions.
- Code is Apache-2.0; seeds, model digest and versions are written to each run's `config.json`.

## 6. Not yet done
- Document questions (about 64): passage retrieval plus the model only (the code-made step scored lower, v16; off).
- Table, JSON and vector questions (about 190): model-written SQL (table facts scored lower, v17; off); vector layers have no facts yet; weakest local templates are shares (0.21 at
  baseline) and distinct counts.
- Victoria GTFS (32): built, unmeasured; holiday-date re-run changed little (v15 answers kept).
- Sanborn: fill colour, storeys, roof marks and block membership still depend on the vision model and a faded scan.
- IFC and NeTEx: tools exist, no automatic facts.
- Dataset proposal to the organisers (deadline 30 Nov): no record in the repository that one was sent.


## Addendum — 2026-11-29: v16 (documents) scored lower

v16 replaced the answers to the 64 document questions with a code-made document step (paper choice, two full PDF pages plus
the best sentences, code arithmetic). Public score **0.4599, against 0.4730 for v15 (−0.013)**. Only 64 of 600 answers
changed, so those answers got clearly worse on average. Side by side, correct verdicts flipped to wrong ones and dates lost
precision. Cause (my reading): two full pages plus long rules made the 2B model worse at yes/no judgements than the old eight
short snippets. My own hand read had called the new answers "mixed". Action: `docphase` is off by default
(`QALOOP_DOCPHASE=1` enables it); v15 remains the best submission. Lesson: with this model less text is better, and a change
with no oracle should not replace a working context.


## Addendum — 2026-11-30: follow-ups, and v17 (tables) scored lower too

- **Victoria GTFS re-run** with the holiday-date fix: 5 of 32 answers changed, 4 by wording only, 1 worse (zero-traversal-time
  count 778 → 0). v15 answers kept.
- **Documents, arithmetic only:** `docphase.question_calcs` adds a short "Computed by code" block for numbers the question
  prints (4 of 64 questions); the old short snippet context is kept. Not re-run for any submission.
- **Table facts** (`tablephase`): exact counts, shares and statistics for the columns and values the question names.
  `eval_testsrc` 0.627 → 0.768 (max_count 0.52 → 0.98, mean 0.65 → 0.90, share 0.49 → 0.67). v17 = v15 + 125 re-run
  table/JSON answers. **Public score 0.4556, against 0.4730 for v15 (−0.017).**
- **Reading:** two submissions in a row (v16, v17) lost on the real judge after gaining locally. `eval_testsrc` names files
  and columns literally and uses a pandas oracle; real questions are wordier and more trap-like. Hand reads and local sets
  did not predict either loss. `tablephase` was later removed from the repository (see AGENTS.md section 9, 2026-12-10).
- **Lesson:** the large gains (v5, v10, v15) came from packs with no dedicated step (rasters, point clouds, Hebrides,
  Helsinki, 3DBAG, Seremban, Sanborn). Changing answers that already worked did not pay. Next candidate: vector-layer facts
  for the vector packs, submitted as v15 plus those packs only, after diffing which answers change.

Leaderboard: v1 0.1487 → v3 0.1715 → v5 0.2542 → v10 0.2717 → **v15 0.4730 (best)** → v16 0.4599 → v17 0.4556.


## Addendum — 2026-12-01: v18 (vector packs) built

The Zurich, Berlin and RNB packs (96 questions) had no dedicated step; v15 answered many with empty or wrong values ("1 record in
the circle", "No eligible streets", an 838-row dump). `qaloop/vecphase.py` computes exact facts from the files (planar maths in
EPSG:2154 / 2056 / 25833, key audits, counts, circle overlap) and, as in the earlier winning phases, the first model call is the
final answer. Facts are checked by `evalkit/check_vecphase.py` with different methods (9/9 pass). After a first run, verdict
questions were fixed by adding guide-derived wording to the facts (3D parts are not trees; a null planting year is unknown; an
explicit "circles do NOT overlap" line) and 33 questions re-run. Two answers kept their v15 text. v18 = v15 + 94 new answers
(`outputs/submissions/test_20261201_v18.md`); it has not been submitted. Unlike v16/v17, the replaced v15 answers were mostly
empty or wrong, so this follows the lesson "extend facts to packs with no dedicated step".


## Addendum — 2026-12-11: per-pack answer and evidence states for run c4 (evaluation only)

Independent oracle references (written from the raw files without seeing our answers; `eval/oracle/`, git-ignored, never used to
train or to edit an answer by question ID) scored run `c4` (leaderboard 0.7627; oracle domain-equal 0.752). States per question:
**answer** = correct (every required element right), partial, wrong (no element right); **evidence** is judged on the elements
the answer got right: complete (exact locators), incomplete (right but imprecise: whole sheet, column, day, or the wrong file of
the right dataset), wrong (no usable locator). The oracle's references are not the organisers', so single cells can differ.
Sorted by mean question score, worst first.

| Pack | n | Correct | Partial | Wrong | Ev. complete | Ev. incomplete | Ev. wrong | Mean | Major cause |
|---|---|---|---|---|---|---|---|---|---|
| PLOS Accra / Burgos / Kenya papers | 36 | 1 | 22 | 13 | 10 | 14 | 12 | 0.27 | The 2B model misreads or garbles table values (17 cases) or declines (8); evidence points to the wrong page when the value is wrong |
| World Bank Kenya road safety | 12 | 1 | 8 | 3 | 11 | 1 | 0 | 0.41 | Declines or omits the derived value and the "what 46% measures" caveat; evidence fine |
| PVGIS status 2024 | 16 | 3 | 12 | 1 | 12 | 3 | 1 | 0.59 | Right headline, qualifier missing (cSi, footnote definitions); a few wrong verdicts |
| 3DBAG + Seremban | 22 | 4 | 18 | 0 | 7 | 15 | 0 | 0.61 | Omitted parts (panel area, counts, missing inputs); evidence names the file, not the `stop_times` lines or the right file |
| Seattle LAZ | 16 | 4 | 12 | 0 | 4 | 8 | 4 | 0.69 | Cell counts and record totals left out; evidence cites the survey file, not the grid rasters |
| Trindade loads | 24 | 8 | 16 | 0 | 12 | 12 | 0 | 0.70 | Secondary energies and labels omitted; evidence is a whole-day range |
| ESA WorldCover | 28 | 13 | 15 | 0 | 11 | 11 | 6 | 0.74 | km² and cell counts only in the evidence claim; evidence cites rasters, not ProductNotes / ReadingGuide |
| RNB buildings | 32 | 18 | 13 | 1 | 15 | 15 | 2 | 0.74 | Reason or caveat missing (plots are intersections, not ownership); wrong record or a generic array cited |
| Zurich trees | 32 | 17 | 14 | 1 | 17 | 14 | 1 | 0.76 | Counts omitted (77,229; 2,045) and some wrong reasons; second source not cited |
| Helsinki graph | 24 | 10 | 14 | 0 | 8 | 16 | 0 | 0.77 | Totals and explicit "No" only implied; evidence misses `osm_type` / ID normalisation |
| Berlin trees | 32 | 14 | 18 | 0 | 18 | 14 | 0 | 0.77 | Denominators and tie status not stated; evidence imprecise |
| Capital Bikeshare | 24 | 12 | 12 | 0 | 12 | 10 | 2 | 0.78 | Limits of the evidence and exact date ranges omitted; imprecise line blocks |
| Montréal trees | 24 | 10 | 14 | 0 | 18 | 6 | 0 | 0.79 | Totals and reasons omitted; zero-row locators missing |
| DESNZ NEED | 12 | 6 | 6 | 0 | 9 | 3 | 0 | 0.80 | Baseline totals, rounding, Note 1 reason omitted |
| Esplanades IFC | 24 | 13 | 11 | 0 | 18 | 3 | 3 | 0.80 | Footprint area and full list of missing inputs left out; a few wrong reasons |
| Outer Hebrides | 24 | 11 | 13 | 0 | 17 | 7 | 0 | 0.80 | Pixel counts missing, some garbled lines or signs; pair evidence says "all six studies" |
| SNCF accessibility | 5 | 2 | 3 | 0 | 5 | 0 | 0 | 0.82 | Interval lengths and totals only in evidence lines |
| UCD energy stock | 24 | 14 | 10 | 0 | 12 | 11 | 1 | 0.82 | Row counts and EUI values omitted; guide or data file only |
| ENB2012 | 24 | 11 | 13 | 0 | 16 | 7 | 1 | 0.82 | Ties and units not addressed, one X6/X8 slip; workbook only cited |
| Sanborn | 15 | 8 | 6 | 1 | 13 | 1 | 1 | 0.83 | Vision model gets fill colour (adobe vs brick) and storeys wrong |
| GRDF | 10 | 7 | 3 | 0 | 9 | 1 | 0 | 0.85 | Reference periods and per-point values omitted; one wrong claim that P011 is undefined |
| Dublin trees | 36 | 23 | 13 | 0 | 13 | 23 | 0 | 0.87 | Denominators and reasons omitted; one column or a whole file cited |
| eThekwini | 24 | 17 | 7 | 0 | 17 | 7 | 0 | 0.87 | Scope caveat omitted; sheet-level, not cell-level, evidence |
| Victoria GTFS | 32 | 24 | 8 | 0 | 20 | 12 | 0 | 0.89 | Secondary values (134, 162 s, UTC date) only in evidence; timezone not cited |
| Toulouse | 6 | 5 | 1 | 0 | 4 | 2 | 0 | 0.91 | One wrong reason (cumulative vs annual); guide not cited |
| DCC legacy offices | 6 | 5 | 1 | 0 | 4 | 2 | 0 | 0.94 | Scope of the readings omitted; Totals line not cited |
| STATS19 | 24 | 22 | 2 | 0 | 15 | 9 | 0 | 0.96 | Missing explanation of why totals differ; `Analysis.md` or wrong file cited |
| DCC energy certificates | 12 | 11 | 1 | 0 | 9 | 3 | 0 | 0.98 | One omitted percent change; reason not cited to the guide |
| Hebrides (greenery, 2 Qs) | 2 | 2 | 0 | 0 | 1 | 1 | 0 | 0.97 | `Analysis.md` guide line missing |

**Reading.** 17 of the 21 wrong answers are in the three document packs, caused by the 2B model reading tables badly, not by
retrieval or evidence. Everywhere else the loss is partial answers (the headline is right; a secondary value, denominator,
caveat or reason is missing), then evidence that is right but imprecise. "Wrong evidence" is rare and sits in PLOS, Seattle and
ESA. Adding guide or metadata lines to match the oracle's citations is not a safe lever: the real judge scored it −0.005
(`c4_guideonly`), and prefixing claims with the place −0.060; only more precise versions of the lines already cited have support.
