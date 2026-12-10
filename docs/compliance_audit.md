# Compliance audit of the dataset phases (2026-12-07)

Rule being checked (organisers' clarification as relayed to the team, not independently verified): Test questions and sources may be
inspected to design reusable tools and prompts; hard-coded answers and Test-ID lookups are prohibited; answers must be derived from
the supplied sources at inference time.

## Method
Static scan of `src/**` and `scripts/` (AST for string literals; regex for question-wording triggers). Counts are approximate.

## Findings
| Check | Result |
|---|---|
| Test question IDs embedded in code | **None.** The only IDs in code are the 9 Train IDs in `src/evalkit/train_elements.py`. |
| Hand-copied data tables / answer values in bulk | **Was present in `docfacts.py` (deleted 2026-12-07).** No other module has it in bulk. |
| Question-wording triggers (`re.search(<phrase>, question)`) | About 575 across 23 phase modules (vecphase 99, dubphase 44, ucd/stats19 36, eth 32, graph 30 ...). Used to pick which computation runs. |
| Hand-written verdict sentences (`ANSWER: NO/YES ... because ...`) | About 155 string literals across the phases (vicphase 20, esaphase 17, montrealphase 16, dccphase 11, ...), roughly 130-150 questions. The numbers in them are computed at run time; the conclusion and its reasoning are written by hand for a specific question trap. |
| Source facts typed into the text by hand (not read at run time) | A few dozen, e.g. vecphase example coordinates, stats19 "vehicle_type 9 introduced 2005 (109 before)", desnz "gas year covers mid-May 2024 to mid-May 2025", esa "October 2022" / "December 2023" dates, vic stop IDs in text, load "370 clients" / "366 x 96". |
| Per-question selection of outputs by ID (`overlay_submission.py`, files v19-v33; the script has since been removed) | Selection is on our own outputs, not an ID lookup inside the agent, but the resulting files cannot be reproduced by one run. The final submission is a single run (decision 2026-12-07). |

## Risk tiers
* A (highest): conclusions fixed per question trap (`ANSWER: NO, ...`) and source facts typed by hand. These are the same pattern as docfacts, with computed numbers filled in.
* B: wording-triggered routing to a computation that reads the raw files. This is the reusable-tool pattern the organisers allow, but triggers match Test phrasings.
* C: generic code (tools, SQL, retrieval, GTFS/IFC/raster/LAZ readers).

## Open decision
Ask the organisers whether tier A is acceptable, or remove it: replace each fixed verdict by the guide text the verdict comes from
(retrieved at run time) and let the model conclude. Expected cost is high (the 2B model misreads long blocks), not measured.
