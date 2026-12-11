"""evalkit — local eval set (eval_core) and scorer for the GenAI for Good Challenge QA system.

Modules
-------
schema          Element / QA records
structures      long-form views of the Train families (DfT bus tables, HSY energy blocks)
gen_bus         transport templates (bus statistics, displayed-value convention)
gen_hsy         buildings & energy templates (Helsinki region, stored-value convention)
gen_tpo         urban greenery templates (Liverpool tree preservation: areas, dates, keys, blanks)
build           generate → de-duplicate → group into cases → save with a provenance manifest
scorer          rule-based mirror of the challenge rubric (0.8·c + 0.2·c·e), submission parser
audit           question-type classifier for the Test mix (types only)
train_elements  answer elements for the 9 Train questions (scorer gate)

Everything is built from Train families only. Answers are computed by citytools, never by a language model.
"""
from . import audit, build, gen_bus, gen_hsy, gen_tpo, schema, scorer, structures, train_elements  # noqa: F401

__version__ = "0.1.5"
