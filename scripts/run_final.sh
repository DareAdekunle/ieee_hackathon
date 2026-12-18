#!/usr/bin/env bash
# Reproduce the final submission end to end (the command that produced test_20261212_full_final2.md, public 0.775 / private 0.8005).
#
#   scripts/run_final.sh RUN_NAME
#
# Needs: data/raw/ filled with the competition files and notebooks/01_data_pipeline.ipynb run once (see DOCUMENTATION.md §3),
# the Ollama app running with `ollama pull qwen3.5:2b`, and the Python packages of requirements.txt.
# Output: eval/runs/RUN_NAME/ (answers, budget log, config) and outputs/submissions/RUN_NAME.md.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_NAME="${1:?usage: scripts/run_final.sh RUN_NAME}"

export CITYTOOLS_UNITRERANK=docs   # cross-encoder reranking of passages, document packs only (BAAI/bge-reranker-v2-m3)
export QALOOP_DOCAPPEND=1          # add table figures the model left out of a document answer
export QALOOP_DOCRENDER=1          # code writes the sentence where the table calculators settle a document question
# Model settings (temperature 0, seed 7, num_ctx 16384) are fixed in qaloop/llm.py and recorded in config.json.

python scripts/run_test_full.py "$RUN_NAME"
python scripts/make_submission.py "$RUN_NAME"
