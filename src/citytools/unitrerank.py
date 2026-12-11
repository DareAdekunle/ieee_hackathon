"""Cross-encoder reranking of retrieved passages (non-generative tool).

BAAI/bge-reranker-v2-m3 (XLM-RoBERTa cross-encoder) scores (question, passage) pairs and outputs one relevance logit per pair; it never
generates text. `retrieve.search` uses it for document packs (papers and reports) only: BM25 proposes 40 candidate passages and this
model orders them, so the passages that reach the prompt are the ones that match the question best. Pretrained weights are used as
published; nothing is trained or fitted, and no Test text is stored. Switch: CITYTOOLS_UNITRERANK = docs | off (default) | all.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache

import pandas as pd

MODEL = os.getenv("CITYTOOLS_UNIT_RERANKER", "BAAI/bge-reranker-v2-m3")
MAX_CHARS = 1500
POOL = 40


@lru_cache(maxsize=1)
def _model():
    import torch
    from sentence_transformers import CrossEncoder
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return CrossEncoder(MODEL, max_length=512, device=device)


def rerank(query: str, pool: pd.DataFrame, min_pool: int = 2) -> pd.DataFrame:
    """Order a candidate frame (needs a `text` column) by cross-encoder relevance to the query, best first. If the model cannot be loaded the
    candidates are returned in their BM25 order and one warning is printed."""
    if len(pool) < min_pool:
        return pool
    try:
        scores = _model().predict([(query, str(t)[:MAX_CHARS]) for t in pool.text], batch_size=16, show_progress_bar=False)
    except Exception as e:                                   # never stop a question because the reranker is unavailable
        if not getattr(rerank, "_warned", False):
            print(f"[unitrerank] reranker unavailable ({type(e).__name__}: {str(e)[:120]}); keeping BM25 order", file=sys.stderr)
            rerank._warned = True
        return pool
    return pool.assign(rerank_score=[float(s) for s in scores]).sort_values("rerank_score", ascending=False, kind="stable")
