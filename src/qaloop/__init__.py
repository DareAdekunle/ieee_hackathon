"""qaloop — the question-answering loop for the GenAI for Good Challenge.

llm         OllamaLLM (local qwen3.5:2b, thinking off, temperature 0, fixed seed) and ScriptedLLM (tests); Budget
            enforces ≤ 15 model calls and ≤ 12,000 generated tokens per question
tools       registry of JSON-callable tools over citytools, filtered by the pack's file families; $n references
agent       one question: retrieve context → tool steps (JSON-schema output) → final answer + evidence
runner      run a question set to eval/runs/<name>/ (resumable), record model provenance, score eval runs
submission  write the Markdown submission in template order and validate it before upload
"""
from . import agent, llm, runner, submission, tools  # noqa: F401

__version__ = "0.1.0"
