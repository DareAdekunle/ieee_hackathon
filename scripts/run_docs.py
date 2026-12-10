"""Run only the document-pack Test questions (PLOS papers, PVGIS, World Bank Kenya). python scripts/run_docs.py RUN_NAME [--graph]
Env switches (QALOOP_DOCPHASE etc.) are read by the agent. Evaluation use only; answers come from the pipeline."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ["CITYTOOLS_PROJECT"] = str(ROOT); sys.path.insert(0, str(ROOT / "src"))
if "--graph" in sys.argv: os.environ["QALOOP_GRAPH"] = "1"
import pandas as pd
from qaloop import llm, runner, docphase
LLM = llm.OllamaLLM(os.environ.get("QALOOP_MODEL", "qwen3.5:2b")); assert LLM.available()
q = pd.read_parquet(ROOT / "data/catalog/questions.parquet").reset_index(drop=True)
t = q[(q.Split == "Test") & q.pack_id.map(docphase.applies)]
d = runner.run_dir(sys.argv[1]); runner.write_config(d, LLM, f"Test document packs ({len(t)} Qs)")
runner.run(t, LLM, d, progress_every=10)
print("FINISHED", len(t), flush=True)
