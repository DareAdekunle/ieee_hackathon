"""Full Test run through the pipeline (resumable).  python scripts/run_test_full.py RUN_NAME [--graph]"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ["CITYTOOLS_PROJECT"] = str(ROOT); sys.path.insert(0, str(ROOT / "src"))
if "--graph" in sys.argv: os.environ["QALOOP_GRAPH"] = "1"
import pandas as pd
from qaloop import llm, runner
LLM = llm.OllamaLLM(os.environ.get("QALOOP_MODEL", "qwen3.5:2b")); assert LLM.available()
q = pd.read_parquet(ROOT / "data/catalog/questions.parquet").reset_index(drop=True)
t = q[q.Split == "Test"]
d = runner.run_dir(sys.argv[1]); runner.write_config(d, LLM, "Test, full run")
runner.run(t, LLM, d, progress_every=50)
print("FINISHED", len(t), flush=True)
