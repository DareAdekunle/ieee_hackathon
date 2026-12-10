"""Regression check: Train (9 Qs) and eval_core pilot (1 Q per template) with the current code.  python scripts/run_regress.py TAG [--graph]"""
import os, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ["CITYTOOLS_PROJECT"] = str(ROOT); sys.path.insert(0, str(ROOT / "src"))
if "--graph" in sys.argv: os.environ["QALOOP_GRAPH"] = "1"
import pandas as pd
from evalkit import build, train_elements
from qaloop import llm, runner
tag = sys.argv[1]
LLM = llm.OllamaLLM(os.environ.get("QALOOP_MODEL", "qwen3.5:2b")); assert LLM.available()
q = pd.read_parquet(ROOT / "data/catalog/questions.parquet").reset_index(drop=True)
tr = q[q.Split == "Train"].copy(); tr["elements"] = tr.ID.map(lambda i: [e.to_dict() for e in train_elements.TRAIN_ELEMENTS[i]])
d = runner.run_dir(f"regress_train_{tag}"); runner.write_config(d, LLM, "train 9")
a = runner.run(tr, LLM, d, progress_every=0); s = runner.score(a, tr, d); print("TRAIN", round(s["overall"], 4), flush=True)
core = build.load(ROOT / "eval" / "sets", "eval_core"); pil = core.groupby("template_id").head(1)
d = runner.run_dir(f"regress_pilot_{tag}"); runner.write_config(d, LLM, "eval_core pilot")
a = runner.run(pil, LLM, d, progress_every=0); s = runner.score(a, pil, d)
print("PILOT", round(s["overall"], 4), s["by_domain"], flush=True)
print(json.dumps(s.get("by_template", {})))
