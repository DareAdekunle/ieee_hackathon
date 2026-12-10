"""Run the agent on eval_fail and score it.   python scripts/run_fail.py NAME [dev|held|all] [--graph]
Writes eval/runs/NAME/ (answers, scores). Resumable. Evaluation only; nothing here trains a model."""
import os, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ["CITYTOOLS_PROJECT"] = str(ROOT); sys.path.insert(0, str(ROOT / "src"))
if "--graph" in sys.argv: os.environ["QALOOP_GRAPH"] = "1"
from evalkit import build
from qaloop import llm, runner
name, half = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "all")
df = build.load(ROOT / "eval" / "sets", "eval_fail")
if half != "all": df = df[df.half == half]
import re
TPL = next((a.split("=",1)[1] for a in sys.argv if a.startswith("--tpl=")), None)
if TPL: df = df[df.template_id.str.contains(TPL)]
LLM = llm.OllamaLLM(os.environ.get("QALOOP_MODEL", "qwen3.5:2b")); assert LLM.available()
d = runner.run_dir(name); runner.write_config(d, LLM, f"eval_fail {half}")
ans = runner.run(df, LLM, d, progress_every=20)
sc = runner.score(ans, df, d)
bq = sc["_by_question"].merge(df[["ID", "failure_type", "half"]], on="ID")
print("OVERALL", round(sc["overall"], 4), "n", sc["n"], "budget", sc["budget"])
print(bq.groupby(["half", "failure_type"]).score.mean().round(3).unstack(0))
print("BY_TEMPLATE", json.dumps(sc.get("by_template", {}), indent=0))
bq.to_csv(d / "by_question_fail.csv", index=False)
