"""Build the catalogue and the parsed data layer (data/catalog, data/processed) without Jupyter.

    python scripts/build_data.py

Runs the code cells of notebooks/01_data_pipeline.ipynb in order, from the repository root. The notebook is idempotent: it
organises the competition download into data/raw/, checks every source against its SHA-256, classifies and profiles the
files and parses them. It never edits data/raw/ beyond giving the downloaded files their canonical names.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                        # the notebook finds the project root from the working directory
sys.path.insert(0, str(ROOT / "src"))

NOTEBOOK = ROOT / "notebooks" / "01_data_pipeline.ipynb"


def main() -> None:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    try:
        from IPython.display import display   # the notebook calls display() to show tables
    except ImportError:
        display = print
    namespace = {"__name__": "__main__", "display": display}
    for number, cell in enumerate((c for c in cells if c["cell_type"] == "code"), start=1):
        exec(compile("".join(cell["source"]), f"{NOTEBOOK.name}[code cell {number}]", "exec"), namespace)


if __name__ == "__main__":
    main()
