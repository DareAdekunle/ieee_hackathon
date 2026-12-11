"""Local configuration for source data used by the notebooks."""
import os
from pathlib import Path


SOURCE_DATA_DIR = Path(os.environ.get(
    "CITYTOOLS_SOURCE_DATA_DIR",
    Path.home() / "active" / "codebase" / "GenAI_for_Good_Challenge" / "data",
)).expanduser()
