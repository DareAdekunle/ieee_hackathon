"""Build (or rebuild) the table-row fact store for every document pack: data/index/docstore_<SRC>.json."""
import os
import sys

sys.path.insert(0, "src")
os.environ.setdefault("CITYTOOLS_PROJECT", ".")
from citytools import docstore, retrieve  # noqa: E402
from qaloop import docphase  # noqa: E402

for pid in retrieve.packs().index:
    if docphase.applies(pid):
        docstore.facts.cache_clear()
        fs = docstore.facts(pid)
        print(pid, len(fs), "row facts")
