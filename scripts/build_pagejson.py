"""Build (or rebuild) the page-level JSON of every document pack's PDFs: data/index/pagejson_<SRC>.json."""
import os
import sys

sys.path.insert(0, "src")
os.environ.setdefault("CITYTOOLS_PROJECT", ".")
from citytools import pagejson, retrieve  # noqa: E402
from qaloop import docphase  # noqa: E402

for pid in retrieve.packs().index:
    if docphase.applies(pid):
        pagejson.sentence_table.cache_clear()
        rows = pagejson.sentence_table(pid)
        print(pid, len(rows), "sentences/captions")
