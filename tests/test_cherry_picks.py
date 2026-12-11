"""Checks for the pieces taken from feat_score_improvement: GTFS optional stop fields, Python 3.10-safe f-strings, source-dir config."""
import ast, glob, io, sys, tokenize, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def nested_same_quote(src: str) -> list[int]:
    """Lines where a string reuses the quote of an enclosing f-string's replacement field (SyntaxError before Python 3.12)."""
    hits, stack = [], []
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type == tokenize.FSTRING_START:
            if t.string[-1] in stack:
                hits.append(t.start[0])
            stack.append(t.string[-1])
        elif t.type == tokenize.FSTRING_END:
            stack.pop()
        elif t.type == tokenize.STRING and stack and t.string.lstrip("rbfuRBFU")[0] in stack:
            hits.append(t.start[0])
    return sorted(set(hits))


class CherryPicks(unittest.TestCase):
    def test_no_nested_same_quote_fstrings(self):
        if not hasattr(tokenize, "FSTRING_START"):
            self.skipTest("needs Python 3.12 tokenizer")
        bad = {}
        for f in glob.glob(str(ROOT / "src" / "**" / "*.py"), recursive=True) + glob.glob(str(ROOT / "scripts" / "*.py")):
            hits = nested_same_quote(Path(f).read_text())
            if hits:
                bad[Path(f).name] = hits
        self.assertEqual(bad, {})

    def test_all_sources_parse(self):
        for f in glob.glob(str(ROOT / "src" / "**" / "*.py"), recursive=True):
            ast.parse(Path(f).read_text(), filename=f)

    def test_stop_fields_added_when_missing(self):
        import pandas as pd
        from qaloop import gtfsphase
        out = gtfsphase._stop_fields(pd.DataFrame({"stop_id": ["a", "b"]}))
        for c in ("location_type", "parent_station", "platform_code", "level_id"):
            self.assertIn(c, out.columns)
            self.assertTrue((out[c] == "").all())

    def test_stop_fields_fill_nan_and_keep_values(self):
        import pandas as pd
        from qaloop import gtfsphase
        src = pd.DataFrame({"stop_id": ["a", "b"], "location_type": ["1", None]})
        out = gtfsphase._stop_fields(src)
        self.assertEqual(list(out.location_type), ["1", ""])
        self.assertTrue(pd.isna(src.location_type[1]))      # input not modified

    def test_config_default_and_override(self):
        import importlib, os
        from citytools import config
        self.assertIsInstance(config.SOURCE_DATA_DIR, Path)
        os.environ["CITYTOOLS_SOURCE_DATA_DIR"] = "/tmp/x_source_dir"
        try:
            self.assertEqual(importlib.reload(config).SOURCE_DATA_DIR, Path("/tmp/x_source_dir"))
        finally:
            del os.environ["CITYTOOLS_SOURCE_DATA_DIR"]
            importlib.reload(config)


if __name__ == "__main__":
    unittest.main()
