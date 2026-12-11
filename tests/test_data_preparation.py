import json
import csv
import io
import os
import re
import shutil
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from citytools import passages, pdfocr, preparation, retrieve
from qaloop import sqlphase, tools


class JsonPreparationTests(unittest.TestCase):
    def test_json_nulls_and_literals_survive_parquet_and_sql(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.json"
            path.write_text(json.dumps([
                {"v": None}, {}, {"v": ""}, {"v": "None"}, {"v": "nan"},
            ]), encoding="utf-8")
            frame = preparation.json_records(path)
            parquet = path.with_suffix(".parquet")
            frame.to_parquet(parquet, index=False)
            restored = pd.read_parquet(parquet)
            self.assertEqual(restored["_record"].tolist(), list(range(5)))
            typed = sqlphase._typed(restored)
            with duckdb.connect() as con:
                con.register("records", typed)
                self.assertEqual(con.execute("select count(*) from records where v is null").fetchone()[0], 2)
                self.assertEqual(con.execute("select count(*) from records where v = ''").fetchone()[0], 1)
                self.assertEqual(con.execute("select count(*) from records where v = 'None'").fetchone()[0], 1)
                self.assertEqual(con.execute("select count(*) from records where v = 'nan'").fetchone()[0], 1)

    def test_numeric_inference_never_discards_rare_literal(self):
        frame = pd.DataFrame({"value": ["123"] * 300 + ["None", None]}, dtype="string")
        result = sqlphase._typed(frame)
        self.assertEqual(result.loc[300, "value"], "None")
        self.assertTrue(pd.isna(result.loc[301, "value"]))

    def test_numeric_json_column_preserves_empty_string(self):
        frame = pd.DataFrame({"value": pd.array(["123", "", None], dtype="string")})
        typed = sqlphase._typed(frame, preserve_empty=True)
        with duckdb.connect() as con:
            con.register("records", typed)
            self.assertEqual(con.execute("select count(*) from records where value is null").fetchone()[0], 1)
            self.assertEqual(con.execute("select count(*) from records where value = ''").fetchone()[0], 1)

    def test_generic_tools_distinguish_nulls_and_cite_json_records(self):
        frame = pd.DataFrame({"_record": range(4), "value": pd.array([None, "<NA>", "", "None"], dtype="string")})
        with patch.object(tools, "_frame", return_value=("SRC_A", frame)), \
             patch.object(tools, "src_file", return_value="records.json"):
            self.assertEqual(tools.count(None, "SRC_A", "value", distinct=True).value, 3)
            self.assertEqual(tools.count(None, "SRC_A", "value", value="<NA>").value, 1)
            result = tools.find_rows(None, "SRC_A", "value", "<NA>")
            self.assertEqual(result.value, 1)
            self.assertIn("record 1", result.evidence[0].locator)

    def test_json_pointers_identify_original_objects(self):
        source = {"a/b": {"~key": "value", "nested": [{"id": 7}, "other"]}, "name": "root"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "compact.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            units = passages.units_json(path)
        locators = [loc for loc, _ in units]
        self.assertIn("JSON pointer /a~1b", locators)
        self.assertIn("JSON pointer /a~1b/nested/0", locators)
        for locator, text in units:
            pointer = "" if '""' in locator else locator.removeprefix("JSON pointer ")
            value = source
            for component in pointer.split("/")[1:]:
                key = component.replace("~1", "/").replace("~0", "~")
                value = value[int(key)] if isinstance(value, list) else value[key]
            extracted = json.loads(text)
            if isinstance(extracted, dict):
                self.assertTrue(all(value[k] == v for k, v in extracted.items()))
            else:
                self.assertEqual(value, extracted)


class PreparationCacheTests(unittest.TestCase):
    def test_notebook_parses_and_invalidates_synthetic_sources(self):
        repository = Path(__file__).resolve().parents[1]
        notebook = json.loads((repository / "notebooks/01_data_pipeline.ipynb").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed, catalog = root / "data/processed", root / "data/catalog"
            processed.mkdir(parents=True)
            catalog.mkdir(parents=True)
            (root / "notebooks").mkdir()
            (root / "notebooks/01_data_pipeline.ipynb").write_text(json.dumps(notebook))
            helpers = root / "src/citytools"
            helpers.mkdir(parents=True)
            for name in ("preparation.py", "passages.py", "pdfocr.py"):
                shutil.copyfile(repository / "src/citytools" / name, helpers / name)
            raw = root / "data/raw"
            raw.mkdir()
            records = raw / "records.json"
            metadata = raw / "metadata.json"
            records.write_text('[{"value": null}, {"value": "None"}]')
            metadata.write_text('{"place": {"name": "City"}}')
            sources = pd.DataFrame([
                {"Source_ID": "SRC_A", "Original_File": records.name, "family": "json_records",
                 "role": "data", "path": str(records), "File": records.name, "ext": "json", "MB": 0.01},
                {"Source_ID": "SRC_B", "Original_File": metadata.name, "family": "metadata",
                 "role": "metadata", "path": str(metadata), "File": metadata.name, "ext": "json", "MB": 0.01},
            ])
            namespace = {
                "Path": Path, "PROCESSED": processed, "CATALOG": catalog, "PROJECT": root,
                "passages": passages, "preparation": preparation, "sources": sources, "pd": pd,
                "re": re, "json": json, "csv": csv, "io": io, "time": time,
                "datetime": datetime, "timezone": timezone, "FORCE": False, "display": lambda _: None,
                "CHUNK_CHARS": 1500, "CHUNK_OVERLAP": 150,
            }
            for index in (16, 17):
                exec(compile("".join(notebook["cells"][index]["source"]), f"cell {index}", "exec"), namespace)
            for name in ("parse_spreadsheet", "parse_vector", "parse_cityjson", "parse_archive"):
                namespace[name] = lambda _: None
            loop = compile("".join(notebook["cells"][23]["source"]), "cell 23", "exec")
            with patch("builtins.print"):
                exec(loop, namespace)
                self.assertEqual(namespace["processing_log"]["status"].tolist(), ["ok", "ok"])
                self.assertTrue(pd.isna(pd.read_parquet(processed / "tables/SRC_A.parquet").loc[0, "value"]))
                self.assertIn("JSON pointer /place", (processed / "text/SRC_B.jsonl").read_text())
                exec(loop, namespace)
                self.assertEqual(namespace["processing_log"]["status"].tolist(), ["cached", "cached"])
                records.write_text('[{"value": "updated"}]')
                exec(loop, namespace)
                self.assertEqual(namespace["processing_log"]["status"].tolist(), ["ok", "cached"])
                self.assertEqual(pd.read_parquet(processed / "tables/SRC_A.parquet").loc[0, "value"], "updated")
                sources.to_parquet(catalog / "sources.parquet", index=False)
                pd.DataFrame({"Source_ID": sources.Source_ID}).to_parquet(
                    catalog / "source_profile.parquet", index=False)
                with patch.dict(os.environ, {"CITYTOOLS_PROJECT": str(root)}):
                    fingerprint = retrieve._index_fingerprint()
                    self.assertTrue(fingerprint)
                    with patch.dict(os.environ, {"CITYTOOLS_PROJECT": os.path.relpath(root, Path.cwd())}):
                        self.assertEqual(retrieve._index_fingerprint(), fingerprint)
                    records.write_text('[{"value": "changed again"}]')
                    with self.assertRaisesRegex(RuntimeError, "SRC_A.*stale"):
                        retrieve._index_fingerprint()

    def test_fingerprints_and_cache_check_source_parser_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            notebook, helper, source, output, manifest = (root / n for n in
                ("notebook.json", "helper.py", "source", "out", "manifest.json"))
            notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["x=1"],
                                                       "outputs": ["old"]}]}))
            helper.write_text("a")
            source.write_text("input")
            output.write_text("result")
            fp = preparation.parser_fingerprint(notebook, [helper])
            preparation.save_cache(manifest, source, fp, [output])
            self.assertTrue(preparation.cache_valid(manifest, source, fp, current_outputs=[output]))
            relative_output = Path(os.path.relpath(output, Path.cwd()))
            self.assertTrue(preparation.cache_valid(manifest, source, fp,
                                                    required_outputs=[relative_output],
                                                    current_outputs=[relative_output]))
            notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["x=1"],
                                                       "outputs": ["new"]}]}))
            self.assertEqual(fp, preparation.parser_fingerprint(notebook, [helper]))
            helper.write_text("b")
            self.assertNotEqual(fp, preparation.parser_fingerprint(notebook, [helper]))
            self.assertFalse(preparation.cache_valid(manifest, source, "different"))
            self.assertFalse(preparation.cache_valid(manifest, source, fp, current_outputs=[]))
            output.write_text("changed")
            self.assertFalse(preparation.cache_valid(manifest, source, fp))
            output.write_text("result")
            source.write_text("changed")
            self.assertFalse(preparation.cache_valid(manifest, source, fp))

    def test_staged_failure_preserves_outputs_and_success_removes_obsolete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = {n: root / n for n in ("text", "tables", "cells", "vector", "archives")}
            for path in dirs.values():
                path.mkdir()
            old = dirs["vector"] / "SRC_A__old.parquet"
            other = dirs["vector"] / "SRC_B__old.parquet"
            old.write_text("old")
            other.write_text("other")
            source = root / "source"
            source.write_text("first")

            def failing(stage):
                (stage["vector"] / "SRC_A__new.parquet").write_text("new")
                raise ValueError("failed")

            with self.assertRaises(ValueError):
                preparation.staged_parse("SRC_A", "vector", dirs, failing, source=source)
            self.assertEqual(old.read_text(), "old")
            self.assertFalse((dirs["vector"] / "SRC_A__new.parquet").exists())

            def changing(stage):
                (stage["vector"] / "SRC_A__new.parquet").write_text("new")
                source.write_text("changed")

            with self.assertRaisesRegex(RuntimeError, "changed while parsing"):
                preparation.staged_parse("SRC_A", "vector", dirs, changing, source=source)
            self.assertEqual(old.read_text(), "old")

            def successful(stage):
                (stage["vector"] / "SRC_A__new.parquet").write_text("new")
                return {"layers": 1}

            detail, outputs = preparation.staged_parse("SRC_A", "vector", dirs, successful, source=source)
            self.assertEqual(detail["layers"], 1)
            self.assertFalse(old.exists())
            self.assertEqual(outputs[0].read_text(), "new")
            self.assertEqual(other.read_text(), "other")
            with self.assertRaises(ValueError):
                preparation.managed_outputs("../escape", "vector", dirs)

    def test_spreadsheet_requires_primary_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = {n: Path(tmp) / n for n in ("text", "tables", "cells", "vector", "archives")}
            for path in dirs.values():
                path.mkdir()
            def only_merged(stage):
                (stage["cells"] / "SRC_A__merged.parquet").write_text("merged")
            with self.assertRaisesRegex(RuntimeError, "primary spreadsheet"):
                preparation.staged_parse("SRC_A", "spreadsheet", dirs, only_merged)


class PdfOcrTests(unittest.TestCase):
    def test_adjacent_boxes_form_lines_without_crossing_columns(self):
        rows = [
            {"box": [100, 11, 150, 31], "text": "trees.", "confidence": 0.97},
            {"box": [0, 10, 95, 30], "text": "Maple planted 37", "confidence": 0.99},
            {"box": [300, 10, 390, 30], "text": "Other column", "confidence": 0.98},
            {"box": [0, 40, 90, 60], "text": "Cedar planted", "confidence": 0.96},
            {"box": [95, 41, 150, 61], "text": "62 trees.", "confidence": 0.95},
        ]
        lines = pdfocr._line_groups(rows)
        self.assertEqual([line["text"] for line in lines],
                         ["Maple planted 37 trees.", "Other column", "Cedar planted 62 trees."])
        self.assertEqual(lines[0]["box"], [0, 10, 150, 31])
        self.assertEqual(lines[0]["confidence"], 0.97)

    @unittest.skipUnless(shutil.which("pdftoppm"), "Poppler is not installed")
    def test_image_pdf_ocr_locator_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.new("RGB", (500, 160), "white")
            ImageDraw.Draw(image).text((25, 30), "CITY DATA", fill="black")
            pdf = root / "image.pdf"
            image.save(pdf, "PDF")
            engine = unittest.mock.Mock(return_value=(
                [([[10, 20], [80, 20], [80, 40], [10, 40]], "CITY DATA", 0.96)], None))
            with patch.object(pdfocr, "_engine", return_value=engine):
                units = pdfocr.pdf_units(pdf, root / "cache")
                self.assertEqual(units[0][1], "CITY DATA")
                self.assertIn("page 1, OCR pixels (10,20)-(80,40)", units[0][0])
                self.assertIn("confidence 0.96", units[0][0])
                self.assertEqual(pdfocr.pdf_units(pdf, root / "cache"), units)
                self.assertEqual(engine.call_count, 1)
                with patch.object(pdfocr, "DPI", pdfocr.DPI + 1):
                    pdfocr.pdf_units(pdf, root / "cache")
                self.assertEqual(engine.call_count, 2)
                for entry in (root / "cache").glob("*.json"):
                    entry.write_text("{bad")
                pdfocr.pdf_units(pdf, root / "cache")
                self.assertEqual(engine.call_count, 3)

    def test_missing_renderer_is_explicit(self):
        with patch.object(pdfocr.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "pdftoppm"):
                pdfocr._page_ocr("unused.pdf", 1, None)

    def test_native_text_does_not_invoke_ocr(self):
        page = SimpleNamespace(extract_text=lambda: "native text " * 10, images=[object()])
        with patch("pypdf.PdfReader", return_value=SimpleNamespace(pages=[page])), \
             patch.object(pdfocr, "_page_ocr") as ocr:
            units = pdfocr.pdf_units("unused.pdf")
        self.assertEqual(units, [("page 1", "native text " * 10)])
        ocr.assert_not_called()


class RetrievalCacheTests(unittest.TestCase):
    def tearDown(self):
        retrieve.units.cache_clear()
        retrieve.unit_embeddings.cache_clear()

    def test_index_reuses_and_invalidates_fingerprint_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = pd.DataFrame([{"kind": "text", "text": "first"}])
            builder = unittest.mock.Mock(return_value=frame)
            with patch.object(retrieve, "index_dir", return_value=Path(tmp)), \
                 patch.object(retrieve, "_index_fingerprint", return_value="one") as fingerprint, \
                 patch.object(retrieve, "build_units", builder):
                retrieve.build_index()
                retrieve.build_index()
                self.assertEqual(builder.call_count, 1)
                fingerprint.return_value = "two"
                retrieve.build_index()
                self.assertEqual(builder.call_count, 2)
                (Path(tmp) / "units.parquet").write_bytes(b"corrupt")
                retrieve.build_index()
                self.assertEqual(builder.call_count, 3)

    def test_embedding_cache_key_tracks_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            current = pd.DataFrame([{"title": "title", "text": "first"}])
            encoder = unittest.mock.Mock(return_value=np.array([[1.0, 0.0]], dtype=np.float32))
            with patch.object(retrieve, "index_dir", return_value=Path(tmp)), \
                 patch.object(retrieve, "embed_model_name", return_value="synthetic"), \
                 patch.object(retrieve, "units", return_value=current), \
                 patch.object(retrieve, "_encode", encoder):
                retrieve.unit_embeddings()
                retrieve.unit_embeddings.cache_clear()
                retrieve.unit_embeddings()
                self.assertEqual(encoder.call_count, 1)
                current.loc[0, "text"] = "changed"
                retrieve.unit_embeddings.cache_clear()
                retrieve.unit_embeddings()
                self.assertEqual(encoder.call_count, 2)


if __name__ == "__main__":
    unittest.main()
