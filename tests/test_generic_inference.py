import json
import os
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import duckdb
import pandas as pd

from citytools import geometry3d, records
from qaloop import agent, docphase, sqlphase, tools
from qaloop.llm import Budget, ScriptedLLM


class GenericInferenceTests(unittest.TestCase):
    def test_generic_tool_path_uses_current_result_and_evidence(self):
        source = pd.DataFrame([{"Source_ID": "SYNTH", "role": "data"}]).set_index("Source_ID", drop=False)
        question = SimpleNamespace(ID="sample", Question="How many items are in the source?",
                                   Context="", pack_id="synthetic", Source_IDs=["SYNTH"])
        context = {"text": "A synthetic source.", "guides": "", "hits": pd.DataFrame()}
        for value in (17, 29):
            with self.subTest(value=value), ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, {"QALOOP_DOCFACTS": "1", "QALOOP_VICPHASE": "1"}))
                state = SimpleNamespace(pack_id="synthetic", results=[], source_ids=["SYNTH"],
                                        families=lambda: {"table"})
                replacements = {
                    "retrieve.context": context,
                    "T.QState": state,
                    "T.menu": [agent.T.REGISTRY["count"]],
                    "_direct_dates": None,
                    "_direct_marker": None,
                    "_code_sheets": ("", []),
                    "records.block": ("", []),
                    "_lock_target": None,
                    "_auto_lookup": ("", {}, False),
                    "_direct_reference_reconcile": None,
                    "_direct_zone_types": None,
                    "_direct_tpo": None,
                    "_file_hints": "",
                    "sources": source,
                    "sqlphase.ground": ("", []),
                    "sqlphase.run": ("", [], False),
                    "T._frame": ("SYNTH", pd.DataFrame({"item": range(value)})),
                    "T.src_file": "sample.csv",
                }
                for name, result in replacements.items():
                    stack.enter_context(patch("qaloop.agent." + name, return_value=result))
                model = ScriptedLLM([
                    json.dumps({"action": "count", "args": {"source_id": "SYNTH"}}),
                    json.dumps({"action": "final", "answer": f"There are {value} items."}),
                ])
                result = agent.answer_question(question, model)
                self.assertIn(str(value), result["answer"])
                self.assertTrue(any("SYNTH | sample.csv, all rows" in line for line in result["evidence"]))
                self.assertEqual(result["calls"], 2)
                self.assertTrue(result["within_limits"])

    def test_unmatched_identifier_is_not_asserted_absent(self):
        hit = {"id": "A123", "source_id": "SYNTH", "column": "id",
               "locator": "sample.csv, line 2", "fields": {"id": "A123"}, "n_matches": 1}
        with patch.object(records, "find", return_value=[hit]):
            text, evidence = records.block("synthetic", "Compare A123 with B456")
        self.assertIn("A123", text)
        self.assertNotIn("B456", text)
        self.assertEqual(len(evidence), 1)

    def test_generic_sql_queries_synthetic_data_and_cites_source(self):
        question = SimpleNamespace(Question="How many items are in the table?", Context="")
        for value in (3, 5):
            with self.subTest(value=value), duckdb.connect() as con:
                con.register("tbl_SYNTH", pd.DataFrame({"item": range(value)}))
                model = ScriptedLLM([json.dumps({"sql": "SELECT COUNT(*) AS n FROM tbl_SYNTH"}),
                                     json.dumps({"sql": ""})])
                budget, state, used = Budget(), SimpleNamespace(results=[]), []
                with patch.object(sqlphase, "cards", return_value=("item: integer", {"tbl_SYNTH": "SYNTH"})), \
                        patch.object(sqlphase, "pcon", return_value=con), \
                        patch.object(sqlphase, "src_file", return_value="sample.csv"):
                    block, trace, ok = sqlphase.run(question, state, model, budget, used)
                self.assertTrue(ok)
                self.assertEqual(int(used[0].value), value)
                self.assertIn(str(value), block)
                self.assertTrue(any("sample.csv, query result" in e.line() for e in used[0].evidence))
                self.assertTrue(budget.summary()["within_limits"])

    def test_null_count_rejects_mixed_values_and_uses_validated_count(self):
        question = SimpleNamespace(Question="How many Elm district records have status as a JSON null? Exclude empty strings.",
                                   Context="")
        with duckdb.connect() as con:
            con.register("tbl_SYNTH", pd.DataFrame({
                "_record": range(5), "district": ["Elm", "Elm", "Elm", "Oak", "Oak"],
                "status": [None, None, "", None, "None"],
            }))
            model = ScriptedLLM([
                json.dumps({"sql": "SELECT COUNT(*) FROM tbl_SYNTH WHERE district = 'Elm' AND (status IS NULL OR district = 'Oak')"}),
                json.dumps({"sql": "SELECT COUNT(*) AS n FROM tbl_SYNTH WHERE district = 'Elm' AND status IS NULL"}),
            ])
            state, used = SimpleNamespace(results=[]), []
            with patch.object(sqlphase, "cards", return_value=("cards", {"tbl_SYNTH": "SYNTH"})), \
                    patch.object(sqlphase, "pcon", return_value=con), \
                    patch.object(sqlphase, "src_file", return_value="sample.json"):
                block, trace, ok = sqlphase.run(question, state, model, Budget(), used)
            self.assertTrue(ok)
            self.assertIn("OR", trace[0]["error"])
            self.assertEqual(trace[-1], {"action": "verified_missing_count", "value": 2})
            self.assertEqual(used[0].value, 2)
            self.assertIn("status IS NULL", block)
            self.assertIn("district = 'Elm'", used[0].evidence[0].line())

    def test_explicit_null_repair_is_recorded_and_preserves_filters(self):
        question = SimpleNamespace(Question="How many Elm district records have status as a JSON null? Exclude empty strings.",
                                   Context="")
        with duckdb.connect() as con:
            con.register("tbl_SYNTH", pd.DataFrame({
                "_record": range(4), "district": ["Elm", "Elm", "Elm", "Oak"],
                "status": [None, None, "", None],
            }))
            original = "SELECT _record FROM tbl_SYNTH WHERE district = 'Elm' AND (status IS NULL OR status = '')"
            model = ScriptedLLM([json.dumps({"sql": original})])
            state, used = SimpleNamespace(results=[]), []
            with patch.object(sqlphase, "cards", return_value=("cards", {"tbl_SYNTH": "SYNTH"})), \
                    patch.object(sqlphase, "pcon", return_value=con), \
                    patch.object(sqlphase, "src_file", return_value="sample.json"):
                _, trace, ok = sqlphase.run(question, state, model, Budget(), used)
            self.assertTrue(ok)
            self.assertEqual(used[0].value, 2)
            self.assertEqual(trace[0]["model_sql"], original)
            self.assertEqual(trace[0]["sql"],
                             "SELECT COUNT(*) FROM tbl_SYNTH WHERE district = 'Elm' AND status IS NULL")
            self.assertIn(trace[0]["sql"], used[0].evidence[0].line())
            ambiguous = "SELECT COUNT(*) FROM tbl_SYNTH WHERE status IS NULL OR status = '' AND district = 'Elm'"
            self.assertEqual(sqlphase._repair_missing_count(ambiguous, question.Question, "null"), ambiguous)

    def test_missing_count_fails_closed_for_wrong_field_and_missing_filter(self):
        with duckdb.connect() as con:
            con.register("tbl_SYNTH", pd.DataFrame({"district": ["Elm"], "status": [None]}))
            with patch.object(sqlphase, "pcon", return_value=con):
                q = "How many Elm district records have status as a JSON null?"
                for sql in (
                    "SELECT COUNT(*) FROM tbl_SYNTH WHERE status IS NULL",
                    "SELECT COUNT(*) FROM tbl_SYNTH WHERE district = 'Oak' AND status IS NULL",
                    "SELECT COUNT(*) FROM tbl_SYNTH WHERE district = 'Elm' AND district IS NULL",
                ):
                    with self.subTest(sql=sql), self.assertRaises(ValueError):
                        sqlphase._validate_missing_count(sql, q, "", "null", {"tbl_SYNTH": "SYNTH"})
                sqlphase._validate_missing_count(
                    "SELECT COUNT(*) FROM tbl_SYNTH WHERE district = 'Elm' AND status IS NULL",
                    q, "", "null", {"tbl_SYNTH": "SYNTH"})

    def test_missing_count_does_not_override_negative_or_ambiguous_requests(self):
        for question, context in (
            ("How many records have status that is not null?", ""),
            ("How many records have status without a null?", ""),
            ("How many records have status equal to the literal string 'null'?", ""),
            ("How many records have null or empty strings in status?", ""),
            ("How many records have null in status? Include a breakdown by district.", ""),
            ("How many records have a null in status?", "Count empty strings as null."),
            ("How many records have a null in status?", "Use records from 2025."),
        ):
            with self.subTest(question=question, context=context):
                self.assertIsNone(sqlphase._missing_count_mode(question, context))

    def test_count_repair_handles_only_the_requested_excluded_value(self):
        question = "How many records have an empty string in status? Do not count JSON nulls."
        original = "SELECT COUNT(*) FROM tbl_SYNTH WHERE status = '' OR status IS NULL"
        self.assertEqual(sqlphase._repair_missing_count(original, question, "empty"),
                         "SELECT COUNT(*) FROM tbl_SYNTH WHERE status = ''")
        unsafe = "SELECT COUNT(*) FROM tbl_SYNTH WHERE status = '' OR status IS NULL AND district = 'Elm'"
        self.assertEqual(sqlphase._repair_missing_count(unsafe, question, "empty"), unsafe)
        question = "How many Oak district records have status as a JSON null? Exclude the literal text None."
        original = "SELECT COUNT(*) FROM tbl_SYNTH WHERE district = 'Oak' AND status IS NULL AND status != 'None'"
        self.assertEqual(sqlphase._repair_missing_count(original, question, "null"),
                         "SELECT COUNT(*) FROM tbl_SYNTH WHERE district = 'Oak' AND status IS NULL")

    def test_agent_does_not_invent_an_unvalidated_null_count(self):
        source = pd.DataFrame([{"Source_ID": "SYNTH", "role": "data", "family": "json_records"}]).set_index(
            "Source_ID", drop=False)
        question = SimpleNamespace(ID="sample", Question="How many records have a JSON null in status?",
                                   Context="", pack_id="synthetic", Source_IDs=["SYNTH"])
        state = SimpleNamespace(pack_id="synthetic", results=[], source_ids=["SYNTH"],
                                families=lambda: {"json_records"})
        invalid_sql = "SELECT COUNT(*) FROM tbl_SYNTH WHERE status = ''"
        model = ScriptedLLM([json.dumps({"sql": invalid_sql})] * 3)
        with duckdb.connect() as con, ExitStack() as stack:
            con.register("tbl_SYNTH", pd.DataFrame({"status": [None, ""]}))
            replacements = {
                "retrieve.context": {"text": "", "guides": "", "hits": pd.DataFrame()},
                "T.QState": state, "T.menu": [], "_direct_dates": None, "_direct_marker": None,
                "_code_sheets": ("", []), "records.block": ("", []), "_lock_target": None,
                "_auto_lookup": ("", {}, False), "_direct_reference_reconcile": None,
                "_direct_zone_types": None, "_direct_tpo": None, "sqlphase.ground": ("", []),
                "sources": source, "src_file": "sample.json",
                "sqlphase.cards": ("cards", {"tbl_SYNTH": "SYNTH"}), "sqlphase.pcon": con,
            }
            for name, result in replacements.items():
                stack.enter_context(patch("qaloop.agent." + name, return_value=result))
            result = agent.answer_question(question, model)
        self.assertIn("do not establish", result["answer"])
        self.assertFalse(any(item.get("action") == "verified_missing_count" for item in result["trace"]))

    def test_sql_evidence_records_query_actually_executed(self):
        question = SimpleNamespace(Question="How many records are in the table?", Context="")
        with duckdb.connect() as con:
            con.register("tbl_SYNTH", pd.DataFrame({"item": ["yes", "no", "yes"]}))
            model = ScriptedLLM([json.dumps({"sql": "SELECT COUNT(*) FROM tbl_SYNTH WHERE item = 'yes'"}),
                                 json.dumps({"sql": ""})])
            state, used = SimpleNamespace(results=[]), []
            with patch.object(sqlphase, "cards", return_value=("cards", {"tbl_SYNTH": "SYNTH"})), \
                    patch.object(sqlphase, "pcon", return_value=con), \
                    patch.object(sqlphase, "src_file", return_value="sample.csv"):
                _, trace, ok = sqlphase.run(question, state, model, Budget(), used)
            self.assertTrue(ok)
            self.assertEqual(used[0].value, 2)
            self.assertIn("WHERE item = 'yes'", trace[0]["sql"])
            self.assertIn(trace[0]["sql"], used[0].evidence[0].line())

    def test_sql_rewire_records_actual_view(self):
        question = SimpleNamespace(Question="What is the total?", Context="")
        with duckdb.connect() as con:
            con.register("tbl_FIRST", pd.DataFrame({"wrong": [1]}))
            con.register("tbl_SECOND", pd.DataFrame({"amount": [8, 2]}))
            model = ScriptedLLM([json.dumps({"sql": "SELECT SUM(amount) FROM tbl_FIRST"}),
                                 json.dumps({"sql": ""})])
            state, used = SimpleNamespace(results=[]), []
            views = {"tbl_FIRST": "FIRST", "tbl_SECOND": "SECOND"}
            with patch.object(sqlphase, "cards", return_value=("cards", views)), \
                    patch.object(sqlphase, "pcon", return_value=con), \
                    patch.object(sqlphase, "_rewire", return_value="SELECT SUM(amount) FROM tbl_SECOND"), \
                    patch.object(sqlphase, "src_file", side_effect=lambda sid: sid + ".csv"):
                _, trace, ok = sqlphase.run(question, state, model, Budget(), used)
            self.assertTrue(ok)
            self.assertEqual(trace[0]["sql"], "SELECT SUM(amount) FROM tbl_SECOND")
            self.assertEqual(trace[0]["model_sql"], "SELECT SUM(amount) FROM tbl_FIRST")
            self.assertTrue(all(e.source_id == "SECOND" for e in used[0].evidence))

    def test_document_arithmetic_uses_question_values_and_zero_base(self):
        self.assertIn("20 percentage points", docphase.question_calcs("The share changed from 10% to 30%.")[0])
        self.assertIn("30 percentage points", docphase.question_calcs("The share changed from 0% to 30%.")[0])
        self.assertNotIn("relative change", docphase.question_calcs("The share changed from 0% to 30%.")[0])

    def test_roof_screen_requires_and_uses_supplied_assumptions(self):
        faces = pd.DataFrame([{"source_id": "SYNTH", "building_id": "B1", "part_id": "P1",
                               "surface_index": 1, "b3_hellingshoek": 25, "b3_azimut": 100, "area_m2": 10}])
        with patch.object(geometry3d, "bag_surfaces", return_value=faces), \
                patch.object(geometry3d, "src_file", return_value="sample.json"):
            result = geometry3d.bag_roof_screen(["SYNTH"], (20, 30), (80, 120), 0.4, 150)
            self.assertAlmostEqual(result.data["kWp"], 0.6)
            self.assertTrue(result.evidence)
            with self.assertRaises(TypeError):
                geometry3d.bag_roof_screen(["SYNTH"])

    def test_gtfs_feed_selection_never_falls_back_to_another_feed(self):
        first = SimpleNamespace(members={"stops": ("stops.txt", "S1")})
        second = SimpleNamespace(members={"stops": ("stops.txt", "S2")})
        state = SimpleNamespace(pack_id="synthetic", source_ids=["S1", "S2", "S3"])
        with patch("citytools.gtfs.Feed.from_pack", return_value=[first, second]):
            self.assertIs(tools._feed(state, "S2"), second)
            with self.assertRaises(tools.ToolError):
                tools._feed(state, "S3")
            with self.assertRaises(tools.ToolError):
                tools._feed(state)


if __name__ == "__main__":
    unittest.main()
