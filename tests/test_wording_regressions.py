import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from citytools import cells
from evalkit import build, scorer
from qaloop import agent


class WordingRegressionTests(unittest.TestCase):
    def test_tree_distance_rewordings_cite_both_features_and_crs(self):
        rows = build.load(Path("eval/sets"), "eval_train_broad_20261213")
        for _, row in rows[rows.template_id == "tpo.tree_distance"].iterrows():
            result = agent.answer_question(row, None)
            self.assertEqual(result["calls"], 0, row.Question)
            self.assertIn("EPSG:27700", result["answer"])
            self.assertEqual(scorer.score_answer(row.elements, result["answer"], result["evidence"])["score"], 1.0)

    def test_bus_percentage_rewordings_select_total_service_rows(self):
        rows = build.load(Path("eval/sets"), "eval_train_broad_20261213")
        for _, row in rows[rows.template_id == "bus.pct_change"].iterrows():
            result = agent.answer_question(row, None)
            self.assertEqual(result["calls"], 0, row.Question)
            self.assertEqual(scorer.correctness(row.elements[0], result["answer"]), 1.0)
            self.assertEqual(scorer.correctness(row.elements[1], result["answer"]), 1.0)
            if "Total service type" in " ".join(result["evidence"]):
                sid = row.Source_IDs[0]
                frame = cells._cells(sid)
                for evidence in result["evidence"]:
                    import re
                    sheet, address = re.search(r"sheet (\S+), cell ([A-Z]+\d+)", evidence).groups()
                    match = frame[(frame.sheet == sheet) & (frame.cell == address)].iloc[0]
                    service = frame[(frame.sheet == sheet) & (frame.row == match.row) & (frame.col == 2)]
                    self.assertEqual(service.iloc[0].display, "Total")

    def test_bus_percentage_refuses_ambiguous_or_non_numeric_cells(self):
        def table(total_rows=True, marker=False, duplicate=False, starting_value="100"):
            records = [
                (1, 1, "A1", "Vehicle miles (millions)"),
                (2, 1, "A2", "Year ending March"),
                (2, 2, "B2", "Service type"),
                (2, 3, "C2", "London"),
                (3, 1, "A3", "2005"), (3, 2, "B3", "Total" if total_rows else "Commercial"),
                (3, 3, "C3", "[z]" if marker else starting_value),
                (4, 1, "A4", "2010"), (4, 2, "B4", "Total"), (4, 3, "C4", "120"),
            ]
            if duplicate:
                records += [(5, 1, "A5", "2005"), (5, 2, "B5", "Total"), (5, 3, "C5", "105")]
            return pd.DataFrame([{"sheet": "BUS", "row": r, "col": c, "cell": ref, "display": value}
                                 for r, c, ref, value in records])
        question = SimpleNamespace(Question=(
            "In bus.ods, sheet BUS, compare vehicle miles for London in the years ending March 2005 and 2010. "
            "Give the percentage change and say whether it rose or fell."
        ))
        state = SimpleNamespace(value_mode="display")
        with patch.object(agent, "src_file", return_value="bus.ods"):
            for frame in (table(total_rows=False), table(marker=True), table(duplicate=True),
                          table(starting_value="0"), table(starting_value="-100")):
                with patch.object(cells, "_cells", return_value=frame):
                    self.assertIsNone(agent._direct_bus_pct_change(question, state, "SRC", "BUS"))
            explicit = SimpleNamespace(Question=question.Question.replace("vehicle miles", "commercial vehicle miles"))
            with patch.object(cells, "_cells", return_value=table()):
                self.assertIsNone(agent._direct_bus_pct_change(explicit, state, "SRC", "BUS"))

    def test_scorer_handles_distance_name_and_contradictory_units(self):
        distance = {"name": "distance_m", "kind": "number", "value": 48.88, "unit": "m", "tol": 0.005}
        answer = ("The planar distance between 2269/T1 and 2271/T3 in British National Grid "
                  "(EPSG:4326) is 48.88 metres.")
        self.assertEqual(scorer.correctness(distance, answer), 1.0)
        crs = {"name": "crs", "kind": "crs_consistency", "value": "27700"}
        self.assertEqual(scorer.correctness(crs, answer), 0.0)
        self.assertEqual(scorer.correctness(crs, "48.88 metres in British National Grid."), 1.0)
        unit = {"name": "source_unit", "kind": "source_unit_consistency", "value": {"values": [209, 256], "unit": "pence"}}
        self.assertEqual(scorer.correctness(unit, "The figure rose by 22.49%."), 1.0)
        self.assertEqual(scorer.correctness(unit, "From 209 pence to 256 pence: +22.49%."), 1.0)
        self.assertEqual(scorer.correctness(unit, "From £209 million to £256 million: +22.49%."), 0.0)
        self.assertEqual(scorer.correctness(unit, "From 209 to 256 million: +22.49%."), 0.0)
        millions = {"kind": "source_unit_consistency", "value": {"values": [1200, 1300], "unit": "millions"}}
        self.assertEqual(scorer.correctness(millions, "From 1,200 million to 1,300 million."), 1.0)
        self.assertEqual(scorer.correctness(millions, "From 1,200 billion to 1,300 billion."), 0.0)
        billions = {"kind": "source_unit_consistency", "value": {"values": [20, 40], "unit": "billions"}}
        self.assertEqual(scorer.correctness(billions, "From 20 billion to 40 billion."), 1.0)
        self.assertEqual(scorer.correctness(billions, "From 20 million to 40 million."), 0.0)
        self.assertEqual(scorer.correctness(billions, "An increase of 20%."), 1.0)
        self.assertEqual(scorer.score_answer([distance, crs], "The distance is unavailable.", [])["score"], 0.0)
        percentage = {"name": "pct_change", "kind": "number", "value": 22.49, "unit": "%", "tol": 0.005}
        self.assertEqual(scorer.score_answer([percentage, unit], "No percentage is available.", [])["score"], 0.0)


if __name__ == "__main__":
    unittest.main()
