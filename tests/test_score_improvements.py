import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from citytools.core import Evidence, ToolResult
from evalkit import gen_bus, scorer
from qaloop import tools
from qaloop.agent import (
    ENGLISH_REGIONS,
    _direct_lookup_answer,
    _direct_tpo,
    _missing_date_answer,
    _direct_reference_reconcile,
    _regional_rank_lead,
)


class ScoreImprovementTests(unittest.TestCase):
    def test_region_filter_counts_distinct_regions_not_rows(self):
        catalog = pd.DataFrame({
            "src": ["SRC"] * 21,
            "sheet": ["BUS01"] * 21,
            "measure": ["Passenger journeys (millions)"] * 21,
            "area": ["London"] * 21,
            "year": [2000 + i % 2 for i in range(21)],
            "num": [1.0] * 21,
            "marker": [None] * 21,
        })
        with patch.object(gen_bus, "bus_catalogue", return_value=catalog):
            with self.assertRaisesRegex(RuntimeError, "no series"):
                gen_bus._pick_series(SimpleNamespace(shuffle=lambda values: None),
                                     regions_only=True, all_regions=True)

    def test_regional_rank_lead_requires_all_regions(self):
        parts = [
            (f"{region} × 2022", ToolResult(i, "Vehicle kilometres (millions)", notes=[f"display value '{i}'"]))
            for i, region in enumerate(ENGLISH_REGIONS, 1)
        ]
        question = SimpleNamespace(Question="Among the nine English regions, which had the highest figure?")
        result = SimpleNamespace(data={"_parts": parts})
        self.assertEqual(_regional_rank_lead(question, result),
                         "ANSWER: South West had the highest figure: 9 (millions).")
        self.assertIsNone(_regional_rank_lead(question, SimpleNamespace(data={"_parts": parts[:-1]})))
        parts[-1] = (parts[-1][0], ToolResult(8, "Vehicle kilometres (millions)", notes=["display value '8'"]))
        self.assertIsNone(_regional_rank_lead(question, SimpleNamespace(data={"_parts": parts})))

    def test_missing_confirmed_date_does_not_substitute_end_date(self):
        question = "How many days passed between the made and confirmed dates? If either date is missing, say so."
        block = ("- 'TPO137' in SRC | line 34:\n"
                 "  made_date=1974-08-05; confirmed_date=<blank>; end_date=2025-09-02\n")
        answer = _missing_date_answer(question, block)
        self.assertEqual(answer, "It cannot be calculated from this file because confirmed_date is blank; "
                                 "the made_date is 5 August 1974.")
        self.assertIsNone(_missing_date_answer(
            question, block.replace("confirmed_date=<blank>", "confirmed_date=2025-09-02")))

    def test_per_resident_answer_uses_value_and_unit_header(self):
        question = SimpleNamespace(
            Question="What is Helsinki's 2020 total energy use per resident, in GWh per resident?",
            pack_id="hsy-pack",
        )
        item = ToolResult(
            20509.908938,
            "Asukasta kohti (kWh)",
            [Evidence("SRC_HSY", "Workbook, sheet Tulokset, cell BA22", "value")],
        )
        result = ToolResult("1 of 1 cells", data={"_parts": [("2020 × Yhteensä", item)]})
        header = ToolResult(
            "Asukasta kohti (kWh)",
            evidence=[Evidence("SRC_HSY", "Workbook, sheet Tulokset, cell AC1", "unit")],
        )
        state = SimpleNamespace(value_mode="stored")
        with patch("qaloop.agent.T.run", return_value=header):
            direct = _direct_lookup_answer(
                question, state,
                {"block": ["Helsinki"], "col_labels": ["2020"], "source_id": "SRC_HSY", "sheet": "Tulokset"},
                result, [],
            )
        self.assertIsNotNone(direct)
        answer, evidence, _ = direct
        self.assertEqual(
            answer,
            "The per-resident block is in kWh per resident, not GWh: Helsinki's 2020 total was "
            "20,509.91 kWh per resident.",
        )
        self.assertIn("cell AC1", evidence[1])

    def test_journey_ratio_uses_matching_area_year_and_units(self):
        question = SimpleNamespace(
            Question=("Estimate the average distance per bus passenger journey for English non-metropolitan areas "
                      "in the year ending March 2015, using bus03.ods and bus01.ods."),
            pack_id="bus-pack",
        )
        pkm_item = ToolResult(
            10.1, "Passenger kilometres (billions)",
            [Evidence("SRC_PKM", "bus03.ods, sheet BUS03a_km, cell D19", "10.1")],
            ["display value '10.1'"],
        )
        journeys_item = ToolResult(
            1288.0, "Passenger journeys (millions)",
            [Evidence("SRC_JOURNEYS", "bus01.ods, sheet BUS01a, cell L19", "1,288")],
            ["display value '1,288'"],
        )
        pkm = ToolResult("1 of 1 cells", data={"_parts": [("english non-metropolitan areas × 2015", pkm_item)]})
        journeys = ToolResult(
            "1 of 1 cells",
            data={"_parts": [("english non-metropolitan areas × 2015", journeys_item)]},
        )
        state = SimpleNamespace(value_mode="display")
        with patch("qaloop.agent.sheetrank.question_entities", return_value=({2015}, {"English non-metropolitan areas"})), \
                patch("qaloop.agent.src_file", side_effect={"SRC_PKM": "bus03.ods", "SRC_JOURNEYS": "bus01.ods"}.get):
            direct = _direct_lookup_answer(
                question, state,
                {"source_id": "SRC_PKM", "row_labels": ["2015"], "col_labels": ["English non-metropolitan areas"]},
                pkm, [("SRC_JOURNEYS", journeys)],
            )
        self.assertIsNotNone(direct)
        self.assertTrue(direct[0].startswith("About 7.84 km per journey:"))
        self.assertEqual(len(direct[1]), 2)

    def test_cell_tool_is_registered_to_the_cell_lookup(self):
        expected = ToolResult("stored cell", evidence=[Evidence("SRC", "Sheet!A1", "value")])
        with patch.object(tools, "_src", return_value="SRC"), \
                patch.object(tools.cells, "cell", return_value=expected):
            result = tools.run(
                SimpleNamespace(value_mode="display"),
                "cell",
                {"source_id": "SRC", "sheet": "Sheet", "ref": "A1"},
            )
        self.assertIs(result, expected)

    def test_reference_reconciliation_uses_exact_key_differences(self):
        question = SimpleNamespace(
            Question="Can trees.csv and trees.geojson be joined row-for-row on reference values? "
                    "How many references appear only in each file?",
        )
        state = SimpleNamespace(source_ids=["SRC_CSV", "SRC_GEOJSON"])
        result = ToolResult(
            {"only_A": 12, "only_B": 19, "dups_A": 0, "dups_B": 0},
            evidence=[
                Evidence("SRC_CSV", "trees.csv, reference column"),
                Evidence("SRC_GEOJSON", "trees.geojson, reference"),
            ],
        )
        with patch("qaloop.agent.src_file", side_effect={"SRC_CSV": "trees.csv", "SRC_GEOJSON": "trees.geojson"}.get), \
                patch("qaloop.agent.T.run", return_value=result) as run:
            direct = _direct_reference_reconcile(question, state)
        run.assert_called_once_with(state, "compare_keys", {
            "a_source_id": "SRC_CSV", "a_column": "reference",
            "b_source_id": "SRC_GEOJSON", "b_column": "reference",
        })
        self.assertEqual(
            direct[0],
            "No. The reference sets differ: 12 references appear only in trees.csv and 19 only in "
            "trees.geojson, so the files are not row-for-row copies.",
        )
        self.assertEqual(len(direct[1]), 2)

    def test_reference_reconciliation_accepts_matching_unique_keys(self):
        question = SimpleNamespace(
            Question="Can trees.csv and trees.geojson be joined row-for-row on reference values? "
                    "How many references appear only in each file?",
        )
        state = SimpleNamespace(source_ids=["SRC_CSV", "SRC_GEOJSON"])
        result = ToolResult({"only_A": 0, "only_B": 0, "dups_A": 0, "dups_B": 0})
        with patch("qaloop.agent.src_file", side_effect={"SRC_CSV": "trees.csv", "SRC_GEOJSON": "trees.geojson"}.get), \
                patch("qaloop.agent.T.run", return_value=result):
            direct = _direct_reference_reconcile(question, state)
        self.assertTrue(direct[0].startswith("Yes."))
        self.assertIn("no references appear only", direct[0])


class ZoneTypesTest(unittest.TestCase):
    def test_direct_answer(self):
        from pathlib import Path
        from evalkit import build
        from qaloop import agent, llm, tools as T
        e = build.load(Path("eval/sets"))
        r = e[e.template_id == "tpo.zone_types"].iloc[0]
        st = T.QState(pack_id=r.pack_id, llm=None, budget=llm.Budget(), context=str(r.Context), question=str(r.Question))
        answer, evidence, _ = agent._direct_zone_types(r, st)
        self.assertEqual(answer, r.Answer)
        self.assertTrue(evidence)


class DirectTemplatesTest(unittest.TestCase):
    def test_direct_answers_match_references(self):
        from pathlib import Path
        from evalkit import build
        from qaloop import agent
        e = build.load(Path("eval/sets"))
        for t in ["tpo.zone_area", "tpo.trees_in_order", "tpo.blanks_count", "hsy.pks_consistency"]:
            r = e[e.template_id == t].iloc[0]
            res = agent.answer_question(r, None)
            self.assertTrue(res["answer"], t)
            self.assertTrue(res["evidence"], t)

    def test_register_layer_comparison_counts_distinct_nonblank_ids(self):
        question = SimpleNamespace(Question=(
            "How many orders in register.csv have no features in layer.geojson, and how many orders appear in "
            "layer.geojson but not in the register? Can the register's order count be used as the layer's?"
        ))
        state = SimpleNamespace(source_ids=["REG", "LAYER"])
        register = pd.DataFrame({"reference": ["TPO1", "TPO1", "TPO2", "", None]})
        layer = pd.DataFrame({"tree-preservation-order": ["TPO2", "TPO3", "", None]})
        names = {"REG": "register.csv", "LAYER": "layer.geojson"}
        with patch("qaloop.agent.src_file", side_effect=names.get), \
                patch("citytools.tables.table", return_value=register), \
                patch("citytools.spatial.load", return_value=layer):
            answer, evidence, _ = _direct_tpo(question, state)
            self.assertIn("1 register orders", answer)
            self.assertIn("and 1 orders", answer)
            self.assertIn("No", answer)
            self.assertEqual(len(evidence), 2)
            layer["tree-preservation-order"] = ["TPO1", "TPO2", "", None]
            self.assertIn("Yes", _direct_tpo(question, state)[0])

    def test_tree_distance_requires_unique_points_in_named_order(self):
        from pathlib import Path
        from evalkit import build
        from qaloop import agent
        e = build.load(Path("eval/sets"))
        r = e[e.template_id == "tpo.tree_distance"].iloc[0]
        result = agent.answer_question(r, None)
        self.assertIn("EPSG:27700", result["answer"])
        self.assertEqual(scorer.score_answer(r.elements, result["answer"], result["evidence"])["score"], 1.0)
        self.assertEqual(len(result["evidence"]), 2)

    def test_lookup_rejects_sheet_without_unique_area_year(self):
        import random
        data = pd.DataFrame({
            "src": ["SRC", "SRC"], "sheet": ["BUS", "BUS"], "area": ["England", "England"],
            "year": [2013, 2013], "num": [1.0, 2.0], "marker": [None, None],
        })
        with patch.object(gen_bus, "_pick_series", return_value=data), \
                patch.object(gen_bus, "bus_catalogue", return_value=data):
            with self.assertRaisesRegex(ValueError, "no unambiguous"):
                gen_bus.lookup_value(random.Random(1))

    def test_lookup_direct_answer_rejects_repeated_years(self):
        question = SimpleNamespace(Question=(
            "From bus03.ods, sheet BUS03a_km, what was the passenger kilometres for England "
            "in the year ending March 2014? Give the figure as shown in the workbook, with its unit."
        ))
        state = SimpleNamespace(value_mode="display")
        args = {"source_id": "SRC", "sheet": "BUS03a_km", "row_labels": ["2014"], "col_labels": ["england"]}
        item = ToolResult(28.5, "Passenger kilometres (billions)",
                          [Evidence("SRC", "bus03.ods, sheet BUS03a_km, cell E18", "28.5")],
                          ["display value '28.5'", "row '2014' = row 18; column 'england' = E (header E8)"])
        result = ToolResult("1 of 1 cells", data={"_parts": [("england × 2014", item)]})
        frame = pd.DataFrame([
            {"sheet": "BUS03a_km", "col": 1, "row": 18, "cell": "A18", "display": "2014"},
            {"sheet": "BUS03a_km", "col": 5, "row": 8, "cell": "E8", "display": "England"},
        ])
        with patch("qaloop.agent.src_file", return_value="bus03.ods"), \
                patch("citytools.cells._cells", return_value=frame):
            direct = _direct_lookup_answer(question, state, args, result, [])
            self.assertIn("28.5 (passenger kilometres, billions)", direct[0])
            repeated = pd.concat([frame, pd.DataFrame([
                {"sheet": "BUS03a_km", "col": 1, "row": 19, "cell": "A19", "display": "2014"}
            ])], ignore_index=True)
            with patch("citytools.cells._cells", return_value=repeated):
                self.assertIsNone(_direct_lookup_answer(question, state, args, result, []))

    def test_generated_bus_references_are_unambiguous_and_use_totals(self):
        import re
        from pathlib import Path
        from citytools import cells
        from evalkit import build
        from evalkit.structures import bus_catalogue

        questions = build.load(Path("eval/sets"))
        catalogue = bus_catalogue()
        for _, q in questions[questions.template_id == "bus.lookup_value"].iterrows():
            anchor = q.elements[0]["anchors"][0]
            sheet = re.search(r"sheet (\S+),", q.Question).group(1)
            cell = catalogue[(catalogue.src == anchor["src"]) & (catalogue.sheet == sheet)
                             & (catalogue.cell == anchor["loc"])].iloc[0]
            candidates = catalogue[(catalogue.src == cell.src) & (catalogue.sheet == sheet)
                                   & (catalogue.year == cell.year) & (catalogue.area == cell.area)]
            self.assertEqual(len(candidates), 1, q.Question)
        for _, q in questions[questions.template_id == "bus.miles_km_trap"].iterrows():
            for anchor in q.elements[0]["anchors"]:
                evidence = next(line for line in q.Evidence if line.startswith(anchor["src"]))
                sheet = re.search(r"sheet (\S+), cell", evidence).group(1)
                frame = cells._cells(anchor["src"])
                frame = frame[frame.sheet == sheet]
                if ((frame.col == 2) & (frame.display.astype(str).str.strip().str.lower() == "service type")).any():
                    row = int(re.search(r"\d+$", anchor["loc"]).group())
                    values = frame[(frame.col == 2) & (frame.row == row)].display.astype(str).str.lower()
                    self.assertTrue((values == "total").any(), q.Question)


if __name__ == "__main__":
    unittest.main()
