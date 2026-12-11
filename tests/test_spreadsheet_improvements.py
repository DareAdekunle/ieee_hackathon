import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from citytools.core import Evidence, ToolResult
from evalkit import build, scorer
from qaloop import agent, llm, tools


class SpreadsheetImprovementTests(unittest.TestCase):
    def test_share_gap_uses_unrounded_values_and_handles_ties(self):
        question = SimpleNamespace(Question=(
            "Compare the residential sector's share in Alpha and Beta for 2020. "
            "What was each share, and which city's was higher, by how many percentage points?"
        ))
        state = SimpleNamespace(value_mode="stored", context="Report percentages to two decimal places.")
        args = {"block": ["Alpha", "Beta"], "col_labels": ["2020"]}
        parts = []
        for name, value in (("Alpha", 54.544874), ("Beta", 48.968269)):
            evidence = [Evidence("SRC", f"{name}, cell B1"), Evidence("SRC", f"{name}, cell B2")]
            parts.append((f"{name} · 2020: Asuminen as % of Yhteensä",
                          ToolResult(round(value, 2), "%", evidence, data={"exact": value})))
        result = ToolResult(None, data={"_parts": parts})
        answer, evidence, _ = agent._direct_share_gap(question, state, args, result)
        self.assertIn("54.54%", answer)
        self.assertIn("48.97%", answer)
        self.assertIn("5.58 percentage points", answer)
        self.assertEqual(len(evidence), 4)
        parts[1][1].data["exact"] = parts[0][1].data["exact"]
        self.assertIn("shares are equal", agent._direct_share_gap(question, state, args, result)[0])
        parts[1][1].data = {}
        self.assertIsNone(agent._direct_share_gap(question, state, args, result))
        self.assertIsNone(agent._direct_share_gap(
            question, SimpleNamespace(value_mode="display", context=state.context), args, result))

    def test_change_ranking_preserves_distinct_winners_and_ties(self):
        question = SimpleNamespace(Question=(
            "Across Alpha, Beta and Gamma, which city had the largest change in total energy consumption from 2020 "
            "to 2021 in GWh, and which had the largest percentage change? Give the city and value for each."
        ))
        args = {"block": ["Alpha", "Beta", "Gamma"], "col_labels": ["2020", "2021"]}
        parts = []
        for name, old, new in (("Alpha", 100, 120), ("Beta", 40, 60), ("Gamma", 20, 25)):
            for year, value in (("2020", old), ("2021", new)):
                parts.append((f"{name}: {year} × Yhteensä",
                              ToolResult(value, "Energy (GWh)", [Evidence("SRC", f"{name}, cell {year}")])))
        result = ToolResult(None, data={"_parts": parts})
        stored = SimpleNamespace(value_mode="stored", context="Report GWh and percentages to two decimal places.")
        direct = agent._direct_block_changes(question, stored, args, result)
        self.assertIn("By signed change in GWh: Alpha, Beta, 20.00 GWh", direct[0])
        self.assertIn("By percentage: Beta, 50.00%", direct[0])
        self.assertEqual(len(direct[1]), 6)
        self.assertIsNone(agent._direct_block_changes(
            question, stored, args, ToolResult(None, data={"_parts": parts[:-1]})))
        self.assertIsNone(agent._direct_block_changes(
            question, SimpleNamespace(value_mode="display", context=stored.context), args, result))
        self.assertIsNone(agent._direct_block_changes(
            question, SimpleNamespace(value_mode="stored", context="Round to three decimal places."), args, result))
        parts[0][1].value = 0
        self.assertIsNone(agent._direct_block_changes(question, stored, args, result))

    def test_change_ranking_handles_paraphrase_and_distinguishes_absolute_change(self):
        question = SimpleNamespace(Question=(
            "Among Alpha, Beta and Gamma, compare total energy consumption between 2020 and 2021. "
            "Which city has the greatest change in GWh, and which has the greatest percentage change? "
            "Report both cities and values."
        ))
        args = {"block": ["Alpha", "Beta", "Gamma"], "col_labels": ["2020", "2021"]}
        parts = []
        for name, old, new in (("Alpha", 100, 30), ("Beta", 40, 60), ("Gamma", 20, 25)):
            for year, value in (("2020", old), ("2021", new)):
                parts.append((f"{name}: {year} × Yhteensä",
                              ToolResult(value, "Energy (GWh)", [Evidence("SRC", f"{name}, cell {year}")])))
        state = SimpleNamespace(value_mode="stored", context="Report GWh and percentages to two decimal places.")
        answer, _, _ = agent._direct_block_changes(question, state, args, ToolResult(None, data={"_parts": parts}))
        self.assertIn("signed change in GWh: Beta, 20.00 GWh", answer)
        self.assertIn("absolute GWh change: Alpha (-70.00GWh)", answer)
        question.Question = question.Question.replace("greatest change in GWh", "greatest absolute change in GWh")
        self.assertIsNone(agent._direct_block_changes(question, state, args, ToolResult(None, data={"_parts": parts})))

    def test_bus_missing_year_direct_answer_and_year_label_evidence(self):
        rows = build.load(Path("eval/sets"), "eval_train_paraphrase_20261212")
        for _, row in rows[rows.template_id == "bus.missing_year"].iterrows():
            state = tools.QState(pack_id=row.pack_id, llm=None, budget=llm.Budget(),
                                 context=str(row.Context), question=str(row.Question))
            _, trace, _ = agent._auto_lookup(row, state, agent._lock_target(row), [])
            self.assertIn("direct_answer", trace, row.Question)
            self.assertIn(str(int(row.elements[1]["value"])), trace["direct_answer"])
            self.assertTrue(any("Year label" in ev for ev in trace["direct_evidence"]))

    def test_missing_year_direct_path_rejects_mixed_and_interior_requests(self):
        ev = [Evidence("SRC", "bus.ods, sheet BUS, cell A9", "Year label 2005")]
        question = ("Using bus.ods, sheet BUS, give the journeys for England in the year ending March 2004, "
                    "or say if that year is unavailable.")
        with patch.object(agent, "src_file", return_value="bus.ods"):
            self.assertIsNotNone(agent._direct_missing_bus_year(question, "SRC", "BUS", {2005, 2006}, ["2004"], ev))
            self.assertIsNone(agent._direct_missing_bus_year(question, "SRC", "BUS", {2003, 2005}, ["2004"], ev))
            self.assertIsNone(agent._direct_missing_bus_year(
                question + " Also give the figure for 2005.", "SRC", "BUS", {2005, 2006}, ["2004"], ev))
            self.assertIsNone(agent._direct_missing_bus_year(question, "SRC", "BUS", {2005, 2006}, ["2004"], []))

    def test_paraphrased_change_rankings_use_direct_answers(self):
        rows = build.load(Path("eval/sets"), "eval_train_paraphrase_20261212")
        for _, row in rows[rows.template_id == "hsy.largest_increase"].iterrows():
            result = agent.answer_question(row, None)
            self.assertEqual(result["calls"], 0, row.Question)
            self.assertEqual(scorer.score_answer(row.elements, result["answer"], result["evidence"])["score"], 1.0)

    def test_generated_bus_missing_year_anchors_year_label_not_data_cell(self):
        from random import Random
        from evalkit.gen_bus import missing_year
        from citytools import cells

        _, _, evidence, elements, _, sources = missing_year(Random(31))
        loc = elements[1].anchors[0]["loc"]
        self.assertTrue(loc.startswith("A"))
        row = cells._cells(sources[0])
        label = row[(row.cell == loc) & (row.display.astype(str) == str(int(elements[1].value)))]
        self.assertFalse(label.empty)
        self.assertEqual(scorer.evidence_support(elements[1].to_dict(), evidence), 1.0)
        self.assertEqual(scorer.evidence_support(elements[1].to_dict(), [evidence[-1]]), 1.0)
        self.assertEqual(scorer.evidence_support(elements[1].to_dict(), []), 0.0)
        wrong_sheet = evidence[-1].replace(f"sheet {elements[1].anchors[0]['sheet']}", "sheet unrelated")
        self.assertEqual(scorer.evidence_support(elements[1].to_dict(), [wrong_sheet]), 0.5)

    def test_sector_share_uses_the_sector_block_for_both_values(self):
        rows = build.load(Path("eval/sets"))
        row = rows[rows.template_id == "hsy.sector_share"].iloc[0]
        state = tools.QState(pack_id=row.pack_id, llm=None, budget=llm.Budget(),
                             context=str(row.Context), question=str(row.Question))
        used = []
        agent._auto_lookup(row, state, agent._lock_target(row), used)
        evidence = [ev.line() for result in used for ev in result.evidence]
        self.assertEqual(scorer.evidence_support(row.elements[0], evidence), 1.0)

    def test_missing_year_cites_year_axis_and_named_series(self):
        rows = build.load(Path("eval/sets"))
        for name in ("hsy.missing_year", "bus.missing_year"):
            for _, row in rows[rows.template_id == name].iterrows():
                state = tools.QState(pack_id=row.pack_id, llm=None, budget=llm.Budget(),
                                     context=str(row.Context), question=str(row.Question))
                used = []
                _, trace, ready = agent._auto_lookup(row, state, agent._lock_target(row), used)
                self.assertTrue(ready, row.Question)
                self.assertNotIn("error", trace)
                evidence = [ev.line() for result in used for ev in result.evidence]
                self.assertTrue(any("year labels" in line for line in evidence), row.Question)
                self.assertEqual(scorer.evidence_support(row.elements[0], evidence), 1.0, row.Question)


if __name__ == "__main__":
    unittest.main()
