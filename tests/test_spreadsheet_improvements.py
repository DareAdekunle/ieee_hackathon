import unittest
from pathlib import Path
from types import SimpleNamespace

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
        self.assertIn("By GWh: Alpha, Beta, 20.00 GWh", direct[0])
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
