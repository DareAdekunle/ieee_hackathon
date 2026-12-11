import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from citytools.core import Evidence, ToolResult
from qaloop import agent, gtfsphase


class GTFSOptionalColumnsTests(unittest.TestCase):
    def test_missing_optional_stop_columns_keep_service_facts(self):
        stops = pd.DataFrame([{"stop_id": "S1", "stop_name": "Main", "_line": 2}])
        feed = SimpleNamespace(
            t=lambda name: {
                "stops": stops,
                "calendar": pd.DataFrame([{"start_date": "20240101"}]),
                "trips": pd.DataFrame([{"trip_id": "T1"}]),
            }[name],
            active_services=lambda day: ToolResult(["A"], evidence=[Evidence("CAL", "calendar.txt, line 2")]),
            trips_on=lambda day: pd.DataFrame([{"trip_id": "T1"}]),
        )
        question = SimpleNamespace(Question="How many trips on 2024-01-02?", Context="")
        with patch.object(gtfsphase.gtfs.Feed, "from_pack", return_value=[feed]):
            text, evidence = gtfsphase.block(question, SimpleNamespace(pack_id="synthetic"))
        self.assertIn("1 active trips", text)
        self.assertTrue(evidence[0].evidence)
        self.assertNotIn("location_type", stops.columns)

    def test_missing_platform_optional_fields(self):
        stops = pd.DataFrame([{"stop_id": "P", "stop_name": "Central platform 2",
                               "stop_lon": "0", "stop_lat": "0", "_line": 2}])
        feed = SimpleNamespace(t=lambda name: {"stops": stops}[name],
                               ev=lambda name, line, claim: Evidence("STOPS", f"{name}, line {line}", claim))
        question = SimpleNamespace(Question="Describe platform 2", Context="")
        with patch.object(gtfsphase.gtfs.Feed, "from_pack", return_value=[feed]):
            text, evidence = gtfsphase.block(question, SimpleNamespace(pack_id="synthetic"))
        self.assertIn("platform 2: stop_id P", text)
        self.assertTrue(evidence[0].evidence)

    def test_radius_handles_missing_nearest_fields_and_preserves_known_fields(self):
        stops = pd.DataFrame([{"stop_id": "P", "stop_name": "Central", "stop_lon": "0", "stop_lat": "0",
                               "platform_code": "2", "parent_station": "CENTRAL", "level_id": "L1",
                               "location_type": "0", "_line": 2}])
        near = pd.DataFrame([{"stop_id": "P"}, {"stop_id": "Q"}])
        feed = SimpleNamespace(t=lambda name: {"stops": stops}[name], nearest_stops=lambda *args, **kwargs: near,
                               ev=lambda name, line, claim: Evidence("STOPS", f"{name}, line {line}", claim))
        question = SimpleNamespace(Question="How many locations within 100 metres of platform 2?", Context="")
        with patch.object(gtfsphase.gtfs.Feed, "from_pack", return_value=[feed]):
            text, _ = gtfsphase.block(question, SimpleNamespace(pack_id="synthetic"))
        self.assertIn("parent CENTRAL, level L1", text)
        self.assertIn("stop/platform rows 2", text)
        self.assertNotIn("location_type", near.columns)


class DateAndMarkerTests(unittest.TestCase):
    def test_elapsed_days_use_selected_record_and_handle_leap_day(self):
        q = SimpleNamespace(Question="For TPO12 in register.csv, what were the made and confirmed dates, "
                            "and how many calendar days elapsed between them, excluding the starting day?")
        st = SimpleNamespace(source_ids=["SRC"])
        frame = pd.DataFrame([{"reference": "TPO12", "made_date": "2024-02-28",
                               "confirmed_date": "2024-03-01", "_line": 4}])
        with patch("qaloop.agent.src_file", return_value="register.csv"), \
                patch("citytools.tables.table", return_value=frame):
            answer, evidence, _ = agent._direct_dates(q, st)
            self.assertIn("2 calendar days", answer)
            self.assertIn("line 4", evidence[0])
            with patch("citytools.tables.table", return_value=pd.concat([frame, frame])):
                self.assertIsNone(agent._direct_dates(q, st))
            for value in ("", "2024-02-30", "2024-02-01"):
                altered = frame.copy()
                altered.loc[0, "confirmed_date"] = value
                with patch("citytools.tables.table", return_value=altered):
                    self.assertIsNone(agent._direct_dates(q, st))
            with patch("citytools.tables.table", return_value=frame.drop(columns="confirmed_date")):
                self.assertIsNone(agent._direct_dates(q, st))

    def test_day_first_date_requires_explicit_convention(self):
        q = SimpleNamespace(Question="In groups.csv, what is the entry date of group TPO12.A1? "
                            "The file writes dates day-first; give it as an ISO date.")
        frame = pd.DataFrame([{"reference": "TPO12.A1", "entry-date": "03/04/2024", "_line": 5}])
        with patch("qaloop.agent.src_file", return_value="groups.csv"), \
                patch("citytools.tables.table", return_value=frame):
            answer, evidence, _ = agent._direct_dates(q, SimpleNamespace(source_ids=["SRC"]))
            self.assertIn("2024-04-03", answer)
            self.assertIn("line 5", evidence[0])
            q.Question = q.Question.replace("day-first", "month-first")
            self.assertIsNone(agent._direct_dates(q, SimpleNamespace(source_ids=["SRC"])))

    def test_marker_verifies_matching_cell_and_legend(self):
        q = SimpleNamespace(Question="A chart shows a zero for London in the year ending March 2020 for journeys "
                            "(bus.ods, sheet DATA). The workbook cell reads [z]. Can that be plotted as zero?")
        frame = pd.DataFrame([
            {"sheet": "DATA", "row": 3, "col": 1, "cell": "A3", "display": "[z] = not applicable"},
            {"sheet": "DATA", "row": 8, "col": 1, "cell": "A8", "display": "Year ending March"},
            {"sheet": "DATA", "row": 8, "col": 2, "cell": "B8", "display": "London"},
            {"sheet": "DATA", "row": 9, "col": 1, "cell": "A9", "display": "2020"},
            {"sheet": "DATA", "row": 9, "col": 2, "cell": "B9", "display": "[z]"},
        ])
        item = ToolResult("[z]", evidence=[Evidence("SRC", "bus.ods, sheet DATA, cell B9", "[z]")])
        st = SimpleNamespace(source_ids=["SRC"])
        with patch("qaloop.agent.src_file", return_value="bus.ods"), \
                patch("citytools.cells._cells", return_value=frame), \
                patch("citytools.cells.cell", return_value=item):
            answer, evidence, _ = agent._direct_marker(q, st)
            self.assertIn("not applicable", answer)
            self.assertEqual(len(evidence), 2)
            no_legend = frame[frame.cell != "A3"]
            with patch("citytools.cells._cells", return_value=no_legend):
                self.assertIsNone(agent._direct_marker(q, st))
            extra = pd.DataFrame([
                {"sheet": "DATA", "row": 19, "col": 1, "cell": "A19", "display": "2020"},
                {"sheet": "DATA", "row": 19, "col": 2, "cell": "B19", "display": "[z]"},
            ])
            with patch("citytools.cells._cells", return_value=pd.concat([frame, extra])), \
                    patch("citytools.cells.cell", side_effect=lambda sid, sheet, ref, mode: ToolResult(
                        "[z]", evidence=[Evidence("SRC", f"bus.ods, sheet DATA, cell {ref}", "[z]")])):
                _, evidence, _ = agent._direct_marker(q, st)
                self.assertEqual(len(evidence), 3)
                self.assertTrue(any("cell B9" in line for line in evidence))
                self.assertTrue(any("cell B19" in line for line in evidence))
                self.assertTrue(any("cell A3" in line for line in evidence))
            conflict = pd.concat([frame, pd.DataFrame([
                {"sheet": "DATA", "row": 4, "col": 1, "cell": "A4", "display": "[z] = not available"}
            ])])
            with patch("citytools.cells._cells", return_value=conflict):
                self.assertIsNone(agent._direct_marker(q, st))
            q.Question = q.Question.replace("Can that be plotted as zero?", "What should be plotted instead of zero?")
            self.assertIsNone(agent._direct_marker(q, st))


if __name__ == "__main__":
    unittest.main()
