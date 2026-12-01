"""Independent checks of `qaloop.ucdphase` (evaluation only; never used to train or tune a model).

The 139 MB CSV is read once with the `csv` module (no pandas); every statistic is recomputed with plain loops and Decimal rounding.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_ucdphase
"""
from __future__ import annotations

import csv
import re
import sys
import types
from decimal import ROUND_HALF_UP, Decimal

from citytools.core import find_source, src_path

PACK = "buildings_energy__ucd-urban-energy-stock-simulation-v3"
CTX = ("Urban Building Energy Stock v3 CSV and ReadMe. Shortlist: Historical weather, Terraced type, renewable usage Yes, HVAC_Efficiency ≥ 3.5, "
       "Wall_Insulation_U-Value ≤ 0.35. Rank by full-precision Energy_Use_Intensity ascending, then CSV line number.")


def _facts(question: str, context: str = "") -> str:
    from qaloop import ucdphase
    q = types.SimpleNamespace(Question=question, Context=context, pack_id=PACK)
    return ucdphase.block(q, types.SimpleNamespace(pack_id=PACK))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:700]}")
    return float(m.group(1).replace(",", ""))


def run():
    path = src_path(find_source(PACK, r"urban_building_stock_datasets.*\.csv"))
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        for i, r in enumerate(rd, start=2):
            rows.append((i, r["Weather_File"], r["Building_Type"], r["Renewable_Energy_Usage"], float(r["HVAC_Efficiency"]), float(r["Wall_Insulation_U-Value"]),
                         float(r["Energy_Use_Intensity"]), r["Simple_Building_Energy_Rating"], r["Building_Energy_Rating"], r))
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    check("rows", len(rows), 812636, 0)
    sl = [r for r in rows if r[1] == "Historical" and r[2] == "Terraced" and r[3] == "Yes" and r[4] >= 3.5 and r[5] <= 0.35]
    t = _facts("How many simulation rows meet this shortlist? Count configurations, not unique real buildings.", CTX)
    check("shortlist count", _num(t, r"\): ([\d,]+) rows"), len(sl), 0)
    srt = sorted(sl, key=lambda r: (r[6], r[0]))
    check("lowest EUI line", _num(t, r"CSV line (\d+), Energy"), srt[0][0], 0)
    check("lowest EUI value", _num(t, r"= ([\d\.]+) kWh/\(m2"), srt[0][6])
    t = _facts("Someone wants to add an upper HVAC bound of 4 from the workbook as a cleanup rule. How many currently shortlisted rows would that exclude, and how many would remain?", CTX)
    ex = sum(1 for r in sl if r[4] > 4)
    check("HVAC > 4 excluded", _num(t, r"would exclude ([\d,]+) shortlisted"), ex, 0)
    check("remaining", _num(t, r"leave ([\d,]+) of"), len(sl) - ex, 0)
    t = _facts("We can review 36 shortlisted configurations. If the spreadsheet rounds EUI to two decimals before sorting and uses CSV line as the tie-break, does it select the same 36th record as full-precision sorting?", CTX)
    rnd = sorted(sl, key=lambda r: (Decimal(repr(r[6])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), r[0]))
    check("36th full-precision line", _num(t, r"full-precision sort selects CSV line (\d+)"), srt[35][0], 0)
    check("36th rounded line", _num(t, r"tie-break selects CSV line (\d+)"), rnd[35][0], 0)
    t = _facts("Within Historical weather only, what are the mean EUI values for Renewable_Energy_Usage=No and Yes? Give Yes minus No as an absolute EUI difference.", CTX)
    no = [r[6] for r in rows if r[1] == "Historical" and r[3] == "No"]
    yes = [r[6] for r in rows if r[1] == "Historical" and r[3] == "Yes"]
    check("Historical No mean", _num(t, r"= No ([\d\.]+) \("), sum(no) / len(no))
    check("Historical Yes mean", _num(t, r"Yes ([\d\.]+) \("), sum(yes) / len(yes))
    t = _facts("I averaged the two weather-group mean EUIs to describe the whole CSV. What is the actual all-row mean, and what does equal weighting of those two group means give instead?")
    g = {k: [r[6] for r in rows if r[1] == k] for k in ("Historical", "2030")}
    allm = sum(r[6] for r in rows) / len(rows)
    check("all-row mean EUI", _num(t, r"All-row mean EUI ([\d\.]+);"), allm)
    check("equal-weight mean", _num(t, r"equal weighting of the two group means ([\d\.]+);"), sum(sum(v) / len(v) for v in g.values()) / 2)
    t = _facts("The workbook gives 0.45 to 4 as the HVAC parameter range. What minimum and maximum are actually in the CSV, and how many rows fall below or above that documented range?")
    check("HVAC below 0.45", _num(t, r"below 0.45: ([\d,]+);"), sum(1 for r in rows if r[4] < 0.45), 0)
    check("HVAC above 4", _num(t, r"above 4: ([\d,]+);"), sum(1 for r in rows if r[4] > 4), 0)
    t = _facts("How many rows have a Simple_Building_Energy_Rating that disagrees with the first letter of Building_Energy_Rating?")
    check("rating disagreements", _num(t, r"Building_Energy_Rating: ([\d,]+) of"), sum(1 for r in rows if r[7] != r[8][0]), 0)
    l2 = rows[0][9]
    t = _facts("For a formula check on CSV line 2, explicitly assume its area value means square metres. Calculate (Total_Heating_Energy/HVAC_Efficiency × Heating_Primary_Conversion_Factor + Total_Electricity_Energy × Electricity_Primary_Conversion_Factor)/Total_Building_Area. Does it match the reported Energy_Use_Intensity to two decimals?")
    val = (float(l2["Total_Heating_Energy"]) / float(l2["HVAC_Efficiency"]) * float(l2["Heating_Primary_Conversion_Factor"]) + float(l2["Total_Electricity_Energy"]) * float(l2["Electricity_Primary_Conversion_Factor"])) / float(l2["Total_Building_Area"])
    check("line 2 formula value", _num(t, r"Total_Building_Area [\d\.]+ = ([\d\.]+);"), val)
    t = _facts("Take the first record's hot-water rate, a hypothetical 160.5 m² building and 365 days. Assume water density 1 kg/L, heat capacity 4.186 kJ/(kg·K), a 35 K temperature rise and a constant boiler efficiency 0.8. Give annual useful water-heating energy and annual input energy in kWh.")
    litres = float(l2["Domestic_Hot_Water_Usage"]) * 160.5 * 365
    check("useful kWh", _num(t, r"x 35 K / 3600 = ([\d,\.]+) kWh"), litres * 4.186 * 35 / 3600)
    check("input kWh", _num(t, r"efficiency 0.8 = [\d,\.]+ / 0.8 = ([\d,\.]+) kWh"), litres * 4.186 * 35 / 3600 / 0.8)
    t = _facts("For CSV line 3, does lighting plus equipment minus photovoltaic generation reproduce Total_Electricity_Energy? Give the calculated amount and the gap.")
    l3 = rows[1][9]
    calc = float(l3["Interior_Lighting_Energy"]) + float(l3["Interior_Equipment_Energy"]) - float(l3["Photovoltaic_Power"])
    check("line 3 calculated", _num(t, r"Photovoltaic_Power [\d\.]+ = ([\d,\.]+);"), calc)
    check("line 3 gap", _num(t, r"gap \(reported - calculated\) = ([\d,\.]+)\."), float(l3["Total_Electricity_Energy"]) - calc)
    return out


if __name__ == "__main__":
    res = run()
    for name, ok, detail in res:
        print(("PASS " if ok else "FAIL ") + name + " | " + detail)
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
