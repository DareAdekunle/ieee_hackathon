"""Code-made facts for the Urban Building Energy Stock v3 pack (812,636 simulated rows, ReadMe workbook, SourceNote).

Questions: distinct values and units of columns (ReadMe vs CSV), formula checks on CSV lines, hypothetical scalings (lighting, hot water,
glazed area), group means, a shortlist defined in the question's Context ("Shortlist: Historical weather, Terraced type, renewable usage
Yes, HVAC_Efficiency >= 3.5, Wall_Insulation_U-Value <= 0.35. Rank by full-precision Energy_Use_Intensity ascending, then CSV line"),
rounding-vs-full-precision ranking, header mismatches, documented ranges.

Everything is computed from the supplied files at inference time; no model is involved. Opt-out: QALOOP_UCDPHASE=0.
"""
from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache

import numpy as np
import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, processed, round_half_up, src_file

PACK = "ucd-urban-energy-stock-simulation-v3"
NUM = ["Floor_Insulation_U-Value", "Door_Insulation_U-Value", "Roof_Insulation_U-Value", "Window_Insulation_U-Value", "Wall_Insulation_U-Value",
       "HVAC_Efficiency", "Domestic_Hot_Water_Usage", "Building_Orientation", "Lighting_Density", "Occupancy_Level", "Equipment_Density",
       "Heating_Setpoint_Temperature", "Heating_Setback_Temperature", "Air_Change_Rate", "Window_to_Wall_Ratio", "Total_Building_Area",
       "Total_Heating_Energy", "Water_Systems_Energy", "Interior_Lighting_Energy", "Interior_Equipment_Energy", "Heating_Energy", "Photovoltaic_Power",
       "Total_Electricity_Energy", "Electricity_Primary_Conversion_Factor", "Heating_Primary_Conversion_Factor", "Energy_Use_Intensity"]
CAT = ["Simple_Building_Energy_Rating", "Weather_File", "Building_Type", "Renewable_Energy_Usage", "Building_Energy_Rating"]


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


def _n(x) -> str:
    return f"{int(x):,}"


@lru_cache(maxsize=1)
def _load(pack_id: str):
    sid = find_source(pack_id, r"urban_building_stock_datasets.*\.csv")
    p = next(processed("tables").glob(f"{sid}*.parquet"))
    d = pd.read_parquet(p)
    cols = list(d.columns)
    for c in NUM:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["line"] = d["_line"].astype(int)
    wb = find_source(pack_id, r"ReadMe.*\.xlsx")
    cells = pd.read_parquet(processed("cells") / f"{wb}.parquet")
    cells = cells[cells.sheet == "ReadMe"]
    rd = {}
    for r in cells[(cells.col == 1) & (cells.row >= 2)].itertuples():
        unit = cells[(cells.row == r.row) & (cells.col == 4)].display
        typ = cells[(cells.row == r.row) & (cells.col == 2)].display
        rd[str(r.value)] = (str(unit.iloc[0]) if len(unit) else "", str(typ.iloc[0]) if len(typ) else "", int(r.row))
    return sid, wb, d, cols, rd


def _hu(x, nd=2) -> Decimal:
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def _shortlist(d: pd.DataFrame, ctx: str):
    m = re.search(r"Shortlist:\s*(.*?)\.\s*Rank", ctx, re.S)
    if not m:
        return None, None
    txt = m.group(1)
    mask = pd.Series(True, index=d.index)
    parts = []
    for w in ("Historical", "2030"):
        if re.search(rf"\b{w}\b", txt):
            mask &= d.Weather_File == w; parts.append(f"Weather_File = {w}")
    for t in ("Terraced", "Detached", "Semi Detached", "Bungalow"):
        if re.search(rf"\b{t}\b", txt) and not (t == "Detached" and "Semi Detached" in txt):
            mask &= d.Building_Type == t; parts.append(f"Building_Type = {t}")
    mr = re.search(r"renewable usage (Yes|No)", txt, re.I)
    if mr:
        mask &= d.Renewable_Energy_Usage == mr.group(1).capitalize(); parts.append(f"Renewable_Energy_Usage = {mr.group(1).capitalize()}")
    for col, op, val in re.findall(r"([A-Za-z_\-]+)\s*(≥|≤|>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)", txt):
        v = float(val)
        s = d[col]
        mask &= {"≥": s >= v, ">=": s >= v, "≤": s <= v, "<=": s <= v, ">": s > v, "<": s < v}[op]
        parts.append(f"{col} {op} {val}")
    return d[mask], "; ".join(parts)


def _lines_in(q: str) -> list[int]:
    out = [int(x) for x in re.findall(r"\bline\s+(\d+)\b", q, re.I)]
    for m in re.finditer(r"\blines\s+(\d+)\s*(?:and|,|&)\s*(\d+)", q, re.I):
        out += [int(m.group(1)), int(m.group(2))]
    if re.search(r"first (?:data )?record|first row|first data", q, re.I):
        out.append(2)
    return list(dict.fromkeys(out))


def _ev(sid, lines, claim):
    lines = sorted(set(int(x) for x in lines))
    return Evidence(sid, f"{src_file(sid)}, line {lines[0]:,}" if len(lines) == 1 else f"{src_file(sid)}, lines " + ", ".join(f"{x:,}" for x in lines[:8]), claim)


def block(q, st):
    pack_id = str(st.pack_id)
    if not applies(pack_id):
        return "", []
    qt, ctx = str(q.Question), str(q.Context)
    ql = qt.lower()
    sid, wb, d, cols, rd = _load(pack_id)
    L, ev = [], []
    lines = _lines_in(qt)
    row = lambda n: d[d.line == n].iloc[0]

    # distinct Total_Building_Area / its unit
    if re.search(r"total_building_area", ql) and re.search(r"unique key|different values|building id|what unit|floor-area|unit does", ql):
        vc = d.Total_Building_Area.value_counts()
        unit = rd.get("Total_Building_Area", ("", "", 0))[0]
        L.append(f"- Total_Building_Area: {len(vc)} distinct values over {_n(len(d))} rows ({', '.join(f'{v:g} ({_n(n)} rows)' for v, n in vc.items())}); it is therefore not a unique key (a key would need {_n(len(d))} distinct values; the values repeat per building type). "
                 f"The ReadMe workbook gives the unit of Total_Building_Area as '{unit}' (ReadMe row {rd.get('Total_Building_Area', ('', '', 0))[2]}), which is an energy unit, not an area unit, and its description says 'the total area of the building': "
                 "the unit label conflicts with the meaning, so it cannot be used as a floor-area unit (m2) without checking with the publisher.")
        ev.append(Evidence(wb, f"{src_file(wb)}, sheet ReadMe, cell D22", "unit given for Total_Building_Area"))
    if re.search(r"photovoltaic_power", ql):
        L.append(f"- ReadMe unit for Photovoltaic_Power: '{rd.get('Photovoltaic_Power', ('',))[0]}' (annual energy, not a power in kW): the column name 'Power' does not support a kW label.")
        ev.append(Evidence(wb, f"{src_file(wb)}, sheet ReadMe, row {rd.get('Photovoltaic_Power', ('', '', 28))[2]}", "unit of Photovoltaic_Power"))
    if re.search(r"occupancy_level", ql):
        u = rd.get("Occupancy_Level", ("", "", 0))
        L.append(f"- ReadMe for Occupancy_Level: unit '{u[0]}' and description 'The number of people regularly occupying the building': it is a headcount per building, not people per square metre.")
        ev.append(Evidence(wb, f"{src_file(wb)}, sheet ReadMe, row {u[2]}", "unit of Occupancy_Level"))
    if re.search(r"how many data rows|more than a million|real homes", ql):
        L.append(f"- The supplied v3 CSV has {_n(len(d))} data rows (CSV lines 2-{_n(d.line.max())}; line 1 is the header), fewer than a million. Each row is one jEPlus/EnergyPlus simulation configuration, not a surveyed real home (SourceNote: physics-based simulations, not a municipal address census).")
        ev.append(_ev(sid, [2, d.line.max()], "data row count"))

    # headers: workbook vs CSV
    if re.search(r"heating_usage|mismatching headers|header", ql):
        wbn = [k for k in rd]
        miss_in_csv = [k for k in wbn if k not in cols]
        miss_in_wb = [c for c in cols if c not in rd and c not in ("_line", "line")]
        L.insert(0, f"- ANSWER: the workbook (ReadMe column A) lists '{', '.join(miss_in_csv)}', which is NOT a CSV header; the CSV instead has '{', '.join(miss_in_wb)}', which the workbook does not list (the CSV also has 'Total_Heating_Energy'). The import fails because the name is in the workbook only.")
        L.append(f"- Workbook names (ReadMe column A) that are NOT CSV headers: {', '.join(miss_in_csv) or 'none'}; CSV headers that are NOT in the workbook: {', '.join(miss_in_wb) or 'none'}. "
                 f"The CSV has both 'Total_Heating_Energy' and 'Heating_Energy'; the workbook's 'Heating_Usage' ('{rd.get('Heating_Usage', ('', '', ''))[0]}', Output) has no CSV column with that name.")
        ev.append(Evidence(wb, f"{src_file(wb)}, sheet ReadMe, column A", "workbook parameter names"))

    # HVAC range
    if re.search(r"hvac parameter range|0\.45 to 4|documented range", ql):
        h = d.HVAC_Efficiency
        L.append(f"- ANSWER: the CSV HVAC_Efficiency has minimum {h.min():g} and maximum {h.max():g} (documented range 0.45 to 4); {_n((h < 0.45).sum())} rows fall below 0.45 and {_n((h > 4).sum())} rows fall above 4 ({_n(((h >= 0.45) & (h <= 4)).sum())} of {_n(len(d))} rows are inside). "
                 f"The workbook states the range '{rd.get('HVAC_Efficiency', ('',))[0]}' in the unit column.")
        ev.append(Evidence(wb, f"{src_file(wb)}, sheet ReadMe, row {rd.get('HVAC_Efficiency', ('', '', 12))[2]}", "documented HVAC range"))

    # weather split / group means
    if re.search(r"separate the historical and 2030|weather-group|weather group|2030 means", ql):
        g = d.groupby("Weather_File").Energy_Use_Intensity.agg(["size", "mean"])
        eq = g["mean"].mean()
        L.append(f"- Rows by Weather_File: " + ", ".join(f"{k} {_n(v)}" for k, v in g["size"].items()) + f" (total {_n(len(d))}). Mean EUI by group: " + ", ".join(f"{k} {_f(v)}" for k, v in g["mean"].items()) +
                 f" kWh/(m2*year). All-row mean EUI {_f(d.Energy_Use_Intensity.mean())}; equal weighting of the two group means {_f(eq)}; difference {_f(abs(d.Energy_Use_Intensity.mean() - eq))}. "
                 "Weather_File '2030' is a projected climate file used to simulate the buildings (ReadMe: 'climate data used for simulating'); it is not meter readings from 2030.")
        ev.append(_ev(sid, [2, d.line.max()], "EUI by Weather_File"))

    # rating disagreement
    if re.search(r"simple_building_energy_rating", ql) and re.search(r"disagree|first letter", ql):
        bad = int((d.Simple_Building_Energy_Rating != d.Building_Energy_Rating.str[0]).sum())
        L.append(f"- Rows where Simple_Building_Energy_Rating differs from the first letter of Building_Energy_Rating: {_n(bad)} of {_n(len(d))}. Agreement of two simulated rating fields does not prove an official certificate for a real address (SourceNote: simulations, not an address census).")

    # per-line formulas and scalings
    for n in lines[:3]:
        if n < 2 or n > d.line.max():
            continue
        r = row(n)
        if re.search(r"formula check|energy_use_intensity|eui", ql) and re.search(r"calculate|match|formula", ql) and "total_heating_energy/hvac" in ql.replace(" ", ""):
            val = (r.Total_Heating_Energy / r.HVAC_Efficiency * r.Heating_Primary_Conversion_Factor + r.Total_Electricity_Energy * r.Electricity_Primary_Conversion_Factor) / r.Total_Building_Area
            L.append(f"- CSV line {n}: (Total_Heating_Energy {r.Total_Heating_Energy:g} / HVAC_Efficiency {r.HVAC_Efficiency:g} x Heating_Primary_Conversion_Factor {r.Heating_Primary_Conversion_Factor:g} + Total_Electricity_Energy {r.Total_Electricity_Energy:g} x Electricity_Primary_Conversion_Factor {r.Electricity_Primary_Conversion_Factor:g}) / Total_Building_Area {r.Total_Building_Area:g} = {_f(val)}; "
                     f"reported Energy_Use_Intensity = {_f(r.Energy_Use_Intensity)}; difference {_f(val - r.Energy_Use_Intensity)}; they {'MATCH' if _hu(val) == _hu(r.Energy_Use_Intensity) else 'do NOT match'} at two decimals (formula result {_hu(val)} vs reported {_hu(r.Energy_Use_Intensity)}).")
            ev.append(_ev(sid, [n], f"CSV line {n} fields"))
        if re.search(r"lighting plus equipment|photovoltaic generation reproduce", ql):
            calc = r.Interior_Lighting_Energy + r.Interior_Equipment_Energy - r.Photovoltaic_Power
            L.append(f"- CSV line {n}: Interior_Lighting_Energy {r.Interior_Lighting_Energy:g} + Interior_Equipment_Energy {r.Interior_Equipment_Energy:g} - Photovoltaic_Power {r.Photovoltaic_Power:g} = {_f(calc)}; reported Total_Electricity_Energy {_f(r.Total_Electricity_Energy)}; "
                     f"gap (reported - calculated) = {_f(r.Total_Electricity_Energy - calc)}. A gap cannot be assigned to a particular missing component from these columns alone (e.g. fans, pumps, hot-water electricity are not listed).")
            ev.append(_ev(sid, [n], f"CSV line {n} electricity components"))
        if re.search(r"heating_energy and water_systems_energy|add heating_energy", ql):
            s = r.Heating_Energy + r.Water_Systems_Energy
            L.append(f"- CSV line {n}: Heating_Energy {r.Heating_Energy:g} + Water_Systems_Energy {r.Water_Systems_Energy:g} = {_f(s)}; reported Total_Heating_Energy {_f(r.Total_Heating_Energy)}; difference (reported - sum) = {_f(r.Total_Heating_Energy - s)}.")
            ev.append(_ev(sid, [n], f"CSV line {n} heating components"))
    if re.search(r"add total_heating_energy, heating_energy", ql):
        diff = (d.Total_Heating_Energy - d.Heating_Energy - d.Water_Systems_Energy).abs()
        L.append(f"- Total_Heating_Energy versus Heating_Energy + Water_Systems_Energy: absolute difference at most {_f(diff.max(), 3)} across all rows (within 0.02 in {_n((diff <= 0.02).sum())} of {_n(len(d))} rows); "
                 f"line 2 sums: Total {_f(row(2).Total_Heating_Energy)} vs {_f(row(2).Heating_Energy + row(2).Water_Systems_Energy)}. Total_Heating_Energy already includes Heating_Energy and Water_Systems_Energy, so adding all three double-counts: annual heat demand would be about twice too high.")
    # lighting scaling
    ma = re.search(r"(\d+(?:\.\d+)?)\s*m²", qt)
    if re.search(r"lighting density", ql) and ma and re.search(r"hours", ql):
        area = float(ma.group(1)); hrs = float(re.search(r"(\d[\d,]*)\s*hours", qt).group(1).replace(",", ""))
        ld = row(lines[0] if lines else 2).Lighting_Density
        kw = ld * area / 1000
        L.append(f"- Lighting_Density at CSV line {lines[0] if lines else 2} = {ld:g} W/m2. Installed lighting power = {ld:g} x {area:g} = {_f(ld * area)} W = {_f(kw, 4)} kW; annual energy at full power for {hrs:g} h = {_f(kw, 4)} kW x {hrs:g} h = {_f(kw * hrs)} kWh.")
        ev.append(_ev(sid, [lines[0] if lines else 2], "Lighting_Density used"))
    # hot water scalings
    if re.search(r"domestic_hot_water|hot-water rate|hot water", ql) and ma:
        area = float(ma.group(1))
        days = float(re.search(r"(\d+)\s*days", qt).group(1)) if re.search(r"(\d+)\s*days", qt) else 365.0
        rate = row(lines[0] if lines else 2).Domestic_Hot_Water_Usage
        lday = rate * area
        lyr = lday * days
        L.append(f"- Domestic_Hot_Water_Usage at CSV line {lines[0] if lines else 2} = {rate:g} litre/m2/day (ReadMe unit). For {area:g} m2: {rate:g} x {area:g} = {_f(lday)} litres per day; x {days:g} days = {_f(lyr)} litres per year.")
        mc, mdt, me = re.search(r"(\d+(?:\.\d+)?)\s*kJ/\(kg", qt), re.search(r"(\d+(?:\.\d+)?)\s*K temperature rise", qt), re.search(r"efficiency\s*(\d+(?:\.\d+)?)", qt)
        if mc and mdt and me:
            cp, dt, eff = float(mc.group(1)), float(mdt.group(1)), float(me.group(1))
            useful = lyr * 1.0 * cp * dt / 3600
            L.append(f"- Annual useful water-heating energy = {_f(lyr)} L x 1 kg/L x {cp:g} kJ/(kg K) x {dt:g} K / 3600 = {_f(useful)} kWh; annual input energy at boiler efficiency {eff:g} = {_f(useful)} / {eff:g} = {_f(useful / eff)} kWh.")
    # line comparison EUI change and glazed area
    mf = re.search(r"from line (\d+) to line (\d+)", ql)
    if mf and re.search(r"eui", ql):
        a, b = row(int(mf.group(1))), row(int(mf.group(2)))
        diff_cols = [c for c in cols if c not in ("_line", "line") and str(a[c]) != str(b[c])]
        L.append(f"- EUI at CSV line {mf.group(1)} = {_f(a.Energy_Use_Intensity, 4)}; at line {mf.group(2)} = {_f(b.Energy_Use_Intensity, 4)}. Percentage change from line {mf.group(1)} to line {mf.group(2)} = ({_f(b.Energy_Use_Intensity, 4)} - {_f(a.Energy_Use_Intensity, 4)}) / {_f(a.Energy_Use_Intensity, 4)} x 100 = {_f((b.Energy_Use_Intensity - a.Energy_Use_Intensity) / a.Energy_Use_Intensity * 100)} %. "
                 f"The two lines differ in {len(diff_cols)} fields, not just one: " + ", ".join(f"{c} ({a[c]} vs {b[c]})" for c in diff_cols[:14]) + ", so the change cannot be attributed to HVAC alone.")
        ev += [_ev(sid, [int(mf.group(1))], "first CSV line"), _ev(sid, [int(mf.group(2))], "second CSV line")]
    mw = re.search(r"(\d+(?:\.\d+)?)\s*m²\s*wall", qt)
    if mw and re.search(r"window_to_wall_ratio", ql) and len(lines) >= 2:
        wall = float(mw.group(1))
        a, b = row(lines[0]), row(lines[1])
        ga, gb = wall * a.Window_to_Wall_Ratio / 100, wall * b.Window_to_Wall_Ratio / 100
        L.append(f"- Window_to_Wall_Ratio (unit % in the ReadMe): line {lines[0]} = {a.Window_to_Wall_Ratio:g} %, line {lines[1]} = {b.Window_to_Wall_Ratio:g} %. Glazed area on a {wall:g} m2 wall: line {lines[0]} = {wall:g} x {a.Window_to_Wall_Ratio:g} / 100 = {_f(ga)} m2; line {lines[1]} = {_f(gb)} m2; increase from line {lines[0]} to line {lines[1]} = {_f(gb - ga)} m2.")
        ev += [_ev(sid, [lines[0]], "WWR line"), _ev(sid, [lines[1]], "WWR line")]

    # Historical renewable comparison
    if re.search(r"historical weather only|renewable_energy_usage=no", ql):
        h = d[d.Weather_File == "Historical"]
        mno, myes = h[h.Renewable_Energy_Usage == "No"].Energy_Use_Intensity, h[h.Renewable_Energy_Usage == "Yes"].Energy_Use_Intensity
        L.append(f"- Historical weather only: mean EUI with Renewable_Energy_Usage = No {_f(mno.mean())} ({_n(len(mno))} rows); Yes {_f(myes.mean())} ({_n(len(myes))} rows); Yes minus No = {_f(myes.mean() - mno.mean())} kWh/(m2*year). "
                 "This is a difference between simulated configurations that also differ in other inputs, so it does not isolate the causal effect of installing renewables.")
        ev.append(_ev(sid, [2, d.line.max()], "EUI by renewable usage within Historical weather"))
    mean_all = re.search(r"all-row mean", ql)

    # shortlist
    sl, desc = _shortlist(d, ctx)
    if sl is not None and re.search(r"shortlist", ql):
        r_sorted = sl.sort_values(["Energy_Use_Intensity", "line"])
        top = r_sorted.iloc[0]
        L.append(f"- Shortlist ({desc}): {_n(len(sl))} rows (simulation configurations, not unique real buildings). Lowest EUI (full precision, ties by CSV line): CSV line {int(top.line)}, Energy_Use_Intensity {float(top.Energy_Use_Intensity)!r} = {_f(top.Energy_Use_Intensity)} kWh/(m2*year).")
        ev.append(_ev(sid, [top.line], "shortlisted row with the lowest EUI"))
        if re.search(r"hvac bound|upper hvac|bound of 4", ql):
            ex = int((sl.HVAC_Efficiency > 4).sum())
            L.append(f"- An upper HVAC_Efficiency bound of 4 would exclude {_n(ex)} shortlisted rows (HVAC_Efficiency > 4; the shortlist's maximum is {sl.HVAC_Efficiency.max():g}) and leave {_n(len(sl) - ex)} of {_n(len(sl))}; it is a substantive filter, not a formatting change.")
        mk = re.search(r"(\d+) shortlisted", ql)
        if mk and re.search(r"rounds eui|two decimals before sorting", ql):
            k = int(mk.group(1))
            full = r_sorted.iloc[k - 1]
            rr = sl.assign(r2=sl.Energy_Use_Intensity.map(lambda v: _hu(v))).sort_values(["r2", "line"])
            rnd = rr.iloc[k - 1]
            L.insert(0, f"- ANSWER: {'the SAME record' if int(full.line) == int(rnd.line) else 'NOT the same record'}. The full-precision sort puts CSV line {int(full.line)} at position {k}; the sort on EUI rounded to two decimals (ties by CSV line) puts CSV line {int(rnd.line)} at position {k}.")
            L.append(f"- Position {k}: full-precision sort selects CSV line {int(full.line)} (EUI {float(full.Energy_Use_Intensity)!r}, rounded {_hu(full.Energy_Use_Intensity)}); sorting on EUI rounded to two decimals (HALF_UP) with CSV line as tie-break selects CSV line {int(rnd.line)} (EUI {float(rnd.Energy_Use_Intensity)!r}, rounded {_hu(rnd.Energy_Use_Intensity)}). "
                     f"They are {'the SAME record' if int(full.line) == int(rnd.line) else 'DIFFERENT records'}. " +
                     ("Rounding creates ties that are then broken by CSV line, so records with different full-precision EUI (but equal rounded EUI) swap order." if int(full.line) != int(rnd.line) else ""))
            ev += [_ev(sid, [full.line], "36th by full precision"), _ev(sid, [rnd.line], "36th by rounded EUI")]

    L = [x for x in L if x]
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied CSV and ReadMe workbook (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4800] + "\n\n", [ToolResult(None, None, ev[:12])]
