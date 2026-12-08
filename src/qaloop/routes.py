"""Wrap a code-made fact phase with (1) question normalisation and (2) the capability router.

`block(mod, q, st)` first runs the phase on the normalised question (exact phrase rules, so Test behaviour is unchanged). When that gives no
question-specific lines (nothing beyond what a blank question already yields), the router (`intent.pick`) chooses one of the phase's
capabilities by meaning (embedding shortlist + one constrained model call, charged to the budget); the phase is then run again with that
capability's cue phrase placed in front of the original question, so entities in the question (clients, dates, IDs, years) still come from
the question and the cue fires the branch. CAPS: phase module name -> {capability id: (description, cue phrase)}.
Opt-out: QALOOP_INTENT=0 (router) / QALOOP_QNORM=0 (normaliser).
"""
from __future__ import annotations

import os

from . import intent
from .qnorm import norm

CAPS: dict[str, dict[str, tuple[str, str]]] = {}
_NEUTRAL: dict = {}


def _lines(b: str) -> set[str]:
    return {x.strip() for x in b.splitlines() if x.strip().startswith(("-", "*"))}


def _with(q, text):
    if hasattr(q, "_replace"):                       # namedtuple row from DataFrame.itertuples()
        return q._replace(Question=text)
    r = q.copy()                                     # pandas Series / dict-like row
    r["Question"] = text
    return r


def _neutral(name, mod, q, st):
    key = (name, str(st.pack_id))
    if key not in _NEUTRAL:
        try:
            _NEUTRAL[key] = _lines(mod.block(_with(q, "?"), st)[0])
        except Exception:
            _NEUTRAL[key] = set()
    return _NEUTRAL[key]


def block(mod, q, st):
    name = mod.__name__.rsplit(".", 1)[-1]
    qn = norm(str(q.Question))
    q1 = q if qn == str(q.Question) else _with(q, qn)
    b, res = mod.block(q1, st)
    caps = CAPS.get(name)
    if not caps or os.environ.get("QALOOP_INTENT", "1") == "0":
        return b, res
    if b.strip() and (_lines(b) - _neutral(name, mod, q, st)):
        return b, res
    cap = intent.pick(st, qn, {k: v[0] for k, v in caps.items()}, min_sim=0.50)   # the pack is already known: a lower bar than for a free-standing menu
    if not cap:
        return b, res
    cue = caps[cap][1]
    cue = cue(qn) if callable(cue) else cue
    b2, res2 = mod.block(_with(q, cue + ". " + qn), st)
    return (b2, res2) if (b2.strip() and (_lines(b2) - _neutral(name, mod, q, st))) else (b, res)


def _year(q: str, default: str) -> str:
    import re
    m = re.search(r"\b(20\d\d|19\d\d)\b", q)
    return m.group(1) if m else default


CAPS["loadphase"] = {
    "overview": ("overall facts of the load file: how many client series and rows, first and last timestamp labels, readings per day", "how many clients, first and last label, endpoint"),
    "per_day_96": ("is it literally true that every date label has exactly 96 readings; which dates deviate", "every date label literally true 96 readings"),
    "who_are_clients": ("can the clients be identified as municipal offices or mapped to wards from the supplied fields", "which of these clients are municipal, map them to ward"),
    "rows_in_year": ("how many rows carry a timestamp of a given year; is a larger count than 365 days evidence of duplicate readings or just a leap year", lambda q: f"how many rows carry a {_year(q, '2012')} timestamp"),
    "extra_year_row": ("the file contains a row labelled with a year after the last full year; what does that single row mean", "rows labelled 2015 year row"),
    "no_missing_zero": ("does 'no missing values' mean every zero is an observed zero; where else do zeros come from (clients created later, time-change zeros)", "no missing values observed zero"),
    "time_change": ("daylight-saving time-change days: repeated or missing hour, whether 96 rows per day equal 24 physical hours", "repeated autumn hour spring time-change"),
    "blanket_zero": ("are all points zero for a client on a date, do the publisher notes agree", "blanket all points are zero agree publisher"),
    "first_last_positive": ("when does a client first become positive or last positive; does the series end with zeros; is it operating", "first positive last positive ends with zeros"),
    "six_figure": ("a first value that looks like a six-figure number; what is it really (unit, decimal)", "six-figure first mt value looks like"),
}

CAPS["bikephase"] = {
    "period_counts": ("what period and records do the daily and hourly files cover; catalogue record count versus actual rows and the gap", "what period, how many records, catalogue says actually in our"),
    "annual_totals": ("annual rental totals and growth from one year to the next", "annual total rentals growth per year cnt"),
    "monthly": ("which calendar month had the most or fewest rentals in a year", "which calendar month in 2012 total rentals"),
    "weather_cat4": ("weather situation category 4 (heavy rain/snow): how many records and what do they show", "weather category 4 weathersit"),
    "reconcile_totals": ("reconcile daily rental totals with the hourly file totals and count dates where they disagree", "reconcile daily hourly file total disagree"),
    "missing_hours": ("are any hourly rows or whole dates absent (leap day, missing hour labels, date-hour pairs); not proof of closure", "no missing all 24 absent date leap day hour label"),
    "temp_units": ("temperature, humidity and windspeed units and normalisation: Readme versus publisher metadata, Celsius conversion", "celsius stated convention publisher metadata temp"),
    "working_day_hours": ("average rentals by hour label on working days versus other days", "working day mean cnt hour label denominator average"),
    "cnt_identity": ("does cnt always equal casual plus registered", "casual plus registered cnt always equal"),
    "christmas_flag": ("is the working-day flag right for Christmas Day or a holiday", "christmas workingday working day"),
    "extremes": ("which date has the lowest or highest daily cnt, with its hourly row count", "lowest daily cnt fewest highest daily"),
    "legend": ("what season or weather codes mean (legend)", "season 1 legend spring winter"),
    "instant_key": ("can day and hour tables be joined on instant; what does instant mean in each", "instant"),
    "stations": ("can station-level, nearest-station or resident questions be answered from these files", "station nearest resident"),
}

CAPS["ethphase"] = {
    "compare_years": ("percentage change between two financial years for customer accounts, energy sold, peak kVA, etc., with the earlier year as base", "compare years percentage change"),
    "highest_sold": ("which year had the highest energy sold", "highest energy sold largest"),
    "largest_kva": ("when was the largest recorded maximum kVA", "largest recorded maximum kva"),
    "power_factor": ("hypothetical peak power from kVA times power factor", "P(kW) power factor"),
    "per_customer": ("energy per reported customer or average household", "per reported customer average household"),
    "loss": ("energy purchased versus sold: loss percentage published versus recomputed as 100*(purchased-sold)/purchased", "not sold purchased energy 100 × (purchased"),
    "stored_fraction": ("growth figures stored as fractions versus ordinary percentages", "ordinary percentage stored fraction grow in relative to"),
    "period_records": ("how many period records are populated in a sheet and the first and last labels", "how many period records populated looks longer"),
    "calendar_year": ("does a financial-year figure equal a calendar year; known interval", "calendar year 2019 january-to-december known interval"),
    "fbe": ("free basic electricity claims workbook: periods, records, value kind, largest average", "free-basic fbe claims period labels how many records kind of quantity"),
    "consumption_test": ("tests like 149 or 150 kWh consumption thresholds", "149 kwh 150 kwh consumption test"),
    "hours_8760": ("capacity or load factor over 8760 hours with kVA", "8760 kva"),
    "billing": ("electricity billing revenue figures", "billing revenue electricity-billing"),
}

CAPS["dubphase"] = {
    "street_labels": ("which street label has most records, case and space variants of the same street", "street label most records after case-and-space"),
    "poor_share": ("number marked Poor condition and its percentage of all rows and of rows with a recorded condition", "poor percentage number marked poor condition summary"),
    "null_xy_street": ("rows with null street, X/Y, latitude or longitude in the tabular file", "street recorded as null dcc tabular"),
    "suitable_planting": ("rows labelled Suitable Planting Location and whether they are existing trees", "suitable planting location"),
    "distinct_ids": ("total rows, distinct ID values and IDs that repeat; deduplication loss", "distinct id id values before we quote"),
    "zero_id_string": ("the ID string 0.00E+00 appears many times; is it a tree or a spreadsheet artefact", "0.00E+00"),
    "ancient_overmature": ("how many trees are ancient or over mature", "ancient over mature"),
    "dead_stump": ("dead or stump trees and maintenance", "dead stump maintenance dcc"),
    "newly_planted": ("newly planted trees", "newly planted"),
    "distinct_species": ("number of distinct non-null species labels, rows without a label, and whether it counts biological species", "distinct non-null species label count biodiversity"),
    "poor_tall": ("poor-condition trees in a tall height band screen", "poor-and-tall tall-height screen"),
    "inspection_budget": ("inspection pair of streets under a credit budget", "inspection costs 550 credits two named streets"),
    "height_band_gaps": ("records with no height value or lower edges of height bands", "no height value height band lower edges"),
    "obs_dates": ("observation dates and file update date per record", "observation date per-record file-update"),
    "mean_height": ("combined mean tree height using band midpoints", "combined mean tree height midpoints"),
    "dlr_records": ("DLR tree inventory: record by tree code, location text, site name, height codes", "dlr tree_code location text site_name height code"),
    "dlr_max_height": ("DLR maximum ACT_HEIGHT and stored maximum", "maximum act_height stored maximum"),
    "dlr_stump_vacant": ("DLR stump or vacant or unknown-dead rows to exclude", "stump vacant unknown - dead exclude"),
    "dlr_zero_height": ("DLR zero valued ACT_HEIGHT rows not labelled stump", "act_height=0 zero-valued"),
}

CAPS["ucdphase"] = {
    "area_key_unit": ("is Total_Building_Area a unique key and what unit does it carry", "total_building_area unique key different values what unit"),
    "pv_unit": ("unit of Photovoltaic_Power (energy versus power)", "photovoltaic_power"),
    "occupancy_unit": ("unit of Occupancy_Level (headcount versus density)", "occupancy_level"),
    "row_count": ("how many data rows, whether more than a million, real homes versus simulation rows", "how many data rows more than a million real homes"),
    "headers": ("mismatching headers between workbook and CSV, e.g. heating usage", "heating_usage mismatching headers header"),
    "hvac_range": ("documented HVAC parameter range 0.45 to 4 and how many rows fall outside", "hvac parameter range 0.45 to 4 documented range"),
    "weather_groups": ("separate the Historical and 2030 weather groups: counts and what 2030 means", "separate the historical and 2030 weather-group weather group 2030 means"),
    "rating_letter": ("Simple_Building_Energy_Rating versus first letter disagreements", "simple_building_energy_rating disagree first letter"),
    "eui_formula": ("check whether Energy_Use_Intensity equals Total_Heating_Energy/HVAC", "formula check energy_use_intensity eui calculate match total_heating_energy/hvac"),
    "lighting_equipment": ("lighting plus equipment or photovoltaic generation reproduce totals", "lighting plus equipment photovoltaic generation reproduce"),
    "sum_two_fields": ("add two energy fields of the first data record and compare with the reported total", "add heating_energy and water_systems_energy"),
    "lighting_density": ("lighting density scaled by operating hours", "lighting density hours"),
    "hot_water": ("domestic hot water rate scaling", "domestic_hot_water hot-water rate hot water"),
    "shortlist": ("how many rows meet the shortlist rule given in the context; configurations not buildings", "shortlist"),
    "hvac_bound": ("effect of adding an upper HVAC bound of 4 as a cleanup rule", "hvac bound upper hvac bound of 4"),
    "rounding_eui": ("does rounding EUI to two decimals before sorting change the 36th record", "rounds eui two decimals before sorting"),
    "historical_only": ("historical weather only or renewable energy usage = no subsets", "historical weather only renewable_energy_usage=no"),
}

CAPS["enbphase"] = {
    "two_value_means": ("compare mean of a response for two values of one variable with the other variables fixed; is it a matched comparison", "compare mean average goes from versus change"),
    "extreme_in_group": ("smallest or largest response, hypothetical score, which orientation or setting gives the lowest value, ties", "smallest lowest minimise score which orientation include ties"),
    "alpha_tie": ("tie-break with a weighting alpha between two responses", "alpha tie"),
    "matched_group": ("hold every feature except one fixed: matched group", "hold every feature except x6 matched group"),
    "orientation_codes": ("which orientation codes appear", "orientation codes which orientation codes"),
    "distribution_pairs": ("distinct pairs of glazing area and distribution codes", "x7 values and x8 distinct pairs 24 pairs distribution code"),
    "templates": ("group records by the five geometric features: distinct building templates", "group records by the five distinct templates geometric features"),
    "compactness": ("how many different X2 values per compactness value; can compactness be varied alone", "each compactness value"),
    "identity": ("identity X2 = X3 + 2 or percentage relations between area fields", "x2 = x3 + 2 identity percentage of x2 x3 + x4"),
    "annual_sum": ("sum all 768 loads: annual heating consumption", "sum all 768 annual heating consumption"),
    "y1_vs_y2": ("how often is heating load larger than cooling load", "larger than y2 y1 larger y1 > y2"),
    "units": ("what unit are the loads in (kWh per square metre, annual)", "kwh per square unit annual kwh"),
    "blank_cells": ("blank rows or extra columns beyond the data range A2:J769", "missing a2:j769 blank rows columns k"),
    "which_sheet": ("which worksheet holds the data, nonempty samples and data columns", "which worksheet nonempty samples data columns sheet extent"),
    "join_csv": ("join the workbook with the CSV; exact replacement", "join them all eight features exact replacement"),
    "pareto": ("Pareto front of heating and cooling loads", "pareto"),
}

CAPS["stats19phase"] = {
    "revisions": ("historical revisions file: change rows and what they say", "historical revisions change rows revisions csv"),
    "vehicle_type_9": ("vehicle_type 9 meaning, grid coordinate cautions", "vehicle_type 9 grid coordinate two cautions"),
    "scope_uk": ("do these files cover Northern Ireland, damage-only or all road incidents", "northern ireland damage-only all road incidents"),
    "bus_coach": ("number of collisions and vehicles involving a bus or coach in an area", "bus coach how many collisions bus incident count vehicle count"),
    "pedestrians": ("pedestrian casualties or collisions, collision-level versus vehicle-linked counts", "pedestrian"),
    "passengers": ("passenger casualties; per passenger journey risk or rank routes by danger", "passenger per passenger journey most dangerous rank routes"),
    "e_scooter": ("e-scooter vehicle flags and casualty_type 23 labels", "e-scooter casualty_type 23"),
    "adjusted_serious": ("adjusted versus recorded serious injury counts for a police force, injury-based severity, shares", "serious adjust injury-based severity thames valley hampshire"),
    "fatal": ("fatal casualties or collisions", "fatal"),
    "describe_adjusted": ("how to describe the adjusted figures; which has greater reporting-system uncertainty", "how should we describe the adjusted greater uncertainty which of those two"),
    "under16": ("casualties under 16, missing ages, zero counts, school-time windows in West Midlands", "under 16 child school west midlands"),
    "weekday_windows": ("collisions in weekday time windows, percentage of the total", "windows weekday percentage"),
    "clock_change": ("Sunday 30 March 2025 clock change and the dates in day-first format", "sunday 30 march 03/04/2025 04/03/2025 clock"),
    "day_of_week": ("day_of_week code versus the calendar date: do they disagree", "day_of_week calendar date disagree"),
}

CAPS["montrealphase"] = {
    "blank_dhp": ("are there blank DHP values; do all trees have a positive diameter", "no blank dhp positive diameter"),
    "history_join": ("can the diameter history be joined; is the Latin species name enough", "join from diameter history latin species name enough"),
    "coverage_outremont": ("coverage table lists a borough that has no file", "coverage table says outremont no outremont file"),
    "distinct_species": ("number of distinct ESSENCE_LATIN values", "distinct essence_latin sans remplacement"),
    "coords_xy": ("COORD_X and COORD_Y as longitude/latitude; latitude/longitude fields", "coord_x and coord_y as longitude latitude/longitude fields"),
    "street_split": ("how many street trees versus off-street trees, per borough", "street trees and how many are off-street street-versus-off-street split"),
    "decode": ("rows that will not decode, encoding problems", "will not decode 11,00"),
    "row_boroughs": ("how many rows and how many distinct boroughs", "how many rows do we have, and how many distinct arrond"),
    "missing_measurements": ("missing measurements in Montréal trees", "missing measurements in montr"),
    "borough_bizard": ("a named borough or island (Bizard) in the data", "bizard"),
    "every_tree": ("does the file cover every tree in Montréal (public vs people's gardens)", "every tree in montr people's gardens"),
    "h_and_r": ("meaning of the H and R values; reading H as a height", "explain h and r read h as a height"),
    "nearest_bus": ("nearest bus stop; things the data cannot answer", "nearest bus stop"),
    "blank_nonpositive": ("blank diameters and values at or below zero", "blank diameters and values at or below zero"),
    "identifier_pairs": ("do inv_type and emp_no identify one row; identifier pairs in the history", "inv_type and emp_no identify one row more identifier pairs in the history"),
    "history_rows": ("why the history file has many more rows; history measurements with DHP", "history file has a lot more rows history measurements have a dhp"),
    "dhp_height": ("is DHP the height of the tree", "is dhp the height"),
    "lasalle": ("Lasalle and Saint-Laurent boroughs", "lasalle and saint-laurent"),
    "anjou": ("Anjou borough", "anjou"),
    "date_releve": ("DATE_RELEVE as planting date", "date_releve as the planting date"),
}

CAPS["dccphase"] = {
    "legacy_2008": ("legacy Civic Offices energy table: full 2008 column and totals", "full 2008 column 2008"),
    "legacy_recompute": ("recomputing a yearly total by adding months and comparing with the totals row", "2010 total by adding recomputed total agree with the totals row"),
    "peak_month": ("highest monthly entry or peak month", "highest monthly entry peak month"),
    "co2_units": ("convert to tonnes of CO2", "tonnes of co2 into tonnes"),
    "partial_year": ("which year columns are populated or blank, full-year versus part-year", "2011 column populated blank full-year"),
    "jan_to_apr": ("the first four months January through April", "january through april"),
    "geojson": ("GeoJSON file of display energy certificates: null geometries, features", "geojson"),
    "kgco2": ("a kgCO2 indicator value such as 100.91", "100.91 kgco2 indicator"),
    "no_previous": ("rating with no previous rating", "no previous rating"),
    "weighted_average": ("simple building average versus floor-area-weighted average", "simple building average floor-area-weighted"),
    "gone_up": ("which buildings' annualised energy proxy has gone up since an earlier certificate", "gone up since the 2023 heating-plus-electricity annualised proxy every listed row"),
    "ten_percent": ("10 % reduction scenario and largest annualised reduction", "10% largest annualised reduction"),
    "coolock": ("a named area (Coolock) buildings", "coolock"),
    "per_year": ("how many buildings are listed in each year", "how many buildings are listed in each year"),
    "valid_until": ("Valid Until date serial number conversion", "46173 valid until"),
    "civic_offices": ("Civic Offices between two years", "civic offices between 2022 and 2025"),
    "central_library": ("Central Library certificates", "central library"),
    "fire_station": ("fire station join on ID across files", "fire station joined these files on id"),
}

CAPS["grdfphase"] = {
    "p011": ("apply the P011 profile ratio to a customer's monthly consumption", "p011"),
    "future_month": ("a month that is not in the data (July 2026)", "july 2026"),
    "reference_climate": ("change of reference climate period (1991)", "reference climate change the reference 1991"),
    "per_delivery_point": ("consumption per delivery point in a region (Île-de-France, Bretagne)", "per delivery point île-de-france bretagne"),
    "same_rate": ("did a series change at the same rate as the total", "change at the same rate same rate as total"),
    "year_correction": ("over a whole year: corrected consumption as a percentage of raw", "over 2024 as a whole percentage of raw"),
    "january_2024": ("figures for January 2024", "january 2024"),
    "biggest_correction": ("the biggest published climate correction month", "biggest published climate correction"),
    "roll_up": ("roll up all twelve months", "roll up all twelve months"),
}

CAPS["toulousephase"] = {
    "hypothetical_net": ("hypothetical new total after planting and removing a given number of trees against a benchmark", "12,000 plantings 350 removals"),
    "totals": ("total plantings and total removals over the whole table", "total plantings, total removals"),
    "cumulative_column": ("every cumulative column entry; a single published figure", "every cumulative column entry single published figure"),
    "up_between": ("did the total go up between two years", "go up between the 2023 and 2025"),
    "extra_target": ("100,000 net additional trees target", "100,000 net additional"),
    "negative_removals": ("tree figures for 2024 where removals are negative", "2024 tree figures removals are negative"),
}

CAPS["sncfphase"] = {
    "copy_check": ("is the passenger-station CSV a one-to-one copy of the XML stop places", "one-to-one copy"),
    "equipment_1013": ("a named equipment identifier (ASC.PMR 1013 ASA5)", "asc.pmr 1013 asa5 1013"),
    "massiac": ("a named station (Massiac) and its lifts", "massiac"),
    "equipment_growth": ("equipment total grew, which IDs were added or removed between editions", "equipment total grew ids were added"),
    "wheelchair": ("wheelchair access flags and a step-free route", "wheelchairaccess step-free route"),
}

CAPS["desnzphase"] = {
    "median_detached": ("exact median gas consumption for detached versus purpose-built flats", "exact median for detached"),
    "mean_vs_median": ("mean versus median typical consumption", "mean and median typical"),
    "detached_vs_flat": ("how much more gas the detached group uses on average than purpose-built", "detached-house group use on average than purpose-built"),
    "twh": ("how much gas consumption in TWh", "how much gas consumption in twh"),
    "eighty_detached": ("a hypothetical number of detached properties", "80 detached"),
    "dates": ("calendar-year 2024 meaning and the dates the gas data cover", "calendar-year 2024 what dates do the gas"),
    "bands": ("property counts in consumption bands such as 201 to 250 or over 200", "201 and 250 over 200"),
    "sample_size": ("electricity sample is bigger than gas", "electricity sample is bigger"),
    "scotland_detached": ("Scotland detached figures", "scotland detached"),
    "sample_total": ("sample total looks too large", "sample total looks too large"),
    "rounding": ("long decimal precision and rounding rules", "long decimal precision rounding rule"),
    "up_to_100m": ("floor area band up to 100 m2", "up to 100 m"),
}
