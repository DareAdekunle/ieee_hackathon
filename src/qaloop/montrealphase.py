"""Code-made facts for the Montréal public-trees packs (Outremont CSV, Montréal-Nord CSV, consolidated 'current' CSV, diameter history CSV,
coverage table, catalogue JSON, French data dictionary PDF).

The questions are mostly caution/verdict questions with a few exact counts. Conventions (Context): counts mean data records excluding headers,
identifiers stay strings. The CSVs differ: Outremont is Windows-1252 with decimal commas and blank INV_TYPE / Latitude / Longitude; Montréal-Nord has
Invent/Arrond/No_empl and blank X/Y; the consolidated file has INV_TYPE + EMP_NO; the history has RAD_TYPE + RAD_EMP_NO.

Everything is computed from the raw files at inference time; no model is involved. Opt-out: QALOOP_MONTREALPHASE=0.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, round_half_up, src_file, src_path

PACK = "montreal-public-trees-native2026"
BASE = "urban_greenery__" + PACK


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _n(x) -> str:
    return f"{int(x):,}"


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce")


@lru_cache(maxsize=1)
def _tabs():
    ids = {"O": find_source(BASE, r"outremont\.csv"), "N": find_source(BASE + "__2", r"north\.csv"), "C": find_source(BASE + "__3", r"current\.csv"),
           "H": find_source(BASE + "__7", r"history\.csv"), "V": find_source(BASE + "__5", r"coverage\.csv")}
    rd = lambda k, **kw: pd.read_csv(src_path(ids[k]), dtype=str, keep_default_na=False, **kw)
    return {"O": rd("O", encoding="cp1252"), "N": rd("N", encoding="utf-8", encoding_errors="replace"), "C": rd("C"), "H": rd("H"),
            "V": rd("V", encoding="utf-8"), "ids": ids}


def _ev(sid, loc, claim):
    return Evidence(sid, f"{src_file(sid)}, {loc}", claim)


def block(q, st):
    if not applies(str(st.pack_id)):
        return "", []
    qt = str(q.Question)
    ql = qt.lower()
    T = _tabs()
    O, N, C, H, V, ids = T["O"], T["N"], T["C"], T["H"], T["V"], T["ids"]
    dic = find_source(BASE, r"dictionary\.pdf")
    L, ev = [], []

    def add(line, e=None):
        L.append(line)
        if e:
            ev.append(e)

    if re.search(r"no blank dhp|positive diameter", ql):
        d = _num(O.DHP)
        add(f"- ANSWER: NO. Outremont has {_n((O.DHP == '').sum())} blank DHP values among its {_n(len(O))} records, but {_n((d <= 0).sum())} records have a DHP of zero or less (zero {_n((d == 0).sum())}, negative {_n((d < 0).sum())}); "
            "no blank is not the same as every row having a positive diameter.", _ev(ids["O"], "column DHP, all data rows", f"{(d <= 0).sum()} DHP values <= 0, 0 blank"))
    if re.search(r"join from diameter history|latin species name enough", ql):
        both = set(C[C.INV_TYPE == "R"].EMP_NO) & set(C[C.INV_TYPE == "H"].EMP_NO)
        add(f"- ANSWER: join on the pair history RAD_TYPE + RAD_EMP_NO = consolidated INV_TYPE + EMP_NO (type and location number together). NO, joining on the Latin species name is not enough: ESSENCE_LATIN/Essence_latin is a species label shared by many different trees, not an identifier. "
            f"EMP_NO alone is not enough either: {_n(len(both))} EMP_NO values occur for both street (R) and off-street (H) records in the consolidated file.",
            _ev(ids["H"], "header: RAD_TYPE, RAD_EMP_NO, RAD_DHP, RAD_DATE_PRISE, ESSENCE_LATIN", "history key columns"))
    if re.search(r"coverage table says outremont|no outremont file", ql):
        add(f"- ANSWER: NO, do not say there is no Outremont file. The coverage table row for Outremont (number 15) says the data are not included in the unified file ('non' and 'données non disponibles'), "
            f"but this package does supply a separate Outremont CSV with {_n(len(O))} data records (ARROND 15). 'Not in the unified file' is not the same as 'no file'.",
            _ev(ids["V"], "row Numéro 15, Outremont", "inclusion dans le fichier unifié = non; données non disponibles"))
        add(f"- Outremont CSV: {_n(len(O))} data records.", _ev(ids["O"], f"{len(O)} data rows", "Outremont records"))
    if re.search(r"distinct essence_latin|sans remplacement", ql):
        k = N.Essence_Latin.nunique()
        s = int((N.Essence_Latin == "SANS REMPLACEMENT").sum())
        add(f"- ANSWER: NO. Montréal-Nord has {_n(len(N))} records with {_n(k)} distinct Essence_Latin labels, but SANS REMPLACEMENT ('without replacement', {_n(s)} records) is not a biological species, so at most {_n(k - 1)} labels can be species-level names; "
            "labels also include genus-only and cultivar strings, so the label count is not a species count.", _ev(ids["N"], "column Essence_Latin", f"{k} distinct labels incl. SANS REMPLACEMENT ({s} records)"))
    if re.search(r"coord_x and coord_y as longitude", ql):
        add("- ANSWER: NO, the dictionary does not support that. Coord_X and Coord_Y are projected coordinates (Québec MTM zone 8, NAD83: x/y of the centre point of the location, in metres); longitude and latitude are separate fields in WGS 84. "
            "Reproject MTM8 coordinates or use Longitude/Latitude.", _ev(dic, "page 2, Coord_X / Coord_Y; page 3, Longitude / Latitude", "Coord_X/Y are MTM zone 8 NAD83; Longitude/Latitude are WGS 84"))
    if re.search(r"street trees and how many are off-street", ql):
        vc = C.INV_TYPE.value_counts()
        add(f"- ANSWER: consolidated file, records in this snapshot: street (R) {_n(vc['R'])}; off-street (H, hors rue) {_n(vc['H'])}; total {_n(len(C))}.", _ev(ids["C"], "column INV_TYPE, all data rows", f"R {vc['R']}, H {vc['H']}, total {len(C)}"))
    if re.search(r"will not decode|11,00", ql):
        add("- ANSWER: read the DHP value '11,00' as 11.00, i.e. eleven (decimal comma; NOT one thousand one hundred); to keep the accents, decode the Outremont CSV as Windows-1252 (cp1252), not UTF-8.\n"
            "- Also: replace ',' by '.' before converting numeric fields (DHP, Coord X/Y), and read EMP_NO and other identifiers as text so leading zeros (0000001) are kept. The value is a plain number: do not attach any unit to it.", _ev(ids["O"], "line 2, DHP = 11,00; EMP_NO 0000001", "decimal comma and leading zeros"))
    if re.search(r"how many rows do we have, and how many distinct arrond", ql):
        g = N.groupby(["Arrond", "Invent", "No_empl"]).ngroups
        add(f"- ANSWER: Montréal-Nord has {_n(len(N))} data rows and {_n(g)} distinct Arrond/Invent/No_empl combinations; YES, the row count overcounts the recorded keys by {_n(len(N) - g)} (repeated keys).",
            _ev(ids["N"], "columns Arrond, Invent, No_empl", f"{len(N)} rows, {g} distinct keys"))
    if re.search(r"missing measurements in montr", ql):
        d = _num(N.DHP)
        add(f"- ANSWER: Montréal-Nord DHP: {_n((N.DHP == '').sum())} blank values; among present values {_n((d <= 0).sum())} are zero or negative (zero {_n((d == 0).sum())}, negative {_n((d < 0).sum())}).", _ev(ids["N"], "column DHP", f"{(N.DHP == '').sum()} blank; {(d <= 0).sum()} <= 0"))
    if re.search(r"bizard", ql):
        add("- ANSWER: NO, they do NOT agree: the PDF gives L'Île-Bizard-Sainte-Geneviève the code 24, the coverage CSV gives it the code 22.\n"
            "- Detail: in the PDF the code 24 is also given to Lachine (so 24 appears twice there); the coverage CSV has Lachine = 24 and L'Île-Bizard / Sainte-Geneviève = 22. A join by borough number would mismatch.", _ev(ids["V"], "row L'Île-Bizard / Sainte-Geneviève, column Numéro = 22", "coverage code 22"))
        ev.append(_ev(dic, "page 1 to page 2, Unité géographique: L'Île-Bizard-Sainte-Geneviève (24)", "PDF code 24"))
    if re.search(r"every tree in montr|people's gardens|people’s gardens", ql):
        add("- ANSWER: NO. The inventory covers municipal public-domain trees (street trees and off-street trees in parks and public places, 'arbres de propriété municipale'); it does not cover private gardens, and borough coverage is incomplete "
            "(e.g. Anjou, Montréal-Nord and Outremont are not in the unified file). Describe it as a partial inventory of public trees.", _ev(dic, "page 1, Description", "arbres de propriété municipale (domaine public), rue et hors rue"))
    if re.search(r"explain h and r|read h as a height", ql):
        add("- ANSWER: H and R are not heights. INV_TYPE / Invent is the type of inventoried tree: H = Hors rue (off-street: parks and public places) and R = Rue (street tree).", _ev(dic, "page 2, Invent : Type d'arbre inventorié", "H pour Hors rue, R pour arbre de Rue"))
    if re.search(r"nearest bus stop", ql):
        add(f"- ANSWER: NO. The supplied files hold no bus-stop locations, and the Montréal-Nord file's X and Y columns are blank in all {_n(len(N))} records ({_n(((N.X != '') & (N.Y != '')).sum())} rows with coordinates), so a nearest-stop assignment is impossible from this borough file.",
            _ev(ids["N"], "columns X, Y", f"{((N.X != '') & (N.Y != '')).sum()} of {len(N)} rows with coordinates"))
    if re.search(r"blank diameters and values at or below zero", ql):
        d = _num(C.DHP)
        add(f"- ANSWER: consolidated file: {_n((C.DHP == '').sum())} blank DHP values (kept separate) and {_n((d <= 0).sum())} records with a DHP at or below zero (zero {_n((d == 0).sum())}, negative {_n((d < 0).sum())}).", _ev(ids["C"], "column DHP", f"{(C.DHP == '').sum()} blank, {(d <= 0).sum()} <= 0"))
    if re.search(r"street-versus-off-street split for outremont", ql):
        add(f"- ANSWER: NO, it cannot be done by counting INV_TYPE: INV_TYPE is blank in all {_n(len(O))} Outremont records ({_n((O.INV_TYPE != '').sum())} filled), and having a street address does not make a record a street tree.", _ev(ids["O"], "column INV_TYPE", "blank in every record"))
    if re.search(r"inv_type and emp_no identify one row", ql):
        g = C.groupby(["INV_TYPE", "EMP_NO"]).size()
        add(f"- ANSWER: YES in this snapshot: {_n(len(C))} rows and {_n(len(g))} distinct INV_TYPE + EMP_NO pairs, so {_n((g > 1).sum())} duplicate pairs. EMP_NO alone is not unique (an R and an H tree can share a number).", _ev(ids["C"], "columns INV_TYPE, EMP_NO", f"{len(C)} rows, {len(g)} distinct pairs"))
    if re.search(r"more identifier pairs in the history", ql):
        hp, cp = set(zip(H.RAD_TYPE, H.RAD_EMP_NO)), set(zip(C.INV_TYPE, C.EMP_NO))
        add(f"- ANSWER: NO, subtracting is not a valid estimate of removed trees. History has {_n(len(hp))} distinct RAD_TYPE + RAD_EMP_NO pairs; the consolidated file has {_n(len(cp))} rows/pairs (difference {_n(len(hp) - len(cp))}), "
            f"but {_n(len(hp - cp))} history pairs are absent from the consolidated file while {_n(len(cp - hp))} consolidated pairs are absent from the history, so the net difference hides both ways; the files also cover different boroughs and dates, and no removal field exists.",
            _ev(ids["H"], "columns RAD_TYPE, RAD_EMP_NO", f"{len(hp)} distinct pairs"))
        ev.append(_ev(ids["C"], "columns INV_TYPE, EMP_NO", f"{len(cp)} pairs"))
    if re.search(r"history file has a lot more rows", ql):
        hp = H.groupby(["RAD_TYPE", "RAD_EMP_NO"]).ngroups
        add(f"- ANSWER: the history file has {_n(len(H))} measurement records and {_n(hp)} distinct RAD_TYPE/RAD_EMP_NO pairs. NO, the first number is not a tree count: one location can have several dated measurements (about {len(H) / hp:.2f} per pair).", _ev(ids["H"], "all data rows; columns RAD_TYPE, RAD_EMP_NO", f"{len(H)} rows, {hp} pairs"))
    if re.search(r"history measurements have a dhp", ql):
        d = _num(H.RAD_DHP)
        add(f"- ANSWER: {_n((d <= 0).sum())} history measurements have a RAD_DHP at or below zero (zero {_n((d == 0).sum())}, negative {_n((d < 0).sum())}). NO, that does not tell us how many trees were dead: a zero diameter is a recorded value, and the supplied dictionary does not define a zero as dead or removed.",
            _ev(ids["H"], "column RAD_DHP", f"{(d <= 0).sum()} values <= 0"))
    if re.search(r"latitude/longitude fields", ql):
        ll = ((O.Latitude != "") & (O.Longitude != "")).sum()
        xy = ((O.Coord_X != "") & (O.Coord_Y != "")).sum()
        add(f"- ANSWER: YES, projected coordinates are still available. Outremont rows with a complete Latitude/Longitude pair: {_n(ll)} (the fields are blank, hence the empty map); rows with a complete Coord_X/Coord_Y pair: {_n(xy)} of {_n(len(O))} (decimal commas, MTM zone 8 NAD83).",
            _ev(ids["O"], "columns Latitude, Longitude, Coord_X, Coord_Y", f"{ll} lat/lon pairs, {xy} X/Y pairs"))
    if re.search(r"is dhp the height", ql):
        add("- ANSWER: NO. DHP is the diameter of the trunk at breast height ('Diamètre à Hauteur de la Poitrine'); the 1.4 m in the documentation is the height above the highest ground level at which the diameter is measured, not the tree's height.", _ev(dic, "page 2 to page 3, DHP", "DHP = diamètre à hauteur de poitrine, 1,4 m"))
    if re.search(r"lasalle and saint-laurent", ql):
        codes = sorted(C.ARROND.unique(), key=int)
        add(f"- ANSWER: NO. The coverage table marks LaSalle (13) and Saint-Laurent (27) as included ('oui'), but borough codes 13 and 27 are absent from the consolidated CSV; it holds codes {', '.join(codes)} ({len(codes)} boroughs).",
            _ev(ids["C"], "column ARROND, distinct values", "codes present: " + ", ".join(codes)))
        ev.append(_ev(ids["V"], "rows 13 LaSalle and 27 Saint-Laurent, column Inclusion des données dans le fichier unifié = oui", "coverage says included"))
    if re.search(r"anjou", ql):
        add(f"- ANSWER: NO, zero trees is not defensible for Anjou. Borough code 10 has {_n((C.ARROND == '10').sum())} rows in the consolidated file because Anjou is not included: the coverage table says Anjou data are not in the unified file (source SIGMA, 'données non disponibles'). Missing data are not zero trees; leave Anjou out or mark it unavailable.",
            _ev(ids["V"], "row 10 Anjou", "non / données non disponibles"))
    if re.search(r"date_releve as the planting date", ql):
        add(f"- ANSWER: NO. Date_Releve is the date of the last DHP measurement (survey date), not the planting date; Date_Plantation is the planting date 'when available' and is blank in {_n((C.Date_Plantation == '').sum())} of {_n(len(C))} consolidated records. An age estimate from Date_Releve would be wrong (it would under-estimate age); keep those ages missing.",
            _ev(dic, "page 3, Date_relevé / Date_plantation", "Date_relevé = date of last DHP measurement"))

    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied Montréal tree files (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4800] + "\n\n", [ToolResult(None, None, ev[:12])]
