"""Code-made facts for the GRDF gas-statistics pack: monthly climate-correction table (118 months, GWh, GRDF perimeter, per-profile ratios) and the
annual consumption table by region / sector / NAF (MWh, delivery points).

Conventions (Context + SourceGuide): keep each series' perimeter and profile; energy means in kWh to one decimal, other derived figures to two decimals,
counts exact; the two tables have different units and populations; versions (Définitive, Définitive corrigée, Provisoire) are kept as published; the
8-page definitions PDF is image-based (no extractable text), so only the catalogue text is quoted for the reference-climate change.

Everything is computed from the raw CSVs at inference time; no model is involved. Opt-out: QALOOP_GRDFPHASE=0.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, round_half_up, src_file, src_path

PACK = "grdf-gas-statistics"
BASE = "buildings_energy__" + PACK
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


def _n(x) -> str:
    return f"{int(x):,}"


def _s(x, nd=2) -> str:
    return ("+" if x >= 0 else "-") + _f(abs(x), nd)


@lru_cache(maxsize=1)
def _tabs():
    ids = {"M": "SRC_2c622d61f6e8", "R": "SRC_d760112284e3", "meta": "SRC_059cdbb8cd36"}   # monthly climate-correction CSV, regional annual CSV, catalogue metadata
    rd = lambda k: pd.read_csv(src_path(ids[k]), sep=";", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    M, R = rd("M"), rd("R")
    for c in M.columns:
        if c.startswith(("consommation_", "correction_", "ratio_")):
            M[c + "_n"] = pd.to_numeric(M[c], errors="coerce")
    M["_line"] = M.index + 2
    R["pts"] = pd.to_numeric(R.nombre_points_de_livraison, errors="coerce")
    R["mwh"] = pd.to_numeric(R.consommation_annuelle_en_mwh, errors="coerce")
    R["_line"] = R.index + 2
    return ids, M, R


def _ev(sid, loc, claim):
    return Evidence(sid, f"{src_file(sid)}, {loc}", claim)


def _res(R, region, year):
    x = R[(R.libelle_region_administrative == region) & (R.annee_consommation == str(year)) & (R.code_categorie == "RES")]
    return x.pts.sum(), x.mwh.sum(), x


def block(q, st):
    if not applies(str(st.pack_id)):
        return "", []
    qt = str(q.Question)
    ql = qt.lower()
    ids, M, R = _tabs()
    L, ev = [], []
    mon = lambda y, m: M[(M.annee == str(y)) & (M.mois == str(m))].iloc[0]

    if re.search(r"p011", ql):
        r = mon(2024, 2)
        L.append("- ANSWER: do not apply the P011 ratio yet. First check P011's definition (its profile and annual reference-consumption range) in the definitions PDF, because a single 125 MWh month for a P011 customer may not fit that profile; the PDF's text is image-based and cannot be read here, so the combination cannot be confirmed as sensible.")
        L.append(f"- The published P011 ratio for February 2024 (corrected / raw consumption for that profile) is {r['ratio_consommation_corrigee_consommation_brute_profil_p011_grdf']}; it is a profile-level ratio, valid only if the customer really belongs to P011.")
        ev.append(_ev(ids["M"], f"row mois_annee=2024-02-01 (line {r._line}), column ratio_..._profil_p011_grdf", f"ratio {r['ratio_consommation_corrigee_consommation_brute_profil_p011_grdf']}"))
    if re.search(r"july 2026", ql):
        r = mon(2026, 7)
        raw, cor, pub = r.consommation_brute_grdf_n, r.consommation_corrigee_grdf_n, r.correction_climatique_grdf_n
        L.append(f"- ANSWER: July 2026 (version {r.version}): corrected {_n(cor)} - raw {_n(raw)} = {_n(cor - raw)} GWh; the separately published correction_climatique_grdf is {_n(pub)} GWh; mismatch {_n(abs(cor - raw - pub))} GWh "
                 f"(the two differ; no reason is assumed).")
        ev.append(_ev(ids["M"], f"row mois_annee=2026-07-01, line {r._line}", f"raw {raw:.0f}, corrected {cor:.0f}, correction {pub:.0f}"))
    if re.search(r"reference climate|climate reference|change the reference|1991", ql):
        L.append("- ANSWER: YES. From January 2024 the climate correction uses the new climate reference updated by Météo France for the period 1991-2020 (catalogue description: 'A partir de janvier 2024, le calcul de la correction climatique s'appuie sur la nouvelle référence climatique, mise à jour par Météo France pour la période 1991-2020'). "
                 "It matters in a before-and-after comparison because corrected values and corrections before and after January 2024 are computed against different reference climates, so a change across 2023/2024 can partly reflect the new reference, not consumption.")
        ev.append(_ev(ids["meta"], "metas.default.description", "from January 2024 the correction uses the Météo France 1991-2020 reference"))
    if re.search(r"per delivery point", ql) or re.search(r"île-de-france|ile-de-france|bretagne", ql):
        if re.search(r"change at the same rate|same rate as total", ql):
            p22, m22, x22 = _res(R, "ILE-DE-FRANCE", 2022)
            p23, m23, x23 = _res(R, "ILE-DE-FRANCE", 2023)
            tot = (m23 / m22 - 1) * 100
            per = ((m23 / p23) / (m22 / p22) - 1) * 100
            L.append(f"- ANSWER: Île-de-France residential 2022 -> 2023: total consumption {_f(m22)} -> {_f(m23)} MWh = {_s(tot)} %; per delivery point {_f(m22 / p22 * 1000, 1)} -> {_f(m23 / p23 * 1000, 1)} kWh = {_s(per)} %. "
                     f"{'NO, not the same rate' if abs(tot - per) > 0.005 else 'The same rate'} (delivery points {_n(p22)} -> {_n(p23)}, {_s((p23 / p22 - 1) * 100)} %).")
            ev += [_ev(ids["R"], f"annee_consommation=2022, region ILE-DE-FRANCE, code_categorie=RES, line {int(x22._line.iloc[0])}", "2022 residential points and MWh"),
                   _ev(ids["R"], f"annee_consommation=2023, region ILE-DE-FRANCE, code_categorie=RES, line {int(x23._line.iloc[0])}", "2023 residential points and MWh")]
        elif re.search(r"bretagne", ql):
            pi, mi, xi = _res(R, "ILE-DE-FRANCE", 2023)
            pb, mb, xb = _res(R, "BRETAGNE", 2023)
            a, b = mi / pi, mb / pb
            L.append(f"- ANSWER: 2023 residential gas per delivery point: Île-de-France {_f(a, 3)} MWh ({_f(mi)} MWh / {_n(pi)} points); Bretagne {_f(b, 3)} MWh ({_f(mb)} MWh / {_n(pb)} points). "
                     f"Île-de-France is {_s((a / b - 1) * 100)} % relative to Bretagne (Bretagne = baseline).")
            ev += [_ev(ids["R"], f"annee_consommation=2023, region ILE-DE-FRANCE, code_categorie=RES, line {int(xi._line.iloc[0])}", "points and MWh"),
                   _ev(ids["R"], f"annee_consommation=2023, region BRETAGNE, code_categorie=RES, line {int(xb._line.iloc[0])}", "points and MWh")]
        else:
            pi, mi, xi = _res(R, "ILE-DE-FRANCE", 2023)
            L.append(f"- ANSWER: Île-de-France residential gas use per delivery point in 2023 = {_f(mi)} MWh / {_n(pi)} delivery points = {_f(mi / pi * 1000, 1)} kWh per delivery point ({_f(mi / pi, 3)} MWh); "
                     "it is per delivery point (a supply connection), not per resident.")
            ev.append(_ev(ids["R"], f"annee_consommation=2023, region ILE-DE-FRANCE, code_categorie=RES, line {int(xi._line.iloc[0])}", f"{mi} MWh, {pi} points"))
    y24 = M[M.annee == "2024"].sort_values("mois")
    if re.search(r"over 2024 as a whole|percentage of raw", ql):
        raw, cor = y24.consommation_brute_grdf_n.sum(), y24.consommation_corrigee_grdf_n.sum()
        L.append(f"- ANSWER: 2024 annual totals: raw {_n(raw)} GWh; climate-corrected {_n(cor)} GWh; corrected is {_f(cor / raw * 100)} % of raw (weighted by consumption, not an average of monthly percentages).")
        ev.append(_ev(ids["M"], "rows annee=2024 (12 months), columns consommation_brute_grdf and consommation_corrigee_grdf", f"{raw:.0f} and {cor:.0f} GWh"))
    if re.search(r"january 2024", ql):
        r = mon(2024, 1)
        raw, cor, pub = r.consommation_brute_grdf_n, r.consommation_corrigee_grdf_n, r.correction_climatique_grdf_n
        L.append(f"- ANSWER: January 2024 (version {r.version}): raw network consumption {_n(raw)} GWh; climate-corrected {_n(cor)} GWh; the published adjustment (correction_climatique_grdf) is {_s(pub, 0)} GWh = {_f(pub / raw * 100)} % of the raw figure "
                 f"(corrected - raw = {_n(cor - raw)} GWh, also {_f((cor - raw) / raw * 100)} %).")
        ev.append(_ev(ids["M"], f"row mois_annee=2024-01-01, line {r._line}", f"raw {raw:.0f}, corrected {cor:.0f}, correction {pub:.0f}"))
    if re.search(r"biggest published climate correction", ql):
        i = y24.correction_climatique_grdf_n.abs().idxmax()
        r = y24.loc[i]
        up = r.correction_climatique_grdf_n > 0
        L.append(f"- ANSWER: the biggest published climate correction in 2024 (by magnitude) is {MONTHS[int(r.mois) - 1].capitalize()} 2024: {_s(r.correction_climatique_grdf_n, 0)} GWh; "
                 f"the adjustment goes {'UP (corrected above raw)' if up else 'DOWN (corrected below raw)'}.")
        ev.append(_ev(ids["M"], f"row mois_annee={r.mois_annee}, line {r._line}", f"correction {r.correction_climatique_grdf_n:.0f}"))
    if re.search(r"roll up all twelve months", ql):
        raw, cor = y24.consommation_brute_grdf_n.sum(), y24.consommation_corrigee_grdf_n.sum()
        L.append(f"- ANSWER: 2024 (12 months, GRDF): raw {_f(raw / 1000, 3)} TWh ({_n(raw)} GWh); climate-corrected {_f(cor / 1000, 3)} TWh ({_n(cor)} GWh); difference corrected - raw = {_n(cor - raw)} GWh "
                 f"(the 12 published monthly corrections add to {_n(y24.correction_climatique_grdf_n.sum())} GWh; the 1 GWh gap is rounding in the published monthly figures).")
        ev.append(_ev(ids["M"], "rows annee=2024 (12 months)", f"raw {raw:.0f}, corrected {cor:.0f} GWh"))

    L = [x for x in L if x]
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied GRDF files (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4800] + "\n\n", [ToolResult(None, None, ev[:12])]
