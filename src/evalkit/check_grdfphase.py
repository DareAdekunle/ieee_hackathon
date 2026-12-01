"""Independent checks of `qaloop.grdfphase` (evaluation only; never used to train or tune a model).

The CSVs are read with the `csv` module (no pandas); every figure is recomputed with plain loops and Decimal rounding.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_grdfphase
"""
from __future__ import annotations

import csv
import re
import sys
import types

from citytools.core import src_path

PACK = "buildings_energy__grdf-gas-statistics"


def _csv(sid):
    with open(src_path(sid), newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def _facts(question):
    from qaloop import grdfphase
    q = types.SimpleNamespace(Question=question, Context="", pack_id=PACK)
    return grdfphase.block(q, types.SimpleNamespace(pack_id=PACK))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:700]}")
    return float(m.group(1).replace(",", ""))


def run():
    M = _csv("SRC_2c622d61f6e8")
    R = _csv("SRC_d760112284e3")
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    row = lambda y, m: [r for r in M if r["annee"] == str(y) and r["mois"] == str(m)][0]
    res = lambda reg, y: [(float(r["nombre_points_de_livraison"]), float(r["consommation_annuelle_en_mwh"])) for r in R
                          if r["libelle_region_administrative"] == reg and r["annee_consommation"] == str(y) and r["code_categorie"] == "RES"]
    t = _facts("Can you reconcile the July 2026 row for me? Subtract raw consumption from corrected consumption, then compare that with the separately published correction.")
    j = row(2026, 7)
    check("Jul 2026 diff", _num(t, r"= ([\d,]+) GWh; the separately"), int(j["consommation_corrigee_grdf"]) - int(j["consommation_brute_grdf"]), 0)
    check("Jul 2026 published", _num(t, r"correction_climatique_grdf is ([\d,]+) GWh"), int(j["correction_climatique_grdf"]), 0)
    t = _facts("What was residential gas use per delivery point in Île-de-France in 2023, in kWh? Please show the consumption total and point count you divided.")
    (p, m), = res("ILE-DE-FRANCE", 2023)
    check("IdF 2023 MWh", _num(t, r"2023 = ([\d,\.]+) MWh /"), m)
    check("IdF 2023 points", _num(t, r"/ ([\d,]+) delivery points"), p, 0)
    check("IdF 2023 kWh per point", _num(t, r"= ([\d,\.]+) kWh per delivery point"), round(m / p * 1000, 1), 0.051)
    t = _facts("Between 2022 and 2023 in Île-de-France, did residential gas use per delivery point change at the same rate as total consumption? Give both percentage changes using 2022 as the baseline.")
    (p0, m0), = res("ILE-DE-FRANCE", 2022)
    check("total pct", _num(t, r"MWh = (-?[\d\.]+) %; per delivery"), (m / m0 - 1) * 100)
    check("per-point pct", _num(t, r"kWh = (-?[\d\.]+) %\."), ((m / p) / (m0 / p0) - 1) * 100)
    y24 = [r for r in M if r["annee"] == "2024"]
    raw, cor = sum(int(r["consommation_brute_grdf"]) for r in y24), sum(int(r["consommation_corrigee_grdf"]) for r in y24)
    t = _facts("Over 2024 as a whole, what percentage of raw GRDF consumption is the climate-corrected total? Use the annual totals.")
    check("2024 raw", _num(t, r"raw ([\d,]+) GWh;"), raw, 0)
    check("2024 pct", _num(t, r"is ([\d\.]+) % of raw"), cor / raw * 100)
    t = _facts("For January 2024, what does GRDF give for raw network consumption and climate-corrected consumption in GWh? How large is the adjustment as a percentage of the raw figure?")
    j = row(2024, 1)
    check("Jan 2024 raw", _num(t, r"consumption ([\d,]+) GWh; climate"), int(j["consommation_brute_grdf"]), 0)
    check("Jan 2024 pct", _num(t, r"= ([\d\.]+) % of the raw"), int(j["correction_climatique_grdf"]) / int(j["consommation_brute_grdf"]) * 100)
    t = _facts("Which month in 2024 has the biggest published climate correction in magnitude? Give the month and signed GWh figure.")
    big = max(y24, key=lambda r: abs(int(r["correction_climatique_grdf"])))
    check("biggest correction", _num(t, r"2024: ([+-][\d,]+) GWh"), int(big["correction_climatique_grdf"]), 0)
    t = _facts("Could you roll up all twelve months of 2024? Give raw and climate-corrected GRDF consumption in TWh, plus their difference in GWh.")
    check("2024 difference", _num(t, r"corrected - raw = ([\d,]+) GWh"), cor - raw, 0)
    check("2024 raw TWh", _num(t, r"raw ([\d\.]+) TWh"), raw / 1000)
    t = _facts("How does residential gas use per delivery point compare between Île-de-France and Bretagne in 2023? Give both MWh-per-point figures and the percentage difference with Bretagne as the baseline.")
    (pb, mb), = res("BRETAGNE", 2023)
    check("Bretagne per point", _num(t, r"Bretagne ([\d\.]+) MWh \("), mb / pb, 0.0006)
    check("IdF vs Bretagne pct", _num(t, r"is ([+-][\d\.]+) % relative"), (m / p / (mb / pb) - 1) * 100)
    return out


if __name__ == "__main__":
    res = run()
    for n, ok, d in res:
        print(("PASS " if ok else "FAIL ") + n + "  " + d)
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
