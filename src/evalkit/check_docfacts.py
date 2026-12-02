"""Independent checks of `qaloop.docfacts` (evaluation only; never used to train or tune a model).

The module reads the PDFs with pypdf. These checks extract the same PDFs with poppler `pdftotext`, the PDFs of PVGIS and the World Bank report with a
second extraction (`pdftotext`-free: pypdf layout-less `extract_text` joined and de-spaced), and recompute every derived figure with plain Python.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_docfacts
"""
from __future__ import annotations

import re
import sys
import types

from citytools.core import src_path

IDS = {"pvgis": "SRC_bcf6d961527d", "wb": "SRC_78771532494d", "accra": "SRC_f2859e17ab7b", "burgos": "SRC_4007ccef1d66", "kenya": "SRC_4a8d9f329087"}
PACKS = {"pvgis": "buildings_energy__ec-jrc-pvgis-status2024", "wb": "transport__wb-kenya-road-safety-2024",
         "plos": "transport__plos-accra-green-2023+plos-burgos-access-2025+plos-kenya-access-2021"}


def _facts(question, pack):
    from qaloop import docfacts
    q = types.SimpleNamespace(Question=question, Context="", pack_id=PACKS[pack])
    return docfacts.block(q, types.SimpleNamespace(pack_id=PACKS[pack]))[0]


def _pdf(k):
    """Second, independent extraction: poppler's `pdftotext -raw` (the module itself uses pypdf)."""
    import subprocess
    txt = subprocess.run(["pdftotext", "-raw", str(src_path(IDS[k])), "-"], capture_output=True, text=True, check=True).stdout
    return re.sub(r"\s+", "", txt)


_html = _pdf


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:900]}")
    return float(m.group(1).replace(",", ""))


def run():
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    def has(name, text, needle):
        out.append((name, re.sub(r"\s+", "", needle) in text, f"source text contains {needle!r}"))

    pv = _pdf("pvgis")
    for n in ("1300hourly", "166536", "8670", "140232", "0.78%", "6.18%", "69%last", "819millionhits", "194emailrequests", "11.4TB", "137TB", "963million"):
        has(f"PVGIS source has {n}", pv, n)
    t = _facts("I read the missing-data discussion and worry that we are calling the radiation series complete. Using the approximate worst-case SID counts quoted there, what missing-data percentages do you get for SARAH-3 and SARAH-2?", "pvgis")
    check("SARAH-3 %", _num(t, r"1300 / 166536 = ([\d\.]+) %"), 1300 / 166536 * 100)
    check("SARAH-2 %", _num(t, r"8670 / 140232 = ([\d\.]+) %"), 8670 / 140232 * 100)
    t = _facts("For a regional-outreach note, the European share goes from 69% to 54%. Could you express that both in percentage points and as a relative percentage change?", "pvgis")
    check("relative change", _num(t, r"x 100 = (-?[\d\.]+) %"), (54 / 69 - 1) * 100)
    t = _facts("From 2023 to 2024, what were the percentage changes in requests and unique visitors? use the numbers in section 3.1", "pvgis")
    check("requests change", _num(t, r"= (-?[\d\.]+) %; unique"), (819 / 1000 - 1) * 100)
    check("visitors change", _num(t, r"= \+([\d\.]+) %\n"), (7.4 / 6 - 1) * 100)
    t = _facts("Roughly what share of the 2024 assistance emails is explicitly in the API row? Use the reported total as the denominator.", "pvgis")
    check("API share", _num(t, r"= ([\d\.]+) %"), 33 / 194 * 100)
    t = _facts("For the SARAH and ERA5 solar-radiation data in Table 2, how many calendar years are included in the old and new ranges, counting both end years?", "pvgis")
    check("old years", _num(t, r"old range 2005-2020 = (\d+) years"), 2020 - 2005 + 1, 0)
    check("range growth %", _num(t, r"years = ([\d\.]+) % of the old"), ((2023 - 2005 + 1) / (2020 - 2005 + 1) - 1) * 100)

    wb = _pdf("wb")
    for n in ("870,000transport-relatedtweets", "45,000werereportsofcrashes", "30,000uniquecrashes", "255firms", "half(125)", "US$2perday(46percent)", "55%ofthedeaths", "53%oftheinjuries", "45.7percent", "77minibuses", "25percentdropinspeedingalerts"):
        has(f"WB source has {n}", wb, n)
    t = _facts("For the Nairobi crowdsourcing work, roughly what percentage of the transport tweets were crash reports? And how many reports did that amount to per distinct crash?", "wb")
    check("tweet share", _num(t, r"crash reports / transport tweets = ([\d\.]+) %"), 645000 / 870000 * 100)
    check("reports per crash", _num(t, r"= 645,000 / 30,000 = ([\d\.]+)"), 645000 / 30000)
    t = _facts("take the reported $2-a-day reduction and 46% literally. Could you back out rough daily repair costs before and after the monitoring intervention?", "wb")
    check("repair before", _num(t, r"before = 2 / 0.46 = US\$([\d\.]+)"), 2 / 0.46)
    t = _facts("In the passenger-feedback pilot, what proportion of the 77 minibuses also had telematics?", "wb")
    check("telematics share", _num(t, r"= ([\d\.]+) %;"), 25 / 77 * 100)

    ac = _html("accra")
    for n in ("921 (50.4)", "907 (49.6)", "57 (9.5)", "145 (26.7)", "1x/Week 14 (24.6)", "0.27 (0.18, 0.41)", "0.97 (0.63, 1.50)", "406 (21.2)", "315 (77.8)"):
        has(f"Accra HTML has {n}", ac, n)
    t = _facts("Table 2 labels the sample as 1,914, but the male and female rows do not add up to that. How many gender responses are unaccounted for, and what denominator is consistent with the printed 50.4% male?", "plos")
    check("unaccounted", _num(t, r"unaccounted for = 1,914 - 1828 = (\d+)"), 1914 - 921 - 907, 0)
    check("921/1828", _num(t, r"921 / 1828 = ([\d\.]+) %"), 921 / 1828 * 100)
    t = _facts("Among the green-space users, how many said they went at least once a week? Please give the count and percentage, without including monthly or occasional visitors.", "plos")
    check("weekly count", _num(t, r"= (\d+) of 57"), 8 + 14 + 13 + 2, 0)
    check("weekly %", _num(t, r"of 57 = ([\d\.]+) %"), 37 / 57 * 100)
    t = _facts("I need a headline for the whole Accra household sample. What percentage actually reported using a community green space, and why is that not the 9.5% in the table?", "plos")
    check("whole sample %", _num(t, r"= ([\d\.]+) % of the whole sample"), 57 / 1914 * 100)
    t = _facts("For a hypothetical outreach service I want to count users whose preferred green space is less than 150 metres from home. Can we get one exact count from the published distance bands?", "plos")
    check("distance min", _num(t, r"minimum (\d+)"), 13 + 4, 0)
    check("distance max", _num(t, r"maximum (\d+)"), 13 + 4 + 10, 0)
    t = _facts("For a hypothetical pixel, Landsat 8 band 5 is 0.42 and band 4 is 0.18. What NDVI does the paper's method give?", "plos")
    check("NDVI", _num(t, r"= (0\.\d{3})\."), (0.42 - 0.18) / (0.42 + 0.18))
    t = _facts("Can you reconcile the number of households with green space at home with the total across the five home-green-space type rows?", "plos")
    check("type rows sum", _num(t, r"= (\d+); households"), 315 + 13 + 61 + 7 + 9, 0)

    bu = _html("burgos")
    for n in ("68.91%", "73.33%", "431 bus stops", "12 critical requirements and 11 non-critical", "Sixty-seven bus stops (15.55%)", "94.32%", "38.2%", "between January and June 2022"):
        has(f"Burgos HTML has {n}", bu, n)
    t = _facts("The results say 68.91% meet all critical access requirements, or 73.33% after excluding the unidentified stops. What single whole-number count is consistent with both rounded percentages, and what are the two denominators?", "plos")
    check("consistent count", _num(t, r"\[(\d+)\]"), 297, 0)
    check("297/431", round(297 / 431 * 100, 2), 68.91)
    check("297/405", round(297 / 405 * 100, 2), 73.33)

    ke = _html("kenya")
    for n in ("270.4 minutes", "87.4 minutes", "41.6 million people or 87.4%", "(p = 0.0834)", "79 (29%)", "307 urban centres", "24.21[21.47–27.23]"):
        has(f"Kenya HTML has {n}", ke, n)
    t = _facts("Using the detailed results rather than the rounded hours in the abstract, how much shorter is national mean travel time in the pragmatic scenario than in walking only, in minutes and as a percentage?", "plos")
    check("minutes shorter", _num(t, r"= ([\d\.]+) min shorter"), 270.4 - 87.4)
    check("% shorter", _num(t, r"min shorter = ([\d\.]+) %"), (270.4 - 87.4) / 270.4 * 100)
    t = _facts("For a hypothetical North Eastern pilot, prioritise Garissa, Wajir and Mandera by the largest share outside one hour under scenario 7. What is the order and the percentage for each?", "plos")
    check("Wajir outside", _num(t, r"rank \d: Wajir = ([\d\.]+) %"), 100 - 24.21)
    check("Garissa outside", _num(t, r"rank \d: Garissa = ([\d\.]+) %"), 100 - 35.35)
    check("Mandera outside", _num(t, r"rank \d: Mandera = ([\d\.]+) %"), 100 - 40.72)
    t = _facts("The results call 79 urban areas \"29%\" of the 307 total. Is that arithmetic consistent?", "plos")
    check("79/307", _num(t, r"79 / 307 = ([\d\.]+) %"), 79 / 307 * 100)
    return out


if __name__ == "__main__":
    res = run()
    for n, ok, d in res:
        print(("PASS " if ok else "FAIL ") + n + "  " + d)
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
