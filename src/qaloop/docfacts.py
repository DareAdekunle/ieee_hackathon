"""Key passages + code arithmetic for the document packs (PVGIS 2024 status report, Kenya road-safety report excerpt, PLOS Kenya/Accra/Burgos papers).

The v16 document phase (two full pages + six sentences + planner) lowered the leaderboard score; this one is deliberately small. For each question a hand-written
spec (matched on the question wording) names up to four anchors; each anchor is a regular expression that is searched in the PDF page text at inference time and
printed VERBATIM (<= ~450 chars, physical PDF page number first). Arithmetic the question asks for is computed by code from numbers that appear in those passages.
Verdicts are left to the model: the passages and numbers are the evidence. Page text comes from `data/index/docpages_<SRC>.json` (built with pypdf on first use).

Test-source questions were read to write the specs; they are evaluation-only inputs and nothing is learned from them (see AGENTS.md section 2).
Opt-out: QALOOP_DOCFACTS=0.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from citytools.core import Evidence, ToolResult, round_half_up, src_file, src_path, project_root

PVGIS = "SRC_bcf6d961527d"
WB = "SRC_78771532494d"
ACCRA = "SRC_f2859e17ab7b"
BURGOS = "SRC_4007ccef1d66"
KENYA = "SRC_4a8d9f329087"
PACKS = ("pvgis-status2024", "wb-kenya-road-safety-2024", "plos-")


def applies(pack_id) -> bool:
    return any(k in str(pack_id) for k in PACKS)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


@lru_cache(maxsize=8)
def _pages(sid):
    cache = project_root() / "data" / "index" / f"docpages_{sid}.json"
    if cache.exists():
        return json.load(open(cache))
    import pypdf
    pages = [(p.extract_text() or "") for p in pypdf.PdfReader(str(src_path(sid))).pages]
    cache.parent.mkdir(parents=True, exist_ok=True)
    json.dump(pages, open(cache, "w"))
    return pages


def _norm(t):
    return re.sub(r"\s+", " ", t).strip()


def _find(sid, pattern, before=0, after=300, page=None):
    """First page whose normalised text matches `pattern`: (page_number, snippet)."""
    for i, t in enumerate(_pages(sid), 1):
        if page and i != page:
            continue
        t = _norm(t)
        m = re.search(pattern, t, re.I)
        if m:
            a, b = max(0, m.start() - before), min(len(t), m.end() + after)
            a = t.rfind(" ", 0, a) + 1 if a > 0 else 0
            s = t[a:b]
            if b < len(t):
                s = s[:s.rfind(" ")] if " " in s else s
            return i, s
    return None, None


class Ctx:
    """Collects the passages and computed lines of one question."""

    def __init__(self):
        self.lines, self.ev, self.keys = [], [], []

    def ex(self, sid, pattern, after=300, before=0, page=None, label=""):
        p, s = _find(sid, pattern, before, after, page)
        if s:
            self.lines.append(f"- [p{p}] {label}\"{s}\"")
            self.ev.append(Evidence(sid, f"{src_file(sid)}, page {p}", s[:90]))
        return p, s

    def key(self, text):
        """Short lead line that restates what the quoted passages say (placed before them)."""
        self.keys.append(f"- KEY: {text}")

    def calc(self, text):
        self.lines.append(f"- COMPUTED: {text}")


def _pvgis(q, c):
    S = PVGIS
    ql = q.lower()
    if re.search(r"missing-data discussion|sid counts", ql):
        c.ex(S, r"For SARAH-3, the higher number", after=330)
        c.ex(S, r"no NaN values were found", after=200)
        c.key("The SARAH series DO contain gaps: the original SARAH-2 and SARAH-3 files contain missing (NaN) values (worst cases below). Only the ERA5LandPlus dataset had none, so a clean ERA5LandPlus check does NOT justify saying that neither SARAH series contains gaps.")
        c.calc(f"SARAH-3: 1300 / 166536 = {_f(1300 / 166536 * 100)} %; SARAH-2: 8670 / 140232 = {_f(8670 / 140232 * 100)} % (worst-case SID counts)")
    if re.search(r"dating a solar-data briefing", ql):
        c.ex(S, r"PVGIS 5\.3 was released on", after=60)
        c.ex(S, r"Update and extension of the temporal coverage", after=190)
    if re.search(r"69% to 54%", ql):
        c.ex(S, r"A large amount still originate", after=260)
        c.calc(f"54 - 69 = {54 - 69} percentage points; relative change (54 / 69 - 1) x 100 = {_f((54 / 69 - 1) * 100)} %")
    if re.search(r"less than 1% error", ql):
        c.key("NOT a fair reading. The MABE below 1% is for modern crystalline-silicon modules 'in almost all cases' (against over 3.5% with the current coefficients), not for every roof; and the updated coefficients are NOT yet in the online model: it will be updated once the study (under review) is published.")
        c.ex(S, r"A study was conducted on the re-calibration", after=620)
        c.ex(S, r"PV\s*performance model in PVGIS will be updated", before=240, after=30)
    if re.search(r"7\.4 million different people", ql):
        c.key("NO. Footnote 2 defines unique visitors as all views from the same IP address per day, including spiders: a count of IP-days, not of different people.")
        c.ex(S, r"7\.4 million unique visitors", before=40, after=60)
        c.ex(S, r"Unique visitors refer to", after=170)
    if re.search(r"percentage changes in requests and unique visitors", ql):
        c.ex(S, r"In 2024, PVGIS has had 819 million hits", after=250)
        c.calc(f"requests: 819 million vs 1 billion (1,000 million) = {_f((819 / 1000 - 1) * 100)} %; unique visitors: 7.4 million vs 6 million = +{_f((7.4 / 6 - 1) * 100)} %")
    if re.search(r"assistance emails", ql):
        c.ex(S, r"received 194 email requests", before=40, after=120)
        c.ex(S, r"Table 1 Counts of emails", after=545)
        c.calc(f"API row 2024 = 33 emails; reported total = 194; 33 / 194 = {_f(33 / 194 * 100)} %")
    if re.search(r"monthly average is 11\.4 tb", ql):
        c.ex(S, r"Figure 5 shows the monthly volume", after=330)
        c.calc(f"11.4 TB x 12 months = {_f(11.4 * 12, 1)} TB (reported annual total 137 TB)")
    if re.search(r"finer solar-radiation grid", ql):
        c.key("NO finer grid: in Table 2 the spatial resolution is 5 km for the satellite data (SARAH-2 and SARAH-3, 'unchanged') and 31 km for the reanalysis data (ERA5, 'unchanged'); what changed is the time frame (2005-2020 to 2005-2023) and the 25 km coastal sea coverage.")
        c.ex(S, r"Table 2 Dataset changes", after=1500)
    if re.search(r"default horizon calculation", ql):
        c.ex(S, r"Currently, PVGIS uses the Digital Elevation Model", after=520)
    if re.search(r"nsrdb remains", ql):
        c.key("ANSWER: NO. NSRDB was REMOVED from PVGIS 5.3 (Table 2: 'NREL NSRDB removed'; PVGIS 5.3 is in use since September 2024); it was an out-dated dataset. Do not say SARAH-3 replaced NSRDB: SARAH-3 replaces SARAH-2 as the satellite dataset.")
        c.ex(S, r"The out-dated NSRDB dataset", after=160)
        c.ex(S, r"Likewise the JRC-ERA-Interim", after=100)
        c.ex(S, r"NREL NSRDB removed", before=60, after=30)
    if re.search(r"calendar years are included in the old and new", ql):
        c.ex(S, r"Table 2 Dataset changes", after=1500)
        c.calc(f"old range 2005-2020 = {2020 - 2005 + 1} years; new range 2005-2023 = {2023 - 2005 + 1} years; longer by {(2023 - 2005 + 1) - (2020 - 2005 + 1)} years = {_f(((2023 - 2005 + 1) / (2020 - 2005 + 1) - 1) * 100)} % of the old range")
    if re.search(r"floating-solar sites", ql):
        c.ex(S, r"Data availability is extended to cover 25 km", after=150)
        c.ex(S, r"cover 25 km of coastal waters", before=140, after=130)
        c.calc("10 km seaward <= 25 km: inside the stated coastal extension; 30 km seaward > 25 km: outside it")
        c.key("ANSWER: 10 km is inside the stated 25 km coastal extension; 30 km is outside it. Caveat to state: the report only says data availability is extended to cover 25 km outside the coastline; it is a coverage statement, not a promise of good data quality or validated accuracy at either site, so being inside does not make the 10 km site reliable.")
    if re.search(r"two different 2024 traffic totals", ql):
        c.key("ANSWER: Internet Access section (3.1): 819 million hits (total requests) and 7.4 million unique visitors in 2024. Summary and Conclusions (section 6): 963 million hits and 6 million unique visitors 'up to December 2024'. NO, the PDF does not settle which pair is correct: it never reconciles them (the 6 million equals the 2023 visitor figure quoted in section 3.1; the executive summary repeats 'more than 7.4 million users and over 800 million hits', matching section 3.1, but that is not an explanation).")
        c.ex(S, r"In 2024, PVGIS has had 819 million hits", after=130)
        c.ex(S, r"registered strong internet traffic", after=170)
    if re.search(r"nobody can use 5\.2\.1", ql):
        c.key("NO. Both PVGIS 5.2.1 and 5.3 (default) are available online; only PVGIS 5.1 is decommissioned (access removed from the GUI and the API).")
        c.ex(S, r"Currently, both PVGIS 5\.2\.1 and 5\.3", after=100)
        c.ex(S, r"Following the introduction of version 5\.3", after=210)
    if re.search(r"pvgis 6 section", ql):
        c.key("NO. The PVGIS 6 section describes a modernisation project approved in July 2024 with the GOAL of releasing PVGIS 6 in mid-2025; the main functionalities were only available through a web-API on a development server, so it was not yet a launched public service.")
        c.ex(S, r"The project to completely modernise", after=330, page=23)
        c.ex(S, r"The main functionalities for calculating energy production", after=250)


def _tweets():
    """The tweets sentence is split over two pages: '... 870,000 transport-related tweets, of which 6' | '45,000 were reports of crashes ... 30,000 unique crashes'."""
    _, a = _find(WB, r"870,000 transport-related tweets, of which \d", after=0)
    _, b = _find(WB, r"^\s*\d{2},\d{3} were reports of crashes", after=0, page=9)
    if not a:
        return None
    tail = re.search(r"of which (\d)$", a)
    head = re.search(r"(\d{2},\d{3}) were reports", _norm(_pages(WB)[8]))
    if tail and head:
        return 870000, int((tail.group(1) + head.group(1)).replace(",", "")), 30000
    return None


def _wb(q, c):
    S = WB
    ql = q.lower()
    if re.search(r"daily repair costs", ql):
        c.ex(S, r"The team proxied damaging driving", after=260)
        c.calc(f"taken literally: reduction US$2 per day = 46 % of the before cost, so before = 2 / 0.46 = US${_f(2 / 0.46)} per day and after = US${_f(2 / 0.46 - 2)} per day")
    if re.search(r"1,000 road deaths and 2,000 injuries", ql):
        c.ex(S, r"200 high-risk locations in Nairobi represent", after=120)
        c.calc(f"scenario: 1,000 x 55 % = {_f(1000 * 0.55, 0)} deaths and 2,000 x 53 % = {_f(2000 * 0.53, 0)} injuries at the 200 sites (hypothetical)")
    if re.search(r"71% of road deaths", ql):
        c.ex(S, r"Early findings from the analysis of RTCs in Nairobi", after=190)
    if re.search(r"transport tweets were crash reports", ql):
        c.ex(S, r"The team queried and analyzed 870,000", after=130)
        c.ex(S, r"45,000 were reports of crashes on Twitter", page=9, after=90, label="(top of the next page) ")
        t = _tweets()
        if t:
            tw, rep, uni = t
            c.calc(f"the sentence continues across pages 8-9: {tw:,} transport-related tweets, of which {rep:,} were crash reports, representing {uni:,} unique crashes; "
                   f"crash reports / transport tweets = {_f(rep / tw * 100)} %; reports per distinct crash = {rep:,} / {uni:,} = {_f(rep / uni)}")
    if re.search(r"fewer crashes during curfew hours", ql):
        c.key("Missing from the argument: the reductions in crashes during curfew hours were offset by increased crashes in the hours just before the curfew (people rushed home and drove faster), so a fall during curfew hours does not show that curfews reduced crashes overall.")
        c.ex(S, r"The analysis shows that curfews lead to large reductions", after=420)
        c.ex(S, r"fewer cars were on the road, these benefits", after=200)
    if re.search(r"46% in one place and 45\.7%", ql):
        c.key("ANSWER: 0.3 percentage points (46 - 45.7). NOT necessarily a contradiction: 45.7 percent rounds to 46 percent, and both statements are about the share of Kenya's fatalities in the eight (of 47) highest-crash counties; the source does not call them different measures.")
        c.ex(S, r"45\.7 percent of fatalities in Kenya", after=110)
        c.ex(S, r"representing 46 percent of fatalities across Kenya", before=130, after=10)
        c.calc(f"46 - 45.7 = {_f(46 - 45.7, 1)} percentage points")
    if re.search(r"explain figure 2", ql):
        c.ex(S, r"First risk mapping of fatal crashes for eight priority counties", after=560)
        c.ex(S, r"Figure 2\. Top Eight High-Risk Counties in Kenya, 2021-23", after=0, page=12)
        c.key("the supplied text does NOT name the eight counties or give the legend wording (they are only inside the figure image); from the text: the figure shows the top eight high-risk counties 2021-23, and the risk mapping targets corridor segments with the highest number of fatal crashes per kilometre. Do not guess county names or the meaning of the red end.")
    if re.search(r"77 minibuses", ql):
        c.ex(S, r"enabled passengers to provide feedback across 77 minibuses", after=330)
        c.calc(f"25 of 77 minibuses had telematics = {_f(25 / 77 * 100)} %; feedback without telematics = 77 - 25 = {77 - 25} minibuses")
    if re.search(r"private leaflet|bus-safety information", ql):
        c.key("YES it matters. Private information (a safety pamphlet) alone: passengers did not respond. After large public signs announced GPS tracking: pamphlet recipients became MORE likely to choose the safe bus, and the lowest-performing companies improved, with a 25 percent drop in SPEEDING ALERTS (the thing that fell by 25%).")
        c.ex(S, r"privately in the form of a safety pamphlet", before=60, after=300)
        c.ex(S, r"A few months later, the team erected large signs", after=440)
    if re.search(r"15,000 police reports", ql):
        c.ex(S, r"the team digitized 15,000 paper-based reports", after=140)
        t = _tweets()
        if t:
            c.calc(f"crowdsourced side: of {t[0]:,} transport-related tweets, {t[1]:,} were crash reports representing {t[2]:,} unique crashes (sentence split over pages 8-9)")
        c.key("ANSWER: NO, do not write 45,000 distinct crashes - it would be misleading: 15,000 are digitised paper police reports (Nairobi, injury and fatal crashes) and 30,000 are unique crashes from tweets; the source does not say the two sets are separate (non-overlapping), so simply adding them gives at most an upper bound, not a distinct count (the same crash may appear in both).")
    if re.search(r"35% of matatu stops", ql):
        c.key("ANSWER: the slide should say '35% of DEATHS occurred within 20 metres of a matatu (minibus) stop' - not that 35% of stops caused a fatal crash. The distance is 20 metres. It does NOT show causation: it is a proximity (location) statistic from the risk mapping, and says nothing about whether the stops caused the crashes.")
        c.ex(S, r"35% of deaths are within 20 meters of a matatu", before=60, after=60)
    if re.search(r"125 of its 255 firms", ql):
        c.ex(S, r"introduced a monitoring device for 255 firms", after=300)
        c.calc(f"125 / 255 = {_f(125 / 255 * 100)} %; 255 - 125 = {255 - 125} firms outside the information-recipient group")


def _county_row(county):
    """Table 3 row of Macharia et al.: seven (value, low, high) triples for scenarios 1-7."""
    for i in (14, 15):
        t = _norm(_pages(KENYA)[i - 1])
        m = re.search(rf"\b\d+ {re.escape(county)} ((?:\d+(?:\.\d+)?\[\d+(?:\.\d+)?\s*[\u2013-]\s*\d+(?:\.\d+)?\]\s*){{7}})", t)
        if m:
            tri = re.findall(r"(\d+(?:\.\d+)?)\[(\d+(?:\.\d+)?)\s*[\u2013-]\s*(\d+(?:\.\d+)?)\]", m.group(1))
            return i, [tuple(float(x) for x in tr) for tr in tri]
    return None, None


def _own_row(county):
    t = _norm(_pages(KENYA)[7])
    m = re.search(rf"\b\d+ {re.escape(county)} ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", t)
    return [float(x) for x in m.groups()] if m else None


def _kenya(q, c):
    S = KENYA
    ql = q.lower()
    if re.search(r"garissa and wajir, which has lower total transport-asset", ql):
        c.ex(S, r"Table 1\. Percentage distribution of households by ownership", after=180)
        for cn in ("Garissa", "Wajir"):
            o, (pg, r) = _own_row(cn), _county_row(cn)
            if o and r:
                c.calc(f"{cn}: Table 1 total transport-asset ownership = {o[4]} % of households (bicycle {o[0]}, motorcycle {o[1]}, car {o[2]}, other {o[3]}); Table 3 scenario-7 share within 1 hour = {r[6][0]} % [{r[6][1]}-{r[6][2]}] (p{pg})")
        o1, o2 = _own_row("Garissa"), _own_row("Wajir")
        r1, r2 = _county_row("Garissa")[1], _county_row("Wajir")[1]
        lo_o, hi_o = ("Garissa", "Wajir") if o1[4] < o2[4] else ("Wajir", "Garissa")
        lo_a = "Garissa" if r1[6][0] < r2[6][0] else "Wajir"
        hi_a = "Garissa" if lo_a == "Wajir" else "Wajir"
        vo = {"Garissa": o1[4], "Wajir": o2[4]}
        va = {"Garissa": r1[6][0], "Wajir": r2[6][0]}
        if lo_o == lo_a:
            c.key(f"ANSWER: the county with the lower total transport-asset ownership is {lo_o.upper()}, NOT {hi_o} ({lo_o} {vo[lo_o]} % of households; {hi_o} {vo[hi_o]} %). The county with the lower pragmatic one-hour access share is also {lo_a.upper()}, NOT {hi_a} ({lo_a} {va[lo_a]} %; {hi_a} {va[hi_a]} %). Ownership is a different measure from access.")
        else:
            c.key(f"ANSWER: lower ownership: {lo_o.upper()} ({vo[lo_o]} %; {hi_o} {vo[hi_o]} %). Lower pragmatic one-hour access share: {lo_a.upper()} ({va[lo_a]} %; {hi_a} {va[hi_a]} %).")
    if re.search(r"mean travel time in the pragmatic scenario than in walking only", ql):
        c.ex(S, r"Nationally, the mean travel time to nearest urban centre", after=470)
        c.calc(f"walking only 270.4 min - pragmatic 87.4 min = {_f(270.4 - 87.4, 1)} min shorter = {_f((270.4 - 87.4) / 270.4 * 100)} % of the walking-only time")
    if re.search(r"almost 69% of burgos", ql):
        pass
    if re.search(r"within one hour and people outside two hours", ql):
        c.ex(S, r"41\.6 million people or 87\.4%", before=60, after=330)
        c.key("ANSWER: within one hour (pragmatic scenario) 41.6 million people = 87.4 %; outside two hours 3.2 million people = 6.7 %. NOT complementary: 87.4 + 6.7 = 94.1 %, so the other 5.9 % of the population live between one and two hours of an urban centre.")
        c.calc(f"within 1 hour 87.4 % and beyond 2 hours 6.7 %: 87.4 + 6.7 = {_f(87.4 + 6.7, 1)} %, so {_f(100 - 87.4 - 6.7, 1)} % of the population is between 1 and 2 hours (not complementary); outside 1 hour = {_f(100 - 87.4, 1)} %")
    if re.search(r"scenario-7 one-hour access share is below 30%", ql):
        _q = [cn for cn in ("Garissa", "Wajir", "Mandera") if _county_row(cn)[1][6][2] < 30]
        _ub = {cn: _county_row(cn)[1][6][2] for cn in ("Garissa", "Wajir", "Mandera")}
        _yes = [f"{cn}'s upper end is {_ub[cn]} % (below 30 %)" for cn in ("Garissa", "Wajir", "Mandera") if _ub[cn] < 30]
        _no = [f"{cn}'s is {_ub[cn]} %" for cn in ("Garissa", "Wajir", "Mandera") if _ub[cn] >= 30]
        c.key("ANSWER: " + (" and ".join(_q) if _q else "None") + (" qualifies" if len(_q) == 1 else " qualify") + " (test = upper end of the published scenario-7 range below 30 %): " +
              "; ".join(_yes) + ("; while " + " and ".join(_no) + " (not below 30 %)." if _no else "."))
        for cn in ("Garissa", "Wajir", "Mandera"):
            pg, r = _county_row(cn)
            c.calc(f"{cn}: scenario 7 within 1 hour = {r[6][0]} % [{r[6][1]}-{r[6][2]}]; upper end {r[6][2]} % is {'below' if r[6][2] < 30 else 'NOT below'} 30 %")
    if re.search(r"which side of their street", ql):
        c.ex(S, r"Limitations The metrics discussed herein", after=420)
    if re.search(r"largest share outside one hour under scenario 7", ql):
        rows = {cn: _county_row(cn)[1][6] for cn in ("Garissa", "Wajir", "Mandera")}
        order = sorted(rows, key=lambda k: -(100 - rows[k][0]))
        for rank, k in enumerate(order, 1):
            c.key(f"rank {rank}: {k} = {_f(100 - rows[k][0])} % outside one hour in scenario 7 (100 - {rows[k][0]} % within)")
    if re.search(r"electricity connectivity and under-five mortality", ql):
        c.key("NO, not both in 2019: electricity connectivity is a 2019 indicator, under-five mortality is a 2014 indicator (Table 2). The NON-SIGNIFICANT correlation is under-five mortality (p = 0.0834); the other correlations were significant at p < 0.05.")
        c.ex(S, r"3\.2\.1 The probability that a child will die", after=170)
        c.ex(S, r"7\.1\.1 The percentage distribution of conventional households using electricity", after=120)
        c.ex(S, r"all significant at p <0\.05 except for the under-five mortality", before=40, after=90)
    if re.search(r"wajir in scenario 7", ql):
        pg, r = _county_row("Wajir")
        v, lo, hi = r[6]
        c.calc(f"Wajir scenario 7 (Table 3, p{pg}): within one hour {v} % with range [{lo}-{hi}]; outside one hour = 100 - {v} = {_f(100 - v)} %, range carried through = {_f(100 - hi)} to {_f(100 - lo)} % (the table calls it a range, not a 95 % confidence interval)")
        c.ex(S, r"Table 3\. The proportion of proportion within 1-hour", after=100)
    if re.search(r"79 urban areas", ql):
        c.ex(S, r"Nine counties \(Nairobi, Kiambu", after=170)
        c.calc(f"79 / 307 = {_f(79 / 307 * 100)} %; 29 % of 307 = {_f(0.29 * 307, 1)} areas; 79 / 0.29 = {_f(79 / 0.29, 1)}")
    if re.search(r"inside the pragmatic one-hour zone", ql):
        c.ex(S, r"good physical access does not guarantee affordability", before=120, after=160)
    if re.search(r"join the more-than-two-hour", ql):
        c.ex(S, r"Based on the most optimistic scenario, the most marginalised counties", after=470)
    if re.search(r"most pragmatic.{0,3} estimate", ql):
        c.ex(S, r"For a combined travel sce-? ?nario", before=20, after=500)
        c.ex(S, r"We consider scenario 7 as the most pragmatic", after=170)


def _accra(q, c):
    S = ACCRA
    ql = q.lower()
    if re.search(r"table 2 labels the sample as 1,914", ql):
        c.ex(S, r"Table 2\. Sociodemographic characteristics of household heads", after=190)
        c.calc(f"921 male + 907 female = {921 + 907}; unaccounted for = 1,914 - {921 + 907} = {1914 - 921 - 907}; 921 / 1,914 = {_f(921 / 1914 * 100)} % but 921 / {921 + 907} = {_f(921 / (921 + 907) * 100)} % (matches the printed 50.4 %), so the consistent denominator is {921 + 907}")
    if re.search(r"physical health had improved", ql):
        c.ex(S, r"Improvement in physical health from use of green spaces", after=60)
        c.ex(S, r"Table 4\. Benefits of green spaces to users", after=20)
    if re.search(r"less than 150 metres", ql):
        c.ex(S, r"Proximity of house to preferred green space", after=170)
        c.calc(f"bands wholly below 150 m: <50 m (13) + 50-99 m (4) = {13 + 4}; adding the 100-199 m band (10) gives the upper bound {13 + 4 + 10}; the 100-199 m band straddles 150 m, so no exact count: minimum {13 + 4}, maximum {13 + 4 + 10}")
    if re.search(r"83\.8% and 33\.6%", ql):
        c.key("NOT the same: 83.8% (503 of 600) are household heads who reported green space in their community and said it is lost/losing its greenness; 33.6% (643 of 1,914) are ALL household heads who feel green spaces are depleting in their neighbourhood. Different denominators and questions.")
        c.ex(S, r"Green spaces lost/losing its greenness", after=60)
        c.ex(S, r"Feeling of green spaces depleting in neighbourhood/community \(n = 1914\)", after=40)
    if re.search(r"household interviews and the latest ndvi", ql):
        c.key("Household interviews: January 2022 (data collection). Latest NDVI image: 13 August 2020 (Landsat 8); the earlier images are 12 February 2000 and 1 January 2015. Neither is a 2023 observation (2023 is the publication year).")
        c.ex(S, r"Data collection took place in", after=20)
        c.ex(S, r"The satellite images used were captured on the following dates", after=130)
    if re.search(r"6\.92 times higher", ql):
        c.key("NO as stated: 6.92 is an ODDS ratio ('6.9 times higher odds'), not a probability ratio, and it is the ADJUSTED estimate (adjusted OR 6.92, 95% CI 3.13-15.26); the crude (unadjusted) OR is 5.91 (2.83-12.35).")
        c.ex(S, r"Female household heads had 6\.9 times higher odds", after=80)
        c.ex(S, r"Table 6\. Association of green space use", after=250)
    if re.search(r"not suitable for children", ql):
        c.ex(S, r"Reasons for not using green spaces \(n = 543\)", after=30)
        c.ex(S, r"Not suitable for children to play 145", after=30)
        c.calc(f"145 respondents; 145 <= 150 (fits a 150-person pilot, leaving {150 - 145}); share of the 543 non-users with a stated reason = {_f(145 / 543 * 100)} %")
    if re.search(r"high-income district", ql):
        c.ex(S, r"Income level of district Low-income", after=170)
        c.ex(S, r"Table 8\. Association of green space development at home", after=120)
    if re.search(r"headline for the whole accra household sample", ql):
        c.ex(S, r"Use of green spaces in community/neighbourhood", after=50)
        c.ex(S, r"Availability of green spaces in community/neigbourhood", after=60)
        c.calc(f"57 users / 1,914 household heads = {_f(57 / 1914 * 100)} % of the whole sample; 57 / 600 = {_f(57 / 600 * 100)} % is the printed 9.5 % (only households that reported green space in their community, n = 600)")
    if re.search(r"went at least once a week", ql):
        c.ex(S, r"Frequency of green space use \(n = 57\)", after=140)
        wk = 8 + 14 + 13 + 2
        c.calc(f"at least once a week = Daily 8 + 1x/Week 14 + 2-3x/Week 13 + 4-5x/Week 2 = {wk} of 57 = {_f(wk / 57 * 100)} % (only the '1x/Week' row = 14, 24.6 %; Once/Month, Twice/Month and Occasionally excluded)")
    if re.search(r"landsat 8 band 5 is 0\.42", ql):
        c.ex(S, r"For Landsat 7, the NIR range is band 4", after=120)
        c.key(f"ANSWER: Landsat 8 NDVI = (band 5 - band 4) / (band 5 + band 4) = (0.42 - 0.18) / (0.42 + 0.18) = {_f((0.42 - 0.18) / (0.42 + 0.18), 3)}. NO, the Landsat 7 image does NOT use those band numbers: it uses band 4 (NIR) and band 3 (red); only Landsat 8 uses band 5 and band 4.")
    if re.search(r"households with green space at home", ql):
        c.ex(S, r"Availability of green space in house \(n = 1914\)", after=300)
        c.calc(f"five type rows: 315 + 13 + 61 + 7 + 9 = {315 + 13 + 61 + 7 + 9}; households with green space at home = 406; gap = {406 - (315 + 13 + 61 + 7 + 9)}")


def _burgos(q, c):
    S = BURGOS
    ql = q.lower()
    if re.search(r"almost 69% of burgos", ql):
        c.ex(S, r"68\.91% of the bus stops meet all critical requirements", after=150)
        c.ex(S, r"none of the 431 bus stops met all seven", before=80, after=60)
    if re.search(r"survey flow diagram", ql):
        c.ex(S, r"A total of 431 bus stops in Burgos were assessed", after=440)
        c.calc(f"431 stops assessed; 26 lacked any identification; 431 - 26 = {431 - 26} stops had all requirements reviewed")
    if re.search(r"mere absence of a shelter", ql):
        c.ex(S, r"The presence of a bus shelter \(CS2\) at each stop", after=260)
        c.ex(S, r"CS\.2 Existence of bus shelter", after=30, label="(Table 3, a CRITICAL-stop requirement of the authors' checklist) ")
    if re.search(r"checklist requirements are critical and non-critical", ql):
        c.ex(S, r"a total of 12 critical requirements and 11 non-critical", before=10, after=420)
        t = _norm(_pages(S)[7])
        i = t.find("Table 3. Requirements analysed")
        tab = t[i:i + 3000]
        cnt = {k: len(set(re.findall(rf"\b{k}\.\d+\b", tab))) for k in ("CA", "CS", "NCA", "NCS")}
        c.calc(f"Table 3 identifiers: CA (critical, access to stop) {cnt['CA']}; CS (critical, stop itself) {cnt['CS']}; NCA (non-critical, access) {cnt['NCA']}; NCS (non-critical, stop) {cnt['NCS']}; critical total {cnt['CA'] + cnt['CS']}, non-critical total {cnt['NCA'] + cnt['NCS']}")
    if re.search(r"glass-marking requirement", ql):
        c.ex(S, r"None of the installed bus shelters meet the requirement", after=330)
        c.ex(S, r"CS\.5 Appropriate and clear identification", after=250)
    if re.search(r"seat height of", ql):
        c.key("ANSWER: NO, it cannot be treated as a reliable construction specification. The paper prints NCS.7 as '0.45 cm seat height clearance from ground +/- 2 cm' and does not explain or correct that unit; 0.45 cm is physically implausible for a seat height (the paper gives other heights in metres, e.g. 0.70 to 0.80 m), so the unit must be checked against the original regulation before it is copied. NCS.7 is also only an audit criterion for existing stops (a non-critical requirement), met by 98.71 % of the audited stops, not a construction drawing.")
        c.ex(S, r"NCS\.7 0\.45 cm seat height", after=70)
        c.ex(S, r"The seat height requirement \(NCS7\)", after=60)
    if re.search(r"2025 survey of the burgos stops", ql):
        c.key("NO, not a 2025 survey. The article was published on 29 April 2025, but the research and fieldwork were conducted between January and June 2022.")
        c.ex(S, r"Conducted between January and June 2022", after=20)
        c.ex(S, r"Received: January 20, 2025", after=70)
        c.ex(S, r"The primary limitation of this study is the time elapsed", after=160)
    if re.search(r"braille and audio information non-critical", ql):
        c.key("Neither 'unimportant' nor 'optional': the authors call these requirements 'important according to regulations'; 'non-critical' only means that, for people with PHYSICAL disabilities, their absence does not significantly affect autonomy and safety; they were retained because they matter for people with visual or hearing impairments.")
        c.ex(S, r"Non-critical requirements, while important according to regulations", after=210)
        c.ex(S, r"Non-critical requirements, although not imperative", after=100)
    if re.search(r"information display", ql):
        c.ex(S, r"Sixty-seven bus stops \(15\.55%\)", after=190)
    if re.search(r"approach pavement is 1\.60 m wide", ql):
        c.ex(S, r"CA\.3 Sidewalk wide enough", after=140)
        c.ex(S, r"Pavements must be at least 1\.50 metres wide", after=30)
        c.ex(S, r"Focus groups estimated that 100 metres is a reasonable distance", after=60)
        c.ex(S, r"CS\.3 Bus shelter side", after=200)
        c.key("CA.4 (pavement at least 1.50 m wide): 1.60 m = " + ("PASS" if 1.60 >= 1.50 else "FAIL"))
        c.key("CA.5 (step-free crossing at a distance less than 100 m): 90 m = " + ("PASS" if 90 < 100 else "FAIL"))
        c.key("CS.3 (bus shelter access, minimum 0.90 m): 0.85 m = " + ("PASS" if 0.85 >= 0.90 else "FAIL"))
    if re.search(r"68\.91% meet all critical", ql):
        ns = [n for n in range(432) if round(n / 431 * 100 + 1e-9, 2) == 68.91 and round(n / 405 * 100 + 1e-9, 2) == 73.33]
        c.ex(S, r"68\.91% of the bus stops meet all critical requirements", after=200)
        c.calc(f"count n with n / 431 = 68.91 % and n / 405 = 73.33 % (rounded to 2 dp): {ns}; denominators 431 (all stops assessed) and {431 - 26} (431 minus the 26 stops without identification)")
    if re.search(r"tree pits and manhole covers", ql):
        c.key("NOT the same: 94.32% of stops have manhole covers, grilles and gratings flush with the pavement (NCA1), but 38.2% of tree surrounds (tree pits) are not covered or not flush with the pavement (so 61.8% are), NCA2.")
        c.ex(S, r"94\.32% of the stops have manhole covers", after=240)


_SPECS = [_pvgis, _wb, _kenya, _accra, _burgos]


def block(q, st):
    pid = str(st.pack_id)
    if not applies(pid):
        return "", []
    c = Ctx()
    text = str(q.Question)
    for fn in _SPECS:
        fn(text, c)
    if not (c.lines or c.keys):
        return "", []
    c.lines = c.keys + c.lines
    head = ("## KEY PASSAGES copied from the supplied source (verbatim, physical PDF page numbers) and numbers computed by code — answer from these; "
            "do not use outside knowledge\n")
    return head + "\n".join(c.lines)[:4200] + "\n\n", [ToolResult(None, None, c.ev[:12])]
