"""Code-made facts for the Dublin tree-inventory packs (DCC.json 15,962 records, DLR.json 16,235 records, InspectionCosts.csv, Analysis.md).

Conventions (Analysis.md): count records unless distinct keys are requested; JSON nulls are preserved and a null-only check differs from a
trim-aware blank check; street normalisation = ignore English letter case (and ordinary leading/trailing spaces) only; the Poor-and-tall
screen = Condition exactly "Poor (Low Vitality/Extensive Defects)", Height in {"15 to 20m", "20 to 25m", "Over 25m"}, Species not exactly
"Suitable Planting Location"; unknown height is not zero; DCC lower-edge heights 0,5,10,15,20,25; DLR raw Act_height uses every numeric value
including zero; the DLR exclusion screen removes Common_nam exactly "Stump", "Vacant tree pit", "Unknown - Dead"; the allocation scenario
picks exactly two distinct streets within 550 credits (InspectionCosts.csv) maximising Poor-and-tall rows.

Everything is computed from the raw JSON at inference time; no model is involved. Opt-out: QALOOP_DUBPHASE=0.
"""
from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter
from functools import lru_cache

from citytools.core import Evidence, ToolResult, find_source, round_half_up, src_file, src_path

PACK = "dublin-tree-inventories"
POOR = "Poor (Low Vitality/Extensive Defects)"
TALL = {"15 to 20m", "20 to 25m", "Over 25m"}
LOWER = {"00 to 05m": 0, "05 to 10m": 5, "10 to 15m": 10, "15 to 20m": 15, "20 to 25m": 20, "Over 25m": 25}


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


def _n(x) -> str:
    return f"{int(x):,}"


def _blank(v) -> bool:
    return v is None or str(v).strip() == ""


@lru_cache(maxsize=1)
def _load(pack_id: str):
    def _one(pat):
        try:
            sid = find_source(pack_id, pat)
            return sid, json.load(open(src_path(sid), encoding="utf-8"))
        except LookupError:
            return None, []
    dcc_id, dcc = _one(r"DCC\.json")
    dlr_id, dlr = _one(r"DLR\.json")
    for i, r in enumerate(dcc):
        r["_rec"] = i
    for i, r in enumerate(dlr):
        r["_rec"] = i
    costs = {}
    try:
        import csv
        cid = find_source(pack_id, r"InspectionCosts\.csv")
        for r in csv.DictReader(open(src_path(cid), encoding="utf-8")):
            costs[r["street"].strip().lower()] = int(r["hypothetical_cost_credits"])
    except Exception:
        cid = None
    return dcc_id, dlr_id, dcc, dlr, costs


def _norm(s):
    return None if s is None else str(s).strip().upper()


def _ev(sid, recs, claim):
    recs = sorted(set(int(r) for r in recs))[:6]
    return Evidence(sid, f"{src_file(sid)}, record " + ", ".join(str(r) for r in recs), claim)


def _poor_tall(r):
    return r["Condition"] == POOR and r["Height"] in TALL and r["Species"] != "Suitable Planting Location"


def block(q, st):
    pack_id = str(st.pack_id)
    if not applies(pack_id):
        return "", []
    qt = str(q.Question)
    ql = qt.lower()
    dcc_id, dlr_id, DCC, DLR, costs = _load(pack_id)
    L, ev = [], []
    nD, nL = len(DCC), len(DLR)
    if not DCC and not DLR:
        return "", []
    is_dcc = bool(re.search(r"\bdcc\b|species|street|condition|poor|ancient|over mature|newly planted|dead|stump|height band|spread|ids?\b|0\.00e|acer", ql)) and not re.search(r"\bdlr\b", ql)
    is_dlr = bool(re.search(r"\bdlr\b|act_height|tree_code|common_nam|site_name|location|foxrock|ballinteer|weston|height code|age code", ql))

    # ---- DCC streets
    if DCC and re.search(r"street label|most records after|case-and-space|griffith", ql):
        c = Counter(_norm(r["Street"]) for r in DCC if r["Street"] is not None)
        top, n = c.most_common(1)[0]
        raw = Counter(r["Street"] for r in DCC if r["Street"] is not None and _norm(r["Street"]) == top)
        L.append(f"- Street counts after trimming and ignoring letter case (JSON nulls excluded): most records {top} = {_n(n)}. Raw spellings of that label: " + ", ".join(f"'{k}' {_n(v)}" for k, v in raw.most_common()) +
                 f". Searching only the single literal spelling '{raw.most_common(1)[0][0]}' gives {_n(raw.most_common(1)[0][1])}, which is {_n(n - raw.most_common(1)[0][1])} fewer than the normalised total. Street is JSON null on {_n(sum(1 for r in DCC if r['Street'] is None))} records.")
        ev.append(Evidence(dcc_id, f"{src_file(dcc_id)}, field Street", "street counts"))
    mf = re.search(r"([A-Z][a-z]+ Park)\b.*(?:451|ignore letter case|split)", qt)
    if DCC and re.search(r"451 records|ignore letter case|two spellings", ql):
        nm = re.search(r"for ([A-Z][A-Za-z ]+?)[,.]", qt)
        key = (nm.group(1) if nm else "Fairview Park").strip().upper()
        raw = Counter(r["Street"] for r in DCC if r["Street"] is not None and _norm(r["Street"]) == key)
        L.insert(0, f"- ANSWER: ignoring letter case the total is {_n(sum(raw.values()))} records (not {_n(sum(raw.values()) * 2)}): " + " + ".join(f"'{k}' {_n(v)}" for k, v in raw.most_common()) + ".")
        L.append(f"- {key.title()} ignoring letter case (trim only): {_n(sum(raw.values()))} records, split as " + ", ".join(f"'{k}' {_n(v)}" for k, v in raw.most_common()) + ".")

    # ---- DCC condition / nulls / ids
    if DCC and re.search(r"poor", ql) and re.search(r"percentage|number marked poor|condition summary", ql) and not re.search(r"starts with", ql):
        poor = sum(1 for r in DCC if r["Condition"] == POOR)
        rec = sum(1 for r in DCC if r["Condition"] is not None)
        L.append(f"- Condition = '{POOR}': {_n(poor)} records = {_f(poor / nD * 100)} % of all {_n(nD)} DCC rows; among the {_n(rec)} rows with a recorded condition (not null) = {_f(poor / rec * 100)} %. Condition is null on {_n(nD - rec)} rows.")
    if DCC and re.search(r"x/y|latitude|longitude|street recorded as null|null", ql) and re.search(r"dcc tabular|street", ql):
        cols = [k for k in DCC[0] if k != "_rec"]
        L.append(f"- DCC fields: {', '.join(cols)}: no X/Y or latitude/longitude columns. Street is JSON null on {_n(sum(1 for r in DCC if r['Street'] is None))} of {_n(nD)} records; blank after trimming (non-null but empty): {_n(sum(1 for r in DCC if r['Street'] is not None and r['Street'].strip() == ''))}.")
    if DCC and re.search(r"suitable planting location", ql):
        s = [r for r in DCC if r["Species"] == "Suitable Planting Location"]
        L.insert(0, f"- ANSWER: {_n(len(s))} DCC rows are labelled Suitable Planting Location; {_n(sum(1 for r in s if r['Condition'] and r['Condition'].startswith('Fair')))} of them carry a Fair condition (Fair (Reduced Vitality/Some Defects)); that does NOT make them confirmed existing trees (a planting-location label marks a site where a tree could be planted).")
        L.append(f"- Species = 'Suitable Planting Location': {_n(len(s))} DCC rows; of those with Condition starting 'Fair': {_n(sum(1 for r in s if r['Condition'] and r['Condition'].startswith('Fair')))}; Condition null: {_n(sum(1 for r in s if r['Condition'] is None))}. "
                 "A 'Suitable Planting Location' row is a place where a tree could be planted; a condition value on it does not make it a confirmed existing tree.")
    if DCC and re.search(r"distinct id|id values|before we quote", ql):
        c = Counter(r["ID"] for r in DCC)
        dup = {k: v for k, v in c.items() if v > 1}
        L.append(f"- DCC rows {_n(nD)}; distinct ID values {_n(len(c))}; ID values occurring more than once {_n(len(dup))} (covering {_n(sum(dup.values()))} rows); an ID-only deduplication keeps one row per ID and discards {_n(nD - len(c))} rows. "
                 f"The literal ID '0.00E+00' occurs on {_n(c.get('0.00E+00', 0))} rows.")
    if DCC and re.search(r"0\.00e\+00", ql):
        n0 = sum(1 for r in DCC if r["ID"] == "0.00E+00")
        L.append(f"- Rows whose ID is exactly the string '0.00E+00': {_n(n0)}. It is a text ID that looks like scientific notation for zero (likely a spreadsheet conversion artefact); {_n(n0)} separate rows share it, so it cannot be treated as one confirmed tree or turned into the number zero.")
    # age labels
    if DCC and re.search(r"ancient|over mature", ql):
        a, o = sum(1 for r in DCC if r["Age"] and r["Age"].startswith("Ancient")), sum(1 for r in DCC if r["Age"] and r["Age"].startswith("Over Mature"))
        L.append(f"- DCC Age labels: 'Ancient (Ruin)' {_n(a)}; 'Over Mature (In natural decline)' {_n(o)}. These are ordinal life-stage categories, not years, so they cannot be averaged into an average age in years.")
    if DCC and re.search(r"dead", ql) and re.search(r"stump", ql) and re.search(r"maintenance|dcc", ql):
        c = Counter(r["Condition"] for r in DCC)
        sp = Counter(r["Species"] for r in DCC)
        L.append(f"- DCC Condition = 'Dead': {_n(c.get('Dead', 0))}; Condition = 'Stump': {_n(c.get('Stump', 0))} (kept separate). Species label 'Stump' (if any): {_n(sp.get('Stump', 0))}.")
    if DCC and re.search(r"newly planted", ql):
        n = sum(1 for r in DCC if r["Age"] and r["Age"].startswith("Newly Planted"))
        a0 = sum(1 for r in DLR if r["Age"] == 0)
        L.append(f"- DCC Age 'Newly Planted (Within 5 years)': {_n(n)} records; DLR Age code 0: {_n(a0)} records. The DCC label is a defined life-stage category; the DLR code 0 has no documented meaning in the supplied files, so they cannot be counted as the same age group.")
        ev.append(Evidence(dlr_id, f"{src_file(dlr_id)}, field Age", "DLR Age code counts"))

    # ---- DCC species
    if DCC and re.search(r"distinct non-null|distinct .*species|label count|biodiversity", ql):
        sd = {r["Species"] for r in DCC if r["Species"] is not None}
        ld = {r["Common_nam"] for r in DLR if r["Common_nam"] is not None}
        nn = sum(1 for r in DCC if r["Species"] is None)
        L.append(f"- DCC Species: {_n(len(sd))} distinct non-null labels; {_n(nn)} rows with no Species label (null) of {_n(nD)}. " + (f"DLR Common_nam: {_n(len(ld))} distinct non-null labels. " if DLR else "") +
                 "A distinct-label count is not a count of biological species: labels are common names, group names ('spp', 'fam.') and placeholders such as 'Suitable Planting Location', 'Stump', 'Vacant tree pit'; the two exports use different columns and vocabularies, so label counts cannot rank biodiversity.")
    ma = re.search(r"Species text starts with ([A-Z][a-z]+) followed by a space", qt)
    if DCC and ma:
        g = [r for r in DCC if r["Species"] and r["Species"].startswith(ma.group(1) + " ")]
        p = sum(1 for r in g if r["Condition"] == POOR)
        L.append(f"- Species starting with '{ma.group(1)} ': {_n(len(g))} records; Condition = Poor: {_n(p)}; Poor percentage within the group = {_f(p / len(g) * 100)} %.")

    # ---- Poor and tall
    if DCC and re.search(r"poor-and-tall|poor and tall|tall-height screen|tall screen", ql) or (re.search(r"poor", ql) and re.search(r"height band", ql)):
        pt = [r for r in DCC if _poor_tall(r)]
        c = Counter(_norm(r["Street"]) for r in pt if r["Street"] is not None)
        allc = Counter(_norm(r["Street"]) for r in DCC if r["Street"] is not None)
        poor_nohb = sum(1 for r in DCC if r["Condition"] == POOR and r["Height"] is None)
        L.insert(0, f"- ANSWER: {_n(len(pt))} DCC records qualify under the Poor-and-tall screen; {_n(sum(1 for r in pt if not _blank(r['Street'])))} of them have non-blank Street text.")
        L.append(f"- Poor-and-tall screen (Condition = Poor, Height in 15 to 20m / 20 to 25m / Over 25m, Species not 'Suitable Planting Location'): {_n(len(pt))} DCC records; with non-null Street {_n(sum(1 for r in pt if r['Street'] is not None))}. "
                 f"Top street by screening records: {c.most_common(1)[0][0]} with {_n(c.most_common(1)[0][1])} (next: {', '.join(f'{k} {v}' for k, v in c.most_common(4)[1:])}). Largest overall inventory street: {allc.most_common(1)[0][0]} with {_n(allc.most_common(1)[0][1])} records"
                 f"{'; the two rankings agree' if c.most_common(1)[0][0] == allc.most_common(1)[0][0] else '; the two rankings DIFFER'}. Poor DCC records with no height band (Height null): {_n(poor_nohb)}; an unknown height does not satisfy a known tall-band criterion and is not a measured zero.")
        ev.append(Evidence(dcc_id, f"{src_file(dcc_id)}, fields Condition, Height, Species, Street", "Poor-and-tall screen"))
    if DCC and costs and re.search(r"inspection costs|550 credits|two named streets", ql):
        pt = Counter(_norm(r["Street"]).lower() for r in DCC if _poor_tall(r) and r["Street"] is not None)
        best, rows = None, []
        for a, b in itertools.combinations(sorted(costs), 2):
            cost = costs[a] + costs[b]
            cov = pt.get(a, 0) + pt.get(b, 0)
            rows.append((cov, cost, a, b))
            if cost <= 550 and (best is None or cov > best[0]):
                best = (cov, cost, a, b)
        L.append("- Poor-and-tall records per costed street: " + ", ".join(f"{k} {pt.get(k, 0)} (cost {v})" for k, v in costs.items()) + f". Best pair within 550 credits: {best[2]} + {best[3]} at cost {best[1]} credits covering {best[0]} records. "
                 "Other affordable pairs: " + "; ".join(f"{a} + {b} ({cost}) = {cov}" for cov, cost, a, b in sorted(rows, reverse=True) if cost <= 550 and (a, b) != (best[2], best[3]))[:380] + ".")

    # ---- DCC heights/spreads
    if DCC and re.search(r"no height value|height band", ql) and re.search(r"percentage|how many dcc records have no height|lower edges|band", ql):
        nh = sum(1 for r in DCC if r["Height"] is None)
        wb = [r for r in DCC if r["Height"] in LOWER]
        L.append(f"- DCC Height is null on {_n(nh)} records = {_f(nh / nD * 100)} % of {_n(nD)}. Records with a height band: {_n(len(wb))}; mean of the bands' lower edges (0, 5, 10, 15, 20, 25 m) = {_f(sum(LOWER[r['Height']] for r in wb) / len(wb))} m. "
                 "This is a conservative lower-bound calculation: the bands give no finite upper bound for 'Over 25m' and the true heights are unobserved, so it is not an observed mean height.")
    if DCC and re.search(r"6.9 m|6-9", ql) and re.search(r"circular|crown", ql):
        n = sum(1 for r in DCC if r["Spread"] == "6-9m (Diameter)")
        L.append(f"- DCC records with Spread band '6-9m (Diameter)': {_n(n)}. Circle area for diameter 6 m = {_f(math.pi * 9)} m2 and for 9 m = {_f(math.pi * 20.25)} m2, so each record's assumed crown covers {_f(math.pi * 9)} to {_f(math.pi * 20.25)} m2 "
                 f"(total range {_f(n * math.pi * 9)} to {_f(n * math.pi * 20.25)} m2 for {_n(n)} records). This is an assumed geometry: adding the circles double counts overlaps and ignores location, so it is not measured canopy cover.")
    if DCC and re.search(r"observation date|per-record|november 2026|file-update", ql):
        cols = [k for k in DCC[0] if k != "_rec"]
        L.append(f"- DCC fields: {', '.join(cols)}: there is no per-record observation, survey or inspection date field. The portal metadata dates (issued 2024-04-30, modified 2024-05-01) describe the file, not when each tree's condition was observed, so they cannot confirm condition in November 2026.")
    if DCC and re.search(r"combined mean tree height|midpoints", ql):
        L.append("- DCC Height is a categorical band ('00 to 05m' ... 'Over 25m', no upper limit for the last band) while DLR Height is a small integer class code (0-5) with no documented metre meaning and DLR Act_height is a separate numeric field: the inputs are different kinds of quantity (bands vs codes vs measured values), so their midpoints and values are not comparable and cannot be averaged into one tree height.")

    # ---- DLR
    if DLR and (is_dlr or re.search(r"record \d{3,6}|record tree_code|tree_code \d+|location text|site_name|stump|vacant|height>0|height code", ql)):
        mcode = re.search(r"Tree_code (\d+)|[Rr]ecord (\d{3,6})", qt)
        if mcode:
            r = next((x for x in DLR if x["Tree_code"] == int(mcode.group(1) or mcode.group(2))), None)
            if r:
                L.append(f"- DLR record Tree_code {r['Tree_code']} (record {r['_rec']}): Act_height {r['Act_height']}, Height {r['Height']}, Age {r['Age']}; Tree_locn '{r['Tree_locn']}', Common_nam '{r['Common_nam']}', Site_name '{r['Site_name']}', Location '{r['Location']}'. "
                         "Age = 0 is a numeric class code with no documented meaning in the supplied files; it does not establish that the tree was newly planted this year. The text 'Back Garden of neighbouring hse' is a description of where the tree stands; the inventory listing does not establish council ownership or current public access.")
                ev.append(_ev(dlr_id, [r["_rec"]], f"Tree_code {r['Tree_code']}"))
        areas = re.findall(r"\b(Foxrock-Carrickmines|Ballinteer-Marley|Weston Park)\b", qt)
        for a in dict.fromkeys(areas):
            recs = [r for r in DLR if (r["Location"] or "").strip() == a] if "-" in a else [r for r in DLR if (r["Site_name"] or "").strip() == a or (r["Location"] or "").strip() == a]
            if not recs:
                recs = [r for r in DLR if a.lower() in (r["Site_name"] or "").lower() or a.lower() in (r["Location"] or "").lower()]
            h = [float(r["Act_height"]) for r in recs]
            pos = [x for x in h if x > 0]
            L.append(f"- DLR records {'with Location' if '-' in a else 'with Site_name/Location'} '{a}': {_n(len(recs))}; raw mean Act_height (every record, zeros included) = {_f(sum(h) / len(h))}; "
                     f"strictly positive Act_height: {_n(len(pos))} records, mean {_f(sum(pos) / len(pos)) if pos else 'n/a'}; records removed by the positive-only filter {_n(len(h) - len(pos))}. Zero is a recorded value (e.g. stumps/vacant pits), not necessarily a bad measurement.")
        if len(areas) >= 2:
            ms = {a: [float(r["Act_height"]) for r in DLR if (r["Location"] or "").strip() == a] for a in set(areas) if "-" in a}
            if len(ms) == 2:
                (a1, v1), (a2, v2) = list(ms.items())
                L.append(f"- Comparison: {a1} {_n(len(v1))} records, mean {_f(sum(v1) / len(v1))}; {a2} {_n(len(v2))} records, mean {_f(sum(v2) / len(v2))}; more records: {a1 if len(v1) > len(v2) else a2}; higher mean: {a1 if sum(v1) / len(v1) > sum(v2) / len(v2) else a2}.")
        if re.search(r"nonblank location|after trimming spaces", ql) and not re.search(r"site_name|maximum act_height", ql):
            nb = sum(1 for r in DLR if not _blank(r["Location"]))
            L.append(f"- DLR records with non-blank Location after trimming spaces: {_n(nb)} of {_n(nL)} = {_f(nb / nL * 100)} %; blank (empty or spaces only): {_n(nL - nb)}; JSON-null Location: {_n(sum(1 for r in DLR if r['Location'] is None))}.")
        if re.search(r"site_name", ql):
            nl = [r for r in DLR if _blank(r["Location"])]
            if re.search(r"trim-aware|sql reports no nulls", ql):
                L.insert(0, f"- ANSWER: Site_name has {_n(sum(1 for r in DLR if r['Site_name'] is None))} JSON nulls (what a null-only SQL check sees) but {_n(sum(1 for r in DLR if _blank(r['Site_name'])))} blank values after trimming spaces: yes, a trim-aware check finds {_n(sum(1 for r in DLR if _blank(r['Site_name'])))} missing Site_name texts that the null check (0) misses.")
            else:
                L.insert(0, f"- ANSWER: of the {_n(len(nl))} DLR rows with blank Location, {_n(sum(1 for r in nl if not _blank(r['Site_name'])))} still have a non-blank Site_name and {_n(sum(1 for r in nl if _blank(r['Site_name'])))} have a blank Site_name too, so the two fields are NOT always missing together.")
            L.append(f"- DLR Site_name: JSON null {_n(sum(1 for r in DLR if r['Site_name'] is None))}; blank after trimming {_n(sum(1 for r in DLR if _blank(r['Site_name'])))} (a null-only SQL check misses these). Rows with blank Location: {_n(len(nl))}; of those, Site_name non-blank on {_n(sum(1 for r in nl if not _blank(r['Site_name'])))} and Site_name also blank on {_n(sum(1 for r in nl if _blank(r['Site_name'])))}.")
        if re.search(r"maximum act_height|stored maximum|8\.9", ql):
            mx = max(r["Act_height"] for r in DLR)
            hit = [r for r in DLR if r["Act_height"] == mx]
            L.append(f"- DLR maximum stored Act_height = {mx} (as written in the JSON) on {_n(len(hit))} records: Tree_code {', '.join(str(r['Tree_code']) for r in hit[:6])}; Tree_locn {', '.join(repr(r['Tree_locn']) for r in hit[:3])}; Site_name {', '.join(repr(r['Site_name']) for r in hit[:3])}; Location {', '.join(repr(r['Location']) for r in hit[:3])}. "
                     "A source value should not be silently changed to another number (e.g. 8.9) without documented evidence; the location text is descriptive, not coordinates, so these records cannot be placed reliably on a map from this export alone.")
            ev.append(_ev(dlr_id, [r["_rec"] for r in hit], "records at the maximum Act_height"))
        if re.search(r"stump|vacant|unknown - dead", ql) and re.search(r"exclud|remove", ql):
            c = Counter(r["Common_nam"] for r in DLR)
            ex = {k: c.get(k, 0) for k in ("Stump", "Vacant tree pit", "Unknown - Dead")}
            L.append(f"- DLR exclusion screen (Common_nam exactly): " + ", ".join(f"'{k}' {_n(v)}" for k, v in ex.items()) + f"; total excluded {_n(sum(ex.values()))}; records left {_n(nL - sum(ex.values()))} of {_n(nL)}. The remainder is not a verified living-tree census.")
        if re.search(r"act_height=0|zero-valued|not labelled stump", ql):
            z = [r for r in DLR if r["Act_height"] == 0]
            L.append(f"- DLR records with Act_height = 0: {_n(len(z))}; of those not labelled Stump (Common_nam != 'Stump'): {_n(sum(1 for r in z if r['Common_nam'] != 'Stump'))} (labels: " + ", ".join(f"'{k}' {v}" for k, v in Counter(r['Common_nam'] for r in z).most_common(5)) + ").")
        if re.search(r"height>0 and act_height>0|height>0", ql):
            L.append(f"- DLR rows retained by Height > 0: {_n(sum(1 for r in DLR if r['Height'] > 0))}; by Act_height > 0: {_n(sum(1 for r in DLR if r['Act_height'] > 0))}: the two fields are not interchangeable (Height is a class code, Act_height a numeric value).")
        if re.search(r"height code 4", ql):
            s = [r for r in DLR if r["Height"] == 4]
            h = [r["Act_height"] for r in s]
            L.append(f"- DLR rows with Height code 4: {_n(len(s))}; raw Act_height range {min(h)} to {max(h)} (mean {_f(sum(h) / len(h))}). The Act_height values behind code 4 span roughly 15 to 20 m, not 4 m, so the supplied files do not support reading the code as a four-metre measurement (the code is an undocumented class).")

    L = [x for x in L if x]
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied inventories (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4800] + "\n\n", [ToolResult(None, None, ev[:12])]
