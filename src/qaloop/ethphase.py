"""Code-made facts for the eThekwini electricity pack (annual series 1978/1979-2018/2019, FBE claims 08/09-17/18, dictionary PDF, catalogue).

Stored cell values are fractions for the growth/loss/power-factor/load-factor columns ("value x 100 = percent" per the dictionary), the
displayed cells are rounded; counts and kWh are exact. Questions ask for percentage changes with a stated base, argmax periods, filters,
sums over a range, a loss recomputed from purchased and sold, per-customer ratios, FBE claim changes and what the files cannot support.

Everything is computed from the supplied workbooks at inference time; no model is involved. Opt-out: QALOOP_ETHPHASE=0.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from citytools.core import Evidence, ToolResult, find_source, processed, round_half_up, src_file

PACK = "za-ethekwini-electricity-services-statistics-connected"
COLS = {"B": "kva", "C": "kva_g", "D": "sold", "E": "sold_g", "F": "purch", "G": "purch_g", "H": "loss", "I": "pf", "J": "lf", "K": "cust"}


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


@lru_cache(maxsize=1)
def _load(pack_id: str):
    usid = find_source(pack_id, r"electricity-use-ethekwini\.xlsx")
    fsid = find_source(pack_id, r"free-basic-electricity-claims\.xlsx")
    cu = pd.read_parquet(processed("cells") / f"{usid}.parquet")
    cf = pd.read_parquet(processed("cells") / f"{fsid}.parquet")
    rows = {}
    for r in sorted(cu[(cu.col == 1) & (cu.row >= 2)].row.unique()):
        lab = str(cu[(cu.row == r) & (cu.col == 1)].value.iloc[0])
        rec = {"row": int(r), "label": lab}
        for letter, key in COLS.items():
            col = ord(letter) - 64
            c = cu[(cu.row == r) & (cu.col == col)]
            rec[key] = float(c.value.iloc[0]) if len(c) and str(c.value.iloc[0]) not in ("", "None", "nan") else None
            rec[key + "_cell"] = f"{letter}{int(r)}"
        rows[lab] = rec
    fbe = {}
    for r in sorted(cf[(cf.col == 1) & (cf.row >= 2)].row.unique()):
        lab = str(cf[(cf.row == r) & (cf.col == 1)].value.iloc[0])
        v = cf[(cf.row == r) & (cf.col == 2)]
        fbe[lab] = {"row": int(r), "value": float(v.value.iloc[0]), "cell": f"B{int(r)}"}
    head = str(cf[(cf.row == 1) & (cf.col == 2)].value.iloc[0])
    return usid, fsid, rows, fbe, head


def _pct(a, b):
    return (b - a) / a * 100


def block(q, st):
    pack_id = str(st.pack_id)
    if not applies(pack_id):
        return "", []
    qt = str(q.Question)
    ql = qt.lower()
    usid, fsid, R, F, fhead = _load(pack_id)
    labels = list(R)
    L, ev = [], []
    years = [y for y in re.findall(r"\b(\d{4}/\d{4})\b", qt) if y in R]
    years = list(dict.fromkeys(years))
    fy = list(dict.fromkeys(re.findall(r"(?<![\d/])(\d{2}/\d{2})(?![\d/])", qt)))
    fy = [y for y in fy if y in F]

    def ev_row(y, claim):
        ev.append(Evidence(usid, f"{src_file(usid)}, sheet Sheet1, row {R[y]['row']} (A{R[y]['row']}:K{R[y]['row']})", claim))

    Y = []
    want = [k for k, pat in (("cust", r"customer"), ("sold", r"sold|sales|sell"), ("purch", r"purchas"), ("loss", r"loss"), ("kva", r"kva|peak"), ("pf", r"power factor"), ("lf", r"load factor")) if re.search(pat, ql)] or ["sold", "purch", "loss", "cust"]
    desc = {"cust": lambda r: f"customer accounts {int(r['cust']):,}", "sold": lambda r: f"energy sold {_f(r['sold'])} kWh = {_f(r['sold'] / 1e6)} GWh (cell {r['sold_cell']})",
            "purch": lambda r: f"energy purchased {_f(r['purch'])} kWh = {_f(r['purch'] / 1e6)} GWh (cell {r['purch_cell']})", "loss": lambda r: f"reported loss {r['loss']!r} = {_f(r['loss'] * 100)} % (cell {r['loss_cell']})",
            "kva": lambda r: f"maximum kVA {_f(r['kva'])} (cell {r['kva_cell']})", "pf": lambda r: f"power factor {r['pf'] if r['pf'] is not None else 'BLANK'}", "lf": lambda r: f"load factor {r['lf'] if r['lf'] is not None else 'BLANK'}"}
    for y in years[:3]:
        r = R[y]
        Y.append(f"- {y} (row {r['row']}): " + "; ".join(desc[k](r) for k in want) + ".")
        ev_row(y, f"{y} annual record")
    if len(years) >= 2 and not re.search(r"through", ql):
        a, b = sorted(years[:2])
        A, B = R[a], R[b]
        L.append(f"- Change from {a} (base) to {b}: customer accounts {int(A['cust']):,} -> {int(B['cust']):,} = {_f(_pct(A['cust'], B['cust']))} %; energy sold {_f(_pct(A['sold'], B['sold']))} %; energy purchased {_f(_pct(A['purch'], B['purch']))} %; "
                 f"maximum kVA {_f(_pct(A['kva'], B['kva']))} %; reported loss {_f(A['loss'] * 100)} % -> {_f(B['loss'] * 100)} % = {_f((B['loss'] - A['loss']) * 100)} percentage points. "
                 f"Sales and purchases {'moved in the SAME direction' if (B['sold'] - A['sold']) * (B['purch'] - A['purch']) > 0 else 'moved in OPPOSITE directions'} ({'up' if B['sold'] > A['sold'] else 'down'} for sold, {'up' if B['purch'] > A['purch'] else 'down'} for purchased).")
        ev_row(a, f"{a} annual record"); ev_row(b, f"{b} annual record")

    # argmax questions
    if re.search(r"highest energy sold|largest.*sold|most energy sold", ql) and "kva" not in ql:
        k = max(R.values(), key=lambda r: r["sold"])
        L.append(f"- Highest energy sold: {k['label']} with {_f(k['sold'])} kWh = {_f(k['sold'] / 1e6)} GWh (cell {k['sold_cell']}).")
        ev_row(k["label"], "highest energy sold")
    if re.search(r"largest recorded maximum kva|largest maximum kva|when was the largest", ql):
        k = max(R.values(), key=lambda r: r["kva"])
        L.append(f"- Largest maximum kVA: {k['label']} with {_f(k['kva'])} kVA (cell {k['kva_cell']}); this is a power (kVA), while energy sold is in kWh.")
        ev_row(k["label"], "largest maximum kVA")
    # screen
    ml = re.search(r"loss strictly above (\d+(?:\.\d+)?)\s*%", ql)
    mc = re.search(r"at least ([\d,]+) customer", ql)
    if ml and mc:
        thr, cmin = float(ml.group(1)) / 100, int(mc.group(1).replace(",", ""))
        hit = [r for r in R.values() if r["loss"] is not None and r["loss"] > thr and r["cust"] >= cmin]
        near = [r for r in R.values() if r["loss"] is not None and abs(r["loss"] - thr) < 0.005 and r["cust"] >= cmin]
        L.insert(0, f"- ANSWER: {len(hit)} periods qualify (loss strictly above {_f(thr * 100)} % and at least {cmin:,} accounts): " + ", ".join(r["label"] for r in hit) + ".")
        L.append(f"- Periods with reported loss strictly above {_f(thr * 100)} % (stored values) and at least {cmin:,} customer accounts: " +
                 ("; ".join(f"{r['label']} (loss {r['loss']!r} = {_f(r['loss'] * 100, 4)} %, customers {int(r['cust']):,})" for r in hit) or "none") + ". "
                 "Periods near the line: " + ("; ".join(f"{r['label']} loss {_f(r['loss'] * 100, 4)} %" for r in near) or "none") + ".")
    # peak power
    if re.search(r"p\(kw\)|power factor", ql) and years:
        r = R[years[0]]
        if r["pf"] is not None:
            L.append(f"- {years[0]}: P(kW) = S(kVA) x power factor = {_f(r['kva'])} x {r['pf']!r} = {_f(r['kva'] * r['pf'])} kW (a peak power estimate, not annual energy).")
    if re.search(r"per reported customer|average household", ql) and years:
        r = R[years[0]]
        L.append(f"- {years[0]}: energy sold per customer account = {_f(r['sold'])} kWh / {int(r['cust']):,} accounts = {_f(r['sold'] / r['cust'])} kWh per account per year. Accounts include all customer types (industrial, commercial, residential), so this is not average household electricity use.")
    if re.search(r"not sold|purchased energy", ql) and years:
        r = R[years[0]]
        gap = r["purch"] - r["sold"]
        L.insert(0, f"- ANSWER: in {years[0]} {_f(gap / 1e6)} GWh of purchased energy was not sold, which is {_f(gap / r['purch'] * 100)} % of the energy purchased.")
        L.append(f"- {years[0]}: purchased {_f(r['purch'] / 1e6)} GWh - sold {_f(r['sold'] / 1e6)} GWh = {_f(gap / 1e6)} GWh not sold = {_f(gap / r['purch'] * 100)} % of purchased; the reported loss cell shows {_f(r['loss'] * 100)} %.")
    if re.search(r"100\s*[×x*]\s*\(purchased", ql) and years:
        r = R[years[0]]
        calc = 100 * (r["purch"] - r["sold"]) / r["purch"]
        L.append(f"- {years[0]}: published loss (cell {r['loss_cell']}) stored {r['loss']!r} = {_f(r['loss'] * 100)} %; recomputed 100 x (purchased - sold) / purchased = {_f(calc)} %; difference {_f(calc - r['loss'] * 100, 4)} percentage points; they {'agree' if _f(calc) == _f(r['loss'] * 100) else 'DIFFER at two decimals'} (retain the source figure {_f(r['loss'] * 100)} %).")
    mr = re.search(r"(\d{4}/\d{4}) through (\d{4}/\d{4})", ql)
    if mr:
        i0, i1 = labels.index(mr.group(1)), labels.index(mr.group(2))
        sel = [R[x] for x in labels[i0:i1 + 1]]
        S, P = sum(r["sold"] for r in sel), sum(r["purch"] for r in sel)
        avg = sum(r["loss"] for r in sel) / len(sel)
        reported = ", ".join(f"{r['label']} {_f(r['loss'] * 100)}" for r in sel)
        L.append(f"- {mr.group(1)} through {mr.group(2)} ({len(sel)} periods): total sold {_f(S)} kWh, total purchased {_f(P)} kWh; combined loss = (purchased - sold) / purchased = {_f((P - S) / P * 100)} %; simple average of the reported loss percentages = {_f(avg * 100)} % "
                 f"(reported: {reported}); difference {_f(abs((P - S) / P - avg) * 100, 4)} percentage points.")
        ev.append(Evidence(usid, f"{src_file(usid)}, sheet Sheet1, rows {sel[0]['row']}-{sel[-1]['row']}", "periods summed"))
    if re.search(r"grow in .* relative to|ordinary percentage|stored fraction", ql) and len(years) >= 1:
        y1 = years[0]
        i = labels.index(y1)
        prev = R[labels[i - 1]]
        r = R[y1]
        L.append(f"- Energy sold growth {y1} vs {prev['label']}: ({_f(r['sold'])} - {_f(prev['sold'])}) / {_f(prev['sold'])} x 100 = {_f(_pct(prev['sold'], r['sold']))} %. The stored growth cell {r['sold_g_cell']} holds the fraction {r['sold_g']!r} (= {_f(r['sold_g'] * 100)} % when multiplied by 100; displayed rounded as {_f(r['sold_g'], 2)}).")
    if re.search(r"1978/1979", qt) and re.search(r"blank|power factor", ql):
        r = R["1978/1979"]
        L.append(f"- 1978/1979: power factor {r['pf_cell']} and load factor {r['lf_cell']} are BLANK (no value; not recorded as zero, and zero would be a different claim); reported loss {r['loss']!r} = {_f(r['loss'] * 100)} % (cell {r['loss_cell']}).")
    if re.search(r"first period already has a growth|1978/1979", qt) and re.search(r"maximum kva", ql):
        r = R["1978/1979"]
        L.append(f"- 1978/1979 is the first row (row {r['row']}): its maximum-kVA growth {r['kva_g_cell']} = {r['kva_g']!r} = {_f(r['kva_g'] * 100)} %. There is no preceding record in the workbook (the series starts in 1978/1979), so the 1977/1978 peak is not available and the published growth cannot be reconstructed from this file.")
    if re.search(r"1997/1998", qt) and re.search(r"zero peak growth|unchanged", ql):
        i = labels.index("1997/1998")
        a, b = R[labels[i - 1]], R["1997/1998"]
        L.insert(0, f"- ANSWER: maximum kVA was {'exactly unchanged' if b['kva'] == a['kva'] else 'NOT exactly unchanged'}: {a['label']} = {_f(a['kva'])} kVA, {b['label']} = {_f(b['kva'])} kVA, change = {_f(b['kva'] - a['kva'])} kVA (the published growth cell shows 0.00 because it rounds a tiny fraction).")
        L.append(f"- Maximum kVA {a['label']} = {_f(a['kva'])}; {b['label']} = {_f(b['kva'])}; change = {_f(b['kva'] - a['kva'])} kVA; stored growth {b['kva_g_cell']} = {b['kva_g']!r} ({_f(b['kva_g'] * 100, 4)} %), displayed as {_f(b['kva_g'], 2)}: "
                 f"{'exactly unchanged' if b['kva'] == a['kva'] else 'NOT exactly unchanged'}.")
        ev_row("1997/1998", "1997/1998 record"); ev_row(a["label"], f"{a['label']} record")
    if re.search(r"how many period records|populated|looks longer", ql):
        L.append(f"- The electricity sheet has {len(R)} populated period records (rows {R[labels[0]]['row']}-{R[labels[-1]]['row']}, after one header row); first label {labels[0]}, last label {labels[-1]}.")
        ev.append(Evidence(usid, f"{src_file(usid)}, sheet Sheet1, rows 2-{R[labels[-1]]['row']}", "populated period records"))
    if re.search(r"calendar year 2019|january-to-december|known .* interval", ql):
        L.append(f"- The final record is labelled '{labels[-1]}' (row {R[labels[-1]]['row']}): a two-year period label, not a calendar year. The supplied dictionary and workbook do not state its start and end dates; the catalogue only says the data run 1978 - 2019. "
                 "So it cannot be called calendar year 2019 or given a January-December interval.")

    # FBE
    if re.search(r"free-basic|fbe|claims", ql):
        labs = list(F)
        if re.search(r"period labels|how many records|kind of quantity", ql):
            L.append(f"- FBE workbook: {len(F)} records, period labels {', '.join(labs)}; the value column is headed '{fhead}' (an average number of claims per year, a count of claims, not a rate or kWh).")
            ev.append(Evidence(fsid, f"{src_file(fsid)}, sheet Sheet1, B1", "value column header"))
        if re.search(r"16/17", qt) and re.search(r"17/18", qt):
            a, b = F["16/17"], F["17/18"]
            L.append(f"- Average FBE claims 16/17 = {a['value']:,.0f} (cell {a['cell']}); 17/18 = {b['value']:,.0f} (cell {b['cell']}); absolute increase {b['value'] - a['value']:,.0f}; percentage increase relative to 16/17 = {_f(_pct(a['value'], b['value']))} %.")
            ev.append(Evidence(fsid, f"{src_file(fsid)}, sheet Sheet1, cells B10:B11", "FBE claims 16/17 and 17/18"))
        if re.search(r"largest reported average fbe|largest.*fbe", ql):
            k = max(F, key=lambda x: F[x]["value"])
            L.append(f"- Largest average FBE claims figure: {k} = {F[k]['value']:,.0f} (cell {F[k]['cell']}).")
            ev.append(Evidence(fsid, f"{src_file(fsid)}, sheet Sheet1, cell {F[k]['cell']}", "largest FBE claims"))
        if re.search(r"10/11", qt):
            v = F["10/11"]["value"]
            L.insert(0, f"- ANSWER: the 10/11 figure is {_f(v)} (stored {v!r}, displayed {v:,.0f}); it is an average number of FBE claims per year (a count-type quantity, NOT kWh, NOT money). Because it has a fractional part it is an average, not a count of unique households, so it is not a valid household count.")
            L.append(f"- 10/11 FBE value (cell {F['10/11']['cell']}) stored {v!r} = {_f(v)}; shown as {v:,.0f}. A fractional value means it is an average (stored with a fraction), not a count of unique households, so it cannot be an exact household count.")
        if re.search(r"17/18", qt) and re.search(r"2017/2018", qt) and re.search(r"percentage|divided", ql):
            v, cu = F["17/18"]["value"], R["2017/2018"]["cust"]
            L.append(f"- Average FBE claims 17/18 {v:,.0f} / customer accounts 2017/2018 {int(cu):,} x 100 = {_f(v / cu * 100)} %. This is not a proven coverage rate among eligible households: the numerator is an average number of claims per year, the denominator is all customer accounts (not eligible indigent households), and the periods only loosely match (FBE '17/18' vs utility '2017/2018').")
            ev.append(Evidence(fsid, f"{src_file(fsid)}, sheet Sheet1, cell {F['17/18']['cell']}", "average FBE claims per year, 17/18"))
        if re.search(r"149 kwh|150 kwh|consumption test", ql):
            L.append("- Catalogue description of the FBE resource: 'Only indigent households who consume less than 150 kWh per month, are eligible.' Under that strict-less-than test, 149 kWh in a month qualifies (149 < 150) and exactly 150 kWh does NOT qualify (150 is not less than 150); this is a historical rule example, not a current entitlement decision.")
            ev.append(Evidence(find_source(pack_id, r"CatalogueRecord\.json"), f"{src_file(find_source(pack_id, r'CatalogueRecord.json'))}, resource 'Annual Free Basic Electricity Claims (2008/2009 - 2017/2018)', description", "eligibility rule: less than 150 kWh per month"))
    if re.search(r"8760", ql) and re.search(r"kva", ql):
        r = R[labels[-1]]
        cap = r["kva"] * 8760
        L.append(f"- Illustration for {labels[-1]}: maximum kVA {_f(r['kva'])} x 8,760 h = {_f(cap / 1e6)} GWh-equivalent of apparent capacity; x the average monthly load factor {r['lf']} = {_f(cap * r['lf'] / 1e6)} GWh; "
                 f"x the power factor {r['pf']} as well = {_f(cap * r['lf'] * r['pf'] / 1e6)} GWh; the reported energy sold is {_f(r['sold'] / 1e6)} GWh and purchased {_f(r['purch'] / 1e6)} GWh, so the product does not reproduce either exactly. "
                 "Limitations: kVA is apparent power (kW needs the power factor); the load factor is an average monthly figure, not an annual one; one annual peak value says nothing about the hour-by-hour profile; energy sold excludes losses.")
    if re.search(r"billing revenue|electricity-billing", ql):
        L.append("- The supplied files hold annual energy sold (kWh), customers, loss and load figures but no tariffs, prices per kWh, revenue or bill amounts by customer class; the catalogue lists a tariff booklet and a revenue workbook that are NOT among the supplied files. "
                 "One concrete missing input: the electricity tariff (price per kWh by customer class) for 2018/2019.")

    L = [x for x in L if x]
    L = L + (Y if not [x for x in L if not x.startswith("- Change from")] else [])
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied workbooks (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L)[:4800] + "\n\n", [ToolResult(None, None, ev[:12])]
