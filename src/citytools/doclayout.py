"""Tables of a PDF as one searchable fact line per row (non-generative: `pdftotext -layout` + position rules).

A PDF stores text at x,y positions and knows nothing about rows or columns. `pdftotext -layout` keeps the horizontal gaps, so a
table line can be cut into cells at runs of two or more spaces. This module

  * finds each table by its caption ("Table 4. ..."), reads the header cells and the data rows below it,
  * joins wrapped cells (a value cut over two lines: "98.56[98.23–" + "98.96]"),
  * keeps the group headings that stand alone above a block of rows,
  * writes one fact line per row that carries the caption, group, row label and every column header with its value,
  * splits "n (%)" cells into count and percentage and gives the implied denominator.

Nothing is written by hand and no question is read: the same rules run on every PDF. The store is built by
`scripts/build_docstore.py` into data/index/docstore_<SRC>.json and read by `docstore.py`.
"""
from __future__ import annotations

import re
import subprocess

CAPTION = re.compile(r"^\s*(Table|TABLE)\s+(\d+|[IVX]+)\s*[.:]?\s+\S")
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
CELL_SPLIT = re.compile(r"\s{2,}")
COUNT_PCT = re.compile(r"^(-?\d[\d,]*)\s*\((-?\d+(?:\.\d+)?)\s*%?\)$")


def pages_layout(path: str) -> list[str]:
    out = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=False).stdout
    return out.split("\f")


def _cells(line: str) -> list[tuple[int, str]]:
    """[(start column, text)] for the cells of one layout line."""
    out, pos = [], 0
    for m in re.finditer(r"\S(?:.*?\S)?(?=\s{2,}|\s*$)", line):
        out.append((m.start(), m.group(0)))
    return out


def _is_value(s: str) -> bool:
    s = s.strip()
    return bool(re.fullmatch(r"[<>≤≥~±+-]?\s*\d[\d,]*(?:\.\d+)?\s*%?(?:\s*[\[(].*[\])]?)?", s)) or s in {"-", "–", "—", "n/a", "NA", "[z]"}


def _has_digit(s: str) -> bool:
    return any(c.isdigit() for c in s)


def _prose(line: str) -> bool:
    """A body-text line: long, with ordinary single spaces and no wide gaps."""
    t = line.strip()
    return len(t) > 70 and not re.search(r"\s{3,}", t)


def _num(s: str) -> float | None:
    m = NUM.search(s.replace(" ", ""))
    try:
        return float(m.group(0).replace(",", "")) if m else None
    except ValueError:
        return None


CLOSER = re.compile(r"^[\d.,]*[\])]?[\d.,\]) %–-]*$")


def _open_cell(c: list) -> bool:
    t = c[1]
    return t.count("[") > t.count("]") or t.count("(") > t.count(")") or t.endswith(("–", "-", ","))


def _merge_continuation(rows: list[dict], cells: list[tuple[int, str]]) -> bool:
    """A line without a row label whose cells finish values left open on the previous row ('98.56[98.23–' + '98.96]')."""
    if not rows:
        return False
    rest = [c for c in cells if not CLOSER.match(c[1])]
    cells = [c for c in cells if CLOSER.match(c[1])]
    if not cells or any(not re.fullmatch(r"[A-Za-z][A-Za-z \-]*", t) or st >= min(c[0] for c in cells) for st, t in rest):
        return False                                             # a left-hand word (second line of 'North Eastern') is allowed
    prev = rows[-1]
    if not any(_open_cell(c) for c in prev["cells"]):
        return False
    done = False
    for st, t in cells:
        cand = [c for c in prev["cells"] if _open_cell(c)]
        best = min(cand, key=lambda c: abs(c[0] - st), default=None)
        if best is not None and abs(best[0] - st) <= 16:
            best[1] = best[1] + t
            done = True
    return done


def parse_page(text: str, page: int) -> list[dict]:
    """Tables on one layout page: {'caption','page','header':[(start,text)],'rows':[{'cells':[[start,text]...],'group'}]}."""
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        if not CAPTION.match(lines[i]):
            i += 1
            continue
        cap = [lines[i].strip()]
        j = i + 1
        while j < len(lines) and lines[j].strip() and not re.search(r"\s{3,}\S", lines[j]) and len(cap) < 6:
            cap.append(lines[j].strip())
            j += 1
        header, rows, group, blanks = [], [], "", 0
        while j < len(lines):
            ln = lines[j]
            if not ln.strip():
                blanks += 1
                if blanks >= 3 and rows:
                    break
                j += 1
                continue
            if CAPTION.match(ln):
                break
            if _prose(ln) and blanks >= 1 and rows:
                break
            blanks = 0
            cells = _cells(ln)
            if rows and _merge_continuation(rows, cells):
                j += 1
                continue
            vals = [c for c in cells if _is_value(c[1])]
            if not header and len(cells) >= 3 and len(vals) < max(1, len(cells) - 2):
                header = [(s, t) for s, t in cells]
            elif header and not rows and len(cells) >= 2 and len(vals) == 0 and len(cells) >= 3:
                header = header + [(s, t) for s, t in cells]       # second header line
            elif vals:
                rows.append({"cells": [[s, t] for s, t in cells], "group": group, "line": j})
            elif len(cells) == 1 and not _has_digit(cells[0][1][:3]) and len(cells[0][1]) < 120:
                if rows and _merge_continuation_label(rows, cells[0]):
                    pass
                else:
                    group = cells[0][1]
            elif rows and len(cells) <= 3:
                _merge_continuation_label(rows, cells[0])
            j += 1
        if rows:
            out.append({"caption": " ".join(cap), "page": page, "header": header, "rows": rows})
        i = max(j, i + 1)
    return out


def _merge_continuation_label(rows: list[dict], cell: tuple[int, str]) -> bool:
    """Second line of a wrapped row label (starts lowercase or at the label's indentation)."""
    st, t = cell
    prev = rows[-1]
    first = prev["cells"][0]
    if abs(first[0] - st) <= 4 and t[:1].islower() and len(prev["cells"]) >= 2 and not _is_value(first[1]):
        first[1] += " " + t
        return True
    return False


def _clean(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s


def row_facts(table: dict, file: str) -> list[dict]:
    """One fact per row: caption, group, row label, 'header: value' for each value cell, and count/percentage splits."""
    hdr = table["header"]
    cap = _clean(table["caption"])
    cap_short = re.sub(r'https?://\S+', '', cap)[:110].strip()
    n_stated = re.search(r"\b[nN]\s*=\s*([\d,]+)", cap)
    facts = []
    numbered = sum(bool(re.match(r"^(?:[A-Z][a-z]+(?: [A-Z][a-z]+)? )?\d{1,3}\s+\S", _clean(r["cells"][0][1]))) for r in table["rows"]) >= 0.5 * len(table["rows"])
    for r in table["rows"]:
        cells = r["cells"]
        # label = leading non-value cells; an integer id before a name is kept as part of the label
        lead = []
        k = 0
        while k < len(cells) and not (_is_value(cells[k][1]) and not re.fullmatch(r"\d{1,3}", cells[k][1].strip()) ) and not (k >= 1 and _is_value(cells[k][1])):
            lead.append(cells[k][1]); k += 1
        if len(lead) >= 3 and re.fullmatch(r"[A-Za-z][A-Za-z \-]*", lead[0]) and re.fullmatch(r"\d{1,3}", lead[1]):
            lead = lead[1:]                                          # province column: 'Coast 1 Mombasa' -> '1 Mombasa'
        if numbered:
            lead = [re.sub(r"^[A-Z][a-z]+(?: [A-Z][a-z]+)? (?=\d{1,3}\s+\S)", "", lead[0])] + lead[1:] if lead else lead
        label = re.sub(r"https?://\S+", "", _clean(" ".join(lead)) or _clean(cells[0][1])).strip()
        vals = cells[k:] if k < len(cells) else []
        if not vals:
            continue
        parts, splits, cols = [], [], []
        hcols = [_clean(h[1]) for h in hdr]
        for idx, (st, t) in enumerate(vals):
            col = ""
            if hcols and len(hcols) >= len(vals):
                col = hcols[len(hcols) - len(vals) + idx]          # values line up with the last header cells
            t = _clean(t)
            cols.append([col, t])
            parts.append(f"{col}: {t}" if col else t)
            m = COUNT_PCT.match(t)
            if m:
                cnt, pct = float(m.group(1).replace(",", "")), float(m.group(2))
                if pct > 0:
                    splits.append(f"{t} = count {int(cnt) if cnt == int(cnt) else cnt}, {pct}% (implied denominator {cnt / (pct / 100):.1f})")
        grp = _clean(r["group"])
        n_grp = re.search(r"\b[nN]\s*=\s*([\d,]+)", grp)
        n_val = int((n_grp or n_stated).group(1).replace(",", "")) if (n_grp or n_stated) else None
        text = f"{cap_short} | " + (f"{grp} | " if grp else "") + f"{label} | " + "; ".join(parts)
        if splits:
            text += " | " + "; ".join(splits)
        facts.append({"page": table["page"], "table": cap_short, "group": grp, "label": label, "text": text,
                      "cols": cols, "n": n_val, "locator": f"{file}, page {table['page']}, {cap_short.split('.')[0]} row {label}"})
    return facts


def tables_and_facts(path: str, file: str) -> list[dict]:
    facts = []
    for pno, txt in enumerate(pages_layout(path), start=1):
        for tb in parse_page(txt, pno):
            facts.extend(row_facts(tb, file))
    return facts
