"""Choose the spreadsheet sheet(s) for a question in code, so the small model does not have to.

Two stages:
  1. content gate  — does the sheet contain the years and the place/category labels the question names?
                      (row labels in the first columns, header cells). Sheets far below the best are dropped.
  2. order          — among the sheets that pass, order by
                      'rules'  : title-word overlap minus a penalty for qualifiers the question does not ask for
                                 (concessionary, per head, percentage of total, by local authority, …), or
                      'rerank' : a multilingual cross-encoder (default BAAI/bge-reranker-v2-m3, non-generative,
                                 run with sentence-transformers) scoring question × sheet card.

Mode comes from CITYTOOLS_SHEETRANK (default 'rules'); switch to 'rerank' only after notebook 03 §6 shows it is at
least as good on the gold sheets of Train + eval_core. Tuned on Train/eval_core only — never on Test material.
"""
from __future__ import annotations

import math
import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from .core import packs, sources, src_file

MODE = os.getenv("CITYTOOLS_SHEETRANK", "rules")
RERANKER = os.getenv("CITYTOOLS_RERANKER", "BAAI/bge-reranker-v2-m3")
SKIP_SHEETS = re.compile(r"(?:Cover_Sheet|Table_of_Contents|Contents|Cover|Notes)", re.I)
YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
GENERIC = {"total", "year", "years", "all", "other", "value", "values", "number", "count", "type", "area", "areas",
           "name", "code", "date", "month", "change", "notes", "note", "source", "unit", "units", "rest", "march"}

# (pattern in the sheet title, pattern in the question that licenses it). Penalised when the title has it and the
# question does not. A percentage the question asks to CALCULATE ("2025 as a percentage of 2019") does not license
# a "percentage of total" sheet.
QUALIFIERS = [
    (r"concession", r"concession|free travel|bus pass"),
    (r"per head|per capita|per person|per 1,?000|per resident", r"per head|per capita|per person|per resident|per 1,?000"),
    (r"percentage of|proportion of|% of|as a percentage|share of",
     r"(?:percentage|proportion|share|%) of (?:all|total|the total)|what share|what proportion|what percentage of (?:all|total)"),
    (r"elderly|disabled|older", r"elderly|disabled|older"),
    (r"youth|young|child", r"youth|young|child"),
    (r"by local authorit|local authority", r"local authorit|council|borough"),
    (r"\bpasses\b", r"\bpass(?:es)?\b"),
    (r"\bindex\b", r"\bindex\b"),
    (r"vehicle (?:miles|kilomet)", r"vehicle|mileage|miles|kilomet|km"),
    (r"\bfares?\b|revenue|receipts|cost", r"fare|revenue|receipt|cost|price|spend|£"),
    (r"\bstaff|employ", r"staff|employ|driver|worker"),
    (r"\bfleet|vehicles\b", r"fleet|vehicles|buses in service"),
    (r"per (?:passenger )?journey|per passenger|per vehicle|per km|per kilomet|per mile", r"per (?:passenger |bus )*journey|per passenger|per vehicle|per km|per kilomet|per mile"),
    (r"support|subsid|funding|grant|expenditure|reimburse", r"support|subsid|fund|grant|expenditure|spend|reimburse"),
    (r"constant prices|current prices|real terms", r"price|real terms|inflation|£|pence|cost|spend"),
    (r"occupancy", r"occupancy|load"),
]
_BOILER = re.compile(r"worksheet contains|shorthand is used|^Table [A-Z0-9]+$|statistics$|Accredited Official Statistics|"
                     r"refer to notes|^This (?:table|sheet)", re.I)


ABBREV = {"uk": "united kingdom", "gb": "great britain", "us": "united states", "usa": "united states",
          "nyc": "new york city", "eu": "european union"}
_EXCL = re.compile(r"\b(?:outside|excluding|excl\.?|except|other than|rest of|without|non-)\b", re.I)


def aliases(label: str, texts) -> list[str]:
    """Cell texts that a phrasing refers to: 'rest of England' → 'England outside London'; 'UK' → 'United Kingdom'."""
    lab = re.sub(r"\s+", " ", str(label)).strip()
    low = lab.lower()
    texts = [str(x).strip() for x in dict.fromkeys(texts) if str(x).strip()]
    out = []
    m = re.fullmatch(r"(?:the )?(?:rest|remainder) of (?:the )?(.+)", low)
    if m:
        x = m.group(1)
        out += [t for t in texts if re.search(rf"\b{re.escape(x)}\b", t, re.I) and _EXCL.search(t)]
    m = re.fullmatch(r"(.+?) (?:excluding|excl\.?|outside|except|without|minus|other than) (.+)", low)
    if m:
        a, b = m.groups()
        out += [t for t in texts if re.search(rf"\b{re.escape(a)}\b", t, re.I) and re.search(rf"\b{re.escape(b)}\b", t, re.I)
                and _EXCL.search(t)]
    if low in ABBREV:
        out += [t for t in texts if t.lower().startswith(ABBREV[low])]
    for k, v in ABBREV.items():
        if low == v:
            out += [t for t in texts if t.lower() == k]
    return sorted(dict.fromkeys(out), key=len)


def _fold(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _norm_label(s: str) -> str:
    s = _fold(s)
    s = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", s)            # [note 3], (millions)
    s = re.sub(r"[^\w\s&'-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _tokens(s: str) -> set:
    from .retrieve import tokens
    return set(tokens(s))


@lru_cache(maxsize=256)
def profiles(pack_id: str) -> pd.DataFrame:
    """One row per data sheet of the pack's spreadsheets: title, headers, row labels, years, label set, card."""
    from . import cells
    out = []
    for sid in packs().loc[pack_id, "source_ids"]:
        if sources().loc[sid, "family"] != "spreadsheet":
            continue
        df = cells._cells(sid)
        for sh in dict.fromkeys(df.sheet):
            if SKIP_SHEETS.fullmatch(str(sh)):
                continue
            d = df[df.sheet == sh]
            counts = d[d.row <= 15].groupby("row").size()
            hdr = int(counts.idxmax()) if len(counts) else 1
            disp = d.display.astype(str).str.strip()
            title = [x for x in disp[(d.col == 1) & (d.row < hdr)].tolist() if x and not _BOILER.search(x)]
            heads = [x for x in disp[(d.row.between(hdr - 2, hdr)) & (d.col >= 2)].tolist() if x]
            heads = list(dict.fromkeys(heads))
            body = d[(d.row > hdr) & (d.col <= 3)]
            rows = list(dict.fromkeys(x for x in body.display.astype(str).str.strip() if x))[:3000]
            labels = {_norm_label(x) for x in heads + rows}
            labels = {x for x in labels if len(x) >= 2 and not re.fullmatch(r"[\d\s.,%-]+", x)}
            years = {int(y) for x in heads + rows for y in YEAR.findall(str(x))}
            card = (" | ".join(title)[:300] + " || columns: " + " | ".join(heads[:25])[:400] +
                    " || rows: " + " | ".join(rows[:25])[:300])
            out.append({"source_id": sid, "file": src_file(sid), "sheet": sh, "title": " | ".join(title),
                        "headers": heads, "row_labels": rows, "labels": labels, "years": years, "card": card})
    return pd.DataFrame(out)


def question_entities(pack_id: str, question: str) -> tuple[set, set]:
    """Years named in the question, and pack labels (places, categories) that appear in it as whole phrases."""
    question = re.sub(r"[’']s\b", "", question)                       # "Helsinki's" → "Helsinki"
    years = {int(y) for y in YEAR.findall(question)}
    P = profiles(pack_id)
    if P.empty:
        return years, set()
    q = " " + _norm_label(question) + " "
    vocab = set().union(*P.labels)
    names = set()
    for lab in vocab:
        if lab in GENERIC or len(lab) < 3 or lab.isdigit():
            continue
        if f" {lab} " in q:
            names.add(lab)
    # keep only maximal matches ("england outside london" absorbs "england" and "london" when it is named)
    names = {n for n in names if not any(n != m and f" {n} " in f" {m} " for m in names)}
    return years, names


def _content(P: pd.DataFrame, years: set, names: set) -> np.ndarray:
    y = np.array([len(years & s) / len(years) if years else 0.0 for s in P.years])
    n = np.array([len(names & s) / len(names) if names else 0.0 for s in P.labels])
    return y + n


def _measure_line(title: str) -> str:
    """The unit/measure row of a title block, e.g. 'Passenger journeys (millions)' (last part with a bracketed unit)."""
    parts = [p.strip() for p in str(title).split(" | ") if p.strip()]
    for p in reversed(parts[1:]):
        if re.search(r"\([^)]*\)\s*$", p) or len(p) < 60:
            return p
    return ""


def _rules(P: pd.DataFrame, question: str) -> tuple[np.ndarray, list]:
    qt, ql = _tokens(question), _fold(question)
    score, why = [], []
    for t in P.title:
        main = str(t).split(" | ")[0]
        tt, mt = _tokens(main), _tokens(_measure_line(t))
        s = len(qt & tt) / math.sqrt(len(tt) + 1) + (len(qt & mt) / math.sqrt(len(mt)) if mt else 0.0)
        head = _tokens(re.split(r"\s(?:on|for|by|in|at|of)\s|\[|\(|:", main)[0])   # the measure: 'Operating revenue', 'Passenger miles'
        if head:
            s += 3.0 * len(qt & head) / len(head)
        pen = [tp for tp, qp in QUALIFIERS if re.search(tp, _fold(t)) and not re.search(qp, ql)]
        score.append(s - 1.5 * len(pen)); why.append(pen)
    return np.array(score), why


_CE = None


def reranker_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def _rerank(P: pd.DataFrame, question: str) -> np.ndarray:
    global _CE
    if _CE is None:
        from sentence_transformers import CrossEncoder
        _CE = CrossEncoder(RERANKER, max_length=512)
    s = np.asarray(_CE.predict([(question, c) for c in P.card], show_progress_bar=False), dtype=float)
    return 1 / (1 + np.exp(-s)) if (s.min() < 0 or s.max() > 1) else s


def _named(P: pd.DataFrame, question: str) -> np.ndarray:
    """A sheet named in the question wins; a file named in it keeps only that file's sheets in front."""
    ql = _fold(question)
    sheet_hit = np.array([bool(re.search(rf"(?<![\w]){re.escape(_fold(s))}(?![\w])", ql)) for s in P.sheet])
    file_hit = np.array([_fold(f) in ql or _fold(re.sub(r"\.[^.]+$", "", f)) + "." in ql for f in P.file])
    out = 100.0 * sheet_hit
    if file_hit.any():
        out = out + np.where(file_hit, 0.0, -30.0)
    return out


def rank(pack_id: str, question: str, mode: str | None = None, gate: float = 0.25) -> pd.DataFrame:
    """Sheets ordered for the question. Columns: source_id, file, sheet, title, content, order, score, passed, why."""
    mode = mode or MODE
    P = profiles(pack_id)
    if P.empty:
        return P
    years, names = question_entities(pack_id, question)
    P = P.copy()
    P["content"] = _content(P, years, names)
    best = P.content.max()
    P["passed"] = P.content >= best - gate if best > 0 else True
    if mode == "rerank" and reranker_available():
        P["order"], P["why"] = _rerank(P, question) * 3, [[] for _ in range(len(P))]
    else:
        P["order"], P["why"] = _rules(P, question)
    named = _named(P, question)
    P["score"] = P.order + 10 * P.passed.astype(float) + P.content + named
    P.attrs.update(years=sorted(years), names=sorted(names), mode=mode)
    return P.sort_values("score", ascending=False).reset_index(drop=True)


def block(pack_id: str, question: str, n: int = 3, card_chars: int = 1500) -> tuple[str, list]:
    """Prompt block naming the most likely sheet (with its card) and the runners-up. ('', []) for non-spreadsheet packs."""
    from .retrieve import pack_units
    R = rank(pack_id, question)
    if R.empty:
        return "", []
    top = R.head(n)
    U = pack_units(pack_id)
    lines = []
    for i, r in enumerate(top.itertuples()):
        if i == 0:
            c = U[(U.kind == "sheet_card") & (U.source_id == r.source_id) & U.locator.str.endswith(f"sheet {r.sheet}")]
            body = c.text.iloc[0][:card_chars] if len(c) else r.card
            lines.append(f"USE: source_id {r.source_id} · {r.file} · sheet {r.sheet}\n{body}")
        else:
            lines.append(f"alternative: source_id {r.source_id} · {r.file} · sheet {r.sheet} · {r.title[:110]}")
    hints = label_hints(R.iloc[0].source_id, R.iloc[0].sheet, question, pack_id)
    if hints:
        lines.insert(1, "Labels for this question in sheet " + R.iloc[0].sheet + " (use these exact labels):\n" + hints)
    head = "## Most likely sheet for this question (chosen by matching its years, labels and title)\n"
    return head + "\n".join(lines) + "\n\n", [f"{r.file}:{r.sheet}" for r in top.itertuples()]


_PHRASE = re.compile(r"\b(?:the )?(?:rest|remainder) of (?:the )?[A-Z][\w-]*(?: [A-Z][\w-]*)*|"
                     r"\b[A-Z][\w-]*(?: [A-Z][\w-]*)* (?:excluding|outside|except) [A-Z][\w-]*(?: [A-Z][\w-]*)*")


def label_hints(source_id: str, sheet: str, question: str, pack_id: str) -> str:
    """Map the question's wording to the sheet's own labels and cells:
    'rest of England' → column T 'England outside London' (T8); 'London' → column H; 2019 → row 23."""
    from . import cells
    d = cells._cells(source_id)
    d = d[d.sheet == sheet]
    counts = d[d.row <= 15].groupby("row").size()
    hdr = int(counts.idxmax()) if len(counts) else 1
    heads = d[(d.row.between(hdr - 2, hdr)) & (d.col >= 2)]
    rowl = d[(d.row > hdr) & (d.col == 1)]
    out, covered = [], []

    def where(text):
        h = heads[heads.display.astype(str).str.strip() == text]
        if len(h):
            c = h.iloc[0]
            letter = re.sub(r"\d+", "", c.cell)
            return f"column {letter} '{text}' (header {c.cell})"
        rr = rowl[rowl.display.astype(str).str.strip() == text]
        if len(rr):
            return f"row {int(rr.iloc[0].row)} '{text}'"
        return None

    texts = d.display.astype(str).tolist()
    B = blocks(source_id, sheet)
    block_labels = {}
    if B:
        kinds = list(dict.fromkeys(b["rows"] for b in B))
        out.append("- This sheet is a STACK OF BLOCKS: each block starts with a header row (column A = area, then years). "
                   "Pass block='<area>' to lookup / lookup_many.")
        for i, k in enumerate(kinds, 1):
            out.append(f"  block type {i} rows: " + ", ".join(k[:12]) + (" …" if len(k) > 12 else ""))
        for b in B:
            block_labels.setdefault(b["label"], []).append(f"row {b['header']} (type {kinds.index(b['rows']) + 1})")
        out.append("  blocks: " + "; ".join(f"'{k}' at {', '.join(v)}" for k, v in block_labels.items())[:900])
    for m in _PHRASE.finditer(question):
        ph = m.group(0)
        for a in aliases(ph, texts)[:1]:
            w = where(a.strip())
            if w:
                out.append(f"- '{ph}' → {w}"); covered.append(_norm_label(ph))
    years, names = question_entities(pack_id, question)
    norm_heads = {_norm_label(x): str(x).strip() for x in heads.display.astype(str)}
    norm_rows = {_norm_label(x): str(x).strip() for x in rowl.display.astype(str)}
    lower_blocks = {_norm_label(k): k for k in block_labels}
    for n in sorted(names):
        if any(f" {n} " in f" {c} " for c in covered):
            continue
        if n in lower_blocks:
            out.append(f"- '{n}' → block='{lower_blocks[n]}'")
            continue
        txt = norm_heads.get(n) or norm_rows.get(n)
        w = where(txt) if txt else None
        if w:
            out.append(f"- '{n}' → {w}")
    for y in sorted(years):
        w = where(str(y))
        if w:
            out.append(f"- {y} → {w}")
    return "\n".join(out)


def evaluate(df: pd.DataFrame, gold_col: str = "gold_sheets", mode: str | None = None) -> pd.DataFrame:
    """df rows: pack_id, Question, gold_sheets (set of sheet names). Adds top1, at1 (top sheet is gold), at3 (all gold in top 3)."""
    rows = []
    for r in df.itertuples():
        gold = set(getattr(r, gold_col))
        if not gold:
            continue
        R = rank(r.pack_id, r.Question, mode=mode)
        if R.empty:
            continue
        top = list(R.sheet.head(3))
        rows.append({"pack_id": r.pack_id, "Question": r.Question[:90], "gold": sorted(gold), "top3": top,
                     "at1": top[0] in gold, "at3": gold <= set(top), "years": R.attrs["years"], "names": R.attrs["names"],
                     **{k: getattr(r, k) for k in ("set", "template_id") if hasattr(r, k)}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ bilingual row labels (stacked-block sheets)
# Finnish workbook labels → English words a question may use. General vocabulary (not tied to any question).
FI_EN = {
    "asuminen": "residential housing dwelling households", "palvelut": "services service commercial",
    "teollisuus": "industry industrial", "yhteensä": "total overall all", "kaukolämpö": "district heating",
    "öljylämmitys": "oil heating", "sähkölämmitys": "electric electricity heating", "kulutussähkö": "electricity consumption",
    "liikenne": "traffic transport transportation", "teollisuus ja työkoneet": "industry machinery work machines",
}
_FI_EN_FOLDED = {_norm_label(k): v for k, v in FI_EN.items()}
AREA_ALIASES = {"pks": ["metropolitan", "capital region", "helsinki metropolitan", "greater helsinki", "pks"]}


def translate_row(label: str, candidates) -> str | None:
    """Best candidate row label for an English phrasing ('residential' → 'Asuminen', 'total' → 'Yhteensä').
    Exact (accent-folded) match first; otherwise every word of the phrasing must occur in the candidate's English gloss,
    and the shortest gloss wins ('industry' → 'Teollisuus', not 'Teollisuus ja työkoneet')."""
    cand = {_norm_label(c): str(c).strip() for c in candidates}
    nl = _norm_label(label)
    if nl in cand:
        return cand[nl]
    words = {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in re.findall(r"[a-zåäö]+", _fold(label)) if w not in
             {"the", "of", "sector", "energy", "use", "consumption", "total"} or nl in {"total", "total energy", "total consumption"}}
    best = None
    for c, orig in cand.items():
        gloss = _FI_EN_FOLDED.get(c)
        if not gloss:
            continue
        g = {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in gloss.split()}
        if words and words <= g and (best is None or len(g) < best[0]):
            best = (len(g), orig)
    return best[1] if best else None


def area_label(label: str, areas) -> str | None:
    """A block label named by the phrasing ('metropolitan area' → 'PKS'; 'helsinki' → 'Helsinki')."""
    nl = _norm_label(label)
    amap = {_norm_label(a): a for a in areas}
    if nl in amap:
        return amap[nl]
    for key, words in AREA_ALIASES.items():
        if key in amap and any(w in nl for w in words if w != key) and nl not in {"helsinki"}:
            return amap[key]
    return None


# ------------------------------------------------------------------ sheet structure helpers (used by qaloop.tools too)
_YEARISH = re.compile(r"(?:19|20)\d{2}(?:\s*[/-]\s*\d{2,4})?")


@lru_cache(maxsize=512)
def blocks(source_id: str, sheet: str) -> tuple:
    """Stacked tables: header rows whose cells (col ≥ B) hold ≥ 3 years; each starts a block labelled by column A.
    Returns () for ordinary sheets (fewer than two such header rows)."""
    from . import cells
    d = cells._cells(source_id)
    d = d[d.sheet == sheet]
    disp = d.display.astype(str).str.strip()
    yr = d[(d.col >= 2) & disp.str.fullmatch(_YEARISH.pattern)]
    hrows = sorted(r for r, n in yr.groupby("row").size().items() if n >= 3)
    if len(hrows) < 2:
        return ()
    last = int(d.row.max())
    out = []
    for i, h in enumerate(hrows):
        end = (hrows[i + 1] - 1) if i + 1 < len(hrows) else last
        a = d[(d.col == 1) & (d.row == h)]
        lab = str(a.display.iloc[0]).strip() if len(a) else ""
        rl = [str(x).strip() for x in d[(d.col == 1) & (d.row > h) & (d.row <= end)].sort_values("row").display if str(x).strip()]
        out.append({"label": lab, "header": int(h), "end": int(end), "rows": tuple(rl)})
    return tuple(out)


@lru_cache(maxsize=2048)
def sheet_unit(source_id: str, sheet: str, col: int = 1) -> str | None:
    """Unit/measure text that applies to a column, e.g. 'Passenger kilometres (billions)' or 'Energiankulutus (GWh)':
    the nearest title-area cell at or left of the column whose text ends in a bracketed unit."""
    from . import cells
    d = cells._cells(source_id)
    d = d[d.sheet == sheet]
    B = blocks(source_id, sheet)
    counts = d[d.row <= 15].groupby("row").size()
    top = min([b["header"] for b in B] + [int(counts.idxmax()) if len(counts) else 1])
    t = d[(d.row <= top) & (d.col <= col)]
    t = t[t.display.astype(str).str.strip().str.contains(r"\([^)]*\)\s*$", regex=True)]
    if t.empty:
        return None
    t = t.sort_values(["col", "row"])
    return str(t.iloc[-1].display).strip()[:80]


def rows_named_in(question: str, candidates) -> list[str]:
    """Row labels whose English gloss shares a distinctive word with the question ('residential' → 'Asuminen')."""
    qw = {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in re.findall(r"[a-zåäö]+", _fold(question))}
    skip = {"total", "all", "overall", "energy", "consumption", "electricity", "heating", "use"}
    out = []
    for c in dict.fromkeys(str(x).strip() for x in candidates):
        g = _FI_EN_FOLDED.get(_norm_label(c))
        if g and any(w in qw for w in g.split() if w not in skip):
            out.append(c)
    low = [c.lower() for c in out]
    if "teollisuus" in low and "teollisuus ja työkoneet" in low:      # 'industry' = the sector row unless machinery is named
        out = [c for c in out if c.lower() != ("teollisuus ja työkoneet" if not ({"machinery", "machine"} & qw) else "teollisuus")]
    return out
