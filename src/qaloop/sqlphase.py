"""Data phase for table / JSON / map-layer packs: the model writes DuckDB SQL, code runs it.

Spreadsheet packs get a code-made first lookup (`agent._auto_lookup`). Table, JSON-record and vector packs had nothing:
the 2B model had to pick tool arguments unaided and mostly answered from retrieved text. Here the model gets the
tables' column cards (names, row counts, example and, for short columns, ALL distinct values) and writes one SELECT
that computes what the question needs; code runs it read-only, shows the real error on failure (retry), and the exact
result goes into the final prompt. Every row carrying `_line` / `_record` / `_fid` becomes an evidence line.

Costs 2–4 model calls. Non-generative parts only: DuckDB, GeoPandas. Nothing is learned from Test data.
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd

from citytools import core, spatial, tables
from citytools.core import Evidence, ToolResult, sources, src_file

TABULAR = {"table", "json_records", "cityjson", "gtfs"}
MAX_CARD_CHARS = 6500
SQL_SCHEMA = {"type": "object", "properties": {"thought": {"type": "string", "maxLength": 160}, "sql": {"type": "string"}},
              "required": ["thought", "sql"]}

SYSTEM = """You write ONE read-only DuckDB SQL query that computes exactly what a question about city data needs.
Rules:
- Tables/views are listed below; use their exact names. Columns marked (NUMBER) are already numeric (blank cells are NULL):
  never cast them or compare them with ''. Columns marked (text) are text (blank = ''); only cast those with TRY_CAST(col AS DOUBLE)
  when the card shows they hold numbers.
- Compute the final quantities IN the query (COUNT, SUM, AVG, ratios, percentages, differences), as named columns, so
  nothing has to be calculated afterwards. Percentage change from A to B = (B - A) / A * 100.
- When rows are asked for, SELECT the identifying columns and `_line` (CSV line) / `_record` / `_fid` so they can be cited.
- Respect the question's Context (snapshot, filters, rounding is done later; do not round).
- Column names written in "double quotes" in the cards MUST be quoted in the query (names with spaces or capitals).
- Only cast columns that really hold numbers; dates/timestamps/ids are text — compare them as text (LIKE, =, SUBSTR).
- Never repeat a query that failed: change it using the error and the card.
- Use values exactly as listed in the cards (spelling, case, accents). Use ILIKE for loose text matches.
- Each view holds the DATA rows only: the CSV header line is NOT a row. COUNT(*) is already the number of records —
  never subtract 1 for a header. `_line` is the physical file line (header = line 1).
- A percentage/share of records = 100.0 * COUNT(*) FILTER (WHERE <condition>) / COUNT(*) in one query (no rounding).
  "Equal to X" on a (NUMBER) column compares with the number; on a (text) column with the exact string.
- Map layers are views named vec_<SRC>…; they have the attribute columns plus _geom_type, _x, _y (point or centroid in
  the layer's CRS), _area and _length (planar, in the CRS's own units), _fid.
Reply with JSON: {"thought": "<≤20 words>", "sql": "<the query>"}. No comments, no semicolon."""


# ------------------------------------------------------------------ typed frames (numbers are numbers, blanks are NULL)
from functools import lru_cache

import duckdb

_NUM = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?$")


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    """Columns whose non-blank values are (almost) all plain numbers become DOUBLE (blank → NULL); others stay text.
    IDs with leading zeros and mixed columns (markers such as [z]) stay text, so nothing is silently changed."""
    out = df.copy()
    for c in df.columns:
        if c == "geometry" or pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        s_ = df[c].astype(str).str.strip()
        nb = s_[(s_ != "") & (s_ != "None") & (s_ != "nan")]
        if len(nb) == 0:
            continue
        ok = nb.str.match(_NUM)
        if ok.mean() >= 0.995:
            out[c] = pd.to_numeric(s_.where(s_.str.match(_NUM)), errors="coerce")
        elif nb.str.match(r"^-?\d+,\d+$").mean() >= 0.995 and (nb.str.extract(r",(\d+)$")[0].str.len() != 3).mean() >= 0.5:
            out[c] = pd.to_numeric(s_.str.replace(",", ".", regex=False).where(s_.str.match(r"^-?\d+,\d+$")), errors="coerce")  # decimal comma
    return out


@lru_cache(maxsize=24)
def _typed_table(stem: str) -> pd.DataFrame:
    return _typed(tables.table(stem))


_NUMCOLS: set = set()
_FILEVIEW: dict = {}
_PCON: duckdb.DuckDBPyConnection | None = None
_PREG: set = set()


def pcon() -> duckdb.DuckDBPyConnection:
    global _PCON
    if _PCON is None:
        _PCON = duckdb.connect()
        # a model-written cross join of two large tables must raise an error, not exhaust RAM and kill the whole run
        _PCON.execute("SET memory_limit='3GB'")
        _PCON.execute("SET max_temp_directory_size='1GB'")
        _PCON.execute("SET threads=4")
    return _PCON


def _exec(stmt: str, seconds: float = 20.0) -> pd.DataFrame:
    """Run one query with a time limit: a model-written join with no key can otherwise run for hours."""
    import threading
    con = pcon()
    timer = threading.Timer(seconds, con.interrupt)
    timer.start()
    try:
        # results are capped inside the query: a join that multiplies rows must not be materialised in full
        return con.execute(f"SELECT * FROM ({stmt.strip().rstrip(';')}) AS _q LIMIT 20001").df()
    except duckdb.InterruptException:
        raise ValueError(f"the query took longer than {seconds:.0f} s and was stopped: it probably joins two tables without a key; "
                         "aggregate each table separately (COUNT/SUM/AVG ... FILTER) instead of joining them") from None
    finally:
        timer.cancel()


# ------------------------------------------------------------------ views
def _vec_name(sid: str, layer: str | None, first: bool) -> str:
    return f"vec_{sid}" if first else "vec_" + re.sub(r"[^A-Za-z0-9_]", "_", f"{sid}__{layer}")


def _vector_frame(sid: str, layer):
    gdf = spatial.load(sid, layer)
    df = pd.DataFrame(gdf.drop(columns=[gdf.geometry.name]))
    g = gdf.geometry
    df["_geom_type"] = g.geom_type.astype(str).values
    import warnings
    try:
        geographic = bool(gdf.crs is not None and gdf.crs.is_geographic)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = g.centroid
            df["_x"], df["_y"] = c.x.values, c.y.values              # layer CRS units (lon/lat if geographic)
            if not geographic:                                        # planar area/length only in a projected CRS
                df["_area"], df["_length"] = g.area.values, g.length.values
    except Exception:
        pass
    return df


def register_vectors(source_ids) -> dict[str, tuple[str, str | None]]:
    """Register one DuckDB view per layer of each vector source; returns {view: (source_id, layer)}."""
    con, out = pcon(), {}
    for sid in source_ids:
        if sources().loc[sid, "family"] != "vector":
            continue
        try:
            lays = spatial.layers(sid) or [None]
        except Exception:
            continue
        for i, lay in enumerate(lays[:4]):
            name = _vec_name(sid, lay, i == 0)
            if name not in _PREG:
                try:
                    con.register(name, _typed(_vector_frame(sid, lay)))
                    _PREG.add(name)
                except Exception:
                    continue
            out[name] = (sid, lay)
    return out


# ------------------------------------------------------------------ cards
def _card(name: str, label: str, df: pd.DataFrame, max_cols: int = 45) -> str:
    lines = [f"{name}  [{label} · {len(df)} rows]"]
    cols = [c for c in df.columns if c != "geometry"]
    for c in (sorted(cols, key=lambda c: not c.startswith("_")))[:max_cols]:   # helper columns first: never truncated
        isnum = pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        s = df[c].astype("string").fillna("")          # pandas 3: astype(str) keeps NaN as a float, which crashed the card
        nb = s[(s.str.strip() != "") & (s != "None") & (s != "nan")]
        nu = nb.nunique()
        if 0 < nu <= 12:
            ex = "values: " + " | ".join(repr(v[:30]) for v in sorted(map(str, nb.unique()))[:12])
        else:
            ex = "e.g. " + ", ".join(repr(v[:30]) for v in nb.drop_duplicates().head(3))
        qc = f'"{c}"' if not re.fullmatch(r"[a-z_][a-z0-9_]*", c) else c       # quote names with spaces/capitals
        lines.append(f"- {qc}{' (NUMBER)' if isnum else ' (text)'}: {len(nb)} non-blank, {len(df) - len(nb)} blank/NULL, {nu} distinct; {ex}")
    return "\n".join(lines)


def cards(st) -> tuple[str, dict]:
    """(text, {view_name: source_id}) for the pack's tables and map layers."""
    views, parts = {}, []
    for sid in st.source_ids:
        fam = sources().loc[sid, "family"]
        if fam in TABULAR:
            for p in sorted(core.processed("tables").glob(f"{sid}*.parquet"))[:6]:
                df = _typed_table(p.stem)
                vn = tables.view_name(p.stem)
                if vn not in _PREG:
                    pcon().register(vn, df); _PREG.add(vn)
                views[vn] = sid
                _FILEVIEW[src_file(sid)] = vn
                _NUMCOLS.update(c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]))
                _HYPH.update(str(c) for c in df.columns if "-" in str(c))
                parts.append(_card(vn, src_file(sid) + (f" / {p.stem.split('__', 1)[1]}" if "__" in p.stem else ""), df))
    for name, (sid, lay) in register_vectors(st.source_ids).items():
        df = pcon().execute(f"SELECT * FROM {name} LIMIT 5000").df()
        n = pcon().execute(f"SELECT COUNT(*) FROM {name}").fetchall()[0][0]    # fetchone() left the result open and broke every later call
        views[name] = sid
        _FILEVIEW.setdefault(src_file(sid), name)
        _NUMCOLS.update(c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]))
        _HYPH.update(str(c) for c in df.columns if "-" in str(c))
        parts.append(_card(name, f"{src_file(sid)} layer {lay}", df).replace(f"{len(df)} rows", f"{n} rows", 1))
    txt = "\n\n".join(parts)
    if len(txt) > MAX_CARD_CHARS:
        keep, total = [], 0
        for part in parts:
            part = part[: max(900, (MAX_CARD_CHARS // max(1, len(parts))))] if len(parts) > 3 else part
            if total + len(part) > MAX_CARD_CHARS + 800:
                break
            keep.append(part); total += len(part)
        txt = "\n\n".join(keep)[: MAX_CARD_CHARS + 800]
    return txt, views


# ------------------------------------------------------------------ run
_HYPH: set = set()                                      # column names that contain '-' (must be double-quoted in SQL)


def _quote_hyphens(q: str) -> str:
    for c in sorted(_HYPH, key=len, reverse=True):
        q = re.sub(rf"(?<![\w\"'-]){re.escape(c)}(?![\w\"-])", f'"{c}"', q)
    return q


def _repair(q: str) -> str:
    """Fix slips a small model makes repeatedly: TRY_CAST("x") AS DOUBLE, doubled quotes, backslash-escaped quotes,
    unquoted hyphenated column names."""
    q = _quote_hyphens(q)
    q = re.sub(r'(?i)TRY_CAST\(\s*("[^"]+"|\w+)\s*\)\s+AS\s+(\w+)', r"TRY_CAST(\1 AS \2)", q)
    q = re.sub(r"(?i)CAST\(\s*(\"[^\"]+\"|\w+)\s*\)\s+AS\s+(\w+)", r"CAST(\1 AS \2)", q)
    q = q.replace("\\'", "''")
    for fn, vn in _FILEVIEW.items():                     # a file name used as a table → its view
        q = re.sub(rf"(?i)\bfrom\s+[\"'`]?{re.escape(fn)}[\"'`]?", f"FROM {vn}", q)
        q = re.sub(rf"(?i)\bjoin\s+[\"'`]?{re.escape(fn)}[\"'`]?", f"JOIN {vn}", q)

    def _blank(m):                                       # numeric column compared with '' → NULL test
        col = m.group(1).strip('"')
        if col in _NUMCOLS:
            return f"{m.group(1)} IS {'NOT ' if m.group(2) in ('!=', '<>') else ''}NULL"
        return m.group(0)
    q = re.sub(r"(\"[^\"]+\"|\b\w+)\s*(!=|<>|=)\s*''(?!')", _blank, q)
    # a share written as COUNT(*) FILTER (WHERE c) / COUNT(*) with the same c repeated in the outer WHERE is always 100 %
    for m in re.finditer(r"(?is)FILTER\s*\(\s*WHERE\s+(.+?)\)\s*", q):
        cond = m.group(1).strip().rstrip(";")
        norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
        w = re.search(r"(?is)\bWHERE\s+(.+?)\s*(?:;|$)", q[m.end():])
        if w and norm(w.group(1)) == norm(cond) and not re.search(r"(?i)\b(group by|order by|limit)\b", w.group(1)):
            q = q[:m.end() + w.start()].rstrip() + (";" if q.rstrip().endswith(";") else "")
            break
    return q


def _drop_invented_filters(query: str, text: str) -> str:
    """Remove top-level WHERE conjuncts `col = 'lit'` / `col IN (...)` whose literal appears nowhere in the question or
    Context (a small model invents year/region/rating filters that silently change max, count and share answers)."""
    m = re.search(r"(?is)\bWHERE\s+(.+?)(\s+(?:GROUP BY|ORDER BY|LIMIT|HAVING)\b.*|\s*;?\s*)$", query)
    if not m or re.search(r"(?i)\b(select|or)\b|[()]\s*[^()]*\bor\b", m.group(1)):
        return query
    low = text.lower()
    keep, dropped = [], False
    for c in re.split(r"(?i)\s+AND\s+", m.group(1)):
        lits = re.findall(r"'([^']*)'", c)
        if lits and re.match(r"(?is)^\s*(\"[^\"]+\"|\w+)\s*(=|!=|<>|IN\b)", c) and not any(l.lower() in low for l in lits):
            dropped = True
            continue
        keep.append(c)
    if not dropped:
        return query
    head = query[:m.start()].rstrip()
    return head + (" WHERE " + " AND ".join(keep) if keep else "") + (m.group(2) if m.group(2).strip() not in ("", ";") else "")


def _rewire(stmt: str, err: str, views: dict) -> str | None:
    """'Referenced column X not found' → point the query at the one view that has X (the model often picks the wrong file)."""
    m = re.search(r'column "([^"]+)" not found', str(err))
    if not m:
        return None
    col = m.group(1)
    hits = []
    for v in views:
        try:
            cols = pcon().execute(f"DESCRIBE {v}").df()["column_name"].tolist()
        except Exception:
            continue
        if col in cols:
            hits.append(v)
    cur = set(re.findall(r"\b((?:tbl|vec)_[A-Za-z0-9_]+)", stmt))
    if len(hits) == 1 and hits[0] not in cur and len(cur) == 1:
        return re.sub(rf"\b{re.escape(next(iter(cur)))}\b", hits[0], stmt)
    return None


def _split_top(s: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += ch
    return parts + [cur]


def _strip_loc(stmt: str) -> str | None:
    """'column _record must appear in the GROUP BY': the model added the citation column to an aggregate query. Drop it."""
    m = re.match(r"(?is)^(\s*select\s+(?:distinct\s+)?)(.*?)(\s+from\b.*)$", stmt.strip())
    if not m:
        return None
    parts = _split_top(m.group(2))
    keep = [p for p in parts if not re.fullmatch(r'\s*(?:\w+\.)?"?_(?:line|record|fid)"?(?:\s+as\s+\w+)?\s*', p, re.I)]
    if len(keep) == len(parts) or not keep:
        return None
    return m.group(1) + ", ".join(x.strip() for x in keep) + m.group(3)


_AGG_Q = re.compile(r"(?i)\bhow many\b|\bshare\b|\bpercent|\bproportion\b|\bnumber of\b|\bcount\b|\btotal\b|\baverage\b|\bmean\b|\bsum\b|\bhow much\b")


def _check(query: str, views: dict):
    q = query.strip().rstrip(";").strip()
    if not re.match(r"(?is)^\s*(select|with)\b", q) or re.search(
            r"(?i)(?:\b(insert|update|delete|drop|create|attach|copy|pragma|install|load|export)\b|\bread_\w+\s*\(|\bfrom\s+['\"][^'\"]*\.(?:csv|parquet|json))", q):
        raise ValueError("only a single read-only SELECT is allowed")
    import difflib
    for u in set(re.findall(r"\b((?:tbl|vec)_[A-Za-z0-9_]+)", q)):
        if u not in views:
            m = difflib.get_close_matches(u, list(views), n=1, cutoff=0.8)
            if m:
                q = re.sub(rf"\b{re.escape(u)}\b", m[0], q)
    # a join with no key (comma join, CROSS JOIN, JOIN without ON/USING) multiplies two big tables: refuse it before it runs
    if re.search(r"(?is)\bfrom\s+[\w\".]+(?:\s+(?:as\s+)?(?!where\b|group\b|order\b|limit\b|join\b|left\b|inner\b|having\b)\w+)?\s*,\s*[\w\"]", q) \
            or re.search(r"(?i)\bcross\s+join\b", q) \
            or re.search(r"(?is)\bjoin\s+[\w\".]+(?:\s+(?:as\s+)?(?!on\b|using\b)\w+)?\s*(?:where\b|group\b|order\b|limit\b|having\b|$)", q):
        raise ValueError("a join without a key is not allowed (it multiplies two large tables). Use a single table per query or JOIN ... ON "
                         "<key> = <key>; or aggregate each table in its own SELECT.")
    used = set(re.findall(r"\b((?:tbl|vec)_[A-Za-z0-9_]+)", q))
    bad = [u for u in used if u not in views and not any(u.startswith(v) for v in views)]
    if bad:
        raise ValueError(f"unknown table(s) {bad}; use only: {sorted(views)}")
    return q, used


def _result_evidence(df: pd.DataFrame, used: set, views: dict, query: str) -> list[Evidence]:
    ev = []
    srcs = sorted({views[u] for u in used if u in views} | {views[v] for v in views if any(u.startswith(v) for u in used)})
    loc = next((c for c in ("_line", "_record", "_fid") if c in df.columns), None)
    if loc and len(df):
        sid = srcs[0] if srcs else None
        for _, r in df.head(6).iterrows():
            if sid:
                key = {"_line": "line", "_record": "record", "_fid": "feature"}[loc]
                ev.append(Evidence(sid, f"{src_file(sid)}, {key} {r[loc]}", "row returned by the query"))
    for s in srcs:
        ev.append(Evidence(s, f"{src_file(s)}, query result", re.sub(r"\s+", " ", query)[:110]))
    return ev


def _num(v):
    return f"{v:.6g}" if isinstance(v, float) else v


def _fmt(df: pd.DataFrame) -> str:
    if df.shape == (1, 1):
        return f"{df.columns[0]} = {df.iloc[0, 0]}"
    d = df.head(15).copy()
    return d.to_string(index=False, max_colwidth=40) + (f"\n… {'20,000+' if len(df) > 20000 else len(df)} rows in total" if len(df) > 15 else "")


def run(q, st, llm, budget, used: list, guide_text: str = "", max_calls: int = 4, rows_block: str = ""):
    """Returns (prompt block, trace entries, ok). Appends ToolResults to st.results/used for each successful query."""
    from .llm import BudgetExceeded
    trace = []
    try:
        card_txt, views = cards(st)
    except Exception as e:
        return "", [{"action": "sql_phase", "error": f"cards: {e}"}], False
    if not views:
        return "", [], False
    user = (f"QUESTION: {q.Question}\n\nCONTEXT: {q.Context}\n\n"
            + (f"PACK NOTES (conventions):\n{guide_text[:1800]}\n\n" if guide_text else "")
            + (rows_block[:2500] + "\n" if rows_block else "") + f"TABLES:\n{card_txt}\n\nWrite the query.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    blocks, calls, errors, successes = [], 0, 0, 0
    while calls < max_calls and budget.calls_left > 3 and budget.tokens_left > 2500:
        calls += 1
        try:
            raw = llm.chat(msgs, budget, purpose="sql", schema=SQL_SCHEMA, max_tokens=800)
        except BudgetExceeded:
            break
        except Exception as e:                      # a stuck/failed model call must not freeze the question
            trace.append({"action": "sql", "error": f"model call failed: {type(e).__name__}"}); break
        try:
            act = json.loads(raw)
        except Exception:
            trace.append({"action": "sql", "error": "unparseable"}); break
        query = str(act.get("sql", "")).strip()
        msgs.append({"role": "assistant", "content": json.dumps(act, ensure_ascii=False)})
        if not query:
            break
        try:
            stmts = [x.strip() for x in re.split(r";\s*(?=\n|\s*(?:select|with)\b)", query, flags=re.I) if x.strip()][:3]
            frames, used_views = [], set()
            for stmt in stmts:
                stmt, uv = _check(stmt, views)
                used_views |= uv
                stmt = _drop_invented_filters(_repair(stmt), f"{q.Question} {q.Context}")
                try:
                    frames.append(_exec(stmt))
                except Exception as e1:
                    alt = _rewire(stmt, str(e1), views)
                    if not alt and "GROUP BY" in str(e1):
                        alt = _strip_loc(stmt)
                    if not alt:
                        raise
                    frames.append(_exec(alt))
                    used_views |= set(re.findall(r"\b((?:tbl|vec)_[A-Za-z0-9_]+)", alt))
            query = "; ".join(stmts)
            df = frames[0] if len(frames) == 1 else pd.concat(
                [f.add_prefix(f"q{i}_") if len(f.columns) > 1 else f for i, f in enumerate(frames, 1)], axis=1)
        except Exception as e:
            errors += 1
            trace.append({"action": "sql", "sql": query[:300], "error": str(e)[:200]})
            if errors >= 3:
                break
            msgs.append({"role": "user", "content": f"That query failed: {str(e)[:300]}\nFix it and return the corrected JSON."})
            continue
        if df.empty:
            trace.append({"action": "sql", "sql": query[:300], "value": "0 rows"})
            msgs.append({"role": "user", "content": "The query returned 0 rows. Check the exact spelling/values in the cards and "
                         "relax the filter; return the corrected JSON."})
            errors += 1
            if errors >= 3:
                break
            continue
        if len(df) > 8 and _AGG_Q.search(str(q.Question)) and not re.search(r"(?i)\blist\b|\bwhich\b|\bname\b", str(q.Question)) \
                and errors < 3 and calls < max_calls:
            # a count/share/total question must not end in a row listing: ask once for the aggregate itself
            errors += 1
            trace.append({"action": "sql", "sql": query[:300], "value": f"{len(df)} rows (aggregate asked)"})
            msgs.append({"role": "user", "content": f"The query returned {len(df)} rows, but the question asks for a number. Compute it IN the "
                         "query (COUNT(*) / SUM / AVG, FILTER (WHERE …), 100.0 * … / …) and return one row of named columns."})
            continue
        successes += 1
        text = _fmt(df)
        n = len(st.results) + 1
        if df.shape == (1, 1):
            val = df.iloc[0, 0]
            val = float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else val
        else:                                            # readable value: the fallback answer can quote it
            val = "; ".join(", ".join(f"{c}={_num(v)}" for c, v in row.items() if not str(c).startswith("_"))
                            for row in df.head(8).to_dict("records")) + (f"; … ({len(df)} rows)" if len(df) > 8 else "")
        r = ToolResult(val, None, _result_evidence(df, used_views, views, query), data=df.head(15))
        st.results.append(r); used.append(r)
        blocks.append(f"[{n}] Query: {re.sub(chr(10), ' ', query)[:400]}\nResult:\n{text}")
        trace.append({"action": "sql", "sql": query[:300], "value": str(val)[:200], "rows": len(df)})
        if successes >= 2:
            break
        msgs.append({"role": "user", "content": f"Result:\n{text[:1500]}\n\nDoes this answer EVERY part of the question? If a part "
                     "is still missing (another count, a comparison, a record), write ONE more query for it; if nothing is "
                     'missing return {"thought": "complete", "sql": ""}.'})
    if not blocks:
        return "", trace, False
    block = ("## Query results computed by code (exact values from the data; answer from them, quote the numbers with units, "
             "and cite the file and line/record)\n" + "\n\n".join(blocks) + "\n\n")
    return block, trace, True


# ------------------------------------------------------------------ row grounding (no model involved)
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def entities(question: str, context: str = "") -> list[str]:
    """Strings worth looking up in the data: quoted text, identifiers (MT_162, TPO453, 607), place/building names, dates."""
    txt = f"{question}"
    out: list[str] = []
    slash_ids = [m.group(0) for m in re.finditer(r"(?<![\w/])\d{2,5}/[A-Za-z]{1,3}\d{0,3}\b", txt)]   # 2071/W1, 1912/A1, 175/T1: whole ID first
    out += slash_ids
    for m in re.finditer(r"['\"“‘]([^'\"”’]{2,60})['\"”’]", txt):
        out.append(m.group(1).strip())
    for m in re.finditer(r"\b[A-Za-z]{1,6}[_-]?\d{1,6}[A-Za-z0-9_/-]*\b|\b[A-Z][A-Za-z]+_[A-Za-z0-9_]+\b", txt):
        out.append(m.group(0))
    for m in re.finditer(r"\b(?:[A-Z][\w'’-]+)(?:\s+(?:de|of|the|du|la|le|and)?\s*[A-Z][\w'’-]+)+\b", txt):
        out.append(m.group(0))
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)? (" + "|".join(_MONTHS) + r") (\d{4})\b", txt, re.I):
        d, mo, y = int(m[1]), _MONTHS.index(m[2].lower()) + 1, m[3]
        out += [f"{y}-{mo:02d}-{d:02d}"]
    for m in re.finditer(r"\b(?:Tree_code|id|ID|record|line|row)\s*#?\s*(\d{1,8})\b", txt):
        out.append(m.group(1))
    STOP = {"please", "check", "which", "what", "how", "does", "is", "are", "can", "our", "the", "before", "take", "give", "count",
            "compare", "read", "do", "should", "would", "if", "for", "in", "on", "and", "it", "this", "that", "i", "we"}
    out = [" ".join(w for i, w in enumerate(e.split()) if i or w.lower() not in STOP).strip() for e in out]
    skip = {"Please", "Check", "Which", "What", "How", "Does", "Is", "Are", "Can", "Our", "The", "Before", "Take", "Give", "Count", "Compare", "Read"}
    seen, res = set(), []
    for e in out:
        e = e.strip(" .,;:?")
        if any(e != sid and e in sid for sid in slash_ids):          # 'W1' is a fragment of '2071/W1'
            continue
        if len(e) < 2 or e in skip or e.lower() in seen or re.fullmatch(r"\d{4}", e) or e.lower() in STOP or len(e.split()) > 5:
            continue
        seen.add(e.lower()); res.append(e)
    return res[:5]


_COUNT_Q = re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b|\bmost\b|\bfewest\b|\bfewer\b|\bleast\b|\blists? \d|\bhas \d", re.I)
_NOT_COUNT_Q = re.compile(r"average|\bmean\b|\bsum\b|percent|\bshare\b|\barea\b|distance|\bdays?\b|\bdate", re.I)


def has_lead(block: str) -> bool:
    return str(block).startswith("ANSWER (computed by code")


def _ground_lead(q, st, ents, counts, areas, dates=None) -> str:
    """Plain code-made ANSWER line for count / area questions about IDs the question names (empty when nothing applies).
    Also records what an answer must contain on st.lead_fix."""
    from .tools import _CLAIM_Q
    qt = str(q.Question)
    ql = qt.lower()
    order = [e for e in ents if e in areas or e in counts]
    parts, req = [], {"nums": [], "verdict": None}
    if dates:
        e, (dc, days, va, vb) = next(iter(dates.items()))
        if days is None:
            miss = [c for c, v in zip(dc, (va, vb)) if v in ("", "None", "nan")]
            parts.append(f"cannot be calculated — {' and '.join(miss)} is blank (missing) for {e}; do not estimate a number of days"
                         + "".join(f"; {c} = {v}" for c, v in zip(dc, (va, vb)) if v not in ("", "None", "nan")))
        else:
            incl = bool(re.search(r"inclusive|including (?:both|the (?:start|first))", ql)) and not re.search(r"excluding", ql)
            n_days = days + (1 if incl else 0)
            parts.append(f"{e}: {dc[0]} = {va}; {dc[1]} = {vb}; {n_days} calendar days between them ({'both days counted' if incl else 'excluding the starting day'})")
            req["nums"].append(float(n_days))
    if parts:
        st.lead_fix = {"lead": "; ".join(parts), "req": req}
        return "; ".join(parts)
    if len(areas) >= 1 and re.search(r"\barea\b|hectare|\bha\b|m²|square met", ql) and all(e in areas for e in ents if e in counts or e in areas):
        ae = [e for e in order if e in areas]
        parts.append("; ".join(f"{e} = {core.round_half_up(areas[e][0] / 1e4, 2):.2f} ha" for e in ae))
        if len(ae) == 2:
            a, b = ae
            hi, lo = (a, b) if areas[a][0] >= areas[b][0] else (b, a)
            d = (areas[hi][0] - areas[lo][0]) / 1e4
            parts.append(f"larger: {hi}; difference = {core.round_half_up(d, 2):.2f} ha")
            req["nums"].append(round(float(core.round_half_up(d, 2)), 2))
        req["nums"] += [float(core.round_half_up(areas[e][0] / 1e4, 2)) for e in ae]
    elif counts and _COUNT_Q.search(qt) and not _NOT_COUNT_Q.search(qt):
        ce = [e for e in order if e in counts]
        parts.append("; ".join(f"{e} = {counts[e][0]} rows in column {counts[e][1]}" for e in ce))
        vals = [counts[e][0] for e in ce]
        if len(ce) >= 2 and len(set(vals)) > 1:
            hi, lo = max(ce, key=lambda e: counts[e][0]), min(ce, key=lambda e: counts[e][0])
            parts.append(f"most: {hi} ({counts[hi][0]}); fewest: {lo} ({counts[lo][0]})")
            req["nums"] += [float(counts[hi][0]), float(counts[lo][0])]
        elif len(ce) == 1:
            req["nums"].append(float(vals[0]))
            if _CLAIM_Q.search(qt):                                     # 'a note says … lists N … is that right?'
                rest = re.sub(re.escape(ce[0]), " ", qt)
                rest = re.sub(r"\b[\w.-]+\.(?:csv|geojson|gpkg|json|ods|xlsx)\b|\b(?:19|20)\d{2}\b|\b\d{1,4}-\d{2}-\d{2}\b", " ", rest)
                m = re.search(r"(?<![\w.])(\d{1,6})(?![\w.])", rest)
                if m:
                    ok = int(m.group(1)) == vals[0]
                    req["verdict"] = "Yes" if ok else "No"
                    parts.insert(0, f"{'Yes' if ok else 'No'} — the question's {m.group(1)} {'is right' if ok else 'is not right'}; actual count for {ce[0]} = {vals[0]}")
    if not parts:
        return ""
    lead = "; ".join(parts)
    st.lead_fix = {"lead": lead, "req": req}
    return lead


def ground(q, st, used: list, max_rows: int = 6):
    """Rows (with _line/_record/_fid) of the pack's tables that mention the question's entities, and columns named by them.
    Returns (prompt block, evidence ToolResult list). Pure pandas; skips generic hits (> 400 rows)."""
    ents = entities(str(q.Question), str(q.Context))
    if not ents:
        return "", []
    lines, evs = [], []
    dates = {}
    counts, areas = {}, {}                                    # entity -> (n, column) / (m2, key): feed the ANSWER lead
    qtext = str(q.Question).lower()
    named = [sid for sid in st.source_ids if src_file(sid).lower() in qtext]      # a file named in the question is the only one to read
    for sid in (named if (named and os.environ.get('QALOOP_GROUND_NAMED', '1') == '1') else st.source_ids):
        fam = sources().loc[sid, "family"]
        frames = []
        if fam in TABULAR:
            frames = [(p.stem.split("__", 1)[-1] if "__" in p.stem else "", tables.table(p.stem)) for p in sorted(core.processed("tables").glob(f"{sid}*.parquet"))[:4]]
        elif fam == "vector":
            frames = [(lay or "", pd.DataFrame(spatial.load(sid, lay).drop(columns="geometry", errors="ignore"))) for lay in (spatial.layers(sid) or [None])[:3]]
        for label, df in frames:
            if len(df) > 400_000:
                continue
            txtcols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c != 'geometry'][:40]
            for e in ents:
                cols_hit = [c for c in df.columns if str(c).lower() == e.lower()]
                if cols_hit:
                    ser = pd.to_numeric(df[cols_hit[0]].astype(str).str.replace(",", ".", regex=False), errors="coerce")
                    lines.append(f"- {src_file(sid)} has a column '{cols_hit[0]}' ({ser.notna().sum()} numeric values, sum {ser.sum():.6g}, "
                                 f"min {ser.min():.6g}, max {ser.max():.6g}).")
                    evs.append(Evidence(sid, f"{src_file(sid)}, column {cols_hit[0]}", "column named in the question"))
                    continue
                mask = pd.Series(False, index=df.index)
                for c in txtcols:
                    mask |= df[c].astype(str).str.contains(e, case=False, regex=False, na=False)
                exact = pd.Series(False, index=df.index)
                for c in txtcols:
                    exact |= df[c].astype(str).str.strip().str.lower() == e.lower()
                if 0 < int(exact.sum()) <= 400:                  # a whole-cell match beats a substring match
                    mask = exact
                n = int(mask.sum())
                if n == 0:
                    continue
                excols = [c for c in txtcols if int((df[c].astype(str).str.strip().str.lower() == e.lower()).sum())]
                if excols and mask is exact and os.environ.get('QALOOP_GROUND_COLS', '1') == '1':
                    nn = {c: int((df[c].astype(str).str.strip().str.lower() == e.lower()).sum()) for c in excols}
                    cbest = max(nn, key=nn.get)
                    if e not in counts or nn[cbest] > counts[e][0]:
                        counts[e] = (nn[cbest], cbest, label)
                    per = ", ".join(f"{c}: {int((df[c].astype(str).str.strip().str.lower() == e.lower()).sum())}" for c in excols[:3])
                    lines.append(f"- {src_file(sid)}{' / ' + label if label else ''}: '{e}' is the whole value of a cell in column(s) {per} (row counts).")
                    evs.append(Evidence(sid, f"{src_file(sid)}, {excols[0]}={e}", f"{int(mask.sum())} row(s) with this value"))
                if n == 1 and re.search(r"\bdays?\b|elapsed|between|how long|how many (?:calendar )?days", qtext):
                    dcols = sorted([c for c in df.columns if "date" in str(c).lower() and re.sub(r"[_-]", " ", str(c).lower()) in re.sub(r"[_-]", " ", qtext)],
                                   key=lambda c: re.sub(r"[_-]", " ", qtext).find(re.sub(r"[_-]", " ", str(c).lower())))
                    if len(dcols) == 2:
                        row = df[mask].iloc[0]
                        va, vb = str(row[dcols[0]]).strip(), str(row[dcols[1]]).strip()
                        try:
                            if va in ("", "None", "nan") or vb in ("", "None", "nan"):
                                dates[e] = (dcols, None, va, vb)
                            else:
                                dates[e] = (dcols, core.days_between(va, vb), va, vb)
                        except Exception:
                            pass
                if fam == "vector" and 0 < n <= 6 and re.search(r"\barea\b|hectare|\bha\b|m²|square met", qtext):
                    try:
                        from .tools import _crs
                        code, _ = _crs(st, None, sid)
                        gdf = spatial.load(sid, label or None)
                        for ix in df.index[mask]:
                            a_m2 = float(gdf.loc[[ix]].to_crs(code).area.iloc[0])
                            key = excols[0] if excols else (txtcols[0] if txtcols else "")
                            if n == 1:
                                areas[e] = (a_m2, key)
                            lines.append(f"- AREA of {src_file(sid)} feature {key}={e} in EPSG:{code} (planar, geometry not repaired): "
                                         f"{a_m2:,.2f} m² = {a_m2 / 1e4:,.4f} ha = {core.round_half_up(a_m2 / 1e4, 2):.2f} ha (two decimals)")
                            evs.append(Evidence(sid, f"{src_file(sid)}, {key}={e}", f"polygon area in EPSG:{code}"))
                    except Exception:
                        pass
                if n > 400:
                    lines.append(f"- {src_file(sid)}{' / ' + label if label else ''}: {n} rows mention '{e}' (too many to list).")
                    continue
                loc = next((c for c in ("_line", "_record", "_fid") if c in df.columns), None)
                lines.append(f"- {src_file(sid)}{' / ' + label if label else ''}: {n} row(s) mention '{e}':")
                for _, r in df[mask].head(max_rows).iterrows():
                    vals = ", ".join(f"{c}={str(r[c])[:40]}" for c in df.columns if c != loc and str(r[c]).strip() not in ("", "None", "nan"))[:420]
                    lines.append(f"    {loc}={r[loc]}: {vals}" if loc else f"    {vals}")
                    if loc:
                        key = {"_line": "line", "_record": "record", "_fid": "feature"}[loc]
                        evs.append(Evidence(sid, f"{src_file(sid)}, {key} {r[loc]}", f"row mentioning '{e}'"))
    if not lines:
        return "", []
    lead = _ground_lead(q, st, ents, counts, areas, dates)
    block = ("ANSWER (computed by code; state every item in it with its unit, in this order): " + lead + "\n" if lead else "")
    block += "## Rows found by code for names/IDs/dates in the question (exact; cite the line/record)\n" + "\n".join(lines)[:3500] + "\n\n"
    return block, [ToolResult(None, None, evs[:10])]
