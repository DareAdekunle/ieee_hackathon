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
import numbers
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
  never cast them or compare them with ''. Text can contain NULL and empty strings separately; only cast text with TRY_CAST(col AS DOUBLE)
  when the card shows they hold numbers.
- JSON null is tested with IS NULL. An empty string is tested with = ''. They are different values: do not combine
  them unless the question explicitly asks for both. The strings 'None' and 'nan' are not NULL.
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


def _typed(df: pd.DataFrame, preserve_empty: bool = False) -> pd.DataFrame:
    """Columns whose non-blank values are all plain numbers become DOUBLE (blank → NULL); others stay text.
    IDs with leading zeros and mixed columns (markers such as [z]) stay text, so nothing is silently changed."""
    out = df.copy()
    for c in df.columns:
        if c == "geometry" or pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        s_ = df[c].astype("string").str.strip()
        if preserve_empty and (s_ == "").fillna(False).any():
            continue
        nb = s_[s_.notna() & (s_ != "")]
        if len(nb) == 0:
            continue
        ok = nb.str.match(_NUM)
        if ok.all():
            out[c] = pd.to_numeric(s_.where(s_.str.match(_NUM)), errors="coerce")
        elif nb.str.match(r"^-?\d+,\d+$").all() and (nb.str.extract(r",(\d+)$")[0].str.len() != 3).mean() >= 0.5:
            out[c] = pd.to_numeric(s_.str.replace(",", ".", regex=False).where(s_.str.match(r"^-?\d+,\d+$")), errors="coerce")  # decimal comma
    return out


@lru_cache(maxsize=24)
def _typed_table(stem: str) -> pd.DataFrame:
    sid = stem.split("__", 1)[0]
    return _typed(tables.table(stem), preserve_empty=sources().loc[sid, "family"] == "json_records")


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
        s = df[c].astype("string")
        nb = s[s.notna() & (s.str.strip() != "")]
        nu = nb.nunique()
        if 0 < nu <= 12:
            ex = "values: " + " | ".join(repr(v[:30]) for v in sorted(map(str, nb.unique()))[:12])
        else:
            ex = "e.g. " + ", ".join(repr(v[:30]) for v in nb.drop_duplicates().head(3))
        qc = f'"{c}"' if not re.fullmatch(r"[a-z_][a-z0-9_]*", c) else c       # quote names with spaces/capitals
        nulls = int(s.isna().sum())
        empty = int((s.notna() & (s == "")).sum())
        lines.append(f"- {qc}{' (NUMBER)' if isnum else ' (text)'}: {len(nb)} non-blank, "
                     f"{nulls} NULL, {empty} empty strings, {nu} distinct; {ex}")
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
                parts.append(_card(vn, src_file(sid) + (f" / {p.stem.split('__', 1)[1]}" if "__" in p.stem else ""), df))
    for name, (sid, lay) in register_vectors(st.source_ids).items():
        df = pcon().execute(f"SELECT * FROM {name} LIMIT 5000").df()
        n = pcon().execute(f"SELECT COUNT(*) FROM {name}").fetchall()[0][0]    # fetchone() left the result open and broke every later call
        views[name] = sid
        _FILEVIEW.setdefault(src_file(sid), name)
        _NUMCOLS.update(c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]))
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
def _repair(q: str) -> str:
    """Fix slips a small model makes repeatedly: TRY_CAST("x") AS DOUBLE, doubled quotes, backslash-escaped quotes."""
    q = re.sub(r'(?i)TRY_CAST\(\s*("[^"]+"|\w+)\s*\)\s+AS\s+(\w+)', r"TRY_CAST(\1 AS \2)", q)
    q = re.sub(r"(?i)CAST\(\s*(\"[^\"]+\"|\w+)\s*\)\s+AS\s+(\w+)", r"CAST(\1 AS \2)", q)
    q = q.replace("\\'", "''")
    for fn, vn in _FILEVIEW.items():                     # a file name used as a table → its view
        q = re.sub(rf"(?i)\bfrom\s+[\"'`]?{re.escape(fn)}[\"'`]?", f"FROM {vn}", q)
        q = re.sub(rf"(?i)\bjoin\s+[\"'`]?{re.escape(fn)}[\"'`]?", f"JOIN {vn}", q)

    return q


def _missing_count_mode(question: str, context: str) -> str | None:
    """Recognize only single, explicit counts of nulls or empty strings."""
    if not re.search(r"\bhow many\b", question, re.I) or question.count("?") > 1:
        return None
    if re.search(r"\b(?:compare|percentage|percent|share|ratio|list|which|why|explain|difference|distinct|unique)\b",
                 question + " " + context, re.I):
        return None
    positive = re.split(r"\b(?:exclude|excluding|except|do not|don't|not counting)\b", question,
                        maxsplit=1, flags=re.I)[0]
    if re.search(r"\b(?:not|without|no|non[\s-]*null)\b", positive, re.I):
        return None
    if re.search(r"""(?i)(?:['"]null['"]|\bliteral\b|\bstring\s+null\b)""", positive):
        return None
    if re.search(r"\b(?:null|empty)\b", context, re.I) or re.search(r"(?<!\w)\d", context):
        return None
    null = bool(re.search(r"\bnulls?\b", positive, re.I))
    empty = bool(re.search(r"\bempty strings?\b", positive, re.I))
    if (null == empty or re.search(
            r"\b(?:and|or|versus|vs|before|after|since|between|during|at least|first|last|top|bottom|"
            r"each|per|group|breakdown|split|include)\b",
            positive, re.I) or re.search(r"(?<![\w.])\d", positive)):
        return None
    return "null" if null else "empty"


def _repair_missing_count(query: str, question: str, mode: str) -> str:
    """Correct narrowly identifiable conflicts with explicitly excluded missing-value types."""
    query = re.sub(r'(?is)^(\s*SELECT\s+)"?_record"?(\s+FROM\b)',
                   r'\1COUNT(*)\2', query, count=1)
    if not re.search(r"\b(?:exclude|excluding|except|do not|don't|not counting)\b", question, re.I):
        return query
    field = r'(?P<field>"?[A-Za-z_]\w*"?)'
    null = field + r"\s+IS\s+NULL"
    empty = r"(?P=field)\s*=\s*''"
    left = null + r"\s+OR\s+" + empty
    right = field + r"\s*=\s*''\s+OR\s+(?P=field)\s+IS\s+NULL"
    for expr in (left, right):
        pattern = re.compile(r"(?is)(?P<wrapped>\(\s*)?" + expr + r"(?(wrapped)\s*\))")
        match = pattern.search(query)
        if not match:
            continue
        col = match.group("field")
        if not re.search(rf"(?i)(?<!\w){re.escape(col.strip(chr(34)))}(?!\w)", question):
            continue
        suffix = query[match.end():].strip().rstrip(";").strip()
        prefix = query[:match.start()].strip()
        if not match.group("wrapped") and (not re.search(r"(?i)\bWHERE\s*$", prefix) or suffix):
            continue
        predicate = f"{col} IS NULL" if mode == "null" else f"{col} = ''"
        query = query[:match.start()] + predicate + query[match.end():]
        break
    if mode == "null":
        pattern = re.compile(r'(?i)(?P<field>"?[A-Za-z_]\w*"?)\s+IS\s+NULL\s+AND\s+'
                             r"(?P=field)\s*(?:!=|<>)\s*'(?P<literal>[^']+)'")
        match = pattern.search(query)
        if match and match.group("literal").casefold() in question.casefold() and re.search(
                rf"(?i)(?<!\w){re.escape(match.group('field').strip(chr(34)))}(?!\w)", question):
            query = query[:match.start()] + f"{match.group('field')} IS NULL" + query[match.end():]
    return query


def _validate_missing_count(query: str, question: str, context: str, mode: str, views: dict) -> None:
    """Reject ambiguous SQL instead of conflating empty strings and SQL NULL."""
    if not re.match(r"(?is)^\s*select\s+count\s*\(\s*(?:\*|1)\s*\)", query):
        raise ValueError("This question requests one count; use SELECT COUNT(*) with the requested filters.")
    if re.search(r"(?i)\b(?:join|union|group\s+by|having|limit|or)\b", query):
        raise ValueError("Use one filtered COUNT without OR, joins, grouping or a limit for this simple question.")
    m = re.search(r"(?is)\bwhere\b(.*?)(?:\border\s+by\b|;|$)", query)
    if not m:
        raise ValueError("The requested null or empty-string condition is missing.")
    where = m.group(1)
    predicate = (r'(?<!\w)"?([A-Za-z_]\w*)"?\s+IS\s+NULL\b' if mode == "null"
                 else r'(?<!\w)"?([A-Za-z_]\w*)"?\s*=\s*\'\'')
    matches = re.findall(predicate, where, flags=re.I)
    if len(matches) != 1 or not re.search(rf"(?i)(?<!\w){re.escape(matches[0])}(?!\w)", question):
        operator = "IS NULL" if mode == "null" else "= ''"
        raise ValueError(f"Filter the column named in the question for {operator}.")
    field = matches[0]
    if len(re.findall(rf"(?i)(?<!\w){re.escape(field)}(?!\w)", where)) != 1:
        raise ValueError("Do not add another condition on the null or empty-string column.")
    for literal in re.findall(r"'((?:''|[^'])*)'", where):
        if literal and literal.replace("''", "'").casefold() not in (question + " " + context).casefold():
            raise ValueError(f"Filter value {literal!r} is not stated in the question or context.")
    for view in re.findall(r"\b(?:tbl|vec)_[A-Za-z0-9_]+\b", query):
        if view not in views:
            continue
        columns = pcon().execute(f"DESCRIBE {view}").df()["column_name"]
        for column in columns:
            if column.startswith("_") or column.casefold() == field.casefold():
                continue
            named = re.search(rf"(?i)(?<!\w){re.escape(column)}(?!\w)", question)
            filtered = re.search(rf"(?i)(?<!\w){re.escape(column)}(?!\w)", where)
            if named and not filtered:
                raise ValueError(f"The question names {column!r}; include its requested filter.")
    if mode == "null" and re.search(r"=\s*''", where):
        raise ValueError("An empty string is not NULL; do not include it in this count.")
    if mode == "empty" and re.search(r"\bIS\s+NULL\b", where, re.I):
        raise ValueError("NULL is not an empty string; do not include it in this count.")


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
    if loc and len(df) and len(srcs) == 1:
        sid = srcs[0] if srcs else None
        for _, r in df.head(6).iterrows():
            if sid:
                key = {"_line": "line", "_record": "record", "_fid": "feature"}[loc]
                ev.append(Evidence(sid, f"{src_file(sid)}, {key} {r[loc]}", "row returned by the query"))
    for s in srcs:
        ev.append(Evidence(s, f"{src_file(s)}, query result", re.sub(r"\s+", " ", query)))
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
    missing_count_mode = _missing_count_mode(str(q.Question), str(q.Context))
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
        model_query = query
        try:
            stmts = [x.strip() for x in re.split(r";\s*(?=\n|\s*(?:select|with)\b)", query, flags=re.I) if x.strip()][:3]
            if missing_count_mode and len(stmts) != 1:
                raise ValueError("This question requests one count; write exactly one SELECT.")
            frames, used_views, executed = [], set(), []
            for stmt in stmts:
                stmt = _repair(stmt)
                if missing_count_mode:
                    stmt = _repair_missing_count(stmt, str(q.Question), missing_count_mode)
                stmt, _ = _check(stmt, views)
                if missing_count_mode:
                    _validate_missing_count(stmt, str(q.Question), str(q.Context), missing_count_mode, views)
                try:
                    frame = _exec(stmt)
                except Exception as e1:
                    alt = _rewire(stmt, str(e1), views)
                    if not alt and "GROUP BY" in str(e1):
                        alt = _strip_loc(stmt)
                    if not alt:
                        raise
                    stmt, _ = _check(alt, views)
                    if missing_count_mode:
                        _validate_missing_count(stmt, str(q.Question), str(q.Context), missing_count_mode, views)
                    frame = _exec(stmt)
                frames.append(frame)
                executed.append(stmt)
                used_views |= set(re.findall(r"\b((?:tbl|vec)_[A-Za-z0-9_]+)", stmt))
            query = "; ".join(executed)
            df = frames[0] if len(frames) == 1 else pd.concat(
                [f.add_prefix(f"q{i}_") if len(f.columns) > 1 else f for i, f in enumerate(frames, 1)], axis=1)
        except Exception as e:
            errors += 1
            trace.append({"action": "sql", "sql": query, "error": str(e)[:200]})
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
        entry = {"action": "sql", "sql": query, "value": str(val)[:200], "rows": len(df)}
        if model_query != query:
            entry["model_sql"] = model_query
        trace.append(entry)
        if missing_count_mode and df.shape == (1, 1) and isinstance(val, numbers.Real) and float(val).is_integer():
            trace.append({"action": "verified_missing_count", "value": int(val)})
            break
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
    """Strings worth looking up in the data: quoted text, identifiers, place names and dates."""
    txt = f"{question}"
    out: list[str] = []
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
        if len(e) < 2 or e in skip or e.lower() in seen or re.fullmatch(r"\d{4}", e) or e.lower() in STOP or len(e.split()) > 5:
            continue
        seen.add(e.lower()); res.append(e)
    return res[:5]


def ground(q, st, used: list, max_rows: int = 6):
    """Rows (with _line/_record/_fid) of the pack's tables that mention the question's entities, and columns named by them.
    Returns (prompt block, evidence ToolResult list). Pure pandas; skips generic hits (> 400 rows)."""
    ents = entities(str(q.Question), str(q.Context))
    if not ents:
        return "", []
    lines, evs = [], []
    for sid in st.source_ids:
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
    block = "## Rows found by code for names/IDs/dates in the question (exact; cite the line/record)\n" + "\n".join(lines)[:3500] + "\n\n"
    return block, [ToolResult(None, None, evs[:10])]
