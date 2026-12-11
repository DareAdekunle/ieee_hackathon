"""Per-pack retrieval: an index of citeable *units* and a context builder for the QA loop.

Units (one row each, all with a locator the answer can cite):
- guide       organiser guide text (also pinned into every prompt for its pack)
- text        document / metadata chunks (PDF pages, DOCX sections, HTML sections, JSON/XML lines)
- sheet_card  one spreadsheet sheet: title rows, header labels, unit text
- sheet_rows  blocks of ~40 row labels of a sheet, with row numbers (finds the row to look up)
- note        one row of a Notes sheet ('bus03.ods, Notes, note 1')
- table_card  CSV / GTFS / JSON-record tables: columns, counts, example values
- table_values one per low-cardinality column: its distinct values with counts (finds the column that holds 'Stump')
- layer_card  vector layers: CRS, feature count, geometry types, columns with example values
- asset_card  on-demand files (rasters, LAZ, IFC, images, SQLite, NeTEx): profile from notebook 01

Ranking: BM25 (no model needed) and, when sentence-transformers and the model are available, multilingual dense
embeddings; the two are merged by reciprocal-rank fusion. Units whose filename is named in the question are boosted.
Retrieval is always restricted to the question's pack.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

from .core import catalog_dir, data_dir, packs, processed, sources, src_file, src_path

INDEX_DIR_NAME = "index"
EMBED_MODEL = os.getenv("CITYTOOLS_EMBED_MODEL", "intfloat/multilingual-e5-small")
ROWS_PER_BLOCK = 40
STOP = set("the a an of in on at to for and or is are was were be by with from as that this which what how many much "
           "does do did can could should would we i you it its their there than then into per vs".split())


def index_dir():
    d = data_dir() / INDEX_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------------------------------------ tokens
def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def tokens(text: str) -> list[str]:
    """Lower-case word tokens, accents folded (ä→a, ö→o), camelCase / snake_case / hyphen parts split, stopwords dropped.

    Compound identifiers are kept whole as well as split ('tree-preservation-order' -> the phrase and its parts)."""
    t = _fold(str(text))
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", t).lower()
    out = []
    for w in re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", t):
        if len(w) > 1 and w not in STOP:
            out.append(_stem(w))
        if re.search(r"[-_.]", w):
            out += [_stem(p) for p in re.split(r"[-_.]", w) if len(p) > 1 and p not in STOP]
    return out


def _stem(w: str) -> str:
    """Light plural stemming: kilometres -> kilometre, journeys -> journey, cities -> city (not 'gross', 'bus')."""
    if len(w) <= 4 or not w.isalpha():
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


# ------------------------------------------------------------------------------------------------ units
def _unit(source_id, kind, locator, text, title=None):
    src = sources().loc[source_id]
    return {"source_id": source_id, "file": src.Original_File, "family": src.family, "role": src.role, "kind": kind,
            "locator": locator, "title": title or src.Original_File, "text": text}


def _text_units():
    """Single-locator passages (see passages.py); falls back to the notebook-01 chunks if a file cannot be re-read."""
    from . import passages
    out = []
    S = sources()
    for p in sorted(processed("text").glob("*.jsonl")):
        sid = p.stem
        if sid not in S.index:
            continue
        r = S.loc[sid]
        kind = "guide" if r.role == "guide" else "text"
        try:
            ps = passages.passages(src_path(sid), r.ext)
            if not ps:
                raise ValueError("no text")
            for loc, txt in ps:
                out.append(_unit(sid, kind, f"{r.Original_File}, {loc}", txt))
        except Exception:
            for line in open(p, encoding="utf-8"):
                c = json.loads(line)
                out.append(_unit(sid, "guide" if c.get("role") == "guide" else "text", f"{c['file']}, {c['locator']}", c["text"]))
    return out


def _sheet_units():
    from . import cells
    out = []
    for p in sorted(processed("cells").glob("SRC_*.parquet")):
        if "__merged" in p.stem:
            continue
        sid = p.stem
        df = cells._cells(sid)
        f = src_file(sid)
        for sheet in dict.fromkeys(df.sheet):
            d = df[df.sheet == sheet]
            if sheet.lower() == "notes":
                for r, g in d.sort_values(["row", "col"]).groupby("row"):
                    a = g[g.col == 1].display.astype(str)
                    if len(a) and re.fullmatch(r"\d+", a.iloc[0].strip()):
                        txt = " ".join(g[g.col > 1].display.astype(str))
                        out.append(_unit(sid, "note", f"{f}, Notes, note {a.iloc[0].strip()}", f"Note {a.iloc[0].strip()}: {txt}"))
                    elif len(g):
                        out.append(_unit(sid, "note", f"{f}, Notes, row {r}", " ".join(g.display.astype(str))))
                continue
            head = d[d.row <= 12].sort_values(["row", "col"])
            counts = d[d.row <= 15].groupby("row").size()
            hdr_row = int(counts.idxmax()) if len(counts) else 1
            hdr = d[d.row == hdr_row].sort_values("col")
            tr = [x for x in head[(head.col == 1) & (head.row < hdr_row)].display.astype(str).str[:200]
                  if x.strip() and not _BOILER.search(x)]
            title_txt = " | ".join(tr)
            hdr_txt = " | ".join(f"{c}={v}" for c, v in zip(hdr.cell, hdr.display.astype(str).str[:60]))
            rl = d[(d.col == 1) & (d.row > hdr_row)].sort_values("row").display.astype(str).str.strip()
            rl = list(dict.fromkeys(x[:40] for x in rl if x))
            rows_txt = " | ".join(rl[:60]) + (f" | … ({len(rl)} labels)" if len(rl) > 60 else "")
            card = (f"Sheet {sheet} of {f}. {d.row.max()} rows x {d.col.max()} columns.\nTitle rows: {title_txt}\n"
                    f"Header row {hdr_row}: {hdr_txt}\nRow labels (column A): {rows_txt}")
            out.append(_unit(sid, "sheet_card", f"{f}, sheet {sheet}", card, title=f"{f} · {sheet}"))
            labels = d[d.col <= 2].sort_values(["row", "col"])
            rows = sorted(labels.row.unique())
            for i in range(0, len(rows), ROWS_PER_BLOCK):
                blk = rows[i:i + ROWS_PER_BLOCK]
                lab = labels[labels.row.isin(blk)].groupby("row").display.apply(lambda s: " | ".join(s.astype(str).str[:80]))
                txt = f"Sheet {sheet} of {f}, row labels:\n" + "\n".join(f"row {r}: {v}" for r, v in lab.items())
                out.append(_unit(sid, "sheet_rows", f"{f}, sheet {sheet}, rows {blk[0]}-{blk[-1]}", txt, title=f"{f} · {sheet}"))
    return out


def _table_units():
    from . import tables
    out = []
    for p in sorted(processed("tables").glob("SRC_*.parquet")):
        stem = p.stem
        sid = stem.split("__")[0]
        if sid not in sources().index:
            continue
        member = stem.split("__", 1)[1] + ".txt in " if "__" in stem else ""
        try:
            card = tables.card(stem, n_examples=3, max_cols=60)
        except Exception as e:                       # unreadable table: keep a stub so the file is still findable
            card = f"[{src_file(sid)}] table could not be summarised: {type(e).__name__}"
        out.append(_unit(sid, "table_card", f"{member}{src_file(sid)}, columns", card))
        out += _value_units(sid, stem, p, member)
    return out


MAX_VALUE_COLS, MAX_DISTINCT = 400, 60


def _value_units(sid, stem, path, member):
    """One unit per low-cardinality column listing its distinct values with counts, so a question that names a value
    ('Stump', 'Vacant tree pit', 'Quercus') finds the file and the column that holds it."""
    import pyarrow.parquet as pq
    out = []
    try:
        cols = [c for c in pq.ParquetFile(path).schema.names if not c.startswith("_")][:MAX_VALUE_COLS]
    except Exception:
        return out
    for c in cols:
        try:
            s = pd.read_parquet(path, columns=[c])[c].astype(str).str.strip()
        except Exception:
            continue
        vc = s[s != ""].value_counts()
        if not 2 <= len(vc) <= MAX_DISTINCT:
            continue
        if vc.index.str.fullmatch(r"-?\d+(?:\.\d+)?").mean() > 0.9 and len(vc) > 12:       # numeric measure, not a category
            continue
        txt = f"[{src_file(sid)}] column {c}: {len(vc)} distinct values with counts (blank/missing: {int((s == '').sum())}). " + \
              "; ".join(f"{v[:60]} ({n})" for v, n in vc.items())
        out.append(_unit(sid, "table_values", f"{member}{src_file(sid)}, column {c}", txt[:1800], title=f"{src_file(sid)} · {c}"))
    return out


def _layer_units():
    import geopandas as gpd
    out = []
    for p in sorted(processed("vector").glob("SRC_*.parquet")):
        sid = p.stem.split("__")[0]
        if sid not in sources().index:
            continue
        g = gpd.read_parquet(p)
        cols = []
        for c in [c for c in g.columns if c not in ("geometry",)][:40]:
            s = g[c].dropna().astype(str)
            s = s[s.str.strip() != ""]
            ex = ", ".join(repr(v[:30]) for v in s.drop_duplicates().head(3))
            cols.append(f"- {c}: {s.nunique()} distinct; e.g. {ex}")
        txt = (f"[{src_file(sid)} · layer {p.stem.split('__', 1)[1]}] {len(g)} features · CRS "
               f"{g.crs.to_string() if g.crs else None} · geometry {g.geom_type.value_counts().to_dict()}\n" + "\n".join(cols))
        out.append(_unit(sid, "layer_card", f"{src_file(sid)}, layer {p.stem.split('__', 1)[1]}", txt))
    return out


def _asset_units():
    prof = pd.read_parquet(catalog_dir() / "source_profile.parquet").set_index("Source_ID")
    out = []
    for sid, r in prof.iterrows():
        fam = r.family
        if fam not in {"raster", "pointcloud", "bim", "image", "database", "netex", "archive"}:
            continue
        info = json.loads(r.profile)
        info.pop("ok", None)
        tool = {"raster": "raster", "pointcloud": "pointcloud", "bim": "bim", "image": "maps", "database": "geometry3d",
                "netex": "text", "archive": "gtfs"}[fam]
        txt = f"[{r.Original_File}] {fam} file, {r.MB} MB, read on demand by citytools.{tool}. " + json.dumps(info, default=str)[:1500]
        out.append(_unit(sid, "asset_card", f"{r.Original_File}", txt))
    return out


def build_units() -> pd.DataFrame:
    rows = _text_units() + _sheet_units() + _table_units() + _layer_units() + _asset_units()
    df = pd.DataFrame(rows)
    df.insert(0, "unit_id", [hashlib.md5(f"{r.source_id}|{r.kind}|{r.locator}|{i}".encode()).hexdigest()[:16]
                             for i, r in enumerate(df.itertuples())])
    return df


def build_index(force: bool = False) -> pd.DataFrame:
    """Build (or load) data/index/units.parquet."""
    p = index_dir() / "units.parquet"
    if p.exists() and not force:
        return pd.read_parquet(p)
    df = build_units()
    df.to_parquet(p, index=False)
    (index_dir() / "units.manifest.json").write_text(json.dumps(
        {"units": len(df), "by_kind": df.kind.value_counts().to_dict(), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
         "rows_per_block": ROWS_PER_BLOCK}, indent=1))
    units.cache_clear(); _pack_bm25.cache_clear(); _priors_cached.cache_clear()
    return df


@lru_cache(maxsize=1)
def units() -> pd.DataFrame:
    return build_index(force=False)


# ------------------------------------------------------------------------------------------------ BM25
class _BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], float)
        self.avg = float(self.len.mean()) if len(docs) else 1.0
        df = Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        q = Counter(query)
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for t, qn in q.items():
                f = tf.get(t)
                if f:
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return s


def pack_units(pack_id: str) -> pd.DataFrame:
    ids = set(packs().loc[pack_id, "source_ids"])
    u = units()
    return u[u.source_id.isin(ids)].reset_index(drop=True)


@lru_cache(maxsize=96)
def _pack_bm25(pack_id: str):
    u = pack_units(pack_id)
    return u, _BM25([tokens(f"{t} {x}") for t, x in zip(u.title, u.text)])


COVER_FRAC = 0.2
EXTRA_WEIGHT = 0.3
KIND_PRIOR = {"sheet_rows": 0.7, "note": 0.9}
NAV_SHEETS = re.compile(r"sheet (?:Cover_Sheet|Table_of_Contents|Contents|Cover)\b", re.I)


@lru_cache(maxsize=96)
def _priors_cached(pack_id: str) -> tuple:
    u = pack_units(pack_id)
    p = u.kind.map(KIND_PRIOR).fillna(1.0).values * np.where(u.locator.str.contains(NAV_SHEETS), 0.5, 1.0)
    return tuple(p)


def _priors(pack_id: str) -> np.ndarray:
    """Down-weight row-label blocks (0.7), notes (0.9) and navigation sheets (0.5) so data sheets rank first."""
    return np.array(_priors_cached(pack_id))


# ------------------------------------------------------------------------------------------------ dense (optional)
# Backends (non-generative embedding models only):
#   ollama               — local Ollama server, model CITYTOOLS_OLLAMA_EMBED (default bge-m3, multilingual)
#   sentence-transformers — CITYTOOLS_EMBED_MODEL (default intfloat/multilingual-e5-small)
# CITYTOOLS_EMBED_BACKEND = ollama | sentence-transformers | auto (default: ollama if it serves the model, else ST)
EMBED_BACKEND = os.getenv("CITYTOOLS_EMBED_BACKEND", "auto")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_EMBED = os.getenv("CITYTOOLS_OLLAMA_EMBED", "bge-m3")
DEFAULT_MODE = os.getenv("CITYTOOLS_RETRIEVAL_MODE", "bm25")       # switch to 'hybrid' only after notebook 03 shows a gain
_ENC = None


def _ollama_post(path, payload, timeout=600):
    import urllib.request
    req = urllib.request.Request(OLLAMA_HOST + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


@lru_cache(maxsize=1)
def _ollama_has_embedder() -> bool:
    try:
        import urllib.request
        with urllib.request.urlopen(OLLAMA_HOST + "/api/tags", timeout=5) as r:
            names = [m["name"] for m in json.loads(r.read()).get("models", [])]
        return any(n == OLLAMA_EMBED or n.split(":")[0] == OLLAMA_EMBED for n in names)
    except Exception:
        return False


def embed_backend() -> str | None:
    """'ollama', 'sentence-transformers' or None (BM25 only)."""
    if EMBED_BACKEND in ("ollama", "auto") and _ollama_has_embedder():
        return "ollama"
    if EMBED_BACKEND in ("sentence-transformers", "auto"):
        try:
            import sentence_transformers  # noqa: F401
            return "sentence-transformers"
        except Exception:
            return None
    return None


def dense_available() -> bool:
    return embed_backend() is not None


def embed_model_name() -> str | None:
    b = embed_backend()
    return {"ollama": f"ollama:{OLLAMA_EMBED}", "sentence-transformers": EMBED_MODEL}.get(b)


def _encode(texts: list[str], kind: str) -> np.ndarray:
    """L2-normalised embeddings; kind = 'query' or 'passage' (e5 models need those prefixes; bge-m3 does not)."""
    b = embed_backend()
    if b == "ollama":
        out = []
        for i in range(0, len(texts), 64):
            r = _ollama_post("/api/embed", {"model": OLLAMA_EMBED, "input": [t[:4000] for t in texts[i:i + 64]]})
            out += r["embeddings"]
        e = np.asarray(out, np.float32)
    elif b == "sentence-transformers":
        global _ENC
        if _ENC is None:
            from sentence_transformers import SentenceTransformer
            _ENC = SentenceTransformer(EMBED_MODEL)
        pre = f"{kind}: " if "e5" in EMBED_MODEL.lower() else ""
        e = _ENC.encode([pre + t for t in texts], batch_size=64, normalize_embeddings=False, show_progress_bar=len(texts) > 100)
    else:
        raise RuntimeError("no embedding backend available")
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)


@lru_cache(maxsize=1)
def unit_embeddings() -> np.ndarray | None:
    """Embeddings of every unit, cached to data/index/emb_<model>_<units-hash>.npy."""
    name = embed_model_name()
    if name is None:
        return None
    u = units()
    key = hashlib.md5("".join(u.unit_id).encode()).hexdigest()[:10]
    p = index_dir() / f"emb_{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}_{key}.npy"
    if p.exists():
        return np.load(p)
    try:
        e = _encode([f"{t}\n{x[:1500]}" for t, x in zip(u.title, u.text)], "passage")
    except Exception:
        return None                                  # backend unreachable: BM25 only
    np.save(p, e.astype(np.float32))
    return e


def _dense_scores(pack_id: str, query: str):
    e = unit_embeddings()
    if e is None:
        return None
    u_all = units()
    ids = set(packs().loc[pack_id, "source_ids"])
    idx = np.where(u_all.source_id.isin(ids).values)[0]
    return e[idx] @ _encode([query], "query")[0]


# ------------------------------------------------------------------------------------------------ search
def _named_file_boost(u: pd.DataFrame, query: str) -> np.ndarray:
    ql = _fold(query.lower())
    boost = np.zeros(len(u))
    for f in u.file.unique():
        stem = _fold(f.lower()).rsplit(".", 1)[0]
        if _fold(f.lower()) in ql or (len(stem) >= 5 and re.search(rf"(?<![a-z0-9]){re.escape(stem)}(?![a-z0-9])", ql)):
            boost[(u.file == f).values] = 1.0
    return boost


UNIT_RERANK = os.getenv("CITYTOOLS_UNITRERANK", "off")      # docs (document packs only) | all | off
NEIGHBOURS = int(os.getenv("CITYTOOLS_NEIGHBOURS", "0"))     # document packs: add the other pieces of the page for the top-N passages
DOC_PAGES = os.getenv("CITYTOOLS_DOCPAGES", "0")             # opt-in: document packs get sentence passages from the page JSON (pagejson.py) instead of 900-char units
PDF_ONLY = os.getenv("CITYTOOLS_PDFONLY", "0") == "1"        # document packs: skip an HTML copy of an article whose PDF is supplied


def _document_pack(pack_id: str) -> bool:
    """A pack whose data sources are all documents with at least one PDF (papers, reports)."""
    from .core import pack_sources
    d = pack_sources(pack_id, "data")
    return len(d) > 0 and bool((d.family == "document").all()) and any(str(f).lower().endswith(".pdf") for f in d.Original_File)


def _drop_html_copies(pool: pd.DataFrame) -> pd.DataFrame:
    """Remove units of x.html when x.pdf is also in the pool's pack: the HTML copy repeats the PDF text but has no tables."""
    stems = {os.path.splitext(f)[0] for f in pool.file if str(f).lower().endswith(".pdf")}
    keep = [not (str(f).lower().endswith((".html", ".htm")) and os.path.splitext(f)[0] in stems) for f in pool.file]
    return pool[keep] if all(keep) is False and sum(keep) >= 8 else pool


def search(pack_id: str, query: str, k: int = 8, kinds: list[str] | None = None, mode: str = "auto",
           exclude_guides: bool = True, max_per_source: int | None = None, extra: str = "") -> pd.DataFrame:
    """Top-k units of a pack for a query. For document packs the 40 best BM25 candidates are reordered by a cross-encoder
    (`unitrerank`, a non-generative relevance model) before the top k are taken; other packs are plain BM25."""
    if (UNIT_RERANK != "off" and k <= 12 and kinds is None and exclude_guides and max_per_source is None
            and (UNIT_RERANK == "all" or _document_pack(pack_id))):
        from . import unitrerank
        pool = _search(pack_id, query, k=unitrerank.POOL, kinds=kinds, mode=mode, exclude_guides=exclude_guides,
                       max_per_source=max_per_source, extra=extra)
        if PDF_ONLY:
            pool = _drop_html_copies(pool)
        return unitrerank.rerank(query, pool).head(k)
    return _search(pack_id, query, k=k, kinds=kinds, mode=mode, exclude_guides=exclude_guides, max_per_source=max_per_source, extra=extra)


def _search(pack_id: str, query: str, k: int = 8, kinds: list[str] | None = None, mode: str = "auto",
            exclude_guides: bool = True, max_per_source: int | None = None, extra: str = "") -> pd.DataFrame:
    """Top-k units of a pack for a query. mode: 'bm25', 'dense', 'hybrid', or 'auto' (= CITYTOOLS_RETRIEVAL_MODE,
    default bm25). Dense/hybrid fall back to BM25 when no embedding backend is available.

    Guides are excluded by default because context() pins them anyway."""
    if mode == "auto":
        mode = DEFAULT_MODE
    u, bm = _pack_bm25(pack_id)
    s_bm = bm.scores(tokens(query))
    if extra:                                             # the Context column shares boilerplate with guides: weight it low
        s_bm = s_bm + EXTRA_WEIGHT * bm.scores(tokens(extra))
    s_bm = s_bm * _priors(pack_id)
    boost = _named_file_boost(u, f"{query} {extra}")
    query = f"{query} {extra}".strip()
    s_dense = _dense_scores(pack_id, query) if mode in ("dense", "hybrid") else None
    use = "bm25" if s_dense is None else ("dense" if mode == "dense" else "hybrid")
    if use == "bm25":
        score = s_bm * (1 + 0.5 * boost)
    elif use == "dense":
        score = s_dense + 0.1 * boost
    else:                                                     # reciprocal-rank fusion
        r_bm = pd.Series(-s_bm).rank(method="first").values
        r_de = pd.Series(-s_dense).rank(method="first").values
        score = 1 / (60 + r_bm) + 1 / (60 + r_de) + 0.01 * boost
    out = u.assign(score=score, bm25=s_bm, named=boost.astype(bool), mode=use)
    if exclude_guides:
        out = out[out.kind != "guide"]
    if kinds:
        out = out[out.kind.isin(kinds)]
    out = out.sort_values("score", ascending=False)
    out = _collapse_twins(out)
    return _diversify(out, k, max_per_source)


def _collapse_twins(ranked: pd.DataFrame) -> pd.DataFrame:
    """Keep the best-ranked copy of content that is identical across files (same sheet in .ods and .xlsx, same table in
    .csv and .json); the others are listed in `twins` so the context can still name them."""
    sig = [_signature(t, f) if kd in ("sheet_card", "table_card", "text", "note") else None
           for t, f, kd in zip(ranked.text, ranked.file, ranked.kind)]
    first, drop, twins = {}, [], {}
    for i, (idx, sg) in enumerate(zip(ranked.index, sig)):
        if sg is None:
            continue
        if sg in first and ranked.at[idx, "source_id"] != ranked.at[first[sg], "source_id"]:
            drop.append(idx); twins.setdefault(first[sg], []).append(f"{ranked.at[idx, 'source_id']} | {ranked.at[idx, 'locator']}")
        else:
            first.setdefault(sg, idx)
    out = ranked.drop(index=drop).copy()
    out["twins"] = [twins.get(i, []) for i in out.index]
    return out


def _signature(text: str, file: str) -> str:
    """Content fingerprint that ignores the file name, so the .ods and .xlsx (or .csv and .json) copy of one table collide."""
    t = _fold(str(text).lower()).replace(_fold(file.lower()), " ")
    stem = re.sub(r"\.[a-z0-9]+$", "", _fold(file.lower()))
    t = t.replace(stem, " ")
    return hashlib.md5(re.sub(r"[^a-z0-9]+", "", t)[:1500].encode()).hexdigest()


def _diversify(ranked: pd.DataFrame, k: int, max_per_source: int | None) -> pd.DataFrame:
    """Every file named in the question gets its best unit first; then no source takes more than max_per_source slots
    (default ceil(k/2)), so multi-file questions see all their files."""
    cap = max_per_source or max(1, math.ceil(k / 2))
    picked, per = [], Counter()
    for f in ranked[ranked.named].file.unique():
        i = ranked[ranked.file == f].index[0]
        picked.append(i); per[ranked.at[i, "source_id"]] += 1
    # Top-ranked units first (all but the last `slots` places), then source coverage: each source not yet shown
    # contributes its best unit when that scores >= COVER_FRAC of the best (answers often need several files, and
    # single-locator passages would otherwise crowd the others out), then the remaining ranks.
    top = float(ranked.score.max()) if len(ranked) else 0.0
    slots = max(1, math.ceil(k / 3))
    head = k - slots
    for i, r in ranked.iterrows():
        if len(picked) >= head:
            break
        if i in picked or (r.kind != "sheet_card" and per[r.source_id] >= cap):
            continue
        picked.append(i)
        if r.kind != "sheet_card":
            per[r.source_id] += 1
    for i, r in ranked.iterrows():
        if len(picked) >= k or top <= 0:
            break
        if i in picked or per[r.source_id] > 0 or r.score < COVER_FRAC * top:
            continue
        picked.append(i); per[r.source_id] += 1
    for i, r in ranked.iterrows():
        if len(picked) >= k:
            break
        if i in picked:
            continue
        if r.kind != "sheet_card" and per[r.source_id] >= cap:      # sheet cards are one-per-sheet already: no file cap
            continue
        picked.append(i)
        if r.kind != "sheet_card":
            per[r.source_id] += 1
    if len(picked) < k:                                   # pack too small for the cap: fill with the rest
        picked += [i for i in ranked.index if i not in picked][: k - len(picked)]
    return ranked.loc[picked[:k]].sort_values("score", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ prompt context
def source_list(pack_id: str) -> str:
    """One line per pack source: ID · file · family · role (what the model can cite and which tool reads it)."""
    s = sources().loc[list(packs().loc[pack_id, "source_ids"])]
    return "\n".join(f"- {r.Source_ID} · {r.Original_File} · {r.family} · {r.role}" for r in s.itertuples())


_BOILER = re.compile(r"worksheet contains|shorthand is used|^Table [A-Z0-9]+$|Department for Transport statistics|"
                     r"Accredited Official Statistics|refer to notes|^This (?:table|sheet)", re.I)


def sheet_directory(pack_id: str, title_chars: int = 110) -> str:
    """Every sheet of every spreadsheet in the pack, one line each: file · sheet · title row (A1).

    Spreadsheet packs hold many near-identical sheets; listing them lets the model name the exact sheet for
    cells.lookup instead of relying on ranking. Navigation and Notes sheets are skipped."""
    from . import cells
    lines = []
    for sid in packs().loc[pack_id, "source_ids"]:
        if sources().loc[sid, "family"] != "spreadsheet":
            continue
        df = cells._cells(sid)
        for sh in dict.fromkeys(df.sheet):
            if re.fullmatch(r"(?:Cover_Sheet|Table_of_Contents|Contents|Cover|Notes)", sh, re.I):
                continue
            d = df[df.sheet == sh]
            a = d[(d.col == 1)].sort_values("row")
            title = str(a.display.iloc[0]) if len(a) else ""
            unit = next((str(x) for x in a.display.head(10) if re.search(r"\((?:[^)]*)\)\s*$", str(x))), "")
            yrs = [int(m.group(0)) for x in a.display.astype(str) for m in [re.match(r"^(19|20)\d{2}\b", x.strip())] if m]
            span = f" · rows: {min(yrs)}…{max(yrs)}" if len(yrs) >= 3 else ""
            lines.append(f"- {sid} · {src_file(sid)} · sheet {sh} · {title[:title_chars]}" +
                         (f" · unit: {unit[:40]}" if unit and unit != title else "") + span)
    return "\n".join(lines)


def _page_neighbours(pack_id: str, hits: pd.DataFrame, top: int) -> dict:
    """Long pages are cut into pieces of at most 900 characters, so a table row can sit in the piece after the one that matched.
    For the `top` best text passages return the other pieces of the same page (same source and locator) not already in `hits`."""
    u = pack_units(pack_id)
    pos = {(a, b, c[:80]): i for i, (a, b, c) in enumerate(zip(u.source_id, u.locator, u.text))}
    shown = {(a, b, c[:80]) for a, b, c in zip(hits.source_id, hits.locator, hits.text)}
    out = {}
    for r in hits.head(top).itertuples():
        key = (r.source_id, r.locator, r.text[:80])
        i = pos.get(key)
        if i is None or r.kind != "text":
            continue
        for j in (i - 1, i + 1):
            if 0 <= j < len(u) and u.source_id[j] == r.source_id and u.locator[j] == r.locator and u.kind[j] == "text":
                k2 = (u.source_id[j], u.locator[j], u.text[j][:80])
                if k2 not in shown:
                    out.setdefault(key, []).append(("[earlier on the same page] " if j < i else "[later on the same page] ") + u.text[j].strip())
    return out


def context(pack_id: str, question: str, extra: str = "", k: int = 8, budget_chars: int = 9000,
            guide_chars: int = 4000, directory_chars: int = 12000) -> dict:
    """Prompt context for one question: pinned guides, the pack's source list, and the top-k retrieved units.

    Returns {'text', 'hits', 'guides', 'sources', 'sheets'}; 'sheets' is the sheet directory (spreadsheet packs). Retrieved units are
    added in rank order until the character budget is spent; each is printed with its citeable locator."""
    from .text import guides
    g = guides(pack_id, max_chars=guide_chars)
    srcs = source_list(pack_id)
    if any(sources().loc[s, "family"] == "spreadsheet" for s in packs().loc[pack_id, "source_ids"]):
        k = max(k, 12)                                   # spreadsheet packs: many near-identical sheets
    hits = search(pack_id, question, k=k, extra=extra)
    if DOC_PAGES == "1" and _document_pack(pack_id):
        from . import pagejson
        ps = pagejson.passages(pack_id, question, k=int(os.getenv("CITYTOOLS_DOCPAGES_K", "10")))
        if ps:
            hits = pd.DataFrame([{"kind": "text", "source_id": p["source_id"], "file": p["file"], "family": "document", "role": "data",
                                  "locator": p["locator"], "title": p["file"], "text": p["text"], "score": 1.0, "twins": []} for p in ps])
    blocks, used, rest = [], 0, []
    more = _page_neighbours(pack_id, hits, NEIGHBOURS) if NEIGHBOURS and _document_pack(pack_id) else {}
    if more:
        budget_chars += 1500 * NEIGHBOURS
    for r in hits.itertuples():
        b = f"[{r.kind}] {r.source_id} | {r.locator}\n{r.text.strip()}"
        if (r.source_id, r.locator, r.text[:80]) in more:
            b += "\n" + "\n".join(more[(r.source_id, r.locator, r.text[:80])])
        if r.twins:
            b += "\n(identical content also in: " + "; ".join(r.twins[:3]) + ")"
        if r.kind == "sheet_card" and len(b) > 900:          # keep cards compact so more sheets fit the budget
            b = b[:900] + " …"
        if used + len(b) > budget_chars and blocks:
            rest.append(f"- [{r.kind}] {r.source_id} | {r.locator}")   # over budget: still name it
            continue
        blocks.append(b); used += len(b)
    if rest:
        blocks.append("Also relevant (not shown; open with a tool):\n" + "\n".join(rest))
    sd = sheet_directory(pack_id)[:directory_chars]
    txt = ("## Pack guides (organiser conventions — follow them)\n" + g + "\n\n## Sources in this pack\n" + srcs +
           (("\n\n## Spreadsheet sheets in this pack\n" + sd) if sd else "") +
           "\n\n## Retrieved material (cite as SOURCE_ID | locator)\n" + "\n\n".join(blocks))
    return {"text": txt, "hits": hits, "guides": g, "sources": srcs, "sheets": sd}
