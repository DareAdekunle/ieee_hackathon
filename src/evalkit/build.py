"""Assemble eval_core from the three generator modules: weighting, de-duplication, case grouping, provenance."""
from __future__ import annotations

import hashlib
import json
import random
import uuid
from datetime import datetime, timezone

import pandas as pd

from . import audit, gen_bus, gen_hsy, gen_tpo
from .schema import QA

GENERATOR_VERSION = "evalkit-0.1.3"
MODULES = [gen_bus, gen_hsy, gen_tpo]
NS = uuid.UUID("6f1c2a52-6a9b-4c33-9a64-2f4f5d1c0e11")      # fixed namespace -> stable IDs for the same content


def _one(mod, template_id, fn, rng, seed):
    out = fn(rng)
    q, ans, ev, els, qtype, srcs = out[:6]
    ctx = out[6] if len(out) > 6 else mod.CONTEXTS["default"]
    qid = str(uuid.uuid5(NS, template_id + "|" + q))
    return QA(ID=qid, Case_ID="", Domain=mod.DOMAIN, pack_id=mod.PACK, Question=q, Context=ctx,
              Source_IDs=sorted(set(srcs)), Answer=ans, Evidence=ev, elements=[e.to_dict() for e in els],
              qtype=qtype, template_id=template_id, seed=seed, generator_version=GENERATOR_VERSION)


def generate(seed: int = 20261122, scale: float = 1.0, case_size: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (eval_core records, generation log). Same seed + same data = same set."""
    rows, log = [], []
    for mod in MODULES:
        for tid, (fn, weight) in mod.TEMPLATES.items():
            want = max(1, round(weight * scale))
            got, tries, seen = 0, 0, set()
            while got < want and tries < want * 6:
                s = seed + tries + int(hashlib.md5(tid.encode()).hexdigest(), 16) % 100_000   # stable across runs
                rng = random.Random(s)
                tries += 1
                try:
                    qa = _one(mod, tid, fn, rng, s)
                except Exception as e:                       # a template may not apply to a random draw
                    log.append({"template_id": tid, "seed": s, "status": f"skip: {type(e).__name__}: {e}"[:160]})
                    continue
                if qa.Question in seen:
                    continue
                seen.add(qa.Question)
                rows.append(qa.to_record()); got += 1
                log.append({"template_id": tid, "seed": s, "status": "ok"})
    df = pd.DataFrame(rows)
    # cases: shuffle within each domain, then group consecutive questions (Test cases hold ~4 related questions)
    parts = []
    for dom, d in df.groupby("Domain"):
        d = d.sample(frac=1, random_state=seed).reset_index(drop=True)
        d["Case_ID"] = [str(uuid.uuid5(NS, f"{dom}|case|{i // case_size}")) for i in range(len(d))]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["audit_type"] = df.Question.map(audit.primary)
    return df, pd.DataFrame(log)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(df: pd.DataFrame, out_dir, seed: int, name: str = "eval_core") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.parquet"
    rec = df.copy()
    rec["elements"] = rec.elements.map(json.dumps)            # stable, readable storage of nested elements
    rec.to_parquet(p, index=False)
    manifest = {"file": p.name, "rows": len(df), "sha256": file_sha256(p), "seed": seed,
                "generator_version": GENERATOR_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "built_from": "Train families only: dft-bus-2026, hsy-energy-2024, liverpool-tpo-2026",
                "answers": "computed by citytools; no language model wrote any answer",
                "by_domain": df.Domain.value_counts().to_dict(), "by_template": df.template_id.value_counts().to_dict()}
    (out_dir / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def load(out_dir, name: str = "eval_core") -> pd.DataFrame:
    df = pd.read_parquet(out_dir / f"{name}.parquet")
    df["elements"] = df.elements.map(json.loads)
    return df
