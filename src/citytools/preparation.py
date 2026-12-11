"""Reusable data-preparation and cache-fingerprint helpers."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd


def file_hash(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_fingerprint(name) -> str:
    path = shutil.which(name)
    return file_hash(path) if path else "missing"


def json_records(path) -> pd.DataFrame:
    """Flatten a JSON record array without converting nulls to literal strings."""
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise ValueError("JSON records must be an array of objects")
    frame = pd.json_normalize(data, sep=".").astype("string")
    frame.insert(0, "_record", range(len(frame)))
    return frame


def atomic_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
            name = f.name
            json.dump(value, f, ensure_ascii=False, indent=1)
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def parser_fingerprint(notebook_path, extra_paths=()) -> str:
    """Hash code-cell sources, not notebook outputs or execution metadata."""
    notebook = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    code = [cell.get("source", []) for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    digest = hashlib.sha256(json.dumps(code, ensure_ascii=False).encode())
    for path in extra_paths:
        digest.update(file_hash(path).encode())
    for package in ("pandas", "numpy", "pyarrow", "openpyxl", "odfpy", "pyogrio", "geopandas",
                    "pypdf", "python-docx", "beautifulsoup4", "lxml", "rapidocr-onnxruntime"):
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = "missing"
        digest.update(f"{package}={installed}\n".encode())
    digest.update(binary_fingerprint("pdftoppm").encode())
    return digest.hexdigest()


def cache_valid(manifest, source, parser_version, required_outputs=(), current_outputs=None) -> bool:
    manifest = Path(manifest)
    if not manifest.exists():
        return False
    try:
        info = json.loads(manifest.read_text(encoding="utf-8"))
        outputs = info["outputs"]
        normalized_outputs = {str(Path(p).resolve()) for p in outputs}
        return (info["source_sha256"] == file_hash(source)
                and info["parser_version"] == parser_version
                and bool(outputs)
                and all(str(Path(p).resolve()) in normalized_outputs for p in required_outputs)
                and (current_outputs is None or normalized_outputs == {str(Path(p).resolve()) for p in current_outputs})
                and all(Path(p).is_file() and file_hash(p) == digest for p, digest in outputs.items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def save_cache(manifest, source, parser_version, outputs) -> None:
    outputs = [Path(p).resolve() for p in outputs]
    if not outputs or not all(p.is_file() for p in outputs):
        raise FileNotFoundError("Cannot cache missing parser outputs")
    atomic_json(manifest, {"source_sha256": file_hash(source), "parser_version": parser_version,
                           "outputs": {str(p): file_hash(p) for p in outputs}})


def managed_outputs(source_id, family, directories):
    """List only outputs belonging to one source and its parser family."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(source_id)):
        raise ValueError(f"Invalid source ID: {source_id!r}")
    dirs = {key: Path(value) for key, value in directories.items()}
    if family in {"document", "metadata", "schema", "netex"}:
        paths = [dirs["text"] / f"{source_id}.jsonl"]
    elif family in {"table", "gtfs", "json_records", "cityjson"}:
        paths = [dirs["tables"] / f"{source_id}.parquet"]
    elif family == "spreadsheet":
        paths = [dirs["cells"] / f"{source_id}.parquet", dirs["cells"] / f"{source_id}__merged.parquet"]
    elif family == "vector":
        paths = list(dirs["vector"].glob(f"{source_id}__*.parquet"))
    elif family == "archive":
        root = dirs["archives"] / source_id
        paths = list(root.rglob("*")) if root.exists() else []
        paths += list(dirs["tables"].glob(f"{source_id}__*.parquet"))
        paths += list(dirs["vector"].glob(f"{source_id}__*.parquet"))
    else:
        raise ValueError(f"No managed parser outputs for family {family!r}")
    return sorted(p for p in paths if p.is_file())


def staged_parse(source_id, family, directories, parser, source=None):
    """Parse in a temporary directory, then replace only this source's outputs."""
    directories = {key: Path(value) for key, value in directories.items()}
    old = set(managed_outputs(source_id, family, directories))
    source_hash = file_hash(source) if source is not None else None
    with tempfile.TemporaryDirectory(prefix=".citytools-parse-", dir=directories["text"].parent) as tmp:
        stage = {key: Path(tmp) / key for key in directories}
        for path in stage.values():
            path.mkdir(parents=True)
        detail = parser(stage)
        staged = managed_outputs(source_id, family, stage)
        if not staged:
            raise RuntimeError(f"Parser produced no outputs for {source_id}")
        if family == "spreadsheet" and stage["cells"] / f"{source_id}.parquet" not in staged:
            raise RuntimeError(f"Parser produced no primary spreadsheet output for {source_id}")
        if source is not None and file_hash(source) != source_hash:
            raise RuntimeError(f"Source changed while parsing {source_id}")
        new = set()
        for file in staged:
            key = next(key for key, root in stage.items() if file.is_relative_to(root))
            target = directories[key] / file.relative_to(stage[key])
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(file, target)
            new.add(target)
        for obsolete in old - new:
            obsolete.unlink()
    return detail, sorted(new)


def clear_runtime_caches():
    """Clear in-process readers after the notebook replaces derived files."""
    for module_name, names in {
        "citytools.core": ("sources", "packs", "questions"),
        "citytools.tables": ("table",),
        "citytools.cells": ("_cells",),
        "citytools.spatial": ("load",),
        "citytools.retrieve": ("units", "_pack_bm25", "_priors_cached", "unit_embeddings"),
        "qaloop.sqlphase": ("_typed_table",),
    }.items():
        module = sys.modules.get(module_name)
        if module:
            for name in names:
                cached = getattr(module, name, None)
                if hasattr(cached, "cache_clear"):
                    cached.cache_clear()
    tables = sys.modules.get("citytools.tables")
    if tables and tables._CON is not None:
        tables._CON.close()
        tables._CON = None
    sqlphase = sys.modules.get("qaloop.sqlphase")
    if sqlphase:
        if sqlphase._PCON is not None:
            sqlphase._PCON.close()
            sqlphase._PCON = None
        sqlphase._PREG.clear()
        sqlphase._FILEVIEW.clear()
        sqlphase._NUMCOLS.clear()
