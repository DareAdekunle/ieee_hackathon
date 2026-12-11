"""OCR image-only PDF pages using local, non-generative tools."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import warnings
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from PIL import Image

from .preparation import atomic_json, file_hash

DPI = 180
MIN_NATIVE_CHARS = 40
OCR_VERSION = "pdfocr-1"


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def _page_ocr(path, page, cache_dir):
    renderer = shutil.which("pdftoppm")
    if not renderer:
        raise RuntimeError("PDF OCR requires Poppler's pdftoppm executable")
    try:
        engine_version = version("rapidocr-onnxruntime")
    except PackageNotFoundError as e:
        raise RuntimeError("PDF OCR requires rapidocr-onnxruntime") from e
    key = f"{file_hash(path)}_{page}_{DPI}_{OCR_VERSION}_{engine_version}_{file_hash(renderer)[:16]}"
    cache = Path(cache_dir) / f"{key}.json" if cache_dir else None
    if cache and cache.exists():
        try:
            rows = json.loads(cache.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or not all(
                isinstance(row, dict) and isinstance(row.get("box"), list) and len(row["box"]) == 4
                and isinstance(row.get("text"), str) and isinstance(row.get("confidence"), (int, float))
                for row in rows
            ):
                raise ValueError("Invalid cached OCR data")
        except (json.JSONDecodeError, ValueError):
            rows = None
        if rows is not None:
            if not rows:
                warnings.warn(f"OCR found no text on page {page} of {Path(path).name}", RuntimeWarning)
            return rows
    with tempfile.TemporaryDirectory(prefix="citytools-pdf-") as tmp:
        prefix = Path(tmp) / "page"
        subprocess.run([renderer, "-f", str(page), "-l", str(page), "-r", str(DPI), "-singlefile", "-png",
                        str(path), str(prefix)], check=True, capture_output=True, timeout=120)
        with Image.open(str(prefix) + ".png") as image:
            result, _ = _engine()(np.asarray(image.convert("RGB")))
    rows = []
    for box, text, confidence in result or []:
        xs, ys = [point[0] for point in box], [point[1] for point in box]
        rows.append({"text": str(text), "confidence": float(confidence),
                     "box": [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))]})
    rows.sort(key=lambda row: (row["box"][1], row["box"][0]))
    if cache:
        atomic_json(cache, rows)
    if not rows:
        warnings.warn(f"OCR found no text on page {page} of {Path(path).name}", RuntimeWarning)
    return rows


def _line_groups(rows):
    """Join adjacent OCR boxes on the same baseline without bridging wide column gaps."""
    groups = []
    for row in sorted(rows, key=lambda item: (item["box"][0], item["box"][1])):
        x0, y0, x1, y1 = row["box"]
        height = y1 - y0
        if height <= 0 or x1 <= x0:
            groups.append(dict(row))
            continue
        candidates = []
        for i, group in enumerate(groups):
            gx0, gy0, gx1, gy1 = group["box"]
            gh = gy1 - gy0
            overlap = min(y1, gy1) - max(y0, gy0)
            gap = x0 - gx1
            if gh > 0 and overlap >= 0.65 * min(height, gh) and 0 <= gap <= min(height, gh):
                candidates.append((gap, i))
        if not candidates:
            groups.append({"box": list(row["box"]), "text": row["text"], "confidence": row["confidence"]})
            continue
        _, i = min(candidates)
        group = groups[i]
        gx0, gy0, gx1, gy1 = group["box"]
        group["box"] = [min(gx0, x0), min(gy0, y0), max(gx1, x1), max(gy1, y1)]
        group["text"] += " " + row["text"]
        group["confidence"] = min(group["confidence"], row["confidence"])
    return sorted(groups, key=lambda item: (item["box"][1], item["box"][0]))


def pdf_units(path, cache_dir=None):
    """Return native page text and OCR text with page/pixel locators."""
    from pypdf import PdfReader

    units = []
    for page_number, page in enumerate(PdfReader(path).pages, 1):
        native = page.extract_text() or ""
        if native.strip():
            units.append((f"page {page_number}", native))
        if len("".join(native.split())) >= MIN_NATIVE_CHARS or not page.images:
            continue
        for row in _line_groups(_page_ocr(path, page_number, cache_dir)):
            x0, y0, x1, y1 = row["box"]
            locator = (f"page {page_number}, OCR pixels ({x0},{y0})-({x1},{y1}) "
                       f"at {DPI} dpi, confidence {row['confidence']:.2f}")
            units.append((locator, row["text"]))
    return units
