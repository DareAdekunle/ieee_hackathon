"""Scanned-map tools (Sanborn sheets): OCR word boxes, label search, crops and colour sampling.

The pack guide warns that OCR is an imperfect aid, not a substitute for reading the image. These tools locate
evidence; the map's own key decides meanings. Pixel positions help locate evidence but are not georeferencing.
"""
from __future__ import annotations

import difflib
from functools import lru_cache

import numpy as np
import pandas as pd
from PIL import Image

from .core import Evidence, ToolResult, processed, src_file, src_path

Image.MAX_IMAGE_PIXELS = None
OCR_TILE = 2000          # px; large sheets are OCR'd in overlapping tiles
OCR_OVERLAP = 200


@lru_cache(maxsize=4)
def image(source_id: str) -> Image.Image:
    return Image.open(src_path(source_id)).convert("RGB")


def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def ocr(source_id: str, force: bool = False) -> pd.DataFrame:
    """Word/line boxes: text, score, x0, y0, x1, y1 (sheet pixel coordinates). Cached to processed/images/."""
    out = processed("images", f"{source_id}__ocr.parquet")
    if out.exists() and not force:
        return pd.read_parquet(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    im, eng, rows = image(source_id), _ocr_engine(), []
    W, H = im.size
    step = OCR_TILE - OCR_OVERLAP
    for y in range(0, H, step):
        for x in range(0, W, step):
            tile = np.asarray(im.crop((x, y, min(x + OCR_TILE, W), min(y + OCR_TILE, H))))
            res, _ = eng(tile)
            for box, text, score in res or []:
                xs, ys = [p[0] + x for p in box], [p[1] + y for p in box]
                rows.append({"text": text, "score": float(score), "x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys)})
    df = pd.DataFrame(rows)
    if not df.empty:                                  # drop duplicates from tile overlaps
        df["cx"], df["cy"] = (df.x0 + df.x1) / 2, (df.y0 + df.y1) / 2
        df = df.sort_values("score", ascending=False)
        df = df.loc[~df.assign(k=df.text.str.lower() + (df.cx // 20).astype(int).astype(str) + (df.cy // 20).astype(int).astype(str))
                    .duplicated("k")].drop(columns=["cx", "cy"]).sort_values(["y0", "x0"])
    df.to_parquet(out, index=False)
    return df


def _norm(t: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


def find_label(source_id: str, text: str, cutoff: float = 0.6, top: int = 5) -> pd.DataFrame:
    """OCR boxes that best match `text`, ignoring case, spaces and punctuation ('Fire Eng. Ho.' ~ 'FIREENGHO').

    match = 1.0 when the normalised query is contained in the box text, otherwise the best fuzzy ratio
    against same-length windows of the box text."""
    df = ocr(source_id)
    q = _norm(text)

    def score(t):
        t = _norm(t)
        if not t or not q:
            return 0.0
        if q in t:
            return 1.0
        n = len(q)
        wins = [t[i:i + n] for i in range(max(1, len(t) - n + 1))]
        return max(difflib.SequenceMatcher(None, q, w).ratio() for w in wins)

    sub = df.assign(match=df.text.map(score))
    return sub[sub.match >= cutoff].sort_values(["match", "score"], ascending=False).head(top)


def crop(source_id: str, box, pad: int = 150, save: bool = True, scale: float = 1.0):
    """Crop around (x0, y0, x1, y1) with padding; optionally save to processed/images/crops/ and return the path."""
    im = image(source_id)
    x0, y0, x1, y1 = box
    c = im.crop((max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(im.width, int(x1 + pad)), min(im.height, int(y1 + pad))))
    if scale != 1.0:
        c = c.resize((int(c.width * scale), int(c.height * scale)), Image.LANCZOS)
    if not save:
        return c
    p = processed("images", "crops", f"{source_id}__{int(x0)}_{int(y0)}_{int(x1)}_{int(y1)}_p{pad}.png")
    p.parent.mkdir(parents=True, exist_ok=True)
    c.save(p)
    return p


PALETTE = {"pink/red": (222, 150, 150), "yellow": (230, 210, 120), "blue": (140, 170, 200), "grey": (160, 160, 160),
           "green": (150, 190, 140), "brown": (170, 130, 90), "paper (uncoloured)": (235, 225, 200), "black ink": (40, 40, 40)}


def colours(source_id: str, box, k: int = 4, ignore_ink: bool = True) -> ToolResult:
    """Dominant colours in a box (median-cut quantisation) with the nearest palette name.

    Palette names are descriptive only; the sheet's key says what each colour means."""
    c = image(source_id).crop(tuple(int(v) for v in box))
    q = c.quantize(colors=k + 2, method=Image.Quantize.MEDIANCUT)
    pal = np.array(q.getpalette()[: 3 * (k + 2)]).reshape(-1, 3)
    counts = np.bincount(np.asarray(q).ravel(), minlength=len(pal))
    rows = []
    for idx in np.argsort(-counts):
        rgb = tuple(int(v) for v in pal[idx])
        name = min(PALETTE, key=lambda n: sum((a - b) ** 2 for a, b in zip(PALETTE[n], rgb)))
        if ignore_ink and name == "black ink":
            continue
        rows.append({"rgb": rgb, "share": counts[idx] / counts.sum(), "nearest": name})
    df = pd.DataFrame(rows).head(k)
    return ToolResult(df.iloc[0].nearest if len(df) else None, None,
                      [Evidence(source_id, f"{src_file(source_id)}, pixel box {tuple(int(v) for v in box)}")],
                      ["descriptive colour only; interpret with the map key", "pixel positions are not georeferencing"],
                      data=df)
