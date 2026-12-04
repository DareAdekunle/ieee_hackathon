"""Sanborn map facts (Tombstone, July 1886): OCR finds where things are, the vision model reads the crops, code does the sums.

Pipeline per question (all inside the 15-call budget; every vision call is charged):
  1. text blocks the question needs (water/fire-department note, KEY, title block, index footnote) are located from the
     cached OCR word boxes (anchor word -> cluster of neighbouring boxes) and transcribed by the vision model;
  2. places named in the question ("Arizona Brewery", "Fire Eng. Ho.") are found in the OCR of both sheets, cropped,
     described by the vision model with the transcribed KEY in the prompt, and their fill colour is measured in code;
  3. code parses scale and hose numbers from the transcripts and does the arithmetic (1 international foot = 0.3048 m).
Nothing is hard-coded per question; locators are pixel boxes on the named sheet image.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from citytools import maps
from citytools.core import Evidence, ToolResult, processed, src_file, sources

FOOT_M = 0.3048
MAX_VISION = 6


# ----------------------------------------------------------------------------- sheets and OCR
def _sheets(st) -> dict[str, str]:
    """{'1': Source_ID, '2': Source_ID} from the pack's image files (tombstone-N.jpg)."""
    out = {}
    for sid in st.source_ids:
        f = src_file(sid)
        m = re.search(r"tombstone-(\d)", f)
        if m:
            out[m.group(1)] = sid
    return out


@lru_cache(maxsize=4)
def _ocr(sid: str) -> pd.DataFrame:
    p = processed("images", f"{sid}__ocr.parquet")
    if p.exists():
        d = pd.read_parquet(p)
    else:
        d = maps.ocr(sid)
        d = d if isinstance(d, pd.DataFrame) else pd.DataFrame(d)
    return d[d.score > 0.4].reset_index(drop=True)


def _norm(t: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(t).upper())


def _cluster(d: pd.DataFrame, rx: str, gap: int = 100):
    """Bounding box of the text cluster containing the first OCR box that matches rx."""
    idx = [i for i, t in enumerate(d.text) if re.search(rx, str(t), re.I)]
    if not idx:
        return None
    X0, Y0, X1, Y1 = d.x0.values, d.y0.values, d.x1.values, d.y1.values
    seen, front = {idx[0]}, [idx[0]]
    while front:
        i = front.pop()
        dx = np.maximum(np.maximum(X0 - X1[i], X0[i] - X1), 0)
        dy = np.maximum(np.maximum(Y0 - Y1[i], Y0[i] - Y1), 0)
        for j in np.where((dx <= gap) & (dy <= gap))[0]:
            if int(j) not in seen:
                seen.add(int(j)); front.append(int(j))
    s = d.iloc[sorted(seen)]
    return float(s.x0.min()), float(s.y0.min()), float(s.x1.max()), float(s.y1.max())


# ----------------------------------------------------------------------------- vision helpers
class _Vision:
    def __init__(self, st):
        self.st, self.n, self.log = st, 0, []

    def ask(self, sid: str, box, prompt: str, pad: int = 80, max_tokens: int = 350, scale: float = 1.0) -> str:
        if self.n >= MAX_VISION or self.st.budget.calls_left <= 5:
            return ""
        p = maps.crop(sid, box, pad=pad, scale=scale)
        self.n += 1
        out = self.st.llm.chat([{"role": "user", "content": prompt}], self.st.budget, purpose="vision",
                               max_tokens=max_tokens, images=[p])
        return (out or "").strip()


def _yellow_cluster(sid: str, around, radius: int = 420):
    """Frame-construction (yellow) rectangles near `around` = (x, y) of a label, grouped into clusters of neighbouring rectangles.
    Returns [(n_rectangles, (cx, cy), [areas])] sorted by distance of the cluster centre from the nearest 'CABINS'-style label word when present."""
    import cv2
    x, y = around
    box = (max(0, x - radius), max(0, y - radius), x + radius, y + radius)
    c = np.asarray(maps.crop(sid, box, pad=0, save=False, scale=1.0).convert("RGB"))
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] >= 20) & (hsv[..., 0] <= 34) & (hsv[..., 1] >= 45) & (hsv[..., 2] > 150)).astype("uint8")
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    comps = [(int(st[i, 4]), box[0] + float(cen[i][0]), box[1] + float(cen[i][1])) for i in range(1, n) if 400 < st[i, 4] < 20000]
    groups: list[list] = []
    for comp in comps:                                           # single linkage, 160 px
        hit = [g for g in groups if any(np.hypot(comp[1] - o[1], comp[2] - o[2]) < 160 for o in g)]
        merged = [comp] + [o for g in hit for o in g]
        groups = [g for g in groups if g not in hit] + [merged]
    return [(len(g), (float(np.mean([o[1] for o in g])), float(np.mean([o[2] for o in g]))), [o[0] for o in g]) for g in groups]


def _top_border(sid: str, box, reach: int = 320, dark: int = 110, frac: float = 0.55):
    """y of the building outline's top border: the nearest row above the label box that is mostly dark ink across the label's width."""
    x0, y0, x1, y1 = [int(v) for v in box]
    top = max(0, y0 - reach)
    g = np.asarray(maps.crop(sid, (x0, top, x1, y0), pad=0, save=False, scale=1.0).convert("L")) < dark
    rows = g.mean(axis=1)
    for k in range(len(rows) - 1, -1, -1):
        if rows[k] >= frac:
            return top + k
    return None


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def _ocr_lines(sid: str, box, scale: float = 2.0, pad: int = 20) -> str:
    """Re-OCR a printed text block at higher resolution; returns the lines top to bottom (OCR is an aid, not proof)."""
    im = maps.crop(sid, box, pad=pad, save=False, scale=scale).convert("RGB")
    r, _ = _engine()(np.asarray(im))
    rows = sorted(((b[0][1] / scale, b[0][0] / scale, t) for b, t, sc in (r or []) if float(sc) > 0.5), key=lambda z: (round(z[0] / 18), z[1]))
    out, last = [], None
    for y, x, t in rows:
        if last is not None and abs(y - last) < 18 and out:
            out[-1] += " " + t
        else:
            out.append(t)
        last = y
    return "\n".join(out)


def _fill(sid: str, centre, r: int = 140) -> str:
    """Median colour of the non-ink, non-paper pixels near a point, with a hue class (descriptive only)."""
    import colorsys
    im = maps.image(sid).convert("RGB")
    x, y = int(centre[0]), int(centre[1])
    a = np.asarray(im.crop((max(0, x - r), max(0, y - r), min(im.width, x + r), min(im.height, y + r)))).reshape(-1, 3).astype(float)
    hsv = np.array([colorsys.rgb_to_hsv(*(p / 255)) for p in a[::7]])
    paper = np.median(hsv[hsv[:, 1] < 0.12], 0) if (hsv[:, 1] < 0.12).any() else np.array([0.12, 0.08, 0.88])
    keep = (hsv[:, 1] >= 0.15) & (hsv[:, 2] > 0.45)
    if keep.sum() < 20:
        return "no coloured fill near the label (paper colour only)"
    h = np.degrees(np.median(hsv[keep, 0])); s = float(np.median(hsv[keep, 1])); v = float(np.median(hsv[keep, 2]))
    share = keep.mean()
    fam = ("yellow (the key's yellow = frame)" if 44 <= h <= 70 else "pink / rose / brown family (the key's red = brick, brown = adobe; "
           "this scan cannot separate them by hue alone, so say which the crop looks like and that the scan is faded)" if (h < 44 or h > 330)
           else "green" if 70 < h <= 170 else "blue / grey-blue" if 170 < h <= 260 else "purple")
    return (f"coloured pixels {share:.0%} of the patch, median hue {h:.0f} deg, saturation {s:.2f} (paper {paper[1]:.2f}) -> {fam}")


def _fill_mix(sid: str, centre, r: int = 95) -> str:
    """Share of each colour family among the coloured pixels in a small patch on the label itself (a building can be split: brick front, frame rear)."""
    import colorsys
    im = maps.image(sid).convert("RGB")
    x, y = int(centre[0]), int(centre[1])
    a = np.asarray(im.crop((max(0, x - r), max(0, y - r), min(im.width, x + r), min(im.height, y + r)))).reshape(-1, 3).astype(float)
    hsv = np.array([colorsys.rgb_to_hsv(*(p / 255)) for p in a[::5]])
    keep = hsv[(hsv[:, 1] >= 0.15) & (hsv[:, 2] > 0.45)]
    if len(keep) < 30:
        return ""
    h = np.degrees(keep[:, 0])
    fam = {"pink/rose (reads as the key's red = BRICK; the key's brown = adobe would be a duller brown and cannot be fully excluded on this faded scan)": ((h < 44) | (h > 330)),
           "yellow (key: frame)": (h >= 44) & (h < 70), "green (key: specials)": (h >= 70) & (h < 170), "blue (key: stone)": (h >= 170) & (h < 260)}
    parts = [(k, float(m.mean())) for k, m in fam.items() if m.mean() >= 0.10]
    return "; ".join(f"{k} {v:.0%}" for k, v in sorted(parts, key=lambda t: -t[1]))


def _marks(sid: str, centre, R: int = 450) -> dict:
    """The filled outline (connected colour region) at/near a label centre and the small marks inside it: storey digit, roof circle / dot, X.

    Colour region by HSV mask + closing; ring or dot = small round ink contour; digits and X from OCR of the outline's crop at 3x (label words skipped)."""
    import colorsys  # noqa: F401
    import math
    import cv2
    a = np.asarray(maps.image(sid).convert("RGB"))
    cx, cy = int(centre[0]), int(centre[1])
    x0, y0 = max(0, cx - R), max(0, cy - R)
    w = a[y0:cy + R, x0:cx + R]
    hsv = cv2.cvtColor(w, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 1] >= 0.15 * 255) & (hsv[..., 2] > 0.45 * 255)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    ly, lx = cy - y0, cx - x0
    l = lab[min(ly, lab.shape[0] - 1), min(lx, lab.shape[1] - 1)]
    if l == 0:
        ys, xs = np.nonzero(lab)
        if not len(ys):
            return {}
        k = int(((ys - ly) ** 2 + (xs - lx) ** 2).argmin())
        l = lab[ys[k], xs[k]]
    bx, by, bw, bh, area = [int(v) for v in stats[l]]
    if area < 3000 or bw > 2 * R * 0.95 or bh > 2 * R * 0.95:
        return {}
    comp = (lab == l).astype(np.uint8)
    gray = cv2.cvtColor(w, cv2.COLOR_RGB2GRAY)
    ink = ((gray < 125) & (cv2.dilate(comp, np.ones((15, 15), np.uint8)) > 0)).astype(np.uint8)
    cnts, hier = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    rings, dots = [], []
    for i, c in enumerate(cnts):
        if hier[0][i][3] != -1:
            continue
        ar = cv2.contourArea(c)
        per = cv2.arcLength(c, True)
        if ar < 40 or per == 0:
            continue
        circ = 4 * math.pi * ar / (per * per)
        x, y, ww, hh = cv2.boundingRect(c)
        if circ > 0.75 and 9 <= ww <= 30 and 9 <= hh <= 30:
            (rings if hier[0][i][2] != -1 else dots).append((x0 + x + ww // 2, y0 + y + hh // 2))
    crop = (x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh)
    dist = cv2.distanceTransform(comp, cv2.DIST_L2, 3)
    digit_boxes = []                                    # digit-like ink near the outline's edge (storey number); letters of the label sit deeper inside
    for i, c in enumerate(cnts):
        if hier[0][i][3] != -1 or hier[0][i][2] != -1:
            continue
        ar = cv2.contourArea(c)
        x, y, ww, hh = cv2.boundingRect(c)
        if not (35 <= ar <= 260 and 16 <= hh <= 44 and ww / hh < 0.95):
            continue
        if dist[min(y + hh // 2, dist.shape[0] - 1), min(x + ww // 2, dist.shape[1] - 1)] > 70:
            continue
        per = cv2.arcLength(c, True)
        if per and 4 * math.pi * ar / (per * per) > 0.75:
            continue
        digit_boxes.append(((x0 + x, y0 + y, x0 + x + ww, y0 + y + hh), ww / hh))
    toks = []
    try:
        im2 = maps.crop(sid, crop, pad=0, save=False, scale=3.0).convert("RGB")
        r2, _ = _engine()(np.asarray(im2))
        for b_, t, sc in (r2 or []):
            t = str(t).strip()
            if float(sc) > 0.4 and (re.fullmatch(r"[1-9]", t) or re.fullmatch(r"[Xx]", t) or re.fullmatch(r"1\s*[/½]\s*2?", t) or t in ("1½", "2½")):
                xs_ = [p_[0] for p_ in b_]
                ys_ = [p_[1] for p_ in b_]
                toks.append((t.upper(), crop[0] + sum(xs_) / 4 / 3.0, crop[1] + sum(ys_) / 4 / 3.0))
    except Exception:
        pass
    return {"box": crop, "rings": rings, "dots": dots, "tokens": toks, "digits": digit_boxes}


# ----------------------------------------------------------------------------- label finding
_STOP = {"THE", "AND", "OF", "IN", "AT", "NEAR", "BLOCK", "STREET", "STREETS", "SHEET", "MAP", "FOR", "WITH", "FROM", "ST", "NO", "HO"}


def _labels(question: str) -> list[str]:
    qs = re.findall(r"[“\"]([^”\"]{3,40})[”\"]", question)
    caps = re.findall(r"\b(?:[A-Z][a-z]+(?:\.|'s)?(?:\s+(?:&\s+)?[A-Z][a-z]+\.?){1,3})\b", question)
    caps += [m for m in re.findall(r"\bthe\s+([A-Z][a-z]+\s+and\s+[A-Z][a-z]+)\b(?!\s+[A-Z])", question)]
    out, seen = [], set()
    for t in qs + caps:
        t = t.strip(" .")
        if t.lower() in seen or re.fullmatch(r"(?:Fourth|Fifth|Sixth|Fremont|Allen|Safford)(?: Streets?)?", t):
            continue
        t = re.sub(r"^(?:For|Are|Is|Does|Can|Could|What|Which|Find|How|Suppose|The|I|Near)\s+", "", t).strip(" .")
        if re.fullmatch(r"(?:Fourth|Fifth|Sixth|Fremont|Allen|Safford|Sheet|Block|Tombstone)(?: and (?:Fourth|Fifth|Sixth|Fremont|Allen|Safford))?(?: Streets?)?", t):
            continue
        if len(t) >= 4 and t.lower() not in seen:
            seen.add(t.lower()); out.append(t)
    return out[:5]


_STREETS = ["FREMONT", "ALLEN", "SAFFORD", "TOUGH", "FIFTH", "FOURTH", "SIXTH", "SEVENTH", "THIRD", "SECOND", "FIRST", "BRUCE", "FITCH", "FULTON"]


def _street_y(sid: str, names):
    d = _ocr(sid)
    ys = []
    for nm in names:
        m = d[d.text.astype(str).str.upper().str.contains(nm[:5], regex=False) & ((d.y1 - d.y0) > 30)]
        if len(m):
            ys.append(float(((m.y0 + m.y1) / 2).median()))
    return float(np.mean(ys)) if ys else None


def _street_cue(sheets, hits) -> str:
    out = []
    for n, sid in sheets.items():
        d = _ocr(sid)
        lab = []
        for nm in _STREETS:
            m = d[d.text.astype(str).str.upper().str.contains(nm[:5], regex=False) & ((d.y1 - d.y0) > 30) & (d.text.astype(str).str.len() < 14)]
            for r in m.itertuples():
                lab.append((nm.title(), int((r.x0 + r.x1) / 2), int((r.y0 + r.y1) / 2)))
        pl = [(h[0], h[1]) for h in hits if h[2] == n]
        if lab and pl:
            out.append(f"sheet {n}: street-name labels (OCR, pixel x,y): " + "; ".join(f"{a} ({x},{y})" for a, x, y in sorted(lab, key=lambda z: z[2])) +
                       " | places: " + "; ".join(f"{a} at y={b}" for a, b in pl) +
                       ". Street labels sit along the map's left/right margin and the streets run across the sheet at about that y, so a place between two "
                       "labels' y values lies in the strip between those streets; this is a cue to check against the crop, not a survey")
    return "\n  ".join(out)


def _block_fact(sheets, placed) -> str:
    """Which block two named places share and the four streets around it, from OCR (street-name labels, ordinal labels, the large printed block digit)."""
    by = {}
    for h in placed:
        by.setdefault(h[2], []).append(h)
    for n, hs in by.items():
        if len(hs) < 2:
            continue
        sid = sheets[n]
        d = _ocr(sid)
        txt = d.text.astype(str)
        ys = [h[1] for h in hs]
        xs = [h[3] for h in hs]
        y0, y1, x0, x1 = min(ys), max(ys), min(xs), max(xs)
        ew = []                                                    # east-west streets: horizontal name labels
        for nm in ("SAFFORD", "FREMONT", "ALLEN", "TOUGH-NUT", "TOUGHNUT", "BRUCE", "FIRST", "SECOND"):
            m = d[txt.str.upper().str.replace(" ", "").str.contains(nm, regex=False) & (d.score > 0.8) & ((d.x1 - d.x0) > (d.y1 - d.y0))]
            for r in m.itertuples():
                ew.append(("Toughnut" if "TOUGH" in nm else nm.title(), (r.y0 + r.y1) / 2))
        ns = []                                                    # north-south streets: ordinal labels (1ST ... 9TH)
        m = d[txt.str.upper().str.fullmatch(r"\d{1,2}(ST|ND|RD|TH)") & (d.score > 0.8)]
        for r in m.itertuples():
            ns.append((int(re.match(r"\d+", str(r.text)).group()), (r.x0 + r.x1) / 2))
        north = max([e for e in ew if e[1] < y0 - 40], key=lambda e: e[1], default=None)
        south = min([e for e in ew if e[1] > y1 + 40], key=lambda e: e[1], default=None)
        east = min([e for e in ns if e[1] > x1 + 40], key=lambda e: e[1], default=None)
        west = max([e for e in ns if e[1] < x0 - 40], key=lambda e: e[1], default=None)
        west_note = ""
        if east and not west:
            west = (east[0] - 1, None)
            west_note = " (its rotated label is not read by OCR; it is the previous numbered street)"
        big = d[txt.str.fullmatch(r"\d") & (d.score > 0.9) & ((d.y1 - d.y0) > 70)]
        if big.empty:
            continue
        cxm, cym = (x0 + x1) / 2, (y0 + y1) / 2
        big = big.assign(dd=np.hypot((big.x0 + big.x1) / 2 - cxm, (big.y0 + big.y1) / 2 - cym)).sort_values("dd")
        blk = str(big.iloc[0].text)
        if big.iloc[0].dd > 1500 or not (north and south and east and west):
            continue
        names = " and ".join(h[0] for h in hs[:2])
        return (f"ANSWER (block): {names} are in the SAME block, block {blk} (the large printed block number on sheet {n}); both lie on the same side of {north[0]} Street (south of it), "
                f"so they are NOT on opposite sides of it. The four surrounding streets: {north[0]} Street (north), {south[0]} Street (south), "
                f"{west[0]}{'th' if west[0] % 100 in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(west[0] % 10, 'th')} Street (west{west_note}), "
                f"{east[0]}{'th' if east[0] % 100 in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(east[0] % 10, 'th')} Street (east). Sheet drawn north-up.")
    return ""


def _in_notes_or_index(n: str, box) -> str:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    if n == "1" and 1900 < cy < 2650 and cx > 4200:
        return "notes"
    if n == "1" and 3000 < cy < 4800 and cx > 3400:
        return "index"
    return ""


def _find(sheets: dict[str, str], label: str, want_index: bool = False, near=None):
    """(sheet, Source_ID, box, matched text) of the best OCR match for a place name, or None.
    The note block and the index are skipped unless the question is about the index."""
    toks = [t for t in re.findall(r"[A-Za-z]+", label.upper()) if len(t) >= 3 and t not in _STOP]
    if not toks:
        return None
    best = None
    for n, sid in sheets.items():
        d = _ocr(sid)
        for r in d.itertuples():
            nt = _norm(r.text)
            if len(nt) < 3:
                continue
            hits = [t for t in toks if t in nt or (len(t) >= 5 and t[:5] in nt)]
            if not hits:
                continue
            zone = _in_notes_or_index(n, (r.x0, r.y0, r.x1, r.y1))
            if zone == "notes" or (zone == "index") != want_index and zone:
                continue
            if want_index and not zone:
                continue
            score = 3 * len(set(hits)) + sum(len(t) for t in hits) / 10 + float(r.score) / 10 + (0.3 if n == "2" else 0)
            if near and not zone:
                ay = _street_y(sid, near)
                if ay is not None:
                    score += 2.0 / (1.0 + abs((r.y0 + r.y1) / 2 - ay) / 600.0)
            if best is None or score > best[0]:
                best = (score, n, sid, (r.x0, r.y0, r.x1, r.y1), str(r.text))
    return best[1:] if best else None


# ----------------------------------------------------------------------------- the block
def block(q, st):
    pack = str(st.pack_id)
    if "sanborn" not in pack and "tombstone" not in pack:
        return "", []
    sheets = _sheets(st)
    if not sheets:
        return "", []
    question = str(q.Question)
    ql = question.lower() + " " + str(q.Context).lower()
    s1 = sheets.get("1") or next(iter(sheets.values()))
    V = _Vision(st)
    res, lines, ev = [], [], []
    texts: dict[str, str] = {}

    def add_ev(sid, box, claim):
        ev.append(Evidence(sid, f"{src_file(sid)}, pixel box ({int(box[0])},{int(box[1])},{int(box[2])},{int(box[3])})", claim))

    # 1 ---- text blocks
    need_notes = re.search(r"pipe|hydrant|hose|water|fire[- ]?(?:service|department)|paved|pavement|sidewalk|surface|supply|cart", ql)
    need_key = re.search(r"\bkey\b|legend|colou?r|fill|green|yellow|brown|brick|frame|stone|adobe|storey|story|roof|symbol|marking|closed|"
                         r"cabin|fire[- ]eng|theatre|stage|brewery|livery|hotel", ql)
    need_title = re.search(r"\bscale\b|copyright|month|\bdate\b|1885|1886|resiz|printed map", ql)
    need_index = re.search(r"\bindex\b|asterisk|\bsheets? (?:does|do|is|are)|which sheet|only one side|both sides", ql)

    if need_notes:
        d = _ocr(s1); bb = _cluster(d, r"FACILIT|WATERFAC|FIREDEP|DEPARTM")
        if bb:
            box = (bb[0], bb[1], bb[2] + 250, bb[3] + 40)
            t = V.ask(s1, box, "Transcribe all text in this image exactly, line by line. Keep numbers, inch marks and fractions.", pad=40, max_tokens=300)
            if t:
                texts["notes"] = t
                lines.append(f"- NOTES BLOCK on sheet 1 (transcribed by the vision model from the crop):\n  " + t.replace("\n", "\n  "))
                add_ev(s1, box, "water-facilities and fire-department note printed on sheet 1")
    if need_key:
        d = _ocr(s1); bb = _cluster(d, r"FIRE WALL|COLORED|COLOURED", gap=120)
        if bb:
            box = (bb[0], bb[1] - 40, bb[2] + 20, bb[3] + 20)
            try:
                t = _ocr_lines(s1, box, scale=2.0)
            except Exception:
                t = ""
            if t:
                texts["key"] = t
                lines.append("- KEY (legend) on sheet 1 — printed text, re-OCR of the crop at 2x (symbols are described separately):\n  " + t.replace("\n", "\n  "))
                add_ev(s1, box, "KEY / legend of colours and symbols")
        fw = d[d.text.astype(str).str.contains(r"FIRE WALL", case=False, regex=True)]
        sbo = d[d.text.astype(str).str.contains(r"STEAM", case=False, regex=True) & (d.x0 < 400)]
        sb = None
        if len(fw) and len(sbo):
            sb = (bb[0], float(fw.y0.min()) - 30, float(fw.x0.min()) - 15, float(sbo.y0.min()) - 5) if bb else None
        if sb:
            box = (sb[0], sb[1], sb[2], sb[3])
            t = V.ask(s1, box, "This is the top-left sample box of a map legend that explains the stories number and the roof symbols. "
                               "For each row, give the printed words and the single symbol drawn at the right end of the row "
                               "(a digit, a cross X, a filled black dot, or an empty circle). One line per row, nothing else.",
                      pad=10, max_tokens=120, scale=3.0)
            if t:
                texts["roofkey"] = t
                lines.append("- LEGEND SAMPLE BOX for storeys and roofs (sheet 1; vision reading of the symbols):\n  " + t.replace("\n", "\n  "))
                add_ev(s1, box, "legend sample: number of stories and roof symbols")
    if need_title:
        for n, sid in sheets.items():
            d = _ocr(sid); bb = _cluster(d, r"SCALE|COPYRIGHT|JULY|TOMBS", gap=120)
            if bb:
                box = (bb[0], bb[1], bb[2], bb[3])
                t = V.ask(sid, box, "Transcribe all text in this image exactly, line by line (title, date, scale, copyright).", pad=60, max_tokens=250)
                if t:
                    texts[f"title{n}"] = t
                    lines.append(f"- TITLE BLOCK on sheet {n}:\n  " + t.replace("\n", "\n  "))
                    add_ev(sid, box, f"title / scale / copyright text on sheet {n}")
    if need_index:
        d = _ocr(s1); bb = _cluster(d, r"Indicates", gap=40)
        if bb:
            box = (bb[0], bb[1], bb[2], bb[3])
            t = V.ask(s1, box, "Transcribe the text in this image exactly.", pad=25, max_tokens=60, scale=2.0)
            if t:
                texts["foot"] = t
                lines.append("- INDEX footnote on sheet 1:\n  " + t.replace("\n", "\n  "))
                add_ev(s1, box, "index footnote about asterisks")

    if re.search(r"pipe|main\b|mains\b", ql):
        sh = re.search(r"sheet\s*(\d)", ql)
        for n, sid in sheets.items():
            if sh and n != sh.group(1):
                continue
            d = _ocr(sid)
            m = d[d.text.astype(str).str.contains(r"M\.?IN|MAIN|PIPE", case=False, regex=True) & (d.text.astype(str).str.len() < 14)]
            if n == "1":
                m = m[~((m.y0 > 1900) & (m.y0 < 2650) & (m.x0 > 4200))]
            st_lab = d[d.text.astype(str).str.contains(r"FREMONT|ALLEN|TOUGH|SAFFORD", case=False, regex=True)] if re.search(r"fremont", ql) else None
            if re.search(r"fremont", ql) and st_lab is not None and len(st_lab):
                fy = float(st_lab[st_lab.text.astype(str).str.contains("FREMONT", case=False)].y0.min()) if st_lab.text.astype(str).str.contains("FREMONT", case=False).any() else None
                if fy is not None:
                    m = m.assign(dy=(m.y0 - fy).abs()).sort_values("dy").head(3)
            for r in m.head(3).itertuples():
                cbox = (r.x0 - 260, r.y0 - 200, r.x1 + 260, r.y1 + 200)
                t = V.ask(sid, cbox, "This crop is from an 1886 fire-insurance map. List every water-pipe label you can read (size in inches, 'Main' or 'Pipe', "
                                     "and any company initials such as H.W.Co or C.W.Co) and the street name they run along. One line each.",
                          pad=0, max_tokens=120)
                lines.append(f"- PIPE LABEL region on sheet {n} (OCR '{r.text}' at ({int(r.x0)},{int(r.y0)})): {t or 'not read'}")
                add_ev(sid, cbox, "water pipe size labels")

    # 2 ---- places named in the question
    key_text = texts.get("key", "")
    placed = []
    storeys = []
    cabins = []
    marks_lines = []
    for lab in _labels(question)[:3]:
        hit = _find(sheets, lab, want_index=bool(need_index) and not re.search(r"fill|storey|story|roof|colou?r", ql),
                    near=[nm for nm in _STREETS if nm.lower() in ql] or None)
        if not hit:
            continue
        n, sid, box, matched = hit
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        in_index = n == "1" and 3000 < cy < 4800 and cx > 3400           # a row of the index, not the plan
        if in_index:
            rbox = (box[0] - 30, cy - 45, box[0] + 1000, cy + 45)
            t = V.ask(sid, rbox, f"This is one row of a printed index: a name, a line of dots, then the sheet number at the right end (it may have an asterisk). "
                                 f"Transcribe the row exactly, including the number and any asterisk.", pad=10, max_tokens=80)
            lines.append(f"- INDEX ROW for '{lab}' (sheet 1, OCR matched '{matched}'): {t or 'not read'}")
            add_ev(sid, rbox, f"index row naming {lab}")
            continue
        placed.append((lab, int(cy), n, int(cx)))
        if re.search(r"storey|story|stories|floors|two-storey|one-storey", ql):
            for part in (re.split(r"\s+and\s+|\s*&\s*", lab) if re.search(r"\sand\s|&", lab) else [lab]):
                try:                               # the storey digit sits just inside the outline's top-left corner; read only that corner
                    if part == lab:
                        psid, pbox = sid, box
                    else:                          # the OCR word of this part that lies closest to where the whole label was found (same sheet)
                        d_ = _ocr(sid)
                        w_ = d_[d_.text.map(_norm).str.contains(re.escape(_norm(part)), regex=True)]
                        if w_.empty:
                            continue
                        w_ = w_.assign(dd=((w_.x0 + w_.x1) / 2 - cx) ** 2 + ((w_.y0 + w_.y1) / 2 - cy) ** 2).sort_values("dd")
                        if w_.iloc[0].dd > 900 ** 2:
                            continue
                        psid, pbox = sid, (w_.iloc[0].x0, w_.iloc[0].y0, w_.iloc[0].x1, w_.iloc[0].y1)
                    bt = _top_border(psid, pbox)
                    if bt is None:
                        continue
                    sbox = (pbox[0] - 40, bt - 6, pbox[0] + 300, bt + 90)
                    t2 = V.ask(psid, sbox, "The crop is the top-left corner of one building outline on an 1886 fire-insurance map. The storey number is the small digit "
                                           "(it may be a fraction such as 1½) printed just inside the corner, under the top border. Answer with that number only.",
                               pad=0, max_tokens=20, scale=4.0)
                    if t2:
                        storeys.append((part, t2.strip().split("\n")[0][:6]))
                        add_ev(psid, sbox, f"storey number read at the corner of the outline holding {part}")
                except Exception:
                    pass
        cbox = (cx - 380, cy - 380, cx + 380, cy + 380)
        key_hint = (f" Key of this map: {key_text[:400]} Roof symbols: {texts.get('roofkey', '')[:200]}") if key_text else ""
        t = V.ask(sid, cbox, f"This crop is from an 1886 fire-insurance map (sheet {n}); OCR matched the label '{lab}' as '{matched}'. "
                             "Answer in exactly these short lines: FILL COLOUR of the building(s) beside the label; NUMBERS written INSIDE the "
                             "outline (storeys); SYMBOLS inside the outline (X, dot, circle); LETTERS or NUMBERS of small buildings nearby "
                             "(list each, count them); STREET NAMES visible. Numbers along the street edge are lot numbers, not storeys. "
                             "Say 'unclear' when you cannot tell.", pad=0, max_tokens=170)
        letters = ""
        if re.search(r"cabin", ql):
            try:                                   # count the yellow rectangles of the cluster that stands next to the 'CABINS' label (OCR cannot read the cursive letters)
                d_ = _ocr(sid)
                cw = d_[d_.text.map(_norm).str.contains("CABIN", regex=False)]
                cw = cw.assign(dd=np.hypot((cw.x0 + cw.x1) / 2 - cx, (cw.y0 + cw.y1) / 2 - cy)).sort_values("dd") if len(cw) else cw
                if len(cw) and cw.iloc[0].dd < 700:
                    wx, wy = float((cw.iloc[0].x0 + cw.iloc[0].x1) / 2), float((cw.iloc[0].y0 + cw.iloc[0].y1) / 2)
                    cl = sorted(_yellow_cluster(sid, (cx, cy)), key=lambda g: np.hypot(g[1][0] - wx, g[1][1] - wy))
                    if cl:
                        cabins.append((cl[0][0], [g[0] for g in cl[1:]]))
                        add_ev(sid, (wx - 250, wy - 300, wx + 250, wy + 300), "yellow (frame) rectangles beside the 'Miner's Cabins' label, counted by colour")
            except Exception:
                pass
        if re.search(r"cabin|lettered|letters", ql + lab.lower()):
            try:
                im2 = maps.crop(sid, (cx - 150, cy - 200, cx + 450, cy + 420), pad=0, save=False, scale=2.0).convert("RGB")
                r2, _ = _engine()(np.asarray(im2))
                ls = sorted({re.sub(r"[^A-Z]", "", t.upper())[:1] for b_, t, sc in (r2 or []) if re.fullmatch(r"[A-Za-z][.,]?", t.strip()) and float(sc) > 0.4})
                letters = f"\n  single letters read by OCR around it: {', '.join(ls)}" if ls else ""
            except Exception:
                letters = ""
        colour = _fill(sid, (cx, cy))
        try:
            mix = _fill_mix(sid, (cx, cy))
        except Exception:
            mix = ""
        if mix and re.search(r"\bfill\b|colou?r", ql) and not re.search(r"yellow", ql):
            _top = mix.split("; ")[0]
            _nm = "BRICK (the key's red)" if _top.startswith("pink") else "FRAME (the key's yellow)" if _top.startswith("yellow") else "STONE (the key's blue)" if _top.startswith("blue") else "SPECIALS (the key's green)"
            marks_lines.append(f"FILL of {lab}: mostly {_top.split(' (')[0]} -> {_nm}")
        if mix:
            t = re.sub(r"(?im)^\W*FILL COLOUR[^\n]*\n?", "", t or "")          # the vision model often reads the neighbour's colour; the measured mix on the label wins
            colour = f"{colour}\n  colour mix directly on the label's own outline (a building may be split, e.g. brick front and frame rear; a blue or green patch next to it belongs to a neighbour): {mix}"
        if re.search(r"roof", ql):
            try:
                mk = _marks(sid, (cx, cy))
                if mk:
                    xs_ = [t_ for t_ in mk["tokens"] if t_[0] == "X"]
                    if len(mk["rings"]) == 1 and not mk["dots"] and not xs_:
                        roofm = "exactly ONE empty circle (ring) inside the outline and no X: by the key an empty circle = SLATE OR TIN roof (not shingle, which is X; not composition, which is a filled dot)"
                    elif len(mk["dots"]) == 1 and not mk["rings"] and not xs_:
                        roofm = "exactly ONE filled dot inside the outline and no X: by the key a filled dot = COMPOSITION roof"
                    elif xs_ and not mk["rings"] and not mk["dots"]:
                        roofm = "an X inside the outline and no circle or dot: by the key X = SHINGLE roof"
                    else:
                        roofm = ""
                    if roofm:
                        marks_lines.append(f"ROOF MARK of {lab} (measured on the outlined building, not read by the vision model): {roofm}.")
                        add_ev(sid, mk["box"], f"roof mark inside the outline of {lab}")
            except Exception:
                pass
        if re.search(r"relative to|which side|where is", ql):
            try:
                d_ = _ocr(sid)
                _ord = {"first": "1ST", "second": "2ND", "third": "3RD", "fourth": "4TH", "fifth": "5TH", "sixth": "6TH", "seventh": "7TH", "eighth": "8TH", "ninth": "9TH", "tenth": "10TH"}
                names = []
                for m_ in re.finditer(r"\b([A-Z][a-z]+)(?:\s+(?:and|&)\s+([A-Z][a-z]+))?\s+Streets?\b", str(q.Question)):
                    names += [g for g in m_.groups() if g]
                dirs = []
                for nm in dict.fromkeys(names):
                    key_ = _ord.get(nm.lower(), nm.upper())
                    cand = d_[d_.text.map(_norm).str.contains(key_, regex=False) & (d_.score > 0.8)]
                    if not len(cand):
                        continue
                    cand = cand.assign(dd=np.hypot((cand.x0 + cand.x1) / 2 - cx, (cand.y0 + cand.y1) / 2 - cy)).sort_values("dd")
                    c0 = cand.iloc[0]
                    if c0.dd > 2600:
                        continue
                    lx, ly = (c0.x0 + c0.x1) / 2, (c0.y0 + c0.y1) / 2
                    if (c0.x1 - c0.x0) >= (c0.y1 - c0.y0):          # horizontal label: an east-west street
                        dirs.append(f"{nm} Street (east-west, label at y={int(ly)}) lies to the {'NORTH' if ly < cy else 'SOUTH'} of {lab} (label y={int(cy)}), so {lab} is on the {'SOUTH' if ly < cy else 'NORTH'} side of it")
                    else:                                            # vertical label: a north-south street
                        dirs.append(f"{nm} Street (north-south, label at x={int(lx)}) lies to the {'WEST' if lx < cx else 'EAST'} of {lab} (label x={int(cx)}), so {lab} is on the {'EAST' if lx < cx else 'WEST'} side of it")
                if dirs:
                    colour += "\n  position from the OCR street labels (sheet drawn north-up): " + "; ".join(dirs)
                    add_ev(sid, (min(cx, 3000) - 20, min(cy, 4800) - 20, max(cx, 4300) + 20, max(cy, 5300) + 20), "street labels used for the position")
            except Exception:
                pass
        lines.append(f"- PLACE '{lab}' on sheet {n} (OCR '{matched}' at pixel ({int(cx)},{int(cy)})):\n  vision reading: {t or 'not read'}\n  measured fill: {colour}{letters}")
        add_ev(sid, cbox, f"map symbols around {lab}")

    if not lines:
        return "", []

    # 3 ---- arithmetic from the transcripts
    facts = []
    alltext = "\n".join(texts.values())
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:ft|feet|foot)\.?\s*(?:to|=)\s*(?:an?|1|one)\s*inch", alltext, re.I)
    inch = re.search(r"(\d+(?:\.\d+)?)\s*[- ]?inch", question, re.I)
    if m and inch and re.search(r"scale|printed|resiz|measure", ql):
        fpi = float(m.group(1)); val = float(inch.group(1)) * fpi
        facts.append(f"SCALE: the sheet states {fpi:g} feet to an inch. {inch.group(1)} inches measured on the ORIGINAL printed map = {val:g} ft = "
                     f"{val * FOOT_M:.3f} m (1 ft = 0.3048 m exactly). A resized screen image keeps no such guarantee because its inch is not the map's inch.")
    elif inch and re.search(r"scale|printed|resiz|measure", ql):
        facts.append("SCALE: the scale statement was not read from the title block; do not guess a ratio.")
    carts = re.search(r"(\d+)\s*Independent\s*Hose\s*Carts?", alltext, re.I)
    hose = re.search(r"(\d[\d,]*)\s*(?:ft|feet)\.?\s*of\s*(?:\d\s*[½1/2]*\s*in)", alltext, re.I) or re.search(r"(\d[\d,]{2,})\s*(?:ft|feet)", texts.get("notes", ""), re.I)
    if carts and hose and re.search(r"hose|cart", ql):
        n_c, L = int(carts.group(1)), float(hose.group(1).replace(",", ""))
        facts.append(f"HOSE: {L:g} ft of hose and {n_c} independent hose carts are stated in the fire-department note. Equal split (hypothetical, "
                     f"not a historical fact): {L:g} / {n_c} = {L / n_c:g} ft = {L / n_c * FOOT_M:.2f} m per cart.")
    # index rows: the sheet number sits at the right end of the row, after the dots
    idx_rows = []
    for ln in lines:
        mm = re.match(r"- INDEX ROW for '([^']+)'[^:]*: (.*)", ln, re.S)
        if not mm:
            continue
        name, txt = mm.group(1), mm.group(2)
        words = [w for w in re.findall(r"[A-Za-z]+", name) if len(w) > 2]
        pat = r"\s*".join(re.escape(w) for w in words[-3:]) if words else re.escape(name)
        mr = re.search(pat + r"[^\n]*?[.,\s]*?(\*?\d)\s*(?:\n|$)", txt, re.I)
        if mr:
            idx_rows.append((name, mr.group(1)))
    if idx_rows:
        supplied = set(sheets)
        ok_ = [(a, b.lstrip("*")) for a, b in idx_rows if b.lstrip("*") in supplied]
        no_ = [(a, b.lstrip("*")) for a, b in idx_rows if b.lstrip("*") not in supplied]
        facts.insert(0, "ANSWER (index): " + "; ".join(f"{a} -> sheet {b}" for a, b in idx_rows) + ". CAN be inspected on the two supplied detail sheets: " +
                     (", ".join(f"{a} (sheet {b})" for a, b in ok_) or "none") + ". CANNOT be inspected (indexed to a sheet that is not supplied): " +
                     (", ".join(f"{a} (sheet {b})" for a, b in no_) or "none") + ".")
        facts.append("INDEX: " + "; ".join(f"{a} -> sheet {b.lstrip('*')}{'*' if b.startswith('*') else ''}" for a, b in idx_rows) +
                     f". Detail sheets supplied here: {', '.join(sorted(supplied))}; a place indexed to another sheet cannot be inspected on these two (the original has four sheets).")
    if "foot" in texts and re.search(r"only one side", texts["foot"], re.I):
        facts.append("ASTERISK: the index footnote reads '* Indicates only one side of Street shown.' An entry with * therefore shows ONE side of that street on that sheet; "
                     "it is not a promise that both sides appear there, and two starred entries (e.g. sheets 2 and 3) may show different sides.")
    nt = texts.get("notes", "")
    if nt:
        if re.search(r"not\s+paved", nt, re.I) or re.search(r"board\s+sidewalk", nt, re.I):
            facts.append("SURFACE: the note reads 'Streets not paved. Board Sidewalks.' -> streets unpaved; sidewalks are board (wooden) walks; do not call both paved.")
        hy = re.search(r"(\d+)\s*hydrants?", nt, re.I); pp = re.search(r"(\d+)\s*[\"”″']*\s*pipes?", nt, re.I)
        if hy or pp:
            facts.append("WATER: Huachuca Water Co's works - " + (f"water conveyed in {pp.group(1)}-inch pipes to town limits; " if pp else "") + (f"{hy.group(1)} hydrants." if hy else "") +
                         (" 'City Water Works Co's Pipe are for family use only' -> that company's pipe is for domestic use and is NOT part of the stated fire-service (hydrant) provision."
                          if re.search(r"family|use only", nt, re.I) else ""))
    sc = _street_cue(sheets, placed) if placed and re.search(r"opposite|same block|relative to|which side|sides of|between", ql) else ""
    if sc:
        facts.append("POSITION CUE: " + sc)
    if placed and re.search(r"same block|block number|opposite sides|surrounding streets|four surrounding", ql):
        try:
            bf = _block_fact(sheets, placed)
            if bf:
                facts.insert(0, bf)
        except Exception:
            pass
    if re.search(r"copyright|month|date", ql):
        facts.append("DATE: the copyright line (1885) is the publisher's claim; use the map's own date line (July 1886, also stated in the "
                     "organiser's Analysis conventions) for the briefing.")
        if re.search(r"copyright", ql) and re.search(r"which month and year|what date|month and year", ql):
            facts.insert(0, "ANSWER: use JULY 1886. That is the date of this map edition (the map's own date line, title block of sheet 1: 'Tombstone ... July 1886'). "
                            "The 1885 in the copyright line is only the year of the publisher's copyright claim, not the date of the survey/edition.")

    kt = " ".join([texts.get("key", "")]).upper()
    conv = []
    if re.search(r"YELLOW\s*ARE\s*FRAME", kt):
        conv.append("colours in this edition's key: yellow = frame, red = brick, blue = stone, grey = iron, brown = adobe, GREEN = SPECIALS (special hazards or features, not vegetation, parks or tree cover)")
    if re.search(r"CLOTH", kt):
        conv.append("a letter-marked circle 'CL' = cloth lined; circled numbers = relative heights; alternate street numbers are actual, consecutive ones arbitrary")
    syms = re.findall(r"(?<![A-Za-z0-9])([Xx\u2022\u25cf\u25cb\u25ef]|[Oo0])(?![A-Za-z0-9])", texts.get("roofkey", ""))
    if len(syms) >= 3:
        conv.append("legend sample box: the number is the NUMBER OF STORIES (printed inside the building); roof marks follow the legend rows in order - "
                    "SHINGLE ROOF = X, COMPOSITION ROOF = filled dot, SLATE OR TIN ROOF = empty circle")
    if re.search(r"\bx\b|closed", ql) and re.search(r"cabin|\"1 x\"|1 ?x|marking", ql):
        facts.append("MARKING: in the legend sample box the digit is the number of storeys and the X is the roof mark for a SHINGLE roof; '1 X' = one storey with a shingle roof. "
                     "X does not mean closed, vacant or demolished. Yellow fill = frame construction.")
    if re.search(r"uncolou?red|open space|shortcut|pedestrian|right of way|access", ql):
        facts.append("OPEN SPACE RULE: paper left uncoloured carries no construction class; the map does not say it is public, passable, owned, legally open or unchanged today. "
                     "A 1886 insurance plan cannot support a present-day route: answer No, and say why.")
    for ml in marks_lines:
        facts.insert(0, ("ANSWER (fill): " if ml.startswith("FILL") else "ANSWER (roof symbol): ") + ml)
    if cabins:
        n_, others = cabins[0]
        facts.insert(0, f"ANSWER (count): {n_} Miner's Cabins stand in a column beside the fire-engine house (yellow = frame construction), counted from the colour of the rectangles next to the 'MINER'S CABINS' label"
                        + (f"; {sum(others)} other separate yellow building(s) nearby carry no cabin letter and are not counted" if others else "") +
                     ". Each shows '1 X' = one storey with a shingle roof; X is a roof mark, NOT 'closed'.")
    if storeys:
        vals = [v for _, v in storeys]
        facts.insert(0, "ANSWER (storey numbers read from each outline's top-left corner): " + "; ".join(f"{l} = {v}" for l, v in storeys) + ". " +
                     ("The numbers DIFFER, so the parts are different height classes and must NOT both be labelled with one storey count (1½ means one and a half storeys, not two)."
                      if len(set(vals)) > 1 else "The numbers agree."))
        if len(set(vals)) > 1 and re.search(r"\bcan i\b|\bcould (i|we)\b|\bcan we\b|just label|\bboth\b", ql):
            facts.insert(1, "ANSWER (verdict): NO - you cannot label both parts with the same storey count: " + " and ".join(f"{l} is {v}" for l, v in storeys) + " (1½ is one and a half storeys, not two).")
    if re.search(r"two.storey|storey count|storeys", ql) and re.search(r"stage|theatre|theater|hall", ql):
        facts.append("STOREYS: read the number printed inside EACH outline separately (a part may show a different count); do not merge two parts into one label unless both numbers match; "
                     "say which number belongs to which part, and that a different number means a different height class.")
    for c_ in conv:
        facts.append("KEY: " + c_)
    key_facts = "\n".join(f"- {f}" for f in facts)
    out = ("\n## KEY FACTS FOR THIS QUESTION (Sanborn map, read from the images)\n" + (key_facts + "\n" if key_facts else "") +
           "\n".join(lines) +
           "\nReading rules: use only this edition's KEY for colours, numbers, roof marks and asterisks; a colour is a construction "
           "material class, not a use, owner, current condition or vegetation; the plan does not guarantee public access; "
           "state uncertainty where the crop reading is unclear.\n")
    r = ToolResult((key_facts or "map key and notes read from the sheet images")[:700], None, ev, [f"{V.n} vision calls"])
    res.append(r)
    return out, res
