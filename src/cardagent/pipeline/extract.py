"""Stage 6: field extraction.

The card is ALIGNED to its best-matching reference image with the RANSAC homography, so field boxes
(defined on the reference) land on the right pixels. The field box is the reference image's own box
when one was marked or detected for that reference (layout "reference"), else the card definition's
roi (layout "card"). Then per field, the first result that matches the field's regex wins:
  1) layout   - lines of the full-card OCR (already read in step 3, with positions) mapped into the
                reference frame and assigned to the box they overlap best        source "ocr_layout"
  2) crop     - OCR of the box cut out of the aligned photo                      source "ocr_roi"
  3) label    - the text after / right of / below the field's printed label (anchor, e.g. "EXP")
                                                                                 source "ocr_label"
  4) fulltext - regex search over the whole card text                            source "ocr_fulltext"
  5) self-hosted VLM (if enabled) - output re-validated by the same regex        source "vlm"
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from ..ocr.engines import OcrEngine
from ..registry.models import CardFamily
from ..vision.geometry import CARD_H, CARD_W
from ..vlm.client import VlmClient

FULLTEXT_PATTERNS = {
    "digits": r"\b\d[\d ]{5,22}\d\b",
    "date_mm_yy": r"\b(0[1-9]|1[0-2])\s*/\s*(\d{4}|\d{2})\b",
    "date_dd_mm_yyyy": r"\b(0[1-9]|[12]\d|3[01])[/.-](0[1-9]|1[0-2])[/.-](\d{4})\b",
    "emirates_id": r"\b784-?\d{4}-?\d{7}-?\d\b",
}


def corner_shift(H: np.ndarray) -> float:
    """Largest distance any card corner moves under H, as a fraction of card width. On an already
    rectified card a correct alignment is a small correction; a large shift means the homography was
    fitted to matches clustered in one area (logo, artwork) and extrapolates badly elsewhere."""
    c = np.float32([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]]).reshape(-1, 1, 2)
    return float(np.max(np.linalg.norm(cv2.perspectiveTransform(c, H) - c, axis=2)) / CARD_W)


def align(card: np.ndarray, H: np.ndarray | None) -> tuple[np.ndarray, bool]:
    if H is None:
        return card, False
    return cv2.warpPerspective(card, H, (CARD_W, CARD_H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE), True


def normalise_value(raw: str, kind: str, anchor: str | None) -> str:
    s = (raw or "").upper().strip()
    if anchor:
        s = re.sub(rf"^\W*{re.escape(anchor)}\w*\W*", "", s)
    if kind == "digits":
        return re.sub(r"\D", "", s)
    if kind == "alnum":
        return re.sub(r"[^A-Z0-9]", "", s)
    if kind == "date_mm_yy":
        m = re.search(r"(0[1-9]|1[0-2])\s*/\s*(\d{4}|\d{2})", s)
        return f"{m.group(1)}/{m.group(2)}" if m else s
    if kind == "date_dd_mm_yyyy":
        m = re.search(r"(0[1-9]|[12]\d|3[01])[/.-](0[1-9]|1[0-2])[/.-](\d{4})", s)
        return f"{m.group(1)}/{m.group(2)}/{m.group(3)}" if m else s
    if kind == "emirates_id":
        d = re.sub(r"\D", "", s)
        return f"{d[:3]}-{d[3:7]}-{d[7:14]}-{d[14]}" if len(d) == 15 else s
    if kind == "upper":
        return re.sub(r"\s+", " ", re.sub(r"[^A-Z .'-]", "", s)).strip()
    return s


# ------------------------------------------------------------------ geometry helpers (boxes = fractions)
def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b) -> float:
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def _iou(a, b) -> float:
    i = _inter(a, b)
    u = _area(a) + _area(b) - i
    return i / u if u > 0 else 0.0


def _union(boxes) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _expand(b, mx: float, my: float) -> list[float]:
    return [b[0] - mx, b[1] - my, b[2] + mx, b[3] + my]


def map_lines(lines: list[dict], H: np.ndarray | None) -> list[dict]:
    """OCR lines of the rectified photo -> the reference frame (H maps photo pixels to reference pixels,
    the same transform the alignment applies). Without H the rectified card is used as it is."""
    if H is None or not lines:
        return [dict(ln) for ln in lines]
    out = []
    for ln in lines:
        x0, y0, x1, y1 = ln["box"]
        pts = np.float32([[x0 * CARD_W, y0 * CARD_H], [x1 * CARD_W, y0 * CARD_H],
                          [x1 * CARD_W, y1 * CARD_H], [x0 * CARD_W, y1 * CARD_H]]).reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        box = [float(np.clip(q[:, 0].min() / CARD_W, 0, 1)), float(np.clip(q[:, 1].min() / CARD_H, 0, 1)),
               float(np.clip(q[:, 0].max() / CARD_W, 0, 1)), float(np.clip(q[:, 1].max() / CARD_H, 0, 1))]
        out.append({**ln, "box": box})
    return out


def _reading_order(lines):
    return sorted(lines, key=lambda ln: (round((ln["box"][1] + ln["box"][3]) / 2 / 0.04), ln["box"][0]))


def layout_read(f, box, lines: list[dict], margin=(0.02, 0.03)) -> dict | None:
    """The lines that fall in the field box (centre inside the box + margin, or at least half the line
    inside it). Options: each line alone, and all of them joined in reading order. The valid option
    whose box best matches the field box (IoU) wins - so a two-line name or "label + value" inside one
    box is read whole, and a stray line next to the value loses to the value itself."""
    rx = re.compile(f.regex)
    grown = _expand(box, *margin)
    cands = []
    for ln in lines:
        b = ln["box"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        inside = grown[0] <= cx <= grown[2] and grown[1] <= cy <= grown[3]
        if inside or (_area(b) > 0 and _inter(b, grown) / _area(b) >= 0.5):
            cands.append(ln)
    if not cands:
        return None
    options = [[ln] for ln in cands]
    if len(cands) > 1:
        options.append(_reading_order(cands))
    best = None
    for opt in options:
        val = normalise_value(" ".join(ln["text"] for ln in opt), f.normalise, f.anchor)
        if not (val and rx.fullmatch(val)):
            continue
        ub = _union([ln["box"] for ln in opt])
        conf = float(np.mean([ln["conf"] for ln in opt]))
        key = (round(_iou(ub, box), 3), conf)
        if best is None or key > best[0]:
            best = (key, {"value": val, "confidence": round(conf, 3), "box": [round(v, 4) for v in ub]})
    return best[1] if best else None


def label_read(f, lines: list[dict]) -> dict | None:
    """The field's printed label (anchor, e.g. "EXP"): the text after it on the same line, else the
    nearest line to its right on the same row, else the nearest line just below it."""
    if not f.anchor:
        return None
    rx = re.compile(f.regex)
    lab = re.compile(rf"(?<![A-Z0-9]){re.escape(f.anchor.upper())}")

    def ok(text, ln_conf, box):
        val = normalise_value(text, f.normalise, None)
        if val and rx.fullmatch(val):
            return {"value": val, "confidence": round(ln_conf * 0.9, 3), "box": [round(v, 4) for v in box]}
        return None

    for ln in lines:
        m = lab.search(ln["text"].upper())
        if not m:
            continue
        r = ok(ln["text"].upper()[m.end():].lstrip(" :.-"), ln["conf"], ln["box"])
        if r:
            return r
        b = ln["box"]
        h = max(b[3] - b[1], 0.01)
        right = [o for o in lines if o is not ln and abs((o["box"][1] + o["box"][3]) / 2 - (b[1] + b[3]) / 2) < h * 0.6
                 and o["box"][0] >= b[2] - 0.01]
        below = [o for o in lines if o is not ln and 0 <= o["box"][1] - b[3] <= 3 * h
                 and o["box"][0] < b[2] and o["box"][2] > b[0] - 0.05]
        for o in sorted(right, key=lambda o: o["box"][0]) + sorted(below, key=lambda o: o["box"][1]):
            r = ok(o["text"], o["conf"], o["box"])
            if r:
                return r
    return None


def extract_fields(fam: CardFamily, img: np.ndarray, full_ocr: dict, ocr: OcrEngine,
                   vlm: VlmClient | None, side: str | None = None, H: np.ndarray | None = None,
                   layout: dict | None = None) -> dict:
    """side: read only the fields printed on that side (img is a photo of that side, aligned to a
    reference of that side). None = every field (cards defined with one side).
    H: the homography used to align img (maps the OCR line boxes into the reference frame).
    layout: field boxes marked / detected on that reference image ({name: [x0, y0, x1, y1]})."""
    out = {}
    lines = map_lines(full_ocr.get("lines") or [], H)
    for f in (fam.fields if side is None else fam.fields_on(side)):
        rx = re.compile(f.regex)
        own = (layout or {}).get(f.name)
        box = list(own) if own else list(f.roi)
        base = {"required": f.required, "side": f.side, "captured": True, "layout": "reference" if own else "card"}

        got = layout_read(f, box, lines)
        if got:
            out[f.name] = {**base, **got, "source": "ocr_layout", "valid_format": True}
            continue

        x0, y0, x1, y1 = box
        pad = 0.01
        crop = img[int(max(0, y0 - pad) * CARD_H):int(min(1, y1 + pad) * CARD_H),
                   int(max(0, x0 - pad) * CARD_W):int(min(1, x1 + pad) * CARD_W)]
        raw, conf = ocr.read_line(crop, f.script)
        val = normalise_value(raw, f.normalise, f.anchor)
        r = {**base, "value": val or None, "confidence": round(conf, 3), "source": "ocr_roi",
             "valid_format": bool(val and rx.fullmatch(val)), "box": [round(v, 4) for v in box] if val else None}

        if not r["valid_format"]:
            got = label_read(f, lines)
            if got:
                r.update(got, source="ocr_label", valid_format=True)

        if not r["valid_format"] and f.normalise in FULLTEXT_PATTERNS:
            for m in re.finditer(FULLTEXT_PATTERNS[f.normalise], full_ocr["text"]):
                cand = normalise_value(m.group(0), f.normalise, None)
                if rx.fullmatch(cand):
                    r.update(value=cand, source="ocr_fulltext", confidence=0.7, valid_format=True, box=None)
                    break

        if not r["valid_format"] and f.required and vlm is not None and vlm.available:
            v = vlm.read_field(img, f.name, f.regex)
            cand = normalise_value(v or "", f.normalise, None)
            if v and rx.fullmatch(cand):
                r.update(value=cand, source="vlm", confidence=0.6, valid_format=True, box=None)

        if r["value"] is None:
            r.update(source="none", box=None)
        out[f.name] = r
    return out


def not_captured(f) -> dict:
    """A field printed on a side no usable photo shows."""
    return {"value": None, "confidence": 0.0, "source": "none", "valid_format": False, "required": f.required,
            "side": f.side, "captured": False, "box": None, "layout": None}
