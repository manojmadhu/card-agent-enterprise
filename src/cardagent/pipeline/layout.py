"""Field boxes per reference image: validation and automatic detection.

A card definition has one box (roi) per field. Print runs and designs of the same variant often put
the fields somewhere else, so each reference image can carry its own boxes ("layout"). When a photo is
aligned to that reference, extraction uses them (layout "reference"); fields without one fall back to
the card definition's roi (layout "card").

detect_layout suggests boxes from the reference image's own OCR (references are usually specimen cards
with sample values): a line whose value matches the field's regex - or the text next to the field's
printed label - becomes that field's box. Printed design text (programme name, keywords, variant names,
labels) is ignored, strict formats (numbers, dates) are placed before loose ones (names), one line per
field, and among several matches the one nearest to the card definition's box wins.
"""
from __future__ import annotations

import re

from ..registry.models import CardFamily
from .extract import FULLTEXT_PATTERNS, label_read, normalise_value

PAD = (0.01, 0.015)          # margin around a detected line (fractions of card width / height)
MIN_SIZE = 0.01


def validate_layout(fam: CardFamily, side: str, fields: dict) -> dict[str, list[float]]:
    """{field name: [x0, y0, x1, y1]} for fields printed on this side; raises ValueError with the reason."""
    if not isinstance(fields, dict):
        raise ValueError('"fields" must be an object: {"field name": [x0, y0, x1, y1], ...}')
    allowed = {f.name for f in fam.fields_on(side)}
    out = {}
    for name, box in fields.items():
        if name not in allowed:
            other = next((f.side for f in fam.fields if f.name == name), None)
            raise ValueError(f"field {name!r} is printed on the {other} side, not on this {side} reference"
                             if other else f"unknown field {name!r} (fields on the {side} side: {', '.join(sorted(allowed))})")
        if not (isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            raise ValueError(f"{name}: box must be [x0, y0, x1, y1] as fractions of the card")
        x0, y0, x1, y1 = (float(v) for v in box)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1) or x1 - x0 < MIN_SIZE or y1 - y0 < MIN_SIZE:
            raise ValueError(f"{name}: box {list(box)} must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 "
                             f"(at least {MIN_SIZE} wide and high)")
        out[name] = [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
    return out


def effective(fam: CardFamily, side: str, layout: dict | None) -> dict:
    """The box each field of this side uses with this reference, and where it comes from."""
    layout = layout or {}
    return {f.name: {"box": list(layout.get(f.name) or f.roi), "from": "reference" if f.name in layout else "card"}
            for f in fam.fields_on(side)}


def _words(s: str) -> set[str]:
    return {w for w in re.split(r"[^A-Z0-9\u0600-\u06FF]+", (s or "").upper()) if w}


def design_words(fam: CardFamily) -> set[str]:
    """Words printed as part of the design (never field values)."""
    out = _words(fam.name) | _words(getattr(fam, "issuer", "") or "")
    for k in fam.keywords:
        out |= _words(k)
    for v in fam.variants:
        out |= _words(v.name)
        for k in v.keywords:
            out |= _words(k)
    for f in fam.fields:
        if f.anchor:
            out |= _words(f.anchor)
    return out


def _centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _pad(b):
    return [round(max(0.0, b[0] - PAD[0]), 4), round(max(0.0, b[1] - PAD[1]), 4),
            round(min(1.0, b[2] + PAD[0]), 4), round(min(1.0, b[3] + PAD[1]), 4)]


def detect_layout(fam: CardFamily, side: str, ocr_full: dict) -> dict:
    """Suggested box per field of this side: {name: {found, box, text, confidence, method}}.
    method: "pattern" (a line matching the field), "label" (next to its printed label),
    "card" (not found: the card definition's box is kept)."""
    lines = [ln for ln in (ocr_full.get("lines") or []) if ln.get("text")]
    design = design_words(fam)
    free = [i for i, ln in enumerate(lines) if not _words(ln["text"]) <= design]
    fields = sorted(fam.fields_on(side), key=lambda f: 0 if f.normalise in FULLTEXT_PATTERNS or f.normalise == "alnum" else 1)
    out, used = {}, set()
    for f in fields:
        rx = re.compile(f.regex)
        cands = []
        for i in free:
            if i in used:
                continue
            ln = lines[i]
            val = normalise_value(ln["text"], f.normalise, f.anchor)
            if val and rx.fullmatch(val):
                cands.append((i, "pattern", ln["box"], ln["text"], ln["conf"]))
        if not cands and f.anchor:
            got = label_read(f, [lines[i] for i in free if i not in used])
            if got:
                i = next((j for j in free if lines[j]["box"] == got["box"] or
                          [round(v, 4) for v in lines[j]["box"]] == got["box"]), None)
                cands.append((i, "label", got["box"], got["value"], got["confidence"]))
        if cands:
            cx, cy = _centre(f.roi)
            i, method, box, text, conf = min(cands, key=lambda c: (_centre(c[2])[0] - cx) ** 2 + (_centre(c[2])[1] - cy) ** 2)
            if i is not None:
                used.add(i)
            out[f.name] = {"found": True, "box": _pad(box), "text": text, "confidence": round(float(conf), 3),
                           "method": method}
        else:
            out[f.name] = {"found": False, "box": list(f.roi), "text": None, "confidence": 0.0, "method": "card"}
    return {f.name: out[f.name] for f in fam.fields_on(side)}               # definition order
