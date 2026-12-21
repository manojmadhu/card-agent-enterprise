"""AI field extraction: a fallback for fields the OCR extraction could not read well enough.

After stage 6 (field extraction), every field of a photographed side that was not read, has the wrong
format, or has a confidence below the threshold is sent - in ONE request - to the connected AI model
together with the full-card OCR text (every used photo, one line per text row) and the field
definitions (name, format, required). The model answers with a value and a confidence per field.

An answer is used only when it passes the same checks as an OCR reading:
  * normalised like the OCR value and matching the field's regex,
  * confidence >= fields_min_confidence,
  * (fields_require_in_text, default on) the value appears in the OCR text, ignoring spaces and
    punctuation - the model may pick and clean text, never invent it.
A field that was not read or has the wrong format is filled; a valid but low-confidence field is
replaced only by a different answer with a higher confidence, or confirmed (confidence raised) by the
same value. Anything else - an error, a timeout, malformed JSON - leaves the fields as the OCR read them.
"""
from __future__ import annotations

import json
import re

from ..pipeline.extract import normalise_value

MAX_TEXT = 4000
FORMAT_HINT = {
    "digits": "digits only",
    "alnum": "letters and digits only",
    "date_mm_yy": "a date as MM/YY or MM/YYYY",
    "date_dd_mm_yyyy": "a date as DD/MM/YYYY",
    "upper": "text in capitals",
    "emirates_id": "an Emirates ID 784-YYYY-NNNNNNN-N",
}


def squash(s: str) -> str:
    """Letters and digits only (Latin and Arabic), upper case: the comparison used for "in the text"."""
    return re.sub(r"[^0-9A-Z\u0600-\u06FF]", "", (s or "").upper())


def ocr_text(photos: list[tuple[str | None, dict]]) -> str:
    """The full-card OCR text of the used photos, one line per text row, labelled by side when there
    are several: [(side, full_ocr), ...]."""
    parts = []
    for side, full in photos:
        lines = [ln["text"].strip() for ln in (full.get("lines") or []) if ln.get("text", "").strip()]
        body = "\n".join(lines) if lines else (full.get("text") or "")
        if len(photos) > 1:
            body = f"[{side or 'card'} side]\n{body}"
        parts.append(body)
    return "\n\n".join(parts)[:MAX_TEXT]


def fields_to_ask(fam, fields: dict, threshold: float) -> list[str]:
    """Fields of photographed sides that were not read, have the wrong format, or are below the threshold."""
    out = []
    for spec in fam.fields:
        f = fields.get(spec.name)
        if not f or not f.get("captured", True):
            continue
        if not f.get("valid_format") or f.get("value") is None or float(f.get("confidence") or 0) < threshold:
            out.append(spec.name)
    return out


def build_prompt(fam, specs: list, text: str) -> str:
    rows = []
    for f in specs:
        rows.append({"name": f.name, "format_regex": f.regex, "required": f.required,
                     **({"format": FORMAT_HINT[f.normalise]} if f.normalise in FORMAT_HINT else {}),
                     **({"printed_label": f.anchor} if f.anchor else {}),
                     **({"script": "arabic"} if f.script == "arabic" else {})})
    return "\n".join([
        f"You read fields from the OCR text of a \"{fam.name}\" card"
        + (f" ({fam.issuer}, {fam.country})" if getattr(fam, "issuer", None) else "") + ".",
        "The OCR text is in reading order, one line per text row, and may contain reading errors:",
        "<<<", text, ">>>",
        "Fields to find:", json.dumps(rows, ensure_ascii=False),
        'Reply ONLY with JSON: {"fields": {"<name>": {"value": "<the value as printed, or null>", '
        '"confidence": <number 0 to 1>}}} with one entry per field above.',
        "Take every value from the text above. Use null when the text does not contain the field. "
        "Never invent, guess or complete a value.",
    ])


def _answer(d: dict, name: str):
    item = (d.get("fields") if isinstance(d.get("fields"), dict) else d).get(name)
    if isinstance(item, dict):
        return item.get("value"), item.get("confidence")
    return item, None


def apply_answer(fam, fields: dict, asked: list[str], answer: dict, cfg, text: str) -> dict:
    """Check each answer and update `fields` in place. Returns {filled, replaced, confirmed, rejected}."""
    by_name = {f.name: f for f in fam.fields}
    haystack = squash(text)
    res = {"filled": [], "replaced": [], "confirmed": [], "rejected": {}}
    for name in asked:
        spec, cur = by_name[name], fields[name]
        value, conf = _answer(answer, name)
        if value is None or (isinstance(value, str) and not value.strip()):
            res["rejected"][name] = "not found"
            continue
        try:
            c = float(conf) if conf is not None else cfg.fields_min_confidence    # no confidence = the minimum
        except (TypeError, ValueError):
            c = 0.0
        c = max(0.0, min(1.0, c))
        cand = normalise_value(str(value), spec.normalise, spec.anchor)
        if not cand or not re.fullmatch(spec.regex, cand):
            res["rejected"][name] = "wrong format"
            continue
        if c < cfg.fields_min_confidence:
            res["rejected"][name] = f"low confidence {c:.2f}"
            continue
        if cfg.fields_require_in_text and squash(cand) not in haystack:
            res["rejected"][name] = "not in the OCR text"
            continue
        if cur.get("valid_format") and cur.get("value") == cand:
            cur["confidence"] = round(max(float(cur.get("confidence") or 0), c), 3)
            res["confirmed"].append(name)
        elif cur.get("valid_format") and cur.get("value") is not None:
            if c <= float(cur.get("confidence") or 0):
                res["rejected"][name] = "not more confident than the OCR reading"
                continue
            cur.update(value=cand, confidence=round(c, 3), source="ai", valid_format=True, box=None)
            res["replaced"].append(name)
        else:
            cur.update(value=cand, confidence=round(c, 3), source="ai", valid_format=True, box=None)
            res["filled"].append(name)
    return res


def ai_read_fields(client, fam, fields: dict, photos: list[tuple[str | None, dict]], threshold: float) -> dict:
    """Run the fallback for one card; updates `fields` in place and returns the ai_fields info."""
    cfg = client.cfg
    asked = fields_to_ask(fam, fields, threshold)
    info = {"model": cfg.model, "threshold": round(threshold, 3), "called": False, "status": "not_needed",
            "asked": asked, "filled": [], "replaced": [], "confirmed": [], "rejected": {}, "ms": 0, "error": None}
    if not asked:
        return info
    text = ocr_text(photos)
    if not text.strip():
        info["status"] = "no_text"
        return info
    by_name = {f.name: f for f in fam.fields}
    answer, status, ms, err = client.ask_json(build_prompt(fam, [by_name[n] for n in asked], text))
    info.update(called=status != "circuit_open", status=status, ms=ms, error=err)
    if answer is not None:
        info.update(apply_answer(fam, fields, asked, answer, cfg, text))
    return info
