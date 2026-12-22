"""OCR + AI: on top of the unchanged pipeline, the connected AI model reads from the full-card OCR text
what the pipeline could not.

Fields (after stage 6, field extraction). A field of a photographed side that the marked field box
could not read - neither the OCR lines inside the box (ocr_layout) nor the OCR of the box crop
(ocr_roi) - is asked from the model, in ONE text-only request with the full-card OCR text of every used
photo and the field definitions. The pipeline's other readings (next to the label, anywhere on the card)
still run as before; a usable AI answer replaces them, otherwise they stay. An answer is used only when:
  * normalised like the OCR value, it matches the field's regex,
  * its confidence is >= fields_min_confidence,
  * (fields_require_in_text, default on) it appears in the OCR text, ignoring spaces and punctuation -
    the model may pick and clean text, never invent it.

Card type (fields_card_type). When classification (the evidence, and AI classification if it is on)
cannot recognise the card, the model is asked which of the registered programmes the OCR text shows.
An offered programme id with confidence >= fields_min_confidence is used; the card is then processed
as that programme and never accepted automatically (reason AI_CARD_TYPE -> REVIEW).

Errors, timeouts or malformed JSON leave everything as the pipeline decided.
"""
from __future__ import annotations

import json
import re

from ..pipeline.extract import normalise_value
from .request import card_type_options, fields_options

MAX_TEXT = 4000
MAX_PROGRAMMES = 60
BOX_SOURCES = ("ocr_layout", "ocr_roi")          # read through the marked field box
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


def fields_to_ask(fam, fields: dict) -> list[str]:
    """Fields of photographed sides that the marked field box could not read."""
    out = []
    for spec in fam.fields:
        f = fields.get(spec.name)
        if not f or not f.get("captured", True):
            continue
        if not (f.get("valid_format") and f.get("value") is not None and f.get("source") in BOX_SOURCES):
            out.append(spec.name)
    return out


def build_prompt(fam, specs: list, text: str) -> str:
    """The fixed part of the fields request (the user message): the card, the OCR text, the field
    definitions and the answer format. The instructions are the system prompt (ocr_ai_request)."""
    rows = []
    for f in specs:
        rows.append({"name": f.name, "format_regex": f.regex, "required": f.required,
                     **({"format": FORMAT_HINT[f.normalise]} if f.normalise in FORMAT_HINT else {}),
                     **({"printed_label": f.anchor} if f.anchor else {}),
                     **({"script": "arabic"} if f.script == "arabic" else {})})
    return "\n".join([
        f"Card: \"{fam.name}\"" + (f" ({fam.issuer}, {fam.country})" if getattr(fam, "issuer", None) else ""),
        "The OCR text is in reading order, one line per text row, and may contain reading errors:",
        "<<<", text, ">>>",
        "Fields to find:", json.dumps(rows, ensure_ascii=False),
        'Reply ONLY with JSON: {"fields": {"<name>": {"value": "<the value as printed, or null>", '
        '"confidence": <number 0 to 1>}}} with one entry per field above.',
    ])


FIXED_FIELDS = "\n".join([
    'Card: "<programme name>" (<issuer>, <country>)',
    "The OCR text is in reading order, one line per text row, and may contain reading errors:",
    "<<<", "<OCR text of every photo: [front side] … [back side] …>", ">>>",
    "Fields to find:", '[{"name", "format_regex", "required", "format", "printed_label"}, …]',
    'Reply ONLY with JSON: {"fields": {"<name>": {"value": "<the value as printed, or null>", '
    '"confidence": <number 0 to 1>}}} with one entry per field above.',
])


def _answer(d: dict, name: str):
    item = (d.get("fields") if isinstance(d.get("fields"), dict) else d).get(name)
    if isinstance(item, dict):
        return item.get("value"), item.get("confidence")
    return item, None


def _confidence(conf, default: float) -> float:
    try:
        c = float(conf) if conf is not None else default          # no confidence given = the minimum
    except (TypeError, ValueError):
        c = 0.0
    return max(0.0, min(1.0, c))


def apply_answer(fam, fields: dict, asked: list[str], answer: dict, cfg, text: str) -> dict:
    """Check each answer and update `fields` in place. Returns {filled, replaced, confirmed, rejected}:
    filled = the field had no valid value; replaced = a value read next to the label / anywhere on the
    card was replaced; confirmed = the AI read the same value (kept, confidence raised)."""
    by_name = {f.name: f for f in fam.fields}
    haystack = squash(text)
    res = {"filled": [], "replaced": [], "confirmed": [], "rejected": {}}
    for name in asked:
        spec, cur = by_name[name], fields[name]
        value, conf = _answer(answer, name)
        if value is None or (isinstance(value, str) and not value.strip()):
            res["rejected"][name] = "not found"
            continue
        c = _confidence(conf, cfg.fields_min_confidence)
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
        had = cur.get("valid_format") and cur.get("value") is not None
        if had and cur["value"] == cand:
            cur["confidence"] = round(max(float(cur.get("confidence") or 0), c), 3)
            res["confirmed"].append(name)
            continue
        cur.update(value=cand, confidence=round(c, 3), source="ai", valid_format=True, box=None)
        res["replaced" if had else "filled"].append(name)
    return res


def ai_read_fields(client, fam, fields: dict, photos: list[tuple[str | None, dict]], info: dict,
                   asked: list[str] | None = None, trace: dict | None = None, text: str | None = None) -> dict:
    """Fields the field box could not read (or `asked`): ask the model, update `fields` in place, fill `info`."""
    asked = fields_to_ask(fam, fields) if asked is None else asked
    info.update(asked=asked, status="not_needed")
    if not asked:
        return info
    text = ocr_text(photos) if text is None else text[:MAX_TEXT]
    if not text.strip():
        info["status"] = "no_text"
        return info
    by_name = {f.name: f for f in fam.fields}
    opts = fields_options(client.cfg.ocr_ai_request)
    answer, status, ms, err = client.ask_json(build_prompt(fam, [by_name[n] for n in asked], text), opts.max_tokens,
                                              opts, trace)
    info.update(called=status != "circuit_open", status=status, ms=ms, error=err)
    if answer is not None:
        info.update(apply_answer(fam, fields, asked, answer, client.cfg, text))
    return info


# ------------------------------------------------------------------ card type (classification failed)
def card_type_prompt(programmes: list[dict], text: str) -> str:
    """The fixed part of the card type request; the instructions are the system prompt."""
    return "\n".join([
        "The OCR text is in reading order, one line per text row, and may contain reading errors:",
        "<<<", text, ">>>",
        "Choose ONLY from these programmes:", json.dumps(programmes, ensure_ascii=False),
        'Reply ONLY with JSON: {"card_type": "<programme id or null>", "confidence": <number 0 to 1>}.',
    ])


FIXED_CARD_TYPE = "\n".join([
    "The OCR text is in reading order, one line per text row, and may contain reading errors:",
    "<<<", "<OCR text of every photo>", ">>>",
    "Choose ONLY from these programmes:", '[{"id", "name", "issuer", "country", "variants", "keywords"}, …]',
    'Reply ONLY with JSON: {"card_type": "<programme id or null>", "confidence": <number 0 to 1>}.',
    "(An id that is not in the list is never used.)",
])


def programmes_payload(families: dict, ranked: list[dict]) -> list[dict]:
    """Every registered programme, the evidence's best candidates first."""
    order = [c["id"] for c in ranked if c["id"] in families]
    order += sorted(f for f in families if f not in order)
    out = []
    for fid in order[:MAX_PROGRAMMES]:
        f = families[fid]
        out.append({"id": f.id, "name": f.name, "issuer": f.issuer, "country": f.country,
                    "variants": [v.name for v in f.variants],
                    **({"keywords": list(f.keywords)[:8]} if getattr(f, "keywords", None) else {})})
    return out


def ai_card_type(client, families: dict, ranked: list[dict], photos: list[tuple[str | None, dict]],
                 trace: dict | None = None, text: str | None = None) -> dict:
    """Ask the card type from the OCR text. Returns {called, status, family, confidence, ms, error}."""
    info = {"called": False, "status": "no_text", "family": None, "confidence": 0.0, "ms": 0, "error": None}
    text = ocr_text(photos) if text is None else text[:MAX_TEXT]
    if not text.strip() or not families:
        return info
    payload = programmes_payload(families, ranked)
    opts = card_type_options(client.cfg.ocr_ai_request)
    answer, status, ms, err = client.ask_json(card_type_prompt(payload, text), opts.max_tokens, opts, trace)
    info.update(called=status != "circuit_open", status=status, ms=ms, error=err)
    if answer is None:
        return info
    fid = answer.get("card_type", answer.get("family"))
    conf = _confidence(answer.get("confidence"), client.cfg.fields_min_confidence)
    info["confidence"] = round(conf, 3)
    if not isinstance(fid, str) or fid not in {p["id"] for p in payload}:
        info["status"] = "no_match"
    elif conf < client.cfg.fields_min_confidence:
        info["status"] = "low_confidence"
    else:
        info["family"] = fid
    return info
