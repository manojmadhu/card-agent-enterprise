"""The `message` of a REJECT result: one short text for the person who sent the card, consolidated from
the final reasons (pipeline reasons and failed custom rules).

Always built from the reasons ("reasons"). With message_enabled and a working connection, the AI model
writes it instead ("ai"), from the same reasons and their meanings; an error, a timeout or an unusable
answer falls back to the one built from the reasons. Only codes and their meanings are sent, never the
photo, the OCR text or field values.
"""
from __future__ import annotations

MAX_LEN = 400

# reason code (before the first ":") -> what it means for the person who sent the card
TEXT = {
    "LOW_RESOLUTION": "the photo resolution is too low",
    "IMAGE_BLURRY": "the photo is blurry",
    "BAD_EXPOSURE": "the photo is too dark or too bright",
    "GLARE": "there is glare on the card",
    "INVALID_IMAGE": "the file is not a readable image",
    "UNKNOWN_CARD_TYPE": "the card is not one of the supported programmes",
    "AMBIGUOUS_CARD_TYPE": "the card programme could not be identified with certainty",
    "AMBIGUOUS_VARIANT": "the card type within the programme could not be identified",
    "SIDES_MISMATCH": "the two photos show different cards",
    "CARD_EXPIRED": "the card has expired",
    "INVALID_CARD_TYPE": "the card is not the expected card type",
    "INVALID_VARIANT": "the card is not the expected variant",
    "INVALID_FIELD_VALUE": "a value on the card does not match the expected one",
    "INVALID_DATE": "a date on the card is not valid for this request",
    "LOW_CONFIDENCE": "the card details could not be read with enough confidence",
}
INTERNAL = {"AI_ASSISTED", "AI_FIELDS", "AI_CARD_TYPE"}          # decision notes, not something to fix


def _label(field: str) -> str:
    return field.replace("_", " ").strip()


def explain(reasons: list[str], custom_rules: dict | None = None) -> list[str]:
    """The meaning of each reason, in order, without duplicates and without internal notes."""
    rule_msgs = {}
    for r in (custom_rules or {}).get("results") or []:
        if not r.get("passed") and r.get("reason") and r.get("message"):
            rule_msgs.setdefault(r["reason"], r["message"].strip().rstrip("."))
    out: list[str] = []
    for code in reasons:
        head, _, rest = code.partition(":")
        if head in INTERNAL or head == "RETAKE_REQUIRED":
            continue
        if code in rule_msgs:
            t = rule_msgs[code][:1].lower() + rule_msgs[code][1:]
        elif head == "SIDE_REQUIRED":
            t = f"a photo of the {rest or 'other'} side of the card is needed"
        elif head == "FIELD_UNREADABLE":
            t = f"the {_label(rest)} could not be read"
        elif head == "LOW_CONFIDENCE" and rest:
            t = f"the {_label(rest)} could not be read clearly"
        elif head == "RULE_FAILED":
            field = rest.split(":")[-1] if rest else ""
            t = f"the {_label(field)} is not valid" if field else "a card check failed"
        elif head in TEXT:
            t = TEXT[head]
        elif head.startswith("INVALID_"):
            t = f"the {_label(head[8:].lower())} does not match"
        else:
            t = _label(head.lower())
        if t not in out:
            out.append(t)
    return out


def from_reasons(reasons: list[str], custom_rules: dict | None = None) -> str:
    parts = explain(reasons, custom_rules)
    retake = "RETAKE_REQUIRED" in reasons or any(r in reasons for r in ("LOW_RESOLUTION", "IMAGE_BLURRY", "BAD_EXPOSURE", "GLARE"))
    if not parts:
        return "The card could not be accepted. Please try again with a clear photo of the card."
    body = "; ".join(parts)
    msg = f"The card could not be accepted: {body}."
    if retake:
        msg += " Please take a new photo of the card: sharp, well lit, without glare, filling the frame."
    elif any(r.startswith("SIDE_REQUIRED") for r in reasons):
        msg += " Please send the missing photo."
    return msg[:1].upper() + msg[1:]


def prompt(reasons: list[str], meanings: list[str]) -> str:
    return "\n".join([
        "A membership / discount card photo was rejected by an automatic check. Write the message shown to "
        "the person who sent it.",
        "Reason codes: " + ", ".join(reasons),
        "What they mean: " + "; ".join(meanings),
        "Write one or two short, polite sentences in plain English: say why the card was not accepted and "
        "what to do next. Do not mention codes, scores or the automatic check. At most 300 characters.",
        'Reply ONLY with JSON: {"message": "<the message>"}',
    ])


def reject_message(result: dict, client=None) -> tuple[str, str]:
    """(message, source "ai" | "reasons") for a REJECT result."""
    reasons = list(result.get("reasons") or [])
    fallback = from_reasons(reasons, result.get("custom_rules"))
    if client is None:
        return fallback, "reasons"
    meanings = explain(reasons, result.get("custom_rules")) or ["the card could not be accepted"]
    answer, status, _, _ = client.ask_json(prompt(reasons, meanings), max_tokens=200)
    text = (answer or {}).get("message") if status == "ok" else None
    if isinstance(text, str) and 10 <= len(text.strip()) <= MAX_LEN:
        return text.strip(), "ai"
    return fallback, "reasons"
