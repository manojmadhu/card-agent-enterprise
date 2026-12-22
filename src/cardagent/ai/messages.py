"""The `message` of a REJECT result: one short text for the person who sent the card, consolidated from
the final reasons (pipeline reasons and failed custom rules), in one or more languages.

Languages: message_request.languages (the first is the main one), or the caller's `message_lang` for
one request. Built from the reasons ("reasons") for the built-in languages, English and Arabic. With
message_enabled and a working connection, the model writes every language in one request ("ai"), from
the reason codes and their meanings; an answer that is missing, empty or longer than max_chars falls
back to the built-in text for that language, and a language with no built-in text is then left out.
Only reason codes and their meanings are sent: never the photo, the OCR text or field values.

Result: message (the main language, or the first one available), message_lang, messages
{code: text}, message_source (how `message` was made).
"""
from __future__ import annotations

from .request import LANGUAGES, MessageRequest, message_options

MIN_LEN = 10
INTERNAL = {"AI_ASSISTED", "AI_FIELDS", "AI_CARD_TYPE"}          # decision notes, not something to fix
PHOTO = ("LOW_RESOLUTION", "IMAGE_BLURRY", "BAD_EXPOSURE", "GLARE")

# reason code (before the first ":") -> what it means for the person who sent the card
TEXT = {
    "en": {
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
    },
    "ar": {
        "LOW_RESOLUTION": "دقة الصورة منخفضة جدًا",
        "IMAGE_BLURRY": "الصورة غير واضحة",
        "BAD_EXPOSURE": "الصورة مظلمة جدًا أو ساطعة جدًا",
        "GLARE": "يوجد انعكاس ضوئي على البطاقة",
        "INVALID_IMAGE": "الملف ليس صورة صالحة للقراءة",
        "UNKNOWN_CARD_TYPE": "البطاقة ليست من البرامج المدعومة",
        "AMBIGUOUS_CARD_TYPE": "تعذّر تحديد برنامج البطاقة بشكل مؤكد",
        "AMBIGUOUS_VARIANT": "تعذّر تحديد فئة البطاقة ضمن البرنامج",
        "SIDES_MISMATCH": "الصورتان لبطاقتين مختلفتين",
        "CARD_EXPIRED": "انتهت صلاحية البطاقة",
        "INVALID_CARD_TYPE": "البطاقة ليست من النوع المطلوب",
        "INVALID_VARIANT": "البطاقة ليست من الفئة المطلوبة",
        "INVALID_FIELD_VALUE": "إحدى القيم على البطاقة لا تطابق القيمة المطلوبة",
        "INVALID_DATE": "أحد التواريخ على البطاقة غير صالح لهذا الطلب",
        "LOW_CONFIDENCE": "تعذّرت قراءة بيانات البطاقة بثقة كافية",
    },
}
FIELD_AR = {"card_number": "رقم البطاقة", "holder_name": "اسم حامل البطاقة", "expiry_date": "تاريخ الانتهاء",
            "member_no": "رقم العضوية", "member_number": "رقم العضوية", "emirates_id": "رقم الهوية الإماراتية",
            "name": "الاسم", "valid_until": "تاريخ الصلاحية", "issue_date": "تاريخ الإصدار"}
FRAME = {
    "en": {"head": "The card could not be accepted: {body}.", "sep": "; ",
           "none": "The card could not be accepted.", "none_next": " Please try again with a clear photo of the card.",
           "retake": " Please take a new photo of the card: sharp, well lit, without glare, filling the frame.",
           "side": " Please send the missing photo.",
           "side_need": {"front": "a photo of the front side of the card is needed",
                         "back": "a photo of the back side of the card is needed",
                         "": "a photo of the other side of the card is needed"},
           "unreadable": "the {f} could not be read", "unclear": "the {f} could not be read clearly",
           "invalid": "the {f} is not valid", "rule": "a card check failed", "mismatch": "the {f} does not match"},
    "ar": {"head": "تعذّر قبول البطاقة: {body}.", "sep": "؛ ",
           "none": "تعذّر قبول البطاقة.", "none_next": " يرجى المحاولة مرة أخرى بصورة واضحة للبطاقة.",
           "retake": " يرجى التقاط صورة جديدة للبطاقة: واضحة، جيدة الإضاءة، دون انعكاس، وتملأ الإطار.",
           "side": " يرجى إرسال الصورة الناقصة.",
           "side_need": {"front": "مطلوب صورة للوجه الأمامي للبطاقة",
                         "back": "مطلوب صورة للوجه الخلفي للبطاقة",
                         "": "مطلوب صورة للوجه الآخر من البطاقة"},
           "unreadable": "تعذّرت قراءة {f}", "unclear": "تعذّرت قراءة {f} بوضوح",
           "invalid": "{f} غير صالح", "rule": "فشل أحد فحوصات البطاقة", "mismatch": "{f} غير مطابق"},
}
BUILTIN = tuple(FRAME)


def _label(field: str, lang: str = "en") -> str:
    if lang == "ar" and field in FIELD_AR:
        return FIELD_AR[field]
    return field.replace("_", " ").strip()


def explain(reasons: list[str], custom_rules: dict | None = None, lang: str = "en") -> list[str]:
    """The meaning of each reason in a built-in language, in order, without duplicates and without
    internal notes. A failed custom rule contributes its own message (as the admin wrote it)."""
    fr, text = FRAME[lang], TEXT[lang]
    rule_msgs = {}
    for r in (custom_rules or {}).get("results") or []:
        if not r.get("passed") and r.get("reason") and r.get("message"):
            rule_msgs.setdefault(r["reason"], r["message"].strip().rstrip(".").rstrip("۔"))
    out: list[str] = []
    for code in reasons:
        head, _, rest = code.partition(":")
        if head in INTERNAL or head == "RETAKE_REQUIRED":
            continue
        if code in rule_msgs:
            m = rule_msgs[code]
            t = (m[:1].lower() + m[1:]) if lang == "en" else m
        elif head == "SIDE_REQUIRED":
            t = fr["side_need"].get(rest, fr["side_need"][""])
        elif head == "FIELD_UNREADABLE":
            t = fr["unreadable"].format(f=_label(rest, lang))
        elif head == "LOW_CONFIDENCE" and rest:
            t = fr["unclear"].format(f=_label(rest, lang))
        elif head == "RULE_FAILED":
            field = rest.split(":")[-1] if rest else ""
            t = fr["invalid"].format(f=_label(field, lang)) if field else fr["rule"]
        elif head in text:
            t = text[head]
        elif head.startswith("INVALID_"):
            t = fr["mismatch"].format(f=_label(head[8:].lower(), lang))
        else:
            t = _label(head.lower())
        if t not in out:
            out.append(t)
    return out


def from_reasons(reasons: list[str], custom_rules: dict | None = None, lang: str = "en", next_step: bool = True) -> str:
    """The message built from the reasons, without AI, in a built-in language."""
    fr = FRAME[lang]
    parts = explain(reasons, custom_rules, lang)
    if not parts:
        return fr["none"] + (fr["none_next"] if next_step else "")
    msg = fr["head"].format(body=fr["sep"].join(parts))
    if next_step:
        if "RETAKE_REQUIRED" in reasons or any(r in reasons for r in PHOTO):
            msg += fr["retake"]
        elif any(r.startswith("SIDE_REQUIRED") for r in reasons):
            msg += fr["side"]
    return msg[:1].upper() + msg[1:] if lang == "en" else msg


def prompt(reasons: list[str], meanings: list[str], langs: list[str], req: MessageRequest) -> str:
    """The fixed part of the message request (the user message); the instructions are the system prompt."""
    names = ", ".join(f"{c} ({LANGUAGES[c]['name']}{', written right to left' if LANGUAGES[c]['rtl'] else ''})"
                      for c in langs)
    shape = ", ".join(f'"{c}": "<the message in {LANGUAGES[c]["name"]}>"' for c in langs)
    return "\n".join([
        "Reason codes: " + ", ".join(reasons),
        "What they mean: " + "; ".join(meanings),
        "Languages: " + names,
        "Tone: " + ("polite and formal" if req.tone == "formal" else "friendly and warm"),
        "Say what the person should do next." if req.next_step else "Do not tell the person what to do next.",
        f"At most {req.max_chars} characters in each language.",
        'Reply ONLY with JSON: {"messages": {' + shape + '}}',
    ])


FIXED_MESSAGE = "\n".join([
    "Reason codes: <the result's reasons>",
    "What they mean: <their meanings, in English>",
    "Languages: <the configured languages, or the caller's message_lang>",
    "Tone: <polite and formal | friendly and warm>",
    "<Say what the person should do next. | Do not tell the person what to do next.>",
    "At most <max_chars> characters in each language.",
    'Reply ONLY with JSON: {"messages": {"<code>": "<the message in that language>", …}}',
    "(Only reason codes and their meanings are sent: no photo, no OCR text, no field values.)",
])


def _usable(text, req: MessageRequest) -> str | None:
    if isinstance(text, str) and MIN_LEN <= len(text.strip()) <= req.max_chars:
        return text.strip()
    return None


def build_messages(result: dict, client=None, req: MessageRequest | None = None, langs: list[str] | None = None,
                   trace: dict | None = None) -> dict:
    """{message, message_lang, messages, message_source, ai: {status, used, rejected}} for a REJECT result."""
    req = req or MessageRequest()
    langs = langs or req.languages
    reasons = list(result.get("reasons") or [])
    cr = result.get("custom_rules")
    messages: dict[str, str] = {}
    source: dict[str, str] = {}
    ai = {"called": False, "status": "off", "used": [], "rejected": {}}
    if client is not None:
        meanings = explain(reasons, cr, "en") or ["the card could not be accepted"]
        opts = message_options(req)
        answer, status, ms, err = client.ask_json(prompt(reasons, meanings, langs, req), opts.max_tokens, opts, trace)
        ai.update(called=status != "circuit_open", status=status, ms=ms, error=err)
        if answer is not None:
            got = answer.get("messages") if isinstance(answer.get("messages"), dict) else {}
            if not got and isinstance(answer.get("message"), str):       # one message: the main language
                got = {langs[0]: answer["message"]}
            for c in langs:
                text = _usable(got.get(c), req)
                if text:
                    messages[c], source[c] = text, "ai"
                    ai["used"].append(c)
                else:
                    ai["rejected"][c] = "missing" if c not in got else "empty or too long"
    for c in langs:                                                      # built-in texts fill the gaps
        if c not in messages and c in BUILTIN:
            messages[c], source[c] = from_reasons(reasons, cr, c, req.next_step), "reasons"
    main = next((c for c in langs if c in messages), None)
    if main is None:                                                     # no configured language available
        main = "en"
        messages["en"], source["en"] = from_reasons(reasons, cr, "en", req.next_step), "reasons"
    return {"message": messages[main], "message_lang": main, "messages": messages,
            "message_source": source[main], "ai": ai}


def reject_message(result: dict, client=None) -> tuple[str, str]:
    """(message, source) in English: kept for callers of the first version."""
    out = build_messages(result, client, MessageRequest(languages=["en"]))
    return out["message"], out["message_source"]
