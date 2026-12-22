"""Request settings for the text-only AI requests: OCR + AI (fields, card type) and the rejection message.

Each section has its own model (empty = the connection's), sampling options, token limit, JSON mode,
timeout and instructions. The instructions go to the model as the system prompt; the data and the
required answer format are added by the server after them and are not editable, so the answer
checks keep working whatever the instructions say. AI classification keeps its own request.

A stored config without these blocks uses the recommended values below.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

FIELDS_INSTRUCTIONS = (
    "You read fields from the OCR text of a membership or discount card. The OCR text may contain reading "
    "errors. Take every value from the text; use null when the text does not contain a field. Never invent, "
    "guess or complete a value.")
CARD_TYPE_INSTRUCTIONS = (
    "You identify which membership or discount card programme a card is, from the text read on it by OCR. "
    "Choose only from the programmes given. Use null when the text does not clearly show one of them. "
    "Never invent ids.")
MESSAGE_INSTRUCTIONS = (
    "Write the message shown to the person who sent a membership or discount card photo, about the result "
    "of the check. Follow the decision: for a rejected card say why it was not accepted; for a card sent to "
    "a manual check say that it will be checked and why. Say what to do next when asked, politely and in "
    "plain words. Do not mention codes, scores or the automatic check.")

# code -> name, native name, right to left, built in without AI (a message text for every reason)
LANGUAGES: dict[str, dict] = {
    "en": {"name": "English", "native": "English", "rtl": False, "builtin": True},
    "ar": {"name": "Arabic", "native": "العربية", "rtl": True, "builtin": True},
    "ur": {"name": "Urdu", "native": "اردو", "rtl": True, "builtin": False},
    "hi": {"name": "Hindi", "native": "हिन्दी", "rtl": False, "builtin": False},
    "ml": {"name": "Malayalam", "native": "മലയാളം", "rtl": False, "builtin": False},
    "ta": {"name": "Tamil", "native": "தமிழ்", "rtl": False, "builtin": False},
    "bn": {"name": "Bengali", "native": "বাংলা", "rtl": False, "builtin": False},
    "tl": {"name": "Tagalog", "native": "Tagalog", "rtl": False, "builtin": False},
    "ne": {"name": "Nepali", "native": "नेपाली", "rtl": False, "builtin": False},
    "fa": {"name": "Persian", "native": "فارسی", "rtl": True, "builtin": False},
    "fr": {"name": "French", "native": "Français", "rtl": False, "builtin": False},
    "ru": {"name": "Russian", "native": "Русский", "rtl": False, "builtin": False},
    "zh": {"name": "Chinese", "native": "中文", "rtl": False, "builtin": False},
}
MAX_LANGUAGES = 5
MAX_INSTRUCTIONS = 4000


def check_languages(v: list[str]) -> list[str]:
    out = []
    for code in v:
        c = str(code).strip().lower()
        if c not in LANGUAGES:
            raise ValueError(f"unknown language {code!r} (supported: {', '.join(LANGUAGES)})")
        if c not in out:
            out.append(c)
    if not out:
        raise ValueError("at least one language")
    if len(out) > MAX_LANGUAGES:
        raise ValueError(f"at most {MAX_LANGUAGES} languages")
    return out


class _Common(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None                            # None / "" = the connection's model
    top_k: int | None = Field(None, ge=1, le=200)       # None = not sent
    seed: int | None = None                             # None = not sent
    json_mode: bool = True                              # ask the server for JSON only

    @field_validator("model")
    @classmethod
    def _model(cls, v):
        v = (v or "").strip()
        return v or None


def _instructions(v):
    if v is None:
        return None
    v = str(v).strip()
    if len(v) > MAX_INSTRUCTIONS:
        raise ValueError(f"at most {MAX_INSTRUCTIONS} characters")
    return v or None                                    # empty = the recommended text


class OcrAiRequest(_Common):
    temperature: float = Field(0.0, ge=0, le=2)
    top_p: float = Field(1.0, ge=0, le=1)
    max_tokens_fields: int = Field(600, ge=16, le=4096)
    max_tokens_card_type: int = Field(120, ge=16, le=4096)
    timeout_s: float = Field(20, ge=1, le=120)
    instructions_fields: str | None = None              # None = FIELDS_INSTRUCTIONS
    instructions_card_type: str | None = None           # None = CARD_TYPE_INSTRUCTIONS

    @field_validator("instructions_fields", "instructions_card_type")
    @classmethod
    def _ins(cls, v):
        return _instructions(v)


class MessageRequest(_Common):
    temperature: float = Field(0.3, ge=0, le=2)
    top_p: float = Field(0.9, ge=0, le=1)
    top_k: int | None = Field(40, ge=1, le=200)
    max_tokens: int = Field(400, ge=16, le=4096)
    timeout_s: float = Field(10, ge=1, le=120)
    instructions: str | None = None                     # None = MESSAGE_INSTRUCTIONS
    languages: list[str] = Field(default_factory=lambda: ["en"])   # the first is the main language
    tone: Literal["formal", "friendly"] = "formal"
    max_chars: int = Field(300, ge=80, le=1000)         # per language; longer answers are not used
    next_step: bool = True                              # say what to do next

    @field_validator("instructions")
    @classmethod
    def _ins(cls, v):
        return _instructions(v)

    @field_validator("languages")
    @classmethod
    def _langs(cls, v):
        return check_languages(v)


@dataclass
class RequestOptions:
    """What one text-only request sends, besides the prompt."""
    model: str | None
    temperature: float
    top_p: float
    top_k: int | None
    seed: int | None
    max_tokens: int
    json_mode: bool
    timeout_s: float
    system: str


def fields_options(r: OcrAiRequest) -> RequestOptions:
    return RequestOptions(r.model, r.temperature, r.top_p, r.top_k, r.seed, r.max_tokens_fields, r.json_mode,
                          r.timeout_s, r.instructions_fields or FIELDS_INSTRUCTIONS)


def card_type_options(r: OcrAiRequest) -> RequestOptions:
    return RequestOptions(r.model, r.temperature, r.top_p, r.top_k, r.seed, r.max_tokens_card_type, r.json_mode,
                          r.timeout_s, r.instructions_card_type or CARD_TYPE_INSTRUCTIONS)


def message_options(r: MessageRequest) -> RequestOptions:
    return RequestOptions(r.model, r.temperature, r.top_p, r.top_k, r.seed, r.max_tokens, r.json_mode,
                          r.timeout_s, r.instructions or MESSAGE_INSTRUCTIONS)


def recommended() -> dict:
    return {"ocr_ai_request": OcrAiRequest().model_dump(), "message_request": MessageRequest().model_dump()}


def recommended_instructions() -> dict:
    return {"fields": FIELDS_INSTRUCTIONS, "card_type": CARD_TYPE_INSTRUCTIONS, "message": MESSAGE_INSTRUCTIONS}


def languages_view() -> list[dict]:
    return [{"code": c, **v} for c, v in LANGUAGES.items()]
