"""AI field extraction: fields the OCR extraction could not read well enough are asked from the connected
AI model with the full-card OCR text; answers are re-checked (format, confidence, present in the text)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from cardagent.ai.config import AiConfig
from cardagent.ai.fields import apply_answer, build_prompt, fields_to_ask, ocr_text, squash
from cardagent.registry.models import FieldSpec

from . import cards
from .conftest import ADMIN, validate
from .test_ai import FAKE, KEY, fake_ai, set_ai  # noqa: F401 - fake_ai is a fixture

SPECS = [FieldSpec(name="card_number", roi=(0, 0, 1, 1), regex=r"\d{10}", normalise="digits"),
         FieldSpec(name="holder_name", roi=(0, 0, 1, 1), regex=r"[A-Z][A-Z .'-]{2,40}", normalise="upper"),
         FieldSpec(name="member_no", roi=(0, 0, 1, 1), regex=r"M\d{4}", required=False, side="back")]
FAM = SimpleNamespace(name="Alpha Club", issuer="Alpha Test Issuer", country="AE", fields=SPECS)
TEXT = "ALPHA CLUB\n2210 4577 83\nMARIAM YOUSEF\nEXP 05/30"
CFG = AiConfig()


def fields(**over):
    base = {"card_number": {"value": "2210457783", "confidence": 0.95, "source": "ocr_layout", "valid_format": True,
                            "captured": True},
            "holder_name": {"value": None, "confidence": 0.0, "source": "none", "valid_format": False, "captured": True},
            "member_no": {"value": None, "confidence": 0.0, "source": "none", "valid_format": False, "captured": False}}
    for k, v in over.items():
        base[k] = {**base[k], **v}
    return base


# ------------------------------------------------------------------ unit
def test_which_fields_are_asked():
    assert fields_to_ask(FAM, fields(), 0.55) == ["holder_name"]                 # not read; back side not photographed
    low = fields(card_number={"confidence": 0.4})
    assert fields_to_ask(FAM, low, 0.55) == ["card_number", "holder_name"]
    assert fields_to_ask(FAM, fields(holder_name={"value": "MARIAM", "valid_format": True, "confidence": 0.9}), 0.55) == []


def test_answers_are_checked():
    f = fields(card_number={"confidence": 0.4})
    ans = {"fields": {"card_number": {"value": "2210 4577-83", "confidence": 0.9},
                      "holder_name": {"value": "mariam yousef", "confidence": 0.92}}}
    res = apply_answer(FAM, f, ["card_number", "holder_name"], ans, CFG, TEXT)
    assert res == {"filled": ["holder_name"], "replaced": [], "confirmed": ["card_number"], "rejected": {}}
    assert f["holder_name"] == {"value": "MARIAM YOUSEF", "confidence": 0.92, "source": "ai", "valid_format": True,
                                "captured": True, "box": None}
    assert f["card_number"]["confidence"] == 0.9 and f["card_number"]["source"] == "ocr_layout"


@pytest.mark.parametrize("answer,why", [
    ({"fields": {"holder_name": {"value": None, "confidence": 0.9}}}, "not found"),
    ({"fields": {"holder_name": {"value": "M4", "confidence": 0.9}}}, "wrong format"),
    ({"fields": {"holder_name": {"value": "MARIAM YOUSEF", "confidence": 0.5}}}, "low confidence 0.50"),
    ({"fields": {"holder_name": {"value": "FATIMA SAEED", "confidence": 0.99}}}, "not in the OCR text"),
    ({}, "not found"),
])
def test_unusable_answers_leave_the_field(answer, why):
    f = fields()
    res = apply_answer(FAM, f, ["holder_name"], answer, CFG, TEXT)
    assert res["rejected"] == {"holder_name": why} and f["holder_name"]["value"] is None


def test_invented_values_allowed_only_when_the_text_check_is_off():
    f = fields()
    res = apply_answer(FAM, f, ["holder_name"], {"holder_name": "FATIMA SAEED"},
                       AiConfig(fields_require_in_text=False), TEXT)
    assert res["filled"] == ["holder_name"] and f["holder_name"]["confidence"] == 0.7   # no confidence = the minimum


def test_a_low_confidence_reading_is_replaced_only_by_a_more_confident_answer():
    f = fields(card_number={"value": "2210457788", "confidence": 0.5})
    text = TEXT + "\n2210457788"
    res = apply_answer(FAM, f, ["card_number"], {"fields": {"card_number": {"value": "2210457783", "confidence": 0.9}}},
                       CFG, text)
    assert res["replaced"] == ["card_number"] and f["card_number"]["value"] == "2210457783"
    f = fields(card_number={"value": "2210457788", "confidence": 0.95})
    res = apply_answer(FAM, f, ["card_number"], {"fields": {"card_number": {"value": "2210457783", "confidence": 0.9}}},
                       CFG, text)
    assert "not more confident" in res["rejected"]["card_number"] and f["card_number"]["value"] == "2210457788"


def test_prompt_and_text():
    two = ocr_text([("front", {"lines": [{"text": "ALPHA CLUB"}, {"text": "MARIAM YOUSEF"}]}),
                    ("back", {"lines": [], "text": "M1234 TERMS"})])
    assert two == "[front side]\nALPHA CLUB\nMARIAM YOUSEF\n\n[back side]\nM1234 TERMS"
    p = build_prompt(FAM, [SPECS[1]], two)
    assert "Alpha Club" in p and "MARIAM YOUSEF" in p and '"holder_name"' in p and "card_number" not in p
    assert squash("05 / 30") == "0530"


# ------------------------------------------------------------------ pipeline (fake AI server)
def unreadable_name(seed=31):
    """A two-letter holder name: the OCR reading can never match the field's format (3 to 41 letters)."""
    return cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "AL", "1876543210", "05/30"), seed))


def connect(c, url, **kw):
    return set_ai(c, provider="openai", endpoint=url, model="test-model", api_key=KEY, **kw)


def test_off_by_default_and_needs_a_connection(loaded, fake_ai):
    c = loaded
    c.delete("/v1/ai/config", headers=ADMIN)
    v = c.get("/v1/ai/config", headers=ADMIN).json()
    assert v["config"]["fields_enabled"] is False and v["fields_active"] is False and v["config"]["fields_ready"] is False
    assert c.patch("/v1/ai/config", json={"fields_enabled": True}, headers=ADMIN).status_code == 422
    assert c.patch("/v1/ai/config", json={"fields_threshold": 1.5}, headers=ADMIN).status_code == 422
    out = validate(c, unreadable_name()).json()
    assert out["ai_fields"] is None and out["fields"]["holder_name"]["source"] != "ai"


def test_fills_a_field_from_the_ocr_text(loaded, fake_ai):
    c = loaded
    c.delete("/v1/ai/config", headers=ADMIN)
    before = validate(c, unreadable_name()).json()
    assert "FIELD_UNREADABLE:holder_name" in before["reasons"]

    v = connect(c, fake_ai, fields_enabled=True, fields_require_in_text=False)
    assert v["fields_active"] is True and v["active"] is False                     # classification stays off
    FAKE.update(status=200, requests=[], reply={"fields": {"holder_name": {"value": "MARIAM YOUSEF", "confidence": 0.9}}})
    out = validate(c, unreadable_name()).json()
    ai = out["ai_fields"]
    assert ai["called"] and ai["status"] == "ok" and ai["asked"] == ["holder_name"] and ai["filled"] == ["holder_name"]
    assert ai["threshold"] == 0.55 and out["model_versions"]["ai"] == "test-model" and "ai_fields" in out["timings_ms"]
    assert out["fields"]["holder_name"] == {**out["fields"]["holder_name"], "value": "MARIAM YOUSEF", "source": "ai",
                                            "valid_format": True, "confidence": 0.9}
    assert out["status"] == "ACCEPT" and out["reasons"] == []
    req = FAKE["requests"][-1]["body"]
    prompt = req["messages"][0]["content"]
    assert isinstance(prompt, str) and "1876 5432 10" in prompt or "1876543210" in prompt    # the OCR text, no photo
    assert '"holder_name"' in prompt and '"card_number"' not in prompt
    c.delete("/v1/ai/config", headers=ADMIN)


def test_the_value_must_be_in_the_ocr_text_by_default(loaded, fake_ai):
    c = loaded
    connect(c, fake_ai, fields_enabled=True)
    FAKE.update(status=200, reply={"fields": {"holder_name": {"value": "MARIAM YOUSEF", "confidence": 0.9}}})
    out = validate(c, unreadable_name()).json()
    assert out["ai_fields"]["rejected"] == {"holder_name": "not in the OCR text"}
    assert out["fields"]["holder_name"]["source"] != "ai" and "FIELD_UNREADABLE:holder_name" in out["reasons"]
    c.delete("/v1/ai/config", headers=ADMIN)


def test_not_called_when_every_field_is_read(loaded, fake_ai):
    c = loaded
    connect(c, fake_ai, fields_enabled=True)
    FAKE.update(status=200, requests=[], reply={})
    img = cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", "1876543210", "05/30"), 32))
    out = validate(c, img).json()
    assert out["status"] == "ACCEPT" and out["ai_fields"]["called"] is False and out["ai_fields"]["status"] == "not_needed"
    assert FAKE["requests"] == []
    # a threshold of 1 asks every field; the same answers only confirm the readings
    connect(c, fake_ai, fields_enabled=True, fields_threshold=1.0)
    FAKE["reply"] = {"fields": {"card_number": {"value": "1876543210", "confidence": 1.0},
                                "holder_name": {"value": "MARIAM YOUSEF", "confidence": 1.0},
                                "expiry_date": {"value": "05/30", "confidence": 1.0}}}
    out = validate(c, img).json()
    ai = out["ai_fields"]
    assert ai["threshold"] == 1.0 and len(ai["asked"]) == 3 and sorted(ai["confirmed"]) == ["card_number", "expiry_date", "holder_name"]
    assert all(f["confidence"] == 1.0 and f["source"] != "ai" for f in out["fields"].values())
    c.delete("/v1/ai/config", headers=ADMIN)


def test_review_option_and_errors(loaded, fake_ai):
    c = loaded
    connect(c, fake_ai, fields_enabled=True, fields_require_in_text=False, fields_review=True)
    FAKE.update(status=200, reply={"fields": {"holder_name": {"value": "MARIAM YOUSEF", "confidence": 0.9}}})
    out = validate(c, unreadable_name()).json()
    assert out["status"] == "REVIEW" and out["reasons"] == ["AI_FIELDS"]

    FAKE.update(status=500)
    out = validate(c, unreadable_name(seed=33)).json()
    assert out["ai_fields"]["status"] == "error" and "HTTP 500" in out["ai_fields"]["error"]
    assert out["fields"]["holder_name"]["source"] != "ai" and "FIELD_UNREADABLE:holder_name" in out["reasons"]
    FAKE.update(status=200, reply="not json at all")
    out = validate(c, unreadable_name(seed=34)).json()
    assert out["ai_fields"]["status"] == "error" and out["ai_fields"]["filled"] == []
    FAKE.update(status=200)
    c.delete("/v1/ai/config", headers=ADMIN)


def test_stream_shows_the_ai_fields(loaded, fake_ai):
    c = loaded
    connect(c, fake_ai, fields_enabled=True, fields_require_in_text=False)
    FAKE.update(status=200, reply={"fields": {"holder_name": {"value": "MARIAM YOUSEF", "confidence": 0.9}}})
    r = c.post("/v1/cards/validate/stream", files={"image": ("p.jpg", unreadable_name(seed=35), "image/jpeg")})
    events = [json.loads(e.split("data: ", 1)[1]) for e in r.text.split("\n\n") if e.startswith("event: result")]
    snap = events[0]
    step = next(s for s in snap["steps"] if s["id"] == "fields")
    assert "AI: 1 of 1 read" in step["summary"] and step["detail"]["ai_fields"]["filled"] == ["holder_name"]
    assert snap["result"]["fields"]["holder_name"]["source"] == "ai"
    c.delete("/v1/ai/config", headers=ADMIN)


def test_two_sided_cards_send_the_text_of_both_sides(loaded, fake_ai):
    from .conftest import add_two_sided_card, validate_sides
    c = loaded
    add_two_sided_card(c, "ae.gamma")
    connect(c, fake_ai, fields_enabled=True, fields_threshold=1.0)
    FAKE.update(status=200, requests=[], reply={"fields": {"card_number": {"value": "4123456789", "confidence": 1.0}}})
    front = cards.side_photo("ae.gamma", "gold", "front", "4123456789", expiry="05/30", seed=41)
    back = cards.side_photo("ae.gamma", "gold", "back", "4123456789", expiry="05/30", seed=42)
    out = validate_sides(c, front=front, back=back).json()
    prompt = FAKE["requests"][-1]["body"]["messages"][0]["content"]
    assert "[front side]" in prompt and "[back side]" in prompt and "MARIAM YOUSEF" in prompt
    assert out["ai_fields"]["confirmed"] == ["card_number"] and out["status"] == "ACCEPT"
    c.delete("/v1/ai/config", headers=ADMIN)
