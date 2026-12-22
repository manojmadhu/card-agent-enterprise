"""OCR + AI on top of the pipeline: fields the marked field box could not read, the card type when
classification fails (-> REVIEW), and the message of a REJECT result."""
from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from cardagent.ai.config import AiConfig
from cardagent.ai.fields import apply_answer, build_prompt, fields_to_ask, ocr_text, programmes_payload, squash
from cardagent.ai.messages import explain, from_reasons
from cardagent.registry.models import FieldSpec

from . import cards
from .conftest import ADMIN, add_two_sided_card, validate, validate_sides
from .test_ai import FAKE, KEY, ambiguous, fake_ai, set_ai  # noqa: F401 - fake_ai is a fixture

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


# ------------------------------------------------------------------ unit: fields
def test_only_fields_the_field_box_could_not_read_are_asked():
    assert fields_to_ask(FAM, fields()) == ["holder_name"]                        # back side not photographed
    assert fields_to_ask(FAM, fields(card_number={"confidence": 0.3})) == ["holder_name"]    # box reading kept
    assert fields_to_ask(FAM, fields(card_number={"source": "ocr_roi"})) == ["holder_name"]
    assert fields_to_ask(FAM, fields(card_number={"source": "ocr_label"})) == ["card_number", "holder_name"]
    assert fields_to_ask(FAM, fields(card_number={"source": "ocr_fulltext"})) == ["card_number", "holder_name"]
    assert fields_to_ask(FAM, fields(holder_name={"value": "MARIAM", "valid_format": True, "confidence": 0.9,
                                                  "source": "ocr_layout"})) == []


def test_answers_fill_replace_or_confirm():
    f = fields(card_number={"source": "ocr_label", "confidence": 0.6})
    ans = {"fields": {"card_number": {"value": "2210 4577-83", "confidence": 0.9},
                      "holder_name": {"value": "mariam yousef", "confidence": 0.92}}}
    res = apply_answer(FAM, f, ["card_number", "holder_name"], ans, CFG, TEXT)
    assert res == {"filled": ["holder_name"], "replaced": [], "confirmed": ["card_number"], "rejected": {}}
    assert f["holder_name"] == {"value": "MARIAM YOUSEF", "confidence": 0.92, "source": "ai", "valid_format": True,
                                "captured": True, "box": None}
    assert f["card_number"]["confidence"] == 0.9 and f["card_number"]["source"] == "ocr_label"

    f = fields(card_number={"value": "2210457788", "source": "ocr_fulltext", "confidence": 0.7})
    res = apply_answer(FAM, f, ["card_number"], {"fields": {"card_number": {"value": "2210457783", "confidence": 0.8}}},
                       CFG, TEXT + "\n2210457788")
    assert res["replaced"] == ["card_number"] and f["card_number"]["value"] == "2210457783" and f["card_number"]["source"] == "ai"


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


def test_prompt_and_text():
    two = ocr_text([("front", {"lines": [{"text": "ALPHA CLUB"}, {"text": "MARIAM YOUSEF"}]}),
                    ("back", {"lines": [], "text": "M1234 TERMS"})])
    assert two == "[front side]\nALPHA CLUB\nMARIAM YOUSEF\n\n[back side]\nM1234 TERMS"
    p = build_prompt(FAM, [SPECS[1]], two)
    assert "Alpha Club" in p and "MARIAM YOUSEF" in p and '"holder_name"' in p and "card_number" not in p
    assert squash("05 / 30") == "0530"


def test_removed_threshold_key_is_ignored_in_stored_configs():
    assert AiConfig.model_validate({"fields_enabled": True, "fields_threshold": 0.5}).fields_enabled is True


# ------------------------------------------------------------------ unit: messages
def test_message_from_the_reasons():
    m = from_reasons(["RETAKE_REQUIRED", "GLARE", "LOW_RESOLUTION"])
    assert m == ("The card could not be accepted: there is glare on the card; the photo resolution is too low. "
                 "Please take a new photo of the card: sharp, well lit, without glare, filling the frame.")
    assert from_reasons(["SIDE_REQUIRED:back"]).endswith("a photo of the back side of the card is needed. "
                                                         "Please send the missing photo.")
    assert explain(["CARD_EXPIRED", "RULE_FAILED:regex:card_number", "FIELD_UNREADABLE:holder_name", "AI_CARD_TYPE"]) == [
        "the card has expired", "the card number is not valid", "the holder name could not be read"]
    cr = {"results": [{"passed": False, "reason": "INVALID_HOLDER_NAME", "message": "The name is not the member's name."}]}
    assert explain(["INVALID_HOLDER_NAME", "INVALID_CARD_TYPE"], cr) == ["the name is not the member's name",
                                                                        "the card is not the expected card type"]
    assert from_reasons([]).startswith("The card could not be accepted.")


# ------------------------------------------------------------------ pipeline (fake AI server)
def unreadable_name(seed=31):
    """A two-letter holder name: no OCR reading can match the field's format (3 to 41 letters)."""
    return cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "AL", "1876543210", "05/30"), seed))


def good(seed=32):
    return cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", "1876543210", "05/30"), seed))


def connect(c, url, **kw):
    return set_ai(c, provider="openai", endpoint=url, model="test-model", api_key=KEY, **kw)


def test_off_by_default_and_needs_a_connection(loaded, fake_ai):
    c = loaded
    c.delete("/v1/ai/config", headers=ADMIN)
    v = c.get("/v1/ai/config", headers=ADMIN).json()
    assert v["config"]["fields_enabled"] is False and v["fields_active"] is False and v["message_active"] is False
    assert v["config"]["fields_card_type"] is True and v["config"]["message_enabled"] is False
    for k in ("fields_enabled", "message_enabled"):
        assert c.patch("/v1/ai/config", json={k: True}, headers=ADMIN).status_code == 422
    assert c.patch("/v1/ai/config", json={"fields_min_confidence": 1.5}, headers=ADMIN).status_code == 422
    assert c.patch("/v1/ai/config", json={"fields_threshold": 0.5}, headers=ADMIN).status_code == 422   # removed key
    out = validate(c, unreadable_name()).json()
    assert out["ai_fields"] is None and out["fields"]["holder_name"]["source"] != "ai"


def test_fills_a_field_the_box_could_not_read(loaded, fake_ai):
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
    assert ai["card_type"] is None and out["model_versions"]["ai"] == "test-model" and "ai_fields" in out["timings_ms"]
    assert out["fields"]["holder_name"] == {**out["fields"]["holder_name"], "value": "MARIAM YOUSEF", "source": "ai",
                                            "valid_format": True, "confidence": 0.9}
    assert out["status"] == "ACCEPT" and out["reasons"] == [] and out["message"] is None
    prompt = FAKE["requests"][-1]["body"]["messages"][-1]["content"]
    assert isinstance(prompt, str) and "1876" in prompt                          # the OCR text, no photo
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


def test_not_called_when_the_boxes_read_every_field(loaded, fake_ai):
    c = loaded
    connect(c, fake_ai, fields_enabled=True)
    FAKE.update(status=200, requests=[], reply={})
    out = validate(c, good()).json()
    assert out["status"] == "ACCEPT" and out["ai_fields"]["called"] is False and out["ai_fields"]["status"] == "not_needed"
    assert FAKE["requests"] == []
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


def test_card_type_from_ocr_when_classification_fails(loaded, fake_ai):
    c = loaded
    connect(c, fake_ai, fields_enabled=True)
    ambiguous(c)                                                                  # classification cannot decide
    FAKE.update(status=200, reply={})
    try:
        before = validate(c, good(seed=36)).json()
        assert before["card"] is None and before["reasons"] == ["AMBIGUOUS_CARD_TYPE"]
        assert before["ai_fields"]["card_type"]["status"] == "no_match"          # FAKE replied {} -> no id

        FAKE.update(status=200, requests=[], reply={"card_type": "ae.alpha", "confidence": 0.9})
        out = validate(c, good(seed=36)).json()
        ct = out["ai_fields"]["card_type"]
        assert ct == {"called": True, "status": "ok", "family": "ae.alpha", "confidence": 0.9, "ms": ct["ms"], "error": None}
        assert out["card"]["family"] == "ae.alpha" and out["card"]["variant"] == "blue"
        assert out["status"] == "REVIEW" and out["reasons"] == ["AI_CARD_TYPE"]   # never accepted automatically
        assert out["fields"]["card_number"]["value"] == "1876543210"              # processed as that programme
        prompt = FAKE["requests"][0]["body"]["messages"][-1]["content"]
        assert '"ae.alpha"' in prompt and '"sa.beta"' in prompt and "1876" in prompt

        for reply in ({"card_type": "xx.invented", "confidence": 0.99}, {"card_type": "ae.alpha", "confidence": 0.4}):
            FAKE["reply"] = reply
            out = validate(c, good(seed=37)).json()
            assert out["card"] is None and out["reasons"] == ["AMBIGUOUS_CARD_TYPE"]
            assert out["ai_fields"]["card_type"]["status"] in ("no_match", "low_confidence")

        connect(c, fake_ai, fields_enabled=True, fields_card_type=False)
        FAKE.update(requests=[], reply={"card_type": "ae.alpha", "confidence": 0.9})
        out = validate(c, good(seed=38)).json()
        assert out["card"] is None and out["ai_fields"]["card_type"] is None and FAKE["requests"] == []
    finally:
        ambiguous(c, False)
        c.delete("/v1/ai/config", headers=ADMIN)


def test_card_type_sends_the_text_of_both_photos(loaded, fake_ai):
    c = loaded
    add_two_sided_card(c, "ae.gamma")
    connect(c, fake_ai, fields_enabled=True)
    ambiguous(c)
    try:
        FAKE.update(status=200, requests=[], reply={"card_type": "ae.gamma", "confidence": 0.95})
        front = cards.side_photo("ae.gamma", "gold", "front", "4123456789", expiry="05/30", seed=41)
        back = cards.side_photo("ae.gamma", "gold", "back", "4123456789", expiry="05/30", seed=42)
        out = validate_sides(c, front=front, back=back).json()
        prompt = FAKE["requests"][0]["body"]["messages"][-1]["content"]
        assert "[front side]" in prompt and "[back side]" in prompt and "MARIAM YOUSEF" in prompt
        assert out["card"]["family"] == "ae.gamma" and out["status"] == "REVIEW" and "AI_CARD_TYPE" in out["reasons"]
    finally:
        ambiguous(c, False)
        c.delete("/v1/ai/config", headers=ADMIN)


def test_reject_message(loaded, fake_ai):
    c = loaded
    c.delete("/v1/ai/config", headers=ADMIN)
    img = cv2.imdecode(np.frombuffer(good(seed=39), np.uint8), cv2.IMREAD_COLOR)
    blurry = cards.jpg(cv2.GaussianBlur(img, (0, 0), 9))
    out = validate(c, blurry).json()
    assert out["status"] == "REJECT" and "IMAGE_BLURRY" in out["reasons"]
    assert out["message_source"] == "reasons" and "the photo is blurry" in out["message"]
    assert validate(c, good(seed=40)).json()["message"] is None                  # ACCEPT: no message

    connect(c, fake_ai, message_enabled=True)
    assert c.get("/v1/ai/config", headers=ADMIN).json()["message_active"] is True
    FAKE.update(status=200, requests=[], reply={"message": "Your photo is blurry. Please take a sharper photo of the card."})
    out = validate(c, blurry).json()
    assert out["message_source"] == "ai" and out["message"] == "Your photo is blurry. Please take a sharper photo of the card."
    prompt = FAKE["requests"][-1]["body"]["messages"][-1]["content"]
    assert "IMAGE_BLURRY" in prompt and "the photo is blurry" in prompt
    run = c.get(f"/v1/runs/{out['run_id']}", headers=ADMIN).json()
    assert run["result"]["message"] == out["message"]

    for bad in ({"message": ""}, {"nothing": 1}):                               # unusable -> from the reasons
        FAKE["reply"] = bad
        assert validate(c, blurry).json()["message_source"] == "reasons"
    FAKE.update(status=500)
    assert validate(c, blurry).json()["message_source"] == "reasons"
    FAKE.update(status=200)

    # custom rules: the final reasons (with the rule's own message) are in the message
    FAKE["reply"] = {}
    connect(c, fake_ai, message_enabled=False)
    c.delete("/v1/rules/custom", headers=ADMIN)
    r = c.post("/v1/cards/validate", files={"image": ("p.jpg", good(seed=40), "image/jpeg")},
               data={"expected_card_type": "sa.beta"}).json()
    assert r["status"] == "REJECT" and r["message"].startswith("The card could not be accepted: the card is not the expected card type")
    c.delete("/v1/ai/config", headers=ADMIN)


def test_stream_carries_the_ai_fields_and_message(loaded, fake_ai):
    c = loaded
    connect(c, fake_ai, fields_enabled=True, fields_require_in_text=False)
    FAKE.update(status=200, reply={"fields": {"holder_name": {"value": "MARIAM YOUSEF", "confidence": 0.9}}})
    r = c.post("/v1/cards/validate/stream", files={"image": ("p.jpg", unreadable_name(seed=35), "image/jpeg")})
    snap = [json.loads(e.split("data: ", 1)[1]) for e in r.text.split("\n\n") if e.startswith("event: result")][0]
    step = next(s for s in snap["steps"] if s["id"] == "fields")
    assert "OCR + AI: 1 of 1 read" in step["summary"] and step["detail"]["ai_fields"]["filled"] == ["holder_name"]
    assert snap["result"]["fields"]["holder_name"]["source"] == "ai" and snap["result"]["message"] is None
    r = c.post("/v1/cards/validate/stream", files={"image": ("p.jpg", b"not an image", "image/jpeg")})
    snap = [json.loads(e.split("data: ", 1)[1]) for e in r.text.split("\n\n") if e.startswith("event: result")]
    if snap:                                                                      # an invalid upload may be refused early
        assert snap[0]["result"]["message_source"] == "reasons"
    c.delete("/v1/ai/config", headers=ADMIN)


def test_programmes_payload_orders_the_evidence_first():
    fams = {i: SimpleNamespace(id=i, name=i.upper(), issuer="x", country="AE", variants=[], keywords=[i])
            for i in ("ae.a", "ae.b", "ae.c")}
    assert [p["id"] for p in programmes_payload(fams, [{"id": "ae.c"}, {"id": "zz.gone"}])] == ["ae.c", "ae.a", "ae.b"]
