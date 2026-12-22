"""Request settings for OCR + AI and the rejection message (model, sampling, tokens, JSON mode, timeout,
instructions as the system prompt), message languages, and the Try it endpoints."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from cardagent.ai.classifier import AiClassifier
from cardagent.ai.config import AiConfig
from cardagent.ai.messages import build_messages, from_reasons
from cardagent.ai.request import (CARD_TYPE_INSTRUCTIONS, FIELDS_INSTRUCTIONS, MessageRequest, OcrAiRequest,
                                  RequestOptions, fields_options, message_options)

from . import cards
from .conftest import ADMIN, validate
from .test_ai import FAKE, KEY, ambiguous, fake_ai, set_ai  # noqa: F401 - fake_ai is a fixture

OPTS = RequestOptions(model="text-model", temperature=0.4, top_p=0.8, top_k=20, seed=7, max_tokens=300,
                      json_mode=True, timeout_s=5, system="Be careful.")


def client(provider="openai"):
    return AiClassifier(AiConfig(provider=provider, endpoint="http://ai.internal/v1", model="conn-model"), 3, 30)


# ------------------------------------------------------------------ the request body
def test_classification_request_is_unchanged():
    assert client().build_body("p", [], 200) == {"model": "conn-model", "temperature": 0, "max_tokens": 200,
                                                 "messages": [{"role": "user", "content": "p"}]}
    assert client("ollama").build_body("p", [], 200) == {"model": "conn-model", "prompt": "p", "stream": False,
                                                         "format": "json", "options": {"temperature": 0}}


def test_openai_compatible_request_with_section_settings():
    b = client().build_body("data", [], 999, OPTS)
    assert b == {"model": "text-model", "temperature": 0.4, "top_p": 0.8, "max_tokens": 300, "top_k": 20, "seed": 7,
                 "response_format": {"type": "json_object"},
                 "messages": [{"role": "system", "content": "Be careful."}, {"role": "user", "content": "data"}]}
    plain = client().build_body("data", [], 999, RequestOptions(None, 0, 1, None, None, 100, False, 5, "x"))
    assert plain["model"] == "conn-model" and "top_k" not in plain and "seed" not in plain and "response_format" not in plain


def test_ollama_request_with_section_settings():
    b = client("ollama").build_body("data", [], 999, OPTS)
    assert b == {"model": "text-model", "prompt": "data", "stream": False, "system": "Be careful.", "format": "json",
                 "options": {"temperature": 0.4, "top_p": 0.8, "num_predict": 300, "top_k": 20, "seed": 7}}
    off = client("ollama").build_body("d", [], 1, RequestOptions(None, 0, 1, None, None, 100, False, 5, "x"))
    assert "format" not in off and off["options"] == {"temperature": 0, "top_p": 1, "num_predict": 100}


def test_settings_ranges_and_recommended_values():
    r = OcrAiRequest()
    assert (r.temperature, r.top_p, r.top_k, r.max_tokens_fields, r.max_tokens_card_type, r.timeout_s) == (0, 1, None, 600, 120, 20)
    assert fields_options(r).system == FIELDS_INSTRUCTIONS
    m = MessageRequest()
    assert (m.temperature, m.top_p, m.top_k, m.max_tokens, m.timeout_s, m.languages, m.max_chars) == (0.3, 0.9, 40, 400, 10, ["en"], 300)
    assert message_options(MessageRequest(instructions="  Be short.  ")).system == "Be short."
    for bad in ({"temperature": 2.5}, {"top_p": 1.5}, {"top_k": 0}, {"max_tokens_fields": 8}, {"timeout_s": 0},
                {"instructions_fields": "x" * 4001}, {"unknown": 1}):
        with pytest.raises(ValueError):
            OcrAiRequest(**bad)
    for bad in ({"languages": []}, {"languages": ["xx"]}, {"languages": ["en", "ar", "ur", "hi", "ml", "ta"]},
                {"max_chars": 50}, {"tone": "rude"}):
        with pytest.raises(ValueError):
            MessageRequest(**bad)
    assert AiConfig.model_validate({"enabled": False}).message_request == MessageRequest()     # old stored configs


# ------------------------------------------------------------------ messages in several languages
def test_built_in_languages():
    reasons = ["RETAKE_REQUIRED", "GLARE", "SIDE_REQUIRED:back", "FIELD_UNREADABLE:card_number"]
    ar = from_reasons(reasons, lang="ar")
    assert ar.startswith("تعذّر قبول البطاقة: يوجد انعكاس ضوئي على البطاقة؛ مطلوب صورة للوجه الخلفي للبطاقة؛ تعذّرت قراءة رقم البطاقة.")
    assert ar.endswith("دون انعكاس، وتملأ الإطار.")
    assert from_reasons(["GLARE"], next_step=False) == "The card could not be accepted: there is glare on the card."
    out = build_messages({"reasons": ["GLARE"]}, None, MessageRequest(languages=["ar", "en", "ur"]))
    assert out["message_lang"] == "ar" and out["message"].startswith("تعذّر") and out["message_source"] == "reasons"
    assert sorted(out["messages"]) == ["ar", "en"]                                      # Urdu needs the AI
    out = build_messages({"reasons": ["GLARE"]}, None, MessageRequest(languages=["ur"]))
    assert out["message_lang"] == "en" and list(out["messages"]) == ["en"]              # nothing for ur: English


def connect(c, url, **kw):
    return set_ai(c, provider="openai", endpoint=url, model="test-model", api_key=KEY, **kw)


def blurry(seed=51):
    img = cv2.imdecode(np.frombuffer(cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", "1876543210",
                                                                         "05/30"), seed)), np.uint8), cv2.IMREAD_COLOR)
    return cards.jpg(cv2.GaussianBlur(img, (0, 0), 9))


def test_config_blocks_through_the_api(loaded, fake_ai):
    c = loaded
    c.delete("/v1/ai/config", headers=ADMIN)
    v = c.get("/v1/ai/config", headers=ADMIN).json()
    assert v["config"]["ocr_ai_request"] == v["recommended"]["ocr_ai_request"]
    assert v["recommended_instructions"]["card_type"] == CARD_TYPE_INSTRUCTIONS
    assert "Reply ONLY with JSON" in v["fixed_prompt"]["fields"] and "no photo" in v["fixed_prompt"]["message"]
    langs = {x["code"]: x for x in v["languages"]}
    assert langs["ar"]["rtl"] and langs["ar"]["builtin"] and not langs["ur"]["builtin"]

    v = c.patch("/v1/ai/config", json={"ocr_ai_request": {"temperature": 0.2, "seed": 42}}, headers=ADMIN).json()
    assert v["config"]["ocr_ai_request"]["temperature"] == 0.2 and v["config"]["ocr_ai_request"]["max_tokens_fields"] == 600
    v = c.patch("/v1/ai/config", json={"ocr_ai_request": {"top_p": 0.5}}, headers=ADMIN).json()
    assert v["config"]["ocr_ai_request"]["temperature"] == 0.2 and v["config"]["ocr_ai_request"]["seed"] == 42   # merged
    for bad in ({"ocr_ai_request": {"temperature": 9}}, {"message_request": {"languages": ["xx"]}},
                {"message_request": {"nope": 1}}, {"message_request": "x"}):
        r = c.patch("/v1/ai/config", json=bad, headers=ADMIN)
        assert r.status_code == 422, bad
    assert "temperature" in c.patch("/v1/ai/config", json={"ocr_ai_request": {"temperature": 9}}, headers=ADMIN).text
    v = c.patch("/v1/ai/config", json={"message_request": {"languages": ["ar", "en"], "tone": "friendly"}}, headers=ADMIN).json()
    assert v["config"]["message_request"]["languages"] == ["ar", "en"]
    v = c.post("/v1/ai/config/recommended", json={"section": "ocr_ai_request"}, headers=ADMIN).json()
    assert v["config"]["ocr_ai_request"] == v["recommended"]["ocr_ai_request"]
    assert v["config"]["message_request"]["languages"] == ["ar", "en"]                 # the other section stays
    assert c.post("/v1/ai/config/recommended", json={"section": "x"}, headers=ADMIN).status_code == 422
    v = c.patch("/v1/ai/config", json={"message_request": None}, headers=ADMIN).json()
    assert v["config"]["message_request"] == v["recommended"]["message_request"]
    c.delete("/v1/ai/config", headers=ADMIN)


def test_the_fields_request_uses_the_section_settings(loaded, fake_ai):
    c = loaded
    connect(c, fake_ai, fields_enabled=True, fields_require_in_text=False,
            ocr_ai_request={"model": "small-text-model", "temperature": 0.1, "seed": 3, "json_mode": True,
                            "instructions_fields": "Read carefully."})
    FAKE.update(status=200, requests=[], reply={"fields": {"holder_name": {"value": "MARIAM YOUSEF", "confidence": 0.9}}})
    img = cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "AL", "1876543210", "05/30"), 52))
    out = validate(c, img).json()
    assert out["ai_fields"]["filled"] == ["holder_name"]
    body = FAKE["requests"][-1]["body"]
    assert body["model"] == "small-text-model" and body["temperature"] == 0.1 and body["seed"] == 3
    assert body["response_format"] == {"type": "json_object"} and "top_k" not in body and body["max_tokens"] == 600
    assert body["messages"][0] == {"role": "system", "content": "Read carefully."}
    assert "Fields to find:" in body["messages"][1]["content"] and "Read carefully" not in body["messages"][1]["content"]
    c.delete("/v1/ai/config", headers=ADMIN)


def test_card_type_request_uses_its_instructions_and_tokens(loaded, fake_ai):
    c = loaded
    connect(c, fake_ai, fields_enabled=True, ocr_ai_request={"max_tokens_card_type": 64})
    ambiguous(c)
    try:
        FAKE.update(status=200, requests=[], reply={"card_type": "ae.alpha", "confidence": 0.9})
        out = validate(c, cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", "1876543210", "05/30"), 53))).json()
        assert out["card"]["family"] == "ae.alpha" and "AI_CARD_TYPE" in out["reasons"]
        body = FAKE["requests"][0]["body"]
        assert body["messages"][0]["content"] == CARD_TYPE_INSTRUCTIONS and body["max_tokens"] == 64
    finally:
        ambiguous(c, False)
        c.delete("/v1/ai/config", headers=ADMIN)


def test_messages_in_several_languages(loaded, fake_ai):
    c = loaded
    c.delete("/v1/ai/config", headers=ADMIN)
    out = validate(c, blurry()).json()
    assert out["status"] == "REJECT" and out["message_lang"] == "en" and list(out["messages"]) == ["en"]

    set_ai(c, message_request={"languages": ["ar", "en"]})
    out = validate(c, blurry()).json()
    assert out["message_lang"] == "ar" and out["message"].startswith("تعذّر قبول البطاقة") and sorted(out["messages"]) == ["ar", "en"]
    r = c.post("/v1/cards/validate", files={"image": ("p.jpg", blurry(), "image/jpeg")}, data={"message_lang": "en"}).json()
    assert r["message_lang"] == "en" and list(r["messages"]) == ["en"]                 # the caller's language
    r = c.post("/v1/cards/validate?message_lang=EN,ar", files={"image": ("p.jpg", blurry(), "image/jpeg")}).json()
    assert r["message_lang"] == "en" and sorted(r["messages"]) == ["ar", "en"]
    assert c.post("/v1/cards/validate", files={"image": ("p.jpg", blurry(), "image/jpeg")},
                  data={"message_lang": "xx"}).status_code == 422
    # the same request id with another language is not served from the cache
    a1 = c.post("/v1/cards/validate", files={"image": ("p.jpg", blurry(54), "image/jpeg")}, data={"request_id": "lang-1"}).json()
    a2 = c.post("/v1/cards/validate", files={"image": ("p.jpg", blurry(54), "image/jpeg")},
                data={"request_id": "lang-1", "message_lang": "en"}).json()
    assert a1["message_lang"] == "ar" and a2["message_lang"] == "en"

    connect(c, fake_ai, message_enabled=True, message_request={"languages": ["en", "ar", "ur"], "max_chars": 120,
                                                               "tone": "friendly", "temperature": 0.5})
    FAKE.update(status=200, requests=[], reply={"messages": {"en": "Your photo is blurry. Please take a sharper one.",
                                                             "ar": "الصورة غير واضحة. يرجى التقاط صورة أوضح.",
                                                             "ur": "x" * 200}})
    out = validate(c, blurry()).json()
    assert out["message_source"] == "ai" and out["message"] == "Your photo is blurry. Please take a sharper one."
    assert out["messages"]["ar"] == "الصورة غير واضحة. يرجى التقاط صورة أوضح." and "ur" not in out["messages"]   # too long
    body = FAKE["requests"][-1]["body"]
    user = body["messages"][1]["content"]
    assert body["temperature"] == 0.5 and body["top_k"] == 40
    assert "ur (Urdu, written right to left)" in user and "friendly" in user and "At most 120 characters" in user
    FAKE["reply"] = {"messages": {"ar": "الصورة غير واضحة. يرجى التقاط صورة أوضح."}}
    out = validate(c, blurry(55)).json()                                                # English missing: built in
    assert out["message_source"] == "reasons" and out["message"].startswith("The card could not be accepted")
    assert out["messages"]["ar"].startswith("الصورة")
    c.delete("/v1/ai/config", headers=ADMIN)


def test_try_endpoints(loaded, fake_ai):
    c = loaded
    c.delete("/v1/ai/config", headers=ADMIN)
    assert c.post("/v1/ai/try/fields", json={"family": "ae.alpha", "ocr_text": "x"}, headers=ADMIN).status_code == 422
    connect(c, fake_ai)                                                                 # every feature off: Try still works
    text = "ALPHA CLUB\n1876 5432 10\nMARIAM YOUSEF\nEXP 05/30"
    FAKE.update(status=200, requests=[], reply={"fields": {"card_number": {"value": "1876 5432 10", "confidence": 0.95},
                                                           "holder_name": {"value": "MARIAM YOUSEF", "confidence": 0.5}}})
    r = c.post("/v1/ai/try/fields", json={"family": "ae.alpha", "ocr_text": text, "fields": ["card_number", "holder_name"],
                                          "settings": {"temperature": 0.7}}, headers=ADMIN).json()
    rows = {x["name"]: x for x in r["fields"]}
    assert r["status"] == "ok" and rows["card_number"]["used"] and rows["card_number"]["result"] == "1876543210"
    assert not rows["holder_name"]["used"] and rows["holder_name"]["why"] == "low confidence 0.50"
    assert r["request"]["body"]["temperature"] == 0.7 and "MARIAM YOUSEF" in r["request"]["body"]["messages"][1]["content"]
    assert KEY not in str(r["request"]) and r["raw"]
    assert c.get("/v1/ai/config", headers=ADMIN).json()["config"]["ocr_ai_request"]["temperature"] == 0   # not saved
    for bad in ({"family": "xx", "ocr_text": text}, {"family": "ae.alpha"}, {"family": "ae.alpha", "ocr_text": text,
                                                                             "fields": ["nope"]},
                {"family": "ae.alpha", "ocr_text": text, "settings": {"temperature": 7}}):
        assert c.post("/v1/ai/try/fields", json=bad, headers=ADMIN).status_code == 422, bad

    FAKE["reply"] = {"card_type": "ae.alpha", "confidence": 0.9}
    r = c.post("/v1/ai/try/card-type", json={"ocr_text": text}, headers=ADMIN).json()
    assert r["used"] and r["family"] == "ae.alpha" and '"sa.beta"' in r["request"]["body"]["messages"][1]["content"]
    FAKE["reply"] = {"card_type": "xx.made.up", "confidence": 0.99}
    r = c.post("/v1/ai/try/card-type", json={"ocr_text": text}, headers=ADMIN).json()
    assert not r["used"] and r["answered"] == "xx.made.up" and "registered" in r["why"]

    FAKE["reply"] = {"messages": {"en": "Your photo has glare. Please take a new one.", "ar": "يوجد انعكاس على الصورة."}}
    r = c.post("/v1/ai/try/message", json={"reasons": ["GLARE"], "languages": ["en", "ar", "ur"]}, headers=ADMIN).json()
    assert r["message_source"] == "ai" and r["ai"]["used"] == ["en", "ar"] and r["ai"]["rejected"] == {"ur": "missing"}
    assert sorted(r["from_reasons"]) == ["ar", "en"] and r["from_reasons"]["en"].startswith("The card could not be accepted")
    assert c.post("/v1/ai/try/message", json={"reasons": []}, headers=ADMIN).status_code == 422
    FAKE.update(status=500)
    r = c.post("/v1/ai/try/message", json={"reasons": ["GLARE"]}, headers=ADMIN).json()
    assert r["ai"]["status"] == "error" and r["message_source"] == "reasons"
    FAKE.update(status=200)
    c.delete("/v1/ai/config", headers=ADMIN)
