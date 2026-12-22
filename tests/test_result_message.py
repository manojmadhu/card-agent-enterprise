"""The result message for every result with reasons (REJECT, REVIEW, an ACCEPT with a note), worded for
its status; no reasons, no message."""
from __future__ import annotations

from cardagent.ai.messages import build_messages, explain, from_reasons

from .conftest import ADMIN, validate
from .test_ai import FAKE, ambiguous, fake_ai  # noqa: F401 - fake_ai is a fixture
from .test_ai_fields import connect, good


def test_wording_by_status():
    assert from_reasons(["CARD_EXPIRED"], status="REJECT") == "The card could not be accepted: the card has expired."
    assert from_reasons(["AMBIGUOUS_CARD_TYPE"], status="REVIEW") == (
        "The card needs a manual check: the card programme could not be identified with certainty. "
        "Our team will check it and you will be informed of the result.")
    assert from_reasons(["AMBIGUOUS_CARD_TYPE"], status="REVIEW", next_step=False) == (
        "The card needs a manual check: the card programme could not be identified with certainty.")
    assert from_reasons(["AMBIGUOUS_CARD_TYPE"], lang="ar", status="REVIEW").startswith(
        "تحتاج البطاقة إلى مراجعة يدوية: تعذّر تحديد برنامج البطاقة بشكل مؤكد.")
    assert from_reasons(["SOME_NOTE"], status="ACCEPT") == "The card was accepted, with a note: some note."


def test_ai_notes_read_as_details_to_confirm_except_in_a_reject():
    assert explain(["AI_CARD_TYPE", "AI_FIELDS"], status="REVIEW") == ["some card details need to be confirmed"]
    assert explain(["AI_CARD_TYPE", "CARD_EXPIRED"], status="REJECT") == ["the card has expired"]
    assert from_reasons(["AI_CARD_TYPE"], status="REVIEW").startswith(
        "The card needs a manual check: some card details need to be confirmed.")
    out = build_messages({"status": "REVIEW", "reasons": ["LOW_CONFIDENCE:card_number"]})
    assert out["message"].startswith("The card needs a manual check: the card number could not be read clearly")
    assert out["message_source"] == "reasons" and out["ai"]["called"] is False


def test_review_results_have_a_message(loaded, fake_ai):
    c = loaded
    c.delete("/v1/ai/config", headers=ADMIN)
    assert validate(c, good(seed=40)).json()["message"] is None                   # ACCEPT, no reasons
    ambiguous(c)
    try:
        out = validate(c, good(seed=36)).json()
        assert out["status"] == "REVIEW" and out["reasons"] == ["AMBIGUOUS_CARD_TYPE"]
        assert out["message"].startswith("The card needs a manual check: the card programme could not be identified")
        assert out["message_source"] == "reasons" and out["message_lang"] == "en" and list(out["messages"]) == ["en"]

        connect(c, fake_ai, message_enabled=True)                                 # the AI writes it, told the status
        FAKE.update(status=200, requests=[], reply={"messages": {"en": "Your card will be checked by our team shortly."}})
        out = validate(c, good(seed=36), message_lang="en,ar").json()
        assert out["status"] == "REVIEW" and out["message_source"] == "ai"
        assert out["message"] == "Your card will be checked by our team shortly."
        assert out["messages"]["ar"].startswith("تحتاج البطاقة إلى مراجعة يدوية")   # built in where the AI did not answer
        prompt = FAKE["requests"][-1]["body"]["messages"][-1]["content"]
        assert prompt.startswith("Decision: REVIEW (the card was not accepted automatically; a person will check it)")
        assert "AMBIGUOUS_CARD_TYPE" in prompt
        system = FAKE["requests"][-1]["body"]["messages"][0]["content"]
        assert "manual check" in system
    finally:
        ambiguous(c, False)
        c.delete("/v1/ai/config", headers=ADMIN)


def test_review_by_a_custom_rule_has_its_message(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    r = {"id": "alpha-numbers", "name": "Alpha numbers start with 2", "scope": "ae.alpha", "target": "field",
         "field": "card_number", "operator": "matches", "compare": "value", "value": r"2\d{9}", "outcome": "REVIEW",
         "message": "The card number must start with 2"}
    assert c.post("/v1/rules/custom/rules", json=r, headers=ADMIN).status_code == 201
    try:
        out = validate(c, good(seed=41)).json()
        assert out["status"] == "REVIEW" and out["reasons"] == ["INVALID_CARD_NUMBER"]
        assert out["message"].startswith("The card needs a manual check: the card number must start with 2.")
    finally:
        c.delete("/v1/rules/custom", headers=ADMIN)


def test_try_message_takes_the_status(loaded, fake_ai):
    c = loaded
    connect(c, fake_ai, message_enabled=True)
    try:
        FAKE.update(status=200, requests=[], reply={"messages": {"en": "We will check your card and let you know."}})
        r = c.post("/v1/ai/try/message", json={"reasons": ["AI_CARD_TYPE"], "status": "REVIEW"}, headers=ADMIN).json()
        assert r["status"] == "REVIEW" and r["message_source"] == "ai"
        assert r["from_reasons"]["en"].startswith("The card needs a manual check: some card details need to be confirmed")
        assert r["request"]["body"]["messages"][-1]["content"].startswith("Decision: REVIEW")
        r = c.post("/v1/ai/try/message", json={"reasons": ["GLARE"]}, headers=ADMIN).json()   # default REJECT
        assert r["status"] == "REJECT" and r["from_reasons"]["en"].startswith("The card could not be accepted")
        assert c.post("/v1/ai/try/message", json={"reasons": ["GLARE"], "status": "MAYBE"},
                      headers=ADMIN).status_code == 422
    finally:
        c.delete("/v1/ai/config", headers=ADMIN)
