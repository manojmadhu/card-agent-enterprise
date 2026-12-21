"""Custom rules: checked after the pipeline, before the result is stored and returned."""
from __future__ import annotations

import copy
import json
from datetime import date

import pytest
from pydantic import ValidationError

from cardagent.custom_rules import CustomRule, CustomRulesConfig, ParamNames, apply_custom_rules, read_expected
from cardagent.custom_rules.engine import ExpectedError

from . import cards
from .conftest import ADMIN, validate

TODAY = date(2026, 12, 21)
ACCEPTED = {
    "request_id": "r1", "status": "ACCEPT", "reasons": [],
    "card": {"family": "ae.fazaa", "family_name": "Fazaa", "country": "AE", "issuer": "x", "family_confidence": 0.93,
             "variant": "gold", "variant_name": "Fazaa Gold", "variant_confidence": 0.81},
    "fields": {"card_number": {"value": "2210457783", "valid_format": True},
               "holder_name": {"value": "MARIAM YOUSEF", "valid_format": True},
               "expiry_date": {"value": "05/27", "valid_until": "2027-05-31", "valid_format": True}},
}


def run(result=None, expected=None, cfg=None):
    return apply_custom_rules(copy.deepcopy(result or ACCEPTED), cfg or CustomRulesConfig(), expected, today=TODAY)


# ------------------------------------------------------------------ engine
def test_nothing_sent_and_no_admin_rules_leaves_the_result_unchanged():
    assert run() == ACCEPTED


def test_wrong_card_type_rejects_and_keeps_the_pipeline_result():
    out = run(expected={"card_type": "ae.esaad"})
    assert out["status"] == "REJECT" and out["reasons"] == ["INVALID_CARD_TYPE"]
    cr = out["custom_rules"]
    assert cr["changed"] and cr["status"] == "fail"
    assert cr["pipeline"] == {"status": "ACCEPT", "reasons": []}
    assert cr["results"][0]["actual"] == "ae.fazaa" and cr["results"][0]["reason"] == "INVALID_CARD_TYPE"
    assert out["card"] == ACCEPTED["card"] and out["fields"] == ACCEPTED["fields"]     # pipeline output untouched


@pytest.mark.parametrize("value", ["ae.fazaa", "AE.FAZAA", "fazaa", "Fazaa", "ae.esaad, ae.fazaa"])
def test_card_type_matches_id_name_short_id_or_list(value):
    out = run(expected={"card_type": value})
    assert out["status"] == "ACCEPT" and out["custom_rules"]["status"] == "pass" and not out["custom_rules"]["changed"]


def test_card_not_recognised_with_expected_type_is_invalid_card_type():
    unrecognised = {**ACCEPTED, "status": "REVIEW", "reasons": ["UNKNOWN_CARD_TYPE"], "card": None, "fields": {}}
    out = run(unrecognised, expected={"card_type": "ae.fazaa", "variant": "gold"})
    assert out["status"] == "REJECT"
    assert out["reasons"] == ["INVALID_CARD_TYPE", "INVALID_VARIANT", "UNKNOWN_CARD_TYPE"]
    assert out["custom_rules"]["pipeline"] == {"status": "REVIEW", "reasons": ["UNKNOWN_CARD_TYPE"]}


def test_variant_and_fields():
    assert run(expected={"variant": "Fazaa Gold"})["status"] == "ACCEPT"
    assert run(expected={"variant": "silver"})["reasons"] == ["INVALID_VARIANT"]
    ok = run(expected={"fields": {"card_number": "2210 4577-83", "holder_name": "mariam  yousef"}})
    assert ok["status"] == "ACCEPT"
    bad = run(expected={"fields": {"card_number": "2210457784"}})
    assert bad["status"] == "REJECT" and bad["custom_rules"]["results"][0]["detail"] == "not matching: card_number"


def test_rules_never_loosen_the_decision():
    rejected = {**ACCEPTED, "status": "REJECT", "reasons": ["EXPIRED"]}
    assert run(rejected, expected={"card_type": "ae.fazaa"})["status"] == "REJECT"
    review_rule = CustomRulesConfig(rules=[CustomRule(id="t", type="card_type_match", outcome="REVIEW")])
    assert run(rejected, expected={"card_type": "x"}, cfg=review_rule)["status"] == "REJECT"
    out = run(expected={"card_type": "x"}, cfg=review_rule)
    assert out["status"] == "REVIEW" and out["reasons"] == ["INVALID_CARD_TYPE"]


def test_admin_rules():
    cfg = CustomRulesConfig(rules=[
        CustomRule(id="num", type="field_regex", field="card_number", pattern=r"22\d{8}", families=["ae.fazaa"]),
        CustomRule(id="other", type="field_regex", field="card_number", pattern="9.*", families=["ae.other"]),
        CustomRule(id="conf", type="min_confidence", target="variant", min=0.8),
        CustomRule(id="exp", type="expiry_min_days", field="expiry_date", days=30),
        CustomRule(id="in", type="field_in", field="holder_name", values=["Mariam Yousef", "Omar Khalid"]),
        CustomRule(id="req", type="field_required", field="holder_name"),
        CustomRule(id="off", type="field_equals", field="holder_name", value="NOBODY", enabled=False),
    ])
    out = run(cfg=cfg)
    assert out["status"] == "ACCEPT"
    assert [c["rule"] for c in out["custom_rules"]["results"]] == ["num", "conf", "exp", "in", "req"]   # 'other' n/a
    strict = CustomRulesConfig(rules=[CustomRule(id="exp", type="expiry_min_days", field="expiry_date", days=400,
                                                 outcome="REVIEW", reason="EXPIRES_SOON")])
    out = run(cfg=strict)
    assert out["status"] == "REVIEW" and out["reasons"] == ["EXPIRES_SOON"]
    assert out["custom_rules"]["results"][0]["detail"] == "161 days left"


def test_switched_off_ignores_everything():
    assert run(expected={"card_type": "x"}, cfg=CustomRulesConfig(enabled=False)) == ACCEPTED


def test_expectations_are_read_under_the_configured_names():
    cfg = CustomRulesConfig(params=ParamNames(card_type="card_type", variant="variant", fields="fields"))
    assert read_expected({"card_type": "ae.fazaa", "variant": " gold ", "expected_card_type": "ignored"}, cfg) == \
        {"card_type": "ae.fazaa", "variant": "gold"}
    assert read_expected({"fields": '{"card_number": 2210457783}'}, cfg) == {"fields": {"card_number": "2210457783"}}
    for bad in ("not json", "[1]", "{}", '{"a": {"b": 1}}'):
        with pytest.raises(ExpectedError):
            read_expected({"fields": bad}, cfg)


def test_config_validation():
    for bad in ({"card_type": "image"}, {"card_type": "x", "variant": "x"}, {"card_type": "has space"}):
        with pytest.raises(ValidationError):
            ParamNames(**bad)
    with pytest.raises(ValidationError):
        CustomRule(id="r", type="field_regex", field="x", pattern="([")
    with pytest.raises(ValidationError):
        CustomRule(id="r", type="field_equals", field="x")
    with pytest.raises(ValidationError):
        CustomRule(id="r", type="card_type_match", reason="lower case")
    with pytest.raises(ValidationError):
        CustomRulesConfig(rules=[CustomRule(id="a", type="card_type_match")] * 2)


# ------------------------------------------------------------------ API
def alpha_photo(seed=9, number="1876543210"):
    return cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", number, "05/30"), seed))


def test_validate_with_expectations(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    img = alpha_photo()
    plain = validate(c, img).json()
    assert plain["status"] == "ACCEPT" and plain["custom_rules"] is None                 # nothing sent: as before

    ok = c.post("/v1/cards/validate", files={"image": ("p.jpg", img, "image/jpeg")},
                data={"expected_card_type": "Alpha Club", "expected_variant": "blue"}).json()
    assert ok["status"] == "ACCEPT" and ok["custom_rules"]["status"] == "pass"

    bad = c.post("/v1/cards/validate", files={"image": ("p.jpg", img, "image/jpeg")},
                 data={"expected_card_type": "sa.beta"}).json()
    assert bad["status"] == "REJECT" and bad["reasons"][0] == "INVALID_CARD_TYPE"
    assert bad["custom_rules"]["pipeline"]["status"] == "ACCEPT" and bad["card"]["family"] == "ae.alpha"
    run = c.get(f"/v1/runs/{bad['run_id']}", headers=ADMIN).json()
    assert run["status"] == "REJECT" and run["result"]["custom_rules"]["changed"]       # history: final decision

    q = validate(c, img, expected_card_type="sa.beta").json()                         # query parameter works too
    assert q["status"] == "REJECT"
    assert c.post("/v1/cards/validate", files={"image": ("p.jpg", img, "image/jpeg")},
                  data={"expected_fields": "not json"}).status_code == 422


def test_same_request_id_with_other_expectations_is_not_served_from_cache(loaded):
    c = loaded
    img = alpha_photo(seed=12)
    a = c.post("/v1/cards/validate", files={"image": ("p.jpg", img, "image/jpeg")}, data={"request_id": "same-1"}).json()
    b = c.post("/v1/cards/validate", files={"image": ("p.jpg", img, "image/jpeg")},
               data={"request_id": "same-1", "expected_card_type": "sa.beta"}).json()
    assert a["status"] == "ACCEPT" and b["status"] == "REJECT"


def test_rename_parameters_and_manage_rules(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    assert c.get("/v1/rules/custom").status_code == 401
    v = c.patch("/v1/rules/custom", json={"params": {"card_type": "card_type", "variant": "variant"}}, headers=ADMIN)
    assert v.status_code == 200 and v.json()["config"]["params"] == \
        {"card_type": "card_type", "variant": "variant", "fields": "expected_fields"}
    assert c.patch("/v1/rules/custom", json={"params": {"card_type": "image"}}, headers=ADMIN).status_code == 422
    img = alpha_photo(seed=14)
    send = lambda data: c.post("/v1/cards/validate", files={"image": ("p.jpg", img, "image/jpeg")}, data=data).json()  # noqa: E731
    assert send({"card_type": "sa.beta"})["status"] == "REJECT"
    assert send({"expected_card_type": "sa.beta"})["status"] == "ACCEPT"            # the old name is no longer read

    rule = {"id": "alpha-numbers", "name": "Alpha numbers start with 2", "type": "field_regex", "families": ["ae.alpha"],
            "field": "card_number", "pattern": r"2\d{9}", "outcome": "REVIEW", "reason": "INVALID_CARD_NUMBER"}
    assert c.post("/v1/rules/custom/rules", json=rule, headers=ADMIN).status_code == 201
    assert c.post("/v1/rules/custom/rules", json=rule, headers=ADMIN).status_code == 409
    out = send({})
    assert out["status"] == "REVIEW" and out["reasons"] == ["INVALID_CARD_NUMBER"]

    t = c.post("/v1/rules/custom/test", json={"run_id": out["run_id"], "expected": {"card_type": "sa.beta"}},
               headers=ADMIN).json()
    assert t["status"] == "REJECT" and t["pipeline"]["status"] == "ACCEPT"
    assert t["reasons"][:2] == ["INVALID_CARD_TYPE", "INVALID_CARD_NUMBER"]
    changed = {**rule, "pattern": r"1\d{9}"}
    assert c.put("/v1/rules/custom/rules/alpha-numbers", json=changed, headers=ADMIN).status_code == 200
    assert send({})["status"] == "ACCEPT"
    assert c.delete("/v1/rules/custom/rules/alpha-numbers", headers=ADMIN).status_code == 200
    assert c.delete("/v1/rules/custom/rules/alpha-numbers", headers=ADMIN).status_code == 404
    bad = {**rule, "pattern": "(["}
    r = c.post("/v1/rules/custom/rules", json=bad, headers=ADMIN)
    assert r.status_code == 422 and "invalid pattern" in r.text
    d = c.delete("/v1/rules/custom", headers=ADMIN).json()
    assert d["config"]["params"]["card_type"] == "expected_card_type" and len(d["config"]["rules"]) == 3


def test_stream_result_carries_the_custom_rules(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    r = c.post("/v1/cards/validate/stream", files={"image": ("p.jpg", alpha_photo(seed=16), "image/jpeg")},
               data={"expected_card_type": "sa.beta"})
    events = [e for e in r.text.split("\n\n") if e.startswith("event: result")]
    snap = json.loads(events[0].split("data: ", 1)[1])
    assert snap["result"]["status"] == "REJECT" and snap["result"]["custom_rules"]["pipeline"]["status"] == "ACCEPT"
    decision = next(s for s in snap["steps"] if s["id"] == "decision")
    assert decision["status"] == "fail"
