"""Custom rules: checked after the pipeline, before the result is stored and returned.
Rules are shared (scope "all") or belong to one programme; parameters are defined by the admin."""
from __future__ import annotations

import copy
import json
from datetime import date

import pytest
from pydantic import ValidationError

from cardagent.custom_rules import (CustomRule, CustomRulesConfig, ProgrammeSettings, RequestParameter,
                                    apply_custom_rules, read_expected)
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
UNRECOGNISED = {**ACCEPTED, "status": "REVIEW", "reasons": ["UNKNOWN_CARD_TYPE"], "card": None, "fields": {}}


def run(result=None, expected=None, cfg=None):
    return apply_custom_rules(copy.deepcopy(result or ACCEPTED), cfg or CustomRulesConfig(), expected, today=TODAY)


def rule(**kw):
    return CustomRule(**{"id": "r", "target": "field", "field": "card_number", "operator": "equals",
                         "compare": "value", "value": "x", **kw})


def cfg_with(*rules, parameters=None, programmes=None):
    return CustomRulesConfig(parameters=parameters or [], rules=list(rules), programmes=programmes or {})


# ------------------------------------------------------------------ the default (shared) rules
def test_nothing_sent_leaves_the_result_unchanged():
    assert run() == ACCEPTED


def test_wrong_card_type_rejects_and_keeps_the_pipeline_result():
    out = run(expected={"expected_card_type": "ae.esaad"})
    assert out["status"] == "REJECT" and out["reasons"] == ["INVALID_CARD_TYPE"]
    cr = out["custom_rules"]
    assert cr["changed"] and cr["status"] == "fail" and cr["pipeline"] == {"status": "ACCEPT", "reasons": []}
    assert cr["programme"] == "ae.fazaa" and cr["programme_rules"] is True
    r = cr["results"][0]
    assert (r["rule"], r["scope"], r["target"], r["operator"]) == ("card_type_match", "all", "programme", "equals")
    assert r["actual"] == "ae.fazaa" and r["reason"] == "INVALID_CARD_TYPE"
    assert out["card"] == ACCEPTED["card"] and out["fields"] == ACCEPTED["fields"]     # pipeline output untouched


@pytest.mark.parametrize("value", ["ae.fazaa", "AE.FAZAA", "fazaa", "Fazaa", "ae.esaad, ae.fazaa"])
def test_card_type_matches_id_name_short_id_or_list(value):
    out = run(expected={"expected_card_type": value})
    assert out["status"] == "ACCEPT" and out["custom_rules"]["status"] == "pass" and not out["custom_rules"]["changed"]


def test_card_not_recognised_fails_the_shared_checks_that_were_sent():
    out = run(UNRECOGNISED, expected={"expected_card_type": "ae.fazaa", "expected_variant": "gold"})
    assert out["status"] == "REJECT"
    assert out["reasons"] == ["INVALID_CARD_TYPE", "INVALID_VARIANT", "UNKNOWN_CARD_TYPE"]
    assert out["custom_rules"]["programme"] is None and out["custom_rules"]["programme_rules"] is False
    assert out["custom_rules"]["results"][0]["detail"] == "no card recognised"


def test_variant_and_fields():
    assert run(expected={"expected_variant": "Fazaa Gold"})["status"] == "ACCEPT"
    assert run(expected={"expected_variant": "silver"})["reasons"] == ["INVALID_VARIANT"]
    ok = run(expected={"expected_fields": {"card_number": "2210 4577-83", "holder_name": "mariam  yousef"}})
    assert ok["status"] == "ACCEPT"
    bad = run(expected={"expected_fields": {"card_number": "2210457784"}})
    assert bad["status"] == "REJECT" and bad["custom_rules"]["results"][0]["detail"] == "not matching: card_number"


def test_rules_never_loosen_the_decision():
    rejected = {**ACCEPTED, "status": "REJECT", "reasons": ["EXPIRED"]}
    assert run(rejected, expected={"expected_card_type": "ae.fazaa"})["status"] == "REJECT"
    review = CustomRulesConfig(rules=[CustomRule(id="t", target="programme", parameter="expected_card_type",
                                                 outcome="REVIEW")])
    assert run(rejected, expected={"expected_card_type": "x"}, cfg=review)["status"] == "REJECT"
    out = run(expected={"expected_card_type": "x"}, cfg=review)
    assert out["status"] == "REVIEW" and out["reasons"] == ["INVALID_CARD_TYPE"]


def test_switched_off_ignores_everything():
    off = CustomRulesConfig(enabled=False)
    assert run(expected={"expected_card_type": "x"}, cfg=off) == ACCEPTED
    assert read_expected({"expected_card_type": "x"}, off) == {}


# ------------------------------------------------------------------ programmes
FAZAA_ONLY = rule(id="gold-numbers", scope="ae.fazaa", operator="starts_with", value="23", reason="INVALID_CARD_NUMBER")
ESAAD_ONLY = rule(id="esaad-numbers", scope="ae.esaad", operator="starts_with", value="99")


def test_a_programme_rule_runs_only_for_its_programme():
    cfg = cfg_with(FAZAA_ONLY, ESAAD_ONLY)
    out = run(cfg=cfg)
    assert out["status"] == "REJECT" and [r["rule"] for r in out["custom_rules"]["results"]] == ["gold-numbers"]
    assert out["custom_rules"]["results"][0]["scope"] == "ae.fazaa"
    other = {**ACCEPTED, "card": {**ACCEPTED["card"], "family": "ae.esaad", "family_name": "Esaad"}}
    assert [r["rule"] for r in run(other, cfg=cfg)["custom_rules"]["results"]] == ["esaad-numbers"]
    assert run(UNRECOGNISED, cfg=cfg) == UNRECOGNISED                     # no card: shared rules only (none here)


def test_shared_rules_run_first_then_the_programme_rules():
    shared = rule(id="shared", operator="is_read", field="holder_name")
    out = run(cfg=cfg_with(FAZAA_ONLY, shared))
    assert [r["rule"] for r in out["custom_rules"]["results"]] == ["shared", "gold-numbers"]


def test_programme_rules_switched_off():
    cfg = cfg_with(FAZAA_ONLY, programmes={"ae.fazaa": ProgrammeSettings(enabled=False)})
    assert run(cfg=cfg) == ACCEPTED
    out = run(expected={"expected_card_type": "ae.fazaa"}, cfg=cfg.model_copy(update={"rules": [
        *CustomRulesConfig().rules, FAZAA_ONLY]}))
    assert out["status"] == "ACCEPT" and out["custom_rules"]["programme_rules"] is False


def test_a_shared_rule_switched_off_for_one_programme():
    shared = rule(id="shared", operator="starts_with", value="9")
    cfg = cfg_with(shared, programmes={"ae.fazaa": ProgrammeSettings(shared_off=["shared"])})
    assert run(cfg=cfg) == ACCEPTED
    other = {**ACCEPTED, "card": {**ACCEPTED["card"], "family": "ae.esaad"}}
    assert run(other, cfg=cfg)["status"] == "REJECT"
    assert cfg.rules_for("ae.fazaa") == [] and [r.id for r in cfg.rules_for(None)] == ["shared"]


def test_shared_off_only_keeps_shared_rule_ids():
    cfg = cfg_with(FAZAA_ONLY, rule(id="shared"),
                   programmes={"ae.fazaa": ProgrammeSettings(shared_off=["shared", "gold-numbers", "nope"])})
    assert cfg.programmes["ae.fazaa"].shared_off == ["shared"]


# ------------------------------------------------------------------ operators
@pytest.mark.parametrize("kw,passed", [
    ({"operator": "equals", "value": "2210-4577 83"}, True),
    ({"operator": "starts_with", "value": "221"}, True),
    ({"operator": "contains", "value": "4577"}, True),
    ({"operator": "matches", "value": r"22\d{8}"}, True),
    ({"operator": "matches", "value": r"23\d{8}"}, False),
    ({"operator": "one_of", "value": "111, 2210457783"}, True),
    ({"field": "holder_name", "operator": "is_read"}, True),
    ({"field": "member_no", "operator": "is_read"}, False),
    ({"field": "expiry_date", "operator": "on_or_after", "value": "today+30"}, True),
    ({"field": "expiry_date", "operator": "on_or_after", "value": "2027-06-01"}, False),
    ({"field": "expiry_date", "operator": "on_or_before", "value": "2027-05-31"}, True),
    ({"target": "family_confidence", "field": None, "operator": "at_least", "value": "0.9"}, True),
    ({"target": "variant_confidence", "field": None, "operator": "at_least", "value": "0.9"}, False),
    ({"target": "variant_confidence", "field": None, "operator": "at_most", "value": "0.9"}, True),
    ({"target": "country", "field": None, "operator": "one_of", "value": "AE, SA"}, True),
    ({"target": "issuer", "field": None, "operator": "equals", "value": "y"}, False),
    ({"target": "variant", "field": None, "operator": "equals", "value": "silver, gold"}, True),
])
def test_operators(kw, passed):
    out = run(cfg=cfg_with(rule(**kw)))
    assert out["custom_rules"]["results"][0]["passed"] is passed


def test_default_reasons_follow_the_target():
    assert rule().reason == "INVALID_CARD_NUMBER"
    assert rule(field="expiry_date", operator="on_or_after", value="today").reason == "INVALID_DATE"
    assert rule(operator="is_read").reason == "FIELD_MISSING"
    assert CustomRule(id="p", target="programme", parameter="p").reason == "INVALID_CARD_TYPE"
    assert CustomRule(id="c", target="family_confidence", operator="at_least", compare="value", value="0.5").reason \
        == "LOW_CONFIDENCE"


def test_parameter_not_sent_skips_or_fails():
    p = [RequestParameter(name="member_name", type="text")]
    skip = rule(field="holder_name", compare="parameter", parameter="member_name", value=None)
    assert run(cfg=cfg_with(skip, parameters=p)) == ACCEPTED
    fail = skip.model_copy(update={"if_missing": "fail"})
    out = run(cfg=cfg_with(fail, parameters=p))
    assert out["status"] == "REJECT" and out["custom_rules"]["results"][0]["detail"] == "member_name was not sent"
    assert run(expected={"member_name": "Mariam Yousef"}, cfg=cfg_with(skip, parameters=p))["status"] == "ACCEPT"


def test_value_unavailable_fails_or_skips():
    fail = rule(field="member_no", operator="equals", value="1")
    assert run(cfg=cfg_with(fail))["custom_rules"]["results"][0]["detail"] == "member_no was not read"
    skip = fail.model_copy(update={"if_unavailable": "skip"})
    assert run(cfg=cfg_with(skip)) == ACCEPTED
    assert run(UNRECOGNISED, cfg=cfg_with(skip)) == UNRECOGNISED


def test_number_and_date_parameters():
    params = [RequestParameter(name="min_conf", type="number"), RequestParameter(name="valid_on", type="date")]
    rules = [CustomRule(id="conf", target="variant_confidence", operator="at_least", parameter="min_conf"),
             CustomRule(id="exp", target="field", field="expiry_date", operator="on_or_after", parameter="valid_on")]
    cfg = cfg_with(*rules, parameters=params)
    exp = read_expected({"min_conf": "0.8", "valid_on": "2027-05-01"}, cfg)
    assert exp == {"min_conf": 0.8, "valid_on": "2027-05-01"}
    assert run(expected=exp, cfg=cfg)["status"] == "ACCEPT"
    assert run(expected={"min_conf": 0.9, "valid_on": "2027-06-01"}, cfg=cfg)["reasons"] == \
        ["LOW_CONFIDENCE", "INVALID_DATE"]


# ------------------------------------------------------------------ parameters
def test_parameters_are_read_by_type():
    cfg = CustomRulesConfig(parameters=[
        RequestParameter(name="programmes", type="list"), RequestParameter(name="limit", type="number"),
        RequestParameter(name="on", type="date"), RequestParameter(name="fields", type="json"),
        RequestParameter(name="name", type="text")], rules=[])
    got = read_expected({"programmes": "ae.fazaa, ae.esaad", "limit": "3", "on": "2027-01-02",
                         "fields": '{"card_number": 2210457783}', "name": " Mariam ", "other": "x"}, cfg)
    assert got == {"programmes": ["ae.fazaa", "ae.esaad"], "limit": 3.0, "on": "2027-01-02",
                   "fields": {"card_number": "2210457783"}, "name": "Mariam"}
    for bad in ({"limit": "x"}, {"on": "02/01/2027"}, {"fields": "[1]"}, {"fields": "nope"}, {"programmes": " , "}):
        with pytest.raises(ExpectedError):
            read_expected(bad, cfg)


def test_a_required_parameter_must_be_sent():
    cfg = CustomRulesConfig(parameters=[RequestParameter(name="member_name", required=True)], rules=[])
    with pytest.raises(ExpectedError, match="member_name is required"):
        read_expected({}, cfg)
    assert read_expected({"member_name": "A"}, cfg) == {"member_name": "A"}


def test_config_validation():
    with pytest.raises(ValidationError, match="already used"):
        RequestParameter(name="image")
    with pytest.raises(ValidationError):
        RequestParameter(name="Bad Name")
    with pytest.raises(ValidationError, match="cannot be used"):
        rule(target="programme", field=None, operator="at_least")
    with pytest.raises(ValidationError, match="invalid pattern"):
        rule(operator="matches", value="([")
    with pytest.raises(ValidationError, match="parameter"):
        rule(operator="matches", compare="parameter", parameter="p", value=None)
    with pytest.raises(ValidationError):
        rule(field="expiry_date", operator="on_or_after", value="next week")
    with pytest.raises(ValidationError, match="no request parameter"):
        cfg_with(rule(compare="parameter", parameter="missing", value=None))
    with pytest.raises(ValidationError, match="JSON parameter"):
        cfg_with(CustomRule(id="f", target="fields", parameter="p"), parameters=[RequestParameter(name="p")])
    with pytest.raises(ValidationError, match="(?i)duplicate|twice|unique|already"):
        cfg_with(rule(id="a"), rule(id="a"))
    # a switched-off rule may point at a parameter that is gone (deleting a parameter does that)
    cfg_with(rule(compare="parameter", parameter="gone", value=None, enabled=False))


def test_first_format_is_converted():
    v1 = {"enabled": True, "params": {"card_type": "card_type"}, "rules": [
        {"id": "card_type_match", "type": "card_type_match"},
        {"id": "gold", "type": "field_regex", "field": "card_number", "pattern": r"22\d{8}",
         "families": ["ae.fazaa", "ae.esaad"], "outcome": "REVIEW", "reason": "INVALID_CARD_NUMBER"},
        {"id": "exp", "type": "expiry_min_days", "field": "expiry_date", "days": 30},
        {"id": "conf", "type": "min_confidence", "target": "variant", "min": 0.7}]}
    cfg = CustomRulesConfig.model_validate(v1)
    assert [p.name for p in cfg.parameters] == ["card_type", "expected_variant", "expected_fields"]
    got = {r.id: (r.scope, r.target, r.operator, r.parameter or r.value) for r in cfg.rules}
    assert got["card_type_match"] == ("all", "programme", "equals", "card_type")
    assert got["gold-fazaa"] == ("ae.fazaa", "field", "matches", r"22\d{8}") and "gold-esaad" in got
    assert got["exp"] == ("all", "field", "on_or_after", "today+30")
    assert got["conf"][1:] == ("variant_confidence", "at_least", "0.7")
    assert run(expected={"card_type": "ae.esaad"}, cfg=cfg)["reasons"][0] == "INVALID_CARD_TYPE"


# ------------------------------------------------------------------ API
def alpha_photo(seed=9, number="1876543210"):
    return cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", number, "05/30"), seed))


def send(c, img, data=None):
    return c.post("/v1/cards/validate", files={"image": ("p.jpg", img, "image/jpeg")}, data=data or {}).json()


def test_validate_with_parameters(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    img = alpha_photo()
    plain = validate(c, img).json()
    assert plain["status"] == "ACCEPT" and plain["custom_rules"] is None                 # nothing sent: as before

    ok = send(c, img, {"expected_card_type": "Alpha Club", "expected_variant": "blue"})
    assert ok["status"] == "ACCEPT" and ok["custom_rules"]["status"] == "pass"
    assert ok["custom_rules"]["programme"] == "ae.alpha"

    bad = send(c, img, {"expected_card_type": "sa.beta"})
    assert bad["status"] == "REJECT" and bad["reasons"][0] == "INVALID_CARD_TYPE"
    assert bad["custom_rules"]["pipeline"]["status"] == "ACCEPT" and bad["card"]["family"] == "ae.alpha"
    assert bad["custom_rules"]["results"][0]["scope"] == "all"
    run_ = c.get(f"/v1/runs/{bad['run_id']}", headers=ADMIN).json()
    assert run_["status"] == "REJECT" and run_["result"]["custom_rules"]["changed"]      # history: final decision

    assert validate(c, img, expected_card_type="sa.beta").json()["status"] == "REJECT"    # query parameter too
    r = c.post("/v1/cards/validate", files={"image": ("p.jpg", img, "image/jpeg")}, data={"expected_fields": "not json"})
    assert r.status_code == 422


def test_same_request_id_with_other_parameters_is_not_served_from_cache(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    img = alpha_photo(seed=12)
    a = send(c, img, {"request_id": "same-1"})
    b = send(c, img, {"request_id": "same-1", "expected_card_type": "sa.beta"})
    assert a["status"] == "ACCEPT" and b["status"] == "REJECT"


def test_get_lists_programmes_and_options(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    assert c.get("/v1/rules/custom").status_code == 401
    v = c.get("/v1/rules/custom", headers=ADMIN).json()
    assert [p["name"] for p in v["config"]["parameters"]] == ["expected_card_type", "expected_variant", "expected_fields"]
    alpha = next(p for p in v["programmes"] if p["family"] == "ae.alpha")
    assert alpha["enabled"] and alpha["own_rules"] == 0 and alpha["shared_rules_on"] == 3
    assert "card_number" in alpha["fields"]
    assert v["options"]["operators"]["field"][0] == "equals" and "image" in v["options"]["reserved_params"]
    assert v["parameter_usage"]["expected_card_type"][0]["rule"] == "card_type_match"


def test_parameters_add_rename_delete(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    p = {"name": "member_name", "label": "Member name", "type": "text", "example": "MARIAM YOUSEF"}
    assert c.post("/v1/rules/custom/parameters", json=p, headers=ADMIN).status_code == 201
    assert c.post("/v1/rules/custom/parameters", json=p, headers=ADMIN).status_code == 409
    assert c.post("/v1/rules/custom/parameters", json={**p, "name": "front"}, headers=ADMIN).status_code == 422
    r = {"id": "member", "scope": "ae.alpha", "target": "field", "field": "holder_name", "operator": "equals",
         "parameter": "member_name", "if_missing": "fail"}
    assert c.post("/v1/rules/custom/rules", json=r, headers=ADMIN).status_code == 201
    img = alpha_photo(seed=13)
    assert send(c, img, {"member_name": "Mariam Yousef"})["status"] == "ACCEPT"
    missing = send(c, img)
    assert missing["status"] == "REJECT" and missing["reasons"] == ["INVALID_HOLDER_NAME"]

    v = c.put("/v1/rules/custom/parameters/member_name", json={**p, "name": "holder"}, headers=ADMIN).json()
    assert next(x for x in v["config"]["rules"] if x["id"] == "member")["parameter"] == "holder"
    assert send(c, img, {"holder": "Mariam Yousef"})["status"] == "ACCEPT"
    assert c.put("/v1/rules/custom/parameters/nope", json=p, headers=ADMIN).status_code == 404

    d = c.delete("/v1/rules/custom/parameters/holder", headers=ADMIN).json()
    assert d["rules_switched_off"] == ["member"]
    assert next(x for x in d["config"]["rules"] if x["id"] == "member")["enabled"] is False
    assert send(c, img)["status"] == "ACCEPT"
    req = c.post("/v1/rules/custom/parameters", json={"name": "branch", "required": True}, headers=ADMIN)
    assert req.status_code == 201
    assert c.post("/v1/cards/validate", files={"image": ("p.jpg", img, "image/jpeg")}).status_code == 422


def test_programme_rules_through_the_api(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    r = {"id": "alpha-numbers", "name": "Alpha numbers start with 2", "scope": "ae.alpha", "target": "field",
         "field": "card_number", "operator": "matches", "compare": "value", "value": r"2\d{9}", "outcome": "REVIEW"}
    assert c.post("/v1/rules/custom/rules", json={**r, "scope": "xx.none"}, headers=ADMIN).status_code == 422
    assert c.post("/v1/rules/custom/rules", json=r, headers=ADMIN).status_code == 201
    assert c.post("/v1/rules/custom/rules", json=r, headers=ADMIN).status_code == 409
    img = alpha_photo(seed=14)
    out = send(c, img)
    assert out["status"] == "REVIEW" and out["reasons"] == ["INVALID_CARD_NUMBER"]
    assert out["custom_rules"]["results"][0]["scope"] == "ae.alpha"

    # the programme's own rules off
    assert c.put("/v1/rules/custom/programmes/ae.alpha", json={"enabled": False}, headers=ADMIN).status_code == 200
    assert send(c, img)["status"] == "ACCEPT"
    # back on, and a shared rule off for this programme only
    assert c.put("/v1/rules/custom/programmes/ae.alpha", json={"enabled": True, "shared_off": ["card_type_match"]},
                 headers=ADMIN).status_code == 200
    assert send(c, img, {"expected_card_type": "sa.beta"})["status"] == "REVIEW"        # card type check skipped
    assert c.put("/v1/rules/custom/programmes/ae.alpha", json={"shared_off": ["alpha-numbers"]},
                 headers=ADMIN).status_code == 422
    assert c.put("/v1/rules/custom/programmes/xx.none", json={}, headers=ADMIN).status_code == 404
    v = c.get("/v1/rules/custom", headers=ADMIN).json()
    alpha = next(p for p in v["programmes"] if p["family"] == "ae.alpha")
    assert alpha["own_rules"] == 1 and alpha["shared_rules_on"] == 2

    t = c.post("/v1/rules/custom/test", json={"run_id": out["run_id"], "expected": {"expected_card_type": "sa.beta"}},
               headers=ADMIN).json()
    assert t["status"] == "REVIEW" and t["pipeline"]["status"] == "ACCEPT" and t["programme"] == "ae.alpha"
    c.put("/v1/rules/custom/programmes/ae.alpha", json={}, headers=ADMIN)
    t = c.post("/v1/rules/custom/test", json={"run_id": out["run_id"], "expected": {"expected_card_type": "sa.beta"}},
               headers=ADMIN).json()
    assert t["status"] == "REJECT" and t["reasons"][:2] == ["INVALID_CARD_TYPE", "INVALID_CARD_NUMBER"]

    # moved to shared, then deleted
    assert c.put("/v1/rules/custom/rules/alpha-numbers", json={**r, "value": r"1\d{9}"}, headers=ADMIN).status_code == 200
    assert send(c, img)["status"] == "ACCEPT"
    assert c.delete("/v1/rules/custom/rules/alpha-numbers", headers=ADMIN).status_code == 200
    assert c.delete("/v1/rules/custom/rules/alpha-numbers", headers=ADMIN).status_code == 404
    bad = c.post("/v1/rules/custom/rules", json={**r, "value": "(["}, headers=ADMIN)
    assert bad.status_code == 422 and "invalid pattern" in bad.text


def test_copy_rules_between_programmes(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    r = {"id": "nums", "scope": "ae.alpha", "target": "field", "field": "card_number", "operator": "starts_with",
         "compare": "value", "value": "9"}
    c.post("/v1/rules/custom/rules", json=r, headers=ADMIN)
    v = c.post("/v1/rules/custom/rules/copy", json={"from": "ae.alpha", "to": "sa.beta"}, headers=ADMIN).json()
    assert v["copied"] == ["nums-beta"]
    copy_ = next(x for x in v["config"]["rules"] if x["id"] == "nums-beta")
    assert copy_["scope"] == "sa.beta" and copy_["enabled"] is False                  # added copies: off for review
    again = c.post("/v1/rules/custom/rules/copy", json={"from": "ae.alpha", "to": "sa.beta"}, headers=ADMIN).json()
    assert again["copied"] == ["nums-beta-2"]
    rep = c.post("/v1/rules/custom/rules/copy", json={"from": "ae.alpha", "to": "sa.beta", "mode": "replace"},
                 headers=ADMIN).json()
    beta = [x for x in rep["config"]["rules"] if x["scope"] == "sa.beta"]
    assert [x["id"] for x in beta] == ["nums-beta"] and beta[0]["enabled"] is True
    for body in ({"from": "ae.alpha", "to": "ae.alpha"}, {"from": "xx", "to": "sa.beta"},
                 {"from": "qa.delta", "to": "sa.beta"}, {"from": "ae.alpha", "to": "sa.beta", "mode": "merge"}):
        assert c.post("/v1/rules/custom/rules/copy", json=body, headers=ADMIN).status_code == 422


def test_put_patch_reset_and_old_format(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    assert c.patch("/v1/rules/custom", json={"enabled": False}, headers=ADMIN).json()["config"]["enabled"] is False
    assert send(c, alpha_photo(seed=15), {"expected_card_type": "sa.beta"})["status"] == "ACCEPT"
    assert c.patch("/v1/rules/custom", json={"params": {}}, headers=ADMIN).status_code == 422
    v1 = {"enabled": True, "params": {"card_type": "card_type"}, "rules": [{"id": "ct", "type": "card_type_match"}]}
    v = c.put("/v1/rules/custom", json=v1, headers=ADMIN).json()
    assert v["config"]["parameters"][0]["name"] == "card_type" and v["config"]["rules"][0]["target"] == "programme"
    assert send(c, alpha_photo(seed=15), {"card_type": "sa.beta"})["status"] == "REJECT"
    assert c.put("/v1/rules/custom", json={"programmes": {"xx.none": {}}}, headers=ADMIN).status_code == 422
    d = c.delete("/v1/rules/custom", headers=ADMIN).json()
    assert d["config"]["parameters"][0]["name"] == "expected_card_type" and len(d["config"]["rules"]) == 3


def test_stream_result_carries_the_custom_rules(loaded):
    c = loaded
    c.delete("/v1/rules/custom", headers=ADMIN)
    r = c.post("/v1/cards/validate/stream", files={"image": ("p.jpg", alpha_photo(seed=16), "image/jpeg")},
               data={"expected_card_type": "sa.beta"})
    events = [e for e in r.text.split("\n\n") if e.startswith("event: result")]
    snap = json.loads(events[0].split("data: ", 1)[1])
    assert snap["result"]["status"] == "REJECT" and snap["result"]["custom_rules"]["pipeline"]["status"] == "ACCEPT"
    assert snap["result"]["custom_rules"]["programme"] == "ae.alpha"
    decision = next(s for s in snap["steps"] if s["id"] == "decision")
    assert decision["status"] == "fail"
