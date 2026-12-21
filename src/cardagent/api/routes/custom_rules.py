"""Custom rules: checks applied to the finished pipeline result (docs/CUSTOM_RULES.md). Admin only.
Stored in Qdrant; every replica applies a change within qdrant.refresh_seconds.

GET    /v1/rules/custom                 rules, parameter names, rule types, last change
PUT    /v1/rules/custom                 replace everything ({enabled, params, rules})
PATCH  /v1/rules/custom                 change some of enabled / params / rules
DELETE /v1/rules/custom                 back to the defaults (the three expectation checks, default names)
POST   /v1/rules/custom/rules           add one rule
PUT    /v1/rules/custom/rules/{rule_id} replace one rule
DELETE /v1/rules/custom/rules/{rule_id} remove one rule
POST   /v1/rules/custom/test            check a stored run (or a result) against the rules, without saving
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Body, Depends, HTTPException
from pydantic import ValidationError

from ...agent import CardAgent
from ...custom_rules import CustomRule, CustomRulesConfig, RESERVED_PARAMS, apply_custom_rules
from ...custom_rules.config import DEFAULT_REASON, EXPECTATION_TYPES
from ...custom_rules.engine import ExpectedError, read_expected
from ..deps import agent, audit, require_admin

router = APIRouter(prefix="/v1/rules/custom", tags=["custom rules"], dependencies=[Depends(require_admin)])

RULE_TYPES = {
    "card_type_match": {"kind": "expectation", "needs": [], "help": "the recognised programme must be the one the caller expects"},
    "variant_match": {"kind": "expectation", "needs": [], "help": "the recognised variant must be the one the caller expects"},
    "fields_match": {"kind": "expectation", "needs": [], "help": "read field values must equal the values the caller expects"},
    "field_required": {"kind": "admin", "needs": ["field"], "help": "the field must have been read"},
    "field_equals": {"kind": "admin", "needs": ["field", "value"], "help": "the field must equal a value"},
    "field_in": {"kind": "admin", "needs": ["field", "values"], "help": "the field must be one of the values"},
    "field_regex": {"kind": "admin", "needs": ["field", "pattern"], "help": "the field must fully match a pattern"},
    "min_confidence": {"kind": "admin", "needs": ["target", "min"], "help": "programme or variant confidence must reach a minimum"},
    "expiry_min_days": {"kind": "admin", "needs": ["field", "days"], "help": "the card must stay valid at least this many days"},
}
EXAMPLE_RULE = {"id": "gold-numbers", "name": "Gold card numbers start with 22", "type": "field_regex",
                "families": ["ae.fazaa"], "field": "card_number", "pattern": "22\\d{8}", "outcome": "REJECT",
                "reason": "INVALID_CARD_NUMBER", "message": "Card number is not a gold card number"}


def _errors(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'body'}: {x['msg'].removeprefix('Value error, ')}"
                     for x in e.errors())


def _view(a: CardAgent) -> dict:
    cfg = a.custom_rules_store.get()
    return {"config": cfg.model_dump(), "updated_at": a.custom_rules_store.updated_at(),
            "rule_types": {t: {**v, "default_reason": DEFAULT_REASON[t]} for t, v in RULE_TYPES.items()},
            "reserved_params": sorted(RESERVED_PARAMS)}


def _save(a: CardAgent, cfg: CustomRulesConfig, action: str, **kw) -> dict:
    a.custom_rules_store.put(cfg)
    a.reload()
    audit(action, enabled=cfg.enabled, rules=len(cfg.rules), **kw)
    return _view(a)


def _validated(data) -> CustomRulesConfig:
    if not isinstance(data, dict):
        raise HTTPException(422, "body must be a JSON object: {enabled, params, rules}")
    try:
        return CustomRulesConfig.model_validate(data)
    except ValidationError as e:
        raise HTTPException(422, _errors(e)) from None


def _rule(data) -> CustomRule:
    if not isinstance(data, dict):
        raise HTTPException(422, "body must be a rule object")
    try:
        return CustomRule.model_validate(data)
    except ValidationError as e:
        raise HTTPException(422, _errors(e)) from None


@router.get("")
def get_custom_rules(a: CardAgent = Depends(agent)):
    a.refresh_if_changed(force=True)
    return _view(a)


@router.put("")
def put_custom_rules(body: dict = Body(..., examples=[{"enabled": True, "params": {"card_type": "card_type"},
                                                       "rules": [EXAMPLE_RULE]}]), a: CardAgent = Depends(agent)):
    cfg = _validated(body)
    return _save(a, cfg, "put_custom_rules")


@router.patch("")
def patch_custom_rules(body: dict = Body(..., examples=[{"params": {"card_type": "card_type", "variant": "variant"}}]),
                       a: CardAgent = Depends(agent)):
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a JSON object")
    unknown = set(body) - {"enabled", "params", "rules"}
    if unknown:
        raise HTTPException(422, f"unknown keys: {', '.join(sorted(unknown))} (allowed: enabled, params, rules)")
    data = a.custom_rules_store.get().model_dump()
    if "params" in body and isinstance(body["params"], dict):
        data["params"] = {**data["params"], **body["params"]}           # rename one parameter at a time
    for k in ("enabled", "rules"):
        if k in body:
            data[k] = body[k]
    cfg = _validated(data)
    return _save(a, cfg, "patch_custom_rules", changed=sorted(body))


@router.delete("")
def reset_custom_rules(a: CardAgent = Depends(agent)):
    a.custom_rules_store.reset()
    a.reload()
    audit("reset_custom_rules")
    return _view(a)


@router.post("/rules", status_code=201)
def add_rule(body: dict = Body(..., examples=[EXAMPLE_RULE]), a: CardAgent = Depends(agent)):
    rule = _rule(body)
    cfg = a.custom_rules_store.get()
    if any(r.id == rule.id for r in cfg.rules):
        raise HTTPException(409, f"a rule with id {rule.id!r} exists; PUT /v1/rules/custom/rules/{rule.id} to change it")
    return _save(a, _validated({**cfg.model_dump(), "rules": [*[r.model_dump() for r in cfg.rules], rule.model_dump()]}),
                 "add_custom_rule", rule=rule.id)


@router.put("/rules/{rule_id}")
def put_rule(rule_id: str, body: dict = Body(..., examples=[EXAMPLE_RULE]), a: CardAgent = Depends(agent)):
    cfg = a.custom_rules_store.get()
    if not any(r.id == rule_id for r in cfg.rules):
        raise HTTPException(404, f"no rule {rule_id!r}")
    rule = _rule({**(body if isinstance(body, dict) else {}), "id": body.get("id", rule_id) if isinstance(body, dict) else rule_id})
    rules = [rule.model_dump() if r.id == rule_id else r.model_dump() for r in cfg.rules]
    return _save(a, _validated({**cfg.model_dump(), "rules": rules}), "put_custom_rule", rule=rule_id)


@router.delete("/rules/{rule_id}")
def delete_rule(rule_id: str, a: CardAgent = Depends(agent)):
    cfg = a.custom_rules_store.get()
    if not any(r.id == rule_id for r in cfg.rules):
        raise HTTPException(404, f"no rule {rule_id!r}")
    rules = [r.model_dump() for r in cfg.rules if r.id != rule_id]
    return _save(a, _validated({**cfg.model_dump(), "rules": rules}), "delete_custom_rule", rule=rule_id)


def _pipeline_result(result: dict) -> dict:
    """The pipeline's own result: custom rules already applied when the run was stored are undone."""
    out = dict(result)
    cr = out.pop("custom_rules", None)
    if cr:
        out["status"], out["reasons"] = cr["pipeline"]["status"], list(cr["pipeline"]["reasons"])
    return out


@router.post("/test")
def test_custom_rules(body: dict = Body(..., examples=[{"run_id": "<run id>", "expected": {"card_type": "ae.fazaa"}}]),
                      a: CardAgent = Depends(agent)):
    """Check a stored run (run_id) or a result (result) against the rules, nothing is saved.
    expected: {card_type, variant, fields} (keys, not parameter names); left out = the run's own expectations.
    config: unsaved rules to try instead of the stored ones."""
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a JSON object")
    if body.get("run_id"):
        run = a.runs.get(str(body["run_id"])) if getattr(a, "runs", None) else None
        if not run or not run.get("result"):
            raise HTTPException(404, f"no run {body['run_id']!r} with a stored result")
        stored = run["result"]
    elif isinstance(body.get("result"), dict):
        stored = body["result"]
    else:
        raise HTTPException(422, "send run_id (a stored run) or result (a validation result)")
    if "status" not in stored:
        raise HTTPException(422, "result: not a validation result (no status)")
    cfg = _validated(body["config"]) if "config" in body else a.custom_rules_store.get()
    if "expected" in body:
        exp = body["expected"] or {}
        if not isinstance(exp, dict) or set(exp) - {"card_type", "variant", "fields"}:
            raise HTTPException(422, "expected: an object with card_type, variant and/or fields")
        try:
            expected = read_expected({cfg.params.card_type: exp.get("card_type"), cfg.params.variant: exp.get("variant"),
                                      cfg.params.fields: json.dumps(exp["fields"]) if exp.get("fields") else None},
                                     cfg.model_copy(update={"enabled": True}))
        except ExpectedError as e:
            raise HTTPException(422, str(e)) from None
    else:
        expected = (stored.get("custom_rules") or {}).get("expected") or {}
    pipeline = _pipeline_result(stored)
    checked = apply_custom_rules(pipeline, cfg, expected, version=a.custom_rules_store.updated_at())
    cr = checked.get("custom_rules")
    return {"status": checked["status"], "reasons": checked["reasons"],
            "pipeline": {"status": pipeline["status"], "reasons": pipeline["reasons"]},
            "custom_rules": cr, "applied": cr is not None,
            "expectation_rules": [r.id for r in cfg.rules if r.type in EXPECTATION_TYPES and r.enabled]}
