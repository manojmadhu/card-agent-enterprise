"""Custom rules: checks applied to the finished pipeline result (docs/CUSTOM_RULES.md). Admin only.
Rules are shared by every programme (scope "all") or belong to one programme. Stored in Qdrant; every
replica applies a change within qdrant.refresh_seconds.

GET    /v1/rules/custom                          everything, plus a summary per programme and the options
PUT    /v1/rules/custom                          replace {enabled, parameters, rules, programmes}
PATCH  /v1/rules/custom                          change some of enabled / parameters / rules / programmes
DELETE /v1/rules/custom                          back to the defaults
POST   /v1/rules/custom/parameters               add a request parameter
PUT    /v1/rules/custom/parameters/{name}        change one (a new name renames it in the rules too)
DELETE /v1/rules/custom/parameters/{name}        remove one (rules that use it are switched off)
POST   /v1/rules/custom/rules                    add a rule (scope "all" or a programme id)
PUT    /v1/rules/custom/rules/{rule_id}          replace one
DELETE /v1/rules/custom/rules/{rule_id}          remove one
POST   /v1/rules/custom/rules/copy               copy rules from one scope to another
PUT    /v1/rules/custom/programmes/{family_id}   a programme's own rules on/off, shared rules off for it
POST   /v1/rules/custom/test                     check a stored run (or a result) against the rules, nothing saved
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Body, Depends, HTTPException
from pydantic import ValidationError

from ...agent import CardAgent
from ...custom_rules import CustomRule, CustomRulesConfig, RequestParameter, RESERVED_PARAMS, apply_custom_rules
from ...custom_rules.config import OPERATORS, ProgrammeSettings
from ...custom_rules.engine import ExpectedError, read_expected
from ..deps import agent, audit, require_admin

router = APIRouter(prefix="/v1/rules/custom", tags=["custom rules"], dependencies=[Depends(require_admin)])

TARGETS = {"programme": "Programme", "variant": "Variant", "country": "Country", "issuer": "Issuer",
           "field": "A field of the card", "fields": "Field values (JSON parameter)",
           "family_confidence": "Programme confidence", "variant_confidence": "Variant confidence"}
OPERATOR_LABELS = {"equals": "equals", "one_of": "one of", "starts_with": "starts with", "contains": "contains",
                   "matches": "matches pattern", "on_or_after": "on or after", "on_or_before": "on or before",
                   "at_least": "at least", "at_most": "at most", "is_read": "is read"}
EXAMPLE_RULE = {"id": "member-name", "name": "Member name matches", "scope": "ae.fazaa", "target": "field",
                "field": "holder_name", "operator": "equals", "compare": "parameter", "parameter": "member_name",
                "if_missing": "fail", "outcome": "REJECT", "reason": "INVALID_HOLDER_NAME",
                "message": "The name on the card is not the member's name"}


def _errors(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'body'}: {x['msg'].removeprefix('Value error, ')}"
                     for x in e.errors())


def _programmes(a: CardAgent, cfg: CustomRulesConfig) -> list[dict]:
    shared = [r for r in cfg.rules if r.scope == "all"]
    out = []
    for f in sorted(a.state.families.values(), key=lambda x: x.id):
        ps = cfg.programmes.get(f.id) or ProgrammeSettings()
        own = [r for r in cfg.rules if r.scope == f.id]
        out.append({"family": f.id, "name": f.name, "enabled": ps.enabled, "shared_off": ps.shared_off,
                    "own_rules": len(own), "own_rules_on": sum(r.enabled for r in own),
                    "shared_rules": len(shared),
                    "shared_rules_on": sum(r.enabled and r.id not in ps.shared_off for r in shared),
                    "fields": [x.name for x in f.fields]})
    return out


def _view(a: CardAgent, cfg: CustomRulesConfig | None = None) -> dict:
    cfg = cfg or a.custom_rules_store.get()
    known = set(a.state.families)
    used = {p.name: [{"rule": r.id, "name": r.name or r.id, "scope": r.scope, "enabled": r.enabled}
                     for r in cfg.rules if r.parameter == p.name] for p in cfg.parameters}
    return {"config": cfg.model_dump(), "updated_at": a.custom_rules_store.updated_at(),
            "programmes": _programmes(a, cfg), "parameter_usage": used,
            "unknown_scopes": sorted({r.scope for r in cfg.rules if r.scope != "all" and r.scope not in known}),
            "options": {"targets": TARGETS, "operators": {t: list(ops) for t, ops in OPERATORS.items()},
                        "operator_labels": OPERATOR_LABELS,
                        "parameter_types": ["text", "number", "date", "list", "json"],
                        "reserved_params": sorted(RESERVED_PARAMS)}}


def _validated(data) -> CustomRulesConfig:
    if not isinstance(data, dict):
        raise HTTPException(422, "body must be a JSON object: {enabled, parameters, rules, programmes}")
    try:
        return CustomRulesConfig.model_validate(data)
    except ValidationError as e:
        raise HTTPException(422, _errors(e)) from None


def _check_scopes(a: CardAgent, cfg: CustomRulesConfig, only: set[str] | None = None):
    """Rules (all, or the ids in `only`) must belong to an existing programme; so must programme settings."""
    known = set(a.state.families)
    for r in cfg.rules:
        if (only is None or r.id in only) and r.scope != "all" and r.scope not in known:
            raise HTTPException(422, f"rule {r.id!r}: no programme {r.scope!r} (use 'all' or a programme id)")
    if only is None:
        for fam in cfg.programmes:
            if fam not in known:
                raise HTTPException(422, f"programmes: no programme {fam!r}")


def _save(a: CardAgent, data: dict, action: str, check: set[str] | None = None, **kw) -> dict:
    cfg = _validated(data)
    _check_scopes(a, cfg, check)
    a.custom_rules_store.put(cfg)
    a.reload()
    audit(action, **{"rules_enabled": cfg.enabled, "rule_count": len(cfg.rules), "parameter_count": len(cfg.parameters),
                     **kw})
    return _view(a, cfg)


def _current(a: CardAgent) -> dict:
    return a.custom_rules_store.get().model_dump()


@router.get("")
def get_custom_rules(a: CardAgent = Depends(agent)):
    a.refresh_if_changed(force=True)
    return _view(a)


@router.put("")
def put_custom_rules(body: dict = Body(..., examples=[{"enabled": True, "parameters": [
        {"name": "member_name", "label": "Member name", "type": "text"}], "rules": [EXAMPLE_RULE],
        "programmes": {"ae.saada": {"enabled": False}}}]), a: CardAgent = Depends(agent)):
    return _save(a, body, "put_custom_rules")


@router.patch("")
def patch_custom_rules(body: dict = Body(..., examples=[{"enabled": False}]), a: CardAgent = Depends(agent)):
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a JSON object")
    unknown = set(body) - {"enabled", "parameters", "rules", "programmes"}
    if unknown:
        raise HTTPException(422, f"unknown keys: {', '.join(sorted(unknown))} "
                                 "(allowed: enabled, parameters, rules, programmes)")
    return _save(a, {**_current(a), **body}, "patch_custom_rules", check=set() if set(body) == {"enabled"} else None,
                 changed=sorted(body))


@router.delete("")
def reset_custom_rules(a: CardAgent = Depends(agent)):
    a.custom_rules_store.reset()
    a.reload()
    audit("reset_custom_rules")
    return _view(a)


# ------------------------------------------------------------------ request parameters
def _parameter(body) -> RequestParameter:
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a parameter object")
    try:
        return RequestParameter.model_validate(body)
    except ValidationError as e:
        raise HTTPException(422, _errors(e)) from None


@router.post("/parameters", status_code=201)
def add_parameter(body: dict = Body(..., examples=[{"name": "member_name", "label": "Member name", "type": "text",
                                                    "example": "MARIAM YOUSEF"}]), a: CardAgent = Depends(agent)):
    p = _parameter(body)
    data = _current(a)
    if any(x["name"] == p.name for x in data["parameters"]):
        raise HTTPException(409, f"a parameter {p.name!r} exists")
    data["parameters"].append(p.model_dump())
    return _save(a, data, "add_custom_rule_parameter", check=set(), parameter=p.name)


@router.put("/parameters/{name}")
def put_parameter(name: str, body: dict = Body(...), a: CardAgent = Depends(agent)):
    data = _current(a)
    if not any(x["name"] == name for x in data["parameters"]):
        raise HTTPException(404, f"no parameter {name!r}")
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a parameter object")
    p = _parameter({**body, "name": body.get("name", name)})
    if p.name != name and any(x["name"] == p.name for x in data["parameters"]):
        raise HTTPException(409, f"a parameter {p.name!r} exists")
    data["parameters"] = [p.model_dump() if x["name"] == name else x for x in data["parameters"]]
    if p.name != name:                                   # renamed: the rules follow
        for r in data["rules"]:
            if r.get("parameter") == name:
                r["parameter"] = p.name
    return _save(a, data, "put_custom_rule_parameter", check=set(), parameter=name,
                 renamed_to=p.name if p.name != name else None)


@router.delete("/parameters/{name}")
def delete_parameter(name: str, a: CardAgent = Depends(agent)):
    data = _current(a)
    if not any(x["name"] == name for x in data["parameters"]):
        raise HTTPException(404, f"no parameter {name!r}")
    data["parameters"] = [x for x in data["parameters"] if x["name"] != name]
    off = []
    for r in data["rules"]:                              # kept, switched off: point them at another parameter
        if r.get("parameter") == name and r.get("enabled"):
            r["enabled"] = False
            off.append(r["id"])
    out = _save(a, data, "delete_custom_rule_parameter", check=set(), parameter=name, rules_switched_off=off)
    return {**out, "rules_switched_off": off}


# ------------------------------------------------------------------ rules
def _rule(body) -> CustomRule:
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a rule object")
    try:
        return CustomRule.model_validate(body)
    except ValidationError as e:
        raise HTTPException(422, _errors(e)) from None


@router.post("/rules", status_code=201)
def add_rule(body: dict = Body(..., examples=[EXAMPLE_RULE]), a: CardAgent = Depends(agent)):
    rule = _rule(body)
    data = _current(a)
    if any(r["id"] == rule.id for r in data["rules"]):
        raise HTTPException(409, f"a rule with id {rule.id!r} exists; PUT /v1/rules/custom/rules/{rule.id} to change it")
    data["rules"].append(rule.model_dump())
    return _save(a, data, "add_custom_rule", check={rule.id}, rule=rule.id, scope=rule.scope)


@router.put("/rules/{rule_id}")
def put_rule(rule_id: str, body: dict = Body(..., examples=[EXAMPLE_RULE]), a: CardAgent = Depends(agent)):
    data = _current(a)
    if not any(r["id"] == rule_id for r in data["rules"]):
        raise HTTPException(404, f"no rule {rule_id!r}")
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a rule object")
    rule = _rule({**body, "id": body.get("id", rule_id)})
    if rule.id != rule_id and any(r["id"] == rule.id for r in data["rules"]):
        raise HTTPException(409, f"a rule with id {rule.id!r} exists")
    data["rules"] = [rule.model_dump() if r["id"] == rule_id else r for r in data["rules"]]
    for ps in data["programmes"].values():               # moved out of "all", or renamed: switches follow
        off = ps.get("shared_off", [])
        ps["shared_off"] = [rule.id if i == rule_id else i for i in off if not (i == rule_id and rule.scope != "all")]
    return _save(a, data, "put_custom_rule", check={rule.id}, rule=rule_id, scope=rule.scope)


@router.delete("/rules/{rule_id}")
def delete_rule(rule_id: str, a: CardAgent = Depends(agent)):
    data = _current(a)
    if not any(r["id"] == rule_id for r in data["rules"]):
        raise HTTPException(404, f"no rule {rule_id!r}")
    data["rules"] = [r for r in data["rules"] if r["id"] != rule_id]
    return _save(a, data, "delete_custom_rule", check=set(), rule=rule_id)


@router.post("/rules/copy")
def copy_rules(body: dict = Body(..., examples=[{"from": "ae.fazaa", "to": "ae.esaad", "rules": ["member-name"],
                                                "mode": "add"}]), a: CardAgent = Depends(agent)):
    """Copy rules from one scope to another ("all" or a programme id). mode "add": the copies are added,
    switched off for review; "replace": the target's own rules are replaced by the copies (on/off as they
    were). Copies get new ids and are independent of the originals. `rules` left out: all of them."""
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a JSON object")
    src, dst, mode = body.get("from"), body.get("to"), body.get("mode", "add")
    if mode not in ("add", "replace"):
        raise HTTPException(422, "mode: add or replace")
    if not src or not dst or src == dst:
        raise HTTPException(422, "from and to: two different scopes ('all' or programme ids)")
    for s in (src, dst):
        if s != "all" and s not in a.state.families:
            raise HTTPException(422, f"no programme {s!r}")
    data = _current(a)
    pick = body.get("rules")
    chosen = [r for r in data["rules"] if r["scope"] == src and (pick is None or r["id"] in pick)]
    if not chosen:
        raise HTTPException(422, "no rules to copy")
    if mode == "replace":
        data["rules"] = [r for r in data["rules"] if r["scope"] != dst]
    ids = {r["id"] for r in data["rules"]}
    suffix = "all" if dst == "all" else dst.split(".")[-1]
    copied = []
    for r in chosen:
        base = f"{r['id']}-{suffix}"[:60]
        rid, n = base, 2
        while rid in ids:
            rid = f"{base[:56]}-{n}"
            n += 1
        ids.add(rid)
        copied.append({**r, "id": rid, "scope": dst, "enabled": r["enabled"] if mode == "replace" else False})
    data["rules"].extend(copied)
    out = _save(a, data, "copy_custom_rules", check={c["id"] for c in copied}, source=src, target=dst, mode=mode,
                copied=[c["id"] for c in copied])
    fields = None if dst == "all" else {x.name for x in a.state.families[dst].fields}
    warn = [c["id"] for c in copied if fields is not None and c.get("target") == "field" and c.get("field") not in fields]
    return {**out, "copied": [c["id"] for c in copied], "unknown_fields": warn}


# ------------------------------------------------------------------ per programme
@router.put("/programmes/{family_id}")
def put_programme(family_id: str, body: dict = Body(..., examples=[{"enabled": True, "shared_off": ["fields_match"]}]),
                  a: CardAgent = Depends(agent)):
    if family_id not in a.state.families:
        raise HTTPException(404, f"no programme {family_id!r}")
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a JSON object: {enabled, shared_off}")
    try:
        ps = ProgrammeSettings.model_validate(body)
    except ValidationError as e:
        raise HTTPException(422, _errors(e)) from None
    data = _current(a)
    shared = {r["id"] for r in data["rules"] if r["scope"] == "all"}
    bad = [i for i in ps.shared_off if i not in shared]
    if bad:
        raise HTTPException(422, f"shared_off: not shared rules: {', '.join(bad)}")
    data["programmes"][family_id] = ps.model_dump()
    return _save(a, data, "put_custom_rules_programme", check=set(), programme=family_id, enabled=ps.enabled,
                 shared_off=ps.shared_off)


# ------------------------------------------------------------------ dry run
def _pipeline_result(result: dict) -> dict:
    """The pipeline's own result: custom rules already applied when the run was stored are undone."""
    out = dict(result)
    cr = out.pop("custom_rules", None)
    if cr:
        out["status"], out["reasons"] = cr["pipeline"]["status"], list(cr["pipeline"]["reasons"])
    return out


@router.post("/test")
def test_custom_rules(body: dict = Body(..., examples=[{"run_id": "<run id>",
                                                       "expected": {"expected_card_type": "ae.fazaa"}}]),
                      a: CardAgent = Depends(agent)):
    """Check a stored run (run_id) or a result (result) against the rules; nothing is saved.
    expected: {parameter name: value}, as a caller would send them; left out = the run's own.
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
        if not isinstance(exp, dict):
            raise HTTPException(422, "expected: an object of parameter name -> value")
        values = {k: (json.dumps(v) if isinstance(v, dict) else ", ".join(map(str, v)) if isinstance(v, list)
                      else None if v is None else str(v)) for k, v in exp.items()}
        relaxed = cfg.model_copy(update={"enabled": True, "parameters": [p.model_copy(update={"required": False})
                                                                         for p in cfg.parameters]})
        try:
            expected = read_expected(values, relaxed)
        except ExpectedError as e:
            raise HTTPException(422, str(e)) from None
    else:
        expected = (stored.get("custom_rules") or {}).get("expected") or {}
    pipeline = _pipeline_result(stored)
    checked = apply_custom_rules(pipeline, cfg, expected, version=a.custom_rules_store.updated_at())
    cr = checked.get("custom_rules")
    return {"status": checked["status"], "reasons": checked["reasons"],
            "pipeline": {"status": pipeline["status"], "reasons": pipeline["reasons"]},
            "custom_rules": cr, "applied": cr is not None, "programme": (pipeline.get("card") or {}).get("family")}
