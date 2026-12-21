"""Apply custom rules to a finished pipeline result.

apply_custom_rules() only reads the result the pipeline produced and adds to it. The pipeline's own
decision is kept in result["custom_rules"]["pipeline"]; the top-level status may only get stricter.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import date, timedelta

from .config import EXPECTATION_TYPES, CustomRule, CustomRulesConfig

SEVERITY = {"ACCEPT": 0, "REVIEW": 1, "REJECT": 2}
MAX_EXPECTED_LEN = 200
MAX_FIELDS_JSON = 4096
MAX_FIELDS = 20


class ExpectedError(ValueError):
    """The caller's expectation parameters are malformed (-> HTTP 422)."""


def _cmp(v) -> str:
    """Comparison form: case, spaces and dashes ignored ('1876 5432-10' == '1876543210')."""
    return re.sub(r"[\s\-]+", "", str(v)).upper()


def read_expected(values: Mapping[str, str], cfg: CustomRulesConfig) -> dict:
    """The caller's expectations from the form fields / query parameters, under the configured names.
    Returns {"card_type"?: str, "variant"?: str, "fields"?: {name: value}}; empty when none were sent."""
    out: dict = {}
    if not cfg.enabled:
        return out
    p = cfg.params
    for key, name in (("card_type", p.card_type), ("variant", p.variant)):
        v = values.get(name)
        if v is None or not str(v).strip():
            continue
        v = str(v).strip()
        if len(v) > MAX_EXPECTED_LEN:
            raise ExpectedError(f"{name}: at most {MAX_EXPECTED_LEN} characters")
        out[key] = v
    raw = values.get(p.fields)
    if raw is not None and str(raw).strip():
        raw = str(raw)
        if len(raw) > MAX_FIELDS_JSON:
            raise ExpectedError(f"{p.fields}: at most {MAX_FIELDS_JSON} characters")
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            raise ExpectedError(f'{p.fields}: a JSON object, e.g. {{"card_number": "2210457783"}}') from None
        if not isinstance(obj, dict) or not obj or len(obj) > MAX_FIELDS:
            raise ExpectedError(f"{p.fields}: a JSON object with 1 to {MAX_FIELDS} fields")
        bad = [k for k, v in obj.items() if not isinstance(v, (str, int, float)) or isinstance(v, bool)]
        if bad:
            raise ExpectedError(f"{p.fields}: values must be text or numbers ({', '.join(map(str, bad))})")
        out["fields"] = {str(k): str(v) for k, v in obj.items()}
    return out


def _options(expected: str) -> list[str]:
    """'ae.fazaa, ae.esaad' -> either of the two is accepted."""
    return [x.strip() for x in expected.split(",") if x.strip()]


def _family_matches(expected: str, card: dict) -> bool:
    names = {card.get("family"), card.get("family_name")}
    fam = card.get("family") or ""
    if "." in fam:
        names.add(fam.split(".", 1)[1])                      # "fazaa" for "ae.fazaa"
    have = {_cmp(n) for n in names if n}
    return any(_cmp(o) in have for o in _options(expected))


def _variant_matches(expected: str, card: dict) -> bool:
    have = {_cmp(n) for n in (card.get("variant"), card.get("variant_name")) if n}
    return any(_cmp(o) in have for o in _options(expected))


def _check(rule: CustomRule, result: dict, expected: dict, today: date) -> dict:
    """One rule -> {passed: True | False | None (not applicable), expected, actual, detail}."""
    card = result.get("card") or {}
    fields = result.get("fields") or {}
    t = rule.type
    if t == "card_type_match":
        if "card_type" not in expected:
            return {"passed": None, "detail": "no expected card type sent"}
        exp = expected["card_type"]
        if not card:
            return {"passed": False, "expected": exp, "actual": None, "detail": "the card type could not be recognised"}
        return {"passed": _family_matches(exp, card), "expected": exp, "actual": card.get("family"),
                "detail": card.get("family_name")}
    if t == "variant_match":
        if "variant" not in expected:
            return {"passed": None, "detail": "no expected variant sent"}
        exp = expected["variant"]
        if not card or not card.get("variant"):
            return {"passed": False, "expected": exp, "actual": None, "detail": "the variant could not be recognised"}
        return {"passed": _variant_matches(exp, card), "expected": exp, "actual": card.get("variant"),
                "detail": card.get("variant_name")}
    if t == "fields_match":
        if "fields" not in expected:
            return {"passed": None, "detail": "no expected field values sent"}
        wrong = []
        for name, exp in expected["fields"].items():
            got = (fields.get(name) or {}).get("value")
            if got is None or _cmp(got) != _cmp(exp):
                wrong.append(name)
        return {"passed": not wrong, "expected": sorted(expected["fields"]), "actual": None,
                "detail": f"not matching: {', '.join(wrong)}" if wrong else "all match"}

    # admin rules: only for the listed programmes, and only once a card was recognised
    if not card:
        return {"passed": None, "detail": "no card recognised"}
    if rule.families and card.get("family") not in rule.families:
        return {"passed": None, "detail": "not for this programme"}
    if t == "min_confidence":
        got = card.get(f"{rule.target}_confidence") or 0.0
        return {"passed": got >= (rule.min or 0), "expected": f">= {rule.min}", "actual": got}
    if rule.field not in fields:
        return {"passed": None, "detail": f"{rule.field} is not a field of this programme"}
    value = (fields.get(rule.field) or {}).get("value")
    if t == "field_required":
        return {"passed": bool(value and str(value).strip()), "expected": "a value", "actual": value}
    if t == "expiry_min_days":
        until = (fields.get(rule.field) or {}).get("valid_until")
        if not until:
            return {"passed": False, "expected": f">= {rule.days} days", "actual": None, "detail": "no expiry date read"}
        try:
            d = date.fromisoformat(until)
        except ValueError:
            return {"passed": False, "expected": f">= {rule.days} days", "actual": until, "detail": "unreadable date"}
        return {"passed": d >= today + timedelta(days=rule.days or 0), "expected": f">= {rule.days} days",
                "actual": until, "detail": f"{(d - today).days} days left"}
    if value is None:
        return {"passed": False, "expected": rule.value or rule.values or rule.pattern, "actual": None,
                "detail": f"{rule.field} was not read"}
    if t == "field_equals":
        return {"passed": _cmp(value) == _cmp(rule.value), "expected": rule.value, "actual": value}
    if t == "field_in":
        return {"passed": _cmp(value) in {_cmp(v) for v in rule.values}, "expected": rule.values, "actual": value}
    if t == "field_regex":
        return {"passed": re.fullmatch(rule.pattern or "", str(value)) is not None, "expected": rule.pattern,
                "actual": value}
    return {"passed": None, "detail": "unknown rule type"}


def apply_custom_rules(result: dict, cfg: CustomRulesConfig, expected: dict | None = None,
                       today: date | None = None, version: str | None = None) -> dict:
    """Check the finished result. Adds result["custom_rules"] when a rule applied or expectations were
    sent; otherwise the result is returned unchanged. The status may only get stricter."""
    expected = expected or {}
    if not cfg.enabled:
        return result
    today = today or date.today()
    checks = []
    for rule in cfg.rules:
        if not rule.enabled:
            continue
        r = _check(rule, result, expected, today)
        if r["passed"] is None and rule.type not in EXPECTATION_TYPES:
            continue                                         # admin rule not applicable: not listed
        if r["passed"] is None:
            continue                                         # expectation not sent: not listed
        entry = {"rule": rule.id, "name": rule.name or rule.id, "type": rule.type, "passed": r["passed"],
                 "expected": r.get("expected"), "actual": r.get("actual")}
        if r.get("detail"):
            entry["detail"] = r["detail"]
        if not r["passed"]:
            entry.update(outcome=rule.outcome, reason=rule.reason, message=rule.message or rule.name or rule.reason)
        checks.append(entry)
    if not checks and not expected:
        return result

    pipeline = {"status": result["status"], "reasons": list(result.get("reasons") or [])}
    failed = [c for c in checks if not c["passed"]]
    status = pipeline["status"]
    for c in failed:
        if SEVERITY[c["outcome"]] > SEVERITY[status]:
            status = c["outcome"]
    reasons = list(dict.fromkeys([c["reason"] for c in failed] + pipeline["reasons"]))
    out = dict(result)
    out["status"] = status
    out["reasons"] = reasons
    out["custom_rules"] = {
        "status": "fail" if failed else "pass",
        "changed": status != pipeline["status"],
        "pipeline": pipeline,
        "expected": expected,
        "results": checks,
        "version": version,
    }
    return out
