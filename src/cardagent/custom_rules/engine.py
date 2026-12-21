"""Apply custom rules to a finished pipeline result.

apply_custom_rules() only reads the result the pipeline produced and adds to it. The pipeline's own
decision is kept in result["custom_rules"]["pipeline"]; the top-level status may only get stricter.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import date, timedelta

from .config import CustomRule, CustomRulesConfig

SEVERITY = {"ACCEPT": 0, "REVIEW": 1, "REJECT": 2}
MAX_TEXT = 200
MAX_JSON = 4096
MAX_FIELDS = 20


class ExpectedError(ValueError):
    """The caller's request parameters are missing or malformed (-> HTTP 422)."""


def _cmp(v) -> str:
    """Comparison form: case, spaces and dashes ignored ('1876 5432-10' == '1876543210')."""
    return re.sub(r"[\s\-]+", "", str(v)).upper()


def _parse(p, raw: str):
    t = p.type
    if t == "text":
        if len(raw) > MAX_TEXT:
            raise ExpectedError(f"{p.name}: at most {MAX_TEXT} characters")
        return raw
    if t == "number":
        try:
            return float(raw)
        except ValueError:
            raise ExpectedError(f"{p.name}: a number") from None
    if t == "date":
        try:
            return date.fromisoformat(raw).isoformat()
        except ValueError:
            raise ExpectedError(f"{p.name}: a date, YYYY-MM-DD") from None
    if t == "list":
        items = [x.strip() for x in raw.split(",") if x.strip()]
        if not items or len(items) > 50 or any(len(x) > MAX_TEXT for x in items):
            raise ExpectedError(f"{p.name}: a comma-separated list of 1 to 50 values")
        return items
    # json
    if len(raw) > MAX_JSON:
        raise ExpectedError(f"{p.name}: at most {MAX_JSON} characters")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        raise ExpectedError(f'{p.name}: a JSON object, e.g. {{"card_number": "2210457783"}}') from None
    if not isinstance(obj, dict) or not obj or len(obj) > MAX_FIELDS:
        raise ExpectedError(f"{p.name}: a JSON object with 1 to {MAX_FIELDS} fields")
    bad = [k for k, v in obj.items() if not isinstance(v, (str, int, float)) or isinstance(v, bool)]
    if bad:
        raise ExpectedError(f"{p.name}: values must be text or numbers ({', '.join(map(str, bad))})")
    return {str(k): str(v) for k, v in obj.items()}


def read_expected(values: Mapping[str, str], cfg: CustomRulesConfig) -> dict:
    """The request parameters the caller sent, by parameter name, parsed by type.
    Raises ExpectedError for a malformed value or a required parameter not sent."""
    out: dict = {}
    if not cfg.enabled:
        return out
    for p in cfg.parameters:
        v = values.get(p.name)
        if v is None or not str(v).strip():
            if p.required:
                raise ExpectedError(f"{p.name} is required")
            continue
        out[p.name] = _parse(p, str(v).strip())
    return out


def _relative_date(v: str, today: date) -> date:
    m = re.match(r"^today(?:([+-])(\d{1,4}))?$", v)
    if m:
        n = int(m.group(2) or 0)
        return today + timedelta(days=n if m.group(1) != "-" else -n)
    return date.fromisoformat(v)


def _field_date(f: dict) -> date | None:
    for v in (f.get("valid_until"), f.get("value")):
        if v:
            try:
                return date.fromisoformat(str(v))
            except ValueError:
                pass
    return None


def _options(v) -> list[str]:
    if isinstance(v, list):
        return [str(x) for x in v]
    return [x.strip() for x in str(v).split(",") if x.strip()]


def _have(rule: CustomRule, card: dict, fields: dict):
    """The card's value(s) for the rule's target; None when not available."""
    t = rule.target
    if not card:
        return None
    if t == "programme":
        fam = card.get("family") or ""
        names = [fam, card.get("family_name") or "", fam.split(".", 1)[1] if "." in fam else ""]
        return list(dict.fromkeys(n for n in names if n)) or None      # the id first: it is what is shown
    if t == "variant":
        v = [n for n in (card.get("variant"), card.get("variant_name")) if n]
        return v or None
    if t in ("country", "issuer"):
        return [card[t]] if card.get(t) else None
    if t in ("family_confidence", "variant_confidence"):
        return card.get(t)
    if t == "fields":
        return fields
    f = fields.get(rule.field)
    if f is None:
        return None
    if rule.operator in ("on_or_after", "on_or_before"):
        return _field_date(f)
    v = f.get("value")
    return v if v not in (None, "") else None


def _shown(have, rule: CustomRule):
    if rule.target == "programme":
        return have[0] if have else None
    if isinstance(have, list):
        return have[0] if have else None
    if isinstance(have, date):
        return have.isoformat()
    if rule.target == "fields":
        return None
    return have


def _check(rule: CustomRule, result: dict, expected: dict, today: date) -> dict:
    """One rule -> {passed: True | False | None (not applicable, not listed), expected, actual, detail}."""
    card = result.get("card") or {}
    fields = result.get("fields") or {}
    if rule.operator == "is_read":
        want = None
    elif rule.compare == "parameter":
        if rule.parameter not in expected:
            if rule.if_missing == "skip":
                return {"passed": None}
            return {"passed": False, "expected": None, "actual": None, "detail": f"{rule.parameter} was not sent"}
        want = expected[rule.parameter]
    else:
        want = rule.value

    have = _have(rule, card, fields)
    if have is None:
        what = "no card recognised" if not card else (
            f"{rule.field} was not read" if rule.target == "field" else f"no {rule.target.replace('_', ' ')}")
        if rule.operator == "is_read" and card:
            return {"passed": False, "expected": "a value", "actual": None, "detail": what}
        if rule.if_unavailable == "skip":
            return {"passed": None}
        return {"passed": False, "expected": want, "actual": None, "detail": what}

    op = rule.operator
    if op == "is_read":
        return {"passed": True, "expected": "a value", "actual": have}
    if rule.target == "fields":
        wrong = [n for n, v in want.items() if (fields.get(n) or {}).get("value") is None
                 or _cmp(fields[n]["value"]) != _cmp(v)]
        return {"passed": not wrong, "expected": sorted(want), "actual": None,
                "detail": f"not matching: {', '.join(wrong)}" if wrong else "all match"}
    if op in ("at_least", "at_most"):
        try:
            limit = float(want)
            got = float(have)
        except (TypeError, ValueError):
            return {"passed": False, "expected": want, "actual": have, "detail": "not a number"}
        ok = got >= limit if op == "at_least" else got <= limit
        return {"passed": ok, "expected": f"{'≥' if op == 'at_least' else '≤'} {want}", "actual": got}
    if op in ("on_or_after", "on_or_before"):
        try:
            limit = _relative_date(str(want), today)
        except ValueError:
            return {"passed": False, "expected": want, "actual": have.isoformat(), "detail": "not a date"}
        ok = have >= limit if op == "on_or_after" else have <= limit
        return {"passed": ok, "expected": f"{'on/after' if op == 'on_or_after' else 'on/before'} {limit.isoformat()}",
                "actual": have.isoformat(), "detail": f"{(have - today).days} days from today"}

    values = have if isinstance(have, list) else [have]
    got = {_cmp(x) for x in values}
    if op == "matches":
        ok = any(re.fullmatch(str(want), str(x)) is not None for x in values)
    elif op == "starts_with":
        ok = any(g.startswith(_cmp(want)) for g in got)
    elif op == "contains":
        ok = any(_cmp(want) in g for g in got)
    elif op == "one_of" or (op == "equals" and rule.target in ("programme", "variant")):
        ok = bool(got & {_cmp(o) for o in _options(want)})       # "ae.fazaa, ae.esaad": either
    else:
        ok = _cmp(values[0]) == _cmp(want)
    return {"passed": ok, "expected": want, "actual": _shown(have, rule),
            **({"detail": card.get("family_name")} if rule.target == "programme" else {})}


def apply_custom_rules(result: dict, cfg: CustomRulesConfig, expected: dict | None = None,
                       today: date | None = None, version: str | None = None) -> dict:
    """Check the finished result. Adds result["custom_rules"] when a rule applied or parameters were
    sent; otherwise the result is returned unchanged. The status may only get stricter."""
    expected = expected or {}
    if not cfg.enabled:
        return result
    today = today or date.today()
    family = (result.get("card") or {}).get("family")
    checks = []
    for rule in cfg.rules_for(family):
        r = _check(rule, result, expected, today)
        if r["passed"] is None:
            continue                                         # not applicable: not listed
        entry = {"rule": rule.id, "name": rule.name or rule.id, "scope": rule.scope, "target": rule.target,
                 "operator": rule.operator, "passed": r["passed"], "expected": r.get("expected"),
                 "actual": r.get("actual")}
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
    out = dict(result)
    out["status"] = status
    out["reasons"] = list(dict.fromkeys([c["reason"] for c in failed] + pipeline["reasons"]))
    ps = cfg.programmes.get(family) if family else None
    out["custom_rules"] = {
        "status": "fail" if failed else "pass",
        "changed": status != pipeline["status"],
        "programme": family,                     # whose rules ran (with the shared ones); None = shared only
        "programme_rules": bool(family) and (ps is None or ps.enabled),
        "pipeline": pipeline,
        "expected": expected,
        "results": checks,
        "version": version,
    }
    return out
