"""Custom rules settings, managed at runtime (/v1/rules/custom) and stored in Qdrant.

Custom rules run AFTER the pipeline has decided. They never change how a card is read or recognised:
they check the finished result and may only make the decision stricter (ACCEPT -> REVIEW/REJECT,
REVIEW -> REJECT). The pipeline's own decision is kept in the result (custom_rules.pipeline).

  parameters   values a caller may send with the photos (form field or query parameter), shared by every
               programme: name, label, type (text, number, date, list, json), required.
  rules        each rule belongs to ALL programmes (scope "all", the shared rules) or to ONE programme
               (scope = its id, e.g. "ae.fazaa"). A rule compares a value of the card (target) with a
               request parameter or a fixed value, using an operator; when it fails it sets REJECT or
               REVIEW with a reason code and a message.
  programmes   per programme: its own rules on/off, and shared rules switched off for it only.

Which rules run: the shared rules that are on for the programme the card was recognised as, then that
programme's own rules. No card recognised: the shared rules only.

Rules are settings, never code: nothing a caller or admin sends is executed (a pattern is a regular
expression set by an admin, checked when saved).
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ParamType = Literal["text", "number", "date", "list", "json"]
Target = Literal["programme", "variant", "country", "issuer", "field", "fields", "family_confidence",
                 "variant_confidence"]
Operator = Literal["equals", "one_of", "starts_with", "contains", "matches", "on_or_after", "on_or_before",
                   "at_least", "at_most", "is_read"]

# which operators make sense for which card value
OPERATORS: dict[str, tuple[str, ...]] = {
    "programme": ("equals", "one_of"),
    "variant": ("equals", "one_of"),
    "country": ("equals", "one_of"),
    "issuer": ("equals", "one_of", "contains"),
    "field": ("equals", "one_of", "starts_with", "contains", "matches", "on_or_after", "on_or_before",
              "at_least", "at_most", "is_read"),
    "fields": ("equals",),                               # a JSON object of field values, from a parameter
    "family_confidence": ("at_least", "at_most"),
    "variant_confidence": ("at_least", "at_most"),
}
RESERVED_PARAMS = frozenset({"image", "front", "back", "images", "request_id", "store", "mode",
                             "message_lang", "straighten"})
_PARAM = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,39}$")
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,59}$")
_REASON = re.compile(r"^[A-Z][A-Z0-9_:]{0,59}$")
_SCOPE = re.compile(r"^(all|[a-z0-9][a-z0-9._-]{0,79})$")
_RELDATE = re.compile(r"^today\s*(?:([+-])\s*(\d{1,4}))?$")
DEFAULT_REASON = {"programme": "INVALID_CARD_TYPE", "variant": "INVALID_VARIANT", "fields": "INVALID_FIELD_VALUE",
                  "country": "INVALID_COUNTRY", "issuer": "INVALID_ISSUER", "family_confidence": "LOW_CONFIDENCE",
                  "variant_confidence": "LOW_CONFIDENCE"}


def default_reason(target: str, field: str | None, operator: str) -> str:
    if target == "field":
        if operator == "is_read":
            return "FIELD_MISSING"
        if operator in ("on_or_after", "on_or_before"):
            return "INVALID_DATE"
        return f"INVALID_{(field or 'FIELD').upper()}"[:60] if field and re.match(r"^[A-Za-z0-9_]+$", field) \
            else "INVALID_FIELD_VALUE"
    return DEFAULT_REASON[target]


def check_date_value(v: str) -> str:
    """'today', 'today+30', 'today-7' or an ISO date (YYYY-MM-DD)."""
    from datetime import date
    s = v.strip().lower()
    if _RELDATE.match(s):
        return s.replace(" ", "")
    try:
        date.fromisoformat(s)
    except ValueError:
        raise ValueError("a date: today, today+30, today-7 or YYYY-MM-DD") from None
    return s


class RequestParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    label: str = Field("", max_length=80)
    type: ParamType = "text"
    required: bool = False                 # every validate request must send it (HTTP 422 otherwise)
    description: str = Field("", max_length=200)
    example: str = Field("", max_length=200)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not _PARAM.match(v):
            raise ValueError(f"parameter name {v!r}: letters, digits, _ . - (max 40), starting with a letter")
        if v in RESERVED_PARAMS:
            raise ValueError(f"parameter name {v!r} is already used by the validate endpoint")
        return v


class CustomRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    name: str = Field("", max_length=80)
    enabled: bool = True
    scope: str = "all"                     # "all" (shared by every programme) or a programme id
    target: Target
    field: str | None = Field(None, max_length=60)          # target "field"
    operator: Operator = "equals"
    compare: Literal["parameter", "value"] = "parameter"    # not used by is_read
    parameter: str | None = None                            # compare "parameter"
    value: str | None = Field(None, max_length=300)         # compare "value"
    if_missing: Literal["skip", "fail"] = "skip"            # the parameter was not sent
    if_unavailable: Literal["fail", "skip"] = "fail"        # no card recognised, or the field was not read
    outcome: Literal["REJECT", "REVIEW"] = "REJECT"
    reason: str = ""                                         # default from the target (default_reason)
    message: str = Field("", max_length=200)

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not _ID.match(v):
            raise ValueError("id: lower-case letters, digits, _ and - (max 60)")
        return v

    @field_validator("scope")
    @classmethod
    def _scope(cls, v: str) -> str:
        if not _SCOPE.match(v):
            raise ValueError("scope: 'all' or a programme id")
        return v

    @model_validator(mode="after")
    def _check(self):
        t, op = self.target, self.operator
        if op not in OPERATORS[t]:
            raise ValueError(f"operator {op!r} cannot be used with {t!r} (use: {', '.join(OPERATORS[t])})")
        if t == "field" and not self.field:
            raise ValueError("target 'field': set 'field' (e.g. holder_name)")
        if t != "field":
            self.field = None
        if op == "is_read":
            self.compare, self.parameter, self.value = "value", None, None
        elif self.compare == "parameter":
            if not self.parameter:
                raise ValueError("compare 'parameter': set 'parameter' (a request parameter name)")
            if op == "matches":
                raise ValueError("'matches' takes a fixed pattern, not a request parameter")
            self.value = None
        else:
            if t == "fields":
                raise ValueError("target 'fields' compares with a JSON request parameter")
            if self.value is None or not str(self.value).strip():
                raise ValueError("compare 'value': set 'value'")
            self.parameter = None
            if op == "matches":
                try:
                    re.compile(self.value)
                except re.error as e:
                    raise ValueError(f"invalid pattern ({e})") from None
            if op in ("on_or_after", "on_or_before"):
                self.value = check_date_value(self.value)
            if op in ("at_least", "at_most"):
                try:
                    float(self.value)
                except ValueError:
                    raise ValueError("at least / at most: a number") from None
        self.reason = self.reason or default_reason(t, self.field, op)
        if not _REASON.match(self.reason):
            raise ValueError("reason: upper-case letters, digits, _ and : (max 60), e.g. INVALID_CARD_TYPE")
        return self


class ProgrammeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True                                  # false: only the shared rules run for it
    shared_off: list[str] = Field(default_factory=list)  # shared rule ids switched off for this programme


def default_parameters() -> list[RequestParameter]:
    return [RequestParameter(name="expected_card_type", label="Expected card type", example="ae.fazaa",
                             description="programme id or name; several allowed, comma separated"),
            RequestParameter(name="expected_variant", label="Expected variant", example="gold",
                             description="variant id or name"),
            RequestParameter(name="expected_fields", label="Expected field values", type="json",
                             example='{"card_number":"2210457783"}', description="JSON object of field values")]


def default_rules() -> list[CustomRule]:
    """The three shared expectation checks. They do nothing unless the caller sends the parameter."""
    return [CustomRule(id="card_type_match", name="Expected card type", target="programme",
                       parameter="expected_card_type", message="The card is not the expected card type"),
            CustomRule(id="variant_match", name="Expected variant", target="variant", parameter="expected_variant",
                       message="The card is not the expected variant"),
            CustomRule(id="fields_match", name="Expected field values", target="fields",
                       parameter="expected_fields", message="A field does not have the expected value")]


def _migrate_v1(data: dict) -> dict:
    """The first custom rules format (params names + typed rules) -> parameters + generic rules."""
    names = {**{"card_type": "expected_card_type", "variant": "expected_variant", "fields": "expected_fields"},
             **(data.get("params") or {})}
    labels = {"card_type": ("Expected card type", "text"), "variant": ("Expected variant", "text"),
              "fields": ("Expected field values", "json")}
    params = [{"name": names[k], "label": labels[k][0], "type": labels[k][1]} for k in ("card_type", "variant", "fields")]
    rules = []
    for r in data.get("rules") or []:
        t = r.get("type")
        base = {k: r[k] for k in ("id", "name", "enabled", "outcome", "reason", "message") if k in r}
        conv: dict[str, Any]
        if t == "card_type_match":
            conv = {"target": "programme", "parameter": names["card_type"]}
        elif t == "variant_match":
            conv = {"target": "variant", "parameter": names["variant"]}
        elif t == "fields_match":
            conv = {"target": "fields", "parameter": names["fields"]}
        elif t == "field_required":
            conv = {"target": "field", "field": r.get("field"), "operator": "is_read"}
        elif t == "field_equals":
            conv = {"target": "field", "field": r.get("field"), "compare": "value", "value": r.get("value")}
        elif t == "field_in":
            conv = {"target": "field", "field": r.get("field"), "operator": "one_of", "compare": "value",
                    "value": ", ".join(r.get("values") or [])}
        elif t == "field_regex":
            conv = {"target": "field", "field": r.get("field"), "operator": "matches", "compare": "value",
                    "value": r.get("pattern")}
        elif t == "min_confidence":
            conv = {"target": f"{r.get('target', 'family')}_confidence", "operator": "at_least", "compare": "value",
                    "value": str(r.get("min", 0))}
        elif t == "expiry_min_days":
            conv = {"target": "field", "field": r.get("field"), "operator": "on_or_after", "compare": "value",
                    "value": f"today+{int(r.get('days') or 0)}"}
        else:
            continue
        families = r.get("families") or []
        for fam in families or ["all"]:
            rid = base.get("id", "rule") if len(families) <= 1 else f"{base.get('id', 'rule')}-{fam.split('.')[-1]}"
            rules.append({**base, **conv, "id": rid[:60], "scope": fam})
    return {"enabled": data.get("enabled", True), "parameters": params, "rules": rules, "programmes": {}}


class CustomRulesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True                     # false: no rule is checked and the parameters are ignored
    parameters: list[RequestParameter] = Field(default_factory=default_parameters, max_length=50)
    rules: list[CustomRule] = Field(default_factory=default_rules, max_length=500)
    programmes: dict[str, ProgrammeSettings] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _older_format(cls, data):
        if isinstance(data, dict) and "params" in data and "parameters" not in data:
            return _migrate_v1(data)
        return data

    @model_validator(mode="after")
    def _consistent(self):
        names = [p.name for p in self.parameters]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ValueError(f"parameter names must be unique: {', '.join(dup)}")
        ids = [r.id for r in self.rules]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"rule ids must be unique: {', '.join(dup)}")
        types = {p.name: p.type for p in self.parameters}
        for r in self.rules:
            if r.compare != "parameter" or r.operator == "is_read" or not r.enabled:
                continue                      # a switched-off rule may point at a removed parameter
            if r.parameter not in types:
                raise ValueError(f"rule {r.id!r}: no request parameter {r.parameter!r}")
            if r.target == "fields" and types[r.parameter] != "json":
                raise ValueError(f"rule {r.id!r}: target 'fields' needs a JSON parameter")
        shared = {r.id for r in self.rules if r.scope == "all"}
        for fam, ps in self.programmes.items():
            if not _SCOPE.match(fam) or fam == "all":
                raise ValueError(f"programmes: {fam!r} is not a programme id")
            ps.shared_off = [i for i in dict.fromkeys(ps.shared_off) if i in shared]
        return self

    def parameter(self, name: str) -> RequestParameter | None:
        return next((p for p in self.parameters if p.name == name), None)

    def rules_for(self, family: str | None) -> list[CustomRule]:
        """Enabled rules that run for a card recognised as `family` (None: no card): shared first."""
        ps = self.programmes.get(family) if family else None
        shared = [r for r in self.rules if r.enabled and r.scope == "all"
                  and not (ps and r.id in ps.shared_off)]
        own = [r for r in self.rules if r.enabled and family and r.scope == family] if not ps or ps.enabled else []
        return shared + own
