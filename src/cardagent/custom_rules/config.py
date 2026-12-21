"""Custom rules settings, managed at runtime (GET/PUT/PATCH /v1/rules/custom) and stored in Qdrant.

Custom rules run AFTER the pipeline has decided. They never change how a card is read or recognised:
they check the finished result and may only make the decision stricter (ACCEPT -> REVIEW/REJECT,
REVIEW -> REJECT). The pipeline's own decision is kept in the result (custom_rules.pipeline).

Two kinds of rule:
  * expectations sent by the caller with each request (default parameter names expected_card_type,
    expected_variant, expected_fields; the names can be changed here). These rules are checked only when
    the caller sends the parameter, so a request without them is decided exactly as before.
      card_type_match   the recognised programme must be the expected one   -> INVALID_CARD_TYPE
      variant_match     the recognised variant must be the expected one     -> INVALID_VARIANT
      fields_match      read field values must equal the expected values    -> INVALID_FIELD_VALUE
  * admin rules, checked on every request (optionally only for some programmes):
      field_required, field_equals, field_in, field_regex, min_confidence, expiry_min_days

Rules are settings, never code: nothing a caller or admin sends is executed.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RuleType = Literal["card_type_match", "variant_match", "fields_match",
                   "field_required", "field_equals", "field_in", "field_regex", "min_confidence", "expiry_min_days"]
EXPECTATION_TYPES = ("card_type_match", "variant_match", "fields_match")
DEFAULT_REASON = {"card_type_match": "INVALID_CARD_TYPE", "variant_match": "INVALID_VARIANT",
                  "fields_match": "INVALID_FIELD_VALUE", "field_required": "FIELD_MISSING",
                  "field_equals": "INVALID_FIELD_VALUE", "field_in": "INVALID_FIELD_VALUE",
                  "field_regex": "INVALID_FIELD_VALUE", "min_confidence": "LOW_CONFIDENCE",
                  "expiry_min_days": "EXPIRES_TOO_SOON"}
# form / query names the validate endpoints already use: a renamed parameter may not take one of them
RESERVED_PARAMS = frozenset({"image", "front", "back", "images", "request_id", "store", "mode"})
_PARAM = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,39}$")
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
_REASON = re.compile(r"^[A-Z][A-Z0-9_:]{0,59}$")


class ParamNames(BaseModel):
    """Names of the request parameters that carry the caller's expectations (form field or query)."""
    model_config = ConfigDict(extra="forbid")
    card_type: str = "expected_card_type"
    variant: str = "expected_variant"
    fields: str = "expected_fields"

    @model_validator(mode="after")
    def _names(self):
        names = [self.card_type, self.variant, self.fields]
        for n in names:
            if not _PARAM.match(n):
                raise ValueError(f"parameter name {n!r}: letters, digits, _ . - (max 40), starting with a letter")
            if n in RESERVED_PARAMS:
                raise ValueError(f"parameter name {n!r} is already used by the validate endpoint")
        if len(set(names)) != len(names):
            raise ValueError("the three parameter names must be different")
        return self


class CustomRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    name: str = Field("", max_length=80)
    enabled: bool = True
    type: RuleType
    families: list[str] = Field(default_factory=list, max_length=50)   # empty = every programme
    field: str | None = Field(None, max_length=60)                      # field_* and expiry_min_days
    value: str | None = Field(None, max_length=200)                     # field_equals
    values: list[str] = Field(default_factory=list, max_length=100)     # field_in
    pattern: str | None = Field(None, max_length=200)                   # field_regex (full match)
    target: Literal["family", "variant"] = "family"                     # min_confidence
    min: float | None = Field(None, ge=0, le=1)                         # min_confidence
    days: int | None = Field(None, ge=0, le=3650)                       # expiry_min_days
    outcome: Literal["REJECT", "REVIEW"] = "REJECT"
    reason: str = ""                                                    # default per type (DEFAULT_REASON)
    message: str = Field("", max_length=200)                            # shown with a failed check

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not _ID.match(v):
            raise ValueError("id: lower-case letters, digits, _ and - (max 40)")
        return v

    @model_validator(mode="after")
    def _check(self):
        self.reason = self.reason or DEFAULT_REASON[self.type]
        if not _REASON.match(self.reason):
            raise ValueError("reason: upper-case letters, digits, _ and : (max 60), e.g. INVALID_CARD_TYPE")
        t = self.type
        if t in ("field_required", "field_equals", "field_in", "field_regex", "expiry_min_days") and not self.field:
            raise ValueError(f"{t}: set 'field'")
        if t == "field_equals" and self.value is None:
            raise ValueError("field_equals: set 'value'")
        if t == "field_in" and not self.values:
            raise ValueError("field_in: set 'values'")
        if t == "field_regex":
            if not self.pattern:
                raise ValueError("field_regex: set 'pattern'")
            try:
                re.compile(self.pattern)
            except re.error as e:
                raise ValueError(f"field_regex: invalid pattern ({e})") from None
        if t == "min_confidence" and self.min is None:
            raise ValueError("min_confidence: set 'min' (0-1)")
        if t == "expiry_min_days" and self.days is None:
            raise ValueError("expiry_min_days: set 'days'")
        return self


def default_rules() -> list[CustomRule]:
    """The three expectation checks. They do nothing unless the caller sends the parameter."""
    return [CustomRule(id="card_type_match", name="Expected card type", type="card_type_match",
                       message="The card is not the expected card type"),
            CustomRule(id="variant_match", name="Expected variant", type="variant_match",
                       message="The card is not the expected variant"),
            CustomRule(id="fields_match", name="Expected field values", type="fields_match",
                       message="A field does not have the expected value")]


class CustomRulesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True                     # false: no rule is checked and the parameters are ignored
    params: ParamNames = Field(default_factory=ParamNames)
    rules: list[CustomRule] = Field(default_factory=default_rules, max_length=100)

    @model_validator(mode="after")
    def _unique(self):
        ids = [r.id for r in self.rules]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"rule ids must be unique: {', '.join(dup)}")
        return self
