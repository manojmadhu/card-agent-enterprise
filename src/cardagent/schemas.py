"""Public output contract. Export JSON Schema with: python -m cardagent.schemas > result.schema.json"""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel

SCHEMA_VERSION = "2.2"          # 2.2: optional `ai` block (AI classification); 2.1: two-sided cards. Both additive
Status = Literal["ACCEPT", "REVIEW", "REJECT"]
Side = Literal["front", "back"]


class CardInfo(BaseModel):
    family: str
    family_name: str
    country: str
    issuer: str
    family_confidence: float
    variant: str | None
    variant_name: str | None
    variant_confidence: float


class FieldResult(BaseModel):
    value: str | None
    confidence: float
    source: Literal["ocr_layout", "ocr_roi", "ocr_label", "ocr_fulltext", "vlm", "ai", "none"]   # ai: OCR + AI
    valid_format: bool
    valid_until: str | None = None    # ISO date, expiry fields only
    side: Side = "front"               # card side the field is printed on
    box: list[float] | None = None     # where the value was read: x0,y0,x1,y1 as fractions of the reference card
    layout: Literal["card", "reference"] | None = None   # field box from the card definition or that reference image


class RuleResult(BaseModel):
    rule: str
    field: str
    critical: bool
    result: Literal["pass", "fail", "skip"]
    detail: str | None = None


class Candidate(BaseModel):
    id: str
    score: float
    signals: dict[str, float]


class QualityInfo(BaseModel):
    width: int
    height: int
    sharpness: float | None = None     # contrast-normalised sharpness (the gate's measure)
    min_sharpness: float | None = None # threshold it was compared with
    blur: float                        # raw Laplacian variance (legacy measure)
    brightness: float
    glare_ratio: float
    passed: bool
    issues: list[str]
    card_detected: bool | None = None  # outline found and perspective corrected (null: straighten off)
    detector: str | None = None        # colour | edges | frame (already cropped to the card) | none | off
    straighten: bool | None = None     # straightening on for this photo (setting or the request's straighten=)
    rotation: int | None = None
    aligned_to_reference: bool | None = None


class PhotoInfo(BaseModel):
    """One uploaded photo and what it was used for."""
    photo: int                         # 0-based position in the request
    upload: str                        # form field it came in: image | front | back | images
    declared: Side | None = None       # side named by the upload field (front/back), else null
    side: Side | None = None           # side this photo was used as; null = not used
    status: Literal["used", "not_used", "retake", "invalid"]
    side_corrected: bool = False       # the photo shows the other side than declared (uploads swapped)
    quality: QualityInfo | None = None
    reference_id: str | None = None    # reference image it was aligned to
    inliers: int | None = None         # RANSAC inliers against that reference
    fields: list[str] = []             # fields read from this photo


class AiInfo(BaseModel):
    """What the optional AI classifier did for this request (absent when AI classification is off)."""
    mode: Literal["tie_break", "signal"]
    model: str
    called: bool = False             # tie_break mode calls the AI only when the evidence is ambiguous
    calls: int = 0
    status: str | None = None        # ok | no_match | low_confidence | error | circuit_open (last call)
    family: str | None = None        # the AI's answer (a candidate id) - not necessarily the decision
    variant: str | None = None
    confidence: float = 0.0
    changed: list[Literal["family", "variant"]] = []   # decisions that differ from the evidence-only result
    ms: int = 0
    error: str | None = None


class AiCardTypeInfo(BaseModel):
    """OCR + AI card type: asked only when classification could not recognise the card."""
    called: bool = False
    status: str = "no_text"          # ok | no_match | low_confidence | no_text | error | circuit_open
    family: str | None = None        # the programme the AI named (used: the card goes to REVIEW, AI_CARD_TYPE)
    confidence: float = 0.0
    ms: int = 0
    error: str | None = None


class AiFieldsInfo(BaseModel):
    """What OCR + AI did for this request (absent while it is off)."""
    model: str
    called: bool = False             # the field request was sent
    status: str = "no_card"          # no_card | not_needed | no_text | ok | error | circuit_open (field request)
    asked: list[str] = []            # fields the marked field box could not read
    filled: list[str] = []           # no valid value before, value from the AI now
    replaced: list[str] = []         # a value read next to the label / anywhere on the card, replaced by the AI's
    confirmed: list[str] = []        # the AI read the same value: kept, confidence raised
    rejected: dict[str, str] = {}    # field -> why the answer was not used
    ms: int = 0
    error: str | None = None
    card_type: AiCardTypeInfo | None = None   # set when classification failed and the card type was asked


class CustomRuleCheck(BaseModel):
    rule: str
    name: str
    scope: str = "all"                   # "all" (shared rule) or the programme id the rule belongs to
    target: str | None = None            # programme, variant, country, issuer, field, fields, *_confidence
    operator: str | None = None
    passed: bool
    expected: Any = None
    actual: Any = None
    detail: str | None = None
    outcome: Literal["REJECT", "REVIEW"] | None = None   # failed checks only
    reason: str | None = None
    message: str | None = None


class PipelineDecision(BaseModel):
    status: Status
    reasons: list[str]


class CustomRulesInfo(BaseModel):
    """Custom rules checked after the pipeline (docs/CUSTOM_RULES.md). Present only when a rule applied
    or the caller sent parameters. The top-level status/reasons are the final decision; `pipeline` is
    the pipeline's own decision, unchanged."""
    status: Literal["pass", "fail"]
    changed: bool                         # the final status differs from the pipeline's
    programme: str | None = None          # the programme whose rules ran with the shared ones; None = shared only
    programme_rules: bool = False         # that programme's own rules ran (false: switched off, or no card)
    pipeline: PipelineDecision
    expected: dict[str, Any] = {}
    results: list[CustomRuleCheck] = []
    version: str | None = None            # when the rules were last changed


class ValidationResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    request_id: str
    run_id: str | None = None          # id in the run history (GET /v1/runs/{run_id}); null when runs are disabled
    status: Status
    reasons: list[str]
    card: CardInfo | None = None
    fields: dict[str, FieldResult] = {}
    validation: list[RuleResult] = []
    quality: QualityInfo | None = None   # of the main photo (front when present); every photo: `photos`
    photos: list[PhotoInfo] = []
    missing_sides: list[Side] = []       # sides the card needs but no usable photo shows
    candidates: dict[str, list[Candidate]] = {}
    ai: AiInfo | None = None             # schema 2.2
    ai_fields: AiFieldsInfo | None = None   # OCR + AI; additive, schema 2.2
    message: str | None = None           # REJECT: one text for the person who sent the card, from the reasons
    message_lang: str | None = None      # the language of `message` (the main or the caller's first one)
    messages: dict[str, str] | None = None   # REJECT: the message in every language available {code: text}
    message_source: Literal["ai", "reasons"] | None = None   # how `message` was made: the AI model, or the reasons
    custom_rules: CustomRulesInfo | None = None   # checked after the pipeline; additive, schema 2.2
    model_versions: dict[str, str] = {}
    timings_ms: dict[str, int] = {}
    processing_ms: int = 0


if __name__ == "__main__":
    print(json.dumps(ValidationResult.model_json_schema(), indent=2))
