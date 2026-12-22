"""AI classification settings, managed at runtime (GET/PATCH/DELETE /v1/ai/config) and stored in Qdrant.

The AI is an optional extra opinion on WHICH card a photo shows. It never replaces the evidence
(keywords, DINOv2 similarity, ORB geometry, colour):

  mode=tie_break  the AI is asked only when the evidence cannot separate the top candidates
                  (AMBIGUOUS_CARD_TYPE / AMBIGUOUS_VARIANT otherwise). It may only pick a candidate
                  that already scores at least `min_evidence`.
  mode=signal     the AI is asked on every request with candidates; its answer becomes a weighted
                  extra signal (`weight`) in the family and variant scores.

Off (enabled=false, the default) means no AI call and exactly the same results as without the feature.
A card whose decision the AI changed gets the reason AI_ASSISTED (-> REVIEW) while
`review_ai_decisions` is true (default), until an evaluation shows the AI can be trusted.

OCR + AI (fields_enabled, off by default) is a separate switch on the same connection, added on top of
the unchanged pipeline:
  * fields the marked field box could not read (layout box or box crop) are asked from the model with
    the full-card OCR text and the programme's field definitions; every answer is re-checked (the
    field's regex, fields_min_confidence and, by default, the value must appear in the OCR text);
  * fields_card_type: when classification cannot recognise the card, the model is asked which
    programme the OCR text shows; such a card is never accepted automatically (AI_CARD_TYPE -> REVIEW).
message_enabled: the model writes the `message` of a REJECT result from its reasons (otherwise the
message is built from the reasons without AI). See docs/AI_CLASSIFICATION.md.

The secret key is write-only: the API returns only whether it is set and its last 4 characters.
"""
from __future__ import annotations

import ipaddress
import socket
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .request import MessageRequest, OcrAiRequest

PRIVATE_SUFFIXES = (".local", ".internal", ".lan", ".corp", ".home.arpa", ".localdomain", ".intranet", ".private")


class AiConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    provider: Literal["openai", "ollama"] = "openai"   # openai = any OpenAI-compatible server (vLLM, LM Studio, LocalAI, llama.cpp, Ollama /v1)
    endpoint: str = ""                                  # base URL, e.g. http://vlm:11434 or http://llm.internal:8000/v1
    model: str = ""                                     # e.g. qwen2.5vl:7b
    api_key: str = ""                                   # sent as "Authorization: Bearer <key>"; write-only
    mode: Literal["tie_break", "signal"] = "tie_break"
    weight: float = Field(0.20, ge=0, le=0.5)           # signal mode: AI share of the family / variant score
    min_confidence: float = Field(0.70, ge=0, le=1)     # AI answers below this are ignored
    min_evidence: float = Field(0.30, ge=0, le=1)       # tie-break: the AI may only pick a candidate scoring >= this
    max_candidates: int = Field(5, ge=2, le=10)         # candidates shown to the AI (from the evidence ranking)
    review_ai_decisions: bool = True                    # AI changed the decision -> reason AI_ASSISTED (REVIEW)
    send_ocr_text: bool = True                          # include the OCR text in the prompt
    timeout_s: float = Field(20, gt=0, le=120)
    # OCR + AI: fields the field box could not read, and the card type when classification fails
    fields_enabled: bool = False                        # independent of `enabled` (classification)
    fields_min_confidence: float = Field(0.70, ge=0, le=1)     # AI answers below this are ignored
    fields_require_in_text: bool = True                 # a field value must appear in the OCR text (no invented values)
    fields_review: bool = False                         # a field read by the AI -> reason AI_FIELDS (REVIEW)
    fields_card_type: bool = True                       # classification failed -> ask the card type (AI_CARD_TYPE, REVIEW)
    # the `message` of a REJECT result, written by the model from the reasons
    message_enabled: bool = False
    # how the OCR + AI and message requests are made (model, sampling, tokens, instructions, languages)
    ocr_ai_request: OcrAiRequest = Field(default_factory=OcrAiRequest)
    message_request: MessageRequest = Field(default_factory=MessageRequest)

    @model_validator(mode="before")
    @classmethod
    def _drop_removed_keys(cls, data):
        """fields_threshold was removed (fields are asked when the field box could not read them); a
        stored config that still has it stays valid."""
        if isinstance(data, dict) and "fields_threshold" in data:
            data = {k: v for k, v in data.items() if k != "fields_threshold"}
        return data

    @field_validator("endpoint")
    @classmethod
    def _endpoint_shape(cls, v: str) -> str:
        v = (v or "").strip().rstrip("/")
        if v:
            u = urlparse(v)
            if u.scheme not in ("http", "https") or not u.hostname:
                raise ValueError("endpoint must be an http(s) URL, e.g. http://vlm:11434")
            if u.username or u.password:
                raise ValueError("put credentials in api_key, not in the endpoint URL")
        return v

    @property
    def ready(self) -> bool:
        """AI classification switched on and fully configured."""
        return self.enabled and bool(self.endpoint) and bool(self.model)

    @property
    def fields_ready(self) -> bool:
        """AI field extraction switched on and the connection configured."""
        return self.fields_enabled and bool(self.endpoint) and bool(self.model)

    @property
    def message_ready(self) -> bool:
        """AI rejection messages switched on and the connection configured."""
        return self.message_enabled and bool(self.endpoint) and bool(self.model)


SECRET_FIELDS = {"api_key"}


def public_view(cfg: AiConfig) -> dict:
    """The config as the API returns it: secret replaced by api_key_set / api_key_hint."""
    d = cfg.model_dump(exclude=SECRET_FIELDS)
    d["api_key_set"] = bool(cfg.api_key)
    d["api_key_hint"] = ("…" + cfg.api_key[-4:]) if len(cfg.api_key) >= 8 else ("set" if cfg.api_key else None)
    d["ready"] = cfg.ready
    d["fields_ready"] = cfg.fields_ready
    d["message_ready"] = cfg.message_ready
    return d


class EndpointNotAllowed(ValueError):
    pass


def _private_ip(ip: str) -> bool:
    a = ipaddress.ip_address(ip)
    return a.is_private or a.is_loopback or a.is_link_local


def _ip_or_none(host: str):
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def check_endpoint(endpoint: str, allow_public: bool) -> None:
    """Thumb rule of this platform: no public AI APIs. The endpoint must be inside the private network:
    a private / loopback IP, a single-label service name (docker: http://vlm:11434), a private suffix
    (.internal, .local, .lan, .corp ...), or a name that resolves only to private addresses.
    settings.yaml ai.allow_public_endpoints=true (startup only, not changeable through the API) lifts this."""
    if not endpoint or allow_public:
        return
    host = urlparse(endpoint).hostname or ""
    if _ip_or_none(host) is not None:                     # an IP literal: private or not, nothing to resolve
        if _private_ip(host):
            return
        raise _deny(host)
    if "." not in host or host.lower().endswith(PRIVATE_SUFFIXES) or host.lower() == "localhost":
        return
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except OSError:
        raise EndpointNotAllowed(f"cannot resolve {host}: use an internal service name or a private IP")
    if addrs and all(_private_ip(a.split("%")[0]) for a in addrs):
        return
    raise _deny(host)


def _deny(host: str) -> EndpointNotAllowed:
    return EndpointNotAllowed(
        f"{host} is outside the private network. This platform must not send card photos to public AI "
        "services; use a self-hosted endpoint (e.g. Ollama or vLLM on your network). To allow it anyway, "
        "set ai.allow_public_endpoints: true in config/settings.yaml and restart.")
