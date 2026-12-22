"""AI classification, OCR + AI (fields and card type) and AI messages: switch them on/off and set the connection (endpoint, model, secret key) and how its
answer is used. Stored in Qdrant; every replica applies a change within qdrant.refresh_seconds.

GET    /v1/ai/config   current config; the secret key is never returned (api_key_set / api_key_hint)
PATCH  /v1/ai/config   change some keys; "api_key": "" clears the key, leaving it out keeps it
DELETE /v1/ai/config   back to the defaults (every AI feature off, connection and key removed)
POST   /v1/ai/test     check the endpoint, key and model with a tiny text-only request (no card photo);
                       the body may carry unsaved changes to test before saving them
POST   /v1/ai/config/recommended   {"section": "ocr_ai_request" | "message_request"}: back to the recommended values
POST   /v1/ai/try/fields           OCR text + a programme -> the fields request and what would be used
POST   /v1/ai/try/card-type        OCR text -> the card type request and what would be used
POST   /v1/ai/try/message          reasons -> the message in each language (AI and built from the reasons)
The Try endpoints send one request with the saved settings, or unsaved ones in "settings"; nothing is
stored and no run is made.
"""
from __future__ import annotations

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from ...agent import CardAgent
from ...ai.classifier import AiClassifier
from ...ai.classifier import parse_json
from ...ai.config import AiConfig, EndpointNotAllowed, check_endpoint, public_view
from ...ai.fields import FIXED_CARD_TYPE, FIXED_FIELDS, _answer, ai_card_type, ai_read_fields
from ...ai.messages import BUILTIN, FIXED_MESSAGE, STATUSES, build_messages, from_reasons
from ...ai.request import (MessageRequest, OcrAiRequest, check_languages, languages_view, recommended,
                           recommended_instructions)
from ...settings import get_settings
from ..deps import agent, audit, require_admin

router = APIRouter(prefix="/v1/ai", tags=["ai"], dependencies=[Depends(require_admin)])
SECTIONS = {"ocr_ai_request": OcrAiRequest, "message_request": MessageRequest}

EXAMPLE = {"enabled": True, "provider": "openai", "endpoint": "http://vlm:11434/v1", "model": "qwen2.5vl:7b",
           "api_key": "<secret>", "mode": "tie_break"}


def _view(a: CardAgent) -> dict:
    cfg = a.ai_store.get()
    client = a.ai or a.ai_fields or a.ai_message
    return {"config": public_view(cfg), "active": a.ai is not None, "fields_active": a.ai_fields is not None,
            "message_active": a.ai_message is not None,
            "circuit_open": bool(client and client.circuit_open), "updated_at": a.ai_store.updated_at(),
            "allow_public_endpoints": get_settings().ai.allow_public_endpoints,
            "recommended": recommended(), "recommended_instructions": recommended_instructions(),
            "fixed_prompt": {"fields": FIXED_FIELDS, "card_type": FIXED_CARD_TYPE, "message": FIXED_MESSAGE},
            "languages": languages_view(),
            "modes": {"tie_break": "asked only when the evidence cannot separate the top candidates",
                      "signal": "asked on every request; weighted extra signal in the scores"}}


def _merged(current: AiConfig, patch: dict) -> AiConfig:
    if not isinstance(patch, dict):
        raise HTTPException(422, "body must be a JSON object, e.g. {\"enabled\": true}")
    unknown = set(patch) - set(AiConfig.model_fields)
    if unknown:
        raise HTTPException(422, f"unknown keys: {', '.join(sorted(unknown))} "
                                 f"(allowed: {', '.join(AiConfig.model_fields)})")
    data = current.model_dump()
    for k, v in patch.items():
        if k in SECTIONS:                                         # a request block: some keys, or null = recommended
            if v is None:
                data[k] = SECTIONS[k]().model_dump()
            elif isinstance(v, dict):
                data[k] = {**data[k], **v}
            else:
                raise HTTPException(422, f"{k}: an object of settings, or null for the recommended values")
        elif v is None and k != "api_key":
            data[k] = AiConfig.model_fields[k].default           # null = back to the default
        else:
            data[k] = "" if (k == "api_key" and v is None) else v
    try:
        cfg = AiConfig.model_validate(data)
    except ValidationError as e:
        raise HTTPException(422, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))
    return cfg


def _check(cfg: AiConfig):
    if cfg.enabled and not (cfg.endpoint and cfg.model):
        raise HTTPException(422, "to switch AI classification on, set endpoint and model first")
    if cfg.fields_enabled and not (cfg.endpoint and cfg.model):
        raise HTTPException(422, "to switch OCR + AI on, set endpoint and model first")
    if cfg.message_enabled and not (cfg.endpoint and cfg.model):
        raise HTTPException(422, "to switch AI messages on, set endpoint and model first")
    try:
        check_endpoint(cfg.endpoint, get_settings().ai.allow_public_endpoints)
    except EndpointNotAllowed as e:
        raise HTTPException(422, str(e))


@router.get("/config")
def get_ai_config(a: CardAgent = Depends(agent)):
    a.refresh_if_changed(force=True)
    return _view(a)


@router.patch("/config")
def patch_ai_config(patch: dict = Body(..., examples=[EXAMPLE]), a: CardAgent = Depends(agent)):
    a.refresh_if_changed(force=True)
    cfg = _merged(a.ai_store.get(), patch)
    _check(cfg)
    a.ai_store.put(cfg)
    a.reload()
    audit("patch_ai_config", changed=sorted(patch), enabled=cfg.enabled,
          api_key="changed" if "api_key" in patch else "unchanged")       # never log the key itself
    return _view(a)


@router.delete("/config")
def reset_ai_config(a: CardAgent = Depends(agent)):
    a.ai_store.put(AiConfig())
    a.reload()
    audit("reset_ai_config")
    return _view(a)


@router.post("/test")
async def test_ai(patch: dict | None = Body(None, examples=[{"endpoint": "http://vlm:11434/v1", "model": "qwen2.5vl:7b"}]),
                  a: CardAgent = Depends(agent)):
    cfg = _merged(a.ai_store.get(), patch or {})
    if not (cfg.endpoint and cfg.model):
        raise HTTPException(422, "set endpoint and model (saved, or in the request body) to test")
    try:
        check_endpoint(cfg.endpoint, get_settings().ai.allow_public_endpoints)
    except EndpointNotAllowed as e:
        raise HTTPException(422, str(e))
    s = get_settings().ai
    result = await run_in_threadpool(AiClassifier(cfg, s.circuit_breaker_failures, s.circuit_breaker_cooldown_s).test)
    audit("test_ai", ok=result["ok"])
    return result


@router.post("/config/recommended")
def recommended_ai_config(body: dict = Body(..., examples=[{"section": "message_request"}]), a: CardAgent = Depends(agent)):
    """Put one section's request settings back to the recommended values."""
    section = (body or {}).get("section") if isinstance(body, dict) else None
    if section not in SECTIONS:
        raise HTTPException(422, f"section: one of {', '.join(SECTIONS)}")
    a.refresh_if_changed(force=True)
    cfg = a.ai_store.get().model_copy(update={section: SECTIONS[section]()})
    a.ai_store.put(cfg)
    a.reload()
    audit("recommended_ai_config", section=section)
    return _view(a)


# ------------------------------------------------------------------ Try it (nothing stored)
def _try_client(a: CardAgent, body: dict, section: str) -> AiClassifier:
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a JSON object")
    cfg = a.ai_store.get()
    settings = body.get("settings")
    if settings is not None:
        if not isinstance(settings, dict):
            raise HTTPException(422, "settings: an object of request settings")
        cfg = _merged(cfg, {section: settings})
    if not (cfg.endpoint and cfg.model):
        raise HTTPException(422, "set the connection (endpoint and model) under AI classification first")
    try:
        check_endpoint(cfg.endpoint, get_settings().ai.allow_public_endpoints)
    except EndpointNotAllowed as e:
        raise HTTPException(422, str(e))
    s = get_settings().ai
    return AiClassifier(cfg, s.circuit_breaker_failures, s.circuit_breaker_cooldown_s)


def _text(body: dict) -> str:
    text = body.get("ocr_text")
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(422, "ocr_text: the OCR text to read from")
    return text


@router.post("/try/fields")
async def try_fields(body: dict = Body(..., examples=[{"family": "ae.fazaa", "ocr_text": "FAZAA\n2210 4577 83\nMARIAM YOUSEF"}]),
                     a: CardAgent = Depends(agent)):
    """Ask the fields of a programme from OCR text, with the saved or unsaved (settings) OCR + AI request
    settings. Every field asked counts as not read by the field box. Nothing is stored."""
    client = _try_client(a, body, "ocr_ai_request")
    text = _text(body)
    fam = a.state.families.get(str(body.get("family") or ""))
    if fam is None:
        raise HTTPException(422, "family: a programme id")
    names = body.get("fields") or [f.name for f in fam.fields]
    unknown = [n for n in names if n not in {f.name for f in fam.fields}]
    if unknown:
        raise HTTPException(422, f"fields: {fam.id} has no {', '.join(unknown)}")
    fields = {n: {"value": None, "confidence": 0.0, "source": "none", "valid_format": False, "captured": True} for n in names}
    info, trace = {"called": False, "status": "not_needed", "filled": [], "replaced": [], "confirmed": [], "rejected": {},
                   "ms": 0, "error": None}, {}
    await run_in_threadpool(ai_read_fields, client, fam, fields, [], info, names, trace, text)
    answer = _parse(trace.get("raw"))
    rows = []
    for n in names:
        value, conf = _answer(answer, n) if answer else (None, None)
        rows.append({"name": n, "value": value, "confidence": conf, "used": n in info["filled"],
                     "result": fields[n]["value"] if n in info["filled"] else None, "why": info["rejected"].get(n)})
    audit("try_ai_fields", family=fam.id, status=info["status"])
    return {"status": info["status"], "ms": info["ms"], "error": info["error"], "fields": rows,
            "request": trace.get("request"), "raw": trace.get("raw")}


@router.post("/try/card-type")
async def try_card_type(body: dict = Body(..., examples=[{"ocr_text": "FAZAA\nMEMBERSHIP CARD"}]), a: CardAgent = Depends(agent)):
    """Ask the card type from OCR text, offering every registered programme. Nothing is stored."""
    client = _try_client(a, body, "ocr_ai_request")
    text = _text(body)
    trace: dict = {}
    ct = await run_in_threadpool(lambda: ai_card_type(client, a.state.families, [], [], trace, text))
    answer = _parse(trace.get("raw")) or {}
    audit("try_ai_card_type", status=ct["status"])
    return {**ct, "used": ct["family"] is not None, "answered": answer.get("card_type", answer.get("family")),
            "why": None if ct["family"] else {"no_match": "not one of the registered programmes (or null)",
                                              "low_confidence": "below the minimum AI confidence"}.get(ct["status"], ct["status"]),
            "request": trace.get("request"), "raw": trace.get("raw")}


@router.post("/try/message")
async def try_message(body: dict = Body(..., examples=[{"reasons": ["GLARE", "SIDE_REQUIRED:back"], "languages": ["en", "ar"]}]),
                      a: CardAgent = Depends(agent)):
    """Write the result message for some reasons and a status (REJECT default, REVIEW, ACCEPT), with the
    saved or unsaved (settings) message request settings; also returns the messages built from the
    reasons. Nothing is stored."""
    client = _try_client(a, body, "message_request")
    reasons = body.get("reasons")
    if not isinstance(reasons, list) or not reasons or not all(isinstance(r, str) and r.strip() for r in reasons):
        raise HTTPException(422, "reasons: a list of reason codes, e.g. [\"GLARE\"]")
    status = body.get("status") or "REJECT"
    if status not in STATUSES:
        raise HTTPException(422, f"status: one of {', '.join(STATUSES)}")
    req = client.cfg.message_request
    langs = req.languages
    if body.get("languages"):
        try:
            langs = check_languages(body["languages"])
        except ValueError as e:
            raise HTTPException(422, f"languages: {e}") from None
    trace: dict = {}
    out = await run_in_threadpool(build_messages, {"reasons": reasons, "status": status}, client, req, langs, trace)
    audit("try_ai_message", status=out["ai"]["status"])
    return {**out, "status": status,
            "from_reasons": {c: from_reasons(reasons, None, c, req.next_step, status) for c in langs if c in BUILTIN},
            "request": trace.get("request"), "raw": trace.get("raw")}


def _parse(raw):
    try:
        return parse_json(raw) if raw else None
    except Exception:                                            # noqa: BLE001 - shown as raw only
        return None
