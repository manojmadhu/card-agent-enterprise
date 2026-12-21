"""AI classification, OCR + AI (fields and card type) and AI messages: switch them on/off and set the connection (endpoint, model, secret key) and how its
answer is used. Stored in Qdrant; every replica applies a change within qdrant.refresh_seconds.

GET    /v1/ai/config   current config; the secret key is never returned (api_key_set / api_key_hint)
PATCH  /v1/ai/config   change some keys; "api_key": "" clears the key, leaving it out keeps it
DELETE /v1/ai/config   back to the defaults (every AI feature off, connection and key removed)
POST   /v1/ai/test     check the endpoint, key and model with a tiny text-only request (no card photo);
                       the body may carry unsaved changes to test before saving them
"""
from __future__ import annotations

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from ...agent import CardAgent
from ...ai.classifier import AiClassifier
from ...ai.config import AiConfig, EndpointNotAllowed, check_endpoint, public_view
from ...settings import get_settings
from ..deps import agent, audit, require_admin

router = APIRouter(prefix="/v1/ai", tags=["ai"], dependencies=[Depends(require_admin)])

EXAMPLE = {"enabled": True, "provider": "openai", "endpoint": "http://vlm:11434/v1", "model": "qwen2.5vl:7b",
           "api_key": "<secret>", "mode": "tie_break"}


def _view(a: CardAgent) -> dict:
    cfg = a.ai_store.get()
    client = a.ai or a.ai_fields or a.ai_message
    return {"config": public_view(cfg), "active": a.ai is not None, "fields_active": a.ai_fields is not None,
            "message_active": a.ai_message is not None,
            "circuit_open": bool(client and client.circuit_open), "updated_at": a.ai_store.updated_at(),
            "allow_public_endpoints": get_settings().ai.allow_public_endpoints,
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
        if v is None and k != "api_key":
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
