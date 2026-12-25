"""Result webhook (admin): every finished validation is also POSTed to a configured URL, with an API key
header. The real-time response is unchanged: deliveries are queued and sent in the background.

GET    /v1/webhook                               config (the key is never returned: api_key_set / api_key_hint)
PATCH  /v1/webhook                               partial update; api_key "" removes the key, omitted keeps it
DELETE /v1/webhook                               back to defaults (off)
POST   /v1/webhook/test                          {"settings"?: {...unsaved}} -> one POST of a test event, now
GET    /v1/webhook/deliveries?limit=&state=      recent deliveries, newest first (no result data)
POST   /v1/webhook/deliveries/{id}/resend        send the stored run's result again (a new delivery)

Which results are sent: those of POST /v1/cards/validate and /validate/stream (after custom rules and the
message, with run_id when stored), whose status is in `statuses`. A replay from the idempotency cache is
not sent again. Details in docs/API.md section 12.
"""
from __future__ import annotations

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from ...agent import CardAgent
from ...settings import get_settings
from ...webhook.config import WebhookConfig, public_view, safe_url
from ...webhook.sender import Dispatcher, check_url, new_delivery_id, post
from ...webhook.store import DeliveryLog, WebhookStore
from ..deps import STATE, agent, audit, require_admin

router = APIRouter(prefix="/v1/webhook", tags=["webhook"], dependencies=[Depends(require_admin)])


def dispatcher(a: CardAgent) -> Dispatcher:
    d = STATE.get("webhook")
    if d is None or d.store.cs is not a.store:
        s = get_settings()
        d = Dispatcher(WebhookStore(a.store, ttl=s.qdrant.refresh_seconds), DeliveryLog(a.store, s.webhook.log_size),
                       workers=s.webhook.workers, queue_size=s.webhook.queue_size)
        STATE["webhook"] = d
    return d


def notify_result(a: CardAgent, result: dict, source: str) -> None:
    """Called by the validate endpoints with the final response; queues it when the webhook is on.
    Never raises and never changes the result."""
    try:
        dispatcher(a).notify(result, source)
    except Exception:                                            # noqa: BLE001
        import logging
        logging.getLogger("cardagent.webhook").exception("webhook notify failed")


def _merged(cfg: WebhookConfig, patch: dict) -> WebhookConfig:
    if not isinstance(patch, dict):
        raise HTTPException(422, "a JSON object with the fields to change")
    unknown = set(patch) - set(WebhookConfig.model_fields)
    if unknown:
        raise HTTPException(422, f"unknown fields: {', '.join(sorted(unknown))}")
    data = cfg.model_dump()
    data.update(patch)
    try:
        new = WebhookConfig.model_validate(data)
        check_url(new.url, get_settings().webhook.allow_insecure_public)
    except ValidationError as e:
        raise HTTPException(422, "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors()))
    except ValueError as e:
        raise HTTPException(422, str(e))
    return new


def _view(a: CardAgent) -> dict:
    d = dispatcher(a)
    return {"config": public_view(d.store.get(fresh=True)), "updated_at": d.store.updated_at(),
            "queued": d.q.qsize(), "allow_insecure_public": get_settings().webhook.allow_insecure_public}


@router.get("")
def get_webhook(a: CardAgent = Depends(agent)):
    return _view(a)


@router.patch("")
def patch_webhook(patch: dict = Body(...), a: CardAgent = Depends(agent)):
    d = dispatcher(a)
    cfg = _merged(d.store.get(fresh=True), patch)
    d.store.put(cfg)
    audit("webhook_config", enabled=cfg.enabled, url=safe_url(cfg.url) if cfg.url else None,
          key_changed="api_key" in patch)
    return _view(a)


@router.delete("")
def reset_webhook(a: CardAgent = Depends(agent)):
    dispatcher(a).store.put(WebhookConfig())
    audit("webhook_reset")
    return _view(a)


SAMPLE = {"schema_version": "2.2", "request_id": "webhook-test", "run_id": None, "status": "ACCEPT", "reasons": [],
          "card": {"family": "test.sample", "family_name": "Test card", "variant": "standard"},
          "fields": {"card_number": {"value": "0000000000", "confidence": 1.0}}, "message": None,
          "note": "A test event from Card Agent (Admin -> Webhook -> Send test). Not a real validation."}


@router.post("/test")
async def test_webhook(body: dict | None = Body(None), a: CardAgent = Depends(agent)):
    """One POST of a test event ("webhook.test") with the saved settings, or unsaved ones in
    body.settings (e.g. from the console before Save). Nothing is stored."""
    body = body or {}
    d = dispatcher(a)
    cfg = _merged(d.store.get(fresh=True), {**(body.get("settings") or {}), "enabled": False})
    if not cfg.url:
        raise HTTPException(422, "url: set the webhook URL first")
    import json
    from datetime import datetime, timezone
    did = new_delivery_id()
    payload = {"event": "webhook.test", "delivery_id": did, "created_at": datetime.now(timezone.utc).isoformat(),
               "source": "test", "request_id": SAMPLE["request_id"], "run_id": None, "status": "ACCEPT", "result": SAMPLE}
    r = await run_in_threadpool(post, cfg, json.dumps(payload).encode(), "webhook.test", did, 1)
    audit("webhook_test", ok=r["ok"], http_status=r["http_status"])
    headers = {"Content-Type": "application/json", "X-CardAgent-Event": "webhook.test", "X-CardAgent-Delivery": did}
    if cfg.api_key:
        headers[cfg.auth_header] = f"{cfg.auth_prefix}{'•' * 6}{cfg.api_key[-4:] if len(cfg.api_key) >= 8 else ''}"
    return {**{k: r[k] for k in ("ok", "http_status", "ms", "response", "error")},
            "request": {"method": "POST", "url": safe_url(cfg.url), "headers": headers}, "payload": payload}


@router.get("/deliveries")
def deliveries(limit: int = Query(50, ge=1, le=500), state: str | None = Query(None), a: CardAgent = Depends(agent)):
    if state and state not in ("queued", "retrying", "delivered", "failed"):
        raise HTTPException(422, "state: queued, retrying, delivered or failed")
    items = dispatcher(a).dlog.list(limit, state)
    return {"items": items, "count": len(items)}


@router.post("/deliveries/{delivery_id}/resend", status_code=202)
async def resend(delivery_id: str, a: CardAgent = Depends(agent)):
    """Send the result of the delivery's run again (as a new delivery, with resend_of)."""
    d = dispatcher(a)
    rec = d.dlog.get(delivery_id)
    if not rec:
        raise HTTPException(404, "delivery not found")
    if not d.store.get(fresh=True).enabled:
        raise HTTPException(409, "the webhook is switched off")
    run = await run_in_threadpool(a.runs.get, rec["run_id"]) if rec.get("run_id") else None
    if not run or not run.get("result"):
        raise HTTPException(409, "the result is not available: the run was not stored (store=false) or was deleted")
    result = {**run["result"], "run_id": rec["run_id"]}          # as the caller got it (run_id is set after storing)
    new = d.notify(result, "resend", resend_of=delivery_id)
    if not new:
        raise HTTPException(409, f"status {run['result'].get('status')} is not sent (statuses)")
    audit("webhook_resend", delivery=delivery_id, new=new)
    return {"delivery_id": new}
