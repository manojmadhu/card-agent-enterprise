"""Live requests (admin): validations in progress and just finished, from every API worker and replica.

GET /v1/live              newest first: id, request_id, source (api / stream), client, started_at, state
                          (running, done, failed, interrupted), current step, done_steps of 11, status,
                          run_id, elapsed_ms; and `running` (count)
GET /v1/live/{id}         the same plus `snapshot`: {steps, normalisedUrl, photos, result} - what the stream
                          sends, so the console shows it with the Validate page's view

settings.yaml live.*: enabled, track_api (POST /v1/cards/validate too), interval_s, keep_s, stale_s.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from ...agent import CardAgent
from ...live.hub import LiveHub, LiveRun
from ...pipeline.trace import StepTrace
from ...settings import get_settings
from ..deps import STATE, agent, require_admin

log = logging.getLogger("cardagent.live")
router = APIRouter(prefix="/v1/live", tags=["live"], dependencies=[Depends(require_admin)])


def hub(a: CardAgent) -> LiveHub:
    h = STATE.get("live")
    if h is None or h.cs is not a.store:
        h = LiveHub(a.store, get_settings().live)
        STATE["live"] = h
    return h


def live_start(a: CardAgent, photos, request_id: str | None, source: str, client: str | None) -> LiveRun | None:
    """A live run for this validation, or None (live.enabled off, or track_api off for "api"). Never raises."""
    try:
        cfg = get_settings().live
        if not cfg.enabled or (source == "api" and not cfg.track_api):
            return None
        labels = [ph.declared or f"photo {i + 1}" for i, ph in enumerate(photos)]
        trace = StepTrace(a.s, a.state.families, a.state.ref_count, photos=labels)
        return hub(a).start(trace, request_id, source, client, labels)
    except Exception:                                            # noqa: BLE001 - never break a validation
        log.warning("live run not started", exc_info=True)
        return None


@router.get("")
async def list_live(limit: int = Query(50, ge=1, le=200), a: CardAgent = Depends(agent)):
    items = await run_in_threadpool(hub(a).list, limit)
    return {"items": items, "running": sum(1 for x in items if x["state"] == "running"),
            "enabled": get_settings().live.enabled}


@router.get("/{live_id}")
async def get_live(live_id: str, a: CardAgent = Depends(agent)):
    item = await run_in_threadpool(hub(a).get, live_id)
    if not item:
        raise HTTPException(404, "live request not found (finished requests are kept for live.keep_s)")
    return item
