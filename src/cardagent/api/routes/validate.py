"""Validation: one card in (one photo, or one photo per side) -> one decision out, plain or streamed.

Upload fields (multipart), up to 2 photos per request:
  image          one photo, side detected automatically (the original API, unchanged)
  front, back    a photo of that side (the label is trusted unless the photo clearly shows the other side)
  images         1-2 photos, sides detected automatically

Optional request parameters for the custom rules (docs/CUSTOM_RULES.md), form field or query parameter.
The admin defines them (/v1/rules/custom/parameters); the defaults:
  expected_card_type   programme id or name (several allowed, comma separated) -> INVALID_CARD_TYPE if not
  expected_variant     variant id or name                                       -> INVALID_VARIANT if not
  expected_fields      JSON object of field values, e.g. {"card_number": "2210457783"}
Custom rules (shared, then the recognised programme's own) are checked after the pipeline, before the
result is stored and returned. A result with reasons then gets `message` / `messages`; message_lang
(e.g. ar or ar,en) picks the languages for one request. straighten=true|false overrides the setting
normalise.straighten for one request (false: photos used as taken, e.g. already cropped to the card).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from ...agent import MAX_PHOTOS, CardAgent, Photo
from ...ai.config import AiConfig
from ...ai.messages import build_messages
from ...ai.request import check_languages
from ...custom_rules import CustomRulesConfig, apply_custom_rules, read_expected
from ...custom_rules.engine import ExpectedError
from ...observability import telemetry as tm
from ...observability.telemetry import audit_record
from ...pipeline.trace import STEPS, StepTrace
from ...schemas import ValidationResult
from ...settings import get_settings
from ..deps import STATE, agent, read_image, require_client
from .live import live_start
from .webhook import notify_result

log = logging.getLogger("cardagent.api")
router = APIRouter(prefix="/v1", tags=["validation"])


async def read_photos(image: UploadFile | None, front: UploadFile | None, back: UploadFile | None,
                      images: list[UploadFile] | None) -> list[Photo]:
    """Upload fields -> photos in processing order: front, back, image, images."""
    parts = [(f, "front", "front") for f in [front] if f] + [(f, "back", "back") for f in [back] if f] \
        + [(f, None, "image") for f in [image] if f] + [(f, None, "images") for f in (images or []) if f]
    if not parts:
        raise HTTPException(422, "send a card photo: field 'image', or 'front' and/or 'back', or 'images'")
    if len(parts) > MAX_PHOTOS:
        raise HTTPException(422, f"at most {MAX_PHOTOS} photos per request (one card, front and back)")
    return [Photo(await read_image(f), declared, upload) for f, declared, upload in parts]


async def read_expectations(request: Request, a: CardAgent) -> dict:
    """The request parameters the caller sent for the custom rules, by the configured names (form field
    first, then query parameter), parsed by type. Empty when none were sent or custom rules are off;
    422 for a malformed value or a required parameter not sent."""
    a.refresh_if_changed()
    cfg = a.custom_rules or CustomRulesConfig()
    form = await request.form()                                  # already parsed for the photos (cached)
    values = {k: v for k, v in request.query_params.items()}
    values.update({k: v for k, v in form.items() if isinstance(v, str)})
    try:
        return read_expected(values, cfg)
    except ExpectedError as e:
        raise HTTPException(422, str(e)) from None


def apply_rules(a: CardAgent, result: dict, expected: dict, langs: list[str] | None = None) -> dict:
    """Custom rules on the finished pipeline result (the pipeline itself is not involved), then the
    message, from the final reasons (every result with a reason)."""
    cfg = a.custom_rules or CustomRulesConfig()
    result = apply_custom_rules(result, cfg, expected, version=a.custom_rules_version)
    return add_message(a, result, langs)


def add_message(a: CardAgent, result: dict, langs: list[str] | None = None) -> dict:
    """Any result with at least one reason (REJECT, REVIEW, ...): one message from all the reasons, worded
    for its status, in each language (message_request.languages, or the caller's message_lang), written
    by the AI model when message_enabled (and it answers), otherwise built from the reasons. No reasons:
    no message."""
    if not result.get("reasons"):
        return {**result, "message": None, "message_lang": None, "messages": None, "message_source": None}
    req = (a.ai_cfg or AiConfig()).message_request
    out = build_messages(result, a.ai_message, req, langs)
    tm.RESULT_MESSAGES.labels(result.get("status") or "", out["message_source"]).inc()
    if result.get("status") == "REJECT":
        tm.AI_MESSAGES.labels(out["message_source"]).inc()       # kept for existing dashboards
    return {**result, **{k: out[k] for k in ("message", "message_lang", "messages", "message_source")}}


async def read_message_lang(request: Request) -> list[str] | None:
    """message_lang (form field or query parameter): languages for this request's message, e.g. "ar"
    or "ar,en"; the first fills `message`. None = the configured languages."""
    form = await request.form()
    raw = form.get("message_lang") if "message_lang" in form else request.query_params.get("message_lang")
    if raw is None or not str(raw).strip():
        return None
    try:
        return check_languages([x for x in str(raw).split(",") if x.strip()])
    except ValueError as e:
        raise HTTPException(422, f"message_lang: {e}") from None


async def read_straighten(request: Request) -> bool | None:
    """straighten (form field or query parameter): true / false for this request, overriding the setting
    normalise.straighten. None = the setting."""
    form = await request.form()
    raw = form.get("straighten") if "straighten" in form else request.query_params.get("straighten")
    if raw is None or not str(raw).strip():
        return None
    v = str(raw).strip().lower()
    if v in ("true", "1", "yes", "on"):
        return True
    if v in ("false", "0", "no", "off"):
        return False
    raise HTTPException(422, "straighten: use true or false")


def _cache_key(request_id: str | None, photos: list[Photo], client: str | None = None, expected: dict | None = None,
               langs: list[str] | None = None, straighten: bool | None = None):
    if not request_id:
        return None
    h = hashlib.sha256(f"client:{client}:".encode() if client else b"")   # one client never gets another's answer
    if expected:                                                 # other expectations = another answer
        h.update(json.dumps(expected, sort_keys=True).encode())
    if langs:                                                    # other message languages = another answer
        h.update(("lang:" + ",".join(langs)).encode())
    if straighten is not None:                                   # the request's straightening choice too
        h.update(f"straighten:{straighten}".encode())
    for ph in photos:
        h.update(f"{ph.upload}:{ph.declared}:".encode())
        h.update(hashlib.sha256(ph.data).digest())
    return request_id, h.hexdigest()


def _record(a: CardAgent, result: dict, photos: list[Photo], source: str, store: bool,
            client: str | None = None) -> dict:
    """Store the run (history + review queue) and log the PII-masked decision."""
    s = get_settings()
    if store and s.runs.enabled:
        result["run_id"] = a.runs.add(result, photos, source)
    log.info("decision", extra={"extra_json": {**audit_record(result, s.logging.mask_pii), "run_id": result.get("run_id"),
                                               "source": source, **({"client": client} if client else {})}})
    return result


IMAGE_DOC = "card photo, side detected automatically (jpeg/png/webp)"
FRONT_DOC = "photo of the card's front"
BACK_DOC = "photo of the card's back"
IMAGES_DOC = "1-2 card photos, sides detected automatically"


@router.post("/cards/validate", response_model=ValidationResult)
async def validate(request: Request, image: UploadFile | None = File(None, description=IMAGE_DOC),
                   front: UploadFile | None = File(None, description=FRONT_DOC),
                   back: UploadFile | None = File(None, description=BACK_DOC),
                   images: list[UploadFile] | None = File(None, description=IMAGES_DOC),
                   request_id: str | None = Form(None, description="your id; a retry with the same id AND the same "
                                                                   "photos returns the first answer"),
                   expected_card_type: str | None = Form(None, description="custom rules: expected programme "
                                                                          "(id or name); default parameter name"),
                   expected_variant: str | None = Form(None, description="custom rules: expected variant (id or name)"),
                   expected_fields: str | None = Form(None, description='custom rules: JSON object, e.g. '
                                                                       '{"card_number": "2210457783"}'),
                   message_lang: str | None = Form(None, description="message languages for this request, e.g. ar or "
                                                                     "ar,en (the first fills `message`); default: configured"),
                   straighten: bool | None = Form(None, description="straighten the card for this request (true/false; "
                                                                   "also as query parameter); default: normalise.straighten"),
                   store: bool = Query(True, description="record in the run history (runs.enabled must be on)"),
                   a: CardAgent = Depends(agent), client: str | None = Depends(require_client)):
    """Validate one card from one photo, or from a photo of each side (at most 2 photos).
    Needs X-API-Key once API keys are required (PATCH /v1/access)."""
    photos = await read_photos(image, front, back, images)
    expected = await read_expectations(request, a)
    langs = await read_message_lang(request)
    straight = await read_straighten(request)
    cache = STATE["cache"]
    key = _cache_key(request_id, photos, client, expected, langs, straight)
    if key and (hit := cache.get(key)) is not None:
        return hit
    live = live_start(a, photos, request_id, "api", client)   # live requests (observes the pipeline; None = off)
    try:
        result = await run_in_threadpool(lambda: a.process(request_id=request_id, photos=photos, straighten=straight,
                                                           trace=live.on_event if live else None))
        result = await run_in_threadpool(apply_rules, a, result, expected, langs)   # after the pipeline, before it is stored
        result = await run_in_threadpool(_record, a, result, photos, "api", store, client)
    except BaseException as e:
        if live:
            live.fail(e)
        raise
    if live:
        live.finish(result)
    notify_result(a, result, "api")                   # result webhook (queued; the response is not delayed)
    if key:
        cache.put(key, result)
    return result


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


@router.post("/cards/validate/stream")
async def validate_stream(request: Request, image: UploadFile | None = File(None, description=IMAGE_DOC),
                          front: UploadFile | None = File(None, description=FRONT_DOC),
                          back: UploadFile | None = File(None, description=BACK_DOC),
                          images: list[UploadFile] | None = File(None, description=IMAGES_DOC),
                          request_id: str | None = Form(None),
                          expected_card_type: str | None = Form(None, description="custom rules: expected programme "
                                                                                               "(id or name); default parameter name"),
                          expected_variant: str | None = Form(None, description="custom rules: expected variant (id or name)"),
                          expected_fields: str | None = Form(None, description='custom rules: JSON object, e.g. '
                                                                                            '{"card_number": "2210457783"}'),
                          message_lang: str | None = Form(None, description="message languages for this request"),
                          straighten: bool | None = Form(None, description="straighten the card for this request "
                                                                          "(true/false); default: normalise.straighten"),
                          mode: Literal["delta", "snapshot"] = "delta", store: bool = True,
                          a: CardAgent = Depends(agent), client: str | None = Depends(require_client)):
    """Server-Sent Events: the run step by step (StepState objects, see GET /v1/pipeline/steps).

    mode=delta (default): `snapshot` (all steps pending) -> `step` (one StepState each time a step
      starts or finishes) and `image` ({normalisedUrl}, once) -> `result` (full snapshot + result).
    mode=snapshot: every event is a full `{steps, normalisedUrl?, result?}` snapshot.
    Two photos: also `photo_image` ({photo, label, normalisedUrl}) once per photo, and snapshots carry
      `photos` ([{photo, label, side, normalisedUrl}]); per-photo steps are merged (docs/API.md §1).
    Failures after the stream has started arrive as an `error` event. Never served from the cache."""
    photos = await read_photos(image, front, back, images)
    expected = await read_expectations(request, a)
    langs = await read_message_lang(request)
    straight = await read_straighten(request)
    rid = request_id or f"req_{uuid.uuid4().hex[:8]}"
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    trace = StepTrace(a.s, a.state.families, a.state.ref_count,
                      photos=[ph.declared or f"photo {i + 1}" for i, ph in enumerate(photos)])

    live = live_start(a, photos, rid, "stream", client)            # live requests (None = off)

    def on_stage(event, step, payload=None, photo=None):          # called from the worker thread
        loop.call_soon_threadsafe(queue.put_nowait, ("event", event, step, payload, photo))
        if live:                                                  # keeps going if the caller disconnects
            live.on_event(event, step, payload, photo)

    async def worker():
        try:
            result = await run_in_threadpool(lambda: a.process(request_id=rid, trace=on_stage, photos=photos,
                                                               straighten=straight))
            result = await run_in_threadpool(apply_rules, a, result, expected, langs)   # after the pipeline, before it is stored
            result = await run_in_threadpool(_record, a, result, photos, "stream", store, client)
            notify_result(a, result, "stream")            # result webhook (queued; the stream is not delayed)
            if live:
                live.finish(result)
            await queue.put(("result", result))
        except Exception as e:                                    # noqa: BLE001 - reported to the client
            log.exception("stream validation failed")
            if live:
                live.fail(e)
            await queue.put(("error", e))

    task = asyncio.create_task(worker())

    async def events():
        yield _sse("snapshot", trace.snapshot())
        sent_image = False
        sent_photo = [False] * len(photos)
        while True:
            item = await queue.get()
            if item[0] == "event":
                _, event, step, payload, photo = item
                changed = trace.on_event(event, step, payload, photo=photo)
                if mode == "snapshot":
                    yield _sse("snapshot", trace.snapshot())
                    continue
                if trace.normalised_url and not sent_image:
                    sent_image = True
                    yield _sse("image", {"normalisedUrl": trace.normalised_url})
                if trace.multi:
                    for i, url in enumerate(trace.photo_urls):
                        if url and not sent_photo[i]:
                            sent_photo[i] = True
                            yield _sse("photo_image", {"photo": i, "label": trace.labels[i], "normalisedUrl": url})
                for st in changed:
                    yield _sse("step", st)
            elif item[0] == "result":
                trace.finish(item[1])
                yield _sse("result", trace.snapshot(item[1]))
                break
            else:
                yield _sse("error", {"detail": f"validation failed: {type(item[1]).__name__}"})
                break
        await task

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/pipeline/steps")
def pipeline_steps():
    """The 11 steps of the stream (id, title, stage number)."""
    return {"steps": STEPS}
