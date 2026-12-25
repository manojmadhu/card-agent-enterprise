"""Live requests: validations in progress (and just finished) are listed and followed through
/v1/live, from any worker; the validation results themselves are unchanged."""
from __future__ import annotations

import threading
import time

import pytest

from cardagent.api.deps import STATE

from . import cards
from .conftest import ADMIN, validate

VOLATILE = {"processing_ms", "timings_ms", "run_id", "request_id"}


def good(seed=60):
    return cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", "1876543210", "05/30"), seed))


@pytest.fixture()
def fast(loaded):
    """Write live runs every 0.05 s for the test."""
    loaded.get("/v1/live", headers=ADMIN)                       # creates the hub
    h = STATE["live"]
    old = h.cfg
    h.cfg = old.model_copy(update={"interval_s": 0.05})
    yield h
    h.cfg = old


def wait_for(fn, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    return fn()


def find(c, rid):
    items = c.get("/v1/live", headers=ADMIN).json()["items"]
    return next((x for x in items if x["request_id"] == rid), None)


def test_admin_only(loaded):
    assert loaded.get("/v1/live").status_code in (401, 403)
    assert loaded.get("/v1/live/live_nope", headers=ADMIN).status_code == 404


def test_a_finished_request_is_listed_with_its_result(loaded, fast):
    res = validate(loaded, good(), request_id="live-1").json()
    item = wait_for(lambda: (x := find(loaded, "live-1")) and x["state"] == "done" and x)
    assert item["source"] == "api" and item["status"] == res["status"] and item["run_id"] == res["run_id"]
    assert item["done_steps"] == 11 and item["current"] is None and item["photos"] == 1 and item["family"] == "ae.alpha"
    assert "steps" not in item and "result" not in item                     # the list is light
    full = loaded.get(f"/v1/live/{item['id']}", headers=ADMIN).json()
    snap = full["snapshot"]
    assert [s["id"] for s in snap["steps"]][0] == "ingest" and len(snap["steps"]) == 11
    assert all(s["status"] in ("pass", "warn", "fail", "skip") for s in snap["steps"])
    assert snap["normalisedUrl"].startswith("data:image/jpeg;base64,")
    assert snap["result"] == res                                            # what the caller got


def test_a_running_request_can_be_followed(loaded, fast, monkeypatch):
    a = STATE["agent"]
    real = a.ocr.read_full
    gate = threading.Event()

    def slow(*args, **kw):                                                  # OCR waits until the checks are done
        gate.wait(10)
        return real(*args, **kw)

    monkeypatch.setattr(a.ocr, "read_full", slow)
    out = {}
    t = threading.Thread(target=lambda: out.update(r=validate(loaded, good(seed=61), request_id="live-run").json()))
    t.start()
    try:
        item = wait_for(lambda: (x := find(loaded, "live-run")) and x["state"] == "running" and x["current"] == "ocr" and x)
        assert item and item["done_steps"] >= 3 and item["elapsed_ms"] >= 0
        snap = loaded.get(f"/v1/live/{item['id']}", headers=ADMIN).json()["snapshot"]
        by = {s["id"]: s["status"] for s in snap["steps"]}
        assert by["quality"] == "pass" and by["ocr"] == "running" and by["decision"] == "pending"
        assert snap["normalisedUrl"] and "result" not in snap               # straightened card already there
        assert loaded.get("/v1/live", headers=ADMIN).json()["running"] >= 1
    finally:
        gate.set()
    t.join(30)
    done = wait_for(lambda: (x := find(loaded, "live-run")) and x["state"] == "done" and x)
    assert done["status"] == out["r"]["status"]


def test_stream_requests_are_listed(loaded, fast):
    r = loaded.post("/v1/cards/validate/stream", data={"request_id": "live-stream"},
                    files={"image": ("p.jpg", good(seed=62), "image/jpeg")})
    assert r.status_code == 200 and "event: result" in r.text
    item = wait_for(lambda: (x := find(loaded, "live-stream")) and x["state"] == "done" and x)
    assert item["source"] == "stream"
    assert loaded.get(f"/v1/live/{item['id']}", headers=ADMIN).json()["snapshot"]["result"]["request_id"] == "live-stream"


def test_results_are_the_same_with_live_tracking_off(loaded, fast, monkeypatch):
    on = validate(loaded, good(seed=63), request_id="live-cmp-on").json()
    monkeypatch.setenv("CARDAGENT_LIVE__ENABLED", "false")
    from cardagent.settings import get_settings
    get_settings.cache_clear()
    try:
        off = validate(loaded, good(seed=63), request_id="live-cmp-off").json()
        time.sleep(0.3)
        assert find(loaded, "live-cmp-off") is None                          # not tracked
    finally:
        monkeypatch.delenv("CARDAGENT_LIVE__ENABLED")
        get_settings.cache_clear()
    strip = lambda d: {k: v for k, v in d.items() if k not in VOLATILE}     # noqa: E731
    assert strip(on) == strip(off)


def test_track_api_off_keeps_the_stream(loaded, fast, monkeypatch):
    monkeypatch.setenv("CARDAGENT_LIVE__TRACK_API", "false")
    from cardagent.settings import get_settings
    get_settings.cache_clear()
    try:
        validate(loaded, good(seed=64), request_id="live-api-off")
        loaded.post("/v1/cards/validate/stream", data={"request_id": "live-stream-on"},
                    files={"image": ("p.jpg", good(seed=64), "image/jpeg")})
        assert wait_for(lambda: find(loaded, "live-stream-on"))
        assert find(loaded, "live-api-off") is None
    finally:
        monkeypatch.delenv("CARDAGENT_LIVE__TRACK_API")
        get_settings.cache_clear()


def test_a_failed_request_is_shown_failed(loaded, fast, monkeypatch):
    a = STATE["agent"]

    def boom(*args, **kw):
        raise RuntimeError("ocr exploded")

    monkeypatch.setattr(a.ocr, "read_full", boom)
    with pytest.raises(RuntimeError):
        validate(loaded, good(seed=65), request_id="live-fail")
    item = wait_for(lambda: (x := find(loaded, "live-fail")) and x["state"] == "failed" and x)
    assert "ocr exploded" in item["error"]


def test_interrupted_and_pruned(loaded, fast):
    validate(loaded, good(seed=66), request_id="live-old")
    item = wait_for(lambda: (x := find(loaded, "live-old")) and x["state"] == "done" and x)
    h = fast
    from cardagent.live.hub import point_id
    h.cs.client.set_payload(h.col, payload={"state": "running", "updated_ts": time.time() - 3600}, points=[point_id(item["id"])])
    assert find(loaded, "live-old")["state"] == "interrupted"
    h.cs.client.set_payload(h.col, payload={"ts": time.time() - h.cfg.keep_s - 5}, points=[point_id(item["id"])])
    h.prune()
    assert find(loaded, "live-old") is None


def test_keeps_working_when_its_collection_is_removed(loaded, fast, monkeypatch):
    """A restore (or a manual delete) can remove the live collection: listing and tracking carry on."""
    a = STATE["agent"]
    real = a.ocr.read_full
    gate = threading.Event()

    def slow(*args, **kw):
        gate.wait(10)
        return real(*args, **kw)

    monkeypatch.setattr(a.ocr, "read_full", slow)
    out = {}
    t = threading.Thread(target=lambda: out.update(r=validate(loaded, good(seed=64), request_id="live-gone").json()))
    t.start()
    try:
        assert wait_for(lambda: (x := find(loaded, "live-gone")) and x["state"] == "running" and x)
        fast.cs.client.delete_collection(fast.col)                         # gone while the request runs
        assert loaded.get("/v1/live", headers=ADMIN).status_code == 200  # recreated, empty for a moment
    finally:
        gate.set()
    t.join(30)
    done = wait_for(lambda: (x := find(loaded, "live-gone")) and x["state"] == "done" and x)
    assert done and done["status"] == out["r"]["status"]
    snap = loaded.get(f"/v1/live/{done['id']}", headers=ADMIN).json()["snapshot"]
    assert snap["normalisedUrl"] and snap["result"]["request_id"] == "live-gone"   # rewritten whole
