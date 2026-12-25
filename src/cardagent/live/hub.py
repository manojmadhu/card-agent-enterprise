"""Live requests in Qdrant (<prefix>_live): one point per validation, updated while it runs.

A LiveRun keeps its own StepTrace (the same steps, evidence and straightened photos as the stream) fed
directly from the pipeline thread, so it keeps going when the caller of a stream disconnects. One writer
thread per process stores changed runs at most every `interval_s` and the final state at once; finished
runs are kept `keep_s`, a run whose process stopped is shown as "interrupted" after `stale_s`.
"""
from __future__ import annotations

import logging
import os
import secrets
import socket
import threading
import time
import uuid
from datetime import datetime, timezone

log = logging.getLogger("cardagent.live")
_NS = uuid.UUID("6f1c3f7e-2b7a-4c55-9d0e-6a1f2c9b8e01")
LIGHT = ["id", "request_id", "source", "client", "started_at", "ts", "updated_ts", "state", "photos", "labels",
         "current", "current_summary", "done_steps", "status", "run_id", "family", "ms", "error", "worker"]
STEP_COUNT = 11


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="milliseconds")


def new_live_id() -> str:
    return f"live_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{secrets.token_hex(4)}"


def point_id(live_id: str) -> str:
    return str(uuid.uuid5(_NS, live_id))


class LiveRun:
    def __init__(self, hub: "LiveHub", trace, meta: dict):
        self.hub, self.trace, self.meta = hub, trace, meta
        self.lock = threading.Lock()
        self.dirty, self.closed, self.images_sig = True, False, None
        self.result: dict | None = None

    # called from the pipeline thread(s)
    def on_event(self, event, step, payload=None, photo=None):
        try:
            with self.lock:
                self.trace.on_event(event, step, payload, photo=photo)
                self.dirty = True
        except Exception:                                       # noqa: BLE001 - never break a validation
            log.debug("live trace event failed", exc_info=True)

    def finish(self, result: dict):
        try:
            with self.lock:
                self.trace.finish(result)
                self.result = result
                self.meta.update(state="done", status=result.get("status"), run_id=result.get("run_id"),
                                 request_id=result.get("request_id") or self.meta.get("request_id"),
                                 family=(result.get("card") or {}).get("family"),
                                 ms=int((time.time() - self.meta["ts"]) * 1000))
                self.dirty, self.closed = True, True
            self.hub.kick()
        except Exception:                                       # noqa: BLE001
            log.debug("live finish failed", exc_info=True)

    def fail(self, error: BaseException | str):
        with self.lock:
            self.meta.update(state="failed", error=str(error)[:300] or type(error).__name__,
                             ms=int((time.time() - self.meta["ts"]) * 1000))
            self.dirty, self.closed = True, True
        self.hub.kick()

    def payload(self) -> tuple[dict, bool]:
        """(payload to store, images changed) under the lock."""
        with self.lock:
            snap = self.trace.snapshot(self.result)
            steps = snap["steps"]
            run = next((s for s in steps if s["status"] == "running"), None)
            nxt = run or next((s for s in steps if s["status"] == "pending"), None)
            done = sum(1 for s in steps if s["status"] in ("pass", "warn", "fail", "skip"))
            p = {**self.meta, "updated_ts": time.time(), "current": nxt["id"] if nxt and self.meta["state"] == "running" else None,
                 "current_summary": (run or {}).get("summary") or None, "done_steps": done, "steps": steps,
                 "result": snap.get("result")}
            images = {"normalised_url": snap.get("normalisedUrl"), "photos_view": snap.get("photos")}
            sig = (len(images["normalised_url"] or ""), tuple(len(x.get("normalisedUrl") or "") for x in images["photos_view"] or []))
            changed = sig != self.images_sig
            if changed:
                p.update(images)
                self.images_sig = sig
            self.dirty = False
            return p, changed


class LiveHub:
    def __init__(self, card_store, cfg):
        self.cs, self.cfg = card_store, cfg
        self.col = f"{card_store.cfg.collection_prefix}_live"
        self.runs: dict[str, LiveRun] = {}
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self._ready = False
        self._thread: threading.Thread | None = None
        self.worker = f"{socket.gethostname()}:{os.getpid()}"
        self._last_prune = 0.0

    # ---- storage
    def _ensure(self):
        if self._ready:
            return
        c, m = self.cs.client, self.cs.m
        if not c.collection_exists(self.col):
            try:
                c.create_collection(self.col, vectors_config={})
            except Exception:                                   # noqa: BLE001 - another worker created it
                pass
            try:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    c.create_payload_index(self.col, "ts", m.PayloadSchemaType.FLOAT)
            except Exception:                                   # noqa: BLE001
                pass
        self._ready = True

    def _write(self, run: LiveRun):
        p, images_changed = run.payload()
        pid = point_id(p["id"])
        c, m = self.cs.client, self.cs.m
        if images_changed or not getattr(run, "_written", False):
            c.upsert(self.col, [m.PointStruct(id=pid, vector={}, payload=p)])     # whole point
            run._written = True
        else:
            c.set_payload(self.col, payload=p, points=[pid])                       # keeps the stored images

    # ---- runs of this process
    def start(self, trace, request_id: str | None, source: str, client: str | None, labels: list[str]) -> LiveRun:
        now = time.time()
        lid = new_live_id()
        meta = {"id": lid, "request_id": request_id, "source": source, "client": client, "started_at": _iso(now),
                "ts": now, "state": "running", "photos": len(labels), "labels": labels, "status": None, "run_id": None,
                "family": None, "ms": None, "error": None, "worker": self.worker}
        run = LiveRun(self, trace, meta)
        with self.lock:
            self.runs[lid] = run
        self._start_thread()
        self.kick()
        return run

    def kick(self):
        self.wake.set()

    def _start_thread(self):
        if self._thread and self._thread.is_alive():
            return
        with self.lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._loop, name="live-writer", daemon=True)
            self._thread.start()

    def _loop(self):
        while True:
            self.wake.wait(self.cfg.interval_s)
            self.wake.clear()
            try:
                self.flush()
                if time.time() - self._last_prune > 30:
                    self.prune()
            except Exception:                                   # noqa: BLE001
                log.warning("live writer failed", exc_info=True)

    def flush(self):
        self._ensure()
        with self.lock:
            runs = list(self.runs.values())
        for run in runs:
            if run.dirty:
                try:
                    self._write(run)
                    run._fails = 0
                except Exception:                               # noqa: BLE001
                    log.warning("live run %s not written", run.meta["id"], exc_info=True)
                    # the collection or the point may have gone (a restore, a manual delete): check the
                    # collection again and write the whole entry next time; give up after 20 tries
                    self._ready = False
                    run._fails = getattr(run, "_fails", 0) + 1
                    if run._fails < 20:
                        run._written, run.images_sig, run.dirty = False, None, True
            if run.closed and not run.dirty:
                with self.lock:
                    self.runs.pop(run.meta["id"], None)

    def prune(self):
        self._last_prune = time.time()
        self._ensure()
        c, m = self.cs.client, self.cs.m
        cut = time.time() - self.cfg.keep_s
        c.delete(self.col, points_selector=m.FilterSelector(filter=m.Filter(must=[m.FieldCondition(key="ts", range=m.Range(lt=cut))])))
        n = c.count(self.col, exact=True).count
        if n > self.cfg.max_items:
            old, _ = c.scroll(self.col, limit=n - self.cfg.max_items, with_payload=False,
                              order_by=m.OrderBy(key="ts", direction=m.Direction.ASC))
            c.delete(self.col, points_selector=m.PointIdsList(points=[p.id for p in old]))

    # ---- reading (any worker)
    def _view(self, p: dict) -> dict:
        if p.get("state") == "running" and time.time() - (p.get("updated_ts") or p.get("ts") or 0) > self.cfg.stale_s:
            p = {**p, "state": "interrupted", "error": "the API process stopped before the request finished"}
        p["updated_at"] = _iso(p["updated_ts"]) if p.get("updated_ts") else None
        p["elapsed_ms"] = p.get("ms") if p.get("ms") is not None else int((time.time() - p.get("ts", time.time())) * 1000)
        return p

    def _read(self, fn):
        """Run a read; if it fails (the collection was removed), check the collection again and retry once."""
        self._ensure()
        try:
            return fn()
        except Exception:                                       # noqa: BLE001
            self._ready = False
            self._ensure()
            return fn()

    def list(self, limit: int = 50) -> list[dict]:
        c, m = self.cs.client, self.cs.m
        pts, _ = self._read(lambda: c.scroll(self.col, limit=limit, with_payload=LIGHT,
                                             order_by=m.OrderBy(key="ts", direction=m.Direction.DESC)))
        return [self._view(dict(p.payload)) for p in pts]

    def get(self, live_id: str) -> dict | None:
        r = self._read(lambda: self.cs.client.retrieve(self.col, [point_id(live_id)], with_payload=True))
        if not r:
            return None
        p = self._view(dict(r[0].payload))
        snap = {"steps": p.pop("steps", []), "normalisedUrl": p.pop("normalised_url", None)}
        photos = p.pop("photos_view", None)
        if photos:
            snap["photos"] = photos
        if p.get("result") is not None:
            snap["result"] = p.pop("result")
        else:
            p.pop("result", None)
        return {**p, "snapshot": snap}
