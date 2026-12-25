"""Deliver results to the webhook: a queue, background worker threads, retries with backoff.

notify() only queues (microseconds), so the caller's real-time response is never delayed. Each delivery
is one POST of JSON:

    {"event": "validation.completed", "delivery_id": "dlv_...", "created_at": "...", "source": "api",
     "request_id": "...", "run_id": "...", "status": "ACCEPT", "result": {<the validation response>}}

Headers: Content-Type: application/json, <auth_header>: <auth_prefix><api_key> (when a key is set),
User-Agent: card-agent-webhook/1, X-CardAgent-Event, X-CardAgent-Delivery (the same on every attempt, for
de-duplication), X-CardAgent-Attempt. A 2xx answer is delivered. A network error, a timeout, 429 or 5xx
is tried again (retries, backoff 1, 4, 10, 30, 60 s); any other answer (4xx, 3xx: redirects are not
followed, so the key is never sent elsewhere) fails at once. Deliveries still queued when the process
stops are lost; a failed one can be sent again from the run (resend).
"""
from __future__ import annotations

import json
import logging
import queue
import secrets
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from prometheus_client import Counter, Histogram

from .config import WebhookConfig, safe_url
from .store import DeliveryLog, WebhookStore

log = logging.getLogger("cardagent.webhook")

DELIVERIES = Counter("cardagent_webhook_deliveries_total", "Webhook deliveries by final state", ["state"])
ATTEMPTS = Counter("cardagent_webhook_attempts_total", "Webhook POST attempts by outcome", ["outcome"])
SECONDS = Histogram("cardagent_webhook_seconds", "Webhook POST duration")
BACKOFF = (1, 4, 10, 30, 60)
USER_AGENT = "card-agent-webhook/1"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):                    # never follow: the key would go to another address
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_delivery_id() -> str:
    return f"dlv_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{secrets.token_hex(4)}"


def check_url(url: str, allow_insecure_public: bool) -> None:
    """Card data must not cross a public network in clear text: a URL outside the private network must
    use https (settings.yaml webhook.allow_insecure_public lifts this)."""
    from urllib.parse import urlsplit
    from ..ai.config import EndpointNotAllowed, check_endpoint
    if not url or allow_insecure_public or urlsplit(url).scheme == "https":
        return
    try:
        check_endpoint(url, False)                            # private address: http is fine
    except EndpointNotAllowed:
        raise ValueError(f"url: {urlsplit(url).hostname} is outside the private network; use https:// "
                         "(results contain personal data)") from None


def post(cfg: WebhookConfig, body: bytes, event: str, delivery_id: str, attempt: int) -> dict:
    """One POST. {ok, http_status, ms, response (first 500 chars), error, retryable}."""
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT, "X-CardAgent-Event": event,
               "X-CardAgent-Delivery": delivery_id, "X-CardAgent-Attempt": str(attempt)}
    if cfg.api_key:
        headers[cfg.auth_header] = f"{cfg.auth_prefix}{cfg.api_key}"
    req = urllib.request.Request(cfg.url, data=body, headers=headers, method="POST")
    t0 = time.monotonic()
    out = {"ok": False, "http_status": None, "response": None, "error": None, "retryable": False}
    try:
        with _OPENER.open(req, timeout=cfg.timeout_s) as r:
            out.update(http_status=r.status, response=r.read(2000).decode("utf-8", "replace")[:500])
            out["ok"] = 200 <= r.status < 300
    except urllib.error.HTTPError as e:                       # 3xx (not followed), 4xx, 5xx
        out["http_status"] = e.code
        try:
            out["response"] = e.read(2000).decode("utf-8", "replace")[:500]
        except Exception:                                      # noqa: BLE001
            pass
        out["error"] = f"HTTP {e.code}" + (" (redirects are not followed)" if 300 <= e.code < 400 else "")
        out["retryable"] = e.code == 429 or e.code >= 500
    except Exception as e:                                     # noqa: BLE001 - timeout, refused, DNS, TLS
        reason = getattr(e, "reason", None) or e
        out["error"] = f"{type(reason).__name__}: {reason}"[:300]
        out["retryable"] = True
    out["ms"] = int((time.monotonic() - t0) * 1000)
    SECONDS.observe(out["ms"] / 1000)
    ATTEMPTS.labels("ok" if out["ok"] else ("retry" if out["retryable"] else "fail")).inc()
    return out


class Dispatcher:
    """One per API process. Worker threads start on the first delivery."""

    def __init__(self, store: WebhookStore, dlog: DeliveryLog, workers: int = 4, queue_size: int = 1000,
                 backoff: tuple = BACKOFF):
        self.store, self.dlog, self.backoff = store, dlog, backoff
        self.q: queue.Queue = queue.Queue(maxsize=queue_size)
        self.n_workers = workers
        self._started = False
        self._lock = threading.Lock()

    # ---- queue a result
    def notify(self, result: dict, source: str, resend_of: str | None = None) -> str | None:
        """Queue the result when the webhook is on and its status is chosen. Never raises."""
        try:
            cfg = self.store.get()
            status = result.get("status")
            if not cfg.enabled or not cfg.url or status not in cfg.statuses:
                return None
            did = new_delivery_id()
            payload = {"event": "validation.completed", "delivery_id": did, "created_at": _now(), "source": source,
                       "request_id": result.get("request_id"), "run_id": result.get("run_id"), "status": status,
                       "result": result}
            if resend_of:
                payload["resend_of"] = resend_of
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            rec = {"id": did, "id_uuid": self.dlog.point_id(did), "ts": time.time(), "created_at": payload["created_at"],
                   "event": "validation.completed", "source": source, "request_id": payload["request_id"],
                   "run_id": payload["run_id"], "status": status, "url": safe_url(cfg.url), "state": "queued",
                   "attempts": 0, "http_status": None, "ms": None, "error": None, "response": None,
                   "bytes": len(body), "resend_of": resend_of}
            try:
                self.q.put_nowait((cfg, body, rec))
            except queue.Full:
                rec.update(state="failed", error="queue full: deliveries are slower than validations")
                DELIVERIES.labels("failed").inc()
                log.error("webhook queue full; delivery %s dropped (request %s)", did, rec["request_id"])
                self.dlog.write(rec)
                return did
            self.dlog.write(rec)
            self._start()
            return did
        except Exception as e:                                  # noqa: BLE001 - never break a validation
            log.exception("webhook notify failed: %s", e)
            return None

    def _start(self):
        if self._started:
            return
        with self._lock:
            if self._started:
                return
            for i in range(self.n_workers):
                threading.Thread(target=self._run, name=f"webhook-{i}", daemon=True).start()
            self._started = True

    def _run(self):
        while True:
            cfg, body, rec = self.q.get()
            try:
                self.deliver(cfg, body, rec)
            except Exception:                                   # noqa: BLE001
                log.exception("webhook delivery crashed")
            finally:
                self.q.task_done()

    # ---- send, with retries
    def deliver(self, cfg: WebhookConfig, body: bytes, rec: dict) -> dict:
        for attempt in range(1, cfg.retries + 2):
            r = post(cfg, body, rec["event"], rec["id"], attempt)
            rec.update(attempts=attempt, http_status=r["http_status"], ms=r["ms"], error=r["error"],
                       response=r["response"], last_attempt_at=_now())
            if r["ok"]:
                rec["state"] = "delivered"
                break
            if not r["retryable"] or attempt > cfg.retries:
                rec["state"] = "failed"
                break
            rec["state"] = "retrying"
            self.dlog.write(rec)
            time.sleep(self.backoff[min(attempt - 1, len(self.backoff) - 1)])
        DELIVERIES.labels(rec["state"]).inc()
        (log.info if rec["state"] == "delivered" else log.warning)(
            "webhook %s", rec["state"], extra={"extra_json": {k: rec[k] for k in (
                "id", "request_id", "run_id", "status", "url", "attempts", "http_status", "ms", "error")}})
        self.dlog.write(rec)
        return rec

    def wait(self, timeout: float = 10.0) -> bool:
        """Tests: wait until the queue is empty (True) or timeout."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.q.unfinished_tasks == 0:
                return True
            time.sleep(0.02)
        return False
