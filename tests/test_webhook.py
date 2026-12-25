"""Result webhook: off by default; when on, every finished validation is POSTed (API key header) in the
background, and the real-time response is the same and not delayed."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cardagent.api.deps import STATE

from . import cards
from .conftest import ADMIN, validate


class Receiver:
    """A webhook endpoint: records every POST; `plan` sets the answers (status codes) in order."""

    def __init__(self):
        self.calls, self.plan, self.delay = [], [], 0.0
        rec = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                rec.calls.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                  "json": json.loads(body)})
                if rec.delay:
                    time.sleep(rec.delay)
                code = rec.plan.pop(0) if rec.plan else 200
                self.send_response(code)
                if code in (301, 302):
                    self.send_header("Location", f"http://127.0.0.1:{rec.port}/elsewhere")
                self.end_headers()
                self.wfile.write(b'{"received": true}')

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/hooks/card"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def reset(self):
        self.calls.clear()
        self.plan.clear()
        self.delay = 0.0


@pytest.fixture(scope="module")
def rx():
    r = Receiver()
    yield r
    r.srv.shutdown()


@pytest.fixture()
def hook(loaded, rx):
    """The webhook switched on to the receiver, fast retries; reset afterwards."""
    rx.reset()
    r = loaded.patch("/v1/webhook", json={"enabled": True, "url": rx.url, "api_key": "secret-key-1234"}, headers=ADMIN)
    assert r.status_code == 200, r.text
    d = STATE["webhook"]
    d.backoff = (0.05,)
    yield d
    d.wait(10)
    loaded.delete("/v1/webhook", headers=ADMIN)


def good(seed=40):
    return cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", "1876543210", "05/30"), seed))


def wait_for(fn, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    return fn()


def test_off_by_default_nothing_sent(loaded, rx):
    rx.reset()
    v = loaded.get("/v1/webhook", headers=ADMIN).json()
    assert v["config"]["enabled"] is False and v["config"]["url"] == "" and v["config"]["api_key_set"] is False
    assert validate(loaded, good()).json()["status"] == "ACCEPT"
    time.sleep(0.3)
    assert rx.calls == []
    assert loaded.get("/v1/webhook").status_code in (401, 403)                  # admin only


def test_config_validation_and_key_never_returned(loaded, rx):
    p = lambda body: loaded.patch("/v1/webhook", json=body, headers=ADMIN)       # noqa: E731
    assert p({"enabled": True}).status_code == 422                               # no url
    assert p({"url": "ftp://x/y"}).status_code == 422
    assert p({"url": "https://user:pw@hooks.example.com/x"}).status_code == 422
    r = p({"url": "http://8.8.8.8/hook"})                                        # public + http
    assert r.status_code == 422 and "https" in r.json()["detail"]
    assert p({"url": "https://8.8.8.8/hook"}).status_code == 200                 # public + https: fine
    assert p({"auth_header": "Bad Header"}).status_code == 422
    assert p({"statuses": []}).status_code == 422
    assert p({"timeout_s": 0}).status_code == 422
    assert p({"nope": 1}).status_code == 422
    r = p({"url": rx.url, "api_key": "abcdefgh12345678", "auth_header": "Authorization", "auth_prefix": "Bearer "})
    c = r.json()["config"]
    assert c["api_key_set"] is True and c["api_key_hint"] == "…5678" and "api_key" not in c
    assert "abcdefgh12345678" not in r.text and "abcdefgh12345678" not in loaded.get("/v1/webhook", headers=ADMIN).text
    assert p({"timeout_s": 5}).json()["config"]["api_key_set"] is True           # omitted: kept
    assert p({"api_key": ""}).json()["config"]["api_key_set"] is False           # "": removed
    assert loaded.delete("/v1/webhook", headers=ADMIN).json()["config"]["enabled"] is False


def test_result_is_posted_and_the_response_is_unchanged(loaded, rx, hook):
    r = validate(loaded, good(), request_id="wh-1")
    assert r.status_code == 200
    res = r.json()
    assert res["status"] == "ACCEPT" and res["run_id"]
    call = wait_for(lambda: rx.calls and rx.calls[0])
    assert call["path"] == "/hooks/card"
    h = call["headers"]
    assert h["x-api-key"] == "secret-key-1234" and h["content-type"] == "application/json"
    assert h["x-cardagent-event"] == "validation.completed" and h["x-cardagent-delivery"].startswith("dlv_")
    assert h["x-cardagent-attempt"] == "1" and h["user-agent"].startswith("card-agent-webhook")
    body = call["json"]
    assert body["event"] == "validation.completed" and body["source"] == "api"
    assert body["request_id"] == "wh-1" and body["run_id"] == res["run_id"] and body["status"] == "ACCEPT"
    assert body["result"] == res                                                  # exactly what the caller got
    hook.wait()
    d = wait_for(lambda: [x for x in loaded.get("/v1/webhook/deliveries", headers=ADMIN).json()["items"]
                          if x["id"] == body["delivery_id"] and x["state"] == "delivered"])
    assert d[0]["http_status"] == 200 and d[0]["attempts"] == 1 and d[0]["request_id"] == "wh-1"
    assert "result" not in d[0] and d[0]["url"] == rx.url
    # the response is the same with the webhook off
    loaded.patch("/v1/webhook", json={"enabled": False}, headers=ADMIN)
    off = validate(loaded, good(), request_id="wh-1b").json()
    assert set(off) == set(res) and off["status"] == res["status"] and off["fields"] == res["fields"]


def test_a_slow_webhook_does_not_delay_the_response(loaded, rx, hook):
    rx.delay = 4.0
    t0 = time.monotonic()
    assert validate(loaded, good(seed=41)).status_code == 200
    assert time.monotonic() - t0 < 3.5                                           # not waiting for the 4 s POST
    assert wait_for(lambda: rx.calls, 6)


def test_retries_then_delivered_and_errors_fail(loaded, rx, hook):
    rx.plan = [500, 503, 200]
    validate(loaded, good(seed=42))
    hook.wait()
    items = loaded.get("/v1/webhook/deliveries?limit=5", headers=ADMIN).json()["items"]
    assert items[0]["state"] == "delivered" and items[0]["attempts"] == 3 and len(rx.calls) == 3
    ids = {c["headers"]["x-cardagent-delivery"] for c in rx.calls}
    assert len(ids) == 1 and [c["headers"]["x-cardagent-attempt"] for c in rx.calls] == ["1", "2", "3"]

    rx.reset()
    rx.plan = [401]                                                              # wrong key: not retried
    validate(loaded, good(seed=43))
    hook.wait()
    it = loaded.get("/v1/webhook/deliveries?limit=1", headers=ADMIN).json()["items"][0]
    assert it["state"] == "failed" and it["attempts"] == 1 and it["http_status"] == 401 and it["error"] == "HTTP 401"
    assert loaded.get("/v1/webhook/deliveries?state=failed", headers=ADMIN).json()["items"][0]["id"] == it["id"]

    rx.reset()
    rx.plan = [302]                                                              # redirects are not followed
    validate(loaded, good(seed=44))
    hook.wait()
    it = loaded.get("/v1/webhook/deliveries?limit=1", headers=ADMIN).json()["items"][0]
    assert it["state"] == "failed" and "not followed" in it["error"] and len(rx.calls) == 1

    loaded.patch("/v1/webhook", json={"url": "http://127.0.0.1:9/nothing", "retries": 1}, headers=ADMIN)
    validate(loaded, good(seed=45))
    hook.wait()
    it = loaded.get("/v1/webhook/deliveries?limit=1", headers=ADMIN).json()["items"][0]
    assert it["state"] == "failed" and it["attempts"] == 2 and it["http_status"] is None and it["error"]


def test_resend_a_failed_delivery(loaded, rx, hook):
    rx.plan = [400]
    res = validate(loaded, good(seed=46), request_id="wh-resend").json()
    hook.wait()
    failed = loaded.get("/v1/webhook/deliveries?state=failed&limit=1", headers=ADMIN).json()["items"][0]
    assert failed["request_id"] == "wh-resend"
    r = loaded.post(f"/v1/webhook/deliveries/{failed['id']}/resend", headers=ADMIN)
    assert r.status_code == 202, r.text
    hook.wait()
    body = rx.calls[-1]["json"]
    assert body["source"] == "resend" and body["resend_of"] == failed["id"] and body["result"]["run_id"] == res["run_id"]
    assert loaded.post("/v1/webhook/deliveries/dlv_nope/resend", headers=ADMIN).status_code == 404


def test_only_the_chosen_statuses(loaded, rx, hook):
    loaded.patch("/v1/webhook", json={"statuses": ["REJECT", "REVIEW"]}, headers=ADMIN)
    assert validate(loaded, good(seed=47)).json()["status"] == "ACCEPT"
    blank = cards.jpg(__import__("numpy").full((400, 600, 3), 128, __import__("numpy").uint8))
    assert validate(loaded, blank).json()["status"] == "REJECT"
    hook.wait()
    assert [c["json"]["status"] for c in rx.calls] == ["REJECT"]


def test_stream_results_are_sent_and_cache_replays_are_not(loaded, rx, hook):
    r = loaded.post("/v1/cards/validate/stream", files={"image": ("p.jpg", good(seed=48), "image/jpeg")})
    assert r.status_code == 200 and "event: result" in r.text
    hook.wait()
    assert wait_for(lambda: rx.calls) and rx.calls[0]["json"]["source"] == "stream"
    rx.reset()
    img = good(seed=49)
    validate(loaded, img, request_id="same")
    validate(loaded, img, request_id="same")                                     # served from the cache
    hook.wait()
    time.sleep(0.2)
    assert len(rx.calls) == 1


def test_authorization_bearer(loaded, rx, hook):
    loaded.patch("/v1/webhook", json={"auth_header": "Authorization", "auth_prefix": "Bearer ", "api_key": "tok-98765432"},
                 headers=ADMIN)
    validate(loaded, good(seed=50))
    hook.wait()
    assert rx.calls[0]["headers"]["authorization"] == "Bearer tok-98765432"


def test_send_test_with_unsaved_settings(loaded, rx):
    rx.reset()
    loaded.delete("/v1/webhook", headers=ADMIN)
    r = loaded.post("/v1/webhook/test", json={"settings": {"url": rx.url, "api_key": "unsaved-key-0001"}}, headers=ADMIN)
    assert r.status_code == 200, r.text
    t = r.json()
    assert t["ok"] is True and t["http_status"] == 200 and t["response"] == '{"received": true}'
    assert t["request"]["headers"]["X-API-Key"].endswith("0001") and "unsaved-key-0001" not in r.text
    c = rx.calls[0]
    assert c["json"]["event"] == "webhook.test" and c["headers"]["x-api-key"] == "unsaved-key-0001"
    assert loaded.get("/v1/webhook", headers=ADMIN).json()["config"]["url"] == ""     # nothing saved
    assert loaded.post("/v1/webhook/test", json={}, headers=ADMIN).status_code == 422  # no url
    rx.plan = [403]
    t = loaded.post("/v1/webhook/test", json={"settings": {"url": rx.url}}, headers=ADMIN).json()
    assert t["ok"] is False and t["http_status"] == 403
