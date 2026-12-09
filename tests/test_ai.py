"""AI classification: config API (secret never returned), endpoint guard, and the pipeline with a fake
OpenAI-compatible server on localhost (what is sent, how answers / errors / invented ids are used)."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cardagent.ai.classifier import parse_json
from cardagent.ai.config import EndpointNotAllowed, check_endpoint

from . import cards
from .conftest import ADMIN, validate

KEY = "sk-test-secret-1234"
FAKE = {"reply": None, "status": 200, "requests": []}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FAKE["requests"].append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self._send(401, {"error": "bad key"})
        if FAKE["status"] != 200:
            return self._send(FAKE["status"], {"error": "boom"})
        reply = FAKE["reply"]
        content = json.dumps(reply) if isinstance(reply, dict) else reply
        self._send(200, {"choices": [{"message": {"content": content}}]})

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def fake_ai():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def photo(fam="ae.alpha", var="blue", num="1876543210", seed=11):
    return cards.jpg(cards.photo(cards.render(fam, var, "MARIAM YOUSEF", num, "05/30"), seed))


def set_ai(c, **cfg):
    r = c.patch("/v1/ai/config", json=cfg, headers=ADMIN)
    assert r.status_code == 200, r.text
    return r.json()


def ambiguous(c, on=True):
    """Make every family decision ambiguous (margin over the runner-up can never reach 0.99)."""
    r = c.patch("/v1/settings", json={"scoring": {"family_margin": 0.99 if on else None}}, headers=ADMIN)
    assert r.status_code == 200, r.text


def strip(body):
    """Everything except ids, timings and the registry revision stamp (any config save bumps it)."""
    out = {k: v for k, v in body.items() if k not in ("request_id", "run_id", "timings_ms", "processing_ms")}
    out["model_versions"] = {k: v for k, v in body["model_versions"].items() if k != "registry"}
    return out


# ------------------------------------------------------------------ unit
def test_endpoint_guard():
    for ok in ["http://vlm:11434", "http://10.1.2.3:8000/v1", "http://127.0.0.1:9/v1", "http://localhost:8000",
               "https://llm.internal/v1", "http://gpu-box.lan:11434"]:
        check_endpoint(ok, allow_public=False)
    for bad in ["http://8.8.8.8/v1", "https://api.openai.com/v1"]:
        with pytest.raises(EndpointNotAllowed):
            check_endpoint(bad, allow_public=False)
    check_endpoint("http://8.8.8.8/v1", allow_public=True)


def test_parse_json_tolerates_fences():
    assert parse_json('```json\n{"family": "ae.alpha", "confidence": 0.9}\n```')["family"] == "ae.alpha"
    with pytest.raises(ValueError):
        parse_json("no json here")


# ------------------------------------------------------------------ config API
def test_config_api_is_admin_only_and_never_returns_the_key(loaded, fake_ai):
    assert loaded.get("/v1/ai/config").status_code == 401
    view = loaded.get("/v1/ai/config", headers=ADMIN).json()
    assert view["config"]["enabled"] is False and view["active"] is False and view["config"]["api_key_set"] is False

    assert loaded.patch("/v1/ai/config", json={"enabled": True}, headers=ADMIN).status_code == 422   # no endpoint yet
    assert loaded.patch("/v1/ai/config", json={"colour": 1}, headers=ADMIN).status_code == 422       # unknown key
    r = loaded.patch("/v1/ai/config", json={"endpoint": "http://8.8.8.8/v1", "model": "m"}, headers=ADMIN)
    assert r.status_code == 422 and "private network" in r.text

    r = loaded.patch("/v1/ai/config", json={"endpoint": fake_ai, "model": "test-vlm", "api_key": KEY}, headers=ADMIN)
    assert r.status_code == 200 and KEY not in r.text
    cfg = r.json()["config"]
    assert cfg["api_key_set"] is True and cfg["api_key_hint"] == "…1234" and cfg["enabled"] is False
    assert KEY not in loaded.get("/v1/ai/config", headers=ADMIN).text

    set_ai(loaded, model="test-vlm-2")                                      # key kept when not sent
    assert loaded.get("/v1/ai/config", headers=ADMIN).json()["config"]["api_key_set"] is True


def test_connection_test_uses_the_key(loaded, fake_ai):
    FAKE.update(reply={"ok": True}, status=200)
    r = loaded.post("/v1/ai/test", headers=ADMIN).json()
    assert r["ok"] is True, r
    assert FAKE["requests"][-1]["auth"] == f"Bearer {KEY}"
    bad = loaded.post("/v1/ai/test", json={"api_key": "wrong-key-0000"}, headers=ADMIN).json()   # unsaved change
    assert bad["ok"] is False and "secret key" in bad["detail"]
    assert loaded.get("/v1/ai/config", headers=ADMIN).json()["config"]["api_key_hint"] == "…1234"  # not saved


# ------------------------------------------------------------------ pipeline
def test_off_means_identical_results(loaded, fake_ai):
    img = photo(seed=21)
    before = validate(loaded, img).json()
    set_ai(loaded, enabled=False)
    n = len(FAKE["requests"])
    after = validate(loaded, img).json()
    assert after["ai"] is None and strip(after) == strip(before)
    assert len(FAKE["requests"]) == n


def test_tie_break_is_not_called_when_the_evidence_is_clear(loaded, fake_ai):
    set_ai(loaded, enabled=True, mode="tie_break", endpoint=fake_ai, model="test-vlm", api_key=KEY)
    n = len(FAKE["requests"])
    body = validate(loaded, photo(seed=22)).json()
    assert body["status"] == "ACCEPT" and body["ai"]["called"] is False and len(FAKE["requests"]) == n


def test_tie_break_resolves_an_ambiguous_card_and_sends_it_to_review(loaded, fake_ai):
    ambiguous(loaded)
    try:
        set_ai(loaded, enabled=False)
        plain = validate(loaded, photo(seed=23)).json()
        assert plain["reasons"] == ["AMBIGUOUS_CARD_TYPE"]

        set_ai(loaded, enabled=True, review_ai_decisions=True)
        FAKE.update(reply={"family": "ae.alpha", "variant": "blue", "confidence": 0.9}, status=200)
        body = validate(loaded, photo(seed=23)).json()
        assert body["card"]["family"] == "ae.alpha" and body["card"]["variant"] == "blue"
        assert body["status"] == "REVIEW" and "AI_ASSISTED" in body["reasons"]
        assert body["ai"]["called"] and body["ai"]["changed"] == ["family"] and body["ai"]["status"] == "ok"
        assert body["model_versions"]["ai"] == "test-vlm" and "ai" in body["timings_ms"]
        fam = {c["id"]: c for c in body["candidates"]["family"]}
        assert fam["ae.alpha"]["signals"]["ai"] == 0.9 and fam["sa.beta"]["signals"]["ai"] == 0.0

        req = FAKE["requests"][-1]["body"]
        parts = req["messages"][0]["content"]
        prompt = next(p["text"] for p in parts if p["type"] == "text")
        assert "ae.alpha" in prompt and "sa.beta" in prompt and req["model"] == "test-vlm"
        assert sum(p["type"] == "image_url" for p in parts) == 1

        set_ai(loaded, review_ai_decisions=False)                       # trusted after an evaluation
        body = validate(loaded, photo(seed=24)).json()
        assert body["status"] == "ACCEPT" and "AI_ASSISTED" not in body["reasons"]
    finally:
        ambiguous(loaded, on=False)
        set_ai(loaded, review_ai_decisions=True)


@pytest.mark.parametrize("reply, status", [({"family": "xx.invented", "confidence": 0.99}, "no_match"),
                                           ({"family": "ae.alpha", "confidence": 0.4}, "low_confidence"),
                                           ("I think it is Alpha", "error")])
def test_unusable_answers_change_nothing(loaded, fake_ai, reply, status):
    ambiguous(loaded)
    try:
        set_ai(loaded, enabled=True, mode="tie_break")
        FAKE.update(reply=reply, status=200)
        body = validate(loaded, photo(seed=25)).json()
        assert body["ai"]["status"] == status and body["ai"]["changed"] == []
        assert body["reasons"] == ["AMBIGUOUS_CARD_TYPE"] and body["card"] is None
    finally:
        ambiguous(loaded, on=False)


def test_endpoint_errors_degrade_and_open_the_circuit_breaker(loaded, fake_ai):
    ambiguous(loaded)
    try:
        set_ai(loaded, enabled=True, mode="tie_break", timeout_s=5)          # new config = fresh breaker
        FAKE.update(status=500)
        for _ in range(3):                                                  # ai.circuit_breaker_failures = 3
            body = validate(loaded, photo(seed=26)).json()
            assert body["ai"]["status"] == "error" and body["reasons"] == ["AMBIGUOUS_CARD_TYPE"]
        n = len(FAKE["requests"])
        body = validate(loaded, photo(seed=26)).json()
        assert body["ai"]["status"] == "circuit_open" and len(FAKE["requests"]) == n
        assert loaded.get("/v1/ai/config", headers=ADMIN).json()["circuit_open"] is True
    finally:
        FAKE.update(status=200)
        ambiguous(loaded, on=False)
        set_ai(loaded, timeout_s=20)


def test_signal_mode_weighs_the_answer(loaded, fake_ai):
    set_ai(loaded, enabled=True, mode="signal", weight=0.2)
    FAKE.update(reply={"family": "ae.alpha", "variant": "blue", "confidence": 1.0}, status=200)
    agree = validate(loaded, photo(seed=27)).json()
    assert agree["ai"]["called"] and agree["ai"]["changed"] == [] and agree["status"] == "ACCEPT"
    assert all("ai" in c["signals"] for c in agree["candidates"]["family"])

    set_ai(loaded, weight=0.5)
    FAKE.update(reply={"family": "sa.beta", "confidence": 1.0})
    disagree = validate(loaded, photo(seed=27)).json()
    assert disagree["ai"]["changed"][:1] == ["family"]
    assert disagree["status"] != "ACCEPT" and "AI_ASSISTED" in disagree["reasons"]


def test_key_never_stored_in_runs_and_reset(loaded, fake_ai):
    set_ai(loaded, enabled=True, mode="signal", weight=0.2)
    FAKE.update(reply={"family": "ae.alpha", "variant": "blue", "confidence": 1.0}, status=200)
    run_id = validate(loaded, photo(seed=28)).json()["run_id"]
    assert KEY not in loaded.get(f"/v1/runs/{run_id}", headers=ADMIN).text
    view = loaded.delete("/v1/ai/config", headers=ADMIN).json()
    assert view["config"]["enabled"] is False and view["config"]["api_key_set"] is False and view["active"] is False
    assert validate(loaded, photo(seed=28)).json()["ai"] is None
