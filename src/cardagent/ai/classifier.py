"""Client for the AI classifier: a self-hosted vision-language model behind an OpenAI-compatible API
(vLLM, LM Studio, LocalAI, llama.cpp server, Ollama /v1) or Ollama's native API.

The model sees the straightened card photo(s), optionally the OCR text, and the candidate programmes
the evidence ranked highest, and must answer with one of THOSE ids (or null). Anything else - an id it
invented, malformed JSON, an error, a timeout - is treated as "no answer": the pipeline then decides
exactly as it would without AI. A circuit breaker stops calling an endpoint that keeps failing.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

import cv2

from .config import AiConfig
from .request import RequestOptions

log = logging.getLogger(__name__)
MAX_SIDE = 1024


@dataclass
class AiAnswer:
    status: str                      # ok | no_match | low_confidence | error | circuit_open
    family: str | None = None
    variant: str | None = None
    confidence: float = 0.0
    ms: int = 0
    error: str | None = None

    def info(self) -> dict:
        return {"status": self.status, "family": self.family, "variant": self.variant,
                "confidence": round(self.confidence, 3), "ms": self.ms, **({"error": self.error} if self.error else {})}


def chat_url(cfg: AiConfig) -> str:
    e = cfg.endpoint.rstrip("/")
    if cfg.provider == "ollama":
        return e if e.endswith("/api/generate") else e + "/api/generate"
    if e.endswith("/chat/completions"):
        return e
    return e + ("/chat/completions" if e.endswith("/v1") else "/v1/chat/completions")


def _jpeg_b64(img) -> str:
    h, w = img.shape[:2]
    f = MAX_SIDE / max(h, w)
    if f < 1:
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("could not encode the card image")
    return base64.b64encode(buf.tobytes()).decode()


def parse_json(text: str) -> dict:
    """The first JSON object in the reply (models sometimes wrap it in ``` fences or prose)."""
    text = (text or "").strip()
    try:
        v = json.loads(text)
        if isinstance(v, dict):
            return v
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("the model did not answer with JSON")
    v = json.loads(m.group(0))
    if not isinstance(v, dict):
        raise ValueError("the model did not answer with a JSON object")
    return v


def build_prompt(candidates: list[dict], ocr_text: str | None) -> str:
    lines = [
        "You identify which membership / discount card programme the card photo shows.",
        "Choose ONLY from these candidates (family ids and their variant ids):",
        json.dumps(candidates, ensure_ascii=False),
    ]
    if ocr_text:
        lines.append(f"Text read from the card by OCR (may contain errors): {json.dumps(ocr_text[:1500], ensure_ascii=False)}")
    lines.append('Reply ONLY with JSON: {"family": "<candidate family id or null>", '
                 '"variant": "<variant id of that family or null>", "confidence": <number 0 to 1>}. '
                 "Use null when the photo does not clearly show one of the candidates. Never invent ids.")
    return "\n".join(lines)


class AiClassifier:
    def __init__(self, cfg: AiConfig, breaker_failures: int = 3, breaker_cooldown_s: float = 60):
        self.cfg = cfg
        self._fails = 0
        self._open_until = 0.0
        self._lock = threading.Lock()
        self._breaker = (breaker_failures, breaker_cooldown_s)

    @property
    def circuit_open(self) -> bool:
        return time.time() < self._open_until

    # ------------------------------------------------------------------ classification
    def classify(self, images: list, candidates: list[dict], ocr_text: str | None = None) -> AiAnswer:
        if self.circuit_open:
            return AiAnswer("circuit_open")
        t = time.perf_counter()
        try:
            prompt = build_prompt(candidates, ocr_text if self.cfg.send_ocr_text else None)
            raw = self._call(prompt, [_jpeg_b64(i) for i in images if i is not None][:2])
            ans = self._interpret(parse_json(raw), candidates)
            self._record(True)
        except Exception as e:                                   # noqa: BLE001 - any failure = no AI opinion
            self._record(False)
            log.warning("AI classification failed: %s", e)
            ans = AiAnswer("error", error=str(e)[:300])
        ans.ms = int((time.perf_counter() - t) * 1000)
        return ans

    def _interpret(self, d: dict, candidates: list[dict]) -> AiAnswer:
        fam = d.get("family")
        try:
            conf = max(0.0, min(1.0, float(d.get("confidence", 0) or 0)))
        except (TypeError, ValueError):
            conf = 0.0
        by_id = {c["family"]: c for c in candidates}
        if not isinstance(fam, str) or fam not in by_id:        # null, or an id we did not offer
            return AiAnswer("no_match", confidence=conf)
        var = d.get("variant")
        if not isinstance(var, str) or var not in {v["id"] for v in by_id[fam].get("variants", [])}:
            var = None
        status = "ok" if conf >= self.cfg.min_confidence else "low_confidence"
        return AiAnswer(status, fam, var, conf)

    # ------------------------------------------------------------------ connection test
    def test(self) -> dict:
        """A tiny text-only request: checks endpoint, key and model name. Does not send a card."""
        t = time.perf_counter()
        try:
            raw = self._call('Reply ONLY with this JSON: {"ok": true}', [])
            ok = parse_json(raw).get("ok") is True
            detail = "the model answered" if ok else f"unexpected answer: {raw[:120]!r}"
        except Exception as e:                                   # noqa: BLE001
            ok, detail = False, str(e)[:300]
        return {"ok": ok, "detail": detail, "latency_ms": int((time.perf_counter() - t) * 1000),
                "url": chat_url(self.cfg), "model": self.cfg.model}

    # ------------------------------------------------------------------ text-only JSON requests (OCR + AI, messages)
    def ask_json(self, prompt: str, max_tokens: int = 600, opts: RequestOptions | None = None,
                 trace: dict | None = None) -> tuple[dict | None, str, int, str | None]:
        """A text-only request answered with JSON: (answer, status ok|error|circuit_open, ms, error).
        opts: the section's request settings (model, sampling, tokens, JSON mode, timeout, system prompt).
        trace: filled with the request body (never the key) and the raw answer, for the Try it endpoints."""
        if self.circuit_open:
            return None, "circuit_open", 0, None
        t = time.perf_counter()
        raw = None
        try:
            raw = self._call(prompt, [], max_tokens, opts, trace)
            d = parse_json(raw)
            self._record(True)
            return d, "ok", int((time.perf_counter() - t) * 1000), None
        except Exception as e:                                   # noqa: BLE001 - any failure = no AI answer
            self._record(False)
            log.warning("AI request failed: %s", e)
            return None, "error", int((time.perf_counter() - t) * 1000), str(e)[:300]
        finally:
            if trace is not None:
                trace["raw"] = raw

    # ------------------------------------------------------------------ transport
    def build_body(self, prompt: str, images_b64: list[str], max_tokens: int = 200,
                   opts: RequestOptions | None = None) -> dict:
        """The request body. Without opts: the classification request, exactly as before (temperature 0,
        no system prompt). With opts: the section's settings; the instructions are the system prompt."""
        c = self.cfg
        model = (opts.model if opts and opts.model else None) or c.model
        if c.provider == "ollama":
            body = {"model": model, "prompt": prompt, "stream": False, **({"images": images_b64} if images_b64 else {})}
            if opts is None:
                body.update(format="json", options={"temperature": 0})
            else:
                o = {"temperature": opts.temperature, "top_p": opts.top_p, "num_predict": opts.max_tokens}
                if opts.top_k is not None:
                    o["top_k"] = opts.top_k
                if opts.seed is not None:
                    o["seed"] = opts.seed
                body.update(options=o, system=opts.system, **({"format": "json"} if opts.json_mode else {}))
            return body
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in images_b64]
        user = {"role": "user", "content": content if images_b64 else prompt}
        if opts is None:
            return {"model": model, "temperature": 0, "max_tokens": max_tokens, "messages": [user]}
        body = {"model": model, "temperature": opts.temperature, "top_p": opts.top_p, "max_tokens": opts.max_tokens,
                "messages": [{"role": "system", "content": opts.system}, user]}
        if opts.top_k is not None:
            body["top_k"] = opts.top_k
        if opts.seed is not None:
            body["seed"] = opts.seed
        if opts.json_mode:
            body["response_format"] = {"type": "json_object"}
        return body

    def _call(self, prompt: str, images_b64: list[str], max_tokens: int = 200, opts: RequestOptions | None = None,
              trace: dict | None = None) -> str:
        c = self.cfg
        body = self.build_body(prompt, images_b64, max_tokens, opts)
        if trace is not None:
            trace["request"] = {"url": chat_url(c), "body": body}            # the key is in a header, never here
        headers = {"Content-Type": "application/json"}
        if c.api_key:
            headers["Authorization"] = f"Bearer {c.api_key}"
        req = urllib.request.Request(chat_url(c), json.dumps(body).encode(), headers)
        timeout = opts.timeout_s if opts else c.timeout_s
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            body_txt = e.read()[:200].decode(errors="replace")
            hint = " (check the secret key)" if e.code in (401, 403) else " (check the model name)" if e.code == 404 else ""
            raise RuntimeError(f"HTTP {e.code} from the AI endpoint{hint}: {body_txt}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"cannot reach the AI endpoint: {e.reason}") from None
        if c.provider == "ollama":
            return data.get("response", "")
        return data["choices"][0]["message"]["content"]

    def _record(self, ok: bool):
        with self._lock:
            if ok:
                self._fails = 0
                return
            self._fails += 1
            failures, cooldown = self._breaker
            if self._fails >= failures:
                self._open_until = time.time() + cooldown
                self._fails = 0
                log.error("AI circuit breaker open for %ss", cooldown)
