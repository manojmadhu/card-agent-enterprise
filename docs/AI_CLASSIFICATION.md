# AI classification (optional, switchable)

An optional extra opinion on **which card** a photo shows, from a self-hosted vision-language model.
It is **off by default**. While it is off, no AI call is made and every result is exactly what the
evidence-only pipeline produces. Switch it on and off, and set the connection, from the web console
(Admin → AI & API keys) or the API (`/v1/ai/config`, [API.md](API.md) §9). Changes are stored in Qdrant
and reach every replica within 5 s, without a restart.

## Where it sits in the pipeline
```
1 Quality → 2 Detect → 3 OCR → 4 Features → 5 Shortlist (Qdrant + keywords) → 6 Verify (ORB + RANSAC)
→ 7 Family scoring  ← AI here: tie-break, or a weighted 5th signal
→ 8 Variant scoring ← and here (same answer, or one more call in tie-break mode)
→ 9 Sides → 10 Align → 11 Extract → 12 Rules → Decide (+ AI_ASSISTED → REVIEW when the AI changed the decision)
```
The AI only ranks the candidates the evidence already found (top 5 by default). It cannot add a card the
evidence did not see, and it is never asked when two photos show different cards (`SIDES_MISMATCH`).

## Modes
| | `tie_break` (default) | `signal` |
|---|---|---|
| When the AI is asked | only when the evidence cannot separate the top candidates (would be `AMBIGUOUS_CARD_TYPE` / `AMBIGUOUS_VARIANT`) | every request with candidates |
| How the answer is used | picks among the tied candidates, only one scoring ≥ `min_evidence` | `score = (1 − weight) × evidence + weight × AI` (AI = its confidence for its pick, 0 for the others), then the normal min / margin decision |
| Latency | added only to ambiguous cards | added to every request (the model's response time; not yet measured on a T4) |
| Good for | fewer manual reviews of look-alike programmes | evaluating the AI on all traffic |

In both modes, an answer that is not usable changes nothing: an id that was not offered, `null`, a
confidence below `min_confidence`, malformed JSON, an error or a timeout. Repeated failures open a circuit
breaker (`ai.circuit_breaker_failures`, `ai.circuit_breaker_cooldown_s` in settings.yaml) so an AI outage
costs nothing.

**`review_ai_decisions` (default on).** When the AI changed the family or variant that was decided, the
result gets the reason `AI_ASSISTED` and goes to REVIEW (an ACCEPT becomes REVIEW; a REJECT stays REJECT).
Switch it off only after an evaluation shows the AI's picks can be trusted.

## Setup with the compose stack (Ollama, fully offline)
1. On a connected machine: `ollama pull qwen2.5vl:7b`, and copy the models into the `ollama` volume of the
   offline host ([OPERATIONS.md](OPERATIONS.md) §2).
2. Start the VLM container: `docker compose -f deploy/docker-compose.yml --profile vlm up -d`.
   It is reachable only on the private network, as `http://vlm:11434`.
3. In the console (Admin → AI & API keys), or with the API:
   ```bash
   curl -X PATCH -H "$H" -H "Content-Type: application/json" http://127.0.0.1:8080/v1/ai/config \
        -d '{"provider": "openai", "endpoint": "http://vlm:11434/v1", "model": "qwen2.5vl:7b"}'
   curl -X POST -H "$H" http://127.0.0.1:8080/v1/ai/test          # {"ok": true, ...}
   curl -X PATCH -H "$H" -H "Content-Type: application/json" http://127.0.0.1:8080/v1/ai/config -d '{"enabled": true}'
   ```
   Ollama needs no key. For a server that needs one (vLLM `--api-key`, a proxy), set `api_key`.

Any OpenAI-compatible server works (`provider: openai`, endpoint ending in `/v1`): vLLM, LM Studio,
LocalAI, llama.cpp server. The model must accept images.

## No public AI services
The endpoint must be inside the private network: a private or loopback IP, a single-label service name
(`vlm`), a private suffix (`.internal`, `.local`, `.lan`, `.corp` …), or a name that resolves only to
private addresses. Anything else is refused with `422`. Only `ai.allow_public_endpoints: true` in
settings.yaml (startup only, not changeable through the API) lifts this. Card photos are personal data.

## Proving it before relying on it
1. Run an evaluation with AI off (`POST /v1/evaluations`), and note `accept_precision`, `automation_rate`
   and the REVIEW reasons.
2. Switch AI on (`tie_break`, `review_ai_decisions: true`) and run the same set again. Evaluations use the
   live AI config.
3. Compare: rows with `ai.changed` show what the AI decided. Count how often its pick matched the label.
4. Only when its picks are reliably right, consider `review_ai_decisions: false`, then run the evaluation
   again and keep the gate (ACCEPT precision ≥ 99 %). Raise `min_evidence` first (for example to
   `scoring.family_min`, 0.5): with review off, a tie-break pick is accepted on the AI's word plus that much evidence.

Watch `cardagent_ai_calls_total{status}` (errors, `circuit_open`) and `cardagent_ai_changed_total` in Prometheus.

## Secret key
Write-only through the API: responses show only `api_key_set` and the last 4 characters. It is never
logged, and never stored in runs. In Qdrant it is kept in the AI config point (Qdrant is private and needs
its own API key). Rotate it with `PATCH {"api_key": "<new>"}`; clear it with `"api_key": ""`.

## Not covered
The AI classifier does not read field values. Unreadable fields still use the separate VLM field fallback
(`vlm.*` in settings.yaml, unchanged).
