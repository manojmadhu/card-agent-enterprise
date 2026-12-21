# AI classification and AI field extraction (optional, switchable)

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

## AI field extraction (optional, switchable)
A fallback for fields the OCR extraction could not read well enough. Separate switch
(`fields_enabled`, off by default) on the **same connection** (endpoint, model, key); it works whether AI
classification is on or off. Console: **AI & API keys → AI field extraction**.

```
stage 6 field extraction (OCR: layout boxes, crop, label, full text)
  └─ any field of a photographed side that was not read, has the wrong format, or has a confidence
     below the threshold?  ── no → nothing is sent
        yes → ONE text-only request: the full-card OCR text of every used photo ([front side] / [back side],
              one line per text row) + the definitions of those fields (name, format regex, required)
            → answer per field {value, confidence}, re-checked:
                normalised like the OCR value and matching the field's regex
                confidence >= fields_min_confidence
                (fields_require_in_text) the value appears in the OCR text, ignoring spaces and punctuation
            → not read / wrong format: filled · low-confidence reading: replaced only by a different, more
              confident answer, or confirmed (confidence raised) by the same value
stage 7 card rules and stage 8 decision run on the result, as before
```

| Key | Default | Meaning |
|---|---|---|
| `fields_enabled` | `false` | switch; needs `endpoint` and `model` |
| `fields_threshold` | `null` | fields below this confidence are asked; `null` = the decision setting `scoring.field_min_confidence` (0.55), the threshold behind `LOW_CONFIDENCE:<field>` |
| `fields_min_confidence` | `0.7` | AI answers below this are not used |
| `fields_require_in_text` | `true` | the value must appear in the OCR text: the model may pick and clean text, never invent it. Off: a value the OCR did not see at all can be used (only the format and confidence checks remain) |
| `fields_review` | `false` | a field filled or replaced by the AI adds `AI_FIELDS` → REVIEW |

No photo is sent, only the OCR text, so a text-only model works. Values the AI provided have
`fields.*.source = "ai"` (`box` null). Errors, timeouts, malformed JSON and the circuit breaker (shared with
classification) leave the fields as the OCR read them; the decision is then the same as without the
feature. Off = no call and identical results.

Response block `ai_fields` (additive, schema 2.2; `null` while it is off or no card was recognised):
```json
"ai_fields": {"model": "qwen2.5vl:7b", "threshold": 0.55, "called": true, "status": "ok",
              "asked": ["holder_name"], "filled": ["holder_name"], "replaced": [], "confirmed": [],
              "rejected": {}, "ms": 910, "error": null}
```
`status`: `not_needed` (every field read well enough, no call), `no_text`, `ok`, `error`, `circuit_open`.
`rejected` gives the reason per field: `not found`, `wrong format`, `low confidence 0.42`,
`not in the OCR text`, `not more confident than the OCR reading`. Metrics:
`cardagent_ai_field_calls_total{status}`, `cardagent_ai_fields_total{outcome}`.

The separate image-based VLM field fallback (`vlm.*` in settings.yaml) is unchanged and runs inside
stage 6, before this step.
