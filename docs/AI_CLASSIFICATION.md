# AI classification, OCR + AI and rejection messages (optional, switchable)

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

## OCR + AI (optional, switchable)
Added on top of the unchanged pipeline, on the **same connection** (endpoint, model, key), with its own
switch (`fields_enabled`, off by default); it works whether AI classification is on or off. Console:
**AI & API keys → OCR + AI**. Only text is sent (the OCR text), never a photo, so a text-only model works.

**Card type, when classification fails** (`fields_card_type`, on with the feature). Classification comes
first: the evidence, and AI classification when it is on. Only when it cannot recognise the card
(`UNKNOWN_CARD_TYPE` / `AMBIGUOUS_CARD_TYPE`, not `SIDES_MISMATCH`) is the model given the OCR text of every
photo and the registered programmes (id, name, issuer, country, variants, keywords; the evidence's best
candidates first) and asked for `{"card_type": "<id>", "confidence": …}`. An offered id with confidence
≥ `fields_min_confidence` is used: the card goes through the rest of the pipeline as that programme
(variant, sides, field boxes, card rules) and gets the reason `AI_CARD_TYPE`: an ACCEPT becomes REVIEW, a
REJECT (e.g. expired) stays REJECT.

**Fields the marked field box could not read.** The pipeline's field extraction runs unchanged. Afterwards,
every field of a photographed side that the field box did not read (neither the OCR lines inside the box,
`ocr_layout`, nor the OCR of the box crop, `ocr_roi`) is asked from the model in one request, with the
full-card OCR text ([front side] / [back side], one line per text row) and those fields' definitions:

```
{"fields": {"card_number": {"value": "2210 4577 83", "confidence": 0.94},
            "holder_name": {"value": "MARIAM YOUSEF", "confidence": 0.9}}}
```

Each answer is normalised like the OCR value and used only if it matches the field's regex, reaches
`fields_min_confidence` and (`fields_require_in_text`, default on) appears in the OCR text, ignoring spaces
and punctuation: the model may pick and clean text, never invent it. A field with no valid value is
**filled**; a value the pipeline found next to the label or anywhere on the card is **replaced** by a
different AI answer, or **confirmed** by the same one. A field the box read is never sent, whatever its
confidence. Card rules and the decision then run on the result.

| Key | Default | Meaning |
|---|---|---|
| `fields_enabled` | `false` | switch; needs `endpoint` and `model` |
| `fields_card_type` | `true` | ask the card type when classification fails (`AI_CARD_TYPE` → REVIEW) |
| `fields_min_confidence` | `0.7` | AI answers (fields and card type) below this are not used |
| `fields_require_in_text` | `true` | a field value must appear in the OCR text. Off: only the format and confidence checks remain |
| `fields_review` | `false` | a field filled or replaced by the AI adds `AI_FIELDS` → REVIEW |

Values the AI provided have `fields.*.source = "ai"` (`box` null). Errors, timeouts, malformed JSON and the
circuit breaker (shared with classification) leave everything as the pipeline decided. Off = no call and
identical results. (`fields_threshold` was removed; a stored config that still has it stays valid.)

Response block `ai_fields` (additive, schema 2.2; `null` while OCR + AI is off):
```json
"ai_fields": {"model": "qwen2.5:7b", "called": true, "status": "ok", "asked": ["holder_name"],
              "filled": ["holder_name"], "replaced": [], "confirmed": [], "rejected": {}, "ms": 910, "error": null,
              "card_type": null}
```
`status` (field request): `no_card`, `not_needed` (the boxes read every field, no call), `no_text`, `ok`,
`error`, `circuit_open`. `rejected` per field: `not found`, `wrong format`, `low confidence 0.42`,
`not in the OCR text`. `card_type` (only when classification failed): `{called, status (ok, no_match,
low_confidence, no_text, error, circuit_open), family, confidence, ms, error}`.

## Rejection message
Every REJECT result has `message`: one text for the person who sent the card, consolidated from the final
`reasons` (pipeline reasons, quality issues such as `GLARE` or `LOW_RESOLUTION`, `SIDE_REQUIRED:back`, and
failed custom rules, which contribute their own message). `message_source` says how it was made:

* `reasons` (always available): built from the reasons, e.g. *"The card could not be accepted: there is
  glare on the card; the photo resolution is too low. Please take a new photo of the card: sharp, well lit,
  without glare, filling the frame."*
* `ai` (`message_enabled: true`, needs the connection): the model writes it from the reason codes and their
  meanings (no photo, no OCR text, no field values are sent). An error or an unusable answer falls back to
  `reasons`.

ACCEPT and REVIEW results have `message: null`. The message is made after the custom rules, so it matches
the final decision; it is stored with the run. Metric: `cardagent_reject_messages_total{source}`.

Metrics: `cardagent_ai_field_calls_total{status}` (card type calls as `card_type_<status>`),
`cardagent_ai_fields_total{outcome}`.

The image-based VLM field fallback (`vlm.*` in settings.yaml) is a separate, older feature, off in
settings.yaml (`vlm.enabled: false`); when switched on it runs inside field extraction, before OCR + AI.
