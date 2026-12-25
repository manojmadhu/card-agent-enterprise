# API reference (v1)

One API for every operation. Interactive OpenAPI docs: `http://<host>:8080/docs` (Swagger UI) and `/redoc`; the raw description is `/openapi.json`. Both pages are served from files bundled with the API (`src/cardagent/api/static/docs`), so they work without internet.

* **Open** endpoints need no credentials. **Admin** endpoints need the header `X-Admin-Token: <CARDAGENT_API__ADMIN_TOKEN>`.
  Without a configured token every admin endpoint answers `403`; with a wrong token, `401`.
* **Client** endpoints (validation) are open until API keys are switched on (`PATCH /v1/access`, section 9);
  then they need `X-API-Key: <key>` (or the admin token) and answer `401` without it.
* Errors are `{"detail": "..."}`. `422` = invalid input (nothing changed), `409` = ownership conflict,
  `503` = Qdrant unreachable (retry; header `Retry-After`).
* Images: `image/jpeg`, `image/png` or `image/webp`, at most `api.max_image_bytes` (8 MB). Otherwise `415` / `413`.
* **CORS.** A browser app on another origin (e.g. the web console on the Vite dev server) must be listed in
  `api.cors_origins`, e.g. `CARDAGENT_API__CORS_ORIGINS='["http://localhost:5173"]'`. Allowed: methods GET, POST,
  PUT, PATCH, DELETE; request headers `Content-Type`, `X-Admin-Token`, `X-API-Key`, `Accept`, `Cache-Control`, `Last-Event-ID`;
  the browser may read `Retry-After`. No cookies/credentials. `localhost` and `127.0.0.1` are different origins.
  Not needed when the console is served through the same-origin reverse proxy.

| Group | Method | Path | Access |
|---|---|---|---|
| Validation | POST | `/v1/cards/validate` | client |
| | POST | `/v1/cards/validate/stream` | client |
| | GET | `/v1/pipeline/steps` | open |
| Cards | GET | `/v1/cards` | open |
| | GET | `/v1/cards/{family_id}` | open |
| | PUT | `/v1/cards/{family_id}` | admin |
| | DELETE | `/v1/cards/{family_id}` | admin |
| Reference images | GET | `/v1/cards/{family_id}/references` | admin |
| | POST | `/v1/cards/{family_id}/variants/{variant_id}/references` | admin |
| | GET | `/v1/cards/{family_id}/references/{ref_id}/image` | admin |
| | DELETE | `/v1/cards/{family_id}/references/{ref_id}` | admin |
| Registry | GET | `/v1/registry` | open |
| | POST | `/v1/registry/sync` | admin |
| | POST | `/v1/registry/reload` | admin |
| Runs & review | GET | `/v1/runs` | admin |
| | GET | `/v1/runs/{run_id}` | admin |
| | GET | `/v1/runs/{run_id}/image` | admin |
| | DELETE | `/v1/runs/{run_id}` | admin |
| | POST | `/v1/runs/{run_id}/review` | admin |
| | GET | `/v1/review` | admin |
| | POST | `/v1/runs/prune` | admin |
| Statistics | GET | `/v1/stats` | admin |
| Settings | GET | `/v1/settings` | open |
| | PATCH | `/v1/settings` | admin |
| | DELETE | `/v1/settings` | admin |
| Evaluation | POST | `/v1/evaluation-sets` | admin |
| | POST | `/v1/evaluation-sets/from-runs` | admin |
| | GET | `/v1/evaluation-sets` | admin |
| | GET / DELETE | `/v1/evaluation-sets/{set_id}` | admin |
| | POST | `/v1/evaluations` | admin |
| | GET | `/v1/evaluations` | admin |
| | GET / DELETE | `/v1/evaluations/{evaluation_id}` | admin |
| AI classification | GET / PATCH / DELETE | `/v1/ai/config` | admin |
| | POST | `/v1/ai/test` | admin |
| Backups | GET | `/v1/backups/qdrant` | admin |
| | GET / POST | `/v1/backups` | admin |
| | POST | `/v1/backups/upload` | admin |
| | GET / DELETE | `/v1/backups/{backup_id}` | admin |
| | GET | `/v1/backups/{backup_id}/download` | admin |
| | POST | `/v1/backups/{backup_id}/restore` | admin |
| | POST | `/v1/backups/export` | admin |
| | POST | `/v1/backups/restore-file` | admin |
| Live requests | GET | `/v1/live` | admin |
| | GET | `/v1/live/{live_id}` | admin |
| Webhook | GET / PATCH / DELETE | `/v1/webhook` | admin |
| | POST | `/v1/webhook/test` | admin |
| | GET | `/v1/webhook/deliveries` | admin |
| | POST | `/v1/webhook/deliveries/{delivery_id}/resend` | admin |
| API keys | GET / PATCH | `/v1/access` | admin |
| | POST | `/v1/access/keys` | admin |
| | DELETE | `/v1/access/keys/{key_id}` | admin |
| Health | GET | `/health/live`, `/health/ready`, `/metrics` | open |

---

## 1. Validation

### POST /v1/cards/validate
Multipart form, **one card per request, 1 or 2 photos** (one per side):

| Field | Meaning |
|---|---|
| `image` | one photo; the side it shows is detected (the original field, unchanged) |
| `front`, `back` | a photo of that side; the label is trusted unless the photo clearly shows the other side |
| `images` | 1–2 photos (repeat the field); the sides are detected |
| `request_id` | text, optional |
| `straighten` | `true` / `false`, optional (form field or query parameter): straighten the card for this request, overriding the setting `normalise.straighten` (section 5). `false` = the photo is used as taken, for clients that send photos already cropped to the card. Any other value: `422` |

Query: `store` (default `true`). No photo, or more than 2, answers `422`. Cards printed on both sides
are explained in [Two-sided cards](TWO_SIDED_CARDS.md).

* A retry with the same `request_id` **and** the same photos returns the first answer (idempotency
  cache per process, `api.idempotency_cache_size`). Different photos are always processed. With API keys,
  the cache is per key: another client using the same `request_id` gets its own answer.
* Each decision is recorded as a run (history, review queue, statistics) unless `runs.enabled=false` or
  `?store=false`. The response then carries `run_id`.

Response (`src/cardagent/schemas.py`; `python -m cardagent.schemas` prints the JSON Schema):
```json
{
  "schema_version": "2.2", "request_id": "t1", "run_id": "5c0f…", "status": "ACCEPT", "reasons": [],
  "card": {"family": "ae.fazaa", "family_name": "Fazaa", "country": "AE", "issuer": "Fazaa",
           "family_confidence": 0.93, "variant": "gold", "variant_name": "Fazaa Gold", "variant_confidence": 0.88},
  "fields": {"card_number": {"value": "2210457783", "confidence": 0.95, "source": "ocr_layout", "valid_format": true, "side": "back",
                             "box": [0.055, 0.417, 0.463, 0.516], "layout": "reference"},
             "expiry_date": {"value": "11/27", "valid_until": "2027-11-30", "confidence": 0.95, "source": "ocr_layout", "valid_format": true, "side": "front",
                             "box": [0.053, 0.74, 0.266, 0.807], "layout": "card"}},
  "validation": [{"rule": "not_expired", "field": "expiry_date", "critical": true, "result": "pass", "detail": "valid_until=2027-11-30"}],
  "quality": {"passed": true, "card_detected": true, "rotation": 0, "aligned_to_reference": true},
  "photos": [{"photo": 0, "upload": "front", "declared": "front", "side": "front", "status": "used", "side_corrected": false,
              "quality": {"…": "…"}, "reference_id": "…", "inliers": 150, "fields": ["holder_name", "expiry_date"]},
             {"photo": 1, "upload": "back", "declared": "back", "side": "back", "status": "used", "side_corrected": false,
              "quality": {"…": "…"}, "reference_id": "…", "inliers": 185, "fields": ["card_number"]}],
  "missing_sides": [],
  "candidates": {"family": [{"id": "ae.fazaa", "score": 0.93, "signals": {"text": 1.0, "embed": 0.7, "geometry": 1.0, "colour": 0.9}}]},
  "ai": null,
  "ai_fields": null,
  "message": null,
  "message_lang": null,
  "messages": null,
  "message_source": null,
  "model_versions": {"pipeline": "1.0.0", "registry": "…", "embedder": "…", "ocr": "…"},
  "timings_ms": {"quality": 5, "normalise": 18, "ocr_full": 397, "features": 15, "identify": 208, "extract": 558},
  "processing_ms": 1400
}
```
`status`: `ACCEPT` (automatic), `REVIEW` (a person must decide; the run enters the review queue),
`REJECT`. Reason codes: `RETAKE_REQUIRED` (+ quality issues), `INVALID_IMAGE`, `UNKNOWN_CARD_TYPE`,
`AMBIGUOUS_CARD_TYPE`, `AMBIGUOUS_VARIANT`, `FIELD_UNREADABLE:<field>`, `LOW_CONFIDENCE:<field>`,
`RULE_FAILED:<rule>:<field>`, `CARD_EXPIRED`, for two-sided cards `SIDE_REQUIRED:<side>`
(REJECT: the card needs a photo of that side — ask for it) and `SIDES_MISMATCH` (REVIEW: the two photos
show different cards), `AI_ASSISTED` (REVIEW: the AI classifier changed which card or variant was
decided; section 9), `AI_FIELDS` (REVIEW, only with `fields_review`: a field was read by OCR + AI) and
`AI_CARD_TYPE` (REVIEW: classification failed and OCR + AI named the card type; section 9). Every result
with a reason (REJECT, REVIEW, …) has `message` (one text from all the reasons, worded for the status),
`message_lang`, `messages` (every language available) and `message_source` (`ai` or `reasons`); no
reasons: all `null`. Send `message_lang` (e.g. `ar` or `ar,en`) to choose
the languages for one request.

**Straightening (`quality`).** `straighten` (on for this photo or not), `detector` and `card_detected`:
`colour` / `edges` = the card's outline was found and its perspective corrected (`card_detected: true`);
`frame` = the photo is already cropped to the card (something printed on it looked like a card), used
whole; `none` = no outline found, used whole; `off` = straightening off, used as taken
(`card_detected: null`). Without an outline a portrait photo is turned to landscape, never squashed.
An outline must look like a card: card proportions, corners near 90°, opposite sides of similar length,
10–98.5 % of the photo and not touching its border. Faint edges (a dark card on a dark background) are
searched only when the normal edge levels find nothing. When straightening is off, the alignment to the
matched reference image still corrects tilt.

**Where a value came from.** `fields.*.source` is `ocr_layout` (the OCR line(s) inside the field box),
`ocr_roi` (a second OCR pass on the crop of the box), `ocr_label` (the text next to or under the field's
label, e.g. `EXP`), `ocr_fulltext` (the field's pattern found anywhere on the card), `vlm`, `ai` (OCR + AI: the
field box could not read it; section 9), or `none`.
`box` is where the value was read, as `[x0, y0, x1, y1]` fractions of the reference image (`null` for
`ocr_fulltext`, `vlm`, `ai` and `none`). `layout` says which boxes were used: `reference` (boxes marked or
detected on the matched reference image) or `card` (the `roi` of the card definition). See
[Field layout](FIELD_LAYOUT.md). `box` and `layout` are additive; they need no new schema version.

Schema 2.2 is 2.1 plus `ai` (null while AI classification is off; section 9) and, additive, `ai_fields`
(null while OCR + AI is off), `message`, `message_lang`, `messages` and `message_source` (results with reasons). Schema 2.1 is 2.0 plus
`photos`, `missing_sides` and `fields.*.side`. Both are additive. `quality` is the main
photo's (the front when there is one). `photos[].status`: `used`, `not_used` (a second photo of the same
side, or a side the card does not have), `retake` (failed the quality gate), `invalid` (not an image).

**Custom rules (optional).** The request parameters the admin defines (defaults `expected_card_type`,
`expected_variant`, `expected_fields`), as form fields or query parameters: checked after the pipeline,
before the result is stored. Rules are shared or belong to one programme; a failed rule makes the result
REJECT or REVIEW (`INVALID_CARD_TYPE`, `INVALID_VARIANT`, `INVALID_HOLDER_NAME`, …); the pipeline's own
decision stays in `custom_rules.pipeline`. See section 10 and [CUSTOM_RULES.md](CUSTOM_RULES.md).

### POST /v1/cards/validate/stream
Same form fields and `store` as above, plus query `mode=delta|snapshot` (default `delta`). Answers with
**Server-Sent Events** (`text/event-stream`) while the card is processed. Never served from the cache.

`StepState = {id, status, summary, ms, detail}` with `status` one of
`pending | running | pass | warn | fail | skip`, over the 11 steps of `GET /v1/pipeline/steps`:
`ingest, quality, normalise, ocr, embed, search, family, variant, fields, rules, decision`.

| Event (mode=delta) | Data |
|---|---|
| `snapshot` | first event: `{"steps": [StepState…]}`, all pending |
| `step` | one StepState, each time a step starts or finishes |
| `image` | once: `{"normalisedUrl": "data:image/jpeg;base64,…"}` (the straightened card) |
| `result` | last event: `{"steps": […], "normalisedUrl": "…", "result": <validation response>}` |
| `photo_image` | two photos only, once per photo: `{"photo": 0, "label": "front", "normalisedUrl": "…"}` |
| `error` | `{"detail": "…"}` if processing failed after the stream started |

**Two photos.** Steps `ingest`, `quality`, `normalise`, `ocr` and `embed` run once per photo and are
merged into the same step: `status` is the worst finished photo (`running` while any photo is in it),
`summary` reads `front: … · back: …`, and `detail` is the first photo's detail plus
`photos: [{photo, label, status, summary, detail}]`. Snapshots also carry
`photos: [{photo, label, side, normalisedUrl}]`; labels become the detected side once known. The
`fields` step lists each field's `side` and adds `photos`, `missing_sides` and `side_assignment`.
A one-photo stream is unchanged.

With `mode=snapshot` every event is `snapshot` with the full `{steps, normalisedUrl?}`, the last one is
`result`. `detail` per step: quality checks, OCR tokens, embedding (first 768 values), shortlisted and
verified references, family and variant candidates with their signals, extracted fields, rule results.

```bash
curl -N -F image=@card.jpg http://127.0.0.1:8080/v1/cards/validate/stream
curl -N -F front=@card_front.jpg -F back=@card_back.jpg http://127.0.0.1:8080/v1/cards/validate/stream
```

---

## 2. Cards and reference images
A **card family** (programme) has variants, field definitions and rules; the schema is
`src/cardagent/registry/models.py`, examples in `examples/cards/`. Every change touches only that
card's points in Qdrant and is live on all replicas within `qdrant.refresh_seconds`.

**Sides.** `sides` lists the card's sides (default `[{"id": "front"}]`) and every field has a `side`
(default `front`); its `roi` is measured on a reference image of that side. A side is required when a
required field is printed on it (override with `required: true|false`). Reference images are stored per
variant **and side**. Details: [Two-sided cards](TWO_SIDED_CARDS.md).

**Ownership.** Cards imported from `registry/` (`source: registry`) are managed in Git. Changing or
deleting them (or their reference images) through the API answers `409` unless `?force=true`; a forced
change hands the card to the API, and later syncs leave it alone. Cards created through the API are
`source: api` and are never touched by a sync.

| Endpoint | Notes |
|---|---|
| `GET /v1/cards` | every family with `sides`, variants, reference counts (total and `reference_images_by_side`), owner and last change |
| `GET /v1/cards/{id}` | definition + `sides` (`[{id, required, fields}]`) + `variants` (reference counts, total and by side) + `variants_without_references` + `missing_references` (`[{variant, side}]` without any reference image); `?format=yaml` returns the definition as YAML |
| `PUT /v1/cards/{id}` | create (`201`) or replace (`200`). JSON body, or YAML with `Content-Type: application/yaml`. The id in the body must match the URL. Removing a variant (or a side) deletes its reference images; changing field ROIs or sides re-extracts this card's keypoints. Response includes `created`, `changed`, `references_deleted`, `keypoints_refreshed` |
| `DELETE /v1/cards/{id}` | removes the definition and all its reference vectors and stored images |
| `GET /v1/cards/{id}/references` | `sides`, and reference images per variant: `ref_id`, `side`, `filename`, `sha256`, `source`, `added_at` |
| `POST /v1/cards/{id}/variants/{variant}/references` | multipart `images` (1–20 files). Query `side` (`front` default, or `back`; `422` if the card has no such side) and `detect_card` (default `true`: find and straighten the card in a photo; use `false` for flat scans). Response adds `side` and `reference_images_in_side`. Per file: `created`, `exists` (same image already stored) or `rejected` with an error. `201` if any was created, `422` if all were rejected |
| `GET /v1/cards/{id}/references/{ref_id}/image` | the stored reference image; `?frame=card` returns it straightened to the 1012 × 638 card frame that `roi` and layout boxes are measured on (JPEG) |
| `GET /v1/cards/{id}/references/{ref_id}/layout` | the field boxes of this reference image: `layout` (`{fields, source, updated_at, updated_by}` or `null`), `effective` (every field of its side with `box` and `from`: `reference` or `card`), `unknown_fields` (stored boxes of fields that no longer exist) |
| `PUT /v1/cards/{id}/references/{ref_id}/layout` | body `{"fields": {"holder_name": [x0, y0, x1, y1], …}, "source": "manual"}`; fractions of the reference image, fields of this side only, each at least 1 % wide and high (`422` otherwise). Fields left out use the card's `roi`. `{"fields": {}}` removes the layout. Re-extracts this reference's keypoints |
| `DELETE /v1/cards/{id}/references/{ref_id}/layout` | back to the card's `roi` for every field |
| `POST /v1/cards/{id}/references/{ref_id}/layout/detect` | OCR the reference image and suggest a box per field (`suggested`: `found`, `box`, `text`, `confidence`, `method`). `?save=true` stores the boxes that were found (`source: detected`); fields not found keep their current box. Also returns the OCR `lines`. `409` if the image file is missing |
| `DELETE /v1/cards/{id}/references/{ref_id}` | removes one reference image |

```bash
H="X-Admin-Token: $CARDAGENT_API__ADMIN_TOKEN"
curl -X PUT -H "$H" -H "Content-Type: application/yaml" --data-binary @examples/cards/ae/fazaa.yaml \
     http://127.0.0.1:8080/v1/cards/ae.fazaa
curl -X POST -H "$H" -F images=@gold_1.jpg -F images=@gold_2.jpg \
     http://127.0.0.1:8080/v1/cards/ae.fazaa/variants/gold/references
curl -X POST -H "$H" -F images=@gold_back_1.jpg "http://127.0.0.1:8080/v1/cards/ae.fazaa/variants/gold/references?side=back"
# field boxes of one reference image: detect and save, or mark by hand
curl -X POST -H "$H" "http://127.0.0.1:8080/v1/cards/ae.fazaa/references/$REF/layout/detect?save=true"
curl -X PUT -H "$H" -H "Content-Type: application/json" -d '{"fields": {"holder_name": [0.05, 0.55, 0.75, 0.68]}}' \
     http://127.0.0.1:8080/v1/cards/ae.fazaa/references/$REF/layout
```

---

## 3. Registry
| Endpoint | Notes |
|---|---|
| `GET /v1/registry` | `version` (Qdrant revision; changes on every card or settings write), family/variant/reference counts |
| `POST /v1/registry/sync` | incremental import of `registry/cards/**/*.yaml` and `registry/refs/<family>/<variant>/*` (front; back images in `<variant>/back/`) (same as `tools/sync_registry.py`). Query `prune` (default `true`: delete registry-owned cards whose files are gone), `reembed` (default `false`: re-embed every reference after an embedder change). An invalid YAML answers `422` and changes nothing |
| `POST /v1/registry/reload` | reload cards and settings from Qdrant now (replicas also check every `refresh_seconds`) |

---

## 4. Runs, review queue and statistics
A **run** is one stored validation: summary fields, the full response (`result`), the photos (if
`runs.store_images`; one, or front and back), and the review. Runs older than `runs.retention_days`
are deleted hourly. Run list items carry `photos` (the number of uploaded photos); the run itself has
`images: [{photo, side, upload, path}]`.

| Endpoint | Notes |
|---|---|
| `GET /v1/runs` | newest first, without `result`. Filters: `status`, `family`, `review_status` (`none`, `pending`, `accepted`, `rejected`), `since`, `until` (ISO-8601, e.g. `2026-11-24` or `2026-11-24T08:00:00Z`), `limit` (≤ 200). Paging: pass `next_before` from the response as `before` |
| `GET /v1/review` | the review queue: runs with `review_status=pending`, plus the `pending` count. Filter `family`, paging as above |
| `GET /v1/runs/{id}` | everything, including the full `result` |
| `GET /v1/runs/{id}/image` | an uploaded photo: by default the main one (front when present); `?side=back` the photo used as that side, `?photo=1` the photo at that upload position |
| `DELETE /v1/runs/{id}` | deletes the run and its photos |
| `POST /v1/runs/{id}/review` | body below; works on any run (e.g. a wrong ACCEPT found later) |
| `POST /v1/runs/prune` | delete runs older than `older_than_days` (default `runs.retention_days`) now |
| `GET /v1/stats` | from stored runs, default the last 7 days. Query `since`, `until`, `family`. Returns `by_status`, `auto_accept_rate`, `review_rate`, `review_queue`, `review_agreement` (share of reviews that accepted the card), `latency_ms` (p50/p95/max), `top_reasons`, `by_family`, `per_day`, `truncated` |

Review body:
```json
{"decision": "accept", "family": "ae.fazaa", "variant": "gold",
 "fields": {"card_number": "2210457783"}, "reviewer": "agent.42", "note": "glare on number", "enroll": true}
```
* `decision`: `accept` (the card is genuine and valid) or `reject`.
* `family` / `variant`: the correct identification; default what the agent found. Required for `accept`
  when the agent could not identify the card.
* `fields`: corrected values (only fields defined for the family).
* `enroll`: with `accept`, adds the run's photos as reference images of that variant, each as the side it
  shows, so the same design is recognised next time. Not allowed with `reject` (`422`).
* `photo_sides` (optional, with `enroll`): the side of each photo by position, e.g. `{"0": "back"}`, when
  the agent did not assign it (unknown card) or assigned it wrongly.
* Response `review.enrolled` (first photo, as before) and `review.enrolled_photos`
  (`[{photo, side, ref_id, status}]`).

---

## 5. Settings
Effective settings = `config/settings.yaml` + `CARDAGENT_*` environment variables + **overrides** stored
in Qdrant. Overrides reach every replica within `refresh_seconds` and need no restart. Only decision
thresholds and weights can be overridden; models, OCR, storage and credentials stay in the file/env.

| Endpoint | Notes |
|---|---|
| `GET /v1/settings` | `effective`, `defaults` (file/env), `overrides`, `tunable` (keys that PATCH accepts), `fixed` (the rest, read-only) |
| `PATCH /v1/settings` | merge-patch the overrides: a value sets it, `null` removes it (back to the default), a section set to `null` removes all of that section. The result is validated as a whole (types, weights summing to 1) before it is stored |
| `DELETE /v1/settings` | remove all overrides, or one section with `?section=scoring` |

Tunable sections: `scoring.*` (family/variant weights, `family_min`, `family_margin`, `variant_min`,
`variant_margin`, `reject_below`, `geometry_required_without_text`, `field_min_confidence`,
`sides_mismatch_geometry`),
`quality.*`, `normalise.straighten` (default `true`; a request can override it with `straighten=`,
section 1), `retrieval.*` except `orb_features`, and `embedder.similarity_floor`.

```bash
curl -X PATCH -H "$H" -H "Content-Type: application/json" \
     -d '{"scoring": {"family_min": 0.55}}' http://127.0.0.1:8080/v1/settings
```
Test a change first with a what-if evaluation (section 6).

---

## 6. Evaluation
Measures accuracy on labelled photos. Use it before a threshold change, after adding cards, and in CI.

**Evaluation set as a zip**: `manifest.json` plus the photos it lists (paths relative to the manifest):
```json
[
  {"file": "photos/001.jpg", "family": "ae.fazaa", "variant": "gold", "expected_status": "ACCEPT",
   "fields": {"card_number": "2210457783", "expiry_date": "11/27"}},
  {"file": "photos/002.jpg", "family": "ae.esaad", "variant": "platinum", "expected_status": "REJECT"},
  {"file": "photos/003.jpg", "family": null, "variant": null, "expected_status": "REJECT"}
]
```
`fields` is optional (checked when given). Up to `evaluation.max_set_bytes` (500 MB).
Cards photographed on both sides use `files` instead of `file`: `{"front": "photos/004f.jpg",
"back": "photos/004b.jpg"}`, or a list of 1–2 paths whose sides are detected. Sets built from reviewed
runs include every photo of the run. Report rows carry `files` for such cases.

| Endpoint | Notes |
|---|---|
| `POST /v1/evaluation-sets` | multipart `file` (the zip) + `name` → the set (`set_id`, `cases`, `expected` counts, `families`) |
| `POST /v1/evaluation-sets/from-runs` | JSON `{"name", "since", "until", "family"}` (all optional): a set from reviewed runs — accepted reviews become expected `ACCEPT` with the reviewed card and corrected fields, rejected reviews expected `REJECT` |
| `GET /v1/evaluation-sets`, `GET/DELETE /v1/evaluation-sets/{id}` | list, read, delete |
| `POST /v1/evaluations` | JSON `{"set_id", "settings": {…}, "today": "2026-11-24"}` → `202` with `evaluation_id`. Runs in the background (one at a time per process). `settings` = what-if overrides on top of the live ones (same shape as PATCH; live traffic is not affected). `today` fixes the date for expiry rules |
| `GET /v1/evaluations` | list (`?set_id=`) |
| `GET /v1/evaluations/{id}` | `status` (`queued`, `running`, `done`, `failed`), `progress`, `summary`, and when done the `report`; `?rows=false` leaves out the per-photo rows |
| `DELETE /v1/evaluations/{id}` | `409` while it is still running |

Report: `cases`, `status_agreement`, `automation_rate`, `accept_precision` (share of ACCEPTs with the
right card and fields), `wrong_accepts`, `field_accuracy`, `latency_ms`, `family_confusion`,
`identification_errors`, `gate` (`passed` when ACCEPT precision ≥ `evaluation.min_accept_precision`
and status agreement ≥ `evaluation.min_status_agreement`), `registry_version`, `embedder`, `rows`.

The same evaluation from the command line (CI): `python tools/evaluate.py --manifest <set>/manifest.json`
(exit code 1 when the gate fails).

---

## 7. Health and metrics
* `GET /health/live` — the process is up.
* `GET /health/ready` — `200` when the agent is loaded and Qdrant answers: registry version, family and
  reference counts, embedder, OCR, VLM, whether runs are recorded and settings overridden. `503` otherwise.
* `GET /metrics` — Prometheus: `cardagent_requests_total{status}`, `cardagent_reasons_total{reason}`,
  `cardagent_request_seconds`, `cardagent_stage_seconds{stage}`, `cardagent_vlm_fallback_total`,
  `cardagent_registry_reloads_total{result}`, `cardagent_ai_calls_total{status}`,
  `cardagent_ai_changed_total{what}`, and more.

## 8. Storage (all in Qdrant)
| Collection | Content |
|---|---|
| `<prefix>_refs` | one point per reference image: vector + family, variant, side, country, sha256, source, ORB keypoints |
| `<prefix>_families` | card definitions, the store revision/embedder meta point, the settings overrides, the AI config, the API keys (hashed) |
| `<prefix>_runs` | runs (payload only; photos in `runs.store_dir`) |
| `<prefix>_evaluations` | evaluation sets and evaluations (files and reports in `evaluation.store_dir`) |

`prefix` = `qdrant.collection_prefix` (default `cardagent`). Uploaded reference images are also kept
in `qdrant.reference_store_dir`, so they can be re-embedded after an embedder change.

---

## 9. AI classification and API keys
Design, modes and setup: [AI_CLASSIFICATION.md](AI_CLASSIFICATION.md). Both are stored in Qdrant and reach
every replica within `qdrant.refresh_seconds` (5 s), without a restart.

### AI classification (admin)
| Endpoint | Notes |
|---|---|
| `GET /v1/ai/config` | `config` (the key is never returned: `api_key_set`, `api_key_hint` = last 4 characters), `active` (this replica has a working classifier), `fields_active` (OCR + AI is working), `message_active` (AI result messages are working), `circuit_open`, `updated_at`, `allow_public_endpoints`, `recommended` (both request blocks), `recommended_instructions`, `fixed_prompt` (the parts the server always adds), `languages` |
| `PATCH /v1/ai/config` | change some keys. Leaving `api_key` out keeps it; `"api_key": ""` clears it; `null` on another key restores its default. `enabled`, `fields_enabled` and `message_enabled` need `endpoint` and `model`. The endpoint must be private (`422` otherwise) unless `ai.allow_public_endpoints: true` in settings.yaml |
| `DELETE /v1/ai/config` | defaults: every AI feature off, connection and key removed |
| `POST /v1/ai/config/recommended` | `{"section": "ocr_ai_request" \| "message_request"}`: that section back to the recommended values |
| `POST /v1/ai/try/fields` | `{family, ocr_text, fields?, settings?}` → the request sent, the raw answer, per field what would be used and why not |
| `POST /v1/ai/try/card-type` | `{ocr_text, settings?}` → the card type the model named, whether it would be used |
| `POST /v1/ai/try/message` | `{reasons, status?, languages?, settings?}` (`status`: `REJECT` default, `REVIEW`, `ACCEPT`) → the messages (AI and built from the reasons), worded for the status |
| `POST /v1/ai/test` | a tiny text-only request (no card photo) to check endpoint, key and model → `{ok, detail, latency_ms, url, model}`. The body may hold unsaved changes to test before saving |

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | master switch |
| `provider` | `openai` | `openai` = any OpenAI-compatible server (vLLM, LM Studio, LocalAI, llama.cpp, Ollama `/v1`); `ollama` = Ollama's native API |
| `endpoint` | — | base URL: `http://vlm:11434/v1`, `http://llm.internal:8000/v1`, or for `ollama` `http://vlm:11434` |
| `model` | — | e.g. `qwen2.5vl:7b`; must accept images |
| `api_key` | — | sent as `Authorization: Bearer <key>`; write-only |
| `mode` | `tie_break` | `tie_break`: asked only when the evidence cannot separate the top candidates; `signal`: asked on every request, weighted extra signal |
| `weight` | `0.2` | signal mode: AI share of the family / variant score (0–0.5) |
| `min_confidence` | `0.7` | AI answers below this are ignored |
| `min_evidence` | `0.3` | tie-break: the AI may only pick a candidate that already scores at least this |
| `max_candidates` | `5` | candidates shown to the AI |
| `review_ai_decisions` | `true` | a decision the AI changed gets `AI_ASSISTED` → REVIEW |
| `send_ocr_text` | `true` | include the OCR text in the prompt |
| `timeout_s` | `20` | per call; failures open a circuit breaker (`ai.circuit_breaker_*` in settings.yaml) |
| `fields_enabled` | `false` | OCR + AI: fields the field box could not read, read by the model from the full-card OCR text |
| `fields_card_type` | `true` | OCR + AI: classification failed → the model names the card type from the OCR text (`AI_CARD_TYPE` → REVIEW) |
| `fields_min_confidence` | `0.7` | OCR + AI answers below this are not used |
| `fields_require_in_text` | `true` | an AI field value must appear in the OCR text |
| `fields_review` | `false` | a field read by the AI adds `AI_FIELDS` → REVIEW |
| `message_enabled` | `false` | the model writes the `message` of every result with a reason (REJECT, REVIEW, …), from its reasons and status (otherwise built from the reasons) |
| `ocr_ai_request` | recommended | OCR + AI request settings: `model`, `temperature`, `top_p`, `top_k`, `seed`, `max_tokens_fields`, `max_tokens_card_type`, `json_mode`, `timeout_s`, `instructions_fields`, `instructions_card_type` |
| `message_request` | recommended | message request settings: the same, `max_tokens`, `instructions`, and `languages`, `tone`, `max_chars`, `next_step` |

```bash
curl -X PATCH -H "$H" -H "Content-Type: application/json" http://127.0.0.1:8080/v1/ai/config \
     -d '{"enabled": true, "endpoint": "http://vlm:11434/v1", "model": "qwen2.5vl:7b", "api_key": "<secret>"}'
curl -X POST -H "$H" http://127.0.0.1:8080/v1/ai/test
```

Response block `ai` (schema 2.2; `null` while AI classification is off):
```json
"ai": {"mode": "tie_break", "model": "qwen2.5vl:7b", "called": true, "calls": 1, "status": "ok",
       "family": "ae.fazaa", "variant": "gold", "confidence": 0.92, "changed": ["family"], "ms": 1840, "error": null}
```
`status`: `ok`, `no_match` (null or an id that was not offered), `low_confidence`, `error`, `circuit_open`.
Only `ok` answers are used. `changed` lists the decisions that differ from the evidence-only result.
Candidates the AI saw carry `signals.ai`.

Response block `ai_fields` (`null` while OCR + AI is off):
```json
"ai_fields": {"model": "qwen2.5:7b", "called": true, "status": "ok", "asked": ["holder_name"], "filled": ["holder_name"],
              "replaced": [], "confirmed": [], "rejected": {}, "ms": 910, "error": null,
              "card_type": {"called": true, "status": "ok", "family": "ae.fazaa", "confidence": 0.9, "ms": 640, "error": null}}
```
`card_type` is set only when classification failed. Results with reasons carry `message` and `message_source`.
Details: [AI_CLASSIFICATION.md](AI_CLASSIFICATION.md#ocr--ai-optional-switchable).

### API keys (admin)
| Endpoint | Notes |
|---|---|
| `GET /v1/access` | `require_api_key`, `keys` (`id`, `name`, `prefix`, `created_at`; never the key or its hash), `header`, `applies_to` |
| `PATCH /v1/access` | `{"require_api_key": true}` — needs at least one key (`422` otherwise) |
| `POST /v1/access/keys` | `{"name": "pos-terminals"}` → `201` with `key` (shown **once**), `id`, `prefix` |
| `DELETE /v1/access/keys/{key_id}` | revoke; `409` for the last key while keys are required; `404` unknown id |

Keys apply to `POST /v1/cards/validate` and `/v1/cards/validate/stream`. Rollout: create keys, give them to
each client, then switch `require_api_key` on. Keys are 256-bit random (`cak_…`) and stored as SHA-256
hashes. Over plain HTTP a key can be read on the network: use TLS in production.

## 10. Custom rules (admin)

Checked after the pipeline, before the result is stored and returned; they may only make the decision
stricter. Rules are shared (`scope: "all"`) or belong to one programme; for a recognised programme the
shared rules that are on for it run, then its own. Details and examples: [CUSTOM_RULES.md](CUSTOM_RULES.md).

| | |
|---|---|
| `GET /v1/rules/custom` | config (`enabled`, `parameters`, `rules`, `programmes`), a summary per programme, parameter usage, options |
| `PUT /v1/rules/custom` · `PATCH /v1/rules/custom` | replace everything / change some of it |
| `DELETE /v1/rules/custom` | back to the defaults |
| `POST /v1/rules/custom/parameters` | add a request parameter |
| `PUT /v1/rules/custom/parameters/{name}` · `DELETE …` | change (rename follows in the rules) / remove (its rules are switched off) |
| `POST /v1/rules/custom/rules` | add a rule |
| `PUT /v1/rules/custom/rules/{id}` · `DELETE /v1/rules/custom/rules/{id}` | change / remove a rule |
| `POST /v1/rules/custom/rules/copy` | copy rules between programmes (`add`: copies off; `replace`) |
| `PUT /v1/rules/custom/programmes/{id}` | a programme's own rules on/off, shared rules off for it |
| `POST /v1/rules/custom/test` | check a stored run (`run_id`) or a `result` against the rules, nothing saved |

## 11. Backup and restore of the Qdrant collections (admin)

Back up any collection of the agent's Qdrant (the connection in `qdrant.*`), download the file, and
restore it later, also on another server. Console: **System → Backup & restore**.

| Endpoint | Notes |
|---|---|
| `GET /v1/backups/qdrant` | the connection (`mode` server / in-process / embedded, `url` without the key, `api_key_set`), `connected`, `prefix`, and every collection: `name`, `agent` (one of this agent's, `<prefix>_*`), `points`, `vectors` (`dense`, `named`, `none`), `vector_size`, `payload_indexes` |
| `GET /v1/backups` | stored backups, newest first: `id`, `created_at`, `note`, `origin` (`manual`, `upload`, `safety`), `collections` (`name`, `points`, `vector_size`), `points`, `bytes`, `filename` |
| `POST /v1/backups` | `{"collections": ["cardagent_refs", "cardagent_families"], "note": "before the sync"}` → `201` and the backup. Unknown collection: `404` |
| `POST /v1/backups/upload` | multipart `file` (a downloaded backup) + optional `note` → `201`; the whole file is checked first (`422` if it is not a backup or is cut off; `413` above `backup.max_upload_bytes`). It gets a new id; `source_id` is the id it had |
| `GET /v1/backups/{id}` · `DELETE /v1/backups/{id}` | one backup / remove it |
| `GET /v1/backups/{id}/download` | the file, `qdrant-<id>.jsonl.gz` |
| `POST /v1/backups/{id}/restore` | `{"collections": [...], "targets": {"cardagent_refs": "refs_copy"}, "safety_backup": true, "force": false}`; all optional. Default: every collection of the backup, into the collection of the same name |
| `POST /v1/backups/export` | `{"collections": [...], "note": "..."}` → the backup file itself (`qdrant-export-<time>.jsonl.gz`), streamed while it is built. **Nothing is kept on the server** and it is not listed. A transfer cut off half way gives a file that restore refuses (its last collection is incomplete) |
| `POST /v1/backups/restore-file` | multipart `file` + optional `collections` (comma-separated, default all), `targets` (JSON object), `safety_backup`, `force`: restore straight from a file. The file is held in `backup.temp_dir` (default: the system temp folder) only while it is checked in full and restored, then deleted. `safety_backup` defaults to on when backups are kept on the server. Response adds `file` (`source_id`, `created_at`, `origin`, `collections`) |

**Restore replaces** each target collection: it is deleted, created again with the backed-up vector
configuration and payload indexes, filled with every point, and its point count is checked. With
`safety_backup` (default on) the current content of every target that exists is backed up first; the
response's `safety_backup` is that backup (origin `safety`), so a restore can be undone by restoring it.
Restoring one of the agent's own collections (`<prefix>_*`) bumps the registry revision and reloads the
agent, so cards, settings, AI configuration, custom rules and API keys from the backup are served at once
on every replica (`reloaded`: the registry version). Restoring the reference vectors (`<prefix>_refs`)
with another vector size than the service's embedder answers `409` unless `force: true`.
`targets` restores under another name (e.g. to compare or check a backup without touching live data).
One backup, download or restore runs at a time (`409` while one is running).

**Keep nothing on the server.** With `backup.keep_on_server: false` (settings.yaml, startup) the API never
writes a backup: `POST /v1/backups` and `/upload` answer `409`, and a restore with `safety_backup: true`
over collections that exist answers `422`. Download (`/export`) and `/restore-file` work as usual; to be
able to undo a restore, download the current data first (the console does this when *Download the current
data to my PC first* is on). `GET /v1/backups` reports `keep_on_server`. With a read-only container,
`/tmp` is usually memory (tmpfs): for large files point `backup.temp_dir` at a volume.

What the agent's collections hold: `<prefix>_refs` reference vectors (+ ORB keypoints),
`<prefix>_families` card programmes, settings overrides, AI configuration, custom rules, API keys and the
revision; `<prefix>_runs` the run history and review queue; `<prefix>_evaluations` evaluation sets and
reports. Files outside Qdrant are **not** in a backup: reference images (`qdrant.reference_store_dir`),
run photos (`runs.store_dir`), evaluation files (`evaluation.store_dir`); back those folders up with the
host's file backup.

**File format** (one gzip-compressed JSON-lines file, readable by any tool): a `backup` header line, then
per collection a `collection` line (vector configuration, payload indexes, point count), one `point` line
per point (`id`, vector `v` with dense vectors as base64 float32, payload `p`) and an `end` line with the
count. Downloaded (`/export`) and stored backups have the same format. Backups are kept in
`backup.store_dir` (default `data/backups`; the `backups` volume in docker-compose). They contain personal data (runs, card numbers): keep downloads as protected as the
database.

```bash
H="X-Admin-Token: $CARDAGENT_API__ADMIN_TOKEN"
curl -X POST -H "$H" -H "Content-Type: application/json" -d '{"collections": ["cardagent_refs", "cardagent_families"]}' \
     http://127.0.0.1:8080/v1/backups                                    # -> {"id": "bk_20261224-101500_3fa2c1", ...}
curl -H "$H" -o backup.jsonl.gz http://127.0.0.1:8080/v1/backups/bk_20261224-101500_3fa2c1/download
curl -X POST -H "$H" -F file=@backup.jsonl.gz http://127.0.0.1:8080/v1/backups/upload      # on another server
curl -X POST -H "$H" -H "Content-Type: application/json" -d '{}' http://127.0.0.1:8080/v1/backups/<id>/restore
# straight to / from a file, nothing kept on the server
curl -X POST -H "$H" -H "Content-Type: application/json" -d '{"collections": ["cardagent_refs", "cardagent_families"]}' \
     -o qdrant.jsonl.gz http://127.0.0.1:8080/v1/backups/export
curl -X POST -H "$H" -F file=@qdrant.jsonl.gz -F safety_backup=false http://127.0.0.1:8080/v1/backups/restore-file
```

## 12. Result webhook (admin)

When switched on, every finished validation is also **POSTed to a configured URL** with an API key
header. The real-time response is unchanged and not delayed: the result is queued and delivered by
background threads, with retries. Console: **Admin → Webhook**. Off by default.

Sent: the final response of `POST /v1/cards/validate` and `/validate/stream` (after custom rules and the
message; with `run_id` when the run is stored), when its `status` is in `statuses`. With `store=false`
the result is still sent (without `run_id`, so it cannot be resent). Not sent: a replay from the
idempotency cache, and evaluations.

| Endpoint | Notes |
|---|---|
| `GET /v1/webhook` | `config` (`enabled`, `url`, `auth_header`, `auth_prefix`, `api_key_set`, `api_key_hint` (last 4), `timeout_s`, `retries`, `statuses`), `updated_at`, `queued` (waiting on this process), `allow_insecure_public` |
| `PATCH /v1/webhook` | the fields to change. `api_key`: omitted = kept, `""` = removed; never returned. `enabled: true` needs `url`. `422` for an invalid value |
| `DELETE /v1/webhook` | back to the defaults (off, no URL, no key) |
| `POST /v1/webhook/test` | `{"settings": {...}}` (optional, unsaved values, e.g. from the console before Save) → one POST of a `webhook.test` event now: `ok`, `http_status`, `ms`, `response` (first 500 characters), `error`, the `request` (key masked) and the `payload`. Nothing is saved |
| `GET /v1/webhook/deliveries` | recent deliveries, newest first (`limit` ≤ 500, `state` = `queued`, `retrying`, `delivered`, `failed`): `id`, `created_at`, `source`, `request_id`, `run_id`, `status`, `url`, `state`, `attempts`, `http_status`, `ms`, `error`, `response`, `bytes`, `resend_of`. No result data is kept here |
| `POST /v1/webhook/deliveries/{id}/resend` | send the stored run's result again as a new delivery (`resend_of`); `409` when the run was not stored or the webhook is off → `202 {"delivery_id"}` |

| Setting (`PATCH /v1/webhook`) | Default | Meaning |
|---|---|---|
| `enabled` | `false` | send results |
| `url` | — | `http://` or `https://`; no user name or password in it. Outside the private network it must be `https://` (results hold personal data), unless `webhook.allow_insecure_public: true` in settings.yaml |
| `auth_header` | `X-API-Key` | the header that carries the key; `Authorization` with `auth_prefix: "Bearer "` gives `Authorization: Bearer <key>` |
| `api_key` | — | write-only |
| `timeout_s` | `10` | per attempt (1–60) |
| `retries` | `3` | extra attempts (0–5) after a network error, timeout, `429` or `5xx`, after 1, 4, 10, 30, 60 s |
| `statuses` | all | which results are sent: `ACCEPT`, `REVIEW`, `REJECT` |

**The request.** `POST <url>`, `Content-Type: application/json`, `<auth_header>: <auth_prefix><api_key>`,
`User-Agent: card-agent-webhook/1`, `X-CardAgent-Event: validation.completed`, `X-CardAgent-Delivery:
dlv_…` (the same on every attempt: use it to ignore duplicates), `X-CardAgent-Attempt: 1…`. Body:
```json
{"event": "validation.completed", "delivery_id": "dlv_20261225111539_6f6dd16f", "created_at": "2026-12-25T11:15:39.120+00:00",
 "source": "api", "request_id": "t1", "run_id": "826ab899…", "status": "ACCEPT",
 "result": {"schema_version": "2.2", "status": "ACCEPT", "card": {"…": "…"}, "fields": {"…": "…"}, "…": "…"}}
```
`result` is exactly the response the caller got. `source`: `api`, `stream` or `resend` (then also
`resend_of`). Answer with any `2xx` (the body is not read). `4xx` (except `429`) is not retried; a
redirect is not followed (so the key is never sent to another address) and counts as failed.

**Delivery.** Each API process has a queue (`webhook.queue_size`, default 1000) and `webhook.workers`
(4) delivery threads; a full queue drops the delivery (logged as failed, `queue full`). Deliveries still
queued when the process stops are lost; failed ones can be sent again with *resend* (from the stored
run). The delivery log is the collection `<prefix>_webhook_deliveries` (the last `webhook.log_size`,
default 1000), shared by all workers and replicas. Config changes reach every replica within
`qdrant.refresh_seconds`. Metrics: `cardagent_webhook_deliveries_total{state}`,
`cardagent_webhook_attempts_total{outcome}`, `cardagent_webhook_seconds`.

```bash
curl -X PATCH -H "$H" -H "Content-Type: application/json" \
     -d '{"enabled": true, "url": "https://backend.example.com/card-results", "api_key": "<key>"}' http://127.0.0.1:8080/v1/webhook
curl -X POST -H "$H" -H "Content-Type: application/json" -d '{}' http://127.0.0.1:8080/v1/webhook/test
curl -H "$H" "http://127.0.0.1:8080/v1/webhook/deliveries?state=failed"
```

## 13. Live requests (admin)

Validations **in progress** and just finished, from every API worker and replica, so a running request
can be followed after leaving the Validate page or signing in afresh. Console: **Operations → Live
requests**; a request opens in the same view as *Validate a card*. The validation itself is unchanged:
each request gets its own step trace (the same steps, evidence and straightened photos as the stream),
fed from the pipeline thread, so it keeps going when a stream's caller disconnects; one writer thread per
process stores it in the collection `<prefix>_live` at most every `live.interval_s` (0.5 s) and the
final state at once.

| Endpoint | Notes |
|---|---|
| `GET /v1/live` | newest first (`limit` ≤ 200): `id`, `request_id`, `source` (`api` = `POST /v1/cards/validate`, `stream`), `client` (API key name), `started_at`, `state` (`running`, `done`, `failed`, `interrupted`), `current` (the step running), `current_summary`, `done_steps` (of 11), `photos`, `labels`, `status`, `run_id`, `family`, `elapsed_ms`, `error`, `worker`; plus `running` (count) and `enabled` |
| `GET /v1/live/{id}` | the same plus `snapshot`: `{steps, normalisedUrl, photos, result}` exactly as the stream's `snapshot` / `result` events (`result` once done). `404` once it is no longer kept |

`interrupted`: still running but not updated for `live.stale_s` (120 s) — the API process stopped. Finished
requests are listed for `live.keep_s` (600 s), at most `live.max_items` (200). `live.enabled: false` turns
it off; `live.track_api: false` follows only the stream (the console's validations). A replay from the
idempotency cache is not listed. Admin only (the snapshot holds card data).

`<prefix>_live` is one of the agent's collections, so *Backup & restore* lists it; it only holds the last few
minutes and need not be backed up. If a restore or a manual delete removes it, it is created again and the
requests in progress are written again in full.

