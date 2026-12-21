# Custom rules

Checks applied to the **finished** pipeline result, before it is stored and returned. The pipeline (quality,
OCR, recognition, field reading, card rules, decision) is not changed and not re-run: custom rules only read
its result and add to it.

```
POST /v1/cards/validate   (+ optional expected_card_type, expected_variant, expected_fields)
  ├─ pipeline              unchanged → status, reasons, card, fields …
  ├─ custom rules          NEW: check the result; the decision may only get stricter
  ├─ run history, review queue, audit log   (see the final decision)
  └─ response              final decision + custom_rules (with the pipeline's own decision)
```

## Two kinds of rule

**Expectations sent by the caller** (checked only when the parameter is sent; a request without them is
decided exactly as before):

| Rule | Parameter (default name) | Fails with |
|---|---|---|
| `card_type_match` | `expected_card_type`: programme id (`ae.fazaa`), name (`Fazaa`) or short id (`fazaa`); several allowed, comma separated | `INVALID_CARD_TYPE` |
| `variant_match` | `expected_variant`: variant id (`gold`) or name (`Fazaa Gold`) | `INVALID_VARIANT` |
| `fields_match` | `expected_fields`: JSON object, e.g. `{"card_number": "2210457783"}` | `INVALID_FIELD_VALUE` |

Comparisons ignore case, spaces and dashes (`2210 4577-83` = `2210457783`). When an expected card type or
variant is sent but the card **could not be recognised**, the check fails (`INVALID_CARD_TYPE`,
`INVALID_VARIANT`).

Send them as form fields (next to the photos) or as query parameters. **The names can be changed**
(`PATCH /v1/rules/custom {"params": {"card_type": "card_type"}}`, or the console); a renamed parameter is
read only under its new name. Names already used by the endpoint (`image`, `front`, `back`, `images`,
`request_id`, `store`, `mode`) are refused.

**Admin rules** (checked on every request, optionally only for some programmes; not listed when they do not
apply, e.g. no card recognised or another programme):

| Type | Settings | Example |
|---|---|---|
| `field_required` | `field` | the holder name must have been read |
| `field_equals` | `field`, `value` | |
| `field_in` | `field`, `values` | variant must be gold or silver |
| `field_regex` | `field`, `pattern` (full match) | gold card numbers start with 22: `22\d{8}` |
| `min_confidence` | `target` (`family`/`variant`), `min` (0–1) | variant confidence at least 0.8 |
| `expiry_min_days` | `field`, `days` | valid for at least 30 more days |

Every rule has `id`, `name`, `enabled`, `families` (empty = all), `outcome` (`REJECT` default, or `REVIEW`),
`reason` (code in `reasons`; a default per type) and `message`. Rules are settings, never code.

## The decision

* The **final** status is the strictest of the pipeline's status and the outcomes of failed rules
  (REJECT > REVIEW > ACCEPT). Rules never loosen a decision: a pipeline REJECT stays REJECT.
* Failed rules' reasons come first in `reasons`, followed by the pipeline's reasons.
* `custom_rules.pipeline` holds the pipeline's own `status` and `reasons`, unchanged.
* The run history, review queue and audit log store the final decision (a rule outcome REVIEW sends the run
  to the review queue).
* The duplicate-request cache (`request_id`) includes the expectations: the same photos with another
  expected card type are checked again.
* Evaluations and what-if runs measure the pipeline only; custom rules are not applied there.

```json
"status": "REJECT",
"reasons": ["INVALID_CARD_TYPE"],
"card": {"family": "ae.esaad", ...},
"custom_rules": {
  "status": "fail",
  "changed": true,
  "pipeline": {"status": "ACCEPT", "reasons": []},
  "expected": {"card_type": "ae.fazaa", "variant": "gold"},
  "results": [
    {"rule": "card_type_match", "name": "Expected card type", "type": "card_type_match", "passed": false,
     "expected": "ae.fazaa", "actual": "ae.esaad", "detail": "Esaad",
     "outcome": "REJECT", "reason": "INVALID_CARD_TYPE", "message": "The card is not the expected card type"},
    {"rule": "variant_match", "name": "Expected variant", "type": "variant_match", "passed": true,
     "expected": "gold", "actual": "gold", "detail": "Esaad Gold"}
  ],
  "version": "2026-12-21T11:40:02+00:00"
}
```
`custom_rules` is `null` when no rule applied and no expectations were sent. Additive; schema 2.2.

## Configure

Console: **Quality → Custom rules** (switch, parameter names, rules, *Test on a run*). API (admin token):

| | |
|---|---|
| `GET /v1/rules/custom` | config, last change, rule types (with required settings and default reasons) |
| `PUT /v1/rules/custom` | replace `{enabled, params, rules}` |
| `PATCH /v1/rules/custom` | change `enabled`, `params` (one name at a time) or `rules` |
| `DELETE /v1/rules/custom` | defaults: on, default names, the three expectation rules |
| `POST /v1/rules/custom/rules` | add a rule (`409` if the id exists) |
| `PUT /v1/rules/custom/rules/{id}` / `DELETE …` | replace / remove one rule |
| `POST /v1/rules/custom/test` | `{run_id | result, expected?, config?}`: check a stored run (its pipeline result) against the stored or unsaved rules; nothing is saved |

```bash
H="X-Admin-Token: $ADMIN"
curl -X PATCH -H "$H" -H "Content-Type: application/json" http://127.0.0.1:8080/v1/rules/custom \
     -d '{"params": {"card_type": "card_type", "variant": "variant"}}'
curl -X POST -H "$H" -H "Content-Type: application/json" http://127.0.0.1:8080/v1/rules/custom/rules \
     -d '{"id": "gold-numbers", "type": "field_regex", "families": ["ae.fazaa"], "field": "card_number",
          "pattern": "22\\d{8}", "reason": "INVALID_CARD_NUMBER", "message": "Not a gold card number"}'
curl -X POST -F front=@front.jpg -F back=@back.jpg -F card_type=ae.fazaa -F variant=gold \
     http://127.0.0.1:8080/v1/cards/validate
```

Stored in Qdrant (one point, `kind=custom_rules`, in the families collection); every worker applies a change
within `qdrant.refresh_seconds`. Changes are written to the audit log.

## Code
`src/cardagent/custom_rules/` (config, engine), `store/custom_rules.py`, `api/routes/custom_rules.py`;
the hook is in `api/routes/validate.py` (`apply_rules`, after `agent.process`, before `_record`).
Tests: `tests/test_custom_rules.py`.
