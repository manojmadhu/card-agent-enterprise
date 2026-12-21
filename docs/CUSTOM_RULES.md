# Custom rules

Checks applied to the **finished** pipeline result, before it is stored and returned. The pipeline (quality,
OCR, recognition, field reading, card rules, decision) is not changed and not re-run: custom rules only read
its result and add to it.

```
POST /v1/cards/validate   (+ the request parameters you define, e.g. expected_card_type)
  ├─ pipeline              unchanged → status, reasons, card, fields …
  ├─ custom rules          shared rules on for the recognised programme, then that programme's own rules
  ├─ run history, review queue, audit log   (see the final decision)
  └─ response              final decision + custom_rules (with the pipeline's own decision)
```

## Request parameters

The values a caller may send with the photos, as form fields or query parameters. One list, shared by every
programme; add, change or remove them in the console (**Custom rules → Request parameters**) or the API.

| Setting | |
|---|---|
| `name` | what the caller sends: letters, digits, `_ . -`, starting with a letter (max 40). Not `image`, `front`, `back`, `images`, `request_id`, `store`, `mode` |
| `label`, `description`, `example` | shown in the console and on the Validate page |
| `type` | `text`, `number`, `date` (`YYYY-MM-DD`), `list` (comma separated) or `json` (an object of field → value) |
| `required` | a request without it is refused (`422`). Applies to **every** programme, so leave it off unless every caller sends it |

Defaults: `expected_card_type` (text), `expected_variant` (text), `expected_fields` (json).
Renaming a parameter renames it in the rules that use it. Deleting one switches those rules off (they are
kept; point them at another parameter to use them again). A request without the parameters is decided
exactly as before.

## Rules

Every rule belongs to **all programmes** (`scope: "all"`, shared) or to **one programme** (`scope: "ae.fazaa"`).
A rule checks one value of the card against a request parameter or a fixed value:

| Setting | |
|---|---|
| `target` | `programme`, `variant`, `country`, `issuer`, `field` (+ `field`: a field name), `fields` (every field in a JSON parameter), `family_confidence`, `variant_confidence` |
| `operator` | `equals`, `one_of`, `starts_with`, `contains`, `matches` (regular expression, full match; fixed value only), `on_or_after`, `on_or_before` (date fields), `at_least`, `at_most` (numbers, confidence), `is_read` (the field was read) |
| `compare` | `parameter` (+ `parameter`) or `value` (+ `value`). Dates may be `today`, `today+30`, `today-7` or `YYYY-MM-DD` |
| `if_missing` | the parameter was not sent: `skip` (default) or `fail` |
| `if_unavailable` | no card recognised, or the field was not read: `fail` (default) or `skip` |
| `outcome` | `REJECT` (default) or `REVIEW` |
| `reason`, `message` | the code put in `reasons` (default from the target: `INVALID_CARD_TYPE`, `INVALID_VARIANT`, `INVALID_<FIELD>`, `INVALID_DATE`, `FIELD_MISSING`, `LOW_CONFIDENCE`, …) and the text shown |
| `id`, `name`, `enabled` | |

Operators allowed per target: programme, variant, country `equals`, `one_of`; issuer also `contains`;
field every operator (`at_least`/`at_most` compare numbers, `on_or_after`/`on_or_before` dates); fields
`equals`; confidence `at_least`, `at_most`. Comparisons ignore case, spaces and dashes (`2210 4577-83` = `2210457783`). A
programme may be named by id (`ae.fazaa`), name (`Fazaa`) or short id (`fazaa`); `equals` on programme or
variant accepts a comma-separated list (either one).

Default rules (shared): `card_type_match` (programme equals `expected_card_type`), `variant_match`
(variant equals `expected_variant`), `fields_match` (fields equal `expected_fields`). They do nothing unless
the caller sends the parameter.

## Programmes

Per programme (`programmes: {"ae.fazaa": {"enabled": true, "shared_off": ["fields_match"]}}`):

* `enabled`: the programme's own rules on or off (shared rules still run).
* `shared_off`: shared rules switched off for this programme only.

**Which rules run:** the shared rules that are on for the recognised programme, then that programme's own
rules. No card recognised → shared rules only. A rule that does not apply (parameter not sent with
`if_missing: skip`, field not read with `if_unavailable: skip`) is not listed.

Copy rules from one programme (or the shared rules) to another: `POST /v1/rules/custom/rules/copy`. In mode
`add` the copies are added switched off, to review first; in mode `replace` they replace the target's own
rules, switched on as they were. Copies get new ids (`member-name-esaad`) and are independent.

## The decision

* The **final** status is the strictest of the pipeline's status and the outcomes of failed rules
  (REJECT > REVIEW > ACCEPT). Rules never loosen a decision: a pipeline REJECT stays REJECT.
* Failed rules' reasons come first in `reasons`, followed by the pipeline's reasons.
* `custom_rules.pipeline` holds the pipeline's own `status` and `reasons`, unchanged.
* The run history, review queue and audit log store the final decision (a rule outcome REVIEW sends the run
  to the review queue).
* The duplicate-request cache (`request_id`) includes the parameters: the same photos with another
  expected card type are checked again.
* Evaluations and what-if runs measure the pipeline only; custom rules are not applied there.

```json
"status": "REJECT",
"reasons": ["INVALID_HOLDER_NAME"],
"card": {"family": "ae.fazaa", ...},
"custom_rules": {
  "status": "fail",
  "changed": true,
  "programme": "ae.fazaa",
  "programme_rules": true,
  "pipeline": {"status": "ACCEPT", "reasons": []},
  "expected": {"expected_card_type": "ae.fazaa", "member_name": "MARIAM YOUSEF"},
  "results": [
    {"rule": "card_type_match", "name": "Expected card type", "scope": "all", "target": "programme",
     "operator": "equals", "passed": true, "expected": "ae.fazaa", "actual": "ae.fazaa", "detail": "Fazaa"},
    {"rule": "member-name", "name": "Member name matches", "scope": "ae.fazaa", "target": "field",
     "operator": "equals", "passed": false, "expected": "MARIAM YOUSEF", "actual": "MARIAM YOUSIF",
     "outcome": "REJECT", "reason": "INVALID_HOLDER_NAME", "message": "The name on the card is not the member's name"}
  ],
  "version": "2026-12-21T11:40:02+00:00"
}
```
`programme` is the recognised programme whose rules ran with the shared ones (`null`: no card, shared only);
`programme_rules` is false when that programme's own rules are switched off. `custom_rules` is `null` when
no rule applied and no parameters were sent. Additive; schema 2.2.

## Configure

Console: **Quality → Custom rules** (programmes on the left, their rules, shared rules with a switch per
programme, Copy rules, *Test on a run*) and **Request parameters**. API (admin token):

| | |
|---|---|
| `GET /v1/rules/custom` | `config`, `updated_at`, `programmes` (per programme: on/off, own and shared rule counts, field names), `parameter_usage`, `options` (targets, operators per target, parameter types, reserved names) |
| `PUT /v1/rules/custom` | replace `{enabled, parameters, rules, programmes}` |
| `PATCH /v1/rules/custom` | change some of `enabled`, `parameters`, `rules`, `programmes` |
| `DELETE /v1/rules/custom` | defaults: on, the three parameters, the three shared rules |
| `POST /v1/rules/custom/parameters` | add a parameter (`409` if the name exists) |
| `PUT /v1/rules/custom/parameters/{name}` | change one; a new `name` renames it in the rules |
| `DELETE /v1/rules/custom/parameters/{name}` | remove one; answers `rules_switched_off` |
| `POST /v1/rules/custom/rules` | add a rule (`409` if the id exists, `422` for an unknown programme) |
| `PUT /v1/rules/custom/rules/{id}` / `DELETE …` | replace (also moves it: change `scope`) / remove |
| `POST /v1/rules/custom/rules/copy` | `{from, to, rules?, mode: add\|replace}`; answers `copied`, `unknown_fields` (copied field rules whose field the target programme does not have) |
| `PUT /v1/rules/custom/programmes/{id}` | `{enabled, shared_off}` |
| `POST /v1/rules/custom/test` | `{run_id \| result, expected?, config?}`: check a stored run (its pipeline result) against the stored or unsaved rules; nothing is saved |

```bash
H="X-Admin-Token: $ADMIN"; J="Content-Type: application/json"; U=http://127.0.0.1:8080/v1/rules/custom
curl -X POST -H "$H" -H "$J" $U/parameters -d '{"name": "member_name", "label": "Member name", "type": "text"}'
curl -X POST -H "$H" -H "$J" $U/rules -d '{"id": "member-name", "name": "Member name matches",
     "scope": "ae.fazaa", "target": "field", "field": "holder_name", "operator": "equals",
     "compare": "parameter", "parameter": "member_name", "if_missing": "skip"}'
curl -X PUT -H "$H" -H "$J" $U/programmes/ae.esaad -d '{"enabled": true, "shared_off": ["fields_match"]}'
curl -X POST -F front=@front.jpg -F back=@back.jpg -F expected_card_type=ae.fazaa \
     -F member_name="MARIAM YOUSEF" http://127.0.0.1:8080/v1/cards/validate
```

Stored in Qdrant (one point, `kind=custom_rules`, in the families collection); every worker applies a change
within `qdrant.refresh_seconds`. Changes are written to the audit log. The first format (`params` +
typed rules such as `field_regex`, `families`) is still accepted and converted when read: a rule for several
programmes becomes one rule per programme.

## Code
`src/cardagent/custom_rules/` (config, engine), `store/custom_rules.py`, `api/routes/custom_rules.py`;
the hook is in `api/routes/validate.py` (`apply_rules`, after `agent.process`, before `_record`).
Tests: `tests/test_custom_rules.py`.
