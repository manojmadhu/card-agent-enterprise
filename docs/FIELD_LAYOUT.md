# Field layout: reading fields from OCR lines, with boxes per reference image

## Why
Before this change a field was read by cropping its `roi` (a box on the reference image) and running
OCR on the crop. A box that is a little off cuts the text in half, and a print run that places the
name or the expiry date elsewhere gives `FIELD_UNREADABLE` even when the card is clearly readable.

Now the whole card is read once (it already was, for identification), every OCR **line keeps its
position**, and each field takes the line(s) that sit in its box. Each reference image can also have
**its own boxes**, marked by hand or detected automatically, so a new print run needs new boxes on
its reference images, not a new card definition. Everything runs locally; no AI service is involved.

## How a field is read
The photo is aligned to the best matching reference image (ORB + RANSAC). The OCR lines of the photo
are mapped into that reference image's frame with the same homography, so a line's box and the field
box are in the same coordinates (fractions of the 1012 × 638 card).

For each field, the box is the reference image's own box if it has one (`layout: "reference"`),
otherwise the card's `roi` (`layout: "card"`). Then, first valid result wins:

| Step | `source` | What it does |
|---|---|---|
| 1 | `ocr_layout` | Lines whose centre lies in the box (with a 2 % / 3 % margin), or that are at least half inside it. Each line alone and all of them joined in reading order are tried (a name on two lines is read whole); the one that matches the field's pattern and overlaps the box best wins. |
| 2 | `ocr_roi` | OCR of the crop of the box (the old method): helps when the full-card OCR missed a small line. |
| 3 | `ocr_label` | The text after the field's `anchor` (e.g. `EXP`) on the same line, to its right, or just below it. |
| 4 | `ocr_fulltext` | The field's pattern anywhere on the card (unchanged). |
| 5 | `vlm` | The local vision model, if enabled (unchanged). |

The result says where the value was found:
```json
"holder_name": {"value": "MARIAM YOUSEF", "confidence": 0.97, "source": "ocr_layout",
                "valid_format": true, "side": "front", "box": [0.055, 0.574, 0.471, 0.641], "layout": "reference"}
```
`box` is `null` for `ocr_fulltext`, `vlm` and `none`.

## Boxes per reference image
Stored in the reference image's Qdrant point (payload `layout`), so they are live on every replica
within `qdrant.refresh_seconds`:
```json
{"fields": {"holder_name": [0.05, 0.78, 0.62, 0.90]}, "source": "manual", "updated_at": "…", "updated_by": "api"}
```
Only fields printed on the reference's side may be given; fields without a box use the card's `roi`.
Boxes also mask the personal data out of the reference's keypoints (they are re-extracted on save).

| Endpoint (admin token) | |
|---|---|
| `GET /v1/cards/{id}/references/{ref_id}/layout` | stored boxes, and the box each field will use (`effective`) |
| `PUT …/layout` | `{"fields": {...}, "source": "manual"}`; `{"fields": {}}` removes |
| `DELETE …/layout` | back to the card's `roi` |
| `POST …/layout/detect` | suggest boxes; `?save=true` stores those found (`source: detected`) |

### Automatic detection
The reference image is OCR-ed. Lines that are only design text (programme name, issuer, keywords,
variant names, field labels) are ignored. Fields with a strict format (digits, dates, Emirates ID,
fixed alphanumerics) are placed first, then free-text ones such as the name; each line is used once.
When several lines fit, the one nearest the card's `roi` wins. If only a label is found (e.g. `EXP`),
the text beside or below it is used. The box is padded by 1 % × 1.5 %.

Reference images hold real-looking sample data, so detection usually finds every field. Always look
at the suggestion before saving (the console draws it on the image); correct any box by hand.

### In the console
*Cards → a card → References → Field layout*: choose a reference image, **Detect**, adjust or draw boxes
by dragging, **Save**, or **Use card layout** to remove them. The validation result shows the box each
value was read from.

## Operating notes
* Onboard a new print run: upload its reference images, run *Detect* on each, check, save; then a
  what-if evaluation.
* Many `FIELD_UNREADABLE:<field>` for one variant: look at `box` and `source` in a few results; detect
  or mark the boxes on that variant's reference images.
* Boxes are not in Git. A reference image changed in `registry/refs/` and re-synced becomes a new
  point without boxes: detect them again. Unchanged files keep theirs.
* Removing a field from the card definition leaves its stored boxes unused (`unknown_fields` in the GET).

## Change note (branch `feature/field-layout`, from `feature/paddleocr`)
Also merged with AI classification on `feature/ai-field-layout` (`feature/ai-classification` + `feature/field-layout`;
schema 2.2, both features available together).
* **OCR** (`ocr/engines.py`): `read_full` also returns `lines` (`text`, `conf`, `box`) for PaddleOCR and Tesseract.
* **Extraction** (`pipeline/extract.py`): line-in-box reading first (`ocr_layout`), then crop OCR,
  label, full text, VLM. Lines are mapped with the alignment homography.
* **New** `pipeline/layout.py`: box validation, effective layout, automatic detection.
* **Store** (`store/qdrant_store.py`, `store/base.py`): `layout` payload on reference points,
  `ref_layouts()`, `set_ref_layout()`, `reference_card()`; the snapshot carries the layouts; keypoint masks use them.
* **API** (`api/routes/cards.py`): 4 layout endpoints; `GET …/references` shows `layout` per reference.
* **Result** (`schemas.py`, `agent.py`): `fields.*.box`, `fields.*.layout`, sources `ocr_layout`
  and `ocr_label`. Additive; `schema_version` stays `2.1`. `ocr_roi` is still used, now as step 2.
* **Tests**: `tests/test_field_layout.py`, including a print run whose name and expiry are elsewhere:
  `FIELD_UNREADABLE:holder_name` with the card's boxes, ACCEPT after detecting the boxes.
  Full suite: 95 passed, 1 skipped.
