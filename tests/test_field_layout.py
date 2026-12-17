"""Field extraction from OCR line positions, and field boxes per reference image (marked or detected)."""
from __future__ import annotations

import copy

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cardagent.pipeline import extract, layout
from cardagent.registry.models import CardFamily

from . import cards
from .conftest import ADMIN, validate

ALPHA = CardFamily.model_validate(cards.FAMILIES["ae.alpha"])
F = {f.name: f for f in ALPHA.fields}


def ln(text, box, conf=0.99):
    return {"text": text, "conf": conf, "box": box}


# Lines as PaddleOCR reports them for cards.render("ae.alpha", "blue", "MARIAM YOUSEF", "1876543210", "05/30")
LINES = [ln("ALPHACLUB", [0.054, 0.077, 0.561, 0.19]), ln("BLUE", [0.053, 0.219, 0.171, 0.287]),
         ln("1876 5432 10", [0.055, 0.417, 0.463, 0.516]), ln("MARIAM YOUSEF", [0.055, 0.574, 0.471, 0.641]),
         ln("EXP 05/30", [0.053, 0.74, 0.266, 0.807])]


class NoCropOcr:
    """Crop OCR that reads nothing (or a fixed value): isolates the layout / label steps."""
    def __init__(self, value=""):
        self.value = value

    def read_line(self, img, script="latin"):
        return self.value, (0.9 if self.value else 0.0)


def read(lines, ocr=None, H=None, own=None, fam=ALPHA):
    img = np.zeros((cards.H, cards.W, 3), np.uint8)
    return extract.extract_fields(fam, img, {"text": " ".join(x["text"] for x in lines), "lines": lines},
                                  ocr or NoCropOcr(), None, H=H, layout=own)


# ------------------------------------------------------------------ extraction (unit)
def test_values_come_from_the_lines_in_each_box():
    got = read(LINES)
    assert {k: (v["value"], v["source"], v["layout"]) for k, v in got.items()} == {
        "holder_name": ("MARIAM YOUSEF", "ocr_layout", "card"),
        "card_number": ("1876543210", "ocr_layout", "card"),
        "expiry_date": ("05/30", "ocr_layout", "card")}
    assert got["card_number"]["box"] == [0.055, 0.417, 0.463, 0.516]


def test_a_name_on_two_lines_is_read_whole():
    lines = [ln("MARIAM", [0.06, 0.556, 0.30, 0.604]), ln("YOUSEF", [0.06, 0.615, 0.30, 0.664])]
    assert read(lines)["holder_name"]["value"] == "MARIAM YOUSEF"


def test_lines_are_mapped_through_the_alignment():
    shifted = [ln(x["text"], [x["box"][0] + 0.1, x["box"][1], x["box"][2] + 0.1, x["box"][3]]) for x in LINES]
    assert read(shifted)["holder_name"]["value"] == "MARIAM YOUSEF"            # still overlaps the wide box
    H = np.float32([[1, 0, -0.1 * cards.W], [0, 1, 0], [0, 0, 1]])           # alignment moves them back
    mapped = extract.map_lines(shifted, H)
    assert abs(mapped[2]["box"][0] - 0.055) < 1e-3
    assert read(shifted, H=H)["card_number"]["box"][0] == 0.055


def test_fallbacks_crop_then_label():
    no_number = [x for x in LINES if "1876" not in x["text"]]
    got = read(no_number, ocr=NoCropOcr("1876 5432 10"))                     # line missed by the full OCR
    assert got["card_number"]["value"] == "1876543210" and got["card_number"]["source"] == "ocr_roi"

    moved = [x for x in LINES if "EXP" not in x["text"]] + [ln("EXP", [0.60, 0.20, 0.66, 0.26]),
                                                            ln("05/30", [0.68, 0.20, 0.80, 0.26])]
    got = read(moved)                                                         # label far from the expiry box
    assert got["expiry_date"]["value"] == "05/30" and got["expiry_date"]["source"] == "ocr_label"
    assert got["expiry_date"]["box"] == [0.68, 0.2, 0.8, 0.26]


def test_a_reference_layout_overrides_the_card_box():
    moved = [x for x in LINES if "MARIAM" not in x["text"]] + [ln("MARIAM YOUSEF", [0.55, 0.80, 0.95, 0.87])]
    assert read(moved)["holder_name"]["source"] == "none"                     # nothing in the card's box
    got = read(moved, own={"holder_name": [0.54, 0.78, 0.96, 0.89]})
    assert got["holder_name"]["value"] == "MARIAM YOUSEF" and got["holder_name"]["layout"] == "reference"
    assert got["card_number"]["layout"] == "card"


def test_validate_layout_rejects_bad_input():
    import pytest
    assert layout.validate_layout(ALPHA, "front", {"card_number": [0.1, 0.2, 0.5, 0.3]}) == {"card_number": [0.1, 0.2, 0.5, 0.3]}
    for bad in [{"nope": [0, 0, 1, 1]}, {"card_number": [0.5, 0.2, 0.1, 0.3]}, {"card_number": [0, 0, 1]},
                {"card_number": [0, 0, 1.2, 0.5]}, []]:
        with pytest.raises(ValueError):
            layout.validate_layout(ALPHA, "front", bad)


# ------------------------------------------------------------------ detection on a real image (PaddleOCR)
W, H = cards.W, cards.H


def render_delta(name="MARIAM YOUSEF", number="1876543210", expiry="05/30") -> np.ndarray:
    """A print run whose layout differs from the card definition: name at the bottom, expiry top-right."""
    img = Image.new("RGB", (W, H), (24, 110, 70))
    d = ImageDraw.Draw(img)
    fg = (255, 255, 255)
    d.rectangle([W - 210, H - 200, W - 60, H - 50], outline=fg, width=10)
    d.ellipse([W - 190, H - 180, W - 80, H - 70], outline=fg, width=6)
    d.text((int(W * .06), int(H * .07)), "DELTACLUB", font=cards._font(cards._BOLD, 76), fill=fg)
    d.text((int(W * .06), int(H * .22)), "GREEN", font=cards._font(cards._BOLD, 38), fill=fg)
    d.text((int(W * .60), int(H * .24)), f"EXP {expiry}", font=cards._font(cards._MONO, 38), fill=fg)
    d.text((int(W * .06), int(H * .42)), " ".join(number[i:i + 4] for i in range(0, 10, 4)),
           font=cards._font(cards._MONO, 56), fill=fg)
    d.text((int(W * .06), int(H * .80)), name, font=cards._font(cards._BOLD, 44), fill=fg)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


DELTA = {"id": "ae.delta", "country": "AE", "issuer": "Delta Test Issuer", "name": "Delta Club",
         "keywords": ["DELTACLUB"], "variants": [{"id": "green", "name": "Delta Green", "body_color_rgb": [24, 110, 70],
                                                   "keywords": ["GREEN"], "number_prefix": "1"}],
         "fields": copy.deepcopy(cards.FIELDS), "rules": copy.deepcopy(cards.RULES)}       # the "old" layout's boxes


def test_detect_on_a_reference_finds_each_field_and_skips_design_text(client):
    from cardagent.api.deps import agent
    fam = CardFamily.model_validate(DELTA)
    got = layout.detect_layout(fam, "front", agent().ocr.read_full(render_delta()))
    assert all(v["found"] for v in got.values()), got
    cy = {k: (v["box"][1] + v["box"][3]) / 2 for k, v in got.items()}
    assert abs(cy["holder_name"] - 0.84) < 0.05 and abs(cy["card_number"] - 0.47) < 0.05 and abs(cy["expiry_date"] - 0.28) < 0.05
    assert got["holder_name"]["text"] == "MARIAM YOUSEF" and got["expiry_date"]["method"] == "pattern"


# ------------------------------------------------------------------ API, end to end
def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def test_other_print_run_fails_with_card_boxes_and_reads_after_detection(loaded):
    client = loaded
    assert client.put("/v1/cards/ae.delta", json=DELTA, headers=ADMIN).status_code in (200, 201)
    files = [("images", (f"g{i}.png", png(render_delta(n)), "image/png"))
             for i, n in enumerate(["SARA AHMED", "OMAR KHALID", "LAYLA HASSAN"])]
    r = client.post("/v1/cards/ae.delta/variants/green/references", files=files, params={"detect_card": "false"}, headers=ADMIN)
    assert r.status_code == 201, r.text
    photo = cards.jpg(cards.photo(render_delta(), 5))

    before = validate(client, photo).json()
    assert before["card"]["family"] == "ae.delta"
    assert before["fields"]["holder_name"]["source"] == "none" and "FIELD_UNREADABLE:holder_name" in before["reasons"]
    assert before["fields"]["card_number"]["source"] == "ocr_layout"

    refs = client.get("/v1/cards/ae.delta/references", headers=ADMIN).json()["variants"][0]["references"]
    assert all(x["layout"] == "card" for x in refs)
    for x in refs:
        d = client.post(f"/v1/cards/ae.delta/references/{x['ref_id']}/layout/detect", params={"save": "true"}, headers=ADMIN).json()
        assert d["found"] == 3 and d["saved"] is True, d["suggested"]
    view = client.get(f"/v1/cards/ae.delta/references/{refs[0]['ref_id']}/layout", headers=ADMIN).json()
    assert view["layout"]["source"] == "detected" and view["effective"]["holder_name"]["from"] == "reference"

    after = validate(client, photo).json()
    name = after["fields"]["holder_name"]
    assert name["value"] == "MARIAM YOUSEF" and name["layout"] == "reference" and name["source"] == "ocr_layout"
    assert after["status"] == "ACCEPT", after["reasons"]

    # mark by hand, then back to the card boxes
    rid = refs[0]["ref_id"]
    r = client.put(f"/v1/cards/ae.delta/references/{rid}/layout", json={"fields": {"holder_name": [0.05, 0.78, 0.6, 0.9]}}, headers=ADMIN)
    assert r.status_code == 200 and r.json()["layout"]["source"] == "manual"
    assert r.json()["effective"]["card_number"]["from"] == "card"
    assert client.put(f"/v1/cards/ae.delta/references/{rid}/layout", json={"fields": {"nope": [0, 0, 1, 1]}}, headers=ADMIN).status_code == 422
    assert client.put(f"/v1/cards/ae.delta/references/{rid}/layout", json={"fields": {"holder_name": [0.9, 0.1, 0.2, 0.3]}}, headers=ADMIN).status_code == 422
    assert client.get(f"/v1/cards/ae.delta/references/{rid}/layout").status_code == 401
    assert client.get("/v1/cards/ae.delta/references/nope/layout", headers=ADMIN).status_code == 404
    # detect again with save: found fields are replaced, a hand-marked field that is not found stays
    rid2 = refs[1]["ref_id"]
    client.put(f"/v1/cards/ae.delta/references/{rid2}/layout", json={"fields": {"holder_name": [0.05, 0.78, 0.6, 0.9]}}, headers=ADMIN)
    d = client.post(f"/v1/cards/ae.delta/references/{rid2}/layout/detect", params={"save": "true"}, headers=ADMIN).json()
    assert sorted(d["layout"]["fields"]) == ["card_number", "expiry_date", "holder_name"]
    img = client.get(f"/v1/cards/ae.delta/references/{rid}/image", params={"frame": "card"}, headers=ADMIN)
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(img.content, np.uint8), cv2.IMREAD_COLOR).shape == (cards.H, cards.W, 3)
    v = client.delete(f"/v1/cards/ae.delta/references/{rid}/layout", headers=ADMIN).json()
    assert v["layout"] is None and all(e["from"] == "card" for e in v["effective"].values())


def test_standard_cards_read_from_the_layout(loaded):
    client = loaded
    b = validate(client, cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", "1876543210", "05/30"), 9))).json()
    assert b["status"] == "ACCEPT", b["reasons"]
    assert {f["source"] for f in b["fields"].values()} == {"ocr_layout"}
    assert all(f["box"] and f["layout"] == "card" for f in b["fields"].values())
