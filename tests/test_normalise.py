"""Stage 2, straightening: the card outline is found only where there is one, and the switch.

tests/data/fazaa_sample_on_screen.jpg: a demo Fazaa card (ABDULLA ALI / 123456) shown on a dark screen,
dark card edges on a dark background. Before the fix, a wedge of the calligraphy was taken for the
card and the OCR read almost nothing.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from cardagent.ocr.engines import build_ocr
from cardagent.settings import PROJECT_ROOT, OcrCfg
from cardagent.vision import normalise as N
from cardagent.vision.geometry import CARD_H, CARD_W

from . import cards
from .conftest import ADMIN, validate

SAMPLE = Path(__file__).parent / "data" / "fazaa_sample_on_screen.jpg"


@pytest.fixture(scope="module")
def paddle():
    return build_ocr(OcrCfg(engine="paddle"), PROJECT_ROOT)


def panel_card() -> np.ndarray:
    """A white card with a large blue panel printed on it (card-shaped, 42 % of the card)."""
    c = np.full((CARD_H, CARD_W, 3), 245, np.uint8)
    cv2.rectangle(c, (40, 150), (700, 560), (150, 80, 20), -1)
    cv2.putText(c, "FAZAA", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (20, 20, 20), 5)
    for t, y in (("1234 5678 9012", 300), ("MARIAM YOUSEF", 400), ("EXP 05/30", 500)):
        cv2.putText(c, t, (740, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 3)
    return c


def on_background(card: np.ndarray, margin: float, angle: float = 0.0) -> np.ndarray:
    m = int(margin * card.shape[1])
    bg = np.full((card.shape[0] + 2 * m, card.shape[1] + 2 * m, 3), (60, 60, 60), np.uint8)
    bg[m:m + card.shape[0], m:m + card.shape[1]] = card
    if angle:
        r = cv2.getRotationMatrix2D((bg.shape[1] / 2, bg.shape[0] / 2), angle, 1.0)
        bg = cv2.warpAffine(bg, r, (bg.shape[1], bg.shape[0]), borderValue=(60, 60, 60))
    return bg


def area(q, img) -> float:
    return cv2.contourArea(q) / (img.shape[0] * img.shape[1])


def test_a_wedge_is_not_a_card():
    wedge = np.float32([[0, 0], [850, 196], [921, 457], [-29, 750]])      # the shape taken before the fix
    assert not N._rectangular(N._order(wedge))
    assert N._rectangular(N._order(np.float32([[0, 0], [856, 10], [850, 545], [5, 540]])))


def test_dark_card_on_dark_background_is_found_whole(paddle):
    img = cv2.imread(str(SAMPLE))
    q, det = N.find_card_quad(img)
    assert det == "edges" and 0.5 < area(q, img) < 0.7
    card, info = N.normalise(img)
    assert info == {"card_detected": True, "detector": "edges", "straighten": True}
    text = " ".join(line["text"] for line in paddle.read_full(card)["lines"])
    assert "ABDULLA ALI" in text and "123456" in text and "Platinum" in text


def test_photo_cropped_to_the_card_is_used_whole():
    card = panel_card()
    out, info = N.normalise(card)                                         # the panel looks like a card
    assert info["detector"] == "frame" and info["card_detected"] is False
    assert np.abs(out.astype(int) - card.astype(int)).mean() < 1           # nothing cut away


def test_portrait_crop_is_turned_not_squashed():
    card = panel_card()
    out, info = N.normalise(cv2.rotate(card, cv2.ROTATE_90_CLOCKWISE))
    assert out.shape[:2] == (CARD_H, CARD_W) and info["detector"] in ("frame", "none")
    turned = cv2.rotate(out, cv2.ROTATE_180)                              # the OCR decides 0 or 180 degrees
    assert min(np.abs(o.astype(int) - card.astype(int)).mean() for o in (out, turned)) < 1


@pytest.mark.parametrize("margin,angle", [(0.015, 0), (0.02, 1), (0.04, 2), (0.06, 4), (0.08, 6), (0.3, 8)])
def test_card_with_background_is_straightened(margin, angle):
    img = on_background(panel_card(), margin, angle)
    q, det = N.find_card_quad(img)
    expected = (CARD_W * CARD_H) / ((CARD_W + 2 * int(margin * CARD_W)) * (CARD_H + 2 * int(margin * CARD_W)))
    assert det == "colour" and abs(area(q, img) - expected) < 0.03


def test_no_card_in_noise():
    rng = np.random.default_rng(1)
    noise = cv2.resize(rng.integers(0, 255, (60, 80, 3), dtype=np.uint8), (1600, 1200), interpolation=cv2.INTER_NEAREST)
    assert N.find_card_quad(noise) == (None, "none")


def test_normal_photos_are_unchanged():
    for seed in range(8):
        q, det = N.find_card_quad(cards.photo(cards.render("ae.alpha", "blue"), seed))
        assert det == "colour" and q is not None


def test_straighten_off_uses_the_photo_as_taken():
    img = cv2.imread(str(SAMPLE))
    out, info = N.normalise(img, straighten=False)
    assert info == {"card_detected": None, "detector": "off", "straighten": False}
    assert np.abs(out.astype(int) - cv2.resize(img, (CARD_W, CARD_H)).astype(int)).mean() < 1
    _, info = N.normalise(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), straighten=False)
    assert info["detector"] == "off"


# ---- the switch: setting normalise.straighten, overridden per request with straighten=

def photo():
    return cards.jpg(cards.photo(cards.render("ae.alpha", "blue", number="1234567890", expiry="05/30"), 2))


def test_setting_and_per_request_override(loaded):
    s = loaded.get("/v1/settings").json()
    assert s["effective"]["normalise"] == {"straighten": True} and s["tunable"]["normalise"] == ["straighten"]
    r = validate(loaded, photo()).json()
    assert r["quality"]["straighten"] is True and r["quality"]["detector"] == "colour" and r["status"] == "ACCEPT"
    assert validate(loaded, photo(), straighten="false").json()["quality"]["detector"] == "off"   # query parameter

    assert loaded.patch("/v1/settings", json={"normalise": {"straighten": False}}, headers=ADMIN).status_code == 200
    try:
        off = validate(loaded, photo()).json()
        assert off["quality"]["straighten"] is False and off["quality"]["detector"] == "off"
        assert off["quality"]["card_detected"] is None
        on = loaded.post("/v1/cards/validate", files={"image": ("p.jpg", photo(), "image/jpeg")},
                         data={"straighten": "true"}).json()                                   # form field
        assert on["quality"]["straighten"] is True and on["quality"]["detector"] == "colour"
    finally:
        loaded.patch("/v1/settings", json={"normalise": None}, headers=ADMIN)
    assert loaded.get("/v1/settings").json()["overrides"] == {}


def test_bad_value_and_cache(loaded):
    assert validate(loaded, photo(), straighten="maybe").status_code == 422
    a = validate(loaded, photo(), request_id="st-1").json()
    b = validate(loaded, photo(), request_id="st-1", straighten="false").json()   # another choice, another answer
    assert a["quality"]["detector"] == "colour" and b["quality"]["detector"] == "off"
    assert validate(loaded, photo(), request_id="st-1", straighten="false").json() == b


def test_stream_reports_straightening_off(loaded):
    r = loaded.post("/v1/cards/validate/stream", files={"image": ("p.jpg", photo(), "image/jpeg")},
                    data={"straighten": "false"})
    assert r.status_code == 200 and "straightening off" in r.text


def test_straighten_is_a_reserved_parameter_name(loaded):
    from cardagent.custom_rules.config import RESERVED_PARAMS
    assert {"straighten", "message_lang"} <= RESERVED_PARAMS
