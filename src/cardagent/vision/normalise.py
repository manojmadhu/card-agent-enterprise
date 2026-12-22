"""Stage 2 — find the card in the photo and warp it to a canonical 1012x638 view ("straightening").

An outline is accepted only if it looks like a card: card proportions, 10-98.5 % of the photo, corners
near 90 degrees and opposite sides of similar length (so a printed shape on the card is not taken for
the card). Faint card edges (a dark card on a dark background) are looked for only when the normal edge
levels find nothing. A photo that is already cropped to the card's border keeps the whole frame, also
when a panel printed on the card looks like a card. Without an outline, a portrait photo is turned to
landscape (never squashed); the OCR then decides 0 or 180 degrees.

straighten=False (setting normalise.straighten, or per request): no outline search; the photo is used
as taken (portrait turned to landscape) and only the later alignment to a reference corrects tilt.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import CARD_W, CARD_H

ID1_ASPECT = 85.6 / 54.0
MAX_AREA = 0.985              # of the photo; above this the "outline" is the photo's own border
MAX_CORNER_SKEW = 25.0        # degrees from 90 at any corner (perspective of a hand-held photo)
MIN_SIDE_RATIO = 0.7          # shorter / longer of two opposite sides
EDGE_LEVELS = ((30, 100), (60, 180))
FAINT_EDGE_LEVELS = ((10, 40), (20, 60))
CARD_LIKE_FRAME = (1.45, 1.72)  # photo proportions of a crop to the card's border (ID-1 = 1.586)


def _order(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def _rectangular(q: np.ndarray) -> bool:
    """Corners near 90 degrees and opposite sides of similar length (q in tl, tr, br, bl order)."""
    sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    if min(sides) < 1:
        return False
    for i in range(4):
        v1, v2 = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        if abs(np.degrees(np.arccos(np.clip(cos, -1, 1))) - 90) > MAX_CORNER_SKEW:
            return False
    return (min(sides[0], sides[2]) / max(sides[0], sides[2]) >= MIN_SIDE_RATIO
            and min(sides[1], sides[3]) / max(sides[1], sides[3]) >= MIN_SIDE_RATIO)


def _plausible(quad: np.ndarray, frame_area: float) -> bool:
    q = _order(quad)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    ar = max(w, h) / max(1.0, min(w, h))
    area = cv2.contourArea(q)
    return 1.3 <= ar <= 1.9 and 0.10 * frame_area <= area <= MAX_AREA * frame_area and _rectangular(q)


def _quad_from_contour(c: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(c)
    for eps in (0.01, 0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)


def _by_colour(small: np.ndarray) -> np.ndarray | None:
    """Card vs background: distance from the median border colour in Lab."""
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[:12].reshape(-1, 3), lab[-12:].reshape(-1, 3),
                             lab[:, :12].reshape(-1, 3), lab[:, -12:].reshape(-1, 3)])
    diff = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    thr = max(12.0, float(np.percentile(np.linalg.norm(border - np.median(border, axis=0), axis=1), 99)) * 1.2)
    mask = (diff > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    q = _quad_from_contour(max(cnts, key=cv2.contourArea))
    return q if _plausible(q, small.shape[0] * small.shape[1]) else None


def _edges_at(gray: np.ndarray, levels, off_border: bool = False) -> np.ndarray | None:
    """Largest plausible outline over the edge levels. off_border: skip contours that touch the photo's
    border: that is the photo's own edge, or texture / noise merged into one blob spanning the photo."""
    (h, w), frame, best, best_area = gray.shape[:2], gray.shape[0] * gray.shape[1], None, 0.0
    for lo, hi in levels:
        edges = cv2.dilate(cv2.Canny(gray, lo, hi), np.ones((3, 3), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area <= best_area:
                continue
            if off_border:
                x, y, bw, bh = cv2.boundingRect(c)
                if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
                    continue
            q = _quad_from_contour(c)
            if _plausible(q, frame):
                best, best_area = q, area
    return best


def _by_edges(small: np.ndarray) -> np.ndarray | None:
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    q = _edges_at(gray, EDGE_LEVELS, off_border=True)
    return q if q is not None else _edges_at(gray, FAINT_EDGE_LEVELS, off_border=True)   # faint: fallback only


def _card_fills_frame(small: np.ndarray, quad: np.ndarray) -> bool:
    """True when the photo is a crop to the card's border and quad is something printed on the card:
    the photo has card proportions and the area around quad has as much print (edges) as inside it.
    Around a real card there is background, with far fewer edges than the card's print."""
    h, w = small.shape[:2]
    if not CARD_LIKE_FRAME[0] <= max(h, w) / min(h, w) <= CARD_LIKE_FRAME[1]:
        return False
    inside = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(inside, quad.astype(np.int32), 255)
    pad = max(3, int(0.02 * max(h, w)))
    outside = cv2.dilate(inside, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) == 0
    border = np.ones((h, w), bool)
    border[pad:h - pad, pad:w - pad] = False                          # the photo's own border is no print
    outside &= ~border
    if outside.sum() < 0.05 * h * w:                                  # thin margin: quad is the card
        return False
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges = cv2.Canny(gray, 60, 180) > 0
    d_in = edges[inside > 0].mean() if (inside > 0).any() else 0.0
    d_out = edges[outside].mean()
    return d_out >= 0.01 and d_out >= 0.35 * max(d_in, 1e-6)


def find_card_quad(img: np.ndarray) -> tuple[np.ndarray | None, str]:
    """(corners tl, tr, br, bl in photo pixels, detector): colour | edges, or None with
    "frame" (the photo is already cropped to the card) | "none" (no card outline found)."""
    h, w = img.shape[:2]
    scale = 800.0 / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    for method, fn in (("colour", _by_colour), ("edges", _by_edges)):
        q = fn(small)
        if q is not None:
            if _card_fills_frame(small, _order(q)):
                return None, "frame"
            return _order(q / scale), method
    return None, "none"


def _landscape(img: np.ndarray) -> np.ndarray:
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) if img.shape[0] > img.shape[1] else img


def normalise(img: np.ndarray, straighten: bool = True) -> tuple[np.ndarray, dict]:
    """The card at 1012x638 and {"card_detected", "detector", "straighten"}.

    detector: colour | edges (outline found, perspective corrected), frame (photo already cropped to
    the card, used whole), none (no outline, used whole), off (straighten=False, used as taken)."""
    if not straighten:
        return cv2.resize(_landscape(img), (CARD_W, CARD_H)), {"card_detected": None, "detector": "off",
                                                                 "straighten": False}
    quad, method = find_card_quad(img)
    info = {"card_detected": quad is not None, "detector": method, "straighten": True}
    if quad is None:
        warped = _landscape(img)  # card fills the frame (crop, fixed scanner) — use it whole, never squashed
    else:
        tl, tr, br, bl = quad
        width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
        height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
        if height > width:  # card captured in portrait -> rotate corner order
            quad = np.float32([bl, tl, tr, br])
        dst = np.float32([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]])
        warped = cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, dst), (CARD_W, CARD_H))
    return cv2.resize(warped, (CARD_W, CARD_H)), info
