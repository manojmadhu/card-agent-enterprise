"""Parallel requests share one OCR engine: the options of one call must not leak into another."""
import threading
import time

import cv2
import numpy as np
import pytest

pytest.importorskip("rapidocr")
from cardagent.ocr.engines import PaddleOcrEngine, _ThreadSafeOcr  # noqa: E402
from cardagent.settings import OcrCfg  # noqa: E402


class _FakeOcr:
    """Like RapidOCR: call options are stored on the instance and read again later."""
    use_rec = True

    def _load_rec_model(self):
        self.model = object()

    def __call__(self, use_rec):
        self.use_rec = use_rec
        time.sleep(0.002)
        return self.use_rec, self.model


def _parallel(jobs, times):
    bad = []

    def loop(call, ok):
        for _ in range(times):
            try:
                r = call()
                if not ok(r):
                    bad.append(repr(r)[:200])
            except Exception as e:                      # noqa: BLE001
                bad.append(repr(e)[:200])
    threads = [threading.Thread(target=loop, args=j) for j in jobs]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return bad


def test_call_options_do_not_leak_between_threads():
    ocr = _ThreadSafeOcr(_FakeOcr(), detect=False)
    model = ocr._ocr.model
    assert _parallel([(lambda v=v: ocr(use_rec=v), lambda r, v=v: r == (v, model)) for v in (True, False)] * 2, 50) == []


def test_latin_and_arabic_field_crops_in_parallel(tmp_path):
    engine = PaddleOcrEngine(OcrCfg(engine="paddle", paddle_rec_model_ar=""), tmp_path)
    crop = np.full((260, 780, 3), 200, np.uint8)
    for i, text in enumerate(("JOHN SMITH", "2210457783")):
        cv2.putText(crop, text, (30, 90 + 120 * i), cv2.FONT_HERSHEY_DUPLEX, 2, (20, 20, 20), 3, cv2.LINE_AA)
    want = tuple(engine._roi(crop, use_det=True, use_cls=False, use_rec=True).txts)
    assert len(want) == 2
    # the two fallback calls of read_line: Latin (with recognition) and Arabic (detection only)
    latin = (lambda: tuple(engine._roi(crop, use_det=True, use_cls=False, use_rec=True).txts), lambda r: r == want)
    arabic = (lambda: engine._roi(crop, use_det=True, use_cls=False, use_rec=False), lambda r: len(r.boxes) == 2)
    assert _parallel([latin, arabic], 15) == []
