"""
Gerçek modelle deneme (ayardaki model ve BAMBI test videosu yerelde varsa).

Bu dosyalar git'e girmez; yoksa testler atlanır.
"""
from __future__ import annotations

import cv2
import pytest

from app.detection.detector import Detector
from app.services.pipeline import crop_frame, resolve_source
from app.tracking.tracker import Tracker


@pytest.fixture
def real(settings):
    model = settings.resolve(settings.model.path)
    if not model.exists():
        pytest.skip(f"model yok: {model}")
    try:
        video = resolve_source(settings.source.uri)
    except Exception:
        pytest.skip("test videosu yok")
    return Detector(settings.model, settings.classes, model), video


def test_real_model_detects_and_tracks(settings, real):
    det, video = real
    assert "silah" not in det.visible_names and "insan" in det.visible_names
    tracker = Tracker(settings.resolve(settings.tracking.config), settings.tracking.min_len)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 2600)            # video 276: etiketli, domuzların göründüğü bölüm
    confirmed = set()
    for _ in range(40):
        ok, frame = cap.read()
        assert ok
        frame = crop_frame(frame, "auto")
        dets = det.predict(frame)
        assert all(d.cls_name in det.visible_names for d in dets)
        tracks = tracker.update(dets, frame.shape[:2])
        confirmed |= {t.track_id for t in tracks if t.confirmed}
    cap.release()
    assert confirmed, "40 karede hiç onaylı iz oluşmadı"
