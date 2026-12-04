"""
Ortak test düzeni.

Gerçek model gerektirmeyen testler için `BlobDetector`: sentetik videodaki
parlak dikdörtgenleri (termal "sıcak nesne") eşikleme ile bulur. Böylece
takip, kural motoru, veritabanı ve API, GPU ve ağırlık dosyası olmadan
uçtan uca sınanır. Gerçek modelle deneme test_model.py'dedir.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import load_settings
from app.detection.detector import Detection

# Renk (gri düzey) -> sınıf: sentetik videoda nesne parlaklığı sınıfı belirler.
LEVEL_CLASS = {255: (0, "insan"), 180: (2, "arac")}


class BlobDetector:
    """Parlak lekeleri tespit gibi döndüren sahte dedektör."""

    model_path = Path("sahte_model.pt")
    visible_names = ["insan", "hayvan", "arac"]

    def predict(self, frame: np.ndarray) -> list[Detection]:
        gray = frame if frame.ndim == 2 else frame[:, :, 0]
        out = []
        for level, (cls_id, name) in LEVEL_CLASS.items():
            mask = (np.abs(gray.astype(int) - level) <= 10).astype(np.uint8)
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            for x, y, w, h, area in stats[1:]:
                if area >= 50:
                    out.append(Detection((float(x), float(y), float(x + w), float(y + h)),
                                         0.9, cls_id, name))
        return out


def make_video(path: Path, frames: int = 60, size: int = 320, fps: int = 30) -> Path:
    """Soldan sağa geçen bir 'insan' ve sabit duran bir 'araç' içeren gri video."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    for i in range(frames):
        img = np.full((size, size, 3), 40, np.uint8)
        x = 10 + int(i * (size - 50) / frames)
        cv2.rectangle(img, (x, 140), (x + 24, 170), (255, 255, 255), -1)   # insan, yürüyor
        cv2.rectangle(img, (250, 30), (290, 60), (180, 180, 180), -1)      # araç, sabit
        vw.write(img)
    vw.release()
    return path


@pytest.fixture
def settings(tmp_path):
    """Gerçek app.yaml + test için güvenli değişiklikler (geçici DB, gerçek zaman kapalı)."""
    env = {
        "SAYZEK__DB__PATH": str(tmp_path / "test.db"),
        "SAYZEK__SOURCE__REALTIME": "false",
        "SAYZEK__SOURCE__START_FRAME": "0",
        "SAYZEK__SOURCE__AUTOSTART": "false",
        "SAYZEK__STREAM__FPS": "1000",
        "SAYZEK__ASSISTANT__OLLAMA_URL": "http://127.0.0.1:9",   # kapalı port: VLM yok
        "SAYZEK__RULES__ROIS": "[{name: Bölge A, level: warning, classes: [insan], "
                               "polygon: [[0.4, 0.3], [0.6, 0.3], [0.6, 0.7], [0.4, 0.7]]}]",
    }
    return load_settings(environ=env, use_dotenv=False)


@pytest.fixture
def video(tmp_path):
    return make_video(tmp_path / "sentetik.mp4")
