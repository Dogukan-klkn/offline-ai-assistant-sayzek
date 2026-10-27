"""
Nesne tespiti (YOLO) — iskelet.

Gerçek model yükleme ve çıkarım mantığı Hafta 7'de (model eğitimi)
ve Hafta 10'da (ONNX/TensorRT quantize dağıtım) doldurulacaktır.
"""
from __future__ import annotations

from dataclasses import dataclass

CLASSES = ["insan", "hayvan", "arac", "silah", "techizat"]


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)


class Detector:
    """YOLO tabanlı nesne dedektörü (iskelet)."""

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path
        self.model = None  # Hafta 7+: ultralytics/ONNX modeli yüklenecek

    def predict(self, frame) -> list[Detection]:
        """Bir kare üzerinde tespit yapar. Şimdilik boş liste döndürür."""
        # TODO(Hafta 7): gerçek çıkarım
        return []
