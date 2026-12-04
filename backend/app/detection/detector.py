"""
Nesne tespiti (YOLO).

Ultralytics ile .pt veya .onnx ağırlığı yükler. Model yolu ve eşikler ayar
dosyasından gelir; model değiştiğinde kod değişmez. Gizli sınıflar (silah,
teçhizat) burada süzülür: takip, kural motoru ve panel bu sınıfları hiç görmez.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import ClassSettings, ModelSettings


class ModelLoadError(RuntimeError):
    """Tespit modeli yüklenemedi."""


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    conf: float
    cls_id: int
    cls_name: str


class Detector:
    """YOLO tabanlı nesne dedektörü."""

    def __init__(self, settings: ModelSettings, classes: ClassSettings, model_path: Path) -> None:
        if not model_path.exists():
            raise ModelLoadError(
                f"Model dosyası bulunamadı: {model_path}\n"
                f"Eğitilmiş ağırlığı bu yola koyun ya da .env içinde SAYZEK__MODEL__PATH ile "
                f"başka bir yol verin.")
        from ultralytics import YOLO
        try:
            self._model = YOLO(str(model_path), task="detect")
        except Exception as e:  # bozuk dosya, uyumsuz sürüm vb.
            raise ModelLoadError(f"Model yüklenemedi ({model_path}): {e}") from e
        self.settings = settings
        self.model_path = model_path
        self.names: dict[int, str] = {int(k): v for k, v in self._model.names.items()}
        hidden = set(classes.hidden)
        self.visible_ids = sorted(i for i, n in self.names.items() if n not in hidden)
        self.visible_names = [self.names[i] for i in self.visible_ids]
        # Yalnız .pt modelinde ve GPU'da FP16 anlamlı; ONNX'in hassasiyeti dosyasında gömülüdür.
        # (ultralytics 8.4: eski `half` yerine `quantize` parametresi)
        fp16 = settings.half and settings.device != "cpu" and model_path.suffix == ".pt"
        self._quantize = 16 if fp16 else None

    def predict(self, frame: np.ndarray) -> list[Detection]:
        """Bir karedeki görünür sınıflara ait tespitleri döndürür."""
        res = self._model.predict(
            frame, conf=self.settings.conf, iou=self.settings.iou, imgsz=self.settings.imgsz,
            device=self.settings.device, quantize=self._quantize, classes=self.visible_ids,
            verbose=False)[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.int().cpu().numpy()
        return [Detection(tuple(map(float, b)), float(c), int(k), self.names[int(k)])
                for b, c, k in zip(xyxy, conf, cls)]
