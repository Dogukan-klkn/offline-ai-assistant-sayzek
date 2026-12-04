"""
Termal görüntü iyileştirme: CLAHE kontrast iyileştirme + gürültü azaltma.

Termal kareler tek kanallıdır (videoda 3 eş kanal olarak gelir). CLAHE gri
düzeyde uygulanır; renkli (ör. renk paletli) karede yalnız parlaklık (LAB-L)
kanalına uygulanır, renkler korunur. Gürültü azaltma CLAHE'den ÖNCE yapılır:
aksi hâlde CLAHE gürültüyü de güçlendirir.

Varsayılan KAPALI (configs/app.yaml: enhance.enabled). Tespit doğruluğuna
etkisi ayrıca ölçülür; açık olması her zaman daha iyi sonuç anlamına gelmez.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import EnhanceSettings


class Enhancer:
    """Kare iyileştirici. `enabled` çalışma anında değiştirilebilir."""

    def __init__(self, settings: EnhanceSettings) -> None:
        self.enabled = settings.enabled
        self.denoise = settings.denoise
        grid = settings.clahe_grid
        self._clahe = cv2.createCLAHE(clipLimit=settings.clahe_clip, tileGridSize=(grid, grid))

    def process(self, frame: np.ndarray) -> np.ndarray:
        """İyileştirme açıksa yeni kare döndürür; kapalıysa kareyi aynen döndürür."""
        if not self.enabled:
            return frame
        if frame.ndim == 2:
            return self._enhance_gray(frame)
        if _is_gray(frame):
            gray = self._enhance_gray(frame[:, :, 0])
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self._enhance_gray(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _enhance_gray(self, gray: np.ndarray) -> np.ndarray:
        if self.denoise == "bilateral":
            gray = cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=5)
        elif self.denoise == "median":
            gray = cv2.medianBlur(gray, 3)
        return self._clahe.apply(gray)


def _is_gray(frame: np.ndarray) -> bool:
    """3 kanallı karenin aslında gri olup olmadığını seyrek örnekle denetler.

    Video sıkıştırması renk kanallarına küçük sapmalar ekler; bu yüzden tolerans var.
    """
    s = frame[::16, ::16].astype(np.int16)
    return int(np.abs(s[:, :, 0] - s[:, :, 1]).max()) <= 4 and \
        int(np.abs(s[:, :, 1] - s[:, :, 2]).max()) <= 4
