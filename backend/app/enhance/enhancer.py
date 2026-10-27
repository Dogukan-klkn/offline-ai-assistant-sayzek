"""
Görüntü iyileştirme — iskelet.

Termal görüntü için kontrast iyileştirme (CLAHE), gürültü azaltma ve
opsiyonel süper çözünürlük. Gerçek uygulama Hafta 10'da yapılacaktır.
"""
from __future__ import annotations


class Enhancer:
    """Görüntü iyileştirme işlemcisi (iskelet)."""

    def __init__(self, use_super_resolution: bool = False) -> None:
        self.use_super_resolution = use_super_resolution

    def process(self, frame):
        """Bir kareyi iyileştirir. İskelette kareyi değiştirmeden döndürür."""
        # TODO(Hafta 10): CLAHE + denoise (+ opsiyonel Real-ESRGAN)
        return frame
