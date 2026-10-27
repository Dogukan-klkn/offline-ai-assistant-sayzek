"""
Kural motoru — iskelet.

Sınıf eşiği, ilgi bölgesi (ROI) ihlali, nesne sayımı ve hedef
kıymetlendirme kurallarını değerlendirir; uyarı üretir.
Gerçek mantık Hafta 10-11'de doldurulacaktır.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Alert:
    level: str          # "info" | "warning" | "critical"
    message: str
    track_id: int | None = None


@dataclass
class RuleEngine:
    """Tespit/izleri değerlendirip uyarı üreten kural motoru (iskelet)."""

    critical_classes: list[str] = field(default_factory=lambda: ["silah"])

    def evaluate(self, tracks) -> list[Alert]:
        """İzleri kurallara göre değerlendirir (iskelet)."""
        # TODO(Hafta 10-11): eşik, ROI ihlali, sayım, kıymetlendirme
        return []
