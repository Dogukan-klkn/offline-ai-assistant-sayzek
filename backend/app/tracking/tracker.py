"""
Çoklu nesne takibi (ByteTrack) — iskelet.

Tespit çıktılarına kalıcı kimlik (ID) atar. Gerçek ByteTrack
entegrasyonu Hafta 9'da yapılacaktır.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Track:
    track_id: int
    class_name: str
    bbox: tuple[int, int, int, int]
    confidence: float


class Tracker:
    """ByteTrack sarmalayıcısı (iskelet)."""

    def __init__(self) -> None:
        self._next_id = 1

    def update(self, detections) -> list[Track]:
        """Tespitleri alır, kimlik atanmış izler döndürür (iskelet)."""
        # TODO(Hafta 9): gerçek ByteTrack güncellemesi
        return []
