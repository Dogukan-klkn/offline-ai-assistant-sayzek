"""
VLM asistanı — iskelet.

Offline görüntü-dil modeli (Qwen2-VL / LLaVA, quantize) ile doğal dil
soru-cevap. Kullanıcı sorusunu ilgili kare/metadata bağlamıyla alır,
yanıt üretir. Gerçek entegrasyon Hafta 11'de yapılacaktır.
"""
from __future__ import annotations


class VLMAssistant:
    """Offline görüntü-dil asistanı (iskelet)."""

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path
        self.model = None  # Hafta 11: quantize VLM yüklenecek

    def answer(self, question: str, context: dict | None = None) -> str:
        """Soruyu ve bağlamı alır, doğal dil yanıt döndürür (iskelet)."""
        # TODO(Hafta 11): bağlam + görüntü ile gerçek VLM çıkarımı
        return f"(iskelet) '{question}' sorusu için yanıt henüz üretilmiyor."
