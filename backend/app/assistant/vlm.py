"""
Offline görüntü-dil modeli (VLM) istemcisi — yerel Ollama sunucusu.

Model bir kez `ollama pull <model>` ile indirilir; çalışma anında yalnız
localhost'taki Ollama'ya HTTP isteği yapılır, internet gerekmez.
VLM yalnız görsel betimleme ve doğal dil üretimi için kullanılır; sayısal
bilgi (sayım, olay) her zaman veritabanından gelir ve modele bağlam olarak verilir.
"""
from __future__ import annotations

import base64

import cv2
import httpx
import numpy as np

from ..config import AssistantSettings

# Kısa tutuldu: 2B model uzun talimattaki cümleleri yanıtına kopyalıyordu (ölçümle görüldü).
SYSTEM_PROMPT = (
    "Sen bir İHA gözetleme asistanısın. Görüntü tepeden çekilmiş termal kameradan geliyor. "
    "Kullanıcının sorusunu görüntüye bakarak Türkçe, en fazla 3 kısa cümleyle yanıtla. "
    "Nesne sayılarını kendin sayma; kullanıcı mesajındaki tespit verisini doğru kabul et. "
    "Emin olmadığın ayrıntıyı uydurma.")


class VLMUnavailable(RuntimeError):
    """VLM servisine ulaşılamadı veya model yüklü değil."""


def encode_image(frame: np.ndarray, max_side: int) -> str:
    """Kareyi uzun kenarı max_side olacak şekilde küçültüp base64 JPEG yapar."""
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Kare JPEG'e çevrilemedi")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class VLMClient:
    def __init__(self, settings: AssistantSettings) -> None:
        self.settings = settings
        self._base = settings.ollama_url.rstrip("/")

    def status(self) -> dict:
        """Ollama erişilebilir mi, model indirilmiş mi?"""
        try:
            r = httpx.get(f"{self._base}/api/tags", timeout=3)
            r.raise_for_status()
        except httpx.HTTPError:
            return {"ok": False, "model": self.settings.model,
                    "message": "Ollama çalışmıyor (ollama serve ile başlatın)."}
        names = {m.get("name") for m in r.json().get("models", [])}
        wanted = self.settings.model
        found = wanted in names or f"{wanted}:latest" in names
        return {"ok": found, "model": wanted,
                "message": "hazır" if found else f"Model indirilmemiş: ollama pull {wanted}"}

    def describe(self, question: str, frame: np.ndarray, context: str) -> str:
        """Kare + tespit bağlamı ile soruyu yanıtlar."""
        s = self.settings
        # num_predict + repeat_penalty: küçük model aynı paragrafı tekrar edebiliyordu.
        options: dict = {"temperature": 0.2, "num_ctx": 4096, "num_predict": 200,
                         "repeat_penalty": 1.15}
        if s.num_gpu >= 0:
            options["num_gpu"] = s.num_gpu
        body = {
            "model": s.model, "stream": False, "keep_alive": s.keep_alive, "options": options,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Tespit sistemi verisi:\n{context}\n\nSoru: {question}",
                 "images": [encode_image(frame, s.image_size)]},
            ],
        }
        try:
            r = httpx.post(f"{self._base}/api/chat", json=body, timeout=s.timeout_s)
        except httpx.ConnectError as e:
            raise VLMUnavailable("VLM servisine ulaşılamadı: Ollama çalışmıyor "
                                 "(ollama serve ile başlatın).") from e
        except httpx.TimeoutException as e:
            raise VLMUnavailable(f"VLM {s.timeout_s:.0f} sn içinde yanıt vermedi.") from e
        if r.status_code == 404:
            raise VLMUnavailable(f"VLM modeli bulunamadı: ollama pull {s.model} ile indirin.")
        if r.status_code >= 400:
            raise VLMUnavailable(f"VLM hatası ({r.status_code}): {r.text[:200]}")
        return r.json().get("message", {}).get("content", "").strip()
