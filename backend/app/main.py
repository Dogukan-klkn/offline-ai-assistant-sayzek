"""
FastAPI uygulama giriş noktası.

Bu iskelet; sağlık kontrolü, temel REST uçları ve WebSocket canlı akış
uç noktasının yapısını tanımlar. Modüllerin gerçek mantığı ilerleyen
iş paketlerinde (Hafta 6+) doldurulacaktır.
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import __version__

app = FastAPI(
    title="Kapalı Ağ Görüntü Asistanı",
    version=__version__,
    description="Offline çalışan yapay zekâ destekli görüntü analizi ve karar destek API'si.",
)

# Geliştirme sırasında React panelinin erişimi için CORS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------- Veri modelleri -----------------------------
class AssistantQuery(BaseModel):
    """Kullanıcının doğal dil sorgusu."""
    question: str


class AssistantResponse(BaseModel):
    answer: str


# ------------------------------- Uç noktalar ------------------------------
@app.get("/health")
def health() -> dict:
    """Servisin ayakta olup olmadığını döndürür."""
    return {"status": "ok", "version": __version__}


@app.get("/metrics")
def metrics() -> dict:
    """Anlık metrikler (iskelet). Gerçek değerler kural motorundan gelecek."""
    return {"total_detections": 0, "by_class": {}, "fps": 0.0}


@app.post("/assistant/query", response_model=AssistantResponse)
def assistant_query(query: AssistantQuery) -> AssistantResponse:
    """
    Doğal dil sorusunu alır ve yanıt döndürür (iskelet).
    Gerçek yanıt, Hafta 11'de VLM asistanı entegre edildiğinde üretilecektir.
    """
    return AssistantResponse(answer=f"(iskelet) Soru alındı: {query.question}")


@app.websocket("/live")
async def live(ws: WebSocket) -> None:
    """Anotasyonlu kare + olay akışı (iskelet)."""
    await ws.accept()
    try:
        while True:
            # İlerleyen iş paketlerinde: işlenmiş kareler/olaylar yayınlanacak.
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
