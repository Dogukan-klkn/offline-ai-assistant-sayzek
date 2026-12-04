"""
Canlı akış WebSocket ucu (/api/live).

Her paket iki mesajdır: önce JSON üst verisi (metin), ardından JPEG kare
(ikili). Kutular normalize koordinatla gelir, panel kareyi ve kutuları
kendisi çizer. Durum paketlerinde (type=status) kare yoktur.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()


@router.websocket("/api/live")
async def live(ws: WebSocket) -> None:
    svc = ws.app.state.services
    await ws.accept()
    queue = svc.broadcaster.subscribe()
    try:
        await ws.send_text(json.dumps({"type": "status", **svc.pipeline.status()}))
        while True:
            packet = await queue.get()
            await ws.send_text(json.dumps(packet.meta, ensure_ascii=False))
            if packet.jpeg:
                await ws.send_bytes(packet.jpeg)
    except WebSocketDisconnect:
        pass
    finally:
        svc.broadcaster.unsubscribe(queue)
