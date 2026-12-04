"""
Canlı akış yayıncısı.

Hat iş parçacığı (senkron) ile WebSocket istemcileri (asyncio) arasında köprü.
Her istemcinin kuyruğu yalnız EN SON paketi tutar: yavaş bir istemci eski
kareleri biriktirmez, hattı da yavaşlatmaz.
"""
from __future__ import annotations

import asyncio
from typing import Any


class Broadcaster:
    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queues: set[asyncio.Queue] = set()

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """Yayının teslim edileceği olay döngüsünü bağlar (uygulama açılışında)."""
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        self._queues.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._queues.discard(q)

    @property
    def has_subscribers(self) -> bool:
        return bool(self._queues)

    def publish(self, item: Any) -> None:
        """Herhangi bir iş parçacığından çağrılabilir."""
        if self._loop is None or self._loop.is_closed() or not self._queues:
            return
        self._loop.call_soon_threadsafe(self._put, item)

    def _put(self, item: Any) -> None:
        for q in list(self._queues):
            if q.full():
                q.get_nowait()
            q.put_nowait(item)
