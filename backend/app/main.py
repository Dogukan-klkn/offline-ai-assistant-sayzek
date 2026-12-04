"""
FastAPI uygulama giriş noktası.

Uçlar /api altında; derlenmiş panel (frontend/dist) varsa kök adresten sunulur.
Böylece tek süreç hem API'yi hem paneli verir.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import __version__
from .api import live, routes
from .config import ROOT, Settings, load_settings
from .services.container import Services, build_services

log = logging.getLogger("sayzek")
FRONTEND_DIST = ROOT / "frontend" / "dist"


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or (services.settings if services else load_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = services or build_services(settings)
        svc.broadcaster.bind(asyncio.get_running_loop())
        app.state.services = svc
        if settings.source.autostart:
            try:
                svc.pipeline.start()
            except Exception as e:  # açılış yine de sürsün; hata panelde görünür
                log.error("Hat otomatik başlatılamadı: %s", e)
        try:
            yield
        finally:
            svc.close()

    app = FastAPI(title="Sayzek — Kapalı Ağ Görüntü Asistanı", version=__version__,
                  description="Offline görüntü analizi ve karar destek API'si.",
                  lifespan=lifespan)
    # Geliştirmede Vite sunucusu (5173) farklı kökenden erişir.
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173",
                                                      "http://127.0.0.1:5173"],
                       allow_methods=["*"], allow_headers=["*"])
    app.include_router(routes.router)
    app.include_router(live.router)
    if FRONTEND_DIST.exists():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="panel")
    return app
