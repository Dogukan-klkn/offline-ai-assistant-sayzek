"""REST uçları (/api/...)."""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .. import __version__
from ..detection.detector import ModelLoadError
from ..rules.engine import CLASS_LABELS
from ..services.container import Services
from ..services.pipeline import PipelineBusy, SourceError, resolve_source
from ..tracking.tracker import TrackerConfigError

router = APIRouter(prefix="/api")


def services(request: Request) -> Services:
    return request.app.state.services


class StartRequest(BaseModel):
    source: str | None = Field(None, description="Dosya yolu, kamera no veya rtsp://; boş = ayardaki")
    start_frame: int | None = Field(None, ge=0, description="Başlangıç karesi; boş = ayardaki")


class EnhanceRequest(BaseModel):
    enabled: bool


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class QueryResponse(BaseModel):
    answer: str
    source: str
    data: dict
    elapsed_s: float


@router.get("/health")
def health(svc: Services = Depends(services)) -> dict:
    model_path = svc.settings.resolve(svc.settings.model.path)
    return {
        "status": "ok", "version": __version__,
        "model": {"path": str(model_path), "exists": model_path.exists()},
        "vlm": svc.vlm.status(),
        "pipeline": svc.pipeline.status(),
    }


def _source_exists(uri: str) -> bool:
    """Hazır kaynak bu makinede açılabilir mi (dosyası yoksa panelde gösterilmez)."""
    try:
        resolve_source(uri)
        return True
    except SourceError:
        return False


@router.get("/config")
def config(svc: Services = Depends(services)) -> dict:
    s = svc.settings
    classes = svc.pipeline.visible_classes()
    return {
        "classes": [{"name": c, "label": CLASS_LABELS.get(c, c)} for c in classes],
        "rois": [r.model_dump() for r in s.rules.rois],
        "default_source": s.source.uri,
        "presets": [p.model_dump() for p in s.source.presets if _source_exists(p.uri)],
        "stream_fps": s.stream.fps,
        "vlm_model": s.assistant.model,
    }


@router.get("/pipeline/status")
def pipeline_status(svc: Services = Depends(services)) -> dict:
    return svc.pipeline.status()


@router.post("/pipeline/start")
async def pipeline_start(req: StartRequest, svc: Services = Depends(services)) -> dict:
    try:
        # Model ilk seferde yüklenir (birkaç saniye): olay döngüsünü bloklamasın.
        return await run_in_threadpool(svc.pipeline.start, req.source, req.start_frame)
    except PipelineBusy as e:
        raise HTTPException(409, str(e)) from e
    except (SourceError, ModelLoadError, TrackerConfigError) as e:
        raise HTTPException(400, str(e)) from e


@router.post("/pipeline/stop")
async def pipeline_stop(svc: Services = Depends(services)) -> dict:
    return await run_in_threadpool(svc.pipeline.stop)


@router.put("/pipeline/enhance")
def pipeline_enhance(req: EnhanceRequest, svc: Services = Depends(services)) -> dict:
    svc.pipeline.set_enhance(req.enabled)
    return {"enhance": req.enabled}


def _run_since(svc: Services, minutes: float | None) -> float | None:
    """Okuma başlangıcı: son Başlat'tan (ve istenirse son N dakikadan) bu yana.

    Panel ve asistan yalnız son çalıştırmanın kayıtlarını gösterir; önceki oturumların
    kayıtları veritabanında kalır ama karışmaz. Hat hiç başlatılmadıysa None döner.
    """
    started = svc.pipeline.run_started
    if started is None:
        return None
    return max(time.time() - minutes * 60, started) if minutes else started


@router.get("/stats/counts")
def stats_counts(minutes: float | None = Query(None, gt=0),
                 svc: Services = Depends(services)) -> dict:
    since = _run_since(svc, minutes)
    counts = {} if since is None else svc.db.count_tracks(since=since)
    return {"minutes": minutes,
            "counts": {c: counts.get(c, 0) for c in svc.pipeline.visible_classes()}}


@router.get("/stats/timeseries")
def stats_timeseries(minutes: float = Query(10, gt=0, le=24 * 60),
                     bucket_s: float = Query(10, ge=1, le=3600),
                     svc: Services = Depends(services)) -> dict:
    since = _run_since(svc, minutes)
    points = [] if since is None else svc.db.timeseries(since, bucket_s)
    return {"bucket_s": bucket_s, "classes": svc.pipeline.visible_classes(), "points": points}


@router.get("/events")
def events(limit: int = Query(50, ge=1, le=500), minutes: float | None = Query(None, gt=0),
           svc: Services = Depends(services)) -> dict:
    since = _run_since(svc, minutes)
    return {"events": [] if since is None else svc.db.recent_events(limit=limit, since=since)}


@router.post("/assistant/query", response_model=QueryResponse)
def assistant_query(req: QueryRequest, svc: Services = Depends(services)) -> QueryResponse:
    # Senkron uç: FastAPI iş parçacığı havuzunda çalıştırır (VLM birkaç saniye sürebilir).
    ans = svc.assistant.ask(req.question)
    return QueryResponse(answer=ans.answer, source=ans.source, data=ans.data,
                         elapsed_s=ans.elapsed_s)
