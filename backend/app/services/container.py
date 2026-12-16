"""Servislerin kurulumu (bağımlılıkların tek yerde birleştirildiği nokta)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..assistant.service import AssistantService
from ..assistant.vlm import VLMClient
from ..config import Settings
from ..db.database import Database
from ..detection.detector import Detector
from .broadcast import Broadcaster
from .pipeline import Pipeline


@dataclass
class Services:
    settings: Settings
    db: Database
    broadcaster: Broadcaster
    pipeline: Pipeline
    vlm: VLMClient
    assistant: AssistantService

    def close(self) -> None:
        self.pipeline.stop()
        self.db.close()


def build_services(settings: Settings,
                   detector_factory: Callable[[], Detector] | None = None,
                   vlm: VLMClient | None = None) -> Services:
    db = Database(settings.resolve(settings.db.path))
    broadcaster = Broadcaster()
    pipeline = Pipeline(settings, db, broadcaster, detector_factory)
    vlm = vlm or VLMClient(settings.assistant)
    assistant = AssistantService(db, vlm, pipeline.visible_classes, pipeline.snapshot,
                                 lambda: pipeline.run_started)
    return Services(settings, db, broadcaster, pipeline, vlm, assistant)
