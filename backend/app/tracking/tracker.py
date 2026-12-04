"""
Çoklu nesne takibi (ByteTrack).

Ultralytics'in BYTETracker uygulamasını, tespit katmanından bağımsız olarak
sarar: girdi Detection listesi, çıktı kimlikli Track listesi. Ayarlar
configs/bytetrack.yaml'dan okunur (tracking/track.py ile aynı dosya).

Sayım kuralı hafta 9 ile aynıdır: bir iz en az `min_len` karede görülünce
"onaylanır" (sayılır). İzin sınıfı, iz boyunca en sık tahmin edilen sınıftır.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..detection.detector import Detection


class TrackerConfigError(RuntimeError):
    """Takipçi ayar dosyası eksik veya geçersiz."""


@dataclass
class Track:
    track_id: int
    cls_name: str
    conf: float
    xyxy: tuple[float, float, float, float]
    frames: int                 # izin görüldüğü kare sayısı
    confirmed: bool             # sayıma girdi mi (frames >= min_len)
    newly_confirmed: bool       # bu karede mi onaylandı
    max_conf: float

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.xyxy
        return (x0 + x1) / 2, (y0 + y1) / 2


@dataclass
class _TrackStats:
    votes: Counter = field(default_factory=Counter)
    frames: int = 0
    max_conf: float = 0.0
    confirmed: bool = False


class Tracker:
    """ByteTrack sarmalayıcısı; iz istatistiklerini de tutar."""

    def __init__(self, config_path: Path, min_len: int) -> None:
        if not config_path.exists():
            raise TrackerConfigError(f"Takipçi ayar dosyası bulunamadı: {config_path}")
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if cfg.get("tracker_type") != "bytetrack":
            raise TrackerConfigError(
                f"Yalnız ByteTrack destekleniyor; {config_path} içinde "
                f"tracker_type: {cfg.get('tracker_type')!r}")
        from ultralytics.utils import IterableSimpleNamespace
        self._args = IterableSimpleNamespace(**cfg)
        self.min_len = min_len
        self.reset()

    def reset(self) -> None:
        """Yeni bir kaynak için takipçiyi sıfırlar (ID'ler 1'den başlar)."""
        from ultralytics.trackers.byte_tracker import BYTETracker
        self._bt = BYTETracker(self._args)
        self._stats: dict[int, _TrackStats] = {}

    def update(self, detections: list[Detection], frame_shape: tuple[int, int]) -> list[Track]:
        """Bu karenin tespitlerini alır, şu an görünen izleri döndürür."""
        from ultralytics.engine.results import Boxes

        data = np.array([[*d.xyxy, d.conf, d.cls_id] for d in detections], dtype=np.float32)
        names = {d.cls_id: d.cls_name for d in detections}
        out = self._bt.update(Boxes(data.reshape(-1, 6), frame_shape))
        tracks: list[Track] = []
        for x0, y0, x1, y1, tid, score, cls, _ in out:
            tid, cls = int(tid), int(cls)
            st = self._stats.setdefault(tid, _TrackStats())
            st.votes[names.get(cls, str(cls))] += 1
            st.frames += 1
            st.max_conf = max(st.max_conf, float(score))
            newly = not st.confirmed and st.frames >= self.min_len
            st.confirmed = st.confirmed or newly
            tracks.append(Track(
                track_id=tid, cls_name=st.votes.most_common(1)[0][0], conf=float(score),
                xyxy=(float(x0), float(y0), float(x1), float(y1)), frames=st.frames,
                confirmed=st.confirmed, newly_confirmed=newly, max_conf=st.max_conf))
        return tracks
