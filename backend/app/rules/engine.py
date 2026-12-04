"""
Kural motoru (karar destek).

Her karenin izlerini değerlendirir ve zaman damgalı olaylar üretir:

- tespit       : yeni onaylanan iz, güveni sınıf eşiğinin üstünde (bilgi)
- bolge_ihlali : iz merkezi bir ilgi bölgesine (ROI) girdi
- yogunluk     : aynı anda görünen nesne sayısı sınıf eşiğine ulaştı
Ayrıca her izin öncelik puanını hesaplar (hedef önceliklendirme):
    puan = sınıf ağırlığı x güven x (ROI içindeyse roi_factor)

Kural motoru yalnız Track verisiyle çalışır; kaynağa, modele ve veritabanına
bağımlı değildir.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..config import RoiSettings, RuleSettings
from ..tracking.tracker import Track

CLASS_LABELS = {"insan": "insan", "hayvan": "hayvan", "arac": "araç"}


def label(cls_name: str) -> str:
    """Sınıf adının kullanıcıya gösterilen Türkçe yazımı."""
    return CLASS_LABELS.get(cls_name, cls_name)


@dataclass(frozen=True)
class Event:
    ts: float                       # Unix zamanı (sn)
    kind: str                       # tespit | bolge_ihlali | yogunluk
    level: str                      # info | warning | critical
    message: str
    cls_name: str | None = None
    track_id: int | None = None
    roi: str | None = None


@dataclass(frozen=True)
class Priority:
    track_id: int
    cls_name: str
    score: float
    in_roi: list[str]


@dataclass
class RuleResult:
    events: list[Event]
    priorities: list[Priority]      # puana göre azalan
    active_counts: dict[str, int]   # şu an görünen (onaylı) izler, sınıf bazında


def point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """Işın atma yöntemiyle nokta-çokgen içerme testi (normalize koordinat)."""
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
    return inside


class RuleEngine:
    """Durumlu kural motoru: ROI içindeki izleri ve uyarı zamanlarını hatırlar."""

    def __init__(self, settings: RuleSettings) -> None:
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        self._inside: dict[str, set[int]] = {r.name: set() for r in self.settings.rois}
        self._last_alert: dict[tuple, float] = {}

    def _cooled(self, key: tuple, ts: float) -> bool:
        """Bu anahtar için bekleme süresi dolduysa True döndürür ve zamanı kaydeder."""
        last = self._last_alert.get(key)
        if last is not None and ts - last < self.settings.cooldown_s:
            return False
        self._last_alert[key] = ts
        return True

    def evaluate(self, tracks: list[Track], frame_wh: tuple[int, int], ts: float) -> RuleResult:
        s = self.settings
        w, h = frame_wh
        events: list[Event] = []
        confirmed = [t for t in tracks if t.confirmed]

        # 1) Sınıf eşiği: yeni onaylanan iz
        for t in confirmed:
            thr = s.class_thresholds.get(t.cls_name)
            if t.newly_confirmed and thr is not None and t.max_conf >= thr:
                events.append(Event(ts, "tespit", "info",
                                    f"Yeni {label(t.cls_name)} tespit edildi (#{t.track_id}, "
                                    f"güven {t.max_conf:.2f})", t.cls_name, t.track_id))

        # 2) ROI ihlali (yalnız dışarıdan içeri geçişte bir kez)
        in_roi: dict[int, list[str]] = {}
        for roi in s.rois:
            now_inside = set()
            for t in confirmed:
                if roi.classes and t.cls_name not in roi.classes:
                    continue
                cx, cy = t.center
                if point_in_polygon(cx / w, cy / h, roi.polygon):
                    now_inside.add(t.track_id)
                    in_roi.setdefault(t.track_id, []).append(roi.name)
                    if t.track_id not in self._inside[roi.name]:
                        events.append(self._roi_event(roi, t, ts))
            self._inside[roi.name] = now_inside

        # 3) Yoğunluk
        counts = Counter(t.cls_name for t in confirmed)
        for cls_name, limit in s.density.items():
            n = counts.get(cls_name, 0)
            if n >= limit and self._cooled(("yogunluk", cls_name), ts):
                events.append(Event(ts, "yogunluk", "warning",
                                    f"Yoğunluk: aynı anda {n} {label(cls_name)} görünüyor "
                                    f"(eşik {limit})", cls_name))

        # 4) Öncelik
        priorities = sorted(
            (Priority(t.track_id, t.cls_name,
                      round(s.priority_weights.get(t.cls_name, 0.1) * t.conf
                            * (s.roi_factor if t.track_id in in_roi else 1.0), 3),
                      in_roi.get(t.track_id, []))
             for t in confirmed),
            key=lambda p: p.score, reverse=True)
        return RuleResult(events, priorities, dict(counts))

    @staticmethod
    def _roi_event(roi: RoiSettings, t: Track, ts: float) -> Event:
        return Event(ts, "bolge_ihlali", roi.level,
                     f"{roi.name} ihlali: {label(t.cls_name)} #{t.track_id} bölgeye girdi",
                     t.cls_name, t.track_id, roi.name)
