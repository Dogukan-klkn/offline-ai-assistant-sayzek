"""
Asistan servisi: soruyu yönlendirir ve yanıtı üretir.

    sayım / olay sorusu  -> veritabanı (kesin, VLM kullanılmaz)
    gizli sınıf sorusu   -> sabit açıklama (silah/teçhizat gelecek çalışma)
    diğer                -> VLM: son kare + o anki tespit/olay özeti bağlamıyla
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..db.database import Database
from ..rules.engine import label
from ..tracking.tracker import Track
from .intent import Intent, parse
from .vlm import VLMClient, VLMUnavailable

HIDDEN_ANSWER = ("Silah ve teçhizat sınıfları bu sürümde etkin değil: bu sınıflar için halka açık "
                 "tepeden termal eğitim verisi yok, model bunları güvenilir tespit edemez "
                 "(gelecek çalışma). İnsan, hayvan ve araç hakkında soru sorabilirsiniz.")


@dataclass
class LiveView:
    """Hattın son karesinin anlık görüntüsü (asistana bağlam olarak verilir)."""
    frame: np.ndarray
    tracks: list[Track]
    session_id: int
    ts: float


@dataclass
class Answer:
    answer: str
    source: str                     # veritabani | vlm | sistem
    data: dict = field(default_factory=dict)
    elapsed_s: float = 0.0


def _fmt_counts(counts: dict[str, int], classes: list[str]) -> str:
    return ", ".join(f"{counts.get(c, 0)} {label(c)}" for c in classes)


def fmt_duration(seconds: float) -> str:
    """300 -> '5 dakika', 7200 -> '2 saat', 45 -> '45 saniye'."""
    for unit, size in (("saat", 3600), ("dakika", 60)):
        if seconds >= size and seconds % size == 0:
            return f"{int(seconds // size)} {unit}"
    if seconds >= 60:
        return f"{seconds / 60:g} dakika"
    return f"{seconds:g} saniye"


class AssistantService:
    def __init__(self, db: Database, vlm: VLMClient, visible_classes: Callable[[], list[str]],
                 live: Callable[[], LiveView | None],
                 run_started: Callable[[], float | None] = lambda: None) -> None:
        self.db = db
        self.vlm = vlm
        self._visible = visible_classes
        self._live = live
        self._run_started = run_started    # son Başlat zamanı: olay soruları buna bağlanır

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        intent = parse(question)
        if intent.kind == "hidden":
            ans = Answer(HIDDEN_ANSWER, "sistem")
        elif intent.kind == "count":
            ans = self._count(intent)
        elif intent.kind == "events":
            ans = self._events(intent)
        else:
            ans = self._describe(question)
        ans.data["intent"] = intent.__dict__
        ans.elapsed_s = round(time.perf_counter() - t0, 3)
        return ans

    # ----------------------------- sayısal -----------------------------
    def _count(self, it: Intent) -> Answer:
        classes = it.classes or self._visible()
        live = self._live()
        if it.scope == "now":
            if live is None:
                return Answer("Hat çalışmıyor; şu an görüntü yok.", "sistem")
            counts: dict[str, int] = {}
            for t in live.tracks:
                if t.confirmed:
                    counts[t.cls_name] = counts.get(t.cls_name, 0) + 1
            text = f"Şu an kadrajda {_fmt_counts(counts, classes)} görünüyor."
        elif it.scope == "window":
            counts = self.db.count_tracks(since=time.time() - it.window_s)
            text = (f"Son {fmt_duration(it.window_s)} içinde "
                    f"{_fmt_counts(counts, classes)} görüldü (benzersiz nesne).")
        else:
            session = live.session_id if live else None
            counts = self.db.count_tracks(session_id=session)
            where = "Bu oturumda" if session else "Kayıtlarda"
            text = f"{where} toplam {_fmt_counts(counts, classes)} sayıldı (benzersiz nesne)."
        return Answer(text, "veritabani", {"counts": {c: counts.get(c, 0) for c in classes},
                                            "scope": it.scope, "window_s": it.window_s})

    def _events(self, it: Intent) -> Answer:
        since = time.time() - it.window_s if it.scope == "window" else None
        started = self._run_started()
        if started is not None:            # önceki çalıştırmaların olayları karışmasın
            since = started if since is None else max(since, started)
        events = self.db.recent_events(limit=5, since=since)
        totals = self.db.count_events(since=since)
        if not events:
            return Answer("Bu aralıkta kayıtlı uyarı yok.", "veritabani", {"totals": totals})
        kinds = {"tespit": "tespit", "bolge_ihlali": "bölge ihlali", "yogunluk": "yoğunluk"}
        summary = ", ".join(f"{n} {kinds.get(k, k)}" for k, n in totals.items())
        latest = "; ".join(e["message"] for e in events[:3])
        where = "Bu çalıştırmada toplam" if started is not None else "Toplam"
        return Answer(f"{where} {sum(totals.values())} olay ({summary}). Son olaylar: {latest}.",
                      "veritabani", {"totals": totals, "events": events})

    # ----------------------------- görsel ------------------------------
    def _describe(self, question: str) -> Answer:
        live = self._live()
        if live is None:
            return Answer("Hat çalışmıyor; betimlenecek kare yok. Önce kaynağı başlatın.",
                          "sistem")
        confirmed = [t for t in live.tracks if t.confirmed]
        counts: dict[str, int] = {}
        for t in confirmed:
            counts[t.cls_name] = counts.get(t.cls_name, 0) + 1
        h, w = live.frame.shape[:2]
        lines = [f"Karedeki nesneler: {_fmt_counts(counts, self._visible())}."]
        for t in sorted(confirmed, key=lambda t: -t.conf)[:10]:
            cx, cy = t.center
            pos = (("sol" if cx < w / 3 else "sağ" if cx > 2 * w / 3 else "orta") + "-" +
                   ("üst" if cy < h / 3 else "alt" if cy > 2 * h / 3 else "orta"))
            # Güven değeri verilmez: model yanıtı düşük güven yorumuna kaydırıyordu.
            lines.append(f"- {label(t.cls_name)} #{t.track_id}, konum {pos}")
        recent = self.db.recent_events(limit=3, since=time.time() - 300)
        if recent:
            lines.append("Son olaylar: " + "; ".join(e["message"] for e in recent))
        context = "\n".join(lines)
        try:
            text = self.vlm.describe(question, live.frame, context)
        except VLMUnavailable as e:
            return Answer(f"{e} Tespit verisi: {lines[0]}", "sistem", {"context": context})
        return Answer(text or "VLM boş yanıt döndürdü.", "vlm",
                      {"context": context, "frame_ts": live.ts, "model": self.vlm.settings.model})
