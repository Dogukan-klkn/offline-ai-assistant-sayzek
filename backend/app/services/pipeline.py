"""
Çıkarım hattı servisi.

    kaynak ─► (kırpma) ─► iyileştirme (ops.) ─► YOLO ─► ByteTrack ─► kural motoru
          ─► SQLite ─► yayıncı (WebSocket) + asistan için son kare

Hat ayrı bir iş parçacığında çalışır; API yalnız başlat/durdur/durum çağırır.
Video dosyası `source.realtime` açıksa kaynak FPS'iyle oynatılır; böylece
"son 5 dakika" gibi duvar saatine bağlı sorgular anlamlı olur.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..assistant.service import LiveView
from ..config import ROOT, Settings
from ..db.database import Database
from ..detection.detector import Detector
from ..enhance.enhancer import Enhancer
from ..rules.engine import Event, RuleEngine, RuleResult
from ..tracking.tracker import Track, Tracker
from .broadcast import Broadcaster
from .groundtruth import EVAL_CONF, AccuracyMeter, load_groundtruth

log = logging.getLogger("sayzek.pipeline")

DB_COMMIT_INTERVAL_S = 1.0


class SourceError(RuntimeError):
    """Görüntü kaynağı açılamadı."""


class PipelineBusy(RuntimeError):
    """Hat zaten çalışıyor."""


@dataclass
class Packet:
    """Panele giden paket: JSON üst verisi + JPEG kare."""
    meta: dict
    jpeg: bytes


@dataclass
class _State:
    running: bool = False
    source: str | None = None
    session_id: int | None = None
    frame_idx: int = 0
    fps: float = 0.0           # gerçekleşen kare hızı (son 1 sn)
    proc_ms: float = 0.0       # kare başına işlem süresi; kapasite = 1000 / proc_ms
    src_fps: float = 0.0
    frame_size: tuple[int, int] | None = None
    finished: bool = False
    error: str | None = None
    totals: dict[int, str] = field(default_factory=dict)   # sayılmış iz -> sınıf


def resolve_source(uri: str) -> int | str:
    """Kamera numarası, URL veya (repo köküne göre) dosya yolu."""
    if uri.isdigit():
        return int(uri)
    if "://" in uri:
        return uri
    p = Path(uri)
    p = p if p.is_absolute() else ROOT / p
    if not p.exists():
        raise SourceError(f"Video dosyası bulunamadı: {p}\n"
                          f"Dosyayı bu yola koyun ya da SAYZEK__SOURCE__URI ile yol verin.")
    return str(p)


def crop_frame(frame: np.ndarray, mode: str) -> np.ndarray:
    """BAMBI videoları (2:1) sol yarı termal + sağ yarı RGB içerir; sol yarı alınır."""
    h, w = frame.shape[:2]
    if mode == "left" or (mode == "auto" and w == 2 * h):
        return frame[:, : w // 2]
    return frame


class StreamEncoder:
    """Panel karelerini ayrı iş parçacığında küçültüp JPEG'e çevirir ve yayınlar.

    Yalnız en son kare tutulur; kodlama yetişemezse eski kare atlanır.
    OpenCV kodlama sırasında GIL'i bıraktığı için hat döngüsü yavaşlamaz.
    """

    def __init__(self, broadcaster: Broadcaster, max_width: int, quality: int) -> None:
        self._broadcaster = broadcaster
        self._max_width = max_width
        self._quality = quality
        self._cond = threading.Condition()
        self._item: tuple[np.ndarray, dict] | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name="sayzek-encoder", daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, meta: dict) -> None:
        with self._cond:
            if self._item is not None:          # öncekini kodlayamadık: atla, ama olaylarını koru
                meta["events"] = self._item[1]["events"] + meta["events"]
            self._item = (frame, meta)
            self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify()
        self._thread.join(5)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._item is None and not self._closed:
                    self._cond.wait()
                if self._item is None:
                    return
                frame, meta = self._item
                self._item = None
            h, w = frame.shape[:2]
            if w > self._max_width:
                frame = cv2.resize(frame, (self._max_width, round(h * self._max_width / w)),
                                   interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._quality])
            if ok:
                self._broadcaster.publish(Packet(meta, buf.tobytes()))


class Pipeline:
    def __init__(self, settings: Settings, db: Database, broadcaster: Broadcaster,
                 detector_factory: Callable[[], Detector] | None = None) -> None:
        self.settings = settings
        self.db = db
        self.broadcaster = broadcaster
        self.enhancer = Enhancer(settings.enhance)
        self.rules = RuleEngine(settings.rules)
        self._detector_factory = detector_factory or self._default_detector
        self._detector: Detector | None = None
        self._tracker: Tracker | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state = _State()
        self._live: LiveView | None = None
        self._accuracy: AccuracyMeter | None = None   # kaynağın etiket dosyası varsa
        # Son Başlat'ın zamanı; durdurulunca da korunur (panel grafiği son çalıştırmayı gösterir).
        self.run_started: float | None = None

    # ------------------------------ yükleme ------------------------------
    def _default_detector(self) -> Detector:
        s = self.settings
        return Detector(s.model, s.classes, s.resolve(s.model.path))

    def detector(self) -> Detector:
        """Modeli ilk ihtiyaçta bir kez yükler (ModelLoadError fırlatabilir)."""
        if self._detector is None:
            self._detector = self._detector_factory()
        return self._detector

    def visible_classes(self) -> list[str]:
        if self._detector is not None:
            return self._detector.visible_names
        hidden = set(self.settings.classes.hidden)
        return [c for c in ("insan", "hayvan", "arac") if c not in hidden]

    # ------------------------------ kontrol ------------------------------
    def start(self, source: str | None = None, start_frame: int | None = None) -> dict:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise PipelineBusy("Hat zaten çalışıyor; önce durdurun.")
            uri = source or self.settings.source.uri
            cap_arg = resolve_source(uri)
            detector = self.detector()
            # Ultralytics içe aktarılırken OpenCV iş parçacıklarını kapatır (eğitimdeki
            # DataLoader için). Çıkarımda gerek yok; CLAHE/küçültme/JPEG çok çekirdekte hızlanır.
            cv2.setNumThreads(os.cpu_count() or 4)
            if self._tracker is None:
                s = self.settings
                self._tracker = Tracker(s.resolve(s.tracking.config), s.tracking.min_len)
            cap = cv2.VideoCapture(cap_arg)
            if not cap.isOpened():
                raise SourceError(f"Kaynak açılamadı: {uri}")
            first = self.settings.source.start_frame if start_frame is None else start_frame
            if not isinstance(cap_arg, int) and first:
                cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            gt = None if isinstance(cap_arg, int) or "://" in cap_arg else load_groundtruth(cap_arg)
            self._accuracy = AccuracyMeter(gt) if gt is not None else None
            self._stop.clear()
            self.run_started = time.time()
            self._state = _State(running=True, source=uri,
                                 src_fps=cap.get(cv2.CAP_PROP_FPS) or 30.0)
            self._thread = threading.Thread(target=self._run, args=(cap, detector, isinstance(cap_arg, int), first),
                                            name="sayzek-pipeline", daemon=True)
            self._thread.start()
        return self.status()

    def stop(self, timeout: float = 10.0) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        return self.status()

    def set_enhance(self, enabled: bool) -> None:
        self.enhancer.enabled = enabled

    def status(self) -> dict:
        st = self._state
        return {
            "running": st.running, "source": st.source, "session_id": st.session_id,
            "frame_idx": st.frame_idx, "fps": round(st.fps, 1),
            "proc_ms": round(st.proc_ms, 1), "source_fps": round(st.src_fps, 2),
            "frame_size": st.frame_size, "finished": st.finished, "error": st.error,
            "enhance": self.enhancer.enabled,
            "model": str(self._detector.model_path) if self._detector else None,
            "totals": dict(Counter(st.totals.values())),
        }

    def snapshot(self) -> LiveView | None:
        """Asistan için son karenin görüntüsü (hat çalışmıyorsa None)."""
        return self._live if self._state.running else None

    # ------------------------------- döngü -------------------------------
    def _new_session(self) -> int:
        assert self._tracker is not None and self._detector is not None
        self._tracker.reset()
        self.rules.reset()
        self._state.totals = {}
        sid = self.db.start_session(self._state.source or "", str(self._detector.model_path),
                                    self.enhancer.enabled)
        self._state.session_id = sid
        return sid

    def _run(self, cap: cv2.VideoCapture, detector: Detector, is_camera: bool, first: int) -> None:
        st, s = self._state, self.settings
        realtime = s.source.realtime and not is_camera
        frame_dt = 1.0 / st.src_fps
        stream_dt = 1.0 / s.stream.fps
        encoder = StreamEncoder(self.broadcaster, s.stream.max_width, s.stream.jpeg_quality)
        pending_events: list[Event] = []
        sid = self._new_session()
        t_next = t_stream = t_commit = t_window = time.perf_counter()
        n_window = 0
        pos = first                      # videodaki kare numarası (etiketle eşlemek için)
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if s.source.loop and not is_camera:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, s.source.start_frame)
                        pos = s.source.start_frame
                        if self._accuracy is not None:
                            self._accuracy.reset()
                        self.db.end_session(sid)
                        sid = self._new_session()
                        continue
                    st.finished = True
                    break
                frame = self.enhancer.process(crop_frame(frame, s.source.crop))
                h, w = frame.shape[:2]
                st.frame_size = (w, h)
                ts = time.time()
                dets = detector.predict(frame)
                tracks = self._tracker.update(dets, (h, w))
                result = self.rules.evaluate(tracks, (w, h), ts)
                if self._accuracy is not None:
                    # Modelin bu karedeki çıktısı (eşik üstü tespitler) gerçek etiketle karşılaştırılır.
                    thr = s.rules.class_thresholds
                    self._accuracy.update(pos, [(d.cls_name, (d.xyxy[0] / w, d.xyxy[1] / h,
                                                              d.xyxy[2] / w, d.xyxy[3] / h))
                                                for d in dets if d.conf >= thr.get(d.cls_name, EVAL_CONF)], ts)
                pos += 1
                for t in tracks:
                    if t.confirmed:
                        st.totals[t.track_id] = t.cls_name
                self.db.write_frame(sid, ts, st.frame_idx, tracks, result.events,
                                    s.db.store_detections)
                pending_events.extend(result.events)
                self._live = LiveView(frame, tracks, sid, ts)

                now = time.perf_counter()
                if now - t_commit >= DB_COMMIT_INTERVAL_S:
                    self.db.commit()
                    t_commit = now
                if now - t_stream >= stream_dt and self.broadcaster.has_subscribers:
                    # JPEG kodlaması ayrı iş parçacığında: hat beklemez.
                    encoder.submit(frame, self._meta(tracks, result, pending_events, ts, w, h))
                    pending_events = []
                    # Birikimli zamanlama: "şimdi"ye sıfırlamak 30 FPS'te her 3. kareyi seçip
                    # hızı 10'a düşürüyordu. Çok geride kalınırsa yeniden eşitlenir.
                    t_stream = t_stream + stream_dt if now - t_stream < 2 * stream_dt else now
                st.frame_idx += 1

                # Ölçüm: kare başına işlem süresi (ms) ve gerçekleşen kare hızı (son 1 sn)
                proc_ms = (time.perf_counter() - t0) * 1000
                st.proc_ms = proc_ms if st.proc_ms == 0 else 0.9 * st.proc_ms + 0.1 * proc_ms
                n_window += 1
                if now - t_window >= 1.0:
                    st.fps = n_window / (now - t_window)
                    t_window, n_window = now, 0

                if realtime:
                    t_next += frame_dt
                    delay = t_next - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        t_next = time.perf_counter()   # geride kaldık: biriktirme
        except Exception as e:  # hat çökerse durumu panele bildir
            log.exception("Hat hatası")
            st.error = f"Hat hatası: {e}"
        finally:
            encoder.close()
            cap.release()
            self.db.commit()
            self.db.end_session(sid)
            st.running = False
            self.broadcaster.publish(Packet({"type": "status", **self.status()}, b""))

    def _meta(self, tracks: list[Track], result: RuleResult, events: list[Event], ts: float,
              w: int, h: int) -> dict:
        st = self._state
        prio = {p.track_id: p for p in result.priorities}
        meta = {
            "type": "frame", "ts": ts, "frame_idx": st.frame_idx, "fps": round(st.fps, 1),
            "proc_ms": round(st.proc_ms, 1),
            "session_id": st.session_id, "enhance": self.enhancer.enabled,
            "tracks": [{
                "id": t.track_id, "cls": t.cls_name, "conf": round(t.conf, 3),
                "box": [round(t.xyxy[0] / w, 4), round(t.xyxy[1] / h, 4),
                        round(t.xyxy[2] / w, 4), round(t.xyxy[3] / h, 4)],
                "confirmed": t.confirmed,
                "priority": prio[t.track_id].score if t.track_id in prio else None,
                "in_roi": prio[t.track_id].in_roi if t.track_id in prio else [],
            } for t in tracks],
            "active": result.active_counts,
            "totals": dict(Counter(st.totals.values())),
            "priorities": [p.__dict__ for p in result.priorities[:5]],
            "events": [e.__dict__ for e in events],
            "accuracy": self._accuracy.summary() if self._accuracy is not None else None,
        }
        return meta
