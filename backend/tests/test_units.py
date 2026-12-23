"""Katman birim testleri: ayarlar, iyileştirme, soru ayrıştırıcı, takip, kurallar, veritabanı."""
from __future__ import annotations

import time

import numpy as np
import pytest

from app.assistant.intent import parse
from app.assistant.service import fmt_duration
from app.config import ConfigError, load_settings
from app.db.database import Database
from app.detection.detector import Detection, Detector, ModelLoadError
from app.enhance.enhancer import Enhancer
from app.rules.engine import RuleEngine, point_in_polygon
from app.tracking.tracker import Track, Tracker


# ------------------------------- ayarlar --------------------------------
def test_env_override_types(settings):
    assert settings.source.realtime is False
    assert settings.stream.fps == 1000
    assert settings.rules.rois[0].name == "Bölge A"


def test_missing_config_file_gives_turkish_error(tmp_path):
    with pytest.raises(ConfigError, match="Ayar dosyası bulunamadı"):
        load_settings(tmp_path / "yok.yaml", environ={}, use_dotenv=False)


def test_invalid_value_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="model.conf"):
        load_settings(environ={"SAYZEK__MODEL__CONF": "5"}, use_dotenv=False)


def test_missing_model_message(settings, tmp_path):
    with pytest.raises(ModelLoadError, match="Model dosyası bulunamadı"):
        Detector(settings.model, settings.classes, tmp_path / "yok.pt")


# ----------------------------- iyileştirme ------------------------------
def test_enhance_off_returns_same_frame(settings):
    frame = np.zeros((64, 64, 3), np.uint8)
    assert Enhancer(settings.enhance).process(frame) is frame


def test_enhance_on_increases_contrast(settings):
    e = Enhancer(settings.enhance)
    e.enabled = True
    ramp = np.linspace(100, 120, 128)                                    # düşük kontrastlı eğim
    gray = np.tile(ramp, (128, 1)).astype(np.uint8)
    frame = np.dstack([gray] * 3)
    out = e.process(frame)
    assert out.shape == frame.shape
    assert out[:, :, 0].std() > gray.std()
    assert np.array_equal(out[:, :, 0], out[:, :, 2])                   # gri kalır


# --------------------------- soru ayrıştırıcı ---------------------------
@pytest.mark.parametrize("q, kind, classes, scope, window", [
    ("Son 5 dakikada kaç araç geçti?", "count", ["arac"], "window", 300),
    ("SON 30 SANİYEDE KAÇ GEYİK", "count", ["hayvan"], "window", 30),
    ("son yarım saatte kaç kişi görüldü", "count", ["insan"], "window", 1800),
    ("son dakikada kaç nesne", "count", [], "window", 60),
    ("şu an kaç insan var", "count", ["insan"], "now", None),
    ("Toplam kaç hayvan sayıldı?", "count", ["hayvan"], "session", None),
    ("son on dakikadaki uyarılar neler", "events", [], "window", 600),
    ("Görüntüde ne var?", "describe", [], "now", None),
    ("Kadrajdaki silahlı kişiyi tanımla", "hidden", [], "session", None),
])
def test_parse(q, kind, classes, scope, window):
    it = parse(q)
    assert (it.kind, it.classes, it.scope, it.window_s) == (kind, classes, scope, window)


def test_fmt_duration():
    assert fmt_duration(300) == "5 dakika"
    assert fmt_duration(7200) == "2 saat"
    assert fmt_duration(45) == "45 saniye"


# -------------------------------- takip ---------------------------------
def test_tracker_keeps_id_and_confirms(settings):
    tr = Tracker(settings.resolve(settings.tracking.config), min_len=5)
    ids, confirmed_at = set(), None
    for i in range(12):
        x = 10 + 3 * i
        tracks = tr.update([Detection((x, 50, x + 20, 80), 0.9, 1, "hayvan")], (200, 200))
        ids |= {t.track_id for t in tracks}
        if confirmed_at is None and tracks and tracks[0].newly_confirmed:
            confirmed_at = i
    assert len(ids) == 1
    assert confirmed_at is not None
    assert tr.update([], (200, 200)) == []


# ------------------------------- kurallar -------------------------------
def _track(tid, cls, x, newly=False, conf=0.9):
    return Track(tid, cls, conf, (x, 90, x + 20, 110), frames=20, confirmed=True,
                 newly_confirmed=newly, max_conf=conf)


def test_point_in_polygon():
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert point_in_polygon(0.5, 0.5, sq) and not point_in_polygon(1.5, 0.5, sq)


def test_roi_event_once_per_entry(settings):
    eng = RuleEngine(settings.rules)     # ROI x: 0.4..0.6 (200 px karede 80..120), yalnız insan
    ts = time.time()
    kinds = []
    for x in (10, 90, 92, 10, 90):       # dışarı, içeri, içeride, dışarı, tekrar içeri
        res = eng.evaluate([_track(1, "insan", x)], (200, 200), ts)
        kinds.append([e.kind for e in res.events])
    assert kinds == [[], ["bolge_ihlali"], [], [], ["bolge_ihlali"]]
    # araç ROI sınıflarında değil: ihlal yok
    assert eng.evaluate([_track(2, "arac", 90)], (200, 200), ts).events == []


def test_threshold_density_and_priority(settings):
    eng = RuleEngine(settings.rules)
    ts = time.time()
    limit = settings.rules.density["insan"]
    tracks = [_track(i, "insan", 5 * i, newly=True) for i in range(limit)]
    tracks.append(_track(99, "hayvan", 150, conf=0.95))
    res = eng.evaluate(tracks, (2000, 200), ts)
    kinds = [e.kind for e in res.events]
    assert kinds.count("tespit") == limit         # hayvan zaten onaylıydı (newly=False)
    assert "yogunluk" in kinds
    assert res.priorities[0].cls_name == "insan"  # insan ağırlığı hayvandan yüksek
    # bekleme süresi içinde yoğunluk tekrar etmez
    again = eng.evaluate(tracks, (2000, 200), ts + 1)
    assert "yogunluk" not in [e.kind for e in again.events]


# ------------------------------ veritabanı ------------------------------
def test_db_window_counts(tmp_path):
    db = Database(tmp_path / "x.db")
    sid = db.start_session("v.mp4", "m.pt", False)
    now = time.time()
    old = _track(1, "arac", 0)
    db.write_frame(sid, now - 600, 0, [old], [], True)       # 10 dk önce
    db.write_frame(sid, now - 10, 1, [_track(2, "arac", 0), _track(3, "insan", 0)], [], True)
    db.commit()
    assert db.count_tracks(since=now - 300) == {"arac": 1, "insan": 1}
    assert db.count_tracks(session_id=sid) == {"arac": 2, "insan": 1}
    ts = db.timeseries(now - 900, 60)
    assert sum(p.get("arac", 0) for p in ts) == 2
    db.close()


# ------------------------- canlı doğruluk (etiketle karşılaştırma) -------------------------
from app.services.groundtruth import AccuracyMeter, match_frame, sidecar_path  # noqa: E402


def test_match_frame_counts_errors():
    gt = [("insan", (0.1, 0.1, 0.2, 0.2)), ("arac", (0.5, 0.5, 0.7, 0.7))]
    assert match_frame([("insan", (0.1, 0.1, 0.2, 0.2)), ("arac", (0.51, 0.5, 0.7, 0.7))], gt) == (2, 0, 0)
    # yanlış sınıf: hem yanlış alarm hem kaçırma
    assert match_frame([("hayvan", (0.1, 0.1, 0.2, 0.2))], gt[:1]) == (0, 1, 1)
    # kayık kutu (IoU < 0,5) eşleşmez; fazladan kutu yanlış alarm
    assert match_frame([("insan", (0.17, 0.17, 0.27, 0.27)), ("insan", (0.8, 0.8, 0.9, 0.9))], gt[:1]) == (0, 2, 1)
    # yok sayma bölgesindeki eşleşmeyen tespit ceza almaz
    assert match_frame([("hayvan", (0.8, 0.8, 0.85, 0.85))], [], [(0.75, 0.75, 0.9, 0.9)]) == (0, 0, 0)


def test_accuracy_drops_on_error_and_skips_unlabelled():
    box = ["insan", 0.1, 0.1, 0.2, 0.2]
    meter = AccuracyMeter([{"g": [box], "i": []}] * 10 + [None] * 2)
    right = [("insan", (0.1, 0.1, 0.2, 0.2))]
    for k in range(5):
        meter.update(k, right, ts=k * 0.1)
    s = meter.summary()
    assert s["total"]["f1"] == 1.0 and s["window"]["f1"] == 1.0
    meter.update(5, [], ts=0.5)                                    # kaçırma
    meter.update(6, right + [("arac", (0.5, 0.5, 0.6, 0.6))], ts=0.6)   # yanlış alarm
    s = meter.summary()
    assert s["total"]["recall"] < 1 and s["total"]["precision"] < 1 and s["window"]["f1"] < 1
    assert s["frame"]["fp"] == 1
    meter.update(10, [], ts=0.7)                                   # etiketsiz kare: sayılmaz
    assert meter.summary()["labelled"] is False and meter.summary()["total"]["tp"] == 6
    meter.update(3, right, ts=20.0)                                # 5 sn sonra pencere yenilenir
    assert meter.summary()["window"]["f1"] == 1.0


def test_sidecar_path():
    assert sidecar_path("data/demo/276_domuz.mp4").name == "276_domuz.gt.json"
