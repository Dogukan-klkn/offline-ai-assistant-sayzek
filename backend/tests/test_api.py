"""
API + hat uçtan uca testleri (sahte dedektör, sentetik video).

`no_internet` fikstürü localhost dışına açılan her soket bağlantısını
engeller: testler geçiyorsa sistem çalışma anında dış ağa ihtiyaç duymuyor demektir.
"""
from __future__ import annotations

import json
import socket
import time

import pytest
from fastapi.testclient import TestClient

from app.assistant.vlm import VLMClient
from app.main import create_app
from app.services.container import build_services

from .conftest import BlobDetector

LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    real_connect = socket.socket.connect

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in LOOPBACK:
            raise AssertionError(f"Dış ağ bağlantısı denendi: {address}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


class FakeVLM(VLMClient):
    """Ollama yerine; gelen bağlamı kaydeder."""

    def __init__(self, settings):
        super().__init__(settings)
        self.calls = []

    def status(self):
        return {"ok": True, "model": "sahte", "message": "hazır"}

    def describe(self, question, frame, context):
        self.calls.append((question, frame.shape, context))
        return "Karlı bir arazide sıcak bir nesne görünüyor."


@pytest.fixture
def client(settings):
    vlm = FakeVLM(settings.assistant)
    svc = build_services(settings, detector_factory=BlobDetector, vlm=vlm)
    with TestClient(create_app(services=svc)) as c:
        c.vlm = vlm
        yield c


def _run_to_end(client, video):
    r = client.post("/api/pipeline/start", json={"source": str(video)})
    assert r.status_code == 200, r.text
    for _ in range(200):
        st = client.get("/api/pipeline/status").json()
        if not st["running"]:
            return st
        time.sleep(0.05)
    raise AssertionError("Hat bitmedi")


def test_health_and_config(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["vlm"]["ok"]
    cfg = client.get("/api/config").json()
    names = [c["name"] for c in cfg["classes"]]
    assert names == ["insan", "hayvan", "arac"]          # silah/teçhizat gizli


def test_timeseries_only_covers_current_run(client, video):
    # Hat hiç başlatılmadıysa grafik boş: eski oturumların kayıtları gösterilmez.
    ts = client.get("/api/stats/timeseries", params={"minutes": 5, "bucket_s": 5}).json()
    assert ts["points"] == []
    _run_to_end(client, video)
    assert client.get("/api/stats/timeseries", params={"minutes": 5, "bucket_s": 5}).json()["points"]


def test_events_answer_only_covers_current_run(client, video):
    _run_to_end(client, video)
    first = client.post("/api/assistant/query", json={"question": "Son uyarılar neler?"}).json()
    _run_to_end(client, video)                       # aynı video ikinci kez: olaylar birikmemeli
    second = client.post("/api/assistant/query", json={"question": "Son uyarılar neler?"}).json()
    assert first["answer"].startswith("Bu çalıştırmada")
    assert second["data"]["totals"] == first["data"]["totals"]


def test_nothing_from_old_runs_before_start(client, video):
    # Önceki bir çalıştırmanın kayıtları veritabanında dursa da yeni sunucu bunları göstermez.
    _run_to_end(client, video)
    client.app.state.services.pipeline.run_started = None      # sunucu yeniden açılmış gibi
    assert client.get("/api/events").json()["events"] == []
    assert set(client.get("/api/stats/counts").json()["counts"].values()) == {0}
    assert client.get("/api/stats/timeseries").json()["points"] == []
    for q in ("Son uyarılar neler?", "Son 5 dakikada kaç araç geçti?", "Toplam kaç insan sayıldı?"):
        assert client.post("/api/assistant/query", json={"question": q}).json()["source"] == "sistem"


def test_counts_only_cover_current_run(client, video):
    _run_to_end(client, video)
    first = client.get("/api/stats/counts").json()["counts"]
    _run_to_end(client, video)
    assert client.get("/api/stats/counts").json()["counts"] == first       # birikmedi
    assert client.get("/api/events").json()["events"]


def test_presets_listed_only_if_file_exists(client, video):
    from app.config import SourcePreset
    client.app.state.services.settings.source.presets = [
        SourcePreset(name="var", uri=str(video), start_frame=3),
        SourcePreset(name="yok", uri="data/demo/olmayan.mp4"),
    ]
    presets = client.get("/api/config").json()["presets"]
    assert [p["name"] for p in presets] == ["var"] and presets[0]["start_frame"] == 3
    r = client.post("/api/pipeline/start", json={"source": str(video), "start_frame": 3})
    assert r.status_code == 200, r.text


def test_pipeline_end_to_end(client, video):
    st = _run_to_end(client, video)
    assert st["finished"] and st["error"] is None
    assert st["totals"] == {"insan": 1, "arac": 1}

    counts = client.get("/api/stats/counts", params={"minutes": 5}).json()["counts"]
    assert counts == {"insan": 1, "hayvan": 0, "arac": 1}

    kinds = [e["kind"] for e in client.get("/api/events").json()["events"]]
    assert kinds.count("tespit") == 2
    assert "bolge_ihlali" in kinds                     # yürüyen insan Bölge A'dan geçti

    ts = client.get("/api/stats/timeseries", params={"minutes": 5, "bucket_s": 5}).json()
    assert ts["points"] and ts["classes"] == ["insan", "hayvan", "arac"]


def test_assistant_numeric_answers_come_from_db(client, video):
    _run_to_end(client, video)
    r = client.post("/api/assistant/query",
                    json={"question": "Son 5 dakikada kaç araç geçti?"}).json()
    assert r["source"] == "veritabani"
    assert r["data"]["counts"] == {"arac": 1}
    assert "1 araç" in r["answer"]
    assert client.vlm.calls == []                      # sayısal soru VLM'e gitmedi

    r = client.post("/api/assistant/query", json={"question": "Silah var mı?"}).json()
    assert r["source"] == "sistem" and "gelecek çalışma" in r["answer"]


def test_assistant_describe_uses_vlm_with_context(client, settings, tmp_path):
    from .conftest import make_video
    long_video = make_video(tmp_path / "uzun.mp4", frames=400)
    client.post("/api/pipeline/start", json={"source": str(long_video)})
    for _ in range(100):                               # izler onaylanana kadar bekle
        live = client.app.state.services.pipeline.snapshot()
        if live and any(t.confirmed for t in live.tracks):
            break
        time.sleep(0.05)
    r = client.post("/api/assistant/query", json={"question": "Görüntüde ne var?"}).json()
    client.post("/api/pipeline/stop")
    assert r["source"] == "vlm"
    question, shape, context = client.vlm.calls[0]
    assert "insan" in context and "araç" in context


def test_vlm_down_gives_clear_message(settings, video):
    svc = build_services(settings, detector_factory=BlobDetector)   # gerçek istemci, kapalı port
    with TestClient(create_app(services=svc)) as c:
        assert "Ollama" in c.get("/api/health").json()["vlm"]["message"]


def test_bad_source(client, tmp_path):
    r = client.post("/api/pipeline/start", json={"source": str(tmp_path / "yok.mp4")})
    assert r.status_code == 400 and "bulunamadı" in r.json()["detail"]


def test_websocket_stream(client, tmp_path):
    from .conftest import make_video
    long_video = make_video(tmp_path / "uzun.mp4", frames=300)
    with client.websocket_connect("/api/live") as ws:
        first = json.loads(ws.receive_text())
        assert first["type"] == "status"
        client.post("/api/pipeline/start", json={"source": str(long_video)})
        meta = json.loads(ws.receive_text())
        while meta["type"] != "frame":
            assert meta.get("running", True), f"hat kare göndermeden durdu: {meta}"
            meta = json.loads(ws.receive_text())
        jpeg = ws.receive_bytes()
        assert jpeg[:2] == b"\xff\xd8"                   # JPEG başlığı
        assert {"tracks", "active", "totals", "events", "fps"} <= meta.keys()
        if meta["tracks"]:
            assert all(0 <= v <= 1 for v in meta["tracks"][0]["box"])
    client.post("/api/pipeline/stop")


def test_enhance_toggle(client):
    assert client.put("/api/pipeline/enhance", json={"enabled": True}).json() == {"enhance": True}
    assert client.get("/api/pipeline/status").json()["enhance"] is True


def _write_gt(video, frames, boxes):
    (video.parent / f"{video.stem}.gt.json").write_text(
        json.dumps({"frames": [{"g": boxes, "i": []}] * frames}), encoding="utf-8")


def test_live_accuracy_against_labels(client, video):
    pipe = client.app.state.services.pipeline
    car = ["arac", 250 / 320, 30 / 320, 290 / 320, 60 / 320]       # sentetik videodaki sabit araç
    _write_gt(video, 60, [car])
    _run_to_end(client, video)
    total = pipe._accuracy.summary()["total"]
    assert total["tp"] > 40 and total["fn"] < 10                   # araç bulundu
    assert total["fp"] > 40 and total["precision"] < 0.6          # etikette olmayan insan = yanlış alarm

    # Etikette modelin göremeyeceği bir nesne daha: duyarlılık düşmeli
    ghost = ["hayvan", 0.05, 0.8, 0.1, 0.85]
    _write_gt(video, 60, [car, ghost])
    _run_to_end(client, video)
    assert pipe._accuracy.summary()["total"]["recall"] < total["recall"]


def test_no_accuracy_without_labels(client, video):
    _run_to_end(client, video)
    assert client.app.state.services.pipeline._accuracy is None
