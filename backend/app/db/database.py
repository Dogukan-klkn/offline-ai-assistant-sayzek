"""
Yerel veritabanı (SQLite, WAL kipi).

Kapalı ağda kurulum gerektirmez (Python standart kütüphanesi). WAL kipi,
hat iş parçacığı yazarken API'nin aynı anda okuyabilmesini sağlar.

Tablolar:
    sessions    : her hat çalıştırması (kaynak, model, başlangıç/bitiş)
    tracks      : sayılmış (onaylı) izler — ilk/son görülme, kare sayısı, en yüksek güven
    detections  : kare bazında kayıt (yalnız onaylı izler; ayarla kapatılabilir)
    events      : kural motoru olayları (zaman damgalı, audit log)

Zamanlar Unix saniyesi (REAL) olarak saklanır; zaman pencereli sorgular
("son 5 dakika") doğrudan sayısal karşılaştırmayla yapılır.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from ..rules.engine import Event
from ..tracking.tracker import Track

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  REAL NOT NULL,
    ended_at    REAL,
    source      TEXT NOT NULL,
    model_path  TEXT NOT NULL,
    enhance     INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS tracks (
    session_id  INTEGER NOT NULL REFERENCES sessions(id),
    track_id    INTEGER NOT NULL,
    class_name  TEXT NOT NULL,
    first_ts    REAL NOT NULL,
    last_ts     REAL NOT NULL,
    frames      INTEGER NOT NULL,
    max_conf    REAL NOT NULL,
    PRIMARY KEY (session_id, track_id)
);
CREATE INDEX IF NOT EXISTS ix_tracks_time ON tracks(last_ts, first_ts);
CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL,
    ts          REAL NOT NULL,
    frame_idx   INTEGER NOT NULL,
    track_id    INTEGER NOT NULL,
    class_name  TEXT NOT NULL,
    conf        REAL NOT NULL,
    x0 REAL, y0 REAL, x1 REAL, y1 REAL
);
CREATE INDEX IF NOT EXISTS ix_det_time ON detections(ts);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL,
    ts          REAL NOT NULL,
    kind        TEXT NOT NULL,
    level       TEXT NOT NULL,
    message     TEXT NOT NULL,
    class_name  TEXT,
    track_id    INTEGER,
    roi         TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_time ON events(ts);
"""


class Database:
    """İş parçacığı güvenli, ince SQLite katmanı.

    Yazmalar tek bir bağlantı üzerinden kilitle sıralanır; okumalar her çağrıda
    kısa ömürlü ayrı bir bağlantı açar (WAL sayesinde yazarı beklemez).
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._w = sqlite3.connect(path, check_same_thread=False)
        self._w.execute("PRAGMA journal_mode=WAL")
        self._w.execute("PRAGMA synchronous=NORMAL")
        self._w.executescript(SCHEMA)
        self._w.commit()

    def close(self) -> None:
        with self._lock:
            self._w.close()

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    # ------------------------------ yazma ------------------------------
    def start_session(self, source: str, model_path: str, enhance: bool) -> int:
        with self._lock:
            cur = self._w.execute(
                "INSERT INTO sessions(started_at, source, model_path, enhance) VALUES (?,?,?,?)",
                (time.time(), source, model_path, int(enhance)))
            self._w.commit()
            return int(cur.lastrowid)

    def end_session(self, session_id: int) -> None:
        with self._lock:
            self._w.execute("UPDATE sessions SET ended_at=? WHERE id=?", (time.time(), session_id))
            self._w.commit()

    def write_frame(self, session_id: int, ts: float, frame_idx: int, tracks: Iterable[Track],
                    events: Iterable[Event], store_detections: bool) -> None:
        """Bir karenin onaylı izlerini ve olaylarını yazar (commit ayrı yapılır)."""
        confirmed = [t for t in tracks if t.confirmed]
        with self._lock:
            self._w.executemany(
                """INSERT INTO tracks(session_id, track_id, class_name, first_ts, last_ts,
                                      frames, max_conf)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(session_id, track_id) DO UPDATE SET
                       class_name=excluded.class_name, last_ts=excluded.last_ts,
                       frames=excluded.frames, max_conf=excluded.max_conf""",
                [(session_id, t.track_id, t.cls_name, ts, ts, t.frames, t.max_conf)
                 for t in confirmed])
            if store_detections:
                self._w.executemany(
                    """INSERT INTO detections(session_id, ts, frame_idx, track_id, class_name,
                                              conf, x0, y0, x1, y1)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    [(session_id, ts, frame_idx, t.track_id, t.cls_name, t.conf, *t.xyxy)
                     for t in confirmed])
            self._w.executemany(
                """INSERT INTO events(session_id, ts, kind, level, message, class_name,
                                      track_id, roi) VALUES (?,?,?,?,?,?,?,?)""",
                [(session_id, e.ts, e.kind, e.level, e.message, e.cls_name, e.track_id, e.roi)
                 for e in events])

    def commit(self) -> None:
        with self._lock:
            self._w.commit()

    # ------------------------------ okuma ------------------------------
    def count_tracks(self, since: float | None = None, until: float | None = None,
                     session_id: int | None = None) -> dict[str, int]:
        """Zaman penceresinde görülen benzersiz (sayılmış) nesne sayısı, sınıf bazında.

        Bir iz, [since, until] aralığıyla kesişiyorsa (o aralıkta görüldüyse) sayılır.
        """
        sql, args = "SELECT class_name, COUNT(*) AS n FROM tracks WHERE 1=1", []
        if since is not None:
            sql += " AND last_ts >= ?"
            args.append(since)
        if until is not None:
            sql += " AND first_ts <= ?"
            args.append(until)
        if session_id is not None:
            sql += " AND session_id = ?"
            args.append(session_id)
        with self._read() as conn:
            rows = conn.execute(sql + " GROUP BY class_name", args).fetchall()
        return {r["class_name"]: r["n"] for r in rows}

    def timeseries(self, since: float, bucket_s: float) -> list[dict]:
        """Her zaman diliminde görünen benzersiz iz sayısı, sınıf bazında."""
        with self._read() as conn:
            rows = conn.execute(
                """SELECT CAST(ts / ? AS INTEGER) AS b, class_name,
                          COUNT(DISTINCT session_id || ':' || track_id) AS n
                   FROM detections WHERE ts >= ? GROUP BY b, class_name ORDER BY b""",
                (bucket_s, since)).fetchall()
        out: dict[int, dict] = {}
        for r in rows:
            out.setdefault(r["b"], {"ts": r["b"] * bucket_s})[r["class_name"]] = r["n"]
        return list(out.values())

    def recent_events(self, limit: int = 50, since: float | None = None,
                      kind: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM events WHERE 1=1", []
        if since is not None:
            sql += " AND ts >= ?"
            args.append(since)
        if kind is not None:
            sql += " AND kind = ?"
            args.append(kind)
        sql += " ORDER BY ts DESC, id DESC LIMIT ?"
        args.append(limit)
        with self._read() as conn:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]

    def count_events(self, since: float | None = None) -> dict[str, int]:
        sql, args = "SELECT kind, COUNT(*) AS n FROM events", []
        if since is not None:
            sql += " WHERE ts >= ?"
            args.append(since)
        with self._read() as conn:
            rows = conn.execute(sql + " GROUP BY kind", args).fetchall()
        return {r["kind"]: r["n"] for r in rows}
