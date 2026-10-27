"""
Yerel veritabanı — iskelet.

Olay/metrik kaydı ve audit log için gömülü SQLite kullanır (kurulum
gerektirmez, air-gapped uyumlu). Şema ve sorgular Hafta 10-11'de
genişletilecektir.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[3] / "data" / "events.db"


def get_connection() -> sqlite3.Connection:
    """Yerel SQLite bağlantısı döndürür (yoksa dosyayı oluşturur)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_schema() -> None:
    """Temel olay tablosunu oluşturur (iskelet)."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                ts         TEXT    NOT NULL,
                track_id   INTEGER,
                class_name TEXT,
                confidence REAL,
                bbox       TEXT
            )
            """
        )
