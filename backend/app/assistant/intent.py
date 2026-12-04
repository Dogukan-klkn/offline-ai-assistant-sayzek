"""
Türkçe soru ayrıştırıcı (kural tabanlı).

Sayısal sorular ("son 5 dakikada kaç araç geçti?") VLM'e GİTMEZ; burada
niyet, sınıf ve zaman aralığı çıkarılır, cevap veritabanından kesin olarak
hesaplanır. Kural tabanlı olması bilinçlidir: aynı soru her zaman aynı
sorguya dönüşür, sonuç denetlenebilir.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")

CLASS_WORDS: dict[str, tuple[str, ...]] = {
    "insan": ("insan", "kisi", "adam", "yaya", "birey", "sahis"),
    "hayvan": ("hayvan", "geyik", "domuz", "karaca", "tilki", "kurt", "inek", "koyun",
               "yaban"),
    "arac": ("arac", "araba", "otomobil", "kamyon", "tasit", "otobus", "motosiklet",
             "minibus", "pikap"),
}
HIDDEN_WORDS = ("silah", "tufek", "tabanca", "techizat", "muhimmat")
COUNT_WORDS = ("kac", "sayi", "ne kadar", "adet", "miktar")
EVENT_WORDS = ("uyari", "olay", "ihlal", "alarm")
NOW_WORDS = ("simdi", "su an", "su anda", "anlik", "kadrajda", "ekranda", "goruntude",
             "karede", "gorunuyor", "gorunen")

NUM_WORDS = {"bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7,
             "sekiz": 8, "dokuz": 9, "on": 10, "yirmi": 20, "otuz": 30,
             "kirk": 40, "elli": 50, "altmis": 60, "yarim": 0.5}
UNIT_S = {"saniye": 1, "sn": 1, "dakika": 60, "dk": 60, "saat": 3600}
_WINDOW = re.compile(
    r"son\s+(?:(\d+(?:[.,]\d+)?|" + "|".join(NUM_WORDS) + r")\s+)?(saniye|sn|dakika|dk|saat)\w*")


def fold(text: str) -> str:
    """Türkçe küçük harfe çevirir ve şapka/çengel işaretlerini kaldırır."""
    return text.replace("İ", "i").replace("I", "ı").lower().translate(_FOLD)


@dataclass
class Intent:
    kind: Literal["count", "events", "describe", "hidden"]
    classes: list[str] = field(default_factory=list)        # boş = tüm görünür sınıflar
    scope: Literal["now", "session", "window"] = "session"
    window_s: float | None = None


def _has(text: str, words: tuple[str, ...]) -> bool:
    return any(re.search(r"\b" + re.escape(w), text) for w in words)


def parse(question: str) -> Intent:
    t = fold(question)
    if _has(t, HIDDEN_WORDS):
        return Intent("hidden")

    classes = [c for c, words in CLASS_WORDS.items() if _has(t, words)]
    scope, window_s = "session", None
    if m := _WINDOW.search(t):
        raw, unit = m.group(1), m.group(2)
        n = 1.0 if raw is None else (NUM_WORDS[raw] if raw in NUM_WORDS
                                     else float(raw.replace(",", ".")))
        scope, window_s = "window", n * UNIT_S[unit]
    elif _has(t, NOW_WORDS):
        scope = "now"

    if _has(t, COUNT_WORDS):
        return Intent("count", classes, scope, window_s)
    if _has(t, EVENT_WORDS):
        return Intent("events", classes, scope, window_s)
    return Intent("describe", classes, scope, window_s)
