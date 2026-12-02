"""
BAMBI MOT etiketleri için ortak yardımcılar (convert_bambi.py ve
convert_bambi_full.py tarafından kullanılır).

BAMBI'nin `<id>_gt.txt` dosyası yalnızca ANAHTAR KARELERİ içerir ve her iz
(track, yani tek bir hayvan) kendi anahtar karelerinde etiketlenir. Bir karede
yalnızca o karede anahtar karesi olan izleri almak, görünen hayvanların bir
kısmını ETİKETSİZ bırakır (ölçülen: seçilen karelerde ~%72 kapsama). Etiketsiz
hayvan, modele "bu arka plandır" diye öğretilmiş olur.

Bu modül, BAMBI'nin resmî `mot_interpolation.py` aracıyla aynı yöntemle, her
izi iki anahtar karesi arasında DOĞRUSAL enterpolasyonla tamamlar: bir karede,
ilk ve son anahtar karesi o kareyi kapsayan her iz için bir kutu üretilir.

gt.txt sütunları:
    frame, track_id, bb_left, bb_top, bb_width, bb_height, conf, class_id,
    visibility, species, gender, age, is_propagated
Koordinatlar termal görüntüye (1024x1024) göre pikseldir.
"""
from __future__ import annotations

from bisect import bisect_left
from pathlib import Path

CLASSES = ("animal", "person")  # classes.txt sırası = YOLO indeksleri

# Tür adı (gt.txt 10. sütun) -> eylem
PERSON_KEYS = ("Human",)
DROP_BOX_KEYS = ("No-animal",)     # hayvan olmadığı doğrulanmış sıcak nokta: kutu atılır
SKIP_FRAME_KEYS = ("Unknown",)     # belirsiz etiket: kare tümüyle atlanır

Box = tuple[float, float, float, float]          # x, y, w, h (piksel)


def classify(species: str) -> str:
    """'animal' | 'person' | 'drop_box' | 'skip_frame'."""
    if any(k in species for k in SKIP_FRAME_KEYS):
        return "skip_frame"
    if any(k in species for k in DROP_BOX_KEYS):
        return "drop_box"
    if any(k in species for k in PERSON_KEYS):
        return "person"
    return "animal"


class Tracks:
    """Bir uçuşun tüm izleri; herhangi bir karedeki tam kutu listesini verir."""

    def __init__(self, gt_path: Path):
        raw: dict[int, list[tuple[int, Box, str]]] = {}
        for line in gt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            p = line.split(",")
            if len(p) < 10:
                continue
            try:
                frame, tid = int(p[0]), int(p[1])
                box = tuple(float(p[i]) for i in (2, 3, 4, 5))
            except ValueError:
                continue
            if box[2] <= 0 or box[3] <= 0:
                continue
            raw.setdefault(tid, []).append((frame, box, p[9].strip()))
        self.tracks = {}
        for tid, rows in raw.items():
            rows.sort(key=lambda r: r[0])
            self.tracks[tid] = ([r[0] for r in rows], [r[1] for r in rows], rows[0][2])
        self.keyframes = sorted({f for fs, _, _ in self.tracks.values() for f in fs})

    def __bool__(self) -> bool:
        return bool(self.tracks)

    @property
    def span(self) -> tuple[int, int]:
        """Etiketli kare aralığı (ilk, son anahtar kare)."""
        return self.keyframes[0], self.keyframes[-1]

    def tracks_at(self, frame: int) -> list[tuple[int, Box, str]]:
        """O karede var olan her iz için (iz no, kutu, tür); gerekirse enterpolasyonla."""
        out = []
        for tid, (frames, boxes, species) in self.tracks.items():
            if frame < frames[0] or frame > frames[-1]:
                continue
            i = bisect_left(frames, frame)
            if frames[i] == frame:
                out.append((tid, boxes[i], species))
                continue
            f0, f1 = frames[i - 1], frames[i]
            t = (frame - f0) / (f1 - f0)
            b0, b1 = boxes[i - 1], boxes[i]
            out.append((tid, tuple(a + (b - a) * t for a, b in zip(b0, b1)), species))
        return out

    def boxes_at(self, frame: int) -> list[tuple[Box, str]]:
        """O karede var olan her iz için (kutu, tür); gerekirse enterpolasyonla."""
        return [(box, species) for _, box, species in self.tracks_at(frame)]


def drop_border_boxes(lines: list[str], gray, dark: int = 8,
                      max_dark_frac: float = 0.5) -> tuple[list[str], int]:
    """Görüntünün siyah kenar boşluğuna düşen kutuları atar.

    BAMBI kareleri lens düzeltmesi nedeniyle siyah kenarlıdır. Görüş alanından
    çıkmış bir hayvanın enterpolasyonla hesaplanan kutusu bu siyah alana
    düşebilir; piksellerinin yarısından fazlası siyahsa (< dark) kutu atılır.
    Dönüş: (kalan satırlar, atılan sayısı).
    """
    ih, iw = gray.shape[:2]
    kept, dropped = [], 0
    for ln in lines:
        _, xc, yc, w, h = ln.split()
        xc, yc, w, h = float(xc) * iw, float(yc) * ih, float(w) * iw, float(h) * ih
        x0, y0 = int(max(xc - w / 2, 0)), int(max(yc - h / 2, 0))
        x1, y1 = int(min(xc + w / 2, iw)), int(min(yc + h / 2, ih))
        patch = gray[y0:y1, x0:x1]
        if patch.size == 0 or (patch < dark).mean() > max_dark_frac:
            dropped += 1
            continue
        kept.append(ln)
    return kept, dropped


def to_yolo_lines(items: list[tuple[Box, str]], iw: int, ih: int) -> list[str] | None:
    """(kutu, tür) listesi -> YOLO satırları.

    Karede 'Unknown' varsa None döner (kare atlanmalı). 'No-animal' kutuları
    atılır. Kutular görüntüye kırpılır.
    """
    lines = []
    for (x, y, w, h), species in items:
        kind = classify(species)
        if kind == "skip_frame":
            return None
        if kind == "drop_box":
            continue
        x0, y0 = max(x, 0.0), max(y, 0.0)
        x1, y1 = min(x + w, float(iw)), min(y + h, float(ih))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        lines.append(f"{CLASSES.index(kind)} {(x0 + x1) / 2 / iw:.6f} {(y0 + y1) / 2 / ih:.6f} "
                     f"{(x1 - x0) / iw:.6f} {(y1 - y0) / ih:.6f}")
    return lines
