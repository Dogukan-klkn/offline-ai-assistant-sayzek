"""
Canlı doğruluk ölçümü: paneldeki tespitleri gerçek etiketlerle kare kare karşılaştırır.

Kaynak videonun yanında `<ad>.gt.json` varsa (tracking/demo_gt.py üretir) her karede
modelin çıktısı (sınıf eşiği üstündeki tespitler; varsayılan 0,40 = kural motorunun
sınıf eşikleri) o karenin etiketleriyle eşlenir:

    doğru (TP)        aynı sınıf ve IoU >= 0,5 olan etiketle eşleşen tespit
    yanlış alarm (FP) hiçbir etiketle eşleşmeyen tespit (yok sayma bölgesindekiler hariç)
    kaçırılan (FN)    hiçbir tespitle eşleşmeyen etiket

Ölçülen şey modelin (YOLO) kare başı doğruluğudur. Takip katmanı bir nesneyi ancak
10 karede gördükten sonra saydığından panelde sayılan izler bundan birkaç kare geç gelir;
bu gecikme modelin hatası olmadığı için ölçüme katılmaz.

    kesinlik = TP / (TP + FP)   duyarlılık = TP / (TP + FN)   F1 = 2TP / (2TP + FP + FN)

F1 hem yanlış alarmda hem kaçırmada düşer; panelde "doğruluk" olarak gösterilir.
Etiketsiz kareler (null) ölçülmez. Kurallar hafta 9 değerlendirmesiyle aynıdır
(tracking/eval_mot.py): IoU eşiği 0,5, yok sayma bölgesi IoA >= 0,5.
"""
from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("sayzek.groundtruth")

IOU_THR = 0.5
EVAL_CONF = 0.40       # sınıfa özel eşik verilmemişse
IGNORE_IOA = 0.5
WINDOW_S = 5.0

Box = tuple[float, float, float, float]


def sidecar_path(video: str | Path) -> Path:
    p = Path(video)
    return p.with_name(p.stem + ".gt.json")


def load_groundtruth(video: str | Path) -> list | None:
    """Videonun etiket dosyası (kare listesi) ya da yoksa None."""
    path = sidecar_path(video)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))["frames"]
    except (OSError, ValueError, KeyError) as e:
        log.warning("Etiket dosyası okunamadı (%s): %s", path, e)
        return None


def iou(a: Box, b: Box) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def ioa(a: Box, region: Box) -> float:
    """a kutusunun ne kadarı bölgenin içinde."""
    iw = min(a[2], region[2]) - max(a[0], region[0])
    ih = min(a[3], region[3]) - max(a[1], region[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return 0.0 if iw <= 0 or ih <= 0 or area <= 0 else iw * ih / area


def match_frame(preds: list[tuple[str, Box]], gts: list[tuple[str, Box]],
                ignore: list[Box] = ()) -> tuple[int, int, int]:
    """Tek kare: (TP, FP, FN). Aynı sınıf, IoU'ya göre büyükten küçüğe açgözlü eşleme."""
    pairs = sorted(((iou(pb, gb), i, j) for i, (pc, pb) in enumerate(preds)
                    for j, (gc, gb) in enumerate(gts) if pc == gc), reverse=True)
    used_p, used_g = set(), set()
    for v, i, j in pairs:
        if v < IOU_THR:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    fp = sum(1 for i, (_, b) in enumerate(preds)
             if i not in used_p and not any(ioa(b, r) >= IGNORE_IOA for r in ignore))
    return len(used_p), fp, len(gts) - len(used_g)


def scores(tp: int, fp: int, fn: int) -> dict:
    def ratio(a: int, b: int) -> float | None:
        return round(a / b, 3) if b else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn)}


@dataclass
class _Frame:
    ts: float
    tp: int
    fp: int
    fn: int


class AccuracyMeter:
    """Bir çalıştırma boyunca birikimli ve son WINDOW_S saniyelik doğruluk."""

    def __init__(self, frames: list) -> None:
        self.frames = frames
        self.reset()

    def reset(self) -> None:
        self.total = [0, 0, 0]
        self.window: deque[_Frame] = deque()
        self.last: dict | None = None     # son ölçülen karenin sonucu ve etiket kutuları

    def update(self, video_frame: int, preds: list[tuple[str, Box]], ts: float) -> None:
        gt = self.frames[video_frame] if 0 <= video_frame < len(self.frames) else None
        while self.window and ts - self.window[0].ts > WINDOW_S:
            self.window.popleft()
        if gt is None:                    # etiketsiz kare: ölçülmez
            self.last = None
            return
        gts = [(c, tuple(b)) for c, *b in gt["g"]]
        ignore = [tuple(b) for b in gt["i"]]
        tp, fp, fn = match_frame(preds, gts, ignore)
        for k, v in enumerate((tp, fp, fn)):
            self.total[k] += v
        self.window.append(_Frame(ts, tp, fp, fn))
        self.last = {"tp": tp, "fp": fp, "fn": fn, "gt": gt["g"], "ignore": gt["i"],
                     "negative": gt.get("n", [])}   # "hayvan değil" işaretli cisimler (gösterim)

    def summary(self) -> dict:
        w = [sum(getattr(f, k) for f in self.window) for k in ("tp", "fp", "fn")]
        return {"labelled": self.last is not None, "frame": self.last,
                "window": scores(*w) if self.window else None, "total": scores(*self.total),
                "window_s": WINDOW_S}
