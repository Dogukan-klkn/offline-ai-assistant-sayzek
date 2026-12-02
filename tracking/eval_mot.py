"""
HAFTA 9 — Takip değerlendirmesi: track.py çıktısını BAMBI'nin gerçek takip
etiketleriyle (MOT gt.txt) karşılaştırır.

METRİKLER (MOTChallenge standardı):
    MOTA   = 1 - (FN + FP + IDSW) / GT     tespit + takip hatalarının toplamı
    IDF1   = 2 IDTP / (2 IDTP + IDFP + IDFN)  "doğru kişiyi doğru ID ile ne kadar
             süre takip ettik"; ID tutarlılığının ana ölçütü
    IDSW   : bir gerçek nesnenin ID'sinin değiştiği an sayısı
    MOTP   : eşleşen kutuların ortalama IoU'su
    MT/ML  : izinin >= %80'i takip edilen / <= %20'si takip edilen gerçek nesne
    Sayım  : gerçekteki benzersiz nesne sayısı vs takipçinin saydığı

EŞLEŞTİRME: Her karede IoU >= --iou ve AYNI SINIF olan kutular eşleşir.
Önceki karede eşleşmiş çiftler korunur, kalanlar Macar algoritmasıyla
eşlenir (CLEAR-MOT). IDF1 için tüm video boyunca gt izleri ile tahmin izleri
arasında en iyi bire bir eşleme bulunur.

GT HAZIRLAMA (bambi_mot ile, eğitim verisiyle aynı kurallar):
    anahtar kareler arası doğrusal enterpolasyon; Human -> insan, diğer türler
    -> hayvan; 'Unknown' kutuları YOK SAYMA bölgesi (orada tespit ne doğru ne
    yanlış sayılır); 'No-animal' (hayvan olmadığı doğrulanmış sıcak nokta) gt
    değildir -> orada tespit yanlış alarmdır. --video verilirse siyah lens
    kenarına düşen gt kutuları da yok sayılır.

DEĞERLENDİRİLEN KARELER: BAMBI videoları bölüm bölüm etiketlidir; etiketsiz
bölümlerdeki gerçek hayvanlar yanlış alarm sayılmasın diye yalnız en az bir gt
izinin bulunduğu kareler değerlendirilir (--all-frames ile tüm aralık).
Aralık: gt etiketli aralığı ∩ track.py'nin işlediği aralık.

Kullanım (repo kökünden):
    python tracking/eval_mot.py \\
        --pred runs/track/55/55_matched_processed_mot.txt \\
        --gt data/raw/bambi-full/test_videos/55_gt.txt \\
        --video data/raw/bambi-full/test_videos/55_matched_processed.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from bambi_mot import Tracks, classify  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Model sınıf adı -> gt sınıfı
PRED_TO_GT = {"hayvan": "animal", "insan": "person"}


# ----------------------------------------------------------------- yardımcılar
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4), b: (M,4) xywh piksel -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax0, ay0 = a[:, 0:1], a[:, 1:2]
    ax1, ay1 = ax0 + a[:, 2:3], ay0 + a[:, 3:4]
    bx0, by0 = b[:, 0], b[:, 1]
    bx1, by1 = bx0 + b[:, 2], by0 + b[:, 3]
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    union = a[:, 2:3] * a[:, 3:4] + b[:, 2] * b[:, 3] - inter
    return inter / np.maximum(union, 1e-9)


def ioa_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a kutusunun ne kadarının b içinde kaldığı (kesişim / a alanı)."""
    iou = iou_matrix(a, b)
    if iou.size == 0:
        return iou
    area_a, area_b = a[:, 2:3] * a[:, 3:4], b[:, 2] * b[:, 3]
    inter = iou * (area_a + area_b) / (1 + iou)
    return inter / np.maximum(area_a, 1e-9)


def clip_box(box, size: int):
    x, y, w, h = box
    x0, y0, x1, y1 = max(x, 0.0), max(y, 0.0), min(x + w, size), min(y + h, size)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def border_frames(video: Path, frames: set[int]):
    """İstenen karelerin termal yarısını gri olarak sırayla verir: {kare: gri}."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"[HATA] Video açılamadı: {video}")
    idx, last = 0, max(frames)
    while idx <= last:
        if idx in frames:
            ok, fr = cap.read()
            if not ok:
                break
            h, w = fr.shape[:2]
            th = fr[:, : w // 2] if w == 2 * h else fr
            yield idx, cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)
        elif not cap.grab():
            break
        idx += 1
    cap.release()


def is_dark(gray, box, dark: int = 8, max_frac: float = 0.5) -> bool:
    x, y, w, h = box
    patch = gray[int(y):int(y + h), int(x):int(x + w)]
    return patch.size == 0 or (patch < dark).mean() > max_frac


def annotated_frames(tracks: Tracks, f0: int, f1: int) -> list[int]:
    """En az bir gt izinin var olduğu kareler (BAMBI videoları bölüm bölüm etiketlidir)."""
    covered = set()
    for frames, _, _ in tracks.tracks.values():
        covered.update(range(max(frames[0], f0), min(frames[-1], f1) + 1))
    return sorted(covered)


# ----------------------------------------------------------------- veri yükleme
def load_gt(gt_path: Path, frames: range, size: int, video: Path | None):
    """{kare: (ids, kutular, sınıflar)}, {kare: yok sayma kutuları}."""
    tracks = Tracks(gt_path)
    gt, ignore = {}, defaultdict(list)
    for f in frames:
        ids, boxes, classes = [], [], []
        for tid, box, sp in tracks.tracks_at(f):
            kind = classify(sp)
            box = clip_box(box, size)
            if box is None or kind == "drop_box":
                continue
            if kind == "skip_frame":
                ignore[f].append(box)
                continue
            ids.append(tid)
            boxes.append(box)
            classes.append(kind)
        gt[f] = (ids, boxes, classes)

    n_border = 0
    if video is not None:
        need = {f for f, (ids, _, _) in gt.items() if ids}
        for f, gray in border_frames(video, need):
            ids, boxes, classes = gt[f]
            keep = [i for i, b in enumerate(boxes) if not is_dark(gray, b)]
            for i in set(range(len(boxes))) - set(keep):
                ignore[f].append(boxes[i])
            n_border += len(boxes) - len(keep)
            gt[f] = ([ids[i] for i in keep], [boxes[i] for i in keep],
                     [classes[i] for i in keep])
    return gt, ignore, tracks, n_border


def load_pred(pred_path: Path, names: dict[int, str]):
    """{kare: (ids, kutular, sınıflar)} — sınıf gt adına çevrilir ('other' = eşleşmez)."""
    pred = defaultdict(lambda: ([], [], []))
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        p = line.split(",")
        if len(p) < 8:
            continue
        f, tid = int(p[0]), int(p[1])
        box = tuple(float(v) for v in p[2:6])
        cls = PRED_TO_GT.get(names.get(int(p[7]), ""), "other")
        ids, boxes, classes = pred[f]
        ids.append(tid)
        boxes.append(box)
        classes.append(cls)
    return pred


# ----------------------------------------------------------------- metrikler
def evaluate(gt, ignore, pred, frames: range, thr: float) -> dict:
    fn = fp = idsw = tp = 0
    iou_sum = 0.0
    n_gt_total = 0
    last_match: dict[int, int] = {}                 # gt id -> en son eşleştiği pred id
    prev_pairs: dict[int, int] = {}                 # önceki karedeki eşleşmeler
    gt_hits: Counter = Counter()
    gt_frames: Counter = Counter()
    pair_hits: Counter = Counter()                  # (gt id, pred id) -> IoU>=thr kare sayısı
    gt_dets: Counter = Counter()
    pred_dets: Counter = Counter()

    for f in frames:
        g_ids, g_boxes, g_cls = gt.get(f, ([], [], []))
        p_ids, p_boxes, p_cls = pred.get(f, ([], [], []))
        G, P = np.array(g_boxes, float).reshape(-1, 4), np.array(p_boxes, float).reshape(-1, 4)
        iou = iou_matrix(G, P)
        same = np.array([[gc == pc for pc in p_cls] for gc in g_cls], bool).reshape(iou.shape)
        valid = (iou >= thr) & same

        # IDF1 için eş-zamanlı örtüşmeler (yok sayılan tahminler aşağıda düşülür)
        for gi, pj in zip(*np.nonzero(valid)):
            pair_hits[(g_ids[gi], p_ids[pj])] += 1

        # 1) önceki eşleşmeleri koru
        matches: dict[int, int] = {}
        used_p: set[int] = set()
        pidx = {pid: j for j, pid in enumerate(p_ids)}
        for gi, gid in enumerate(g_ids):
            pid = prev_pairs.get(gid)
            j = pidx.get(pid) if pid is not None else None
            if j is not None and j not in used_p and valid[gi, j]:
                matches[gi] = j
                used_p.add(j)
        # 2) kalanları Macar algoritmasıyla eşle
        rest_g = [i for i in range(len(g_ids)) if i not in matches]
        rest_p = [j for j in range(len(p_ids)) if j not in used_p]
        if rest_g and rest_p:
            sub = np.where(valid[np.ix_(rest_g, rest_p)], 1 - iou[np.ix_(rest_g, rest_p)], 9.0)
            for r, c in zip(*linear_sum_assignment(sub)):
                if sub[r, c] < 9.0:
                    matches[rest_g[r]] = rest_p[c]
                    used_p.add(rest_p[c])

        # Hiçbir gt ile örtüşmeyen tahmin, alanının yarısından fazlası bir
        # 'Unknown' / kenar bölgesindeyse yok sayılır (ne doğru ne yanlış).
        ign = np.array(ignore.get(f, []), float).reshape(-1, 4)
        ignored_p = set()
        if len(ign):
            ioa = ioa_matrix(P, ign)
            free = ~valid.any(axis=0) if len(g_ids) else np.ones(len(p_ids), bool)
            ignored_p = {j for j in range(len(p_ids)) if free[j] and ioa[j].max() >= 0.5}

        prev_pairs = {}
        for gi, j in matches.items():
            gid, pid = g_ids[gi], p_ids[j]
            if gid in last_match and last_match[gid] != pid:
                idsw += 1
            last_match[gid] = pid
            prev_pairs[gid] = pid
            iou_sum += iou[gi, j]
            gt_hits[gid] += 1
        tp += len(matches)
        fn += len(g_ids) - len(matches)
        fp += len(p_ids) - len(matches) - len(ignored_p)
        n_gt_total += len(g_ids)
        for gid in g_ids:
            gt_frames[gid] += 1
            gt_dets[gid] += 1
        for j, pid in enumerate(p_ids):
            if j not in ignored_p:
                pred_dets[pid] += 1

    # IDF1: gt izleri ile tahmin izleri arasında IDTP'yi en büyükleyen bire bir eşleme
    g_list, p_list = sorted(gt_dets), sorted(pred_dets)
    idtp = 0
    if g_list and p_list:
        gi = {g: i for i, g in enumerate(g_list)}
        pj = {p: j for j, p in enumerate(p_list)}
        M = np.zeros((len(g_list), len(p_list)))
        for (g, p), n in pair_hits.items():
            if g in gi and p in pj:
                M[gi[g], pj[p]] = n
        r, c = linear_sum_assignment(-M)
        idtp = int(M[r, c].sum())
    n_pred = sum(pred_dets.values())
    idfn, idfp = n_gt_total - idtp, n_pred - idtp

    ratios = [gt_hits[g] / gt_frames[g] for g in gt_frames]
    return {
        "GT": n_gt_total, "TP": tp, "FP": fp, "FN": fn, "IDSW": idsw,
        "MOTA": 1 - (fn + fp + idsw) / max(n_gt_total, 1),
        "MOTP": iou_sum / max(tp, 1),
        "IDF1": 2 * idtp / max(2 * idtp + idfp + idfn, 1),
        "Recall": tp / max(n_gt_total, 1),
        "Precision": tp / max(tp + fp, 1),
        "GT_izi": len(gt_frames),
        "MT": sum(r >= 0.8 for r in ratios),
        "ML": sum(r <= 0.2 for r in ratios),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Takip değerlendirmesi (MOTA, IDF1) — BAMBI gt")
    ap.add_argument("--pred", required=True, help="track.py çıktısı <video>_mot.txt")
    ap.add_argument("--gt", required=True, help="BAMBI <uçuş>_gt.txt")
    ap.add_argument("--video", default=None,
                    help="Orijinal video; verilirse siyah kenardaki gt kutuları yok sayılır")
    ap.add_argument("--iou", type=float, default=0.5, help="Eşleşme IoU eşiği")
    ap.add_argument("--size", type=int, default=1024, help="Termal kare boyutu (piksel)")
    ap.add_argument("--all-frames", action="store_true",
                    help="Etiketsiz bölümler dahil tüm aralığı değerlendir (önerilmez)")
    args = ap.parse_args()

    pred_path, gt_path = Path(args.pred), Path(args.gt)
    summary_path = Path(str(pred_path).removesuffix("_mot.txt") + "_ozet.json")
    for p in (pred_path, gt_path, summary_path):
        if not p.exists():
            print(f"[HATA] Dosya yok: {p}")
            return 1
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    names = {int(k): v for k, v in summary["names"].items()}

    tracks = Tracks(gt_path)
    if not tracks:
        print(f"[HATA] gt boş: {gt_path}")
        return 1
    g0, g1 = tracks.span
    f0, f1 = max(g0, summary["start"]), min(g1, summary["end"])
    if f0 > f1:
        print(f"[HATA] Takip edilen kareler ({summary['start']}..{summary['end']}) "
              f"etiketli aralıkla ({g0}..{g1}) örtüşmüyor.")
        return 1
    if args.all_frames:
        frames = list(range(f0, f1 + 1))
    else:
        frames = annotated_frames(tracks, f0, f1)
    n_range = f1 - f0 + 1

    gt, ignore, _, n_border = load_gt(gt_path, frames, args.size,
                                      Path(args.video) if args.video else None)
    pred = load_pred(pred_path, names)
    m = evaluate(gt, ignore, pred, frames, args.iou)

    # Sayım: değerlendirilen karelerde görünen gerçek nesneler vs takipçinin
    # aynı karelerde en az min_len kare gördüğü izler
    gt_count = Counter()
    seen = set()
    for f in frames:
        for gid, cls in zip(gt[f][0], gt[f][2]):
            if gid not in seen:
                seen.add(gid)
                gt_count[cls] += 1
    pred_len: Counter = Counter()
    pred_cls: dict[int, Counter] = defaultdict(Counter)
    for f in frames:
        for pid, cls in zip(pred[f][0], pred[f][2]) if f in pred else ():
            pred_len[pid] += 1
            pred_cls[pid][cls] += 1
    pred_count = Counter(pred_cls[p].most_common(1)[0][0]
                         for p in pred_len if pred_len[p] >= summary["min_len"])

    print("\n================ TAKİP DEĞERLENDİRMESİ ================")
    print(f"Tahmin : {pred_path}\nGT     : {gt_path}")
    print(f"Kareler: {f0}..{f1} aralığında {len(frames)} / {n_range} kare değerlendirildi "
          + ("(tümü)" if args.all_frames else "(yalnız etiketli bölümler)"))
    print(f"IoU eşiği {args.iou}"
          + (f" | kenarda yok sayılan gt kutusu: {n_border}" if args.video else ""))
    print("-------------------------------------------------------")
    print(f"  MOTA   {m['MOTA']:7.3f}   (1 - (FN+FP+IDSW)/GT)")
    print(f"  IDF1   {m['IDF1']:7.3f}   (ID tutarlılığı)")
    print(f"  MOTP   {m['MOTP']:7.3f}   (eşleşen kutuların ort. IoU'su)")
    print(f"  Recall {m['Recall']:7.3f} | Precision {m['Precision']:.3f}")
    print(f"  GT={m['GT']}  TP={m['TP']}  FP={m['FP']}  FN={m['FN']}  IDSW={m['IDSW']}")
    print(f"  Gerçek iz: {m['GT_izi']}  | çoğunlukla takip (MT): {m['MT']} "
          f"| çoğunlukla kaçan (ML): {m['ML']}")
    print("-------------------------------------------------------")
    print(f"  Sayım, değerlendirilen karelerde (gerçek / takipçi, >= {summary['min_len']} kare):")
    for name, gcls in PRED_TO_GT.items():
        print(f"    {name:7s}: {gt_count.get(gcls, 0)} / {pred_count.get(gcls, 0)}")
    print("=======================================================")

    out = Path(str(pred_path).removesuffix("_mot.txt") + "_metrikler.json")
    m.update({"aralik": [f0, f1], "degerlendirilen_kare": len(frames),
              "yalniz_etiketli": not args.all_frames, "iou": args.iou,
              "gt_sayim": dict(gt_count), "takip_sayim": dict(pred_count)})
    out.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"[OK] Metrikler kaydedildi: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
