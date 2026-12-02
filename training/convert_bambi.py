"""
HAFTA 9 (ek) — BAMBI termal İHA (nadir) 'matched' alt kümesini proje düzenine
dönüştürür ve EKSİK ETİKETLERİ tamamlar.

GİRDİ (indirildiği hâliyle):
    <raw>/images/{train,val,test}/<uçuş>_<kare>.jpg            (1024x1024 termal)
    <raw>/labels_matched_thermal/{train,val,test}/<uçuş>_<kare>.txt   (YOLO)
    <full-gt>/<uçuş>_gt.txt   BAMBI'nin tam MOT etiketleri (--annotations-only ile
                              indirilir; bkz. data/raw/bambi-full/Dataset)

ÇIKTI (prepare_dataset.py bunu okur):
    data/raw/bambi/
        classes.txt            -> animal, person  (prepare_dataset -> hayvan, insan)
        images/{train,val,test}/
        labels/{train,val,test}/

NEDEN ETİKET TAMAMLAMA: 'matched' alt kümede yalnızca RGB-termal eşleştirmesi
kabul edilen hayvanlar etiketlidir; aynı karelerde görünen hayvanların yaklaşık
yarısı etiketsizdir (ölçülen: aynı karelerde tam etiketlerde 1,88 kat kutu).
Etiketsiz hayvan modele "arka plan" diye öğretilir ve testte doğru tespitler
yanlış alarm sayılır.

BİRLEŞTİRME KURALI (her kare için):
    - 'matched' kutuların HEPSİ korunur (insan onaylı hayvanlar),
    - tam etiketlerden (anahtar kare + doğrusal enterpolasyon, bkz. bambi_mot.py)
      o karede var olan hayvan/insan kutuları alınır,
    - bunlardan herhangi bir 'matched' kutuyla IoU >= --dedup-iou olanlar aynı
      hayvan sayılıp ATILIR; kalanlar (eksik hayvanlar) EKLENİR.
    'No-animal' ve 'Unknown' kutuları eklenmez. Kare numaraları iki kaynakta
    aynıdır (uçuş bazında doğrulandı: en iyi kayma 0).

Bölme: BAMBI'nin test bölmesi aynen korunur (etiketleri tamamlanmış olarak).
BAMBI'nin val bölmesinde yalnızca 1 hayvan videosu olduğundan, train
VİDEOLARINDAN --val-videos kadarı deterministik olarak val'e taşınır (video
düzeyinde ayrım -> sızıntı yok).

Seyreltme: --stride N ile her videoda N karede 1 tutulur (1 = hepsi).
Çıktı klasörü her çalıştırmada temizlenip yeniden üretilir.

Kullanım (repo kökünden):
    python training/convert_bambi.py
    python training/convert_bambi.py --full-gt ""        # tamamlama kapalı
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path

try:
    import cv2
except ImportError:
    print("[HATA] OpenCV gerekli: pip install opencv-python")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bambi_mot import CLASSES, Tracks, classify, drop_border_boxes, to_yolo_lines  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SPLITS = ("train", "val", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")
IMG_SIZE = 1024  # BAMBI termal karesi 1024x1024
ANIMAL = CLASSES.index("animal")


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def video_and_frame(stem: str) -> tuple[str, int]:
    """'100_1164' -> ('100', 1164)."""
    head, _, tail = stem.rpartition("_")
    if head and tail.isdigit():
        return head, int(tail)
    return stem, 0


def parse_yolo(text: str) -> list[tuple[int, float, float, float, float]]:
    """YOLO satırları -> (sınıf, xc, yc, w, h), kırpılmış, geçersizler atılır."""
    out = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        try:
            xc, yc, w, h = (min(max(float(v), 0.0), 1.0) for v in p[1:5])
        except ValueError:
            continue
        if w > 0 and h > 0:
            out.append((ANIMAL, xc, yc, w, h))      # matched: tüm türler -> animal
    return out


def iou_xywh(a, b) -> float:
    """Normalize (xc, yc, w, h) kutular arası IoU."""
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


def complete_labels(matched, tracks: Tracks | None, frame: int, dedup_iou: float,
                    stats: Counter) -> list[str]:
    """matched kutular + tam etiketlerden eksik olanlar -> YOLO satırları."""
    lines = [f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in matched]
    if tracks is None:
        return lines
    items = [(b, sp) for b, sp in tracks.boxes_at(frame) if classify(sp) in ("animal", "person")]
    for ln in to_yolo_lines(items, IMG_SIZE, IMG_SIZE) or []:
        c, *box = ln.split()
        box = tuple(float(v) for v in box)
        if any(iou_xywh(box, m[1:]) >= dedup_iou for m in matched):
            stats["ortusen_kutu"] += 1
            continue
        lines.append(ln)
        stats[f"eklenen_{CLASSES[int(c)]}"] += 1
    return lines


def group_by_video(labels_dir: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for lf in labels_dir.glob("*.txt"):
        groups.setdefault(video_and_frame(lf.stem)[0], []).append(lf)
    for vid in groups:
        groups[vid].sort(key=lambda p: video_and_frame(p.stem)[1])
    return groups


def pick_val_videos(videos: list[str], n: int, seed: int) -> set[str]:
    """Train videolarından n tanesini deterministik (seed'e bağlı) seçer."""
    ranked = sorted(videos, key=lambda v: hashlib.md5(f"{seed}:{v}".encode()).hexdigest())
    return set(ranked[:n])


def process_split(raw: Path, out: Path, split: str, stride: int, to_val: set[str],
                  full_gt: Path | None, dedup_iou: float, stats: Counter) -> None:
    labels_dir = raw / "labels_matched_thermal" / split
    images_dir = raw / "images" / split
    if not labels_dir.is_dir() or not images_dir.is_dir():
        print(f"[ATLA] {split}: beklenen alt klasörler yok ({labels_dir} / {images_dir})")
        return

    for vid, files in sorted(group_by_video(labels_dir).items()):
        dst = "val" if (split == "train" and vid in to_val) else split
        stats[f"video_{dst}"] += 1
        tracks = None
        if full_gt is not None:
            gt = full_gt / f"{vid}_gt.txt"
            if gt.exists():
                tracks = Tracks(gt) or None
            if tracks is None:
                stats["tam_etiketi_olmayan_video"] += 1
                stats.setdefault("eksik_videolar", []).append(vid)
        for idx, lf in enumerate(files):
            if idx % stride:
                continue
            img = find_image(images_dir, lf.stem)
            if img is None:
                stats["eslesmeyen_etiket"] += 1
                continue
            matched = parse_yolo(lf.read_text(encoding="utf-8", errors="ignore"))
            if not matched:
                continue
            stats["matched_kutu"] += len(matched)
            lines = complete_labels(matched, tracks, video_and_frame(lf.stem)[1],
                                    dedup_iou, stats)
            lines, n_border = drop_border_boxes(lines, cv2.imread(str(img), cv2.IMREAD_GRAYSCALE))
            stats["kenar_kutu_atilan"] += n_border
            if not lines:
                continue
            shutil.copy2(img, out / "images" / dst / img.name)
            (out / "labels" / dst / f"{lf.stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8")
            stats[dst] += 1
            stats[f"{dst}_kutu"] += len(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="BAMBI matched -> YOLO (etiket tamamlamalı)")
    ap.add_argument("--raw", default="data/raw/bambi-download/images_thermal")
    ap.add_argument("--out", default="data/raw/bambi")
    ap.add_argument("--full-gt", default="data/raw/bambi-full/annotations",
                    help="Tam MOT etiketleri klasörü (<uçuş>_gt.txt); '' = tamamlama kapalı")
    ap.add_argument("--dedup-iou", type=float, default=0.3,
                    help="Bu IoU ve üstünde örtüşen tam etiket kutusu aynı hayvan sayılır")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--val-videos", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    full_gt = Path(args.full_gt) if args.full_gt else None
    if not raw.is_dir():
        print(f"[HATA] BAMBI klasörü yok: {raw}")
        return 1
    if full_gt is not None and not full_gt.is_dir():
        print(f"[HATA] Tam etiket klasörü yok: {full_gt}  (kapatmak için --full-gt \"\")")
        return 1
    if args.stride < 1:
        print("[HATA] --stride >= 1 olmalı.")
        return 1

    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")

    train_labels = raw / "labels_matched_thermal" / "train"
    train_videos = sorted(group_by_video(train_labels)) if train_labels.is_dir() else []
    to_val = pick_val_videos(train_videos, args.val_videos, args.seed)

    stats: Counter = Counter()
    for split in SPLITS:
        print(f"[BİLGİ] {split} işleniyor ...")
        process_split(raw, out, split, args.stride, to_val, full_gt, args.dedup_iou, stats)

    print("\n==================== BAMBI ÖZET ====================")
    for s in SPLITS:
        print(f"{s:5s}: {stats[s]:5d} görüntü, {stats[s + '_kutu']:6d} kutu, {stats['video_' + s]:3d} video")
    print(f"matched kutu: {stats['matched_kutu']} | tam etiketten EKLENEN: "
          f"hayvan={stats['eklenen_animal']}, insan={stats['eklenen_person']} "
          f"| zaten etiketli (örtüşen): {stats['ortusen_kutu']} "
          f"| siyah kenara düşüp atılan: {stats['kenar_kutu_atilan']}")
    if stats["tam_etiketi_olmayan_video"]:
        print(f"[UYARI] Tam etiketi bulunamayan video: {stats['tam_etiketi_olmayan_video']} "
              f"({' '.join(stats['eksik_videolar'])}) — bunlar tamamlanmadan yazıldı")
    total = sum(stats[s] for s in SPLITS)
    if total == 0:
        print("[UYARI] Hiç örnek üretilmedi.")
        return 1
    print(f"\n[OK] {total} görüntü yazıldı: {out}/  ->  python training/prepare_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
