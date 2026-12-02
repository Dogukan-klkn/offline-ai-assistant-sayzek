"""
HAFTA 9 (ek) — BAMBI tam veri setinden indirilen uçuşları proje düzenine dönüştürür.

`training/download_bambi_full.py` ile indirilen her uçuş şunları içerir:
    <id>_matched_processed.mp4   2048x1024 video: SOL yarı termal, SAĞ yarı RGB
    <id>_gt.txt                  MOT etiketleri (anahtar kareler), koordinatlar
                                 TERMAL yarıya göre

Bu betik videoyu baştan sona SIRAYLA okur (kare numarası 0'dan başlar; resmî
frame_extraction.py ile aynı yöntem; ileri sarma yapılmaz çünkü bazı codec'lerde
yanlış kareye düşebilir), seçilen kareleri alır, termal yarıyı (1024x1024)
kırpar ve YOLO formatında yazar:

    data/raw/bambi_extra/
        classes.txt            -> animal, person  (prepare_dataset -> hayvan, insan)
        images/train/          <id>_<kare>.jpg
        labels/train/          <id>_<kare>.txt
        images|labels/{val,test}/  (boş; prepare_dataset düzeni için)

ETİKET TAMLIĞI: Her karede, o anda var olan TÜM hayvanlar etiketlenir. Anahtar
karesi o karede olmayan izlerin kutusu, iki anahtar kare arasında doğrusal
enterpolasyonla hesaplanır (bkz. bambi_mot.py; BAMBI'nin resmî yöntemi).

Tür eşleştirmesi (bambi_mot.classify):
    tüm hayvan türleri -> animal | Human -> person
    No-animal -> kutu atılır | Unknown -> kare atlanır

Bölme: Tüm uçuşlar TRAIN'e yazılır. Bu uçuşlar, projenin val/test videolarıyla
aynı gün ve konumda çekilmemiş oturumlardan seçilmiştir; val ve test sabit kalır.

Seyreltme: Kareler anahtar karelerden seçilir; aynı uçuşta iki kaydedilen kare
arasında en az --min-gap kare olur (art arda neredeyse aynı kareleri eler).

Çıktı klasörü her çalıştırmada temizlenip yeniden üretilir.

Kullanım (repo kökünden):
    python training/convert_bambi_full.py
    python training/convert_bambi_full.py --min-gap 15
"""
from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bambi_mot import CLASSES, Tracks, drop_border_boxes, to_yolo_lines  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SPLITS = ("train", "val", "test")
JPEG_QUALITY = 95


def select_frames(tracks: Tracks, min_gap: int, stats: Counter) -> dict[int, list[str]]:
    """Anahtar karelerden seyrelterek kare seçer; {kare: YOLO satırları}."""
    chosen: dict[int, list[str]] = {}
    last = None
    for f in tracks.keyframes:
        if last is not None and f - last < min_gap:
            stats["seyreltilen_kare"] += 1
            continue
        lines = to_yolo_lines(tracks.boxes_at(f), 1024, 1024)
        if lines is None:
            stats["atlanan_kare_unknown"] += 1
            continue
        if not lines:
            continue
        chosen[f] = lines
        last = f
    return chosen


def process_flight(fid: str, raw: Path, out: Path, min_gap: int, stats: Counter) -> int:
    """Bir uçuşun seçilen karelerini çıkarır; yazılan kare sayısını döndürür."""
    import cv2

    tracks = Tracks(raw / f"{fid}_gt.txt")
    chosen = select_frames(tracks, min_gap, stats)
    if not chosen:
        return 0
    for f in chosen:
        stats["kutu_anahtar"] += sum(1 for fs, _, _ in tracks.tracks.values() if f in fs)
        stats["kutu_toplam"] += len(chosen[f])

    cap = cv2.VideoCapture(str(raw / f"{fid}_matched_processed.mp4"))
    if not cap.isOpened():
        print(f"  [HATA] Video açılamadı: {fid}")
        stats["acilamayan_video"] += 1
        return 0

    last_needed = max(chosen)
    written, idx = 0, 0
    while idx <= last_needed:
        if idx in chosen:
            ok, frame = cap.read()
            if not ok:
                break
            thermal = frame[:, : frame.shape[1] // 2]          # sol yarı = termal
            if thermal.shape[:2] != (1024, 1024):
                print(f"  [HATA] {fid}: beklenmeyen termal boyut {thermal.shape[:2]}")
                break
            lines, n_border = drop_border_boxes(
                chosen[idx], cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY))
            stats["kenar_kutu_atilan"] += n_border
            if lines:
                stem = f"{fid}_{idx:06d}"
                cv2.imwrite(str(out / "images" / "train" / f"{stem}.jpg"), thermal,
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                (out / "labels" / "train" / f"{stem}.txt").write_text(
                    "\n".join(lines) + "\n", encoding="utf-8")
                for ln in lines:
                    stats[f"kutu_{CLASSES[int(ln.split()[0])]}"] += 1
                written += 1
        elif not cap.grab():                                   # kodu çöz, dönüştürme
            break
        idx += 1
    cap.release()

    missing = sum(1 for f in chosen if f >= idx)
    if missing:
        print(f"  [UYARI] {fid}: video {idx} karede bitti, {missing} seçili kare yok")
        stats["videoda_olmayan_kare"] += missing
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="BAMBI tam set -> YOLO (animal, person)")
    ap.add_argument("--raw", default="data/raw/bambi-full/downloads",
                    help="download_bambi_full.py çıktı klasörü")
    ap.add_argument("--out", default="data/raw/bambi_extra",
                    help="YOLO çıktısı (prepare_dataset bunu okur)")
    ap.add_argument("--min-gap", type=int, default=10,
                    help="Aynı uçuşta iki kare arası en az kare farkı (29,97 fps)")
    ap.add_argument("-f", "--flights", nargs="*",
                    help="Yalnız bu uçuşlar (boş = klasördeki tümü)")
    args = ap.parse_args()

    try:
        import cv2  # noqa: F401
    except ImportError:
        print("[HATA] OpenCV gerekli: pip install opencv-python")
        return 1

    raw, out = Path(args.raw), Path(args.out)
    if not raw.is_dir():
        print(f"[HATA] İndirme klasörü yok: {raw}")
        return 1

    flights = args.flights or sorted(
        (p.name.removesuffix("_gt.txt") for p in raw.glob("*_gt.txt")), key=int)
    flights = [f for f in flights
               if (raw / f"{f}_gt.txt").exists() and (raw / f"{f}_matched_processed.mp4").exists()]
    if not flights:
        print(f"[HATA] {raw} içinde video + gt.txt çifti bulunamadı.")
        return 1

    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")

    print(f"[BİLGİ] {len(flights)} uçuş işlenecek (min-gap={args.min_gap}) -> {out}/")
    stats: Counter = Counter()
    total = 0
    for fid in flights:
        n = process_flight(fid, raw, out, args.min_gap, stats)
        total += n
        print(f"  uçuş {fid:>4}: {n:4d} kare")

    interp = stats["kutu_toplam"] - stats["kutu_anahtar"]
    print("\n================ BAMBI (ek uçuşlar) ÖZET ================")
    print(f"Görüntü (train): {total}")
    print(f"Kutu: animal={stats['kutu_animal']}, person={stats['kutu_person']}  "
          f"(anahtar kare={stats['kutu_anahtar']}, enterpolasyonla tamamlanan={interp})")
    print(f"Seyreltilen kare: {stats['seyreltilen_kare']} | "
          f"'Unknown' nedeniyle atlanan kare: {stats['atlanan_kare_unknown']} | "
          f"siyah kenara düşüp atılan kutu: {stats['kenar_kutu_atilan']}")
    if stats["videoda_olmayan_kare"] or stats["acilamayan_video"]:
        print(f"[UYARI] videoda olmayan kare={stats['videoda_olmayan_kare']}, "
              f"açılamayan video={stats['acilamayan_video']}")
    if total == 0:
        print("[UYARI] Hiç kare yazılmadı.")
        return 1
    print("\n[OK] Sıradaki adım: python training/prepare_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
