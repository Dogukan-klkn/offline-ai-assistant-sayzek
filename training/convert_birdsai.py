"""
HAFTA 8 (ek) — BIRDSAI termal İHA veri setini YOLO formatına dönüştürür.

BIRDSAI (Bondi et al., WACV 2020) gerçek bölümü, MOT formatında CSV etiketler
içerir. Bu betik yalnızca HAYVAN nesnelerini (CSV 'class' sütunu == 0) ayıklar,
YOLO formatına (normalize edilmiş xywh) çevirir ve projenin veri hattının
beklediği 'önceden bölünmüş' düzende data/raw/birdsai/ altına yazar:

    data/raw/birdsai/
        classes.txt            -> tek sınıf: animal  (prepare_dataset -> hayvan)
        images/{train,val,test}/
        labels/{train,val,test}/

Böylece ardından 'python training/prepare_dataset.py' HIT-UAV ile birleştirip
3 sınıflı (insan, hayvan, araç) eğitim setini üretebilir.

GİRDİ düzeni (indirildiği hâliyle):
    <raw>/conservation_drones_train_real/TrainReal/{images,annotations}
    <raw>/conservation_drones_test_real/TestReal/{images,annotations}
      - annotations/<video>.csv  (MOT: frame,id,x,y,w,h,class,species,occ,noise)
      - images/<video>/<video>_<frame:010d>.jpg

Dengeyi korumak için kareler SEYRELTİLİR (ardışık video kareleri neredeyse
aynıdır): train/val için --train-stride, test için --test-stride.
Doğrulama (val) seti, train VİDEOLARININ bir kısmı ayrılarak oluşturulur
(kare değil video düzeyinde ayrım -> sızıntı yok).

KARE FİLTRESİ (Hafta 9): BIRDSAI'nin ana hayvan kaynağı BAMBI'dir; BIRDSAI
yalnızca sahne/tür ÇEŞİTLİLİĞİ için eklenir. Bir kare yalnızca şu koşullarda
alınır:
  - en az bir hayvan içerir,
  - insan İÇERMEZ (insanlar burada etiketlenmez; etiketsiz insan modele
    "arka plan" diye öğretilmiş olurdu),
  - içindeki TÜM hayvanların kısa kenarı, 640 px eğitim ölçeğinde
    --min-box pikselden büyüktür (karede tek bir minik hayvan bile varsa kare
    atlanır; etiketsiz bırakılan minik hayvan da yanlış sinyal olurdu).
--no-test ile TestReal hiç yazılmaz (proje test setini sabit tutmak için).

Çıktı klasörü her çalıştırmada temizlenip yeniden üretilir.

Kullanım (repo kökünden):
    python training/convert_birdsai.py --min-box 15 --no-test
    python training/convert_birdsai.py --train-stride 10 --test-stride 24
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import struct
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
ANIMAL_CLASS = 0  # BIRDSAI 'class' sütunu: 0 = hayvan, 1 = insan
TRAIN_IMGSZ = 640  # --min-box bu eğitim ölçeğine göre yorumlanır


def jpeg_size(path: Path) -> tuple[int, int] | None:
    """Bir JPEG'in (genişlik, yükseklik) değerini bağımlılıksız okur (SOF marker)."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    i = 2
    n = len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        # SOF0/1/2/3 — kare boyutu burada.
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            h = struct.unpack(">H", data[i + 5:i + 7])[0]
            w = struct.unpack(">H", data[i + 7:i + 9])[0]
            return w, h
        # Diğer segmentleri uzunluklarına göre atla.
        seg = struct.unpack(">H", data[i + 2:i + 4])[0]
        i += 2 + seg
    return None


def frame_number(stem: str) -> int | None:
    """'..._0000000087' -> 87 (dosya adındaki son sayı alanı)."""
    last = stem.rsplit("_", 1)[-1]
    return int(last) if last.isdigit() else None


def build_frame_map(images_dir: Path) -> dict[int, Path]:
    """Bir video klasöründeki {mutlak_frame: dosya_yolu} eşlemesi."""
    fmap: dict[int, Path] = {}
    for img in images_dir.glob("*.jpg"):
        fn = frame_number(img.stem)
        if fn is not None:
            fmap[fn] = img
    return fmap


def parse_csv(csv_path: Path, drop_noise: bool
              ) -> tuple[dict[int, list[tuple[int, int, int, int]]], set[int]]:
    """CSV'den (kare başına hayvan kutuları, insan içeren kareler) döndürür."""
    frames: dict[int, list[tuple[int, int, int, int]]] = {}
    human_frames: set[int] = set()
    for line in csv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split(",")
        if len(parts) < 7:
            continue
        try:
            frame = int(parts[0])
            x, y, w, h = (int(float(parts[c])) for c in (2, 3, 4, 5))
            cls = int(float(parts[6]))
        except ValueError:
            continue
        if cls != ANIMAL_CLASS:
            human_frames.add(frame)
            continue
        if w <= 0 or h <= 0:
            continue
        if drop_noise and len(parts) >= 10:
            try:
                if int(float(parts[9])) == 1:
                    continue
            except ValueError:
                pass
        frames.setdefault(frame, []).append((x, y, w, h))
    return frames, human_frames


def to_yolo_lines(boxes: list[tuple[int, int, int, int]], iw: int, ih: int) -> list[str]:
    """Piksel (sol-üst x,y,w,h) -> YOLO '0 xc yc w h' (normalize, kırpılmış)."""
    out: list[str] = []
    for (x, y, w, h) in boxes:
        xc = (x + w / 2) / iw
        yc = (y + h / 2) / ih
        nw = w / iw
        nh = h / ih
        # Görüntü sınırlarına kırp.
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        nw = min(max(nw, 0.0), 1.0)
        nh = min(max(nh, 0.0), 1.0)
        if nw <= 0 or nh <= 0:
            continue
        out.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
    return out


def assign_val(video_id: str, ratio: float, seed: int) -> bool:
    """Train videosunu deterministik olarak val'e ayırır (True = val)."""
    h = hashlib.md5(f"{seed}:{video_id}".encode("utf-8")).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < ratio


def process_part(part_dir: Path, default_split: str, stride: int,
                 val_ratio: float, seed: int, drop_noise: bool, min_box: float,
                 out: Path, counters: dict) -> None:
    """Bir bölümü (TrainReal / TestReal) işler ve çıktı klasörlerine yazar."""
    ann_dir = part_dir / "annotations"
    img_root = part_dir / "images"
    if not ann_dir.is_dir() or not img_root.is_dir():
        print(f"[ATLA] Beklenen alt klasörler yok: {part_dir}")
        return

    for csv_path in sorted(ann_dir.glob("*.csv")):
        video_id = csv_path.stem
        images_dir = img_root / video_id
        if not images_dir.is_dir():
            continue

        # TrainReal videoları train/val'e; TestReal daima test.
        if default_split == "train":
            split = "val" if assign_val(video_id, val_ratio, seed) else "train"
        else:
            split = "test"

        fmap = build_frame_map(images_dir)
        if not fmap:
            continue
        offset = min(fmap)

        # Eğitim ölçeği: video içinde kare boyutu sabittir, ilk kareden oku.
        first = jpeg_size(fmap[offset])
        if first is None:
            counters["okunamayan_gorsel"] += 1
            continue
        scale = TRAIN_IMGSZ / max(first)

        frames, human_frames = parse_csv(csv_path, drop_noise)
        kept_idx = 0  # seyreltme sayacı (yalnız filtreyi geçen kareler üzerinde)
        for frame in sorted(frames):
            if frame in human_frames:
                counters["elenen_insanli"] += 1
                continue
            if min(min(w, h) for (_, _, w, h) in frames[frame]) * scale < min_box:
                counters["elenen_kucuk"] += 1
                continue
            key = frame + offset
            img = fmap.get(key)
            if img is None:
                counters["eslesmeyen_kare"] += 1
                continue
            kept_idx += 1
            if (kept_idx - 1) % stride != 0:
                continue  # seyrelt

            size = jpeg_size(img)
            if size is None:
                counters["okunamayan_gorsel"] += 1
                continue
            iw, ih = size
            lines = to_yolo_lines(frames[frame], iw, ih)
            if not lines:
                continue

            stem = f"{video_id}_{key:010d}"
            dst_img = out / "images" / split / f"{stem}.jpg"
            dst_lbl = out / "labels" / split / f"{stem}.txt"
            shutil.copy2(img, dst_img)
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            counters[split] += 1
            counters["kutu"] += len(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="BIRDSAI -> YOLO (yalnız hayvan)")
    ap.add_argument("--raw", default="data/raw/birdsai-download",
                    help="İndirilen BIRDSAI kök klasörü")
    ap.add_argument("--out", default="data/raw/birdsai",
                    help="YOLO çıktısı (prepare_dataset bunu okur)")
    ap.add_argument("--train-stride", type=int, default=10,
                    help="Train/val için N karede 1 tut (denge için)")
    ap.add_argument("--test-stride", type=int, default=24,
                    help="Test için N karede 1 tut")
    ap.add_argument("--val-ratio", type=float, default=0.15,
                    help="Train VİDEOLARININ val'e ayrılan oranı (video düzeyi)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop-noise", action="store_true",
                    help="CSV 'noise'==1 kutularını atla")
    ap.add_argument("--min-box", type=float, default=15.0,
                    help="Karedeki tüm hayvanların kısa kenarı (640 px ölçeğinde) en az bu kadar olmalı; 0 = filtre yok")
    ap.add_argument("--no-test", action="store_true",
                    help="TestReal'i yazma (proje test setini sabit tutmak için)")
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    if not raw.is_dir():
        print(f"[HATA] BIRDSAI klasörü yok: {raw}")
        return 1

    train_part = raw / "conservation_drones_train_real" / "TrainReal"
    test_part = raw / "conservation_drones_test_real" / "TestReal"
    if not train_part.is_dir() and not test_part.is_dir():
        print(f"[HATA] TrainReal/TestReal bulunamadı: {raw}")
        print("       Beklenen: <raw>/conservation_drones_{train,test}_real/...")
        return 1

    # Çıktıyı sıfırdan üret (önceki çalıştırmadan kalan dosya olmasın).
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("animal\n", encoding="utf-8")

    counters = {s: 0 for s in SPLITS}
    counters.update({"kutu": 0, "eslesmeyen_kare": 0, "okunamayan_gorsel": 0,
                     "elenen_insanli": 0, "elenen_kucuk": 0})

    if train_part.is_dir():
        print(f"[BİLGİ] TrainReal işleniyor (stride={args.train_stride}, min-box={args.min_box}) ...")
        process_part(train_part, "train", args.train_stride,
                     args.val_ratio, args.seed, args.drop_noise, args.min_box,
                     out, counters)
    if test_part.is_dir() and not args.no_test:
        print(f"[BİLGİ] TestReal işleniyor (stride={args.test_stride}, min-box={args.min_box}) ...")
        process_part(test_part, "test", args.test_stride,
                     args.val_ratio, args.seed, args.drop_noise, args.min_box,
                     out, counters)
    elif args.no_test:
        print("[BİLGİ] --no-test: TestReal atlandı (test seti değişmez).")

    print("\n==================== BIRDSAI ÖZET ====================")
    print(f"Görüntü: train={counters['train']}, val={counters['val']}, "
          f"test={counters['test']}")
    print(f"Toplam hayvan kutusu: {counters['kutu']}")
    print(f"Elenen kare (seyreltme öncesi): küçük hayvanlı={counters['elenen_kucuk']}, "
          f"insanlı={counters['elenen_insanli']}")
    if counters["eslesmeyen_kare"]:
        print(f"Eşleşmeyen kare (görsel yok): {counters['eslesmeyen_kare']}")
    if counters["okunamayan_gorsel"]:
        print(f"Okunamayan görsel: {counters['okunamayan_gorsel']}")
    total = sum(counters[s] for s in SPLITS)
    if total == 0:
        print("[UYARI] Hiç örnek üretilmedi — girdi yapısını kontrol edin.")
        return 1
    print(f"\n[OK] {total} görüntü yazıldı: {out}/")
    print("[OK] Sıradaki adım: python training/prepare_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
