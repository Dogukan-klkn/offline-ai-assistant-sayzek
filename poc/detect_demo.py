"""
HAFTA 5 — Kavram İspatı (Proof of Concept)

Önceden eğitilmiş (pretrained) bir YOLO modelini örnek görüntüler üzerinde
çalıştırır; tespitleri çizip kaydeder ve özet döker. Amaç, uçtan uca tespit
hattının çalıştığını göstermektir (model eğitimi Hafta 7'de yapılacaktır).

Kurulum:
    pip install ultralytics opencv-python

Kullanım:
    # Varsayılan: poc/samples/ içindeki tüm görüntüler
    python poc/detect_demo.py

    # Tek görüntü veya farklı klasör:
    python poc/detect_demo.py --source yol/goruntu.jpg
    python poc/detect_demo.py --source data/samples --model yolov8n.pt

Çıktı:
    poc/outputs/ klasörüne anotasyonlu görüntüler + terminalde tespit özeti.

Not: Pretrained YOLO, COCO sınıflarıyla gelir (person, car, truck, dog ...).
Projenin kendi sınıfları (insan, hayvan, araç, silah, teçhizat) Hafta 7'de
yeniden eğitimle kazanılacaktır. Bu PoC yalnızca hattın çalıştığını gösterir.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Windows konsolu (cp1252) Türkçe karakterleri yazamaz; UTF-8'e geç.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(source: Path) -> list[Path]:
    """Kaynak bir dosya ise onu, klasör ise içindeki görüntüleri döndürür."""
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Pretrained YOLO PoC demosu")
    parser.add_argument("--source", default="poc/samples",
                        help="Görüntü dosyası veya klasörü (varsayılan: poc/samples)")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="Pretrained model (ilk çalıştırmada indirilir)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Minimum güven eşiği")
    parser.add_argument("--out", default="poc/outputs",
                        help="Çıktı klasörü")
    args = parser.parse_args()

    # Bağımlılık kontrolü — anlaşılır hata mesajı.
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[HATA] 'ultralytics' kurulu değil. Kurmak için:")
        print("       pip install ultralytics opencv-python")
        return 1

    source = Path(args.source)
    images = find_images(source)
    if not images:
        print(f"[UYARI] '{source}' içinde görüntü bulunamadı.")
        print("        poc/samples/ klasörüne örnek görüntü ekleyin veya")
        print("        --source ile bir görüntü/klasör belirtin.")
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[BİLGİ] Model yükleniyor: {args.model}")
    model = YOLO(args.model)  # yoksa ilk çalıştırmada indirilir (tek seferlik)

    total = 0
    print(f"[BİLGİ] {len(images)} görüntü işlenecek (conf >= {args.conf})\n")
    for img_path in images:
        results = model.predict(source=str(img_path), conf=args.conf, verbose=False)
        r = results[0]
        names = r.names
        # Tespit özetini say.
        counts: dict[str, int] = {}
        for c in r.boxes.cls.tolist():
            label = names[int(c)]
            counts[label] = counts.get(label, 0) + 1
        total += len(r.boxes)

        # Anotasyonlu görüntüyü kaydet.
        out_path = out_dir / f"{img_path.stem}_annotated.jpg"
        r.save(filename=str(out_path))

        summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "tespit yok"
        print(f"  • {img_path.name:30s} → {summary}")
        print(f"    kaydedildi: {out_path}")

    print(f"\n[ÖZET] Toplam {total} nesne tespit edildi. Çıktılar: {out_dir}/")
    print("[OK] PoC başarıyla çalıştı — tespit hattı ayakta.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
