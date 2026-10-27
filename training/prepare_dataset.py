"""
HAFTA 6 — Veri seti derleme, sınıf eşleştirme ve bölme hattı.

Açık kaynak termal/İHA veri setlerini (YOLO formatında) projenin 5 sınıflı
şemasına (insan, hayvan, araç, silah, teçhizat) eşler, birleştirir ve
train/val/test olarak böler. Çıktı Ultralytics YOLO ile doğrudan eğitilebilir.

Beklenen GİRDİ yapısı (her kaynak set kendi klasöründe):
    data/raw/<set_adi>/
        images/          -> .jpg/.png görüntüler
        labels/          -> YOLO .txt etiketleri (class cx cy w h, normalize)
        classes.txt      -> kaynak sınıf adları (satır başına bir ad, sıralı)

ÇIKTI yapısı:
    data/processed/
        train/images, train/labels
        val/images,   val/labels
        test/images,  test/labels

Kullanım (repo kökünden):
    python training/prepare_dataset.py
    python training/prepare_dataset.py --raw data/raw --out data/processed \
        --config configs/class_mapping.yaml --val 0.15 --test 0.15 --seed 42

Not: Gerçek görüntü/etiket dosyaları git dışıdır (.gitignore). Bu script,
veri setini yeniden üretilebilir kılan hattı sağlar.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(path: Path) -> tuple[list[str], dict[str, str]]:
    """class_mapping.yaml dosyasını okur: (proje sınıfları, etiket haritası)."""
    try:
        import yaml
    except ImportError:
        print("[HATA] PyYAML gerekli: pip install pyyaml")
        raise
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    classes = [c.strip() for c in cfg["project_classes"]]
    label_map = {str(k).lower(): str(v) for k, v in cfg["label_map"].items()}
    return classes, label_map


def split_for(name: str, val: float, test: float, seed: int) -> str:
    """Dosya adını deterministik olarak train/val/test'e atar (seed'e bağlı)."""
    h = hashlib.md5(f"{seed}:{name}".encode("utf-8")).hexdigest()
    r = int(h[:8], 16) / 0xFFFFFFFF  # [0,1)
    if r < test:
        return "test"
    if r < test + val:
        return "val"
    return "train"


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Veri seti hazırlama hattı")
    ap.add_argument("--raw", default="data/raw", help="Ham veri setleri kök dizini")
    ap.add_argument("--out", default="data/processed", help="Çıktı dizini")
    ap.add_argument("--config", default="configs/class_mapping.yaml")
    ap.add_argument("--val", type=float, default=0.15, help="Doğrulama oranı")
    ap.add_argument("--test", type=float, default=0.15, help="Test oranı")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    if not raw.is_dir():
        print(f"[HATA] Ham veri dizini yok: {raw}")
        print("       Açık kaynak setleri data/raw/<set_adi>/ altına yerleştirin.")
        return 1

    classes, label_map = load_config(Path(args.config))
    class_index = {c: i for i, c in enumerate(classes)}
    print(f"[BİLGİ] Proje sınıfları: {classes}")

    # Çıktı klasörlerini hazırla.
    for split in ("train", "val", "test"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)

    datasets = [d for d in sorted(raw.iterdir()) if d.is_dir()]
    if not datasets:
        print(f"[UYARI] {raw} içinde veri seti klasörü bulunamadı.")
        return 1

    # Sayaçlar.
    per_split = {"train": 0, "val": 0, "test": 0}
    per_class = {c: 0 for c in classes}
    skipped_labels: dict[str, int] = {}

    for ds in datasets:
        images_dir, labels_dir = ds / "images", ds / "labels"
        classes_file = ds / "classes.txt"
        if not (images_dir.is_dir() and labels_dir.is_dir() and classes_file.exists()):
            print(f"[ATLA] {ds.name}: beklenen yapı (images/, labels/, classes.txt) yok.")
            continue

        src_names = [ln.strip() for ln in classes_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"[BİLGİ] {ds.name}: {len(src_names)} kaynak sınıf okundu.")

        for label_file in sorted(labels_dir.glob("*.txt")):
            img = find_image(images_dir, label_file.stem)
            if img is None:
                continue  # etiketi olup görüntüsü olmayanı atla

            new_lines: list[str] = []
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                src_idx = int(float(parts[0]))
                if src_idx >= len(src_names):
                    continue
                src_name = src_names[src_idx].lower()
                proj_class = label_map.get(src_name)
                if proj_class is None:
                    skipped_labels[src_name] = skipped_labels.get(src_name, 0) + 1
                    continue
                new_idx = class_index[proj_class]
                new_lines.append(f"{new_idx} {' '.join(parts[1:5])}")
                per_class[proj_class] += 1

            if not new_lines:
                continue  # eşleşen nesne yoksa görüntüyü dahil etme

            split = split_for(f"{ds.name}/{img.name}", args.val, args.test, args.seed)
            dst_name = f"{ds.name}__{img.name}"  # setler arası ad çakışmasını önle
            shutil.copy2(img, out / split / "images" / dst_name)
            (out / split / "labels" / f"{ds.name}__{label_file.stem}.txt").write_text(
                "\n".join(new_lines) + "\n", encoding="utf-8"
            )
            per_split[split] += 1

    # Özet.
    print("\n==================== ÖZET ====================")
    print(f"Görüntü dağılımı : train={per_split['train']}, "
          f"val={per_split['val']}, test={per_split['test']}")
    print("Sınıf başına nesne sayısı:")
    for c in classes:
        print(f"  - {c:10s}: {per_class[c]}")
    if skipped_labels:
        print("Eşlenmeyen (atlanan) kaynak etiketleri:")
        for name, n in sorted(skipped_labels.items(), key=lambda x: -x[1]):
            print(f"  - {name}: {n}  (gerekiyorsa configs/class_mapping.yaml'a ekleyin)")
    total = sum(per_split.values())
    if total == 0:
        print("[UYARI] Hiç örnek üretilmedi. Girdi yapısını ve sınıf haritasını kontrol edin.")
        return 1
    print(f"\n[OK] Toplam {total} görüntü işlendi. Çıktı: {out}/")
    print("[OK] Eğitime hazır veri seti üretildi. Eğitim: training/train.py (Hafta 7)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
