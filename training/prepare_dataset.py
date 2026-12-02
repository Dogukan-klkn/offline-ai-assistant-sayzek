"""
HAFTA 6 — Veri seti derleme, sınıf eşleştirme ve bölme hattı.

Açık kaynak termal/İHA veri setlerini (YOLO formatında) projenin 5 sınıflı
şemasına (insan, hayvan, araç, silah, teçhizat) eşler, birleştirir ve
train/val/test olarak düzenler. Çıktı Ultralytics YOLO ile doğrudan eğitilebilir.

İki GİRDİ düzeni desteklenir (her kaynak set kendi klasöründe, data/raw/<set>/):

  1) Önceden bölünmüş düzen (örn. HIT-UAV):
        images/{train,val,test}/   labels/{train,val,test}/
        dataset.yaml (names) veya classes.txt
     -> Mevcut train/val/test bölmesi KORUNUR.

  2) Düz (flat) düzen:
        images/   labels/   classes.txt
     -> Deterministik olarak train/val/test'e BÖLÜNÜR.

ÇIKTI:
    data/processed/{train,val,test}/{images,labels}
    data/processed/MANIFEST.json   kaynak/bölme bazında sayılar + test parmak izi

Çıktı klasörü HER ÇALIŞTIRMADA TEMİZLENİR: data/raw'dan çıkarılan ya da
--exclude ile dışlanan bir kaynağın eski dosyaları geride kalmaz.

Dosya adları '<kaynak>__<ad>' biçimindedir; kaynak filtresi (ör. Colab'da
ablasyon) dosya adıyla yapılabilir.

Kullanım (repo kökünden):
    python training/prepare_dataset.py
    python training/prepare_dataset.py --exclude birdsai
    python training/prepare_dataset.py --raw data/raw --out data/processed \
        --config configs/class_mapping.yaml --val 0.15 --test 0.15 --seed 42

Not: Gerçek görüntü/etiket dosyaları git dışıdır (.gitignore).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def load_config(path: Path) -> tuple[list[str], dict[str, str]]:
    """class_mapping.yaml: (proje sınıfları, etiket haritası)."""
    import yaml
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    classes = [str(c).strip() for c in cfg["project_classes"]]
    label_map = {str(k).lower(): str(v) for k, v in cfg["label_map"].items()}
    return classes, label_map


def source_class_names(ds: Path) -> list[str] | None:
    """Kaynak setin sınıf adlarını classes.txt ya da dataset.yaml'dan okur."""
    classes_file = ds / "classes.txt"
    if classes_file.exists():
        return [ln.strip() for ln in classes_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for yml in ("dataset.yaml", "data.yaml"):
        p = ds / yml
        if p.exists():
            import yaml
            names = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("names")
            if isinstance(names, dict):
                return [names[k] for k in sorted(names, key=lambda x: int(x))]
            if isinstance(names, list):
                return list(names)
    return None


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def split_for(name: str, val: float, test: float, seed: int) -> str:
    """Dosya adını deterministik olarak train/val/test'e atar."""
    h = hashlib.md5(f"{seed}:{name}".encode("utf-8")).hexdigest()
    r = int(h[:8], 16) / 0xFFFFFFFF
    if r < test:
        return "test"
    if r < test + val:
        return "val"
    return "train"


def remap_label(text: str, src_names: list[str], label_map: dict[str, str],
                class_index: dict[str, int], per_class: dict[str, int],
                skipped: dict[str, int]) -> list[str]:
    """Bir etiket dosyasının satırlarını proje sınıf indekslerine çevirir."""
    out: list[str] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        src_idx = int(float(parts[0]))
        if src_idx >= len(src_names):
            continue
        src_name = src_names[src_idx].lower()
        proj = label_map.get(src_name)
        if proj is None:
            skipped[src_name] = skipped.get(src_name, 0) + 1
            continue
        out.append(f"{class_index[proj]} {' '.join(parts[1:5])}")
        per_class[proj] += 1
    return out


def write_sample(img: Path, new_lines: list[str], out: Path, split: str,
                 ds_name: str, stem: str) -> None:
    dst_img = out / split / "images" / f"{ds_name}__{img.name}"
    dst_lbl = out / split / "labels" / f"{ds_name}__{stem}.txt"
    shutil.copy2(img, dst_img)
    dst_lbl.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def split_fingerprint(split_dir: Path) -> str:
    """Bir bölmenin parmak izi: sıralı dosya adları + etiket içerikleri (md5)."""
    h = hashlib.md5()
    for lf in sorted((split_dir / "labels").glob("*.txt")):
        h.update(lf.name.encode("utf-8"))
        h.update(lf.read_bytes())
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def write_manifest(out: Path, classes: list[str], args, sources: list[str],
                   counts: dict, per_class_split: dict) -> dict:
    manifest = {
        "olusturma": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "siniflar": classes,
        "kaynaklar": sources,
        "dislanan": args.exclude,
        "goruntu": counts,                       # {kaynak: {bölme: n}}
        "nesne": per_class_split,                # {bölme: {sınıf: n}}
        "parmak_izi": {s: split_fingerprint(out / s) for s in SPLITS},
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Veri seti hazırlama hattı")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--config", default="configs/class_mapping.yaml")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="Dışlanacak kaynak klasör adları (ör. birdsai)")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    if not raw.is_dir():
        print(f"[HATA] Ham veri dizini yok: {raw}")
        return 1

    try:
        classes, label_map = load_config(Path(args.config))
    except ImportError:
        print("[HATA] PyYAML gerekli: pip install pyyaml")
        return 1
    class_index = {c: i for i, c in enumerate(classes)}
    print(f"[BİLGİ] Proje sınıfları: {classes}")

    if raw.resolve() in out.resolve().parents or raw.resolve() == out.resolve():
        print(f"[HATA] Çıktı ({out}) ham veri ({raw}) içinde olamaz.")
        return 1
    # Eski çıktıyı temizle (yalnız bölme klasörleri + manifest).
    for split in SPLITS:
        shutil.rmtree(out / split, ignore_errors=True)
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
    (out / "MANIFEST.json").unlink(missing_ok=True)

    datasets = [d for d in sorted(raw.iterdir()) if d.is_dir()]
    if not datasets:
        print(f"[UYARI] {raw} içinde veri seti klasörü yok.")
        return 1
    unknown = set(args.exclude) - {d.name for d in datasets}
    if unknown:
        print(f"[UYARI] --exclude ile verilen ama bulunmayan kaynak: {sorted(unknown)}")

    per_split = {s: 0 for s in SPLITS}
    per_class = {c: 0 for c in classes}
    skipped: dict[str, int] = {}
    counts: dict[str, dict[str, int]] = {}
    used_sources: list[str] = []

    for ds in datasets:
        if ds.name in args.exclude:
            print(f"[DIŞLA] {ds.name}: --exclude ile dışlandı.")
            continue
        src_names = source_class_names(ds)
        if src_names is None:
            print(f"[ATLA] {ds.name}: classes.txt / dataset.yaml (names) bulunamadı.")
            continue
        used_sources.append(ds.name)
        counts[ds.name] = {s: 0 for s in SPLITS}

        presplit = all((ds / "images" / s).is_dir() for s in SPLITS)
        mode = "önceden bölünmüş" if presplit else "düz (yeniden bölünecek)"
        print(f"[BİLGİ] {ds.name}: {len(src_names)} kaynak sınıf, düzen: {mode}.")

        if presplit:
            # Mevcut train/val/test bölmesini koru.
            for split in SPLITS:
                labels_dir = ds / "labels" / split
                images_dir = ds / "images" / split
                if not labels_dir.is_dir():
                    continue
                for lf in sorted(labels_dir.glob("*.txt")):
                    img = find_image(images_dir, lf.stem)
                    if img is None:
                        continue
                    new_lines = remap_label(lf.read_text(encoding="utf-8"),
                                            src_names, label_map, class_index,
                                            per_class, skipped)
                    if not new_lines:
                        continue
                    write_sample(img, new_lines, out, split, ds.name, lf.stem)
                    per_split[split] += 1
                    counts[ds.name][split] += 1
        else:
            # Düz düzen: deterministik böl.
            labels_dir, images_dir = ds / "labels", ds / "images"
            if not (labels_dir.is_dir() and images_dir.is_dir()):
                print(f"[ATLA] {ds.name}: images/ ve labels/ bulunamadı.")
                continue
            for lf in sorted(labels_dir.glob("*.txt")):
                img = find_image(images_dir, lf.stem)
                if img is None:
                    continue
                new_lines = remap_label(lf.read_text(encoding="utf-8"),
                                        src_names, label_map, class_index,
                                        per_class, skipped)
                if not new_lines:
                    continue
                split = split_for(f"{ds.name}/{img.name}", args.val, args.test, args.seed)
                write_sample(img, new_lines, out, split, ds.name, lf.stem)
                per_split[split] += 1
                counts[ds.name][split] += 1

    # Bölme × sınıf nesne sayıları (manifest için, yazılan etiketlerden).
    per_class_split = {}
    for s in SPLITS:
        c_count = {c: 0 for c in classes}
        for lf in (out / s / "labels").glob("*.txt"):
            for ln in lf.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    c_count[classes[int(ln.split()[0])]] += 1
        per_class_split[s] = c_count

    # Özet.
    print("\n==================== ÖZET ====================")
    print(f"Görüntü dağılımı : train={per_split['train']}, "
          f"val={per_split['val']}, test={per_split['test']}")
    print("Kaynak bazında (train / val / test):")
    for name, c in counts.items():
        print(f"  - {name:12s}: {c['train']:5d} / {c['val']:4d} / {c['test']:4d}")
    print("Sınıf başına nesne sayısı (train / val / test):")
    for c in classes:
        print(f"  - {c:10s}: {per_class_split['train'][c]:6d} / "
              f"{per_class_split['val'][c]:5d} / {per_class_split['test'][c]:5d}")
    if skipped:
        print("Eşlenmeyen (atlanan) kaynak etiketleri:")
        for name, n in sorted(skipped.items(), key=lambda x: -x[1]):
            print(f"  - {name}: {n}")
    total = sum(per_split.values())
    if total == 0:
        print("[UYARI] Hiç örnek üretilmedi. Girdi yapısını/sınıf haritasını kontrol edin.")
        return 1
    manifest = write_manifest(out, classes, args, used_sources, counts, per_class_split)
    print(f"\nTest parmak izi: {manifest['parmak_izi']['test']}")
    print(f"[OK] Toplam {total} görüntü işlendi. Çıktı: {out}/  (+ MANIFEST.json)")
    print("[OK] Eğitime hazır veri seti üretildi. Eğitim: training/train.py (Hafta 7)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
