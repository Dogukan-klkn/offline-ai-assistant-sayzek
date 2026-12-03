"""
HAFTA 7 — YOLO nesne tespit modeli eğitimi.

Açık kaynak termal/İHA veri setleriyle (Hafta 6'da hazırlanan) transfer
learning yaparak projenin 5 sınıfını (insan, hayvan, araç, silah, teçhizat)
tespit eden modeli eğitir. Augmentation ayarları configs/augmentation.yaml'dan
okunur. En iyi ağırlıklar models/best.pt olarak kaydedilir.

Kurulum:
    pip install ultralytics pyyaml

Kullanım (repo kökünden):
    python training/train.py                       # varsayılanlarla
    python training/train.py --epochs 100 --batch 16 --device 0
    python training/train.py --model yolov8s.pt --imgsz 640

Gereksinim: Eğitim verisi (data/processed, Hafta 6) ve tercihen CUDA'lı GPU.
Ağırlık dosyaları (.pt) git dışıdır (.gitignore).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
AUG_KEYS = {
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
    "perspective", "flipud", "fliplr", "mosaic", "mixup", "copy_paste",
}


def load_augmentation(path: Path) -> dict:
    """configs/augmentation.yaml içinden geçerli augmentation anahtarlarını okur."""
    if not path.exists():
        print(f"[UYARI] Augmentation dosyası yok: {path} — varsayılanlar kullanılacak.")
        return {}
    try:
        import yaml
    except ImportError:
        print("[UYARI] PyYAML yok; augmentation ayarları atlanıyor (pip install pyyaml).")
        return {}
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    aug = {k: v for k, v in cfg.items() if k in AUG_KEYS}
    print(f"[BİLGİ] Augmentation ayarları yüklendi: {len(aug)} parametre.")
    return aug


def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO nesne tespit eğitimi")
    ap.add_argument("--data", default="configs/dataset.yaml",
                    help="Veri seti yapılandırması (YOLO formatı)")
    ap.add_argument("--model", default="yolov8n.pt",
                    help="Başlangıç ağırlıkları (transfer learning)")
    ap.add_argument("--aug-config", default="configs/augmentation.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="-1 = otomatik")
    ap.add_argument("--device", default=None,
                    help="GPU id ('0'), 'cpu' veya boş (otomatik seçim)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=30,
                    help="Erken durdurma sabrı (epoch)")
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="Eğitim verisinin kullanılacak oranı (hızlı test için <1.0)")
    ap.add_argument("--project", default=None,
                    help="Çıktı klasörü (boş = ultralytics varsayılanı runs/detect)")
    ap.add_argument("--name", default="gorsel_asistan")
    ap.add_argument("--seed", type=int, default=0,
                    help="Rastgelelik tohumu (aynı deneyi farklı tohumla tekrarlamak için)")
    ap.add_argument("--resume", action="store_true",
                    help="--model ile verilen last.pt'den devam et (diğer ayarlar checkpoint'ten)")
    args = ap.parse_args()

    # Bağımlılık kontrolü.
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[HATA] 'ultralytics' kurulu değil. Kurmak için:")
        print("       pip install ultralytics pyyaml")
        return 1

    # Ultralytics, veri yollarını global 'datasets_dir' ayarına göre çözer.
    # Proje köküne sabitleyerek dataset.yaml'daki göreli 'path: data/processed'
    # ifadesinin bu projeye göre çözülmesini sağla (taşınabilir kalır).
    try:
        from ultralytics import settings as ul_settings
        if ul_settings.get("datasets_dir") != str(ROOT):
            ul_settings.update({"datasets_dir": str(ROOT)})
            print(f"[BİLGİ] Ultralytics veri kök dizini ayarlandı: {ROOT}")
    except Exception:
        pass

    model = YOLO(args.model)

    if args.resume:
        # Bitmiş eğitimin last.pt'sinde optimizer durumu silinir; Ultralytics
        # bu durumda uyarıp coco8 ile SIFIRDAN eğitime başlar. Önce kontrol et.
        import torch
        ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
        if ckpt.get("optimizer") is None or ckpt.get("epoch", -1) < 0:
            print(f"[HATA] {args.model} devam ettirilebilir değil: bu eğitim zaten bitmiş.")
            print("       Yeni deney için --resume kullanmayın (Colab: 3. hücrede yeni RUN_NAME, sonra 5. hücre).")
            return 1
        # Devam ederken TÜM ayarlar checkpoint'ten gelir. Betiğin varsayılanlarını
        # (data, batch, patience...) göndermek checkpoint değerlerini ezer.
        print(f"\n[BİLGİ] Eğitime devam ediliyor: {args.model} (ayarlar checkpoint'ten)\n")
        model.train(resume=True, device=args.device)
        return copy_best(model)

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[HATA] Veri yapılandırması bulunamadı: {data_path}")
        print("       Önce Hafta 6 hattını çalıştırın: python training/prepare_dataset.py")
        return 1

    aug = load_augmentation(Path(args.aug_config))

    print("\n[BİLGİ] Eğitim başlıyor:")
    print(f"  model   = {args.model}")
    print(f"  data    = {args.data}")
    print(f"  epochs  = {args.epochs}, imgsz = {args.imgsz}, batch = {args.batch}")
    print(f"  seed    = {args.seed}, device = {args.device or 'otomatik'}\n")

    train_kwargs = dict(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        fraction=args.fraction,
        name=args.name,
        seed=args.seed,
        **aug,
    )
    if args.project:
        train_kwargs["project"] = args.project

    model.train(**train_kwargs)
    return copy_best(model)


def copy_best(model) -> int:
    # En iyi ağırlıkları models/best.pt olarak kopyala.
    # save_dir'i trainer'dan al (project=None olsa bile güvenilir).
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if best.exists():
        models_dir = ROOT / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        dst = models_dir / "best.pt"
        shutil.copy2(best, dst)
        print(f"\n[OK] En iyi model kaydedildi: {dst}")
    else:
        print(f"\n[UYARI] best.pt bulunamadı: {best}")

    print("[OK] Eğitim tamamlandı. Değerlendirme: python training/evaluate.py (Hafta 8)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
