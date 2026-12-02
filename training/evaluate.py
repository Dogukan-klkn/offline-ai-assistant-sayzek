"""
HAFTA 8 — Eğitilen YOLO modelinin değerlendirilmesi.

models/best.pt ağırlıklarını, eğitimde HİÇ görülmemiş test bölümünde
(data/processed/test) ölçer: mAP50, mAP50-95, precision/recall (genel ve
sınıf bazında) ile karışıklık matrisi ve PR/F1 eğrileri üretir.

Kullanım (repo kökünden):
    python training/evaluate.py                        # test setinde, varsayılan ağırlık
    python training/evaluate.py --split val            # doğrulama setinde
    python training/evaluate.py --weights models/best.pt --device 0

Çıktılar runs/detect/<name>/ altına kaydedilir (confusion_matrix.png vb.).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Windows konsolu (cp1252) Türkçe karakterleri yazamaz; UTF-8'e geç.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO model değerlendirme (Hafta 8)")
    ap.add_argument("--weights", default="models/best.pt",
                    help="Değerlendirilecek model ağırlıkları")
    ap.add_argument("--data", default="configs/dataset.yaml",
                    help="Veri seti yapılandırması (YOLO formatı)")
    ap.add_argument("--split", default="test", choices=["test", "val", "train"],
                    help="Değerlendirilecek bölüm (varsayılan: test)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default=None,
                    help="GPU id ('0'), 'cpu' veya boş (otomatik seçim)")
    ap.add_argument("--conf", type=float, default=0.001,
                    help="mAP için güven eşiği (değerlendirme standardı: düşük)")
    ap.add_argument("--iou", type=float, default=0.6,
                    help="NMS IoU eşiği")
    ap.add_argument("--name", default="degerlendirme",
                    help="Çıktı klasörü adı (runs/detect altında)")
    ap.add_argument("--project", default=None,
                    help="Çıktı üst klasörü (boş = runs/detect); Colab'da Drive yolu")
    args = ap.parse_args()

    # Bağımlılık kontrolü.
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[HATA] 'ultralytics' kurulu değil. Kurmak için:")
        print("       pip install ultralytics")
        return 1

    # Ağırlık ve veri yapılandırması var mı?
    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"[HATA] Model ağırlıkları bulunamadı: {weights_path}")
        print("       Önce Hafta 7 eğitimini çalıştırın: python training/train.py")
        return 1

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[HATA] Veri yapılandırması bulunamadı: {data_path}")
        return 1

    # Ultralytics veri yollarını global 'datasets_dir' ayarına göre çözer;
    # train.py ile tutarlı biçimde proje köküne sabitle (taşınabilir kalır).
    try:
        from ultralytics import settings as ul_settings
        if ul_settings.get("datasets_dir") != str(ROOT):
            ul_settings.update({"datasets_dir": str(ROOT)})
            print(f"[BİLGİ] Ultralytics veri kök dizini ayarlandı: {ROOT}")
    except Exception:
        pass

    print("\n[BİLGİ] Değerlendirme başlıyor:")
    print(f"  weights = {args.weights}")
    print(f"  data    = {args.data}")
    print(f"  split   = {args.split}, imgsz = {args.imgsz}, batch = {args.batch}")
    print(f"  device  = {args.device or 'otomatik'}\n")

    model = YOLO(str(weights_path))
    val_kwargs = dict(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        plots=True,          # karışıklık matrisi + PR/F1 eğrileri
        name=args.name,
    )
    if args.project:
        val_kwargs["project"] = args.project
    metrics = model.val(**val_kwargs)

    # --- Özet tablo: genel + sınıf bazında -------------------------------
    box = metrics.box
    names = model.names  # {indeks: ad}

    print("\n" + "=" * 62)
    print(f"  DEĞERLENDİRME SONUÇLARI  ({args.split} bölümü)")
    print("=" * 62)
    print(f"  {'Sınıf':<14}{'P':>8}{'R':>8}{'mAP50':>10}{'mAP50-95':>12}")
    print("-" * 62)
    print(f"  {'GENEL':<14}{box.mp:>8.3f}{box.mr:>8.3f}"
          f"{box.map50:>10.3f}{box.map:>12.3f}")

    result = {"weights": str(weights_path), "data": str(data_path), "split": args.split,
              "imgsz": args.imgsz,
              "GENEL": {"P": box.mp, "R": box.mr, "mAP50": box.map50, "mAP50-95": box.map}}
    # Sınıf bazında (yalnızca test setinde örneği bulunan sınıflar).
    try:
        for i, class_idx in enumerate(box.ap_class_index):
            name = names.get(int(class_idx), str(class_idx))
            p, r, ap50, ap = box.class_result(i)
            print(f"  {name:<14}{p:>8.3f}{r:>8.3f}{ap50:>10.3f}{ap:>12.3f}")
            result[name] = {"P": p, "R": r, "mAP50": ap50, "mAP50-95": ap}
    except Exception as exc:  # metrik API'si sürümle değişirse çökmesin
        print(f"  [UYARI] Sınıf bazında döküm alınamadı: {exc}")

    print("=" * 62)
    out_json = Path(metrics.save_dir) / "sonuclar.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float),
                        encoding="utf-8")
    print(f"\n[OK] Sonuç tablosu: {out_json}")
    print(f"[OK] Grafikler kaydedildi: {metrics.save_dir}")
    print("     (confusion_matrix.png, BoxPR_curve.png, BoxF1_curve.png ...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
