"""
YOLO nesne tespit modeli eğitimi — iskelet.

Açık kaynak termal/İHA veri setleriyle transfer learning. Gerçek
eğitim süreci Hafta 7'de doldurulacaktır.

Kullanım (ilerleyen haftalarda):
    python training/train.py --data data/processed/dataset.yaml --epochs 100
"""
from __future__ import annotations

import argparse
import sys

# Windows konsolu (cp1252) Türkçe karakterleri yazamaz; UTF-8'e geç.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO eğitim scripti (iskelet)")
    parser.add_argument("--data", default="data/processed/dataset.yaml",
                        help="Veri seti yapılandırma dosyası (YOLO formatı)")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="Başlangıç ağırlıkları (transfer learning)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    print("[iskelet] Eğitim yapılandırması:")
    print(f"  data   = {args.data}")
    print(f"  model  = {args.model}")
    print(f"  epochs = {args.epochs}")
    print(f"  imgsz  = {args.imgsz}")
    # TODO(Hafta 7):
    #   from ultralytics import YOLO
    #   YOLO(args.model).train(data=args.data, epochs=args.epochs, imgsz=args.imgsz)
    print("[iskelet] Gerçek eğitim Hafta 7'de etkinleştirilecek.")


if __name__ == "__main__":
    main()
