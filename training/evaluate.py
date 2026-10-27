"""
Model değerlendirme — iskelet.

Eğitilen modeli mAP, precision/recall ve karışıklık matrisi ile
değerlendirir. Gerçek değerlendirme Hafta 8'de doldurulacaktır.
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
    parser = argparse.ArgumentParser(description="Model değerlendirme (iskelet)")
    parser.add_argument("--weights", required=False, default="models/best.pt")
    parser.add_argument("--data", default="data/processed/dataset.yaml")
    args = parser.parse_args()

    print(f"[iskelet] Değerlendirilecek model: {args.weights}")
    # TODO(Hafta 8):
    #   from ultralytics import YOLO
    #   metrics = YOLO(args.weights).val(data=args.data)
    #   print(metrics.box.map, metrics.box.map50)
    print("[iskelet] Gerçek değerlendirme Hafta 8'de etkinleştirilecek.")


if __name__ == "__main__":
    main()
