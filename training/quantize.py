"""
Model sıkıştırma (quantization) — iskelet.

Eğitilen modeli ONNX'e dönüştürür ve INT8 post-training quantization
uygular; doğruluk/gecikme ödünleşimini ölçer. Hafta 10'da doldurulacaktır.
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
    parser = argparse.ArgumentParser(description="Model quantization (iskelet)")
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--format", default="onnx", choices=["onnx", "engine"])
    parser.add_argument("--int8", action="store_true", help="INT8 quantization")
    args = parser.parse_args()

    print(f"[iskelet] Kaynak model : {args.weights}")
    print(f"[iskelet] Hedef format : {args.format} (int8={args.int8})")
    # TODO(Hafta 10):
    #   from ultralytics import YOLO
    #   YOLO(args.weights).export(format=args.format, int8=args.int8)
    print("[iskelet] Gerçek quantization Hafta 10'da etkinleştirilecek.")


if __name__ == "__main__":
    main()
