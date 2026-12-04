"""Kapalı Ağ Görüntü Asistanı - Backend uygulaması."""
import os

# Ultralytics'in çevrimiçi denetimlerini ve otomatik paket kurulumunu kapat:
# sistem kapalı ağda çalışır, çalışma anında dış ağa çıkılmaz.
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "0")
os.environ.setdefault("YOLO_VERBOSE", "0")

__version__ = "0.2.0"
