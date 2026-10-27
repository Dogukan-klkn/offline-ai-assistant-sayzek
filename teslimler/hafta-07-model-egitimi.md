# HAFTA 7 — Nesne Tespit Modelinin (YOLO) Eğitimi

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 7
**Çıktı:** Eğitilmiş nesne tespit modeli (eğitim hattı)
**Tarih:** 2026-10-27
**Branch:** `hafta-07-model-egitimi`

---

## 1. Amaç

Hafta 6'da hazırlanan veri setiyle, projenin 5 sınıfını (insan, hayvan, araç, silah, teçhizat) tespit eden YOLO modelini **transfer learning** ile eğitmek. Eğitim; veri ve augmentation yapılandırmalarını okuyan, cihaz seçimi yapan ve en iyi modeli kaydeden tam çalışır bir hat olarak kuruldu.

> **Temiz repo ilkesi:** Eğitilen ağırlık dosyaları (`.pt`, ~6 MB+) ve eğitim çıktı klasörü (`runs/`) `.gitignore` ile dışlanmıştır. Depoya yalnızca **eğitim scripti ve yapılandırmalar** girer; modeli herkes kendi makinesinde üretebilir.

---

## 2. Geliştirilen Hat (`training/train.py`)

**Özellikler:**
- Başlangıç ağırlıklarından (`yolov8n.pt`) **transfer learning**.
- `configs/dataset.yaml` (veri) ve `configs/augmentation.yaml` (zenginleştirme) otomatik okunur.
- Cihaz seçimi: `--device 0` (GPU), `cpu` veya otomatik.
- Ayarlanabilir: `--epochs`, `--imgsz`, `--batch`, `--patience` (erken durdurma), `--resume`.
- Ultralytics **veri kök dizinini proje köküne sabitler** (yol çözümleme sorununu önler).
- Eğitim sonunda **en iyi ağırlıklar** `models/best.pt` olarak kaydedilir.
- Bağımlılık yoksa anlaşılır kurulum mesajı verir.

**Çalıştırma** (repo kökünden):
```bash
pip install ultralytics pyyaml
# Önce veri (Hafta 6):
python training/prepare_dataset.py
# Sonra eğitim:
python training/train.py --epochs 100 --batch 16 --device 0
```

## 3. Eğitim Yapılandırması

| Parametre | Değer / Not |
|-----------|-------------|
| Mimari | YOLOv8 (varsayılan `yolov8n`, `--model` ile değiştirilebilir) |
| Yöntem | Transfer learning (önceden eğitilmiş ağırlıklardan) |
| Girdi boyutu | 640 (varsayılan) |
| Augmentation | `configs/augmentation.yaml` (mosaic, mixup, copy_paste, hsv, flip…) |
| Erken durdurma | `patience=30` epoch |
| Çıktı | `models/best.pt` + `runs/detect/<name>` (metrikler, grafikler) |

## 4. Doğrulama (Gerçek Eğitim Testi)

Hat, **gerçek bir eğitim turuyla uçtan uca test edilmiştir** (sentetik ama geçerli bir YOLO veri setiyle, 1 epoch, CPU):

| Kontrol | Sonuç |
|---------|-------|
| `train.py` sözdizimi (`py_compile`) | Geçti |
| Veri + augmentation yapılandırmasının okunması | 13 augmentation parametresi yüklendi |
| Ultralytics eğitim motorunun başlaması | Başladı (train/val tarandı: 6/2 görüntü) |
| 1 epoch eğitim + doğrulama | Tamamlandı |
| En iyi modelin `models/best.pt`'ye kaydı | Başarılı (6.4 MB) |
| Yol çözümleme düzeltmesi (datasets_dir) | Doğrulandı |

> Not: Doğrulama, hattın çalıştığını kanıtlamak için küçük sentetik veriyle yapılmıştır; üretilen model **atılmıştır** (anlamlı değildir). Gerçek eğitim, indirilmiş termal/İHA veri setiyle ve tercihen CUDA'lı GPU ile öğrenci makinesinde yapılacaktır. Gerçek doğruluk metrikleri (mAP, precision/recall) **Hafta 8**'de raporlanacaktır.

## 5. Donanım Notu

- **GPU (önerilen):** `--device 0` ile CUDA; eğitim saatler yerine dakikalar sürer.
- **CPU:** Çalışır ancak yavaştır; yalnızca küçük denemeler için uygundur.
- Model `.pt` ve ONNX çıktıları git dışıdır; dağıtım/sıkıştırma Hafta 10'da ele alınacaktır.

---

## 6. Sonraki Adım (Hafta 8)

Eğitilen model `training/evaluate.py` ile değerlendirilecek: mAP@0.5, mAP@0.5:0.95, sınıf bazlı precision/recall ve karışıklık matrisi; ardından hiperparametre ayarıyla iyileştirme.

**Durum:** Tamamlandı.
