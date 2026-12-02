# HAFTA 7 — Nesne Tespit Modelinin (YOLO) Eğitimi

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 7
**Çıktı:** Eğitilmiş 3 sınıflı termal nesne tespit modeli (`models/best.pt`) ve eğitim hattı
**Son güncelleme:** 2026-11-18

---

## 1. Amaç

Hafta 6'da hazırlanan termal/İHA veri setiyle **insan, hayvan ve araç** sınıflarını tespit eden YOLO modelini **transfer learning** ile eğitmek. Tüm eğitim yerel GPU'da, internet bağlantısı gerektirmeden (kapalı ağ prensibine uygun) yapılmıştır.

> **Temiz repo ilkesi:** Ağırlık dosyaları (`.pt`) ve eğitim çıktıları (`runs/`) git dışıdır. Depoya yalnızca eğitim scripti ve yapılandırmalar girer.

---

## 2. Eğitim Hattı (`training/train.py`)

- Önceden eğitilmiş ağırlıklardan (`yolov8s.pt`) **transfer learning**.
- `configs/dataset.yaml` (veri) ve `configs/augmentation.yaml` (zenginleştirme) otomatik okunur.
- `--device 0` ile GPU, `--epochs / --imgsz / --batch / --patience` ayarlanabilir.
- **Checkpoint ve devam ettirme:** Her epoch sonunda `last.pt` kaydedilir; eğitim kesilirse `--resume` ile kaldığı epoch'tan sürer.
- **Erken durdurma:** Doğrulama metriği `patience` epoch boyunca iyileşmezse eğitim durur, en iyi epoch saklanır.
- Eğitim sonunda en iyi ağırlıklar `models/best.pt` olarak kopyalanır.

**Çalıştırma** (repo kökünden):
```bash
python training/train.py --model yolov8s.pt --epochs 80 --device 0 --name gorsel_asistan_bambi_hi
# Kesilirse devam:
python training/train.py --model runs/detect/gorsel_asistan_bambi_hi/weights/last.pt --resume --device 0
```

## 3. Eğitim Yapılandırması

| Parametre | Değer |
|-----------|-------|
| Mimari | YOLOv8s (11,1M parametre, 28,4 GFLOPs) |
| Yöntem | Transfer learning (`yolov8s.pt`) |
| Girdi boyutu | 640 × 640 |
| Batch | 16 |
| Optimizer | AdamW (Ultralytics otomatik seçimi) |
| Epoch | en fazla 80, erken durdurma `patience=30` |
| Donanım | NVIDIA RTX 3050 Laptop (4 GB), CUDA 12.4 |
| Süre | ~1,6 saat (58 epoch) |

## 4. Augmentation (Termal + Küçük Nesneye Göre Ayarlı)

| Parametre | Değer | Gerekçe |
|-----------|-------|---------|
| `hsv_v` | 0,40 | Termal kontrast çeşitliliği (renk değil parlaklık) |
| `hsv_h / hsv_s` | 0,01 / 0,30 | Termal görüntüde renk anlamsız → düşük |
| `degrees` | 5 | İHA açı çeşitliliği |
| `fliplr / flipud` | 0,5 / 0 | Yatay çevirme açık |
| `scale` | **0,25** | Zaten küçük olan termal hayvanları daha fazla küçültmemek için düşük |
| `mosaic` | **0,7** | Bağlam çeşitliliği; minik nesneyi aşırı küçültmemek için kısıldı (son 10 epoch kapalı) |
| `copy_paste` | **0,35** | Görüntü başına hayvan örneği yoğunluğunu artırır |
| `mixup` | 0,10 | Hafif düzenlileştirme |

## 5. Eğitim Seyri

- **En iyi epoch: 28.** Sonraki 30 epoch'ta iyileşme olmadığı için eğitim **epoch 58'de erken durdu**.
- Eğitim kaybı düşmeye devam ederken doğrulama kaybı yatay seyretti → model **plato**ya ulaştı; doğrulama kaybı yükselmediği için **ciddi bir aşırı öğrenme (overfitting) yoktur.**
- En iyi epoch'ta doğrulama sonuçları: Precision 0,780 · Recall 0,693 · mAP50 0,767 · mAP50-95 0,414.
- Kayıp ve metrik eğrileri: `runs/detect/gorsel_asistan_bambi_hi/results.png`.

> Bağımsız **test** seti sonuçları ve sınıf bazlı analiz Hafta 8'dedir.

---

## 6. Sonraki Adım (Hafta 8)

Modelin eğitimde hiç görülmemiş test setinde sınıf bazlı değerlendirilmesi ve hata analizi.

**Durum:** Tamamlandı.
