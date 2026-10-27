# HAFTA 2 — Literatür Taraması ve Teknoloji Yığını Seçimi

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı
**İş Paketi No:** 2
**Çıktı:** Literatür özeti ve teknoloji yığını kararı
**Tarih:** 2026-10-21

---

## 1. Amaç

Bu iş paketinde, projenin gereksinimlerini (kapalı ağ, kısıtlı donanım, açık kaynak, düşük gecikme) karşılayacak yöntem ve araçlar literatür üzerinden incelenmiş; alternatifler karşılaştırılarak projede kullanılacak **teknoloji yığını** gerekçeleriyle belirlenmiştir.

---

## 2. Literatür Taraması

### 2.1 Nesne Tespiti (Object Detection)

Nesne tespiti alanında iki ana yaklaşım öne çıkar:
- **İki aşamalı (two-stage) dedektörler** (ör. Faster R-CNN): Yüksek doğruluk, ancak yüksek gecikme — gerçek zamanlı / edge senaryolar için uygun değildir.
- **Tek aşamalı (one-stage) dedektörler** (ör. **YOLO** ailesi, SSD): Doğruluk–hız dengesi iyidir; gerçek zamanlı çalışmaya uygundur.

**YOLO (You Only Look Once)** ailesi, güncel sürümleriyle (YOLOv8/YOLOv11) edge cihazlarda yaygın kullanılan, açık kaynak ve yeniden eğitimi kolay bir mimaridir. Projenin gerçek zamanlılık ve edge kısıtları nedeniyle tek aşamalı yaklaşım tercih edilmektedir.

**Termal görüntüde tespit:** Literatürde termal/kızılötesi görüntülerde tespitin zorlukları (düşük kontrast, doku eksikliği, sınırlı etiketli veri) vurgulanır. Çözüm olarak transfer learning, veri zenginleştirme (augmentation) ve termal-özel ön işleme önerilir.

### 2.2 Çoklu Nesne Takibi (Multi-Object Tracking)

- **SORT / DeepSORT:** Kalman filtresi + (DeepSORT'ta) görünüm özellikleriyle takip; DeepSORT ek hesaplama maliyeti getirir.
- **ByteTrack:** Düşük güven skorlu tespitleri de değerlendirerek yüksek doğruluk sağlar; hesaplama açısından verimlidir ve edge için uygundur.

Projede, hız/doğruluk dengesi ve düşük maliyeti nedeniyle **ByteTrack** seçilmiştir.

### 2.3 Uçta Bilişim (Edge Computing) ve Model Sıkıştırma

Kısıtlı donanımda derin öğrenme modeli çalıştırmak için başlıca teknikler:
- **Quantization (nicemleme):** FP32 → INT8/FP16 dönüşümü; bellek ve gecikmeyi ciddi şekilde azaltır. Post-Training Quantization (PTQ) ve Quantization-Aware Training (QAT) olmak üzere iki yaklaşım vardır.
- **Pruning (budama) ve knowledge distillation:** Model boyutunu küçültmenin tamamlayıcı yöntemleri.
- **Çalışma zamanı motorları:** **ONNX Runtime**, **TensorRT**, OpenVINO — modeli donanıma göre optimize ederek hızlandırır.

Proje kapsamında, doğruluk kaybını sınırlı tutarken belirgin hız kazancı sağlaması nedeniyle **INT8 PTQ + ONNX/TensorRT** yaklaşımı benimsenmiştir.

### 2.4 Görüntü İyileştirme (Image Enhancement)

Termal görüntü kalitesini artırmak için klasik yöntemler (histogram eşitleme, **CLAHE** kontrast iyileştirme, gürültü azaltma filtreleri) ve derin öğrenme tabanlı süper çözünürlük (ör. Real-ESRGAN) literatürde kullanılmaktadır. Proje, düşük gecikme kısıtı nedeniyle önce hafif klasik yöntemleri, opsiyonel olarak derin süper çözünürlüğü değerlendirecektir.

### 2.5 Görüntü-Dil Modelleri (Vision-Language Models, VLM)

Son dönemde **LLaVA**, **Qwen-VL/Qwen2-VL** gibi açık kaynak görüntü-dil modelleri; bir görüntü hakkında doğal dilde soru-cevap yapabilmektedir. Bu modeller büyük olduğundan, edge/offline kullanım için **quantize** edilmiş sürümleri (ör. GGUF/llama.cpp veya ONNX) tercih edilir. Proje, doğal dil asistanı için offline çalışabilen quantize bir VLM kullanmayı planlar.

---

## 3. Teknoloji Yığını Karşılaştırması ve Kararı

### 3.1 Nesne Tespit Modeli

| Alternatif | Artı | Eksi | Karar |
|-----------|------|------|-------|
| Faster R-CNN | Yüksek doğruluk | Yavaş, edge'e uygun değil | ✗ |
| SSD | Hızlı | Küçük nesnelerde zayıf | ✗ |
| **YOLOv8/v11** | Hız-doğruluk dengesi, açık kaynak, kolay eğitim, ONNX ihracı | — | ✅ **Seçildi** |

### 3.2 Takip Algoritması

| Alternatif | Artı | Eksi | Karar |
|-----------|------|------|-------|
| SORT | Çok hızlı | Kimlik değişimi fazla | ✗ |
| DeepSORT | Daha kararlı kimlik | Ek model/hesaplama maliyeti | ✗ |
| **ByteTrack** | Yüksek doğruluk, düşük maliyet | — | ✅ **Seçildi** |

### 3.3 Çıkarım Motoru ve Sıkıştırma

| Alternatif | Not | Karar |
|-----------|-----|-------|
| PyTorch (FP32) | Geliştirme/eğitim için | Eğitimde kullanılacak |
| **ONNX Runtime** | Taşınabilir ara format, çok backend | ✅ Dağıtımda |
| **TensorRT (INT8)** | NVIDIA GPU'da en hızlı | ✅ GPU hedefinde |

### 3.4 Görüntü-Dil Modeli (Asistan)

| Alternatif | Not | Karar |
|-----------|-----|-------|
| **Qwen2-VL / LLaVA (quantize)** | Açık kaynak, offline çalışabilir | ✅ **Seçildi** |
| Bulut tabanlı API | Kapalı ağ kısıtına aykırı | ✗ |

### 3.5 Yazılım Mimarisi

| Katman | Seçim | Gerekçe |
|--------|-------|---------|
| Backend | **Python + FastAPI + WebSocket** | ML servisleriyle en temiz entegrasyon, asenkron canlı akış |
| Veritabanı | **SQLite / DuckDB** | Kapalı ağda kurulum gerektirmeyen gömülü depolama |
| Ön yüz | **React + Vite + TailwindCSS** | Modern, canlı akış dostu, hızlı arayüz |
| Paketleme | **Docker / Conda (offline)** | Air-gapped kurulum için taşınabilirlik |
| Görüntü işleme | **OpenCV (+ opsiyonel Real-ESRGAN)** | Yaygın, hafif, açık kaynak |

---

## 4. Veri Setleri (Ön İnceleme)

| Veri Seti | İçerik | Kullanım |
|-----------|--------|----------|
| **FLIR ADAS Thermal** | Termal; insan, araç | Termal tespit eğitimi |
| **VisDrone** | İHA perspektifi; yaya, araç | İHA tespiti + takibi |
| **HIT-UAV** | İHA termal; insan, araç | İHA termal tespiti |

> Silah/teçhizat sınıfları için ek açık kaynak setlerle zenginleştirme Hafta 6'da değerlendirilecektir.

---

## 5. Seçilen Teknoloji Yığını (Özet)

```
Tespit        : YOLOv8/v11 (Ultralytics)
Takip         : ByteTrack
Eğitim        : PyTorch (FP32)
Dağıtım       : ONNX Runtime + TensorRT (INT8 quantization)
İyileştirme   : OpenCV (CLAHE, denoise) + opsiyonel Real-ESRGAN
Asistan (VLM) : Qwen2-VL / LLaVA (quantize, offline)
Backend       : Python + FastAPI + WebSocket
Veritabanı    : SQLite / DuckDB
Ön yüz        : React + Vite + TailwindCSS
Paketleme     : Docker / Conda (air-gapped)
```

---

## Sonuç

Literatür taraması; nesne tespiti, takip, edge optimizasyonu, görüntü iyileştirme ve görüntü-dil modelleri alanlarındaki güncel yöntemleri kapsamıştır. Projenin kısıtları (offline, kısıtlı donanım, açık kaynak, düşük gecikme) doğrultusunda teknoloji yığını gerekçeleriyle seçilmiştir. Bir sonraki iş paketinde (Hafta 3) bu yığına dayalı **sistem mimarisi** tasarlanacaktır.

**Durum:** ✅ Tamamlandı.
