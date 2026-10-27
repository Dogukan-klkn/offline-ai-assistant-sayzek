# Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı
## Uygulama (Implementation) Dokümanı

> **Proje:** YMH455 Bitirme Projesi
> **Konu:** Kapalı (iç) ağda, internet erişimi olmadan çalışabilen; açık kaynak modellerle geliştirilmiş, yapay zekâ destekli görüntü analizi ve karar destek asistanı.
> **Son güncelleme:** 2026-10-21

---

## 1. Amaç ve Kapsam

Harekât ortamının giderek daha mobil ve karmaşık hâle gelmesi, keşif ve gözetleme sistemlerinde nesne sınıflarının (insan, hayvan, araç, silah, teçhizat) doğru tespit edilmesini ve kıymetlendirilmesini kritik hâle getirmektedir. Bu proje; **internet erişiminin bulunmadığı kapalı ağlarda ve kısıtlı donanım kaynaklarında** çalışabilen, açık kaynak modeller üzerine kurulu uçtan uca bir **görüntü asistanı** geliştirmeyi amaçlar.

Sistem; sabit ve hareketli (özellikle İHA) termal kameralardan alınan görüntüler üzerinde:

- **Nesne tespiti** (object detection),
- **Çoklu nesne takibi** (multi-object tracking),
- **Görüntü iyileştirme** (image enhancement),
- **Hedef analizi ve kıymetlendirme** (karar destek),
- **Doğal dilde soru-cevap** (VLM tabanlı asistan)

işlevlerini bir **karar destek sistemi** olarak sunar.

### Kapsam Dışı (Out of Scope)
- Gerçek askeri donanım/sensör entegrasyonu (yalnızca açık kaynak görüntü/video ile çalışılacaktır).
- Bulut (cloud) bağımlı servisler — sistem tasarım gereği **tamamen offline** çalışır.
- Silah/hedef üzerinde herhangi bir otomatik angajman veya aktif karar; sistem yalnızca **insana karar desteği** sağlar.

---

## 2. Temel Tasarım İlkeleri

| İlke | Açıklama |
|------|----------|
| **Air-gapped (kapalı ağ)** | Tüm modeller, bağımlılıklar ve servisler yerel olarak paketlenir; çalışma anında dış ağ erişimi gerektirmez. |
| **Açık kaynak** | YOLO (Ultralytics), ByteTrack, ONNX Runtime/TensorRT, açık kaynak VLM (Qwen2-VL / LLaVA) kullanılır. |
| **Edge-uyumlu** | Model sıkıştırma (quantization) ile kısıtlı donanıma uyarlanır; düşük gecikme hedeflenir. |
| **Modülerlik** | Tespit, takip, iyileştirme, asistan ve arayüz katmanları gevşek bağlı (loosely coupled) servislerdir. |
| **İzlenebilirlik** | Tüm tespit/analiz olayları zaman damgalı olarak yerel veritabanına kaydedilir (audit log). |

---

## 3. Sistem Mimarisi

### 3.1 Yüksek Seviye Akış

```
┌─────────────────────────────────────────────────────────────────────┐
│                     KAPALI AĞ (Air-Gapped Ortam)                     │
│                                                                      │
│  [Termal Kamera / İHA Video Akışı / Dosya]                           │
│                │                                                     │
│                ▼                                                     │
│   ┌───────────────────────┐                                         │
│   │  Görüntü İyileştirme   │  (denoise, kontrast, super-resolution)  │
│   └──────────┬────────────┘                                         │
│              ▼                                                       │
│   ┌───────────────────────┐     ┌──────────────────────┐            │
│   │  Nesne Tespiti (YOLO)  │────▶│  Takip (ByteTrack)   │            │
│   │  ONNX/TensorRT INT8    │     │  ID + yörünge        │            │
│   └──────────┬────────────┘     └──────────┬───────────┘            │
│              ▼                              ▼                        │
│   ┌──────────────────────────────────────────────────┐             │
│   │        Kural Motoru + Olay/Tespit Veritabanı       │             │
│   │        (eşik, bölge ihlali, hedef sınıfı)          │             │
│   └──────────┬───────────────────────────┬─────────────┘             │
│              ▼                           ▼                           │
│   ┌────────────────────┐     ┌──────────────────────────┐           │
│   │  VLM Asistan (Q/A)  │     │  WebSocket Canlı Akış    │           │
│   │  Qwen2-VL / LLaVA   │     │  (metrik + anotasyon)    │           │
│   └──────────┬─────────┘     └──────────┬───────────────┘           │
│              └──────────────┬───────────┘                           │
│                             ▼                                       │
│                  ┌────────────────────┐                             │
│                  │  React Web Panel   │  (canlı görüntü, grafik,    │
│                  │  Karar Destek UI   │   doğal dil sorgu kutusu)   │
│                  └────────────────────┘                             │
└─────────────────────────────────────────────────────────────────────┘
```

### 3.2 Katmanlar

1. **Veri/Giriş Katmanı:** Video dosyası, RTSP/USB kamera akışı veya İHA görüntü dizisi.
2. **Ön İşleme / İyileştirme Katmanı:** Termal görüntüye özel kontrast iyileştirme, gürültü azaltma, (opsiyonel) süper çözünürlük.
3. **Çıkarım (Inference) Katmanı:** YOLO nesne tespiti → ByteTrack takibi.
4. **Analiz/Kural Katmanı:** Sınıf bazlı eşikler, ilgi bölgesi (ROI) ihlali, yoğunluk/sayım, hedef kıymetlendirme.
5. **Asistan Katmanı:** VLM tabanlı doğal dil soru-cevap (ör. "son 5 dakikada kaç araç geçti?", "kadrajdaki silahlı kişiyi tanımla").
6. **Sunum Katmanı:** React tabanlı web panel; canlı akış, metrik panoları, uyarılar ve sorgu arayüzü.

---

## 4. Teknoloji Yığını (Tech Stack)

| Katman | Teknoloji | Gerekçe |
|--------|-----------|---------|
| Nesne tespiti | **Ultralytics YOLO (v8/v11)** | Güçlü, açık kaynak, kolay yeniden eğitim. |
| Takip | **ByteTrack** | Düşük hesaplama maliyetli, yüksek doğruluklu çoklu nesne takibi. |
| Çıkarım motoru | **ONNX Runtime + TensorRT (CUDA)** | GPU'da hızlı, INT8 quantization desteği. |
| Model sıkıştırma | **PTQ / INT8 quantization, ONNX graph optimizasyonu** | Edge donanımda düşük gecikme. |
| Görüntü iyileştirme | **OpenCV + (opsiyonel) Real-ESRGAN** | Termal görüntü kalitesi artırımı. |
| VLM Asistan | **Qwen2-VL / LLaVA (quantize, llama.cpp / GGUF veya ONNX)** | Offline çalışan görüntü-dil modeli. |
| Backend | **Python + FastAPI + WebSocket** | ML servisleriyle en temiz entegrasyon, asenkron akış. |
| Veritabanı | **SQLite / DuckDB (yerel)** | Kapalı ağda kurulum gerektirmeyen gömülü depolama. |
| Ön yüz | **React + Vite + TailwindCSS** | Hızlı, modern, canlı akış dostu arayüz. |
| Paketleme | **Docker (offline image) / Conda env** | Air-gapped kurulum için taşınabilirlik. |

> **Donanım hedefi:** CUDA destekli GPU'ya sahip PC. Mimari backend-agnostik tasarlanır; ONNX ara formatı sayesinde ileride Jetson (TensorRT) veya yalnız-CPU (OpenVINO) ortamlarına taşınabilir.

---

## 5. Veri Seti Stratejisi

Açık kaynak termal ve İHA görüntü setleri kullanılacaktır:

- **FLIR ADAS Thermal Dataset** — termal nesne tespiti (insan, araç).
- **VisDrone** — İHA perspektifinden yaya/araç tespiti ve takibi.
- **HIT-UAV** — İHA termal insan/araç tespiti.
- (Opsiyonel) Silah/teçhizat için açık kaynak nesne setleri ile sınıf zenginleştirme.

**Sınıf şeması:** `insan`, `hayvan`, `araç`, `silah`, `teçhizat`.

**Ön işleme:** sınıf eşleştirme/birleştirme, train/val/test bölme, augmentation (mozaik, parlaklık/kontrast, flip), termal-özel normalizasyon.

---

## 6. Modüllerin Detayı

### 6.1 Nesne Tespiti
- YOLO modelinin açık kaynak termal/İHA setleriyle yeniden eğitimi (transfer learning).
- Metrikler: **mAP@0.5**, **mAP@0.5:0.95**, precision/recall, sınıf bazlı karışıklık matrisi.

### 6.2 Çoklu Nesne Takibi
- ByteTrack ile kalıcı nesne ID'leri ve yörünge çıkarımı.
- Çıktı: her nesne için `id`, `sınıf`, `bbox`, `güven`, `zaman`.

### 6.3 Model Sıkıştırma (Quantization)
- FP32 → INT8 Post-Training Quantization (PTQ).
- Doğruluk/gecikme ödünleşiminin ölçülmesi (mAP kaybı vs. FPS kazancı).
- Hedef: anlamlı doğruluk kaybı olmadan FPS artışı ve bellek azalması.

### 6.4 Görüntü İyileştirme
- Termal görüntüde CLAHE kontrast iyileştirme, gürültü azaltma; opsiyonel süper çözünürlük.

### 6.5 Kural Motoru / Karar Destek
- Sınıf eşiği, ROI/sınır ihlali, nesne sayımı, hedef kıymetlendirme kuralları.
- Olaylar zaman damgalı olarak yerel DB'ye yazılır; uyarılar panele iletilir.

### 6.6 VLM Asistan
- Offline görüntü-dil modeli; kullanıcı doğal dilde sorar, sistem tespit verisi + görüntü bağlamıyla yanıtlar.
- Düşük gecikme için quantize edilmiş model ve bağlam sınırlaması (yalnızca ilgili kare/metadata).

### 6.7 Web Panel
- Canlı video + anotasyon, metrik panoları (sayım, sınıf dağılımı, zaman serisi), uyarı listesi, doğal dil sorgu kutusu.

---

## 7. Proje Dizin Yapısı (Önerilen)

```
offline-ai-assistant-sayzek/
├── implementation.md
├── is-plani.md
├── README.md
├── data/                  # veri setleri (gitignore)
│   ├── raw/
│   └── processed/
├── models/                # eğitilmiş + quantize modeller
├── backend/
│   ├── app/
│   │   ├── main.py        # FastAPI giriş
│   │   ├── detection/     # YOLO + ByteTrack
│   │   ├── enhance/       # görüntü iyileştirme
│   │   ├── rules/         # kural motoru
│   │   ├── assistant/     # VLM entegrasyonu
│   │   └── db/            # yerel veritabanı
│   └── requirements.txt
├── frontend/              # React + Vite
│   └── src/
├── training/              # eğitim + quantization scriptleri
│   ├── train.py
│   ├── evaluate.py
│   └── quantize.py
└── docker/                # offline image tanımları
```

---

## 8. Değerlendirme Kriterleri (Başarı Ölçütleri)

| Boyut | Metrik / Hedef |
|-------|----------------|
| Tespit doğruluğu | mAP@0.5 ve sınıf bazlı precision/recall raporu |
| Gerçek zamanlılık | Quantize model ile kabul edilebilir FPS (gerçek zamanlıya yakın) |
| Sıkıştırma kazancı | INT8 sonrası bellek/gecikme azalması, sınırlı mAP kaybı |
| Offline çalışabilirlik | Dış ağ erişimi tamamen kapalıyken uçtan uca çalışma |
| Asistan kalitesi | Doğal dil sorgularına doğru/tutarlı yanıt oranı, yanıt gecikmesi |
| Kullanılabilirlik | Panelden canlı izleme + sorgulama akışının sorunsuzluğu |

---

## 9. Riskler ve Azaltımlar

| Risk | Azaltım |
|------|---------|
| Termal/İHA'da sınırlı etiketli veri | Transfer learning + augmentation + birden fazla açık kaynak set birleştirme. |
| VLM'in offline/kısıtlı donanımda ağır olması | Quantize (GGUF/INT8) + yalnız ilgili bağlamı modele verme. |
| Quantization kaynaklı doğruluk kaybı | Kalibrasyon seti ile PTQ; gerekirse hassas katmanları FP16 bırakma. |
| Air-gapped kurulum zorluğu | Tüm bağımlılıkları Docker/Conda ile önceden paketleme, çevrimdışı test. |
| Silah/teçhizat sınıfında zayıf performans | Ek veri toplama + sınıf dengeleme + hata analizine göre iyileştirme. |

---

## 10. Teslimatlar (Deliverables)

1. Eğitilmiş ve quantize edilmiş YOLO tespit modeli (ONNX/TensorRT).
2. ByteTrack entegre çıkarım hattı.
3. Görüntü iyileştirme modülü.
4. Kural motoru + yerel olay veritabanı.
5. Offline VLM asistan servisi.
6. React web karar destek paneli.
7. Air-gapped kurulum paketi (Docker/Conda).
8. Değerlendirme raporu + bitirme tezi dokümanı.
