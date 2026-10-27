# HAFTA 3 — Sistem Mimarisi Tasarımı

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı
**İş Paketi No:** 3
**Çıktı:** Onaylanmış sistem mimarisi tasarımı
**Tarih:** 2026-10-21

---

## 1. Amaç

Bu iş paketinde, Hafta 2'de seçilen teknoloji yığınına dayalı olarak sistemin **katmanlı mimarisi**, **veri akışı**, **bileşen sorumlulukları**, **arayüzleri** ve **dağıtım (deployment) görünümü** tasarlanmıştır. Mimari; offline çalışma, modülerlik ve düşük gecikme ilkeleri gözetilerek kurgulanmıştır.

---

## 2. Mimari İlkeleri

| İlke | Uygulama |
|------|----------|
| **Air-gapped** | Tüm modeller ve bağımlılıklar yerel; çalışma anında dış ağ yok. |
| **Modülerlik** | Her katman bağımsız servis; gevşek bağlı (loosely coupled). |
| **Pipeline mimarisi** | Görüntü, katmanlardan ardışık (pipeline) olarak geçer. |
| **Olay güdümlü** | Tespit/analiz sonuçları olay (event) olarak yayınlanır, panele akar. |
| **Taşınabilirlik** | ONNX ara formatı sayesinde donanımdan bağımsız dağıtım. |

---

## 3. Yüksek Seviye Mimari (Katmanlı Görünüm)

```
┌───────────────────────────────────────────────────────────────────────────┐
│                        KAPALI AĞ (Air-Gapped Ortam)                        │
│                                                                            │
│  ┌──────────────────────────── SUNUM KATMANI ──────────────────────────┐  │
│  │  React Web Panel: canlı görüntü+anotasyon, metrik panoları,          │  │
│  │  uyarı listesi, doğal dil sorgu kutusu                               │  │
│  └───────────────────────────────▲──────────────────────────────────────┘  │
│                        WebSocket  │  REST                                   │
│  ┌───────────────────────────────┴────── UYGULAMA KATMANI ──────────────┐  │
│  │  FastAPI Backend                                                      │  │
│  │   ├── Akış Yöneticisi (video/kamera giriş)                            │  │
│  │   ├── Kural Motoru (eşik, ROI ihlali, sayım, kıymetlendirme)          │  │
│  │   ├── Olay Yayıncısı (WebSocket)                                      │  │
│  │   └── Asistan Aracısı (VLM'e sorgu yönlendirme)                       │  │
│  └───────────────┬───────────────────────────────┬──────────────────────┘  │
│                  │                               │                          │
│  ┌───────────────▼──── ZEKÂ KATMANI ──┐   ┌──────▼─────── ASİSTAN ────────┐ │
│  │  Çıkarım Hattı (Inference)         │   │  VLM Servisi (Qwen2-VL/LLaVA)  │ │
│  │   1. Görüntü İyileştirme (OpenCV)  │   │  (quantize, offline Q/A)       │ │
│  │   2. Nesne Tespiti (YOLO/ONNX)     │   └───────────────▲────────────────┘ │
│  │   3. Takip (ByteTrack)             │                   │                  │
│  └───────────────┬───────────────────┘                   │                  │
│                  │  tespit+takip olayları                 │ bağlam          │
│  ┌───────────────▼──────────────── VERİ KATMANI ──────────┴───────────────┐ │
│  │  Yerel Veritabanı (SQLite/DuckDB): olay kaydı, metrik, audit log       │ │
│  │  Model Deposu: YOLO (ONNX/TensorRT), VLM (quantize) ağırlıkları        │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                  ▲                                                          │
│  ┌───────────────┴──────────────── GİRİŞ KATMANI ────────────────────────┐ │
│  │  Video dosyası / RTSP-USB kamera / İHA görüntü dizisi                  │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Bileşen Sorumlulukları

| Bileşen | Sorumluluk | Teknoloji |
|---------|-----------|-----------|
| **Akış Yöneticisi** | Girişi (dosya/kamera) kare kare okur, hatta besler. | OpenCV, FastAPI |
| **Görüntü İyileştirme** | Kontrast (CLAHE), gürültü azaltma, opsiyonel süper çözünürlük. | OpenCV / Real-ESRGAN |
| **Nesne Tespiti** | Karelerde 5 sınıfı tespit eder, bbox+güven üretir. | YOLO → ONNX/TensorRT |
| **Takip (ByteTrack)** | Nesnelere kalıcı ID atar, yörünge çıkarır. | ByteTrack |
| **Kural Motoru** | Eşik, ROI ihlali, sayım, hedef kıymetlendirme; uyarı üretir. | Python |
| **Olay Yayıncısı** | Tespit/uyarı olaylarını panele anlık iletir. | WebSocket |
| **Veritabanı** | Olay/metrik kaydı, audit log, sorgu kaynağı. | SQLite/DuckDB |
| **VLM Asistanı** | Doğal dil sorusunu + bağlamı alıp yanıt üretir. | Qwen2-VL/LLaVA (quantize) |
| **Web Panel** | Canlı izleme, metrik görselleştirme, sorgu arayüzü. | React + Vite |

---

## 5. Veri Akışı (Data Flow)

1. **Giriş** → Akış Yöneticisi kareyi okur.
2. **İyileştirme** → kare kontrast/gürültü açısından iyileştirilir.
3. **Tespit** → YOLO (ONNX/TensorRT) nesneleri bulur: `{sınıf, bbox, güven}`.
4. **Takip** → ByteTrack kalıcı `id` ve yörünge ekler.
5. **Kural Motoru** → olaylar değerlendirilir; gerekiyorsa uyarı üretilir.
6. **Kayıt** → olay/metrik zaman damgasıyla veritabanına yazılır.
7. **Yayın** → anotasyonlu kare + metrikler WebSocket ile panele akar.
8. **Sorgu (asenkron)** → kullanıcı doğal dil sorusu sorar → backend ilgili kare/metadata'yı bağlam olarak VLM'e verir → yanıt panele döner.

---

## 6. Sorgu Senaryosu (Sıralı Akış)

```
Kullanıcı          Web Panel        Backend           Veritabanı        VLM
   │   "son 5 dk       │                │                  │              │
   │   kaç araç?"      │                │                  │              │
   │─────────────────▶ │── REST ───────▶│                  │              │
   │                   │                │── sorgu ────────▶│              │
   │                   │                │◀── sayım+kareler ─│              │
   │                   │                │── bağlam+soru ───────────────── ▶│
   │                   │                │◀────────────── doğal dil yanıt ──│
   │                   │◀── yanıt ──────│                  │              │
   │◀── yanıt gösterim │                │                  │              │
```

---

## 7. Modül Arayüzleri (Sözleşmeler)

**Tespit çıktısı (iç veri modeli):**
```json
{
  "frame_id": 1032,
  "timestamp": "2026-10-21T10:15:03.120Z",
  "detections": [
    { "id": 7, "class": "arac", "confidence": 0.91, "bbox": [x, y, w, h] },
    { "id": 12, "class": "insan", "confidence": 0.84, "bbox": [x, y, w, h] }
  ]
}
```

**Başlıca API uç noktaları (taslak):**
| Uç nokta | Tür | İşlev |
|----------|-----|-------|
| `POST /stream/start` | REST | Akışı başlatır (kaynak belirtir). |
| `GET /metrics` | REST | Anlık metrikleri döndürür. |
| `POST /assistant/query` | REST | Doğal dil sorgusu alır, yanıt döndürür. |
| `WS /live` | WebSocket | Anotasyonlu kare + olay akışı. |

---

## 8. Dağıtım (Deployment) Görünümü

```
┌─────────────────── Tek PC (CUDA GPU) — Air-Gapped ───────────────────┐
│  Docker / Conda ortamı                                               │
│   ├── backend  (FastAPI + YOLO/ONNX + ByteTrack + Kural Motoru)      │
│   ├── vlm      (quantize Qwen2-VL/LLaVA servis)                      │
│   ├── db       (SQLite/DuckDB dosyası)                               │
│   └── frontend (React statik build, backend üzerinden sunulur)      │
│  Modeller ve bağımlılıklar imaj içinde paketli → internet gerekmez.  │
└──────────────────────────────────────────────────────────────────────┘
```

- Tüm bileşenler tek makinede, dış ağ erişimi olmadan çalışır.
- Modeller ve kütüphaneler önceden indirilip imaja gömülür (air-gapped kurulum).

---

## 9. Mimari Kararların Gerekçeleri

| Karar | Gerekçe |
|-------|---------|
| Pipeline (ardışık) işleme | Katmanları bağımsız geliştirip test etmeyi sağlar. |
| ONNX ara formatı | Donanımdan bağımsızlık; ileride Jetson/CPU'ya taşınabilirlik. |
| WebSocket ile olay yayını | Düşük gecikmeli canlı akış. |
| Gömülü veritabanı | Kapalı ağda kurulum/bakım gerektirmez. |
| VLM'e sınırlı bağlam verme | Düşük gecikme ve bellek verimliliği. |

---

## Sonuç

Sistemin katmanlı mimarisi, veri akışı, bileşen sorumlulukları, arayüzleri ve dağıtım görünümü tasarlanarak belgelenmiştir. Mimari; projenin offline, modüler ve düşük gecikme gereksinimlerini karşılamaktadır. Bir sonraki iş paketinde (Hafta 4) bu mimariye uygun **geliştirme ortamı ve proje iskeleti** kurulacaktır.

**Durum:** ✅ Tamamlandı.
