# HAFTA 10 — Model Optimizasyonu (ONNX, FP16, INT8)

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 10 (görüntü iyileştirme modülü Hafta 11 belgesinde, Bölüm 3)
**Çıktı:** ONNX dışa aktarma ve ölçüm aracı (`training/quantize.py`), son modelin ONNX FP32 / FP16 / INT8 sürümleri, doğruluk ve hız tabloları
**Son güncelleme:** 2026-12-10

---

## 1. Amaç

Son tespit modelini (`models/v3_v8s_1024_s0.pt`, YOLOv8s, imgsz 1024; Hafta 7–8) laptopta çalıştırılacak biçimlere dönüştürmek. Her biçimin **doğruluğunu ve hızını aynı koşulda ölçüp** backend için birini seçmek.

Ölçülen biçimler:

| Biçim | Açıklama |
|---|---|
| `.pt` FP32 | PyTorch, tam hassasiyet (referans) |
| `.pt` FP16 | PyTorch, yarım hassasiyet. Backend'in varsayılanı (`half: true`) |
| ONNX FP32 | ONNX Runtime (CUDA), tam hassasiyet |
| ONNX FP16 | ONNX Runtime (CUDA), ağırlıklar ve hesap yarım hassasiyette |
| ONNX INT8 | Eğitim sonrası 8 bit nicemleme, doğrulama karelerinden kalibrasyon (isteğe bağlı; doğruluğu ölçüldü) |

> **Temiz repo ilkesi:** Üretilen `.onnx` dosyaları `models/` altına yazılır ve git dışıdır. Ölçüm çıktıları `runs/quantize/` altındadır.

---

## 2. Araç: `training/quantize.py`

Önceden iskelet hâlinde olan betik gerçek bir araca çevrildi. Üç komutu var:

| Komut | Yaptığı |
|---|---|
| `export` | ONNX FP32 ve FP16 üretir (imgsz 1024, batch 1, opset 18, onnxslim ile sadeleştirilmiş). `--int8` ile INT8 de üretir; kalibrasyon için veri setinin doğrulama bölümü kullanılır |
| `eval` | Her biçimi **`sayzek_v3` test bölümünde** ölçer: sınıf bazında P / R / mAP50 / mAP50-95 (conf 0,001, NMS IoU 0,6) |
| `bench` | Video 276'dan 300 kareyi (sol termal yarı, 1024×1024) belleğe alır. 30 kare ısınmadan sonra her kare için uçtan uca `predict` süresini ölçer (ön işleme + çıkarım + NMS). Ölçüm sırasında GPU saatini de kaydeder |

```bash
python training/quantize.py export --int8
python training/quantize.py eval
python training/quantize.py bench --frames 300
```

Sonuçlar `runs/quantize/v3_v8s_1024_s0/results.json` ve `results.md` dosyalarına yazılır. ONNX biçimleri için ONNX Runtime'ın gerçekten hangi sağlayıcıda (CUDA / CPU) çalıştığı da kaydedilir; böylece sessizce CPU'ya düşme fark edilir.

### 2.1 ONNX Runtime sürümü

İlk kurulumdaki `onnxruntime-gpu 1.32` CUDA 13 kütüphaneleri istiyor. Projedeki PyTorch ise CUDA 12.4 ile geliyor. Bu yüzden ONNX modeli hata vermeden **CPU'ya düştü** ve kare başına 383 ms sürdü. CUDA 12 / cuDNN 9 ile uyumlu **`onnxruntime-gpu 1.22.0`** kuruldu. Artık ONNX GPU'da çalışıyor (`CUDAExecutionProvider`). `backend/requirements.txt` buna göre sabitlendi; ONNX sadeleştirmesi için `onnxslim` da eklendi. Böylece kapalı ağda kurulumda eksik paket kalmıyor.

---

## 3. Dosya Boyutları

| Biçim | Dosya | Boyut |
|---|---|---:|
| `.pt` | `models/v3_v8s_1024_s0.pt` | 21,6 MB |
| ONNX FP32 | `models/v3_v8s_1024_s0_fp32.onnx` | 42,9 MB |
| ONNX FP16 | `models/v3_v8s_1024_s0_fp16.onnx` | 21,5 MB |
| ONNX INT8 | `models/v3_v8s_1024_s0_int8.onnx` | 11,2 MB |

`.pt` dosyası zaten FP16 ağırlık sakladığı için ONNX FP32'nin yarısı kadardır.

---

## 4. Doğruluk — `sayzek_v3` Test Seti (1.320 görüntü)

| Biçim | İnsan | Hayvan | Araç | **Genel mAP50** | Genel mAP50-95 | Hayvan recall |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `.pt` FP32 (referans) | 0,801 | 0,722 | 0,849 | **0,791** | 0,403 | 0,646 |
| `.pt` FP16 | 0,800 | 0,724 | 0,851 | **0,792** | 0,402 | 0,646 |
| `.pt` FP32, kare dolgu (kontrol) | 0,803 | 0,730 | 0,838 | **0,790** | 0,401 | 0,659 |
| ONNX FP32 | 0,803 | 0,730 | 0,838 | **0,790** | 0,401 | 0,658 |
| ONNX FP16 | 0,801 | 0,731 | 0,838 | **0,790** | 0,399 | 0,659 |
| ONNX INT8 | 0,792 | 0,745 | 0,825 | **0,787** | 0,388 | 0,667 |

**Değerlendirme:**

- **FP16 doğruluk kaybettirmiyor.** `.pt` FP16 ve ONNX FP16, FP32 sürümleriyle ±0,002 içinde. Bu fark, eğitimdeki seed gürültüsünün (0,015–0,034, Hafta 7) çok altında.
- **ONNX dönüşümü kayıpsız.** ONNX ile `.pt` arasındaki sınıf farkları (hayvan +0,008, araç −0,011) dönüşümden değil, **ön işlemeden** geliyor. `.pt` değerlendirmesi 8'li grupla ve en-boy oranını koruyan dikdörtgen dolguyla yapılıyor. Sabit girişli ONNX modeli ise her görüntüyü 1024×1024 kareye dolguluyor. Kontrol için `.pt` modeli de kare dolguyla ölçüldü: sonuç ONNX FP32 ile **birebir aynı** (0,790 / 0,803 / 0,730 / 0,838).
- **INT8 genelde küçük bir kayıp veriyor:** genel mAP50 −0,004, mAP50-95 −0,015. İnsan −0,011, araç −0,013 düştü; hayvan +0,015 çıktı. Hayvandaki artış, INT8'in skor dağılımını kaydırıp recall'u artırmasından (0,667) kaynaklanıyor olabilir. Gerçek bir iyileşme sayılmamalı: insan ve araçta düşüş var ve kutu hassasiyeti (mAP50-95) azalıyor.

---

## 5. Hız — Laptop (RTX 3050 Laptop, 4 GB)

**Koşul:** Prizde, dizüstünün kendi **performans modu** açık. Ölçüm boyunca GPU saati ~1.820–1.890 MHz (en çok 2.100). Video 276, 300 kare, batch 1, imgsz 1024, conf 0,10. PyTorch 2.6 (CUDA 12.4), ONNX Runtime 1.22 (CUDA).

### 5.1 Yalnız tespit (`predict`, ön işleme + çıkarım + NMS)

| Biçim | Ortalama | p95 | **FPS** | Yalnız çıkarım |
|---|:---:|:---:|:---:|:---:|
| `.pt` FP32 | 29,0 ms | 30,6 ms | **34,5** | 23,2 ms |
| `.pt` FP16 | 20,3 ms | 23,0 ms | **49,3** | 14,3 ms |
| ONNX FP32 | 31,0 ms | 33,3 ms | **32,2** | 25,0 ms |
| ONNX FP16 | 21,1 ms | 22,7 ms | **47,5** | 15,5 ms |
| ONNX INT8 | 49,7 ms | 52,4 ms | **20,1** | 43,7 ms |

- **FP16, FP32'den ~1,45× hızlı** (hem `.pt` hem ONNX). RTX 3050'nin tensör çekirdekleri FP16'yı doğrudan hızlandırıyor.
- **ONNX, PyTorch'tan hızlı değil.** Aynı hassasiyette fark %5'in altında. Olası neden: Ultralytics, `.pt` modelini çıkarımda zaten katmanları birleştirerek (fuse) çalıştırıyor. ONNX Runtime'ın CUDA sağlayıcısı bu modelde buna ek kazanç getirmedi.
- **INT8 GPU'da daha yavaş.** INT8 model, nicemleme/geri çevirme (QDQ) düğümleriyle üretiliyor. ONNX Runtime'ın CUDA sağlayıcısı bu düğümleri hızlı 8 bit çekirdeklere çevirmiyor; bunlar ek yük olarak kalıyor. INT8'in hız kazancı ancak TensorRT ya da CPU / uç cihaz çalıştırıcılarında beklenir. Bu projede INT8 için tek kazanç dosya boyutu (11,2 MB).
- Plandaki daha önceki ölçümle (2026-12-08: FP32 35 / FP16 55 FPS, ±%20 saat/güç oynaması) tutarlı.

### 5.2 Uçtan uca hat (backend, tespit + takip + kural + veritabanı + panel akışı)

Backend, ayardaki model yolu değiştirilerek iki biçimle çalıştırıldı. Video 276, kare 2500'den, 60 sn. İlk 15 sn ısınma olarak dışarıda bırakıldı. VLM kapalıydı (VLM yüklüyken yapılan ölçüm eski modelle Hafta 11, Bölüm 6'dadır).

| Model | Gerçek zamanlı oynatma | Kare başına işlem | Kapasite (hız sınırı kapalı) | VRAM |
|---|:---:|:---:|:---:|:---:|
| `.pt` FP16 (`v3_v8s_1024_s0.pt`) | **29,8 FPS** (video 29,97) | 25 ms | **34,8 FPS** (medyan 37,1; en düşük 15,9) | 213 MB |
| ONNX FP16 (`v3_v8s_1024_s0_fp16.onnx`) | **30,0 FPS** | 27 ms | **36,4 FPS** (medyan 36,3; en düşük 33,6) | 377 MB |

Kapasite: video, kaynağın hızında oynatılmadan olabildiğince hızlı işlendiğinde ulaşılan hız. Tespitin dışında 2048×1024 videonun okunması, termal yarının kesilmesi, takip, veritabanı yazımı ve panel için JPEG kodlaması da bu sürenin içindedir.

**Sonuç:** İki biçimde de hat videonun kendi hızına (30 FPS) yetişiyor ve **15 FPS hedefinin iki katından fazla** pay kalıyor. ONNX FP16 hızı daha kararlı (en düşük 33,6 FPS). `.pt` ise daha az bellek kullanıyor (213 / 377 MB). Fark küçük olduğu için **varsayılan `.pt` FP16 olarak bırakıldı**. ONNX'e geçmek için tek satır yeter:

```
SAYZEK__MODEL__PATH=models/v3_v8s_1024_s0_fp16.onnx
```

Backend, `.onnx` yolunu Ultralytics üzerinden ONNX Runtime ile açar. FP16 ayarı (`half`) yalnız `.pt` için uygulanır, ONNX'te hassasiyet dosyanın içindedir.

### 5.3 Önemli gözlem: dizüstü güç modu

İlk ölçümler dizüstünün **sessiz / fan modu** açıkken yapıldı. GPU yük altında **870–900 MHz'e kısıtlanıyordu** (`nvidia-smi` sebep kodu: SW Thermal Slowdown; sıcaklık yalnız ~58 °C). Windows güç planı bunu çözmedi. Bu durumda uçtan uca hat **~23 FPS**'e, tespit süresi 33 ms'ye düştü. Üreticinin performans modu açılınca GPU ~1.900 MHz'e çıktı ve hız yukarıdaki değerlere ulaştı. Hız ~1,5 kat değişiyor; sahada kullanılacak dizüstünde **performans modu ve priz** şart. Kısıtlı modda bile 15 FPS hedefi korunuyor.

---

## 6. Diğer Denemeler

- **Ara çözünürlük (832 / 960):** Plan aşamasında laptopta denendi, hız kazandırmadı (2026-12-08). Model 1024 ile eğitildiği için de doğruluk riski var. Ayrıntılı ölçüm tablosu yok.
- **TensorRT (`.engine`):** Denenmedi. 4 GB GPU'da derleme süresi ve kapalı ağda TensorRT kurulumu ek yük getiriyor. Mevcut hız hedefin iki katı olduğu için gerekmedi. Gelecek çalışma.

---

## 7. Sonuç

- `training/quantize.py` ile ONNX FP32 / FP16 / INT8 üretildi; her biçim aynı test setinde ve aynı videoda ölçüldü.
- **FP16, doğruluk kaybı olmadan ~1,45× hızlandırıyor.** Backend'in varsayılanı `.pt` FP16.
- **ONNX doğru çalışıyor** (dönüşüm kayıpsız, backend'de denendi) ama bu GPU'da PyTorch'tan belirgin hızlı değil.
- **INT8, GPU'da (ONNX Runtime CUDA) yavaşlatıyor** ve kutu doğruluğunu biraz düşürüyor. Yalnız dosya boyutu küçülüyor. Kullanılmadı.
- Son hat laptopta tespit + takip ile **~30 FPS** (videonun hızı) çalışıyor; kapasite ~35–36 FPS.

**Durum:** Tamamlandı.
