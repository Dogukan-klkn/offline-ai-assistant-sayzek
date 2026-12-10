# HAFTA 7 — Nesne Tespit Modelinin (YOLO) Eğitimi

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 7
**Çıktı:** Eğitilmiş 3 sınıflı termal nesne tespit modeli ve eğitim hattı. **Son model: `models/v3_v8s_1024_s0.pt`** (YOLOv8s, imgsz 1024, `sayzek_v3`)
**Son güncelleme:** 2026-12-10 (Faz 5: son model ve deney sonuçları eklendi, bkz. Bölüm 6–7)

---

## 1. Amaç

Hafta 6'da hazırlanan termal/İHA veri setiyle **insan, hayvan ve araç** sınıflarını tespit eden YOLO modelini **transfer learning** ile eğitmek. İlk eğitimler yerel GPU'da (RTX 3050, 4 GB) yapıldı. 1024 çözünürlük ve büyük model denemeleri 4 GB VRAM'e sığmadığı için sonraki eğitimler **Google Colab'da (T4, 15 GB)** yapıldı. Eğitilen model laptopa indirilip tamamen çevrimdışı çalıştırılır; kapalı ağ ilkesi çıkarım tarafında geçerlidir.

> **Belgenin yapısı:** Bölüm 2–5 ilk laptop eğitimini (imgsz 640, eski veri) tarihçe olarak anlatır. **Son model ve sonuçları Bölüm 6–7'dedir.**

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

## 5. İlk Eğitimin Seyri (eski veri, imgsz 640)

- **En iyi epoch: 28.** Sonraki 30 epoch'ta iyileşme olmadığı için eğitim **epoch 58'de erken durdu**.
- Eğitim kaybı düşmeye devam ederken doğrulama kaybı yatay seyretti → model **plato**ya ulaştı; doğrulama kaybı yükselmediği için **ciddi bir aşırı öğrenme (overfitting) yoktur.**
- En iyi epoch'ta doğrulama sonuçları: Precision 0,780 · Recall 0,693 · mAP50 0,767 · mAP50-95 0,414 (eski doğrulama bölmesi; son modelin sayılarıyla kıyaslanamaz).
- Kayıp ve metrik eğrileri: `runs/detect/gorsel_asistan_bambi_hi/results.png`.

> Bağımsız **test** seti sonuçları ve sınıf bazlı analiz Hafta 8'dedir.

---

## 6. Son Model: `v3_v8s_1024_s0` (Faz 5 güncellemesi)

İlk eğitimden sonra iki sorun bulundu ve eğitim düzeni değişti:

1. **Veri bölmesi (sızıntı):** HIT-UAV görüntü düzeyinde rastgele bölünmüştü; aynı uçuşun ardışık kareleri hem eğitimde hem testteydi. Veri oturum düzeyinde yeniden bölündü → **`sayzek_v3`** (ayrıntı Hafta 8, Bölüm 2).
2. **Çözünürlük:** BAMBI kareleri 1024×1024 ama eğitim 640'ta yapılıyordu; küçük hayvanlar ~%60'a küçülüyordu. 4 GB VRAM ile 1024 eğitilemediği için eğitim Colab'a taşındı.

| Parametre | Son model |
|-----------|-------|
| Mimari | YOLOv8s (11,1M parametre) |
| Girdi boyutu | **1024 × 1024** |
| Batch | 16 |
| Veri | `sayzek_v3`: train 7.371 / val 988 / test 1.320 görüntü |
| Augmentation | Bölüm 4'teki ayarlar (değişmedi) |
| Donanım | Colab T4 (15 GB) |
| Seed | 0 |
| Model seçimi | Ultralytics 8.4'te en iyi epoch mAP50-95'e göre seçilir |

**Deney kuralları:** Her deney önceki en iyiden yalnız bir şeyi değiştirir. Tüm kıyaslar aynı `sayzek_v3` test setinde (1.320 görüntü, md5 parmak iziyle doğrulanır) yapılır.

## 7. Deneyler ve Kararlar (`sayzek_v3` test seti, mAP50)

| Koşu | Değişen | İnsan | Hayvan (R) | Araç | Genel | Karar |
|---|---|:---:|:---:|:---:|:---:|---|
| `v3_v8s_640_s0` | temel çizgi, 640 | 0,792 | 0,621 (0,556) | 0,823 | 0,745 | — |
| **`v3_v8s_1024_s0`** | **imgsz 1024** | 0,801 | **0,722 (0,645)** | 0,849 | **0,791** | **Son model** |
| `v3_v8s_1024_s1` | seed 1 | 0,835 | 0,707 (0,613) | 0,857 | 0,800 | Gürültü ölçümü |
| `v3_v8m_1024_s0` | v8m (büyük model) | 0,803 | 0,700 (0,631) | 0,839 | 0,780 | Kazanmadı |
| `v3_v8s_1024_nobirds_s0` | BIRDSAI çıkarıldı | 0,793 | 0,700 (0,677) | 0,819 | 0,771 | Kazanç yok |
| `v4_v8s_1024_s0` | + karlı BAMBI uçuşları | 0,785 | 0,671 (0,590) | 0,838 | 0,765 | Reddedildi |
| `v4_v8s_1024_s1` | + karlı BAMBI, seed 1 | 0,817 | 0,699 (0,663) | 0,849 | 0,788 | Reddedildi |

Son modelin mAP50-95 değeri 0,403'tür (640'ta 0,374).

### 7.1 Çözünürlük: 640 → 1024 (kalıcı karar)

Hayvan mAP50 **+0,10** (0,621 → 0,722), recall +0,09 arttı. Bu fark, aşağıda ölçülen seed gürültüsünün çok üstünde. Araç +0,026 arttı, insan neredeyse aynı kaldı. BAMBI kareleri gerçekten 1024 piksel olduğu için büyük girdi gerçek ayrıntı kazandırıyor. HIT-UAV kareleri ise 640×512; 1024'e büyütmek yeni piksel eklemiyor, bu yüzden insan sınıfı gelişmedi.

### 7.2 Seed gürültüsü ve karar kuralı

Aynı ayar yalnız farklı seed ile tekrar eğitildi (`s1`). Farklar: **insan 0,034**, hayvan 0,015, araç 0,008. Yani tek bir eğitimde 0,02'lik bir fark güvenilir değil. Bundan sonraki kararlar için kural:

- Fark **≥ 0,04** ise tek koşu yeter.
- Fark **0,015–0,04** arasındaysa ikinci seed koşulur ve **iki seed ortalaması** kıyaslanır (v3 ortalaması: insan 0,818 / hayvan 0,715 / araç 0,853 / genel 0,796).

### 7.3 Büyük model (v8m@1024): kapasite darboğaz değil

v8m, v8s'ten **daha iyi değil** (hayvan 0,700 / 0,722) ve T4'te **2,6× daha yavaş** (53,6 ms / 20,6 ms). En iyi epoch 40'ta erken durdu; büyük model sınırlı veride erken doyuyor. Danışmanın "nöron sayısını artır" önerisinin cevabı: **darboğaz modelin kapasitesi değil, veri.** Bu yüzden YOLO11m denemesi atlandı.

### 7.4 BIRDSAI ablasyonu: BIRDSAI kalır

BIRDSAI (savana, çok küçük hayvanlar, farklı kamera) çıkarılarak eğitildi. Hayvan 0,700 ile gürültü bandında kaldı, kazanç yok. **BIRDSAI veride kalır.** (Hafta 9'daki ilk ablasyon veri hattı hatası yüzünden geçersizdi; bu doğru tekrarıdır.)

### 7.5 Olumsuz sonuç: karlı BAMBI verisi hayvan doğruluğunu düşürdü

**Amaç:** Video 55 (karlı zeminde geyik) en zor test sahnesiydi. Eğitime BAMBI'nin resmî train bölmesinden **15 karlı uçuş** (851 yeni kare, +3.133 hayvan kutusu) eklendi → `sayzek_v4`. Test seti değişmedi (parmak izi aynı); test konumlarındaki uçuşlar hariç tutuldu.

**Sonuç:** Hayvan doğruluğu **düştü**. İki seed ortalaması 0,715 → **0,685**. En kötüsü tam hedeflenen sahnede: video 55 sahnesinde hayvan mAP50 0,722 → **0,440**. `sayzek_v4` reddedildi, son model v3 ile eğitilmiş olan kaldı.

**Kök neden:** BAMBI etiketlerinde bir görünürlük sütunu var (1,0 açıkta / 0,5 ağaç altında gizli). Yeni karlı uçuşlardaki kutuların **%74'ü ağaç altında gizli** hayvanlardı. "Karlı" bayrağı uçuşun karlı bir günde yapıldığını söylüyor, açık kar sahnesi olduğunu değil. Video 55 testindeki hayvanların ise %86'sı açıkta. Yani eklenen veri, hedeflenen sahneye (açık karda geyik) benzemiyordu. Olası açıklama (ayrıca ölçülmedi): model, ağaç altındaki soluk izleri de hayvan saymayı öğrendi ve bu, açık kar zeminde lekelerle ayrımı zorlaştırdı. 851 karenin yalnız 116'sında tüm hayvanlar açıktaydı; bu yüzden süzülmüş bir v4b denemesi de yapılmadı.

**Ders:** Veri seçiminde hava/mevsim bayrağı yetmez. **Sahne türü ve görünürlük oranı ölçülmeli**, aday uçuşlar test sahnesine bu ölçütlerle benzetilmeli.

---

## 8. Sonuç

- Son model **`v3_v8s_1024_s0`**: YOLOv8s, imgsz 1024, `sayzek_v3`. Test sonuçları Hafta 8'de, takip Hafta 9'da, laptop hızı ve ONNX biçimleri Hafta 10'da.
- En büyük kazanç **çözünürlükten** geldi (+0,10 hayvan). Büyük model ve ek veri denemeleri kazanç getirmedi.
- Hayvan mAP50 hedefi (≥ 0,75) **tutturulamadı** (0,722). Kalan darboğaz veri: test sahnesine benzeyen, açıkta ve iyi etiketli termal hayvan verisi.

**Durum:** Tamamlandı.
