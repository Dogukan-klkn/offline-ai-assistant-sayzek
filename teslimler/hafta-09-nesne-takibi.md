# HAFTA 9 — Çoklu Nesne Takibi (ByteTrack) Entegrasyonu

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 9
**Çıktı:** Tespit + takip entegre çıkarım hattı ve takip değerlendirmesi
**Son güncelleme:** 2026-12-10 (Faz 5: son model `v3_v8s_1024_s0` ve yeni ByteTrack eşiğiyle yeniden ölçüldü)

---

## 1. Amaç

Tespit modeli her kareyi birbirinden bağımsız değerlendirir. "Bu karede 3 geyik var" diyebilir, ama "bu geyik 30 saniyedir burada" ya da "bölgeden toplam 12 farklı hayvan geçti" diyemez. Bu hafta tespit çıktıları **ByteTrack** algoritmasına bağlandı. Böylece:

- her nesneye videonun tamamında **kalıcı bir kimlik (ID)** atanıyor,
- nesnenin **yörüngesi** çıkarılıyor,
- **benzersiz nesne sayımı** yapılabiliyor (aynı geyik 100 karede görünse de bir kez sayılır).

Kural motoru (bölge ihlali, sayım eşiği) ve VLM asistanı bu kimlikli olay akışını girdi olarak kullanacak.

---

## 2. Neden ByteTrack? (Hafta 2 kararı)

Klasik takipçiler düşük güven skorlu tespitleri atar. ByteTrack tespitleri skora göre iki gruba ayırır:

1. **1. tur:** Yüksek skorlu tespitler, mevcut izlerle eşleştirilir (Kalman filtresiyle tahmin edilen konum + IoU).
2. **2. tur:** Eşleşmeyen izler, **düşük skorlu** tespitlerle tekrar denenir.

Termal İHA görüntüsünde ağaç altına giren ya da yarı örtülen bir hayvanın tespit skoru düşer. ByteTrack bu tespiti atmadığı için hayvanın ID'si kopmaz. Algoritmada görünüm (re-ID) ağı yoktur, bu yüzden hafiftir ve çevrimdışı/uç cihaz çalışmasına uygundur.

---

## 3. Takip Hattı

```
video karesi ─► (BAMBI ise sol termal yarı) ─► YOLOv8 tespiti (conf ≥ 0.10)
            ─► ByteTrack (configs/bytetrack.yaml) ─► ID'li kutular
            ─► video çıktısı + MOT dosyası + sayım özeti
```

| Dosya | Görev |
|---|---|
| `tracking/track.py` | Videoyu işler; ID'li kutuları, iz çizgilerini ve sayaçları çizer; MOT formatında sonuç ve özet yazar |
| `tracking/eval_mot.py` | Takip sonucunu BAMBI'nin gerçek takip etiketleriyle karşılaştırır (MOTA, IDF1, …) |
| `configs/bytetrack.yaml` | Projeye göre ayarlanmış ByteTrack parametreleri |

Tespit modeli takipten bağımsızdır: `--weights` ile herhangi bir eğitilmiş model takılabilir. Daha iyi bir tespit modeli eğitildiğinde takip hattı değişmeden kullanılır.

### 3.1 ByteTrack ayarları

| Parametre | Varsayılan | Proje | Gerekçe |
|---|:---:|:---:|---|
| `track_high_thresh` | 0,25 | 0,25 | 1. tur eşiği |
| `track_low_thresh` | 0,10 | 0,10 | Düşük skorlu (örtülü) hayvanları 2. turda kurtarır |
| `new_track_thresh` | 0,25 | **0,60** | Yalnız güvenli tespit yeni ID açar; karlı zeminde sahte izleri keser (ilk sürümde 0,30 idi, bkz. 5.2) |
| `track_buffer` | 30 | **60** | Kaybolan iz ~2 sn bekletilir; ağaç altına girip çıkan hayvan aynı ID'yi korur |
| `match_thresh` | 0,8 | 0,8 | Eşleştirme maliyet eşiği |

Tespit eşiği (`--conf 0.10`), ByteTrack'in 2. turu çalışabilsin diye düşük tutulur. Yanlış alarmları ByteTrack'in iz başlatma eşiği (`new_track_thresh`) süzer. Düşük skorlu tespitler var olan izi sürdürebilir ama yeni iz açamaz.

### 3.2 Sayım kuralı

Bir iz **en az 10 karede** (~0,33 sn) görüldüyse sayılır. İzin sınıfı, iz boyunca en sık tahmin edilen sınıftır. Bu kural, tek karelik titreşimlerin sayımı şişirmesini engeller.

### 3.3 Kullanım

```bash
# Takip (video + MOT + özet üretir)
python tracking/track.py --weights models/v3_v8s_1024_s0.pt --imgsz 1024 \
    --source data/raw/bambi-full/test_videos/55_matched_processed.mp4 --device 0

# Değerlendirme
python tracking/eval_mot.py \
    --pred runs/track/55_matched_processed/55_matched_processed_mot.txt \
    --gt data/raw/bambi-full/test_videos/55_gt.txt \
    --video data/raw/bambi-full/test_videos/55_matched_processed.mp4
```

---

## 4. Değerlendirme Yöntemi

BAMBI veri seti, videolar için **insan tarafından etiketlenmiş takip kimlikleri** (MOT formatı) içerir. Bu sayede takip, görsel izlenimle değil **standart MOT metrikleriyle** ölçülebiliyor.

- **Test videoları:** BAMBI'nin **resmî test bölmesinden** uçuş 55 (kızıl geyik + insan) ve uçuş 276 (yaban domuzu). İkisi de tespit modelinin eğitiminde **hiç kullanılmadı**.
- **Gerçek etiketler:** Anahtar kareler arası doğrusal enterpolasyonla her kare için tamamlanır. Bu, BAMBI'nin resmî yöntemi ve eğitim verisiyle aynı kural.
- **Eşleşme:** IoU ≥ 0,5 ve aynı sınıf.
- **Değerlendirilen kareler:** Yalnız en az bir gerçek izin bulunduğu (etiketli) bölümler; bkz. Bölüm 5'teki not.
- **Yok sayılan bölgeler:** 'Unknown' etiketli nesneler ve siyah lens kenarına düşen kutular doğru da yanlış da sayılmaz.

| Metrik | Anlamı |
|---|---|
| **MOTA** | 1 − (kaçırılan + yanlış alarm + ID değişimi) / gerçek nesne; genel takip başarısı |
| **IDF1** | Nesnenin ne kadar süre **doğru ID ile** takip edildiği; ID tutarlılığının ana ölçütü |
| **IDSW** | Bir nesnenin ID'sinin değiştiği an sayısı |
| **MT / ML** | İzinin ≥ %80'i takip edilen / ≤ %20'si takip edilen nesne sayısı |
| **Sayım** | Gerçek benzersiz nesne sayısı ile takipçinin saydığı |

Metrik kodu, sonucu elle hesaplanabilen yapay senaryolarla doğrulandı (mükemmel takip, ID değişimi, kaçırma, yanlış sınıf, yok sayma bölgesi).

---

## 5. Sonuçlar

### 5.1 Son sonuçlar (Faz 5)

> Tespit modeli: **`v3_v8s_1024_s0`** (YOLOv8s, imgsz 1024, `sayzek_v3` verisi; hayvan mAP50 0,722, bkz. Hafta 8). ByteTrack: `configs/bytetrack.yaml`, `new_track_thresh 0,60`. Ölçüm yalnız etiketli bölümlerde, IoU ≥ 0,5.

| Video | Değerlendirilen kare | MOTA | IDF1 | Recall | Precision | IDSW | MT / ML (gerçek iz) | Sayım (gerçek / takip) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 276 — yaban domuzu | 2.906 | **0,611** | **0,792** | 0,843 | 0,785 | 5 | 25 / 8 (40 iz) | 40 / 47 |
| 55 — kızıl geyik, karlı zemin | 2.843 | **0,315** | **0,609** | 0,597 | 0,680 | 5 | 11 / 6 (28 iz) | 27 / 44 |

Çıktılar: `runs/track/v3_1024_t60_55/` ve `runs/track/v3_1024_t60_276/` (işaretli takip videosu, MOT dosyası, metrikler, özet; git dışı).

**Hız.** Laptopta (RTX 3050 4 GB) son modelle tespit + takip **36 FPS (FP32) / 54 FPS (FP16)** ölçüldü (video 276, ±%20 saat/güç oynaması). Gerçek zaman için 15 FPS hedefi rahat aşılıyor. Ayrıntılı gecikme tablosu ve ONNX karşılaştırması Hafta 10 belgesindedir. (`track.py` iz çizip video da yazdığı için kendi raporladığı FPS bundan düşüktür.)

### 5.2 Gelişim: ilk sürüm → son sürüm

Her adımda tek şey değişti. Videolar ve ölçüm yöntemi aynıdır.

| Adım | 276 MOTA | 276 IDF1 | 276 IDSW | 276 sayım | 55 MOTA | 55 IDF1 | 55 Recall | 55 sayım |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| İlk sürüm: `fixed_v8s_nobirds` @640, eşik 0,30 | 0,539 | 0,724 | 16 | 40 / 55 | −0,137 | 0,253 | 0,239 | 27 / 51 |
| Son model @1024, eşik 0,30 | 0,578 | 0,780 | 18 | 40 / 57 | −0,038 | 0,524 | 0,640 | 27 / 89 |
| **Son model @1024, eşik 0,60** | **0,611** | **0,792** | **5** | **40 / 47** | **0,315** | **0,609** | 0,597 | **27 / 44** |

- **1024 çözünürlüklü model** karlı videoda recall'u 0,24'ten 0,64'e çıkardı. Bulunamayan geyik sorunu büyük ölçüde çözüldü. Ama karda çok sayıda **yanlış alarm** belirdi (precision 0,49, 65 sahte araç izi), MOTA hâlâ negatifti.
- **Eşik taraması** (Faz 4.2): Tespitler önbelleğe alındı, ByteTrack 39 farklı ayarla çevrimdışı yeniden oynatıldı. Belirleyici parametre `new_track_thresh` çıktı. 0,30 → 0,60 ile video 55'te yanlış alarm 4.658'den 1.938'e, sahte araç izi 65'ten 9'a indi. MOTA −0,037'den 0,315'e çıktı. Video 276 da aynı yönde iyileşti, ID değişimi 18'den 5'e düştü. (Tablodaki sayılar `track.py` + `eval_mot.py` ile ölçüldü; tarama sırasındaki sayılarla ±0,005 içinde örtüşüyor.)
- Etkisiz bulunanlar: `track_buffer` 30/60/90 (60 kaldı), `conf`/`track_high_thresh` 0,10–0,20 / 0,25–0,45 arası (fark küçük, 0,10/0,25 kaldı), araca özel 0,5 eşiği (+0,004, eklenmedi). 0,70'te 276 recall'u 0,72'ye düşüyor.

> **Uyarı (dürüst raporlama):** Eşik, **test videoları üzerinde** seçildi; etiketli başka takip videosu yok. İki videoda da aynı yönde iyileşme görüldüğü ve tek bir parametre değiştiği için kabul edildi. Yine de bu sayılar, tamamen görülmemiş videolarda biraz iyimser olabilir.

**Değerlendirme notu: BAMBI videoları bölüm bölüm etiketlidir.** Video 55'in 17.664 karesinin yalnız 2.843'ünde, video 276'nın 7.789 karesinin 2.906'sında etiketli iz vardır. Etiketsiz bölümlerde de gerçek hayvanlar görünür. Örneğin video 55'in 6300. karesinde model, etiketi olmayan ~10 geyiklik bir sürüyü doğru takip ediyor. Tüm kareler değerlendirilseydi bu doğru tespitler yanlış alarm sayılırdı (video 55'te ilk ölçümde MOTA −2,57 çıkmıştı). Bu yüzden ölçüm yalnız etiketli bölümlerde yapıldı; seyrek etiketli videolarda standart uygulama budur.

**Yorum:**

- **ID tutarlılığı iyi.** İki videoda da yalnız 5'er ID değişimi var. Video 276'da IDF1 0,79: bir hayvan, görüldüğü sürenin büyük kısmında aynı ID ile izleniyor.
- **Karlı sahne hâlâ en zor durum.** Video 55'te recall 0,60: güneşte ısınmış kar lekeleri geyiklere çok benziyor. Bu sahne için ek veri denemesi (karlı BAMBI uçuşları) sonuç vermedi; nedeni Hafta 7'de anlatılıyor.
- **Sayım hâlâ fazla çıkıyor ama çok azaldı.** 276'da 40 gerçek domuz için 47 ID (önce 55–57), 55'te 27 için 44 (önce 51–89). Kalan fazlalığın ana nedeni uzun örtülme (ağaç altı) sonrası yeni ID ve drone hareketidir. ByteTrack kamera hareketini telafi etmez (bkz. Bölüm 7).

## 6. Bu Hafta Tespit Modelinde Yapılan Düzeltme

Takibin kalitesi doğrudan tespit modeline bağlıdır. Bu nedenle 9. haftada hayvan sınıfındaki düşük recall da incelendi.

- **Bulgu:** BAMBI'nin "matched" alt kümesinde yalnızca RGB-termal eşleştirmesi kabul edilen hayvanlar etiketliydi. Görünen hayvanların yaklaşık yarısı **etiketsizdi**; aynı karelerde tam etiketlerde 1,88 kat kutu vardı. Model, etiketsiz geyikleri "arka plan" olarak öğreniyordu.
- **Düzeltme:** BAMBI'nin tam takip etiketleri, anahtar kareler arası doğrusal enterpolasyonla birleştirildi: +14.729 hayvan kutusu. Siyah lens kenarına düşen kutular atıldı.
- **Sonuç** (eski test seti, 1.303 görüntü, imgsz 640; aynı model mimarisi):

| Hayvan | Eski etiketler | Düzeltilmiş etiketler |
|---|:---:|:---:|
| Recall | 0,326 | **0,529** |
| mAP50 | 0,546 | **0,617** |
| Genel mAP50 | 0,803 | **0,833** |

- **BIRDSAI ablasyonu — ilk deneme geçersizdi, doğru şekilde tekrarlandı:** `fixed_v8s_nobirds` koşusunda `prepare_dataset.py` çıktı klasörünü temizlemediği için BIRDSAI görüntüleri işlenmiş veride kalmıştı; iki koşu fiilen aynı veriyle eğitildi (0,617 ↔ 0,619 farkı yalnız rastgelelik). Hata giderildi ve ablasyon `sayzek_v3` üzerinde 1024'te tekrarlandı: BIRDSAI'siz model daha iyi değil (hayvan 0,700 / 0,722) → **BIRDSAI kalır**. Ayrıntılar Hafta 7'de.
- **Büyük model kontrolü** (danışman önerisi) yapıldı: v8m@1024 kazanmadı (hayvan 0,700, 2,6× yavaş). Ayrıntılar Hafta 7'de.

> Bu bölümdeki 0,5–0,6 düzeyindeki hayvan sayıları **eski test setine** aittir. Son model `sayzek_v3` test setinde ölçüldü (Hafta 8); iki test seti farklı olduğu için sayılar doğrudan kıyaslanamaz.

---

## 7. Sonuç ve Kalan Sınırlılıklar

- Takip hattı son modelle çalışıyor ve backend'e (Hafta 11) aynı `configs/bytetrack.yaml` ile bağlı.
- ONNX dışa aktarma ve hız ölçümleri Hafta 10'da yapıldı. CLAHE iyileştirmesi hatta eklendi (varsayılan kapalı, Hafta 11).
- **Bilinen sınırlılıklar:** ByteTrack kamera hareketini telafi etmiyor; BoT-SORT + GMC karşılaştırması ve insan/araç için takip testi (etiketli video yok) **yapılmadı**, gelecek çalışma olarak kaldı. Eşik test videolarında seçildi (bkz. 5.2 uyarısı).

**Durum:** Tamamlandı.
