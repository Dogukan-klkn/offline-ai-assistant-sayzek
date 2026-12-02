# HAFTA 9 — Çoklu Nesne Takibi (ByteTrack) Entegrasyonu

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 9
**Çıktı:** Tespit + takip entegre çıkarım hattı ve takip değerlendirmesi
**Son güncelleme:** 2026-12-02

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
| `new_track_thresh` | 0,25 | **0,30** | Tek karelik sıcak noktalar yeni ID açmasın |
| `track_buffer` | 30 | **60** | Kaybolan iz ~2 sn bekletilir; ağaç altına girip çıkan hayvan aynı ID'yi korur |
| `match_thresh` | 0,8 | 0,8 | Eşleştirme maliyet eşiği |

Tespit eşiği (`--conf 0.10`), ByteTrack'in 2. turu çalışabilsin diye düşük tutulur. Yanlış alarmları ByteTrack'in iz başlatma eşiği süzer.

### 3.2 Sayım kuralı

Bir iz **en az 10 karede** (~0,33 sn) görüldüyse sayılır. İzin sınıfı, iz boyunca en sık tahmin edilen sınıftır. Bu kural, tek karelik titreşimlerin sayımı şişirmesini engeller.

### 3.3 Kullanım

```bash
# Takip (video + MOT + özet üretir)
python tracking/track.py --weights runs/detect/fixed_v8s/weights/best.pt \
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

> Tespit modeli: `fixed_v8s` (hayvan mAP50 0,617). Takip sonuçları aşağıya işlenecek.

| Video | Kare | MOTA | IDF1 | IDSW | MT / ML | Sayım (gerçek / takip) | FPS |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 55 — kızıl geyik | | | | | | | |
| 276 — yaban domuzu | | | | | | | |

---

## 6. Bu Hafta Tespit Modelinde Yapılan Düzeltme

Takibin kalitesi doğrudan tespit modeline bağlıdır. Bu nedenle 9. haftada hayvan sınıfındaki düşük recall da incelendi.

- **Bulgu:** BAMBI'nin "matched" alt kümesinde yalnızca RGB-termal eşleştirmesi kabul edilen hayvanlar etiketliydi. Görünen hayvanların yaklaşık yarısı **etiketsizdi**; aynı karelerde tam etiketlerde 1,88 kat kutu vardı. Model, etiketsiz geyikleri "arka plan" olarak öğreniyordu.
- **Düzeltme:** BAMBI'nin tam takip etiketleri, anahtar kareler arası doğrusal enterpolasyonla birleştirildi: +14.729 hayvan kutusu. Siyah lens kenarına düşen kutular atıldı.
- **Sonuç** (düzeltilmiş test seti, aynı model mimarisi):

| Hayvan | Eski etiketler | Düzeltilmiş etiketler |
|---|:---:|:---:|
| Recall | 0,326 | **0,529** |
| mAP50 | 0,546 | **0,617** |
| Genel mAP50 | 0,803 | **0,833** |

- **Kontrol deneyleri** (devam ediyor): BIRDSAI'siz veri seti (`fixed_v8s_nobirds`) ve daha büyük model (`fixed_v8m`, danışman önerisi).

---

## 7. Sonraki Adım (Hafta 10)

Takip hattı ONNX / INT8 nicemlenmiş modelle çalıştırılıp hız–doğruluk ölçülecek. Termal görüntü iyileştirme (CLAHE) adımı hattın başına eklenecek.
