# HAFTA 8 — Model Değerlendirme ve Optimizasyon

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 8
**Çıktı:** Değerlendirme raporu ve 3 sınıflı son model (`models/v3_v8s_1024_s0.pt`)
**Son güncelleme:** 2026-12-10 (Faz 5: yeni test seti `sayzek_v3` ve son model sonuçları; bkz. Bölüm 4)

---

## 1. Amaç

Hafta 7'de eğitilen modeli, eğitimde **hiç görülmemiş bağımsız test seti** üzerinde objektif metriklerle (precision, recall, mAP, karışıklık matrisi) değerlendirmek, hata analizi yapmak ve iyileştirme kararlarını gerekçelendirmek.

---

## 2. Kapsam Kararı: Termal Tutarlılık ve Sınıf Seçimi

Proje tanımı, modelin **termal kameralar (özellikle İHA) ile alınan görüntülerle** eğitilmesini şart koşar.

- **Aktif sınıflar:** insan, hayvan, araç — hepsi termal İHA verisiyle eğitildi.
- **Silah ve teçhizat:** Halka açık termal veri seti yoktur; ayrıca bu nesneler İHA termal görüntüsünde belirgin ısı imzası taşımaz. RGB veri eklemek termal modele farklı bir domain karıştırmak anlamına geleceğinden bu iki sınıf **gelecek çalışma** olarak bırakılmıştır.

---

## 3. Değerlendirme Hattı (`training/evaluate.py`)

- Modeli **test bölümünde** ölçer (`--split val/train` ile değiştirilebilir).
- Genel ve **sınıf bazında** P / R / mAP50 / mAP50-95 tablosu üretir.
- Karışıklık matrisi ve PR / F1 / P / R eğrilerini `runs/detect/<name>/` altına kaydeder.

```bash
python training/evaluate.py --weights models/v3_v8s_1024_s0.pt --imgsz 1024 --device 0 --name son_model
```

---

## 3b. Test Seti: `sayzek_v3` (sabit, Faz 5)

İlk değerlendirmeden sonra test setinde bir **sızıntı** bulundu. HIT-UAV (insan ve araç verisi) görüntü düzeyinde rastgele bölünmüştü. Aynı uçuşun ardışık, neredeyse aynı kareleri hem eğitimde hem testteydi: 18 oturumun 18'i de iki tarafa dağılmıştı. Bu yüzden ilk testteki insan 0,92 / araç 0,95 değerleri şişkindi.

Düzeltme:

- HIT-UAV **oturum düzeyinde** yeniden bölündü. Gece/gündüz, irtifa ya da açı başa döndüğünde yeni oturum sayıldı (16 oturum). Bölme, olası bütün atamalar arasında **dengeli tam arama** ile seçildi: her gece/gündüz katmanında görüntü, insan ve araç paylarının 70/10/20'ye en yakın olduğu atama; testte tüm irtifalar var. Seçimde model skoru kullanılmadı, yalnız sayımlar.
- HIT-UAV'daki **bisiklet sınıfı eşlenmedi** (çoğu park hâlinde; ilk sürümde test aracının ~%41'i bisikletti).
- BAMBI bölmesi değişmedi (video düzeyinde, resmî test uçuşları).

| `sayzek_v3` | Görüntü | İnsan | Hayvan | Araç |
|---|:---:|:---:|:---:|:---:|
| **Test** | **1.320** (BAMBI 732 + HIT-UAV 588) | 1.865 | 4.219 | 1.931 |
| Doğrulama | 988 | 1.268 | 2.843 | 357 |
| Eğitim | 7.371 | — | 28.248 | — |

Test bölümünün md5 parmak izi (`8605445231cd99ea61ea2eaa7a9f0230`) her veri paketinde ve her değerlendirmede kontrol edilir. Sonraki bütün deneyler bu sabit testte ölçüldü.

> **Kıyaslanamazlık uyarısı:** Bölüm 4b, 5 ve 6'daki sayılar **eski test setine** (1.303 görüntü, sızıntılı HIT-UAV bölmesi, imgsz 640) aittir. Yeni test setindeki sayılarla **doğrudan kıyaslanamaz**. Örneğin insan mAP50'nin 0,918'den 0,801'e "düşmesi" bir gerileme değil, sızıntının kalkmasıdır. Hayvan sınıfı (BAMBI testi aynı kaldı) kısmen kıyaslanabilir; ancak arada etiket düzeltmesi de yapıldı (Hafta 9, Bölüm 6).

---

## 4. Son Sonuçlar — `sayzek_v3` Test Seti (1.320 görüntü, 8.015 nesne)

Model: **`v3_v8s_1024_s0`** (YOLOv8s, imgsz 1024; eğitim ayrıntıları Hafta 7). Değerlendirme: conf 0,001, NMS IoU 0,6, imgsz 1024. Laptopta (RTX 3050) yeniden ölçüldü; Colab'daki ölçümle aynı sonucu verdi.

| Sınıf | Precision | Recall | **mAP50** | mAP50-95 |
|-------|:---------:|:------:|:---------:|:--------:|
| **GENEL** | 0,829 | 0,727 | **0,791** | 0,403 |
| insan | 0,783 | 0,755 | **0,801** | 0,394 |
| hayvan | 0,874 | 0,646 | **0,722** | 0,269 |
| araç | 0,832 | 0,780 | **0,849** | 0,546 |

**Rastgelelik payı:** Aynı ayar yalnız farklı seed ile eğitildiğinde (`s1`) insan 0,835 / hayvan 0,707 / araç 0,857 / genel 0,800 çıktı. Sınıf sonuçları koşudan koşuya **insan için 0,034'e kadar** oynuyor. Bu yüzden tek koşuda 0,02'lik farklar anlamlı değil (karar kuralı Hafta 7, Bölüm 7.2).

**Hedeflerle karşılaştırma:**

| Hedef | Son model | Durum |
|---|:---:|:---:|
| Hayvan mAP50 ≥ 0,75 | 0,722 | Tutmadı |
| Hayvan recall ≥ 0,70 | 0,646 | Tutmadı |
| İnsan / araç mAP50 ≥ 0,85 | 0,801 / 0,849 | Tutmadı (araç sınırda) |
| Laptop hızı ≥ 15 FPS | 36 FPS (FP32) / 54 FPS (FP16), tespit + takip | Tuttu |

**Hata analizi (son model):**

- **Hayvan:** Precision yüksek (0,87), recall düşük (0,65): model bulduğuna çoğunlukla haklı, ama hayvanların üçte birini kaçırıyor. En zor sahne karlı zemindir: video 55 sahnesinde (kızıl geyik, kar) recall 0,635. 640'tan 1024'e geçiş recall'u 0,556'dan 0,645'e çıkardı. Daha büyük model (v8m) ve karlı ek veri ise iyileştirmedi (Hafta 7, Bölüm 7.3 ve 7.5). Kalan darboğaz veridir.
- **İnsan:** HIT-UAV kareleri 640×512 olduğu için 1024'e büyütmek yeni ayrıntı katmıyor; insan çözünürlükten kazanç sağlamadı.
- **Hayvan mAP50-95 düşük (0,269):** Kutu sınırları küçük nesnede birkaç piksel kayınca IoU hızla düşüyor. Sayım ve takip için mAP50 düzeyindeki yerleşim yeterli.

---

## 4b. İlk Sonuçlar — Eski Test Seti (1.303 görüntü, 6.358 nesne; kıyaslanamaz, tarihçe)

| Sınıf | Precision | Recall | **mAP50** | mAP50-95 |
|-------|:---------:|:------:|:---------:|:--------:|
| **GENEL** | 0,788 | 0,793 | **0,821** | 0,456 |
| insan | 0,845 | 0,906 | **0,918** | 0,476 |
| hayvan | 0,669 | 0,538 | **0,598** | 0,271 |
| araç | 0,850 | 0,934 | **0,947** | 0,620 |

**Hız (eski model, imgsz 640):** ~9 ms çıkarım/görüntü (RTX 3050). Son model (imgsz 1024) için hız ölçümleri Hafta 10'dadır.

---

## 5. Optimizasyon: Augmentation Ayarı (eski test seti)

İlk eğitimde hayvan sınıfının kutu doğruluğu (mAP50-95) ve precision değeri düşüktü. Termal hayvanlar küçük nesneler olduğundan augmentation küçük nesneye göre yeniden ayarlandı (`scale` 0,50→0,25, `copy_paste` 0,10→0,35, `mosaic` 1,0→0,7) ve model aynı veriyle yeniden eğitildi. Aynı test setinde:

| Sınıf / Metrik | İlk ayar | Optimize | Değişim |
|----------------|:--------:|:--------:|:-------:|
| hayvan mAP50 | 0,567 | **0,598** | +0,031 |
| hayvan mAP50-95 | 0,228 | **0,271** | **+%19** |
| hayvan precision | 0,609 | **0,669** | +0,060 |
| hayvan recall | 0,598 | 0,538 | −0,060 |
| insan mAP50 | 0,921 | 0,918 | korundu |
| araç mAP50 | 0,951 | 0,947 | korundu |

Kutular nesneye daha sıkı oturuyor ve yanlış alarmlar azaldı; insan ve araç performansı bozulmadı. Recall'daki küçük düşüş eşik kaynaklıdır ve çıkarımda güven eşiği ayarlanarak telafi edilebilir. Bu augmentation ayarı son modelde de kullanılmaktadır.

---

## 6. İlk Hata Analizi (eski model, eski test seti)

**İnsan ve araç — güçlü görünüyordu.** mAP50 sırasıyla 0,918 ve 0,947. Sonradan bu değerlerin HIT-UAV bölmesindeki sızıntıyla şişkin olduğu anlaşıldı (bkz. Bölüm 3b).

**Hayvan — en zor sınıf (mAP50 0,598).** Nedenleri:
- **Küçük nesne:** Tepeden çekimde hayvan birkaç düzine piksel; 640 px girdide ayrıntı sınırlı.
- **Orman örtüsü:** Ağaç gölgesindeki hayvanlar kısmen görünür; kalabalık/üst üste binen bireyler.
- **Isı karışıklığı:** Güneşte ısınmış zemin veya kaya zaman zaman hayvan sanılıyor (precision 0,669).

**Uygulama notu:** Takip aşamasında (ByteTrack) düşük güvenli tespitler de kullanıldığından kaçan hayvanların bir kısmı kareler arasında telafi edilir.

**İleri iyileştirme seçenekleri:** daha yüksek girdi çözünürlüğü, eğitime boş arka plan karesi eklenmesi. Çözünürlük önerisi uygulandı (imgsz 1024, hayvan +0,10; Hafta 7). Arka plan kareleri eklenmedi: elde boş mu yoksa etiketsiz mi olduğu belirsiz kareler vardı.

---

## 7. Üretilen Çıktılar

- **Son model:** `models/v3_v8s_1024_s0.pt` (YOLOv8s, 3 sınıf, imgsz 1024, 21,6 MB; git dışı). ONNX sürümleri Hafta 10'da.
- **Eski model:** `models/best.pt` (imgsz 640, eski veri) yalnız tarihçe içindir, kullanılmaz.
- **Değerlendirme çıktıları:** `runs/detect/<name>/` (karışıklık matrisi, PR/F1 eğrileri, örnek tahminler) ve `runs/quantize/v3_v8s_1024_s0/results.md` (biçim bazında test sonuçları).

---

## 8. Sonuç

- Son model, sızıntısız ve sabit `sayzek_v3` test setinde ölçüldü: **genel mAP50 0,791**; insan 0,801, hayvan 0,722, araç 0,849; mAP50-95 0,403.
- Eski test setindeki daha yüksek değerler (genel 0,821) sızıntılı bölmeden kaynaklanıyordu ve yeni sayılarla kıyaslanamaz.
- En zayıf sınıf hayvan; recall 0,65. Hedef (0,75 mAP50) tutturulamadı ve "bilinen sınırlılık" olarak raporlanıyor.

**Durum:** Tamamlandı.
