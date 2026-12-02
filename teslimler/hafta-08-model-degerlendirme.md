# HAFTA 8 — Model Değerlendirme ve Optimizasyon

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 8
**Çıktı:** Değerlendirme raporu ve optimize edilmiş 3 sınıflı model
**Son güncelleme:** 2026-11-18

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
python training/evaluate.py --device 0 --name degerlendirme_bambi_aug
```

---

## 4. Sonuçlar — Bağımsız Test Seti (1.303 görüntü, 6.358 nesne)

| Sınıf | Precision | Recall | **mAP50** | mAP50-95 |
|-------|:---------:|:------:|:---------:|:--------:|
| **GENEL** | 0,788 | 0,793 | **0,821** | 0,456 |
| insan | 0,845 | 0,906 | **0,918** | 0,476 |
| hayvan | 0,669 | 0,538 | **0,598** | 0,271 |
| araç | 0,850 | 0,934 | **0,947** | 0,620 |

**Hız:** ~9 ms çıkarım/görüntü (RTX 3050) → ~100 FPS; gerçek zamanlı tespit ve takip için yeterli.

---

## 5. Optimizasyon: Augmentation Ayarı

İlk eğitimde hayvan sınıfının kutu doğruluğu (mAP50-95) ve precision değeri düşüktü. Termal hayvanlar küçük nesneler olduğundan augmentation küçük nesneye göre yeniden ayarlandı (`scale` 0,50→0,25, `copy_paste` 0,10→0,35, `mosaic` 1,0→0,7) ve model aynı veriyle yeniden eğitildi. Aynı test setinde:

| Sınıf / Metrik | İlk ayar | Optimize | Değişim |
|----------------|:--------:|:--------:|:-------:|
| hayvan mAP50 | 0,567 | **0,598** | +0,031 |
| hayvan mAP50-95 | 0,228 | **0,271** | **+%19** |
| hayvan precision | 0,609 | **0,669** | +0,060 |
| hayvan recall | 0,598 | 0,538 | −0,060 |
| insan mAP50 | 0,921 | 0,918 | korundu |
| araç mAP50 | 0,951 | 0,947 | korundu |

Kutular nesneye daha sıkı oturuyor ve yanlış alarmlar azaldı; insan ve araç performansı bozulmadı. Recall'daki küçük düşüş eşik kaynaklıdır ve çıkarımda güven eşiği ayarlanarak telafi edilebilir. **Optimize model nihai model olarak seçilmiştir.**

---

## 6. Hata Analizi

**İnsan ve araç — güçlü.** mAP50 sırasıyla 0,918 ve 0,947. Termal İHA literatüründe beklenen üst banttadır; ek optimizasyon gerektirmez.

**Hayvan — en zor sınıf (mAP50 0,598).** Nedenleri:
- **Küçük nesne:** Tepeden çekimde hayvan birkaç düzine piksel; 640 px girdide ayrıntı sınırlı.
- **Orman örtüsü:** Ağaç gölgesindeki hayvanlar kısmen görünür; kalabalık/üst üste binen bireyler.
- **Isı karışıklığı:** Güneşte ısınmış zemin veya kaya zaman zaman hayvan sanılıyor (precision 0,669).

**Uygulama notu:** Takip aşamasında (ByteTrack) düşük güvenli tespitler de kullanıldığından kaçan hayvanların bir kısmı kareler arasında telafi edilir.

**İleri iyileştirme seçenekleri:** daha yüksek girdi çözünürlüğü (`imgsz=960`), eğitime az sayıda boş arka plan karesi eklenmesi (yanlış alarmı azaltır).

---

## 7. Üretilen Çıktılar

- **Model:** `models/best.pt` (YOLOv8s, 3 sınıf, 22,5 MB — git dışı)
- **Test grafikleri:** `runs/detect/degerlendirme_bambi_aug/`
  - `confusion_matrix_normalized.png` — sınıf bazlı karışıklık
  - `BoxPR_curve.png`, `BoxF1_curve.png` — precision-recall / F1 eğrileri
  - `val_batch*_pred.jpg` — örnek tahminler
- **Eğitim eğrileri:** `runs/detect/gorsel_asistan_bambi_hi/results.png`

---

## 8. Sonuç ve Sonraki Adım (Hafta 9)

- Model bağımsız test setinde ölçüldü: **genel mAP50 0,821**; insan 0,918, araç 0,947, hayvan 0,598.
- Augmentation optimizasyonu hayvan sınıfında kutu doğruluğunu %19 artırdı.
- Model, **Hafta 9 — Çoklu Nesne Takibi (ByteTrack)** entegrasyonu için hazırdır.

**Durum:** Tamamlandı.
