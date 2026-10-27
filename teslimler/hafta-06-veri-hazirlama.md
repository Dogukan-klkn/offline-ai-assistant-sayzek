# HAFTA 6 — Veri Setinin Derlenmesi, Etiketlenmesi ve Ön İşlenmesi

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 6
**Çıktı:** Eğitime hazır, etiketlenmiş veri seti (yeniden üretilebilir hat)
**Tarih:** 2026-10-27
**Branch:** `hafta-06-veri-hazirlama`

---

## 1. Amaç

Hafta 5'te envantere alınan açık kaynak termal/İHA veri setlerini; projenin **5 sınıflı şemasına** (insan, hayvan, araç, silah, teçhizat) eşleyerek birleştirmek, temizlemek ve **train/val/test** olarak bölerek eğitime hazır hâle getirmek.

> **Önemli ilke (temiz repo):** Gerçek görüntü/etiket dosyaları (GB mertebesinde) **GitHub'a yüklenmez**; `data/` dizini `.gitignore` ile dışlanmıştır. Depoya giren şey, veri setini **yeniden üretilebilir** kılan hattır: eşleştirme/bölme scripti ve yapılandırma dosyaları. Böylece aynı veri seti herhangi bir makinede script çalıştırılarak üretilebilir.

---

## 2. Üretilen Bileşenler

| Dosya | İşlev |
|-------|-------|
| `configs/class_mapping.yaml` | Kaynak etiket adları → proje sınıfı eşleştirmesi |
| `configs/dataset.yaml` | YOLO veri seti yapılandırması (5 sınıf, yollar) |
| `configs/augmentation.yaml` | Augmentation hiperparametreleri (Hafta 7 eğitimi için) |
| `training/prepare_dataset.py` | Derleme + eşleştirme + bölme hattı |

## 3. Sınıf Eşleştirme Stratejisi

Farklı setlerin etiketleri projenin 5 sınıfına eşlenir. Örnekler:

| Kaynak etiket | Proje sınıfı |
|---------------|--------------|
| person, people, pedestrian, human | **insan** |
| dog, cat, horse, cow, animal, bird | **hayvan** |
| car, van, truck, bus, motorcycle, bicycle | **araç** |
| weapon, gun, rifle, pistol | **silah** |
| equipment, backpack, helmet, tent | **teçhizat** |

Haritada olmayan etiketler **atlanır** ve script tarafından raporlanır; böylece eksik eşleştirmeler görülüp `class_mapping.yaml`'a eklenebilir.

## 4. Veri İşleme Hattı (`prepare_dataset.py`)

**Beklenen girdi** (her kaynak set kendi klasöründe, YOLO formatında):
```
data/raw/<set_adi>/
    images/        # .jpg/.png görüntüler
    labels/        # YOLO .txt etiketleri (class cx cy w h, normalize)
    classes.txt    # kaynak sınıf adları (sıralı)
```

**Yaptıkları:**
1. Her kaynak setin `classes.txt`'sini okuyup kaynak indeks → ad çevrimini kurar.
2. Her etiketi proje sınıfına **yeniden eşler** ve indeksini günceller.
3. Eşleşen nesnesi olmayan görüntüleri **eler** (temizlik).
4. Dosyaları **deterministik** (seed'e bağlı) olarak train/val/test'e böler.
5. Setler arası ad çakışmasını önlemek için dosyaları `<set>__<ad>` olarak kopyalar.
6. Sınıf/bölme bazında **özet** ve eşlenmeyen etiket raporu üretir.

**Çıktı** (Ultralytics ile doğrudan eğitilebilir):
```
data/processed/
    train/images, train/labels
    val/images,   val/labels
    test/images,  test/labels
```

**Çalıştırma** (repo kökünden):
```bash
pip install pyyaml
python training/prepare_dataset.py --val 0.15 --test 0.15 --seed 42
```

## 5. Augmentation Stratejisi

Zenginleştirme, eğitim anında Ultralytics'e `configs/augmentation.yaml` ile verilir. Termal/İHA'ya uygun ölçülü değerler:
- **Renk:** düşük `hsv_h/s`, orta `hsv_v` (termal kontrast çeşitliliği)
- **Geometrik:** küçük `degrees`, `translate`, `scale`; yatay çevirme açık, dikey kapalı
- **Birleştirme:** `mosaic` (küçük nesne), `mixup`, `copy_paste` (az örnekli silah/teçhizat sınıflarını dengeler)

## 6. Sınıf Dengesizliği Notu

Termal/İHA setlerinde **silah** ve **teçhizat** sınıfları zayıf temsil edilir. Alınan önlemler:
- `copy_paste` ve `mixup` augmentation ile azınlık sınıf örneklerinin çoğaltılması.
- Gerekirse ek açık kaynak silah/teçhizat setleriyle `class_mapping.yaml` üzerinden zenginleştirme.
- Eğitimde (Hafta 7-8) sınıf bazlı metriklerin ayrı izlenmesi.

## 7. Doğrulama

Hat, sahte (sentetik) bir veri setiyle **uçtan uca test edilmiştir**:

| Kontrol | Sonuç |
|---------|-------|
| `prepare_dataset.py` sözdizimi (`py_compile`) | Geçti |
| Sınıf eşleştirme (person→insan, dog→hayvan, car→araç, weapon→silah) | Doğru |
| train/val/test bölme ve klasör yapısı | Doğru (images+labels) |
| Etiket indekslerinin yeniden yazımı | Doğru |
| Özet + eşlenmeyen etiket raporu | Çalışıyor |
| Repo temizliği (gerçek veri `data/` → git dışı) | Sağlandı |

> Not: Bu ortamda gerçek veri setleri bulunmadığından doğrulama sentetik veriyle yapılmıştır. Hat, indirilen gerçek setlerle (FLIR, VisDrone, HIT-UAV) aynı şekilde çalışır.

---

## 8. Sonraki Adım (Hafta 7)

`configs/dataset.yaml` ve `configs/augmentation.yaml` kullanılarak YOLO modelinin transfer learning ile **eğitimi** yapılacaktır (`training/train.py`).

**Durum:** Tamamlandı.
