# HAFTA 6 — Veri Setinin Derlenmesi, Etiketlenmesi ve Ön İşlenmesi

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 6
**Çıktı:** Eğitime hazır, etiketlenmiş, dengeli termal/İHA veri seti (yeniden üretilebilir hat)
**Son güncelleme:** 2026-11-18

---

## 1. Amaç

Açık kaynak **termal İHA** veri setlerini projenin sınıf şemasına eşleyip birleştirmek, temizlemek ve **train/val/test** olarak bölerek eğitime hazır hâle getirmek.

> **Temiz repo ilkesi:** Gerçek görüntü/etiket dosyaları (GB mertebesinde) GitHub'a yüklenmez; `data/` altındaki veri klasörleri `.gitignore` ile dışlanır. Depoya yalnızca veri setini **yeniden üretilebilir** kılan scriptler ve yapılandırmalar girer.

---

## 2. Veri Kaynakları (Nihai)

Proje tanımı gereği tüm veri **termal kamera + İHA (yukarıdan çekim)** domenindedir.

| Kaynak | İçerik | Kullanılan sınıf |
|--------|--------|------------------|
| **HIT-UAV** | Yüksek irtifa termal İHA görüntüleri | insan, araç |
| **BAMBI** | Nadir (tam tepeden) termal İHA, orman memelileri (geyik, karaca, yaban domuzu); ek uçuşlar (BAMBI ek) dahil | hayvan |
| **BIRDSAI** | Termal İHA, Afrika savanı hayvanları (küçük, yüksek irtifa) | hayvan |

**Hayvan verisi seçimi:** Hayvan sınıfı için önce BIRDSAI veri seti denendi. Bu setteki hayvanlar çok yüksek irtifadan, sürü hâlinde ve birkaç piksel büyüklüğünde çekildiğinden model başta bunları güvenilir öğrenemedi ve BIRDSAI zayıf bulundu. Ana hayvan verisi olarak aynı termal/İHA domeninde kalan, hayvanların daha iri ve ayırt edilebilir olduğu **BAMBI** seti seçildi.

> **Not (sonradan düzeltildi):** BIRDSAI'nin zarar verdiğini gösteren ilk karşılaştırma geçersizdi. `training/prepare_dataset.py` çıktı klasörünü temizlemiyordu. Bu yüzden çıkarılması gereken BIRDSAI dosyaları veride kalmıştı. Doğru yapılan yeniden denemede (`v3_v8s_1024_nobirds_s0`) BIRDSAI'yi çıkarmak sonucu iyileştirmedi: hayvan mAP50 0,700 (BIRDSAI'siz) ve 0,722 (BIRDSAI'li); araç 0,819 ve 0,849; insan 0,793 ve 0,801. Bu nedenle BIRDSAI, ek hayvan çeşitliliği olarak **nihai veride kalmıştır**.

**Silah ve teçhizat:** Halka açık termal veri seti bulunmadığından ve bu nesneler İHA termal görüntüsünde belirgin ısı imzası taşımadığından **gelecek çalışma** olarak ayrılmıştır (bkz. Hafta 8, Bölüm 2).

## 3. Üretilen Bileşenler

| Dosya | İşlev |
|-------|-------|
| `configs/class_mapping.yaml` | Kaynak etiket adları → proje sınıfı eşleştirmesi |
| `configs/dataset.yaml` | YOLO veri seti yapılandırması (eğitimin okuduğu dosya) |
| `configs/augmentation.yaml` | Augmentation hiperparametreleri (Hafta 7) |
| `training/convert_bambi.py` | BAMBI → proje düzeni dönüştürücü |
| `training/prepare_dataset.py` | Birleştirme + sınıf eşleştirme + bölme hattı |

## 4. BAMBI Dönüştürme (`convert_bambi.py`)

- BAMBI'nin termal görüntü üzerinde yapılmış YOLO etiketlerini okur.
- **Yalnızca hayvan içeren kareleri** alır; boş arka plan karelerini atlar.
- Tüm türleri tek **animal** sınıfında birleştirir (→ proje sınıfı **hayvan**).
- BAMBI'nin kendi train/val/test bölmesini **korur** (aynı videonun kareleri farklı bölmelere düşmez, veri sızıntısı olmaz).
- İsteğe bağlı `--stride` ile ardışık video karelerini seyreltebilir.

## 5. Birleştirme Hattı (`prepare_dataset.py`)

1. `data/raw/` altındaki her kaynağın sınıf adlarını (`classes.txt` / `dataset.yaml`) okur.
2. Etiketleri `class_mapping.yaml` ile proje sınıflarına **yeniden eşler**.
3. Eşlenmeyen etiketleri atlar ve raporlar (ör. HIT-UAV `DontCare`: 148 kutu).
4. Önceden bölünmüş setlerde mevcut bölmeyi korur; diğerlerini deterministik böler.
5. Ad çakışmasını önlemek için dosyaları `<kaynak>__<ad>` olarak kopyalar.

**Çalıştırma** (repo kökünden):
```bash
pip install ultralytics pyyaml
python training/convert_bambi.py
python training/prepare_dataset.py
```

## 6. Nihai Veri Seti (`sayzek_v3`)

| Bölüm | Görüntü | Kaynak dağılımı |
|-------|---------|-----------------|
| train | 7.371 | BAMBI 3.903 + BAMBI ek 932 + BIRDSAI 634 + HIT-UAV 1.902 |
| val | 988 | BAMBI 663 + BIRDSAI 44 + HIT-UAV 281 |
| test | 1.320 | BAMBI 732 + HIT-UAV 588 |
| **Toplam** | **9.679** | |

Test kümesinin parmak izi (md5): `8605445231cd99ea61ea2eaa7a9f0230`. Test kümesinde BIRDSAI yoktur.

| Bölüm | İnsan | Hayvan | Araç |
|-------|-------|--------|------|
| train | 9.510 | 28.248 | 5.171 |
| val | 1.268 | 2.843 | 357 |
| test | 1.865 | 4.219 | 1.931 |

Hayvan nesneleri ağırlıktadır (BAMBI etiketlerinin tamamlanmasıyla). Eski sürümün (6.526 / 342 / 1.303 görüntü, BIRDSAI'siz) sayıları geçersizdir.

---

## 7. Sonraki Adım (Hafta 7)

Bu veri setiyle YOLOv8 modelinin transfer learning ile eğitimi (`training/train.py`).

**Durum:** Tamamlandı.
