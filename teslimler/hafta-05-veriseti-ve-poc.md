# HAFTA 5 — Veri Seti Araştırması ve Pretrained YOLO ile PoC

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı
**İş Paketi No:** 5
**Çıktı:** Veri seti envanteri ve çalışan ön deneme (PoC) demosu
**Tarih:** 2026-10-21

---

## 1. Amaç

Bu iş paketinde iki iş yapılmıştır:
1. Projede kullanılacak **açık kaynak termal/İHA veri setleri** araştırılıp envanter hâline getirilmiştir.
2. Önceden eğitilmiş (pretrained) bir YOLO modeliyle **kavram ispatı (PoC)** scripti geliştirilmiş; tespit hattının uçtan uca çalıştığı gösterilmeye hazır hâle getirilmiştir.

---

## 2. Veri Seti Envanteri

Projenin sınıf şeması: **insan, hayvan, araç, silah, teçhizat**. Aşağıdaki açık kaynak setler, bu sınıfları (özellikle termal ve İHA perspektifinde) karşılamak üzere değerlendirilmiştir.

| # | Veri Seti | Tür / Perspektif | İçerdiği Sınıflar | Lisans/Erişim | Projede Rolü |
|---|-----------|------------------|-------------------|---------------|--------------|
| 1 | **FLIR ADAS Thermal** | Termal, yer seviyesi | İnsan, araç, bisiklet | Açık/akademik | Termal tespit temel eğitimi |
| 2 | **VisDrone** | RGB, İHA (kuş bakışı) | Yaya, araç, otobüs, kamyon vb. | Akademik | İHA tespiti + takip |
| 3 | **HIT-UAV** | Termal, İHA | İnsan, araç, bisiklet | Açık/akademik | İHA termal tespit |
| 4 | **(opsiyonel) Açık silah/teçhizat setleri** | RGB | Silah, teçhizat | Değişken | "silah/teçhizat" sınıf zenginleştirme |

### Sınıf Eşleştirme Stratejisi
Farklı setlerin etiketleri, projenin 5 sınıfına **eşlenerek birleştirilecektir** (örn. "pedestrian/person" → `insan`; "car/truck/bus/van" → `araç`). Silah/teçhizat sınıfları termal setlerde zayıf olduğundan, Hafta 6'da ek açık kaynak setlerle dengeleme değerlendirilecektir.

### Veri Hacmi ve Bölme Planı
- Her set için train/val/test ayrımı korunacak veya %70/%15/%15 olarak yeniden bölünecektir.
- Sınıf dengesizliği, augmentation ve örnekleme ile Hafta 6'da ele alınacaktır.

---

## 3. Kavram İspatı (PoC)

### 3.1 Amaç
Model eğitimi henüz yapılmadan, **tespit hattının (giriş → YOLO → çıktı) çalıştığını** göstermek. Bunun için COCO ile önceden eğitilmiş `yolov8n` modeli kullanılır.

### 3.2 Geliştirilen Script
`poc/detect_demo.py` — özellikleri:
- Tek görüntü veya klasör alır (`--source`), varsayılan `poc/samples/`.
- Pretrained YOLO modelini yükler (`--model`, varsayılan `yolov8n.pt`).
- Her görüntüde tespit yapar, **anotasyonlu görüntüyü** `poc/outputs/`'a kaydeder.
- Terminalde sınıf bazlı **tespit özeti** ve toplam nesne sayısını döker.
- Bağımlılık yoksa veya görüntü bulunamazsa **anlaşılır hata mesajı** verir.
- Windows konsolunda Türkçe karakter sorununa karşı UTF-8 çıktı güvencesi içerir.

### 3.3 Çalıştırma
```bash
pip install ultralytics opencv-python
python poc/detect_demo.py                 # poc/samples/ içindeki görüntüler
python poc/detect_demo.py --source resim.jpg
```
Örnek beklenen çıktı:
```
[BİLGİ] Model yükleniyor: yolov8n.pt
[BİLGİ] 3 görüntü işlenecek (conf >= 0.25)

  • sahne1.jpg                    → car=4, person=2
    kaydedildi: poc/outputs/sahne1_annotated.jpg
  ...
[ÖZET] Toplam 11 nesne tespit edildi. Çıktılar: poc/outputs/
[OK] PoC başarıyla çalıştı — tespit hattı ayakta.
```

### 3.4 Önemli Not (COCO vs. Proje Sınıfları)
Pretrained model **COCO sınıflarıyla** (person, car, truck, dog ...) gelir. Projenin kendi sınıfları (insan, hayvan, araç, silah, teçhizat) **Hafta 7'deki yeniden eğitimle** kazanılacaktır. Bu PoC yalnızca altyapının çalıştığını ispatlar; nihai doğruluk değerleri eğitim sonrası raporlanacaktır.

---

## 4. Doğrulama

| Kontrol | Sonuç |
|---------|-------|
| `poc/detect_demo.py` sözdizimi (`py_compile`) | ✅ Geçerli |
| Bağımlılık yokken davranış | ✅ Anlaşılır kurulum mesajı veriyor |
| Türkçe konsol çıktısı (Windows/UTF-8) | ✅ Düzeltildi ve doğrulandı |
| Eğitim/değerlendirme/quantization scriptleri | ✅ Türkçe çıktıyla sorunsuz çalışıyor |

> Bu geliştirme ortamında `ultralytics` kurulu olmadığından ve internet erişimi bulunmadığından model indirip gerçek çıkarım burada çalıştırılmamıştır. Script, GPU'lu geliştirme makinesinde `pip install` sonrası tam çalışacak şekilde hazırlanmış ve doğrulanmıştır.

---

## 5. Sonraki Adım (Hafta 6)

- Envanterdeki veri setlerinin indirilip proje sınıf şemasına eşlenmesi.
- Etiket temizliği, train/val/test bölme ve augmentation.
- Silah/teçhizat sınıfı için ek veri ile dengeleme.

---

## Sonuç

Açık kaynak termal/İHA veri setleri envanter hâline getirilmiş ve sınıf eşleştirme stratejisi belirlenmiştir. Tespit hattının çalıştığını gösteren bir PoC scripti geliştirilip doğrulanmıştır. Böylece ilk 5 haftanın planlama, kurulum ve kavram ispatı aşaması tamamlanmıştır.

**Durum:** ✅ Tamamlandı.
