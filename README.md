<div align="center">

# Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı

**Termal İHA görüntülerinde insan, hayvan ve araç tespiti, takibi ve doğal dille sorgulanabilen karar destek sistemi. Tamamen çevrimdışı çalışır.**

*YMH455 Bitirme Projesi*

📄 **[Bitirme Projesi Raporu (Word)](teslimler/Bitirme-Projesi-Raporu.docx)**

</div>

![Karar destek paneli](teslimler/gorseller/hafta-12-panel.png)

<p align="center"><i>Karar destek paneli: BAMBI video 276 üzerinde canlı tespit ve takip, ilgi bölgesi, öncelikli hedefler, asistan ve uyarılar.</i></p>

---

## İçindekiler

- [Öne Çıkanlar](#öne-çıkanlar)
- [Sistem Mimarisi](#sistem-mimarisi)
- [Kullanılan Modeller ve Teknikler](#kullanılan-modeller-ve-teknikler)
- [Veri Seti](#veri-seti)
- [Sonuçlar](#sonuçlar)
- [Kurulum](#kurulum)
- [Çalıştırma](#çalıştırma)
- [Dizin Yapısı](#dizin-yapısı)
- [Belgeler ve Raporlar](#belgeler-ve-raporlar)

---

## Öne Çıkanlar

| | |
|---|---|
| 🔒 **Kapalı ağ (air-gapped)** | Kurulumdan sonra internet gerekmez. Bütün modeller ve bağımlılıklar yerel makinede çalışır. |
| 🎯 **Nesne tespiti** | Termal görüntüler üzerinde eğitilmiş YOLOv8s ile insan, hayvan ve araç tespiti. Test kümesinde **mAP50 0,791**. |
| 🔁 **Nesne takibi** | ByteTrack ile her nesneye kalıcı kimlik verilir; benzersiz nesne sayımı yapılır. |
| ⚡ **Gerçek zamanlı** | RTX 3050 Laptop GPU'da yalnız tespit **49 FPS** (FP16), uçtan uca hat **35 FPS**. |
| 💬 **Doğal dil asistanı** | Sayısal sorular yerel veritabanından, görsel sorular Qwen3-VL VLM ile yanıtlanır. |
| 🛡️ **Kural motoru** | İlgi bölgesi ihlali, yeni tespit uyarıları ve hedef önceliklendirme. |
| 🖥️ **Canlı panel** | React arayüzü WebSocket ile anlık görüntü, sayaçlar, zaman serisi, uyarılar ve canlı doğruluk gösterir. |

---

## Sistem Mimarisi

```mermaid
flowchart LR
    A["Video / Kamera<br/>termal kaynak"] --> B["Görüntü İyileştirme<br/>CLAHE + medyan filtre"]
    B --> C["Nesne Tespiti<br/>YOLOv8s"]
    C --> D["Takip<br/>ByteTrack"]
    D --> E["Kural Motoru<br/>bölge, uyarı, öncelik"]
    E --> F[("SQLite<br/>olay veritabanı")]
    E --> G["WebSocket<br/>yayın"]
    G --> H["React Panel"]
    F --> I["Asistan"]
    H -- "soru" --> I
    I -- "yanıt" --> H
    I -- "görsel soru" --> J["Qwen3-VL-2B<br/>Ollama"]
```

Hattın her adımı `backend/app/` altında ayrı bir modüldür. FastAPI arka ucu çıkarımı tam hızda çalıştırır; panele görüntü ayarlanabilir kare hızında (varsayılan 15 FPS) gönderilir.

---

## Kullanılan Modeller ve Teknikler

| Bileşen | Model / Yöntem | Parametre | Teknik |
|---|---|---|---|
| Nesne tespiti | **YOLOv8s** (`v3_v8s_1024_s0`, 1024×1024 giriş) | ~11,1 milyon | CNN (CSPDarknet omurga, PAN-FPN, çapasız başlık) |
| Görsel asistan | **Qwen3-VL-2B-Instruct** (Ollama) | ~2 milyar | Transformer (ViT görüntü kodlayıcı + decoder-only dil modeli) |
| Nesne takibi | **ByteTrack** | — | Kalman filtresi + Macar algoritması ile eşleştirme |
| Görüntü iyileştirme | **CLAHE** + medyan filtre (OpenCV) | — | Klasik görüntü işleme |
| Dağıtım | PyTorch FP16 / ONNX FP32 · FP16 · INT8 | — | Model optimizasyonu ve nicemleme |

**Sınıflar:** `insan`, `hayvan`, `arac`. Modelde `silah` ve `techizat` sınıfları da tanımlı. Halka açık termal eğitim verisi bulunmadığı için bu iki sınıf devre dışı bırakıldı ve gelecek çalışmaya ayrıldı.

---

## Veri Seti

Üç açık kaynak termal İHA veri seti projenin sınıf şemasına dönüştürülüp birleştirildi (`sayzek_v3`):

| Bölüm | Görüntü | Kaynaklar |
|---|---:|---|
| Eğitim | 7.371 | BAMBI 3.903 · BAMBI ek 932 · BIRDSAI 634 · HIT-UAV 1.902 |
| Doğrulama | 988 | BAMBI 663 · BIRDSAI 44 · HIT-UAV 281 |
| Test | 1.320 | BAMBI 732 · HIT-UAV 588 |

- **HIT-UAV:** yüksek irtifadan çekilmiş termal görüntülerde insan ve araç
- **BAMBI:** tam tepeden termal görüntülerde orman memelileri (geyik, karaca, yaban domuzu)
- **BIRDSAI:** Afrika savanında termal görüntülerde hayvanlar

Aynı videonun kareleri farklı bölümlere düşmez, böylece veri sızıntısı olmaz. Veri dosyaları depoya girmez; veri seti `training/` altındaki betiklerle yeniden üretilebilir.

---

## Sonuçlar

### Örnek tespitler

![Örnek tespitler](teslimler/gorseller/son-model/ornek-tespitler.jpg)

<p align="center"><i>Son modelin farklı sahnelerdeki tespitleri: karlı zeminde geyik, yaban domuzu, gündüz otopark ve gece yayalar.</i></p>

### Test doğruluğu (`sayzek_v3` test kümesi, 1.320 görüntü)

| Sınıf | mAP50 |
|---|:---:|
| İnsan | 0,801 |
| Hayvan | 0,722 |
| Araç | 0,849 |
| **Genel** | **0,791** (mAP50-95: 0,403) |

![Doğruluk ve hız hedefleri](teslimler/gorseller/son-model/hedefler.png)

Hız hedefinin (≥ 15 FPS) tamamı karşılandı. Doğruluk hedeflerine yaklaşıldı, ancak bazıları tam karşılanamadı: araç mAP50 hedefin yalnızca 0,001 altında kaldı; hayvan mAP50 ve hayvan recall hedefin gerisinde.

### Deneyler

Çözünürlük, model boyutu, seed ve veri bileşimi üzerine yapılan deneyler sonucunda **1024 çözünürlüklü YOLOv8s (seed 0)** son model seçildi.

![Deney karşılaştırması](teslimler/gorseller/son-model/deneyler.png)

### Model optimizasyonu: biçim, hız ve doğruluk

FP16 çıkarım doğruluğu düşürmeden hızı yaklaşık %40 artırır. INT8 ise model boyutunu yarıya indirir ve doğrulukta çok küçük bir kayıp verir.

![Biçim, hız ve doğruluk](teslimler/gorseller/son-model/bicim-hiz-dogruluk.png)

### Takip başarımı (BAMBI test videoları)

Son model ve ayarlanmış ByteTrack eşiği (0,60) MOTA ve IDF1 değerlerini belirgin biçimde iyileştirdi.

![Takip metrikleri](teslimler/gorseller/son-model/takip-metrikleri.png)

<details>
<summary><b>Diğer grafikler</b> (PR eğrisi, karışıklık matrisi, çözünürlük karşılaştırması, ByteTrack eşiği)</summary>

<br/>

![PR eğrisi ve karışıklık matrisi](teslimler/gorseller/son-model/pr-egrisi-ve-karisiklik.png)

![Karışıklık matrisi (oranlı)](teslimler/gorseller/son-model/karisiklik-matrisi-oranli.png)

![640 ve 1024 çözünürlük](teslimler/gorseller/son-model/cozunurluk-640-1024.png)

![ByteTrack eşiği](teslimler/gorseller/son-model/bytetrack-esik.png)

</details>

### Kapalı ağda çalışma

İnternet bağlantısı kesik olduğu hâlde VLM modeli yerelde yüklü durumda ve sistem çalışmaya devam ediyor:

![Ağ kapalı doğrulaması](teslimler/gorseller/hafta-12-ag-kapali.png)

---

## Kurulum

Kurulum internete bağlı bir makinede **bir kez** yapılır.

Gereken yazılım: Python 3.13, Node.js 20+, NVIDIA sürücüsü (CUDA 12), [Ollama](https://ollama.com).

```powershell
# 1) PyTorch (CUDA 12.4) ve backend bağımlılıkları
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r backend/requirements.txt

# 2) Panel bağımlılıkları ve derleme (frontend/dist üretilir)
cd frontend; npm install; npm run build; cd ..

# 3) VLM modeli (yerel Ollama'ya bir kez indirilir, ~1,9 GB)
ollama pull qwen3-vl:2b-instruct

# 4) Makineye özel ayarlar (isteğe bağlı)
Copy-Item .env.example .env
```

**Kapalı ağa taşıma:** Python paketleri (`pip download -r backend/requirements.txt -d paketler/`), `frontend/dist/` klasörü ve Ollama model klasörü (`%USERPROFILE%\.ollama\models`) hedef makineye kopyalanır.

### Gereken model ve veri dosyaları (depoya girmez)

| Dosya | Yer | Not |
|---|---|---|
| Tespit modeli (`.pt` / `.onnx`) | `models/v3_v8s_1024_s0.pt` | Başka bir yol için `.env` içinde `SAYZEK__MODEL__PATH` ayarlanır. ONNX üretmek için: `python training/quantize.py export` |
| VLM | Ollama deposu | `ollama pull qwen3-vl:2b-instruct` |
| Örnek video | `data/raw/bambi-full/test_videos/276_matched_processed.mp4` | Başka bir video için `SAYZEK__SOURCE__URI` ayarlanır |

---

## Çalıştırma

```powershell
python backend/run.py
```

- **Panel:** http://127.0.0.1:8000
- **API belgeleri:** http://127.0.0.1:8000/docs

Panelde **Başlat** düğmesine basınca hat çalışmaya başlar. Model, kaynak, eşik, ilgi bölgesi ve VLM ayarları `configs/app.yaml` dosyasındadır; makineye özel değerler `.env` ile değiştirilir. Ollama arka planda çalışmıyorsa önce `ollama serve` komutu verilir. VLM olmadan da hat, sayımlar ve sayısal sorular çalışır.

### Demo klipleri ve canlı doğruluk

Paneldeki hazır kaynak düğmeleri `data/demo/` altındaki test klipleriyle çalışır. Klipleri ve kare kare gerçek etiket dosyalarını (`<klip>.gt.json`) üretmek için:

```powershell
python tracking/demo_gt.py --clips
```

Videonun yanında bir `.gt.json` dosyası varsa panel, modelin tespitlerini gerçek etiketlerle karşılaştırır ve kesinlik, duyarlılık ve F1 değerlerini canlı gösterir.

### Geliştirme

```powershell
python backend/run.py                    # 1. terminal: API (8000)
cd frontend; npm run dev                 # 2. terminal: anında yenilenen panel (5173)
cd backend; python -m pytest             # testler
```

---

## Dizin Yapısı

```
offline-ai-assistant-sayzek/
├── backend/            # FastAPI backend ve ML servisleri
│   ├── app/
│   │   ├── api/            # REST ve WebSocket uçları
│   │   ├── services/       # Çıkarım hattı, yayın, canlı doğruluk
│   │   ├── detection/      # YOLO nesne tespiti
│   │   ├── tracking/       # ByteTrack takip
│   │   ├── enhance/        # Görüntü iyileştirme (CLAHE)
│   │   ├── rules/          # Kural motoru
│   │   ├── assistant/      # Niyet ayrıştırma ve VLM asistanı
│   │   └── db/             # Yerel veritabanı (SQLite)
│   ├── tests/              # pytest testleri
│   └── run.py              # Başlatıcı (API ve panel)
├── frontend/           # React + Vite karar destek paneli
├── training/           # Veri hazırlama, eğitim, değerlendirme, nicemleme
├── tracking/           # Takip değerlendirmesi (MOTA / IDF1), demo etiketleri
├── configs/            # Uygulama, ByteTrack ve veri artırma ayarları
├── colab/              # Colab eğitim not defterleri
├── teslimler/          # Raporlar, haftalık teslimler ve görseller
├── implementation.md   # Teknik tasarım dokümanı
└── is-plani.md         # 12 haftalık iş planı
```

---

## Belgeler ve Raporlar

| Belge | Bağlantı |
|---|---|
| 📄 **Bitirme Projesi Raporu** | [Bitirme-Projesi-Raporu.docx](teslimler/Bitirme-Projesi-Raporu.docx) |
| Hafta 6–12 Raporu | [PDF](teslimler/Bitirme-Projesi-Hafta-6-12-Raporu.pdf) · [Word](teslimler/Bitirme-Projesi-Hafta-6-12-Raporu.docx) |
| Hafta 1–5 Raporu | [PDF](teslimler/Bitirme-Projesi-Hafta-1-5-Raporu.pdf) |
| 12 Haftalık İş Planı | [PDF](teslimler/Is-Plani-12-Haftalik.pdf) · [Markdown](is-plani.md) |
| Teknik Tasarım | [implementation.md](implementation.md) |
| Haftalık Teslimler | [teslimler/](teslimler/) |

---

<div align="center">
<sub>Tüm modeller ve bağımlılıklar yerelde çalışır · Hedef donanım: CUDA destekli GPU'lu PC (ONNX ile taşınabilir)</sub>
</div>
