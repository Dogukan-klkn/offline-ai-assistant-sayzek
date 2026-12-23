# Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı

Kapalı (air-gapped) ağda, açık kaynak modellerle çalışan; nesne tespiti, takip, görüntü iyileştirme ve doğal dil asistanı (VLM) sunan uçtan uca görüntü analizi ve karar destek sistemi.

> **YMH455 Bitirme Projesi.** Ayrıntılı tasarım için [implementation.md](implementation.md), haftalık iş planı için [is-plani.md](is-plani.md), haftalık teslimler için [teslimler/](teslimler/) klasörüne bakınız.

## Mimari (Özet)

```
Giriş → Görüntü İyileştirme → Nesne Tespiti (YOLO) → Takip (ByteTrack)
      → Kural Motoru → Veritabanı → (WebSocket) → React Panel
                                   ↘ VLM Asistanı (doğal dil Q/A)
```

## Dizin Yapısı

```
offline-ai-assistant-sayzek/
├── backend/            # FastAPI backend + ML servisleri
│   ├── app/
│   │   ├── main.py         # Uygulama giriş noktası
│   │   ├── config.py       # Ayarlar (configs/app.yaml + .env)
│   │   ├── api/            # REST + WebSocket uçları
│   │   ├── services/       # Çıkarım hattı, yayın, servis kurulumu
│   │   ├── detection/      # YOLO nesne tespiti
│   │   ├── tracking/       # ByteTrack takip
│   │   ├── enhance/        # Görüntü iyileştirme
│   │   ├── rules/          # Kural motoru
│   │   ├── assistant/      # VLM asistan
│   │   └── db/             # Yerel veritabanı (SQLite)
│   ├── tests/              # pytest
│   ├── run.py              # Başlatıcı (API + panel)
│   └── requirements.txt
├── frontend/           # React + Vite arayüz
├── training/           # Eğitim, değerlendirme, quantization scriptleri
├── models/             # Eğitilmiş / quantize modeller (git dışı)
├── data/               # Veri setleri (git dışı)
├── teslimler/          # Haftalık teslim belgeleri
├── implementation.md   # Teknik tasarım dokümanı
└── is-plani.md         # 12 haftalık iş planı
```

## Kurulum (bir kez, internetli makinede)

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

Bu adımlardan sonra internet gerekmez. Kapalı ağdaki makineye taşımak için Python
paketleri (`pip download -r backend/requirements.txt -d paketler/`), `frontend/dist/`
klasörü ve Ollama model klasörü (`%USERPROFILE%\.ollama\models`) kopyalanır.

### Gereken model ve veri dosyaları (git'e girmez)

| Dosya | Yer | Not |
|---|---|---|
| Tespit modeli (`.pt` veya `.onnx`) | `models/v3_v8s_1024_s0.pt` (son model, imgsz 1024) | Başka yol: `.env` → `SAYZEK__MODEL__PATH`. ONNX üretmek için: `python training/quantize.py export` (bkz. hafta 10) |
| VLM | Ollama deposu | `ollama pull qwen3-vl:2b-instruct` |
| Örnek test videosu | `data/raw/bambi-full/test_videos/276_matched_processed.mp4` | BAMBI video 276 (yaban domuzu); başka video: `SAYZEK__SOURCE__URI` |

## Çalıştırma

```powershell
python backend/run.py
```

Panel: http://127.0.0.1:8000 — API belgeleri: http://127.0.0.1:8000/docs

Panelde **Başlat** ile hat çalışır. Model, kaynak, eşikler, ilgi bölgeleri ve VLM ayarları
`configs/app.yaml` dosyasındadır; makineye özel değerler `.env` ile ezilir.
Ollama arka planda çalışmıyorsa önce `ollama serve` başlatılır; VLM olmadan da hat,
sayımlar ve sayısal sorular çalışır.

### Demo klipleri ve canlı doğruluk

Paneldeki hazır kaynak düğmeleri `data/demo/` altındaki test klipleriyle çalışır (git dışı).
Klipleri ve her klibin kare kare gerçek etiket dosyasını (`<klip>.gt.json`) üretmek için:

```powershell
python tracking/demo_gt.py --clips
```

Kaynak videonun yanında `.gt.json` varsa panel, modelin tespitlerini gerçek etiketlerle
karşılaştırıp kesinlik, duyarlılık ve F1 değerlerini canlı gösterir; etiket kutuları
isteğe bağlı olarak görüntünün üstüne çizilir.

### Geliştirme

```powershell
python backend/run.py                    # 1. terminal: API (8000)
cd frontend; npm run dev                 # 2. terminal: panel, anında yenileme (5173)
cd backend; python -m pytest             # testler
```

## Durum

Proje iş planına göre geliştirilmektedir. Haftalık çıktılar `teslimler/` klasöründedir.

## Notlar

- Sistem tasarım gereği **offline** çalışır; tüm model ve bağımlılıklar yerel paketlenir.
- Hedef donanım: CUDA destekli GPU'lu PC (ONNX ara formatı ile taşınabilir).
