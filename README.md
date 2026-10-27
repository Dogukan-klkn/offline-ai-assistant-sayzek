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
│   │   ├── detection/      # YOLO nesne tespiti
│   │   ├── tracking/       # ByteTrack takip
│   │   ├── enhance/        # Görüntü iyileştirme
│   │   ├── rules/          # Kural motoru
│   │   ├── assistant/      # VLM asistan
│   │   └── db/             # Yerel veritabanı
│   └── requirements.txt
├── frontend/           # React + Vite arayüz
├── training/           # Eğitim, değerlendirme, quantization scriptleri
├── models/             # Eğitilmiş / quantize modeller (git dışı)
├── data/               # Veri setleri (git dışı)
├── teslimler/          # Haftalık teslim belgeleri
├── implementation.md   # Teknik tasarım dokümanı
└── is-plani.md         # 12 haftalık iş planı
```

## Kurulum (Geliştirme)

### Backend
```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
# source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Backend: http://localhost:8000 — sağlık kontrolü: `GET /health`

### Frontend
```bash
cd frontend
npm install
npm run dev
```
Panel: http://localhost:5173

## Durum

Proje iş planına göre geliştirilmektedir. İlk 5 haftanın çıktıları `teslimler/` klasöründedir.

## Notlar

- Sistem tasarım gereği **offline** çalışır; tüm model ve bağımlılıklar yerel paketlenir.
- Hedef donanım: CUDA destekli GPU'lu PC (ONNX ara formatı ile taşınabilir).
