# HAFTA 4 — Geliştirme Ortamının Kurulumu

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı
**İş Paketi No:** 4
**Çıktı:** Çalışır geliştirme ortamı ve proje iskeleti
**Tarih:** 2026-10-21

---

## 1. Amaç

Hafta 3'te tasarlanan mimariye uygun olarak; proje dizin yapısı, bağımlılık yönetimi, sürüm kontrolü ve çalıştırılabilir bir **kod iskeleti** oluşturulmuştur. Böylece ilerleyen iş paketlerinde (veri, eğitim, entegrasyon) doğrudan geliştirmeye başlanabilecek zemin hazırlanmıştır.

---

## 2. Oluşturulan Dizin Yapısı

```
offline-ai-assistant-sayzek/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py             # FastAPI giriş noktası (çalışır iskelet)
│   │   ├── detection/detector.py   # YOLO nesne tespiti (iskelet)
│   │   ├── tracking/tracker.py     # ByteTrack takip (iskelet)
│   │   ├── enhance/enhancer.py     # Görüntü iyileştirme (iskelet)
│   │   ├── rules/engine.py         # Kural motoru (iskelet)
│   │   ├── assistant/vlm.py        # VLM asistanı (iskelet)
│   │   └── db/database.py          # Yerel SQLite veritabanı (iskelet)
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/ (main.jsx, App.jsx, index.css)
├── training/
│   ├── train.py               # Eğitim scripti (iskelet)
│   ├── evaluate.py            # Değerlendirme scripti (iskelet)
│   └── quantize.py           # Quantization scripti (iskelet)
├── data/        (.gitkeep — veri setleri, git dışı)
├── models/      (.gitkeep — modeller, git dışı)
├── teslimler/   (haftalık teslim belgeleri)
├── .gitignore
├── README.md
├── implementation.md
└── is-plani.md
```

## 3. Teknoloji / Bağımlılıklar

### Backend (`backend/requirements.txt`)
- **FastAPI + Uvicorn + WebSockets** — API ve canlı akış
- **OpenCV, NumPy, Pillow** — görüntü işleme
- **Ultralytics (YOLO)** — nesne tespiti ve ByteTrack takibi
- **ONNX + ONNX Runtime** — quantize dağıtım
- **DuckDB / SQLite** — yerel veritabanı
- **(VLM motoru kuruluma göre eklenecek)** — llama-cpp-python / transformers

### Frontend (`frontend/package.json`)
- **React 18 + Vite + @vitejs/plugin-react** — modern, hızlı arayüz
- Backend'e `/api` proxy ile bağlantı (Vite dev sunucusu)

## 4. Kod İskeletinin Durumu

| Bileşen | Durum |
|---------|-------|
| FastAPI uygulaması (`/health`, `/metrics`, `/assistant/query`, `WS /live`) | ✅ Çalışır iskelet |
| Modül arayüzleri (detector, tracker, enhancer, rule engine, vlm, db) | ✅ İmzalar hazır, `TODO` ile işaretli |
| Eğitim/değerlendirme/quantization scriptleri | ✅ Argüman ayrıştırma hazır, iskelet |
| React panel (backend sağlık kontrolü gösterimi) | ✅ Çalışır iskelet |
| Sürüm kontrolü (git) + `.gitignore` | ✅ Depo başlatıldı |

> Her modülde gerçek mantığın hangi iş paketinde doldurulacağı `TODO(Hafta N)` notlarıyla belirtilmiştir.

## 5. Doğrulama

- **Python sözdizimi:** Tüm backend ve training dosyaları `py_compile` ile derlenerek doğrulandı → **hatasız**.
- **Proje yapısı:** `implementation.md`'deki önerilen dizin yapısıyla birebir uyumlu.
- **Sürüm kontrolü:** Git deposu başlatıldı, tüm dosyalar izlemeye alındı.

## 6. Çalıştırma Talimatları

### Backend
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload
# → http://localhost:8000/health  →  {"status":"ok","version":"0.1.0"}
```

### Frontend
```bash
cd frontend
npm install
npm run dev
# → http://localhost:5173  (backend bağlantı durumunu gösterir)
```

> Not: `pip install` ve `npm install` adımları paket indirmek için (ilk kurulumda) ağ gerektirir. Nihai sistem, bağımlılıklar önceden paketlendikten sonra **tamamen offline** çalışacak şekilde tasarlanmıştır (Hafta 12, air-gapped paketleme).

---

## Sonuç

Projenin geliştirme ortamı, dizin yapısı, bağımlılıkları, çalışır kod iskeleti ve sürüm kontrolü kurulmuştur. Tüm Python dosyaları sözdizimsel olarak doğrulanmıştır. Bir sonraki iş paketinde (Hafta 5) açık kaynak veri setleri araştırılacak ve önceden eğitilmiş bir YOLO modeliyle kavram ispatı (PoC) yapılacaktır.

**Durum:** ✅ Tamamlandı.
