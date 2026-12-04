"""
Sayzek'i başlatır (API + panel tek süreçte).

Kullanım (repo kökünden):
    python backend/run.py
    python backend/run.py --port 8080
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from app.config import ConfigError, load_settings  # noqa: E402
from app.main import FRONTEND_DIST, create_app  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Sayzek backend + panel")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)   # her Ollama isteğini yazmasın

    try:
        settings = load_settings()
    except ConfigError as e:
        print(f"[HATA] {e}")
        return 1

    model = settings.resolve(settings.model.path)
    if not model.exists():
        print(f"[UYARI] Model dosyası bulunamadı: {model}\n"
              f"        Ağırlığı bu yola koyun ya da .env içinde SAYZEK__MODEL__PATH verin.\n"
              f"        Panel açılır, ancak hat başlatılamaz.")
    if not FRONTEND_DIST.exists():
        print("[UYARI] Panel derlenmemiş (frontend/dist yok). Bir kez: "
              "cd frontend; npm install; npm run build")

    import uvicorn
    host = args.host or settings.server.host
    port = args.port or settings.server.port
    print(f"[BİLGİ] Panel: http://{host}:{port}   API belgeleri: http://{host}:{port}/docs")
    uvicorn.run(create_app(settings), host=host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
