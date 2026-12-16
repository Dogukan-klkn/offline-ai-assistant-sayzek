"""
Uygulama ayarları.

Kaynak sırası: configs/app.yaml  <  .env / ortam değişkenleri.
Ortam değişkeni biçimi: SAYZEK__<BÖLÜM>__<ANAHTAR>=değer
(ör. SAYZEK__MODEL__PATH=models/son_model.onnx). Ayar dosyasının kendisi
SAYZEK_CONFIG ile değiştirilebilir.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "app.yaml"
ENV_PREFIX = "SAYZEK__"


class ConfigError(RuntimeError):
    """Ayar dosyası okunamadı veya geçersiz."""


class ModelSettings(BaseModel):
    path: Path
    imgsz: int = 1024
    conf: float = Field(0.10, ge=0, le=1)
    iou: float = Field(0.7, ge=0, le=1)
    device: str = "0"
    half: bool = True


class ClassSettings(BaseModel):
    hidden: list[str] = []


class TrackingSettings(BaseModel):
    config: Path
    min_len: int = Field(10, ge=1)


class SourcePreset(BaseModel):
    """Panelde tek tıkla seçilen hazır kaynak (ör. canlı demo videoları)."""
    name: str
    uri: str
    start_frame: int = Field(0, ge=0)
    note: str = ""


class SourceSettings(BaseModel):
    uri: str
    start_frame: int = Field(0, ge=0)
    presets: list[SourcePreset] = []
    crop: Literal["auto", "none", "left"] = "auto"
    realtime: bool = True
    loop: bool = False
    autostart: bool = False


class EnhanceSettings(BaseModel):
    enabled: bool = False
    clahe_clip: float = Field(2.0, gt=0)
    clahe_grid: int = Field(8, ge=1)
    denoise: Literal["none", "bilateral", "median"] = "median"


class StreamSettings(BaseModel):
    fps: float = Field(15, gt=0)
    jpeg_quality: int = Field(70, ge=10, le=100)
    max_width: int = Field(960, ge=160)


class RoiSettings(BaseModel):
    name: str
    level: Literal["info", "warning", "critical"] = "warning"
    classes: list[str] = []          # boş = tüm sınıflar
    polygon: list[tuple[float, float]] = Field(min_length=3)


class RuleSettings(BaseModel):
    class_thresholds: dict[str, float] = {}
    density: dict[str, int] = {}
    priority_weights: dict[str, float] = {}
    roi_factor: float = 1.5
    cooldown_s: float = 30
    rois: list[RoiSettings] = []


class DbSettings(BaseModel):
    path: Path
    store_detections: bool = True


class AssistantSettings(BaseModel):
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3-vl:2b-instruct"
    num_gpu: int = -1
    keep_alive: str = "5m"
    timeout_s: float = 180
    image_size: int = 768


class ServerSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


class Settings(BaseModel):
    model: ModelSettings
    classes: ClassSettings = ClassSettings()
    tracking: TrackingSettings
    source: SourceSettings
    enhance: EnhanceSettings = EnhanceSettings()
    stream: StreamSettings = StreamSettings()
    rules: RuleSettings = RuleSettings()
    db: DbSettings
    assistant: AssistantSettings = AssistantSettings()
    server: ServerSettings = ServerSettings()

    def resolve(self, p: Path) -> Path:
        """Göreli yolu repo köküne göre mutlak yola çevirir."""
        return p if p.is_absolute() else ROOT / p


def _apply_env(data: dict, environ: dict[str, str]) -> None:
    """SAYZEK__BOLUM__ANAHTAR değişkenlerini iç içe sözlüğe yazar."""
    for key, value in environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        parts = key[len(ENV_PREFIX):].lower().split("__")
        node = data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"Ortam değişkeni bir ayar bölümüyle çakışıyor: {key}")
        # YAML ayrıştırıcısı "true", "0.5", "[a, b]" gibi değerleri doğru tipe çevirir.
        node[parts[-1]] = yaml.safe_load(value) if value != "" else ""


def load_settings(path: Path | None = None, environ: dict[str, str] | None = None,
                  use_dotenv: bool = True) -> Settings:
    """Ayarları yükler; hata durumunda anlaşılır ConfigError fırlatır."""
    if use_dotenv:
        load_dotenv(ROOT / ".env", override=False)
    env = dict(os.environ if environ is None else environ)
    cfg_path = Path(path or env.get("SAYZEK_CONFIG") or DEFAULT_CONFIG)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    if not cfg_path.exists():
        raise ConfigError(f"Ayar dosyası bulunamadı: {cfg_path}")
    try:
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"Ayar dosyası okunamadı ({cfg_path}): {e}") from e
    _apply_env(data, env)
    try:
        return Settings.model_validate(data)
    except ValidationError as e:
        lines = [f"  - {'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
        raise ConfigError("Ayarlar geçersiz:\n" + "\n".join(lines)) from e
