"""Configuración centralizada.

Toda la configuración se puede sobrescribir mediante variables de entorno con
el prefijo ``AI_DETECTOR_``. No se utilizan dependencias externas para que el
módulo pueda importarse incluso antes de instalar FastAPI/librosa.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


def _env(name: str, default: str = "") -> str:
    return os.getenv(f"AI_DETECTOR_{name}", default).strip()


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name, "1" if default else "0").lower()
    return value in {"1", "true", "yes", "y", "on", "si", "sí"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_tuple(name: str, default: Tuple[str, ...]) -> Tuple[str, ...]:
    raw = _env(name, ",".join(default))
    if not raw:
        return tuple()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


@dataclass(frozen=True)
class Settings:
    """Configuración inmutable de la aplicación."""

    app_name: str = "AI Music Detector"
    version: str = "1.0.0"

    # Ingesta / API
    max_upload_mb: int = 80
    temp_dir: str = field(default_factory=lambda: os.getenv("AI_DETECTOR_TEMP_DIR", tempfile.gettempdir()))
    cors_origins: Tuple[str, ...] = ("*",)
    allow_local_paths: bool = False
    allowed_local_roots: Tuple[str, ...] = tuple()

    # Análisis
    analysis_sample_rate: int = 22050
    forensic_sample_rate: int = 44100
    max_analysis_seconds: float = 180.0
    max_forensic_seconds: float = 120.0
    pyaudioanalysis_enabled: bool = True
    pyaudioanalysis_max_seconds: float = 60.0
    exiftool_enabled: bool = True

    # Fakeprint (artefactos de vocoder)
    fakeprint_enabled: bool = True
    fakeprint_model_dir: str = ""
    fakeprint_max_seconds: float = 300.0
    fakeprint_min_seconds: float = 10.0
    fakeprint_temperature: float = 1.0
    fakeprint_threshold: float = 0.5

    # ShazamIO
    shazam_enabled: bool = True
    shazam_timeout: float = 25.0

    # Letras
    lyrics_remote_lookup: bool = True
    lyrics_timeout: float = 10.0

    # Logging
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        default_temp = tempfile.gettempdir()
        return cls(
            app_name=_env("APP_NAME", "AI Music Detector"),
            version=_env("VERSION", "1.0.0"),
            max_upload_mb=_env_int("MAX_UPLOAD_MB", 80),
            temp_dir=_env("TEMP_DIR", default_temp) or default_temp,
            cors_origins=_env_tuple("CORS_ORIGINS", ("*",)),
            allow_local_paths=_env_bool("ALLOW_LOCAL_PATHS", False),
            allowed_local_roots=_env_tuple("ALLOWED_LOCAL_ROOTS", tuple()),
            analysis_sample_rate=_env_int("ANALYSIS_SAMPLE_RATE", 22050),
            forensic_sample_rate=_env_int("FORENSIC_SAMPLE_RATE", 44100),
            max_analysis_seconds=_env_float("MAX_ANALYSIS_SECONDS", 180.0),
            max_forensic_seconds=_env_float("MAX_FORENSIC_SECONDS", 120.0),
            pyaudioanalysis_enabled=_env_bool("PYAUDIOANALYSIS_ENABLED", True),
            pyaudioanalysis_max_seconds=_env_float("PYAUDIOANALYSIS_MAX_SECONDS", 60.0),
            exiftool_enabled=_env_bool("EXIFTOOL_ENABLED", True),
            fakeprint_enabled=_env_bool("FAKEPRINT_ENABLED", True),
            fakeprint_model_dir=_env("FAKEPRINT_MODEL_DIR", ""),
            fakeprint_max_seconds=_env_float("FAKEPRINT_MAX_SECONDS", 300.0),
            fakeprint_min_seconds=_env_float("FAKEPRINT_MIN_SECONDS", 10.0),
            fakeprint_temperature=_env_float("FAKEPRINT_TEMPERATURE", 1.0),
            fakeprint_threshold=_env_float("FAKEPRINT_THRESHOLD", 0.5),
            shazam_enabled=_env_bool("SHAZAM_ENABLED", True),
            shazam_timeout=_env_float("SHAZAM_TIMEOUT", 25.0),
            lyrics_remote_lookup=_env_bool("LYRICS_REMOTE_LOOKUP", True),
            lyrics_timeout=_env_float("LYRICS_TIMEOUT", 10.0),
            log_level=_env("LOG_LEVEL", "INFO").upper(),
        )

    def resolved_temp_dir(self) -> Path:
        path = Path(self.temp_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings.from_env()
