"""REST API del detector de música generada por IA.

Ejecutar en local:
    uvicorn app.main:app --reload --port 8000

Documentación interactiva:
    http://localhost:8000/docs
"""

from __future__ import annotations

import base64
import binascii
import importlib.util
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __app_name__, __version__
from .analysis.pipeline import AnalysisError, AnalysisOptions, analyze_file
from .config import Settings, settings as default_settings
from .utils import sanitize_json

logger = logging.getLogger("ai_music_detector")

ALLOWED_EXTENSIONS = {
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma",
    ".aiff", ".aif", ".webm", ".mp4", ".m4b", ".amr",
}

settings: Settings = default_settings
logger.setLevel(getattr(logging, settings.log_level, logging.INFO))

app = FastAPI(
    title=__app_name__,
    version=__version__,
    description=(
        "Detector heurístico/difuso de música generada por IA. Combina ShazamIO, "
        "metadatos forenses (Mutagen/ExifTool), features acústicas (librosa/"
        "pyAudioAnalysis), espectrograma y análisis de letras."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

_allow_credentials = "*" not in settings.cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins) or ["*"],
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


class PathAnalysisRequest(BaseModel):
    path: str = Field(..., description="Ruta local del audio (requiere ALLOW_LOCAL_PATHS=true).")
    lyrics: Optional[str] = Field(None, description="Letra opcional para el análisis lingüístico.")
    skip_shazam: bool = Field(False, description="Omitir la consulta a ShazamIO.")
    use_exiftool: bool = Field(True, description="Usar pyexiftool si está disponible.")
    remote_lyrics: Optional[bool] = Field(None, description="Buscar letra en LRCLIB.")
    language: Optional[str] = Field(None, description="Forzar idioma de la letra (es/en).")


class Base64AnalysisRequest(BaseModel):
    filename: str = Field(..., description="Nombre original del archivo (extensión incluida).")
    data_base64: str = Field(..., description="Contenido del audio codificado en base64.")
    lyrics: Optional[str] = None
    skip_shazam: bool = False
    use_exiftool: bool = True
    remote_lyrics: Optional[bool] = None
    language: Optional[str] = None


def _validate_filename(filename: Optional[str]) -> str:
    if not filename:
        raise HTTPException(status_code=400, detail="Falta el nombre del archivo.")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Extensión no soportada: '{suffix or '(sin extensión)'}'. "
                f"Permitidas: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            ),
        )
    return suffix


def _max_bytes() -> int:
    return max(1, settings.max_upload_mb) * 1024 * 1024


async def _save_upload(upload: UploadFile) -> Path:
    suffix = _validate_filename(upload.filename)
    temp_dir = settings.resolved_temp_dir()
    temp_path: Optional[Path] = None
    total = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=suffix, prefix="aimd_", dir=temp_dir, delete=False
        ) as handle:
            temp_path = Path(handle.name)
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > _max_bytes():
                    raise HTTPException(
                        status_code=413,
                        detail=f"El archivo supera el límite de {settings.max_upload_mb} MB.",
                    )
                handle.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="El archivo subido está vacío.")
        return temp_path
    except HTTPException:
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"No se pudo guardar el archivo: {exc}") from exc
    finally:
        await upload.close()


def _cleanup(path: Optional[Path]) -> None:
    if path and path.exists():
        try:
            path.unlink()
        except OSError:
            logger.warning("No se pudo borrar el temporal %s", path)


def _options_from(
    *,
    skip_shazam: bool = False,
    use_exiftool: bool = True,
    remote_lyrics: Optional[bool] = None,
    language: Optional[str] = None,
) -> AnalysisOptions:
    return AnalysisOptions(
        skip_shazam=bool(skip_shazam),
        use_exiftool=bool(use_exiftool),
        remote_lyrics=remote_lyrics,
        lyrics_language=language,
    )


def _json_response(payload: Dict[str, Any]) -> JSONResponse:
    return JSONResponse(content=sanitize_json(payload), media_type="application/json")


@app.get("/", tags=["meta"])
async def root() -> Dict[str, Any]:
    return {
        "app": __app_name__,
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "analyze_upload": "POST /analyze (multipart/form-data)",
            "analyze_path": "POST /analyze/path (JSON, requiere ALLOW_LOCAL_PATHS=true)",
            "analyze_base64": "POST /analyze/base64 (JSON)",
        },
    }


@app.get("/health", tags=["meta"])
async def health() -> Dict[str, Any]:
    dependencies = {
        "librosa": importlib.util.find_spec("librosa") is not None,
        "numpy": importlib.util.find_spec("numpy") is not None,
        "scipy": importlib.util.find_spec("scipy") is not None,
        "mutagen": importlib.util.find_spec("mutagen") is not None,
        "shazamio": importlib.util.find_spec("shazamio") is not None,
        "pyexiftool": importlib.util.find_spec("exiftool") is not None,
        "pyAudioAnalysis": importlib.util.find_spec("pyAudioAnalysis") is not None,
        "exiftool_binary": shutil.which("exiftool") is not None,
        "ffmpeg_binary": shutil.which("ffmpeg") is not None,
    }
    return {
        "status": "ok" if dependencies["librosa"] and dependencies["mutagen"] else "degraded",
        "app": __app_name__,
        "version": __version__,
        "dependencies": dependencies,
        "settings": {
            "max_upload_mb": settings.max_upload_mb,
            "analysis_sample_rate": settings.analysis_sample_rate,
            "max_analysis_seconds": settings.max_analysis_seconds,
            "shazam_enabled": settings.shazam_enabled,
            "allow_local_paths": settings.allow_local_paths,
            "pyaudioanalysis_enabled": settings.pyaudioanalysis_enabled,
        },
    }


@app.post("/analyze", tags=["analysis"])
async def analyze_upload(
    file: UploadFile = File(..., description="Archivo de audio."),
    lyrics: Optional[str] = Form(None, description="Letra opcional."),
    skip_shazam: bool = Form(False),
    use_exiftool: bool = Form(True),
    remote_lyrics: Optional[bool] = Form(None),
    language: Optional[str] = Form(None),
) -> JSONResponse:
    temp_path = await _save_upload(file)
    try:
        result = await analyze_file(
            temp_path,
            display_name=file.filename or temp_path.name,
            lyrics=lyrics,
            options=_options_from(
                skip_shazam=skip_shazam,
                use_exiftool=use_exiftool,
                remote_lyrics=remote_lyrics,
                language=language,
            ),
            settings=settings,
        )
        return _json_response(result)
    except AnalysisError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensivo
        logger.exception("Error analizando %s", file.filename)
        raise HTTPException(status_code=500, detail=f"Error interno de análisis: {exc}") from exc
    finally:
        _cleanup(temp_path)


@app.post("/analyze/path", tags=["analysis"])
async def analyze_local_path(request: PathAnalysisRequest) -> JSONResponse:
    if not settings.allow_local_paths:
        raise HTTPException(
            status_code=403,
            detail=(
                "El análisis por ruta local está deshabilitado. "
                "Define AI_DETECTOR_ALLOW_LOCAL_PATHS=true para habilitarlo."
            ),
        )

    path = Path(request.path).expanduser().resolve()
    if settings.allowed_local_roots:
        allowed = False
        for root in settings.allowed_local_roots:
            try:
                path.relative_to(Path(root).expanduser().resolve())
                allowed = True
                break
            except ValueError:
                continue
        if not allowed:
            raise HTTPException(
                status_code=403,
                detail="La ruta está fuera de los directorios permitidos (AI_DETECTOR_ALLOWED_LOCAL_ROOTS).",
            )

    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"No se encontró el archivo: {path}")

    try:
        result = await analyze_file(
            path,
            display_name=path.name,
            lyrics=request.lyrics,
            options=_options_from(
                skip_shazam=request.skip_shazam,
                use_exiftool=request.use_exiftool,
                remote_lyrics=request.remote_lyrics,
                language=request.language,
            ),
            settings=settings,
        )
        return _json_response(result)
    except AnalysisError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception("Error analizando ruta local %s", path)
        raise HTTPException(status_code=500, detail=f"Error interno de análisis: {exc}") from exc


@app.post("/analyze/base64", tags=["analysis"])
async def analyze_base64(request: Base64AnalysisRequest) -> JSONResponse:
    suffix = _validate_filename(request.filename)
    try:
        raw = base64.b64decode(request.data_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Base64 inválido: {exc}") from exc
    if not raw:
        raise HTTPException(status_code=400, detail="El payload base64 está vacío.")
    if len(raw) > _max_bytes():
        raise HTTPException(
            status_code=413,
            detail=f"El archivo supera el límite de {settings.max_upload_mb} MB.",
        )

    temp_dir = settings.resolved_temp_dir()
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=suffix, prefix="aimd_b64_", dir=temp_dir, delete=False
        ) as handle:
            handle.write(raw)
            temp_path = Path(handle.name)

        result = await analyze_file(
            temp_path,
            display_name=request.filename,
            lyrics=request.lyrics,
            options=_options_from(
                skip_shazam=request.skip_shazam,
                use_exiftool=request.use_exiftool,
                remote_lyrics=request.remote_lyrics,
                language=request.language,
            ),
            settings=settings,
        )
        return _json_response(result)
    except AnalysisError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover
        logger.exception("Error analizando base64 %s", request.filename)
        raise HTTPException(status_code=500, detail=f"Error interno de análisis: {exc}") from exc
    finally:
        _cleanup(temp_path)
