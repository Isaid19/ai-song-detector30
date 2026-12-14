"""Orquestador del análisis.

Flujo:
  1. metadatos (Mutagen + ExifTool) y ShazamIO en paralelo,
  2. features acústicas (librosa + pyAudioAnalysis) y espectrograma forense,
  3. resolución y análisis de letra,
  4. inferencia difusa del contenido,
  5. fusión final de evidencia (metadatos -> sube; Shazam -> baja).

El resultado es un diccionario JSON-safe con el esquema solicitado.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .. import __app_name__, __version__
from ..ai_signatures import SignatureScan
from ..config import Settings, settings as default_settings
from ..utils import (
    classification_level,
    classify,
    clamp,
    make_bar,
    sanitize_json,
    truncate,
)
from .acoustic import AcousticResult, _error_result, analyze_acoustic
from .fuzzy import fuzzy_infer
from .lyrics import analyze_lyrics, resolve_lyrics
from .metadata import MetadataResult, extract_metadata, metadata_to_dict
from .shazam_analysis import analyze_shazam


class AnalysisError(RuntimeError):
    """Error controlado de validación o análisis."""


@dataclass
class AnalysisOptions:
    skip_shazam: bool = False
    use_exiftool: bool = True
    remote_lyrics: Optional[bool] = None
    lyrics_language: Optional[str] = None


def _fallback_metadata(path: Path, filename: str, error: str) -> MetadataResult:
    fields = {name: None for name in ("title", "artist", "album", "year", "genre", "comment", "encoder", "lyrics")}
    fields["title"] = Path(filename).stem or path.name
    return MetadataResult(
        fields=fields,
        raw_tags={},
        scan=SignatureScan(
            score=0.0,
            is_conclusive=False,
            reasoning=f"No se pudieron leer los metadatos: {error}",
        ),
        exiftool_used=False,
        warnings=[f"Metadatos no disponibles: {error}"],
        tag_count=0,
    )


def _fallback_shazam(error: str) -> Dict[str, Any]:
    return sanitize_json(
        {
            "skipped": False,
            "recognized": False,
            "is_conclusive": False,
            "reasoning": f"La verificación Shazam falló de forma inesperada: {error}",
            "track": None,
            "title": None,
            "artist": None,
            "album": None,
            "year": None,
            "genre": None,
            "score_discount": 0.0,
            "error": error,
        }
    )


def _safe_number(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number or number in (float("inf"), float("-inf")):
        return default
    return number


def _build_final_score(
    *,
    content_score: float,
    metadata: Mapping[str, Any],
    shazam: Mapping[str, Any],
) -> Dict[str, Any]:
    """Fusiona la evidencia y devuelve puntaje, capa y explicación."""

    score = clamp(content_score)
    reasons: List[str] = []
    metadata_conclusive = bool(metadata.get("is_conclusive"))
    metadata_hint = bool(metadata.get("generic_ai_hint"))
    metadata_score = _safe_number(metadata.get("metadata_ai_score"), 0.0) or 0.0
    shazam_recognized = bool(shazam.get("recognized"))
    shazam_discount = _safe_number(shazam.get("score_discount"), 0.0) or 0.0

    if metadata_conclusive:
        prior = max(metadata_score, 92.0)
        score = max(score, prior)
        reasons.append(
            f"Metadatos concluyentes: firma de '{metadata.get('ai_tool_detected')}' "
            f"(puntaje metadata {metadata_score:.1f}). Se eleva el piso del puntaje a {prior:.1f}."
        )
    elif metadata_hint:
        boost = min(10.0, metadata_score * 0.18)
        score += boost
        reasons.append(
            f"Metadatos con indicios genéricos de IA; se suman {boost:.1f} puntos "
            "(evidencia no concluyente)."
        )

    if shazam_recognized:
        # Una firma explícita de IA pesa más que la mera existencia en Shazam.
        effective_discount = shazam_discount * (0.20 if metadata_conclusive else 1.0)
        score -= effective_discount
        reasons.append(
            f"Shazam reconoció la canción; se restan {effective_discount:.1f} puntos "
            f"(descuento base {shazam_discount:.1f})."
        )
        if not metadata_conclusive:
            score = min(score, 58.0)
            reasons.append(
                "Sin firma de IA en metadatos, el puntaje se limita a 58 para una canción "
                "reconocida en el catálogo de Shazam."
            )
        else:
            score = max(score, 90.0)
            reasons.append(
                "La firma de IA en metadatos mantiene el piso en 90 pese al reconocimiento."
            )
    elif shazam.get("skipped"):
        reasons.append("Shazam se omitió; no se aplicó descuento por catálogo.")
    else:
        reasons.append(
            "Shazam no reconoció la canción; no se aplicó descuento por catálogo "
            "(puede ser material inédito o no indexado)."
        )

    if metadata_conclusive:
        layer = "metadata_signature"
    elif metadata_hint and shazam_recognized:
        layer = "hybrid_metadata_shazam"
    elif shazam_recognized:
        layer = "shazam_recognition"
    elif metadata_hint:
        layer = "metadata_hint"
    elif content_score > 0:
        layer = "content_fuzzy_inference"
    else:
        layer = "insufficient_evidence"

    return {
        "score": clamp(score),
        "decision_layer": layer,
        "reasons": reasons,
        "metadata_conclusive": metadata_conclusive,
        "metadata_hint": metadata_hint,
        "metadata_score": metadata_score,
        "shazam_recognized": shazam_recognized,
        "shazam_discount": shazam_discount,
    }


async def analyze_file(
    path: str | Path,
    *,
    display_name: Optional[str] = None,
    lyrics: Optional[str] = None,
    options: Optional[AnalysisOptions] = None,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Analiza un archivo de audio y devuelve el JSON completo."""

    settings = settings or default_settings
    options = options or AnalysisOptions()
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise AnalysisError(f"El archivo no existe: {path}")
    if not path.is_file():
        raise AnalysisError(f"La ruta no es un archivo: {path}")

    display_name = display_name or path.name
    started = time.perf_counter()

    metadata_task = asyncio.to_thread(
        extract_metadata,
        path,
        use_exiftool=options.use_exiftool and settings.exiftool_enabled,
        filename=display_name,
    )
    shazam_task = analyze_shazam(
        path,
        enabled=settings.shazam_enabled and not options.skip_shazam,
        timeout=settings.shazam_timeout,
    )
    acoustic_task = asyncio.to_thread(analyze_acoustic, path, settings)

    metadata_result, shazam_result, acoustic_result = await asyncio.gather(
        metadata_task,
        shazam_task,
        acoustic_task,
        return_exceptions=True,
    )

    if isinstance(metadata_result, Exception):
        metadata_result = _fallback_metadata(path, display_name, str(metadata_result))
    if isinstance(shazam_result, Exception):
        shazam_result = _fallback_shazam(str(shazam_result))
    if isinstance(acoustic_result, Exception):
        acoustic_result = _error_result(f"Análisis acústico falló: {acoustic_result}")

    metadata_dict = metadata_to_dict(metadata_result, display_name)
    duration = acoustic_result.duration_analyzed_seconds

    remote_lyrics = (
        settings.lyrics_remote_lookup
        if options.remote_lyrics is None
        else bool(options.remote_lyrics)
    )
    try:
        lyrics_result = await resolve_lyrics(
            path,
            metadata_fields=metadata_result.fields,
            shazam=shazam_result,
            provided=lyrics,
            remote_lookup=remote_lyrics,
            timeout=settings.lyrics_timeout,
            duration=duration,
        )
    except Exception as exc:  # pragma: no cover - red/entorno
        from .lyrics import LyricsResult

        lyrics_result = LyricsResult(None, f"error: {exc}")

    lyrics_error: Optional[str] = None
    try:
        lyrics_analysis = analyze_lyrics(lyrics_result.text, lyrics_result.source)
    except Exception as exc:  # pragma: no cover - salvaguarda
        lyrics_error = f"El análisis de letra falló: {exc}"
        lyrics_analysis = {
            "available": False,
            "word_count": 0,
            "line_count": 0,
            "naturalness_ai_score": None,
            "thematic_originality_ai_score": None,
            "emotional_coherence_ai_score": None,
            "repetition_patterns_ai_score": None,
            "narrative_specificity_ai_score": None,
            "structural_variation_ai_score": None,
            "lyrics_ai_likelihood": 50.0,
            "source": lyrics_result.source,
            "language": "unknown",
            "reasoning": lyrics_error,
            "error": str(exc),
        }
    if options.lyrics_language:
        lyrics_analysis["language"] = options.lyrics_language

    acoustic_available = bool(acoustic_result.acoustic_features.get("available"))
    forensic_available = bool(acoustic_result.forensic.get("available"))
    fakeprint_available = bool(acoustic_result.fakeprint.get("available"))
    lyrics_available = bool(lyrics_analysis.get("available"))

    acoustic_score = (
        _safe_number(acoustic_result.acoustic_ai_likelihood, 50.0)
        if acoustic_available
        else None
    )
    forensic_score = (
        _safe_number(acoustic_result.forensic.get("score"), 50.0)
        if forensic_available
        else None
    )
    fakeprint_score = (
        _safe_number(acoustic_result.fakeprint.get("score"))
        if fakeprint_available
        else None
    )
    lyrics_score = (
        _safe_number(lyrics_analysis.get("lyrics_ai_likelihood"), 50.0)
        if lyrics_available
        else None
    )

    fuzzy = fuzzy_infer(
        acoustic_ai_likelihood=acoustic_score,
        lyrics_ai_likelihood=lyrics_score,
        forensic_ai_likelihood=forensic_score,
        fakeprint_ai_likelihood=fakeprint_score,
        lyrics_available=lyrics_available,
        acoustic_available=acoustic_available,
        forensic_available=forensic_available,
        fakeprint_available=fakeprint_available,
    )

    content_score = float(fuzzy.get("content_ai_score") or 50.0)
    final = _build_final_score(
        content_score=content_score,
        metadata=metadata_dict,
        shazam=shazam_result,
    )
    final_score = clamp(final["score"])
    classification = classify(final_score)

    acoustic_text = f"{acoustic_score:.1f}" if acoustic_score is not None else "N/D"
    lyrics_text = f"{lyrics_score:.1f}" if lyrics_score is not None else "N/D"
    forensic_text = f"{forensic_score:.1f}" if forensic_score is not None else "N/D"
    fakeprint_text = f"{fakeprint_score:.1f}" if fakeprint_score is not None else "N/D"
    content_reasoning = (
        f"Fuzzy de contenido: {content_score:.1f}/100 "
        f"(acústica {acoustic_text}, letra {lyrics_text}, espectrograma {forensic_text}, "
        f"fakeprint {fakeprint_text})."
    )
    reasoning_parts = [content_reasoning, *final["reasons"]]
    reasoning_parts.append(
        f"Puntaje final: {final_score:.1f}/100 -> {classification}."
    )
    decision_reasoning = truncate(" ".join(reasoning_parts), 2400)

    warnings: List[str] = []
    if lyrics_error:
        warnings.append(lyrics_error)
    warnings.extend(metadata_result.warnings)
    warnings.extend(acoustic_result.warnings)
    if acoustic_result.error:
        warnings.append(acoustic_result.error)
    if acoustic_result.forensic.get("error"):
        warnings.append(str(acoustic_result.forensic["error"]))
    if acoustic_result.fakeprint.get("error"):
        warnings.append(str(acoustic_result.fakeprint["error"]))
    warnings.extend(str(item) for item in acoustic_result.fakeprint.get("warnings", []) if item)

    elapsed = round(time.perf_counter() - started, 3)
    result: Dict[str, Any] = {
        "audio_file": display_name,
        "scale": {"0": "Humano", "100": "Generado por IA"},
        "ai_score": int(round(final_score)),
        "ai_score_exact": round(final_score, 2),
        "ai_score_bar": make_bar(final_score),
        "classification": classification,
        "classification_level": classification_level(final_score),
        "decision_layer": final["decision_layer"],
        "decision_reasoning": decision_reasoning,
        "shazam_analysis": shazam_result,
        "metadata_analysis": metadata_dict,
        "acoustic_and_lyrics_analysis": {
            "acoustic_features": acoustic_result.acoustic_features,
            "lyrics_analysis": lyrics_analysis,
            "spectrogram_forensics": acoustic_result.forensic,
            "fakeprint_analysis": acoustic_result.fakeprint,
            "fuzzy_inference": fuzzy,
        },
        "score_breakdown": {
            "content_fuzzy_score": round(content_score, 2),
            "metadata_score": round(final["metadata_score"], 2),
            "shazam_recognized": final["shazam_recognized"],
            "shazam_discount": round(final["shazam_discount"], 2),
            "metadata_conclusive": final["metadata_conclusive"],
            "metadata_hint": final["metadata_hint"],
            "fakeprint_ai_likelihood": (
                None if fakeprint_score is None else round(fakeprint_score, 2)
            ),
            "fakeprint_available": fakeprint_available,
            "final_before_rounding": round(final_score, 4),
        },
        "analysis_metadata": {
            "app": __app_name__,
            "version": __version__,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "duration_analyzed_seconds": round(duration, 3),
            "sample_rate": acoustic_result.sample_rate,
            "shazam_enabled": settings.shazam_enabled and not options.skip_shazam,
            "exiftool_enabled": settings.exiftool_enabled and options.use_exiftool,
            "lyrics_source": lyrics_result.source,
            "warnings": warnings,
        },
    }
    result.update(acoustic_result.top_level)
    return sanitize_json(result)
