"""Reconocimiento de canciones con ShazamIO.

ShazamIO confirma que una canción existe en el catálogo de Shazam y devuelve
título, artista, álbum y año (cuando están disponibles). Esa evidencia reduce
el puntaje de IA: una canción distribuida y reconocible tiene más probabilidad
de ser una producción humana comercial (aunque esto no es una prueba absoluta,
porque también existen canciones generadas por IA distribuidas legalmente).
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..utils import clamp, sanitize_json, truncate

YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


def _empty_result(
    *,
    skipped: bool,
    reasoning: str,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    return sanitize_json(
        {
            "skipped": skipped,
            "recognized": False,
            "is_conclusive": False,
            "reasoning": reasoning,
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


def _first_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (list, tuple)):
        for item in value:
            text = _first_text(item)
            if text:
                return text
    if isinstance(value, dict):
        for item in value.values():
            text = _first_text(item)
            if text:
                return text
    return str(value).strip() or None


def _parse_sections(track: Dict[str, Any]) -> Dict[str, Any]:
    album: Optional[str] = None
    year: Optional[str] = None
    label: Optional[str] = None
    released: Optional[str] = None
    lyrics_lines: List[str] = []

    for section in track.get("sections", []) or []:
        section_type = str(section.get("type", "")).upper()

        if section_type == "LYRICS":
            text = section.get("text")
            if isinstance(text, list):
                lyrics_lines.extend(str(line) for line in text if str(line).strip())
            elif isinstance(text, str) and text.strip():
                lyrics_lines.append(text)
            footer = section.get("footer")
            if isinstance(footer, str) and footer.strip():
                lyrics_lines.append(footer)

        for meta in section.get("metadata", []) or []:
            if not isinstance(meta, dict):
                continue
            title = str(meta.get("title", "")).strip().lower()
            text = _first_text(meta.get("text"))
            if not text:
                continue
            if "album" in title:
                album = album or text
            elif "released" in title or "release" in title or "año" in title or "year" in title:
                released = released or text
                year = year or (YEAR_RE.search(text).group(1) if YEAR_RE.search(text) else None)
            elif "label" in title or "sello" in title:
                label = label or text

    return {
        "album": album,
        "year": year,
        "label": label,
        "released": released,
        "lyrics": "\n".join(lyrics_lines) if lyrics_lines else None,
    }


def _parse_genres(track: Dict[str, Any]) -> Optional[str]:
    genres = track.get("genres")
    if isinstance(genres, dict):
        primary = genres.get("primary")
        secondary = genres.get("secondary") or []
        parts = [str(item) for item in [primary, *secondary] if item]
        if parts:
            return ", ".join(dict.fromkeys(parts))
    if isinstance(genres, list):
        return ", ".join(str(item) for item in genres if item)
    if isinstance(genres, str):
        return genres
    return None


def _extract_track(result: Dict[str, Any]) -> Dict[str, Any]:
    track = result.get("track") if isinstance(result, dict) else None
    track = track if isinstance(track, dict) else {}

    title = _first_text(track.get("title"))
    artist = _first_text(track.get("subtitle") or track.get("artist"))
    sections = _parse_sections(track)
    year = (
        sections.get("year")
        or _first_text(track.get("releaseDate"))
        or _first_text(track.get("release_date"))
        or _first_text(track.get("year"))
    )
    if year:
        match = YEAR_RE.search(str(year))
        year = match.group(1) if match else year

    return {
        "title": title,
        "artist": artist,
        "album": sections.get("album"),
        "year": year,
        "genre": _parse_genres(track),
        "label": sections.get("label"),
        "released": sections.get("released"),
        "lyrics": sections.get("lyrics"),
        "shazam_url": _first_text(track.get("url")),
        "shazam_key": _first_text(track.get("key")),
    }


def _discount_for_track(track: Dict[str, Any], recognized: bool) -> float:
    if not recognized:
        return 0.0
    discount = 20.0
    for field_name in ("title", "artist", "album", "year"):
        if track.get(field_name):
            discount += 7.0
    if track.get("title") and track.get("artist"):
        discount = max(discount, 34.0)
    return round(clamp(discount, 0.0, 50.0), 2)


async def analyze_shazam(
    path: str | Path,
    *,
    enabled: bool = True,
    timeout: float = 25.0,
) -> Dict[str, Any]:
    """Reconoce la canción y devuelve un bloque JSON-safe."""

    if not enabled:
        return _empty_result(
            skipped=True,
            reasoning="Análisis ShazamIO deshabilitado por configuración o por el cliente.",
        )

    try:
        from shazamio import Shazam  # type: ignore
    except Exception as exc:
        return _empty_result(
            skipped=True,
            reasoning="ShazamIO no está instalado; se omitió la verificación de catálogo.",
            error=str(exc),
        )

    path = Path(path)
    if not path.exists():
        return _empty_result(
            skipped=False,
            reasoning="El archivo no existe; no se pudo consultar Shazam.",
            error="file_not_found",
        )

    try:
        shazam = Shazam()
        result = await asyncio.wait_for(shazam.recognize(str(path)), timeout=timeout)
    except asyncio.TimeoutError:
        return _empty_result(
            skipped=False,
            reasoning=f"ShazamIO excedió el tiempo límite de {timeout:.0f}s.",
            error="timeout",
        )
    except Exception as exc:
        return _empty_result(
            skipped=False,
            reasoning=(
                "ShazamIO no pudo reconocer el audio (archivo no indexado, sin conexión "
                f"o formato no soportado): {exc}"
            ),
            error=str(exc),
        )

    if not isinstance(result, dict):
        return _empty_result(
            skipped=False,
            reasoning="ShazamIO devolvió una respuesta inesperada.",
            error="invalid_response",
        )

    matches = result.get("matches") or []
    track = _extract_track(result)
    recognized = bool(result.get("track") or matches)

    if not recognized:
        return _empty_result(
            skipped=False,
            reasoning=(
                "Shazam no reconoció la canción. Esto no implica que sea IA: puede ser "
                "material inédito, un demo, una mezcla privada o un audio no indexado."
            ),
        )

    is_conclusive = bool(track.get("title") and track.get("artist"))
    discount = _discount_for_track(track, recognized)

    data_fields = [
        label
        for label, value in (
            ("título", track.get("title")),
            ("artista", track.get("artist")),
            ("álbum", track.get("album")),
            ("año", track.get("year")),
        )
        if value
    ]
    if is_conclusive:
        reasoning = (
            "Shazam reconoció la canción con título y artista"
            + (f" ({', '.join(data_fields)})" if data_fields else "")
            + f". Se aplica un descuento de {discount:.1f} puntos al puntaje de IA."
        )
    else:
        reasoning = (
            "Shazam encontró una coincidencia parcial, pero faltan datos para una "
            "verificación concluyente. El descuento aplicado es limitado."
        )
    if track.get("lyrics"):
        reasoning += " Shazam también aportó una letra utilizable."

    return sanitize_json(
        {
            "skipped": False,
            "recognized": recognized,
            "is_conclusive": is_conclusive,
            "reasoning": reasoning,
            "track": track,
            "title": track.get("title"),
            "artist": track.get("artist"),
            "album": track.get("album"),
            "year": track.get("year"),
            "genre": track.get("genre"),
            "label": track.get("label"),
            "score_discount": discount,
            "error": None,
        }
    )
