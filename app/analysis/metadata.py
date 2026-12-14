"""Extracción forense de metadatos con Mutagen y ExifTool.

Se leen tags nativos (ID3, MP4, Vorbis, etc.) y, si está disponible, la salida
de ExifTool (pyexiftool). Después se escanean todos los valores en busca de
firmas de herramientas de IA.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..ai_signatures import SignatureScan, detect_ai_signatures
from ..utils import sanitize_json, truncate

try:  # Mutagen es obligatorio, pero se protege para dar un error claro.
    from mutagen import File as MutagenFile
except Exception:  # pragma: no cover - depende del entorno
    MutagenFile = None  # type: ignore[assignment]


YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

FIELD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "title": (
        "title",
        "tit2",
        "tt2",
        "nam",
        "inam",
        "dc:title",
        "©nam",
        "\u00a9nam",
        "com.apple.quicktime.title",
    ),
    "artist": (
        "artist",
        "tpe1",
        "tp1",
        "art",
        "iart",
        "dc:creator",
        "©art",
        "\u00a9art",
        "albumartist",
        "album artist",
        "aart",
    ),
    "album": (
        "album",
        "talb",
        "tal",
        "alb",
        "©alb",
        "\u00a9alb",
        "com.apple.quicktime.album",
    ),
    "year": (
        "date",
        "year",
        "tdrc",
        "tyer",
        "tdor",
        "originaldate",
        "©day",
        "\u00a9day",
        "creationdate",
        "createdate",
        "datetimeoriginal",
        "media createdate",
        "track createdate",
    ),
    "genre": (
        "genre",
        "tcon",
        "tco",
        "gnre",
        "©gen",
        "\u00a9gen",
        "contenttype",
    ),
    "comment": (
        "comment",
        "comm",
        "©cmt",
        "\u00a9cmt",
        "description",
        "desc",
        "summary",
        "subtitle",
    ),
    "encoder": (
        "encoder",
        "encodedby",
        "encoded by",
        "tenc",
        "tsse",
        "tss",
        "©too",
        "\u00a9too",
        "encodingtool",
        "encoding tool",
        "software",
        "creator tool",
        "creatortool",
        "tool",
        "handler",
        "vendor",
        "isft",
    ),
    "lyrics": (
        "lyrics",
        "unsyncedlyrics",
        "unsynced lyrics",
        "syncedlyrics",
        "uslt",
        "©lyr",
        "\u00a9lyr",
        "lyr",
        "lyric",
    ),
}

OUTPUT_FIELDS = ("title", "artist", "album", "year", "genre", "comment", "encoder")


def _as_text(value: Any) -> Optional[str]:
    """Convierte valores de Mutagen/ExifTool a texto legible."""

    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        try:
            return value.decode("utf-8", errors="ignore")
        except Exception:
            return None
    if hasattr(value, "text"):
        return _as_text(getattr(value, "text"))
    if isinstance(value, (list, tuple)):
        parts = [_as_text(item) for item in value]
        return " | ".join(part for part in parts if part)
    if isinstance(value, dict):
        parts = [_as_text(item) for item in value.values()]
        return " | ".join(part for part in parts if part)
    return str(value)


def _extract_year(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    match = YEAR_RE.search(str(value))
    return match.group(1) if match else None


def _add_raw(raw: Dict[str, str], key: str, value: Any) -> None:
    text = _as_text(value)
    if not text:
        return
    text = text.strip()
    if not text:
        return
    # Evita tags binarios gigantes (carátulas, blobs, etc.).
    if len(text) > 4000:
        text = text[:4000] + "…"
    if key in raw:
        if text not in raw[key]:
            raw[key] = f"{raw[key]} | {text}"
    else:
        raw[key] = text


def _read_mutagen_tags(path: Path) -> Tuple[Dict[str, str], List[str]]:
    raw: Dict[str, str] = {}
    warnings: List[str] = []
    if MutagenFile is None:
        warnings.append("Mutagen no está instalado; no se pudieron leer tags nativos.")
        return raw, warnings

    try:
        audio = MutagenFile(str(path), easy=False)
    except Exception as exc:  # pragma: no cover - depende del archivo
        warnings.append(f"Mutagen no pudo abrir el archivo: {exc}")
        return raw, warnings

    if audio is None:
        warnings.append("Mutagen no reconoció el contenedor de audio.")
        return raw, warnings

    tags = getattr(audio, "tags", None)
    if not tags:
        return raw, warnings

    try:
        items = tags.items()
    except Exception:
        try:
            items = [(str(frame), frame) for frame in tags]  # type: ignore[union-attr]
        except Exception as exc:
            warnings.append(f"No se pudieron iterar los tags: {exc}")
            return raw, warnings

    for key, value in items:
        key_text = _as_text(key) or "unknown"
        key_lower = key_text.lower()
        if key_lower.startswith(("apic", "pic", "covr", "metadata_block_picture")):
            continue
        _add_raw(raw, key_text, value)

        # Tags ID3 con descripción (COMM::eng, TXXX:...) se conservan con su
        # clave completa. Los tags MP4/Vorbis suelen ser claves simples.
        key_lower = key_text.lower()
        if key_lower.startswith("comm"):
            _add_raw(raw, "comment", value)
        elif key_lower.startswith("uslt") or key_lower.startswith("sylt"):
            _add_raw(raw, "lyrics", value)
        elif key_lower.startswith("tit2"):
            _add_raw(raw, "title", value)
        elif key_lower.startswith("tpe1"):
            _add_raw(raw, "artist", value)
        elif key_lower.startswith("talb"):
            _add_raw(raw, "album", value)
        elif key_lower.startswith("tdrc") or key_lower.startswith("tyer"):
            _add_raw(raw, "year", value)
        elif key_lower.startswith("tcon"):
            _add_raw(raw, "genre", value)
        elif key_lower.startswith("tenc") or key_lower.startswith("tsse"):
            _add_raw(raw, "encoder", value)

    return raw, warnings


def _read_exiftool_tags(path: Path, enabled: bool) -> Tuple[Dict[str, str], bool, List[str]]:
    if not enabled:
        return {}, False, ["ExifTool deshabilitado por configuración."]

    try:
        from exiftool import ExifToolHelper  # type: ignore
    except Exception as exc:
        return {}, False, [f"pyexiftool no está disponible: {exc}"]

    try:
        with ExifToolHelper() as et:
            results = et.get_tags([str(path)])
    except Exception as exc:
        return {}, False, [f"ExifTool no pudo leer el archivo (¿binario exiftool instalado?): {exc}"]

    raw: Dict[str, str] = {}
    if not results:
        return raw, True, ["ExifTool no devolvió tags."]

    for key, value in results[0].items():
        if str(key).lower() in {"sourcefile", "exiftoolversion"}:
            continue
        _add_raw(raw, f"exiftool:{key}", value)
    return raw, True, []


def _normalized_keys(raw: Mapping[str, str]) -> Dict[str, str]:
    normalized: Dict[str, str] = {}
    for key, value in raw.items():
        key_clean = str(key).lower().replace("_", " ").strip()
        candidates = {key_clean}
        if ":" in key_clean:
            candidates.add(key_clean.split(":")[-1].strip())
        if "/" in key_clean:
            candidates.add(key_clean.split("/")[-1].strip())
        for candidate in candidates:
            if candidate and candidate not in normalized:
                normalized[candidate] = value
    return normalized


def _pick(normalized: Mapping[str, str], field_name: str) -> Optional[str]:
    aliases = FIELD_ALIASES.get(field_name, ())
    for alias in aliases:
        alias_clean = alias.lower().replace("_", " ")
        if alias_clean in normalized:
            return normalized[alias_clean]
    # Búsqueda parcial para claves con prefijos (QuickTime:Title, ID3:Artist…).
    for alias in aliases:
        alias_clean = alias.lower().replace("_", " ")
        for key, value in normalized.items():
            if key.endswith(alias_clean) or alias_clean in key:
                return value
    return None


def _merge_fields(
    fields: Dict[str, Optional[str]],
    raw: Mapping[str, str],
) -> None:
    normalized = _normalized_keys(raw)
    for field_name in OUTPUT_FIELDS + ("lyrics",):
        if fields.get(field_name):
            continue
        value = _pick(normalized, field_name)
        if value:
            fields[field_name] = value


@dataclass
class MetadataResult:
    fields: Dict[str, Optional[str]]
    raw_tags: Dict[str, str]
    scan: SignatureScan
    exiftool_used: bool = False
    warnings: List[str] = field(default_factory=list)
    tag_count: int = 0

    @property
    def lyrics(self) -> Optional[str]:
        return self.fields.get("lyrics")


def extract_metadata(
    path: str | Path,
    *,
    use_exiftool: bool = True,
    filename: Optional[str] = None,
) -> MetadataResult:
    """Lee tags nativos + ExifTool y detecta firmas de IA."""

    path = Path(path)
    warnings: List[str] = []

    raw_tags, mutagen_warnings = _read_mutagen_tags(path)
    warnings.extend(mutagen_warnings)

    exiftool_tags, exiftool_used, exiftool_warnings = _read_exiftool_tags(path, use_exiftool)
    warnings.extend(exiftool_warnings)
    for key, value in exiftool_tags.items():
        _add_raw(raw_tags, key, value)

    fields: Dict[str, Optional[str]] = {name: None for name in OUTPUT_FIELDS + ("lyrics",)}
    _merge_fields(fields, raw_tags)

    # Fallback: el nombre del archivo suele contener título/artista.
    if not fields.get("title"):
        fields["title"] = Path(filename or path.name).stem or None

    fields["year"] = _extract_year(fields.get("year")) or _extract_year(
        " ".join(str(value) for value in raw_tags.values())
    )

    # Normaliza y recorta valores extremos.
    for key in ("title", "artist", "album", "genre"):
        if fields.get(key):
            fields[key] = truncate(str(fields[key]), 300)
    for key in ("comment", "encoder"):
        if fields.get(key):
            fields[key] = truncate(str(fields[key]), 600)

    scan_fields: Dict[str, Any] = dict(fields)
    scan_fields["filename"] = filename or path.name
    scan_fields["raw_tags"] = raw_tags
    scan = detect_ai_signatures(scan_fields)

    if scan.is_conclusive:
        reasoning = (
            scan.reasoning
            + " Una firma explícita de herramienta generativa es evidencia fuerte "
            "de intervención de IA, aunque la canción esté distribuida en plataformas."
        )
    elif scan.generic_hint:
        reasoning = (
            scan.reasoning
            + " Es un indicio, no una prueba: algunos artistas humanos usan textos "
            "promocionales ambiguos."
        )
    else:
        present = [name for name in OUTPUT_FIELDS if fields.get(name)]
        reasoning = (
            "No se detectaron firmas de herramientas de IA en metadatos. "
            f"Campos presentes: {', '.join(present) if present else 'ninguno'}."
        )

    return MetadataResult(
        fields=fields,
        raw_tags=raw_tags,
        scan=scan,
        exiftool_used=exiftool_used,
        warnings=warnings,
        tag_count=len(raw_tags),
    )


def metadata_to_dict(result: MetadataResult, filename: Optional[str] = None) -> Dict[str, Any]:
    """Construye el bloque ``metadata_analysis`` del JSON final."""

    fields = result.fields
    payload: Dict[str, Any] = {
        "title": fields.get("title"),
        "artist": fields.get("artist"),
        "album": fields.get("album"),
        "year": fields.get("year"),
        "genre": fields.get("genre"),
        "comment": fields.get("comment"),
        "encoder": fields.get("encoder"),
    }
    payload.update(result.scan.to_dict())
    payload.update(
        {
            "exiftool_used": result.exiftool_used,
            "tags_scanned": result.tag_count,
            "embedded_lyrics_available": bool(result.lyrics),
            "warnings": result.warnings,
        }
    )
    if filename:
        payload["filename"] = filename
    return sanitize_json(payload)
