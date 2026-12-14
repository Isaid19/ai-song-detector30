"""Detección de firmas de herramientas de generación musical por IA.

El catálogo está basado en la lista solicitada y añade algunas herramientas
conocidas para mejorar la cobertura. La detección se hace sobre metadatos
(título, artista, álbum, comentario, encoder, tags crudos y nombre de archivo).

Principio de diseño: una firma explícita (p. ej. ``SUNO`` en el comentario)
tiene mucho peso; una pista genérica (``AI generated``) sólo eleva el puntaje
sin declarar el caso como concluyente. Las firmas débiles (Adobe, Canva,
Moises, LANDR) se tratan con cautela porque también son herramientas de
producción/masterización humanas.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dataclass_field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .utils import clamp, truncate, unique_preserving_order


@dataclass(frozen=True)
class AISignature:
    name: str
    patterns: Tuple[str, ...]
    strength: str = "strong"  # strong | moderate | weak
    category: str = "music-generation"
    note: str = ""


# ---------------------------------------------------------------------------
# Catálogo de firmas
# ---------------------------------------------------------------------------
# El orden importa: las firmas más específicas van primero para que, ante
# coincidencias solapadas (AISongMarker vs AISong), se prefiera la más larga.
SIGNATURES: Tuple[AISignature, ...] = (
    AISignature("Vidnoz AI Generador", (r"\bvidnoz\s+ai\s+generador\b",), "strong", "music-generation"),
    AISignature("MusicCreator AI", (r"\bmusiccreator\s+ai\b",), "strong"),
    AISignature("ElevenLabs Music", (r"\beleven\s*labs\s+music\b", r"\belevenlabs\s+music\b"), "strong"),
    AISignature("MiniMax Music", (r"\bminimax\s+music\b", r"\bmini\s*max\s+music\b"), "strong"),
    AISignature("AISongMarker", (r"\baisongmarker\b", r"\bai[\s-]?song[\s-]?marker\b"), "strong"),
    AISignature("AiSongGenerator", (r"\bai[\s-]?song[\s-]?generator\b",), "strong"),
    AISignature("AIMusicGen", (r"\bai[\s-]?music[\s-]?gen\b",), "strong"),
    AISignature("AiMakesong", (r"\bai[\s-]?makesong\b", r"\baimakesong\b"), "strong"),
    AISignature("Music Muse", (r"\bmusic\s*muse\b", r"\bmusicmuse\b"), "strong"),
    AISignature("MusicCreator", (r"\bmusiccreator\b",), "strong"),
    AISignature("Amper Music", (r"\bamper(?:\s+music)?\b",), "strong"),
    AISignature("Suno", (r"\bsuno(?:\s*(?:ai|music|studio|\.com))?\b",), "strong"),
    AISignature("Sondo", (r"\bsondo\b", r"\bsoundo\b"), "strong"),
    AISignature("Mureka", (r"\bmureka\b",), "strong"),
    AISignature("Riffusion", (r"\briffusion\b",), "strong"),
    AISignature("Udio", (r"\budio\b",), "strong"),
    AISignature("AIVA", (r"\baiva\b",), "strong"),
    AISignature("Mubert", (r"\bmubert\b",), "strong"),
    AISignature("Soundful", (r"\bsoundful\b",), "strong"),
    AISignature("Soundraw", (r"\bsoundraw\b",), "strong"),
    AISignature("Beatoven", (r"\bbeatoven(?:\.ai)?\b",), "strong"),
    AISignature("Boomy", (r"\bboomy\b",), "strong"),
    AISignature("Stable Audio", (r"\bstable\s+audio\b",), "strong"),
    AISignature("Sonauto", (r"\bsonauto\b",), "strong"),
    AISignature("MusicGen", (r"\bmusicgen\b",), "strong"),
    AISignature("Lyria", (r"\blyria\b",), "strong"),
    AISignature("Treblo", (r"\btreblo\b",), "strong"),
    AISignature("Song.do", (r"\bsong\.do\b",), "moderate"),
    AISignature("MusicGPT", (r"\bmusicgpt\b",), "moderate"),
    AISignature("Musicfui", (r"\bmusicfui\b", r"\bmusicfy\b"), "moderate"),
    AISignature("Loudly", (r"\bloudly\b",), "moderate"),
    AISignature("Google Gemini", (r"\bgoogle\s+gemini\b", r"\bgemini\s+(?:ai|music)\b"), "strong"),
    AISignature("Gemini", (r"\bgemini\b",), "weak", "music-generation", "Nombre genérico; sólo es indicio débil si no aparece como Google Gemini/Gemini AI."),
    AISignature("ElevenLabs", (r"\beleven\s*labs\b", r"\belevenlabs\b"), "moderate", "voice-generation"),
    AISignature("MiniMax", (r"\bminimax\b", r"\bmini\s*max\b"), "moderate"),
    AISignature("Vidnoz AI", (r"\bvidnoz\b",), "moderate"),
    AISignature("AISong", (r"\bai[\s-]?song\b", r"\baisong\b"), "moderate"),
    AISignature("Moises", (r"\bmoises(?:\.ai)?\b",), "weak", "stem-separation", "También es una herramienta de separación de stems; no implica generación."),
    AISignature("LANDR", (r"\blandr\b",), "weak", "mastering", "Masterización automática; puede usarse en música humana."),
    AISignature("Canva", (r"\bcanva\b",), "weak", "design", "Herramienta de diseño/creación; sólo es indicio débil."),
    AISignature("Adobe", (r"\badobe\b",), "weak", "editing", "Sólo se marca si no es Adobe Audition/Premiere (edición humana)."),
)


GENERIC_AI_PATTERNS: Tuple[str, ...] = (
    r"\bai[\s-]?generated\b",
    r"\bgenerated\s+(?:with|by|using)\s+(?:ai|a\.i\.|artificial intelligence)\b",
    r"\b(?:made|created|composed|produced)\s+(?:with|by|using)\s+(?:ai|a\.i\.|artificial intelligence)\b",
    r"\b(?:ai|a\.i\.|artificial intelligence|inteligencia artificial|ia)[\s-]*(?:generated|generada?|made|created|composed|produced|music|song|audio)\b",
    r"\bgenerado\s+por\s+(?:ia|inteligencia artificial|ai)\b",
    r"\bgenerada\s+por\s+(?:ia|inteligencia artificial|ai)\b",
    r"\bhecho\s+con\s+(?:ia|inteligencia artificial|ai)\b",
    r"\btext[\s-]to[\s-]music\b",
    r"\bprompt[\s-]to[\s-]song\b",
    r"\bgenerative\s+music\b",
    r"\bm[uú]sica\s+generativa\b",
    r"\bsynthetic\s+(?:music|audio|voice)\b",
    r"\bneural\s+(?:music|audio|synthesis)\b",
    r"\bai[\s-]?music\b",
    r"\bia[\s-]?music\b",
)

_GENERIC_RE = tuple(re.compile(pattern, re.IGNORECASE) for pattern in GENERIC_AI_PATTERNS)
_SIGNATURE_RE: Dict[str, Tuple[re.Pattern[str], ...]] = {
    sig.name: tuple(re.compile(pattern, re.IGNORECASE) for pattern in sig.patterns)
    for sig in SIGNATURES
}

# Campos donde una firma es más significativa.
FIELD_PRIORITY = {
    "encoder": 0,
    "encoded_by": 0,
    "comment": 1,
    "description": 2,
    "title": 3,
    "artist": 4,
    "album": 5,
    "genre": 6,
    "year": 7,
    "filename": 8,
}

_STRENGTH_SCORE = {"strong": 95.0, "moderate": 76.0, "weak": 45.0}
_STRENGTH_RANK = {"strong": 3, "moderate": 2, "weak": 1}


@dataclass
class SignatureScan:
    tool: Optional[str] = None
    strength: Optional[str] = None
    field: Optional[str] = None
    value: Optional[str] = None
    matches: List[Dict[str, Any]] = dataclass_field(default_factory=list)
    generic_hint: bool = False
    generic_field: Optional[str] = None
    generic_value: Optional[str] = None
    generic_matches: List[Dict[str, Any]] = dataclass_field(default_factory=list)
    score: float = 0.0
    is_conclusive: bool = False
    reasoning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ai_tool_detected": self.tool,
            "signature_strength": self.strength,
            "matched_field": self.field,
            "matched_value": self.value,
            "signatures": self.matches,
            "generic_ai_hint": self.generic_hint,
            "generic_hint_field": self.generic_field,
            "generic_hint_value": self.generic_value,
            "generic_hints": self.generic_matches,
            "metadata_ai_score": round(clamp(self.score), 2),
            "is_conclusive": self.is_conclusive,
            "reasoning": self.reasoning,
        }


def _iter_strings(value: Any) -> Iterable[str]:
    if value is None:
        return
    if isinstance(value, str):
        if value.strip():
            yield value
        return
    if isinstance(value, (bytes, bytearray)):
        try:
            decoded = value.decode("utf-8", errors="ignore")
        except Exception:
            return
        if decoded.strip():
            yield decoded
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _iter_strings(key)
            yield from _iter_strings(item)
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _iter_strings(item)
        return
    if isinstance(value, (int, float)):
        # Los números no aportan firmas; se omiten para evitar falsos positivos
        # (p. ej. años o pistas que coincidan con un nombre corto).
        return
    yield str(value)


def _flatten_fields(fields: Mapping[str, Any]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for field_name, raw_value in fields.items():
        for text in _iter_strings(raw_value):
            pairs.append((str(field_name), text))
    return pairs


def _text_variants(text: str) -> List[str]:
    """Incluye una variante con ``_``/``-`` convertidos en espacios.

    Los nombres de archivo suelen usar ``track_suno_final.mp3``; el guion bajo
    es un carácter de palabra para ``\\b``, así que sin esta variante la firma
    quedaría oculta.
    """

    variants = [text]
    normalized = re.sub(r"[_\-]+", " ", text)
    if normalized != text:
        variants.append(normalized)
    return variants


def _find_signature_matches(text: str) -> List[Tuple[AISignature, str]]:
    found: List[Tuple[AISignature, str]] = []
    for variant in _text_variants(text):
        for signature in SIGNATURES:
            if signature.name == "Adobe":
                lowered = variant.lower()
                if "audition" in lowered or "premiere" in lowered:
                    continue
            for regex in _SIGNATURE_RE[signature.name]:
                for match in regex.finditer(variant):
                    matched = match.group(0).strip()
                    if matched:
                        found.append((signature, matched))
                        break
                else:
                    continue
                break
    # Deduplica manteniendo la primera coincidencia.
    deduped: List[Tuple[AISignature, str]] = []
    seen = set()
    for signature, matched in found:
        key = (signature.name, matched.lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append((signature, matched))
    return deduped


def _find_generic_matches(text: str) -> List[str]:
    found: List[str] = []
    for variant in _text_variants(text):
        for regex in _GENERIC_RE:
            match = regex.search(variant)
            if match:
                found.append(match.group(0).strip())
    return unique_preserving_order(found)


def detect_ai_signatures(fields: Mapping[str, Any]) -> SignatureScan:
    """Escanea todos los campos y devuelve la mejor evidencia encontrada."""

    pairs = _flatten_fields(fields)
    signature_matches: List[Dict[str, Any]] = []
    generic_matches: List[Dict[str, Any]] = []

    for field_name, text in pairs:
        for signature, matched in _find_signature_matches(text):
            signature_matches.append(
                {
                    "tool": signature.name,
                    "strength": signature.strength,
                    "category": signature.category,
                    "field": field_name,
                    "value": truncate(text, 240),
                    "match": truncate(matched, 80),
                    "note": signature.note,
                }
            )
        for matched in _find_generic_matches(text):
            generic_matches.append(
                {
                    "hint": truncate(matched, 80),
                    "field": field_name,
                    "value": truncate(text, 240),
                }
            )

    result = SignatureScan()
    result.matches = signature_matches
    result.generic_matches = generic_matches
    result.generic_hint = bool(generic_matches)
    if generic_matches:
        result.generic_field = generic_matches[0]["field"]
        result.generic_value = generic_matches[0]["value"]

    if signature_matches:
        def sort_key(item: Mapping[str, Any]) -> Tuple[int, int, int]:
            strength = _STRENGTH_RANK.get(str(item.get("strength")), 0)
            priority = FIELD_PRIORITY.get(str(item.get("field")), 99)
            return (strength, -priority, len(str(item.get("match", ""))))

        best = max(signature_matches, key=sort_key)
        result.tool = best["tool"]
        result.strength = best["strength"]
        result.field = best["field"]
        result.value = best["value"]
        distinct_tools = {item["tool"] for item in signature_matches}
        base = _STRENGTH_SCORE.get(str(best["strength"]), 50.0)
        bonus = min(4.0, max(0, len(distinct_tools) - 1) * 2.0)
        result.score = clamp(base + bonus)
        result.is_conclusive = str(best["strength"]) in {"strong", "moderate"}
        result.reasoning = (
            f"Firma de IA '{result.tool}' ({result.strength}) encontrada en el campo "
            f"'{result.field}': {truncate(str(result.value), 180)}."
        )
        if len(distinct_tools) > 1:
            result.reasoning += f" Se detectaron {len(distinct_tools)} herramientas distintas."
        if result.generic_hint:
            result.reasoning += " Además hay indicios genéricos de contenido generado por IA."
        return result

    if generic_matches:
        result.score = 45.0
        result.is_conclusive = False
        result.reasoning = (
            "No se identificó una herramienta concreta, pero los metadatos contienen "
            f"indicios genéricos de IA en el campo '{result.generic_field}': "
            f"{truncate(str(result.generic_value), 180)}."
        )
        return result

    result.score = 0.0
    result.is_conclusive = False
    result.reasoning = "No se encontraron firmas ni indicios de herramientas de IA en los metadatos."
    return result


def known_tools() -> List[str]:
    """Devuelve el catálogo de herramientas para documentación/healthcheck."""

    return unique_preserving_order(signature.name for signature in SIGNATURES)
