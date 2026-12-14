"""Obtención y análisis heurístico de letras.

La letra puede venir de:
  1. el cliente (API/CLI),
  2. un tag embebido (USLT, ©lyr, etc.),
  3. un archivo sidecar (.lrc / .txt),
  4. Shazam (si la respuesta incluye la sección LYRICS),
  5. LRCLIB (búsqueda remota opcional).

El análisis es lingüístico-heurístico, sin modelos generativos externos. Mide
naturalidad, originalidad temática, coherencia emocional, repetición,
especificidad narrativa y variación estructural. Son señales probabilísticas:
una letra simple no demuestra que sea IA.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..utils import (
    clamp,
    high_value_score,
    low_variation_score,
    sanitize_json,
    truncate,
)

try:
    import httpx
except Exception:  # pragma: no cover
    httpx = None  # type: ignore[assignment]


TOKEN_RE = re.compile(r"[a-záéíóúüñç'’]+", re.IGNORECASE)
SECTION_RE = re.compile(
    r"^\s*\[(verse|chorus|bridge|intro|outro|pre[- ]?chorus|hook|refrain|"
    r"verso|estribillo|coro|puente|introducción|intro|outro|pre[- ]?coro|"
    r"gancho)[^\]]*\]\s*$",
    re.IGNORECASE,
)
LRC_TIMESTAMP_RE = re.compile(r"\[\d{1,2}:\d{2}(?:[.:]\d{1,3})?\]")
LRC_META_RE = re.compile(r"^\s*\[(?:ar|ti|al|by|offset|re|ve|length|lang|tool):.*\]\s*$", re.IGNORECASE)

STOPWORDS = {
    # Inglés
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could",
    "did", "do", "does", "doing", "don", "down", "for", "from", "get", "got", "had",
    "has", "have", "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "just", "know", "like", "me", "more", "my", "no",
    "not", "now", "of", "on", "one", "or", "our", "out", "she", "so", "some", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "too", "up", "us", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your", "yours", "yeah", "oh",
    "ooh", "ah", "uh", "la", "na", "hey", "whoa", "mmm", "hmm",
    # Español
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a",
    "ante", "con", "contra", "para", "por", "según", "sin", "so", "sobre", "tras",
    "y", "e", "ni", "o", "u", "pero", "sino", "que", "como", "cuando", "donde",
    "porque", "pues", "si", "no", "ya", "muy", "más", "menos", "también", "tan",
    "tanto", "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas", "aquel",
    "aquella", "mi", "mis", "tu", "tus", "su", "sus", "nuestro", "nuestra", "me",
    "te", "se", "nos", "les", "lo", "le", "es", "son", "era", "fue", "ser", "estar",
    "estoy", "estás", "está", "estamos", "están", "he", "has", "ha", "hemos", "han",
    "hay", "fue", "era", "fui", "eres", "soy", "somos", "yo", "tú", "él", "ella",
    "nosotros", "vosotros", "ellos", "ellas", "todo", "toda", "todos", "todas",
    "otro", "otra", "otros", "otras", "bien", "mal", "aquí", "allí", "ahora",
    "entonces", "siempre", "nunca", "nada", "algo", "alguien", "nadie", "yo",
    "quiero", "tengo", "tienes", "tiene", "hacer", "hace", "haces", "voy", "vas",
    "va", "vamos", "van", "dale", "oye", "ay", "eh", "uh", "oh", "ah", "mmm",
}

POSITIVE_WORDS = {
    "amor", "love", "luz", "light", "feliz", "happy", "alegría", "joy", "hope",
    "esperanza", "sonrisa", "smile", "brillo", "shine", "cielo", "sky", "sueño",
    "dream", "volar", "fly", "libre", "free", "corazón", "heart", "fuego", "fire",
    "sol", "sun", "vida", "life", "paz", "peace", "abrazo", "hug", "belleza",
    "beauty", "magia", "magic", "ganar", "win", "fuerte", "strong", "mejor", "better",
    "gracias", "thanks", "risa", "laugh", "paraíso", "paradise", "eterno", "eternal",
}

NEGATIVE_WORDS = {
    "dolor", "pain", "triste", "sad", "llanto", "cry", "lágrima", "tear", "miedo",
    "fear", "odio", "hate", "solo", "alone", "vacío", "empty", "perdido", "lost",
    "frío", "cold", "oscuridad", "darkness", "muerte", "death", "herida", "wound",
    "adiós", "goodbye", "mentira", "lie", "trampa", "trap", "guerra", "war", "caer",
    "fall", "roto", "broken", "sin", "without", "nunca", "never", "fracaso", "failure",
    "culpa", "guilt", "vergüenza", "shame", "rabia", "anger", "furia", "fury",
}

HIGH_AROUSAL = {
    "fuego", "fire", "grito", "scream", "corre", "run", "salta", "jump", "rompe",
    "break", "explota", "explode", "furia", "fury", "rabia", "rage", "electricidad",
    "electric", "fiesta", "party", "baila", "dance", "vuela", "fly", "caos", "chaos",
    "pulso", "pulse", "salvaje", "wild", "fuerte", "strong", "rápido", "fast",
}

LOW_AROUSAL = {
    "calma", "calm", "suave", "soft", "lento", "slow", "silencio", "silence",
    "susurro", "whisper", "dormir", "sleep", "sueño", "dream", "noche", "night",
    "luna", "moon", "mar", "sea", "lluvia", "rain", "melancolía", "melancholy",
    "triste", "sad", "solo", "alone", "vacío", "empty", "respira", "breathe",
}

CLICHE_PHRASES = {
    "broken heart", "neon lights", "dancing in the dark", "lost in the night",
    "rise up", "break free", "in the end", "hold on", "let it go", "heart of gold",
    "burning desire", "endless love", "fading away", "whispers in the dark",
    "tears in the rain", "light in the darkness", "fire in my soul", "chasing the sun",
    "under the stars", "forever and ever", "take me home", "set me free",
    "corazón roto", "luces de neón", "bailando en la oscuridad", "perdido en la noche",
    "no me dejes", "sin ti", "para siempre", "fuego en el alma", "bajo las estrellas",
    "lágrimas en la lluvia", "vuelve a mí", "me haces volar", "sueños rotos",
    "noche eterna", "llévame lejos", "libérame", "en la oscuridad", "hasta el final",
}

CLICHE_WORDS = {
    "love", "heart", "baby", "night", "fire", "forever", "tears", "rain", "light",
    "shadow", "dream", "soul", "free", "fly", "high", "alone", "miss", "burn",
    "shine", "broken", "angel", "heaven", "paradise", "kiss", "goodbye", "empty",
    "amor", "corazón", "nena", "noche", "fuego", "siempre", "lágrimas", "lluvia",
    "luz", "sombra", "sueño", "alma", "libre", "volar", "alto", "solo", "extraño",
    "arder", "brillar", "roto", "ángel", "cielo", "paraíso", "beso", "adiós",
    "vacío", "eterno", "eterna", "oscuridad", "estrella", "estrellas",
}

AI_WORDS = {
    "ethereal", "tapestry", "kaleidoscope", "constellation", "constellations",
    "hologram", "holographic", "algorithm", "algorithms", "synthetic", "neural",
    "binary", "paradigm", "transcend", "transcendent", "infinite", "celestial",
    "whisper", "whispers", "echo", "echoes", "digital", "circuit", "circuitry",
    "cybernetic", "virtual", "simulation", "fractal", "quantum", "void", "abyss",
    "eternity", "serenade", "reverie", "labyrinth", "oblivion", "ephemeral",
    "luminous", "velvet", "crimson", "porcelain", "chrome", "galaxy", "cosmos",
    "pulse", "static", "electric", "symphony", "harmony", "melody", "rhythm",
}

THEME_WORDS = {
    "love", "heart", "baby", "night", "fire", "dance", "dream", "tears", "pain",
    "soul", "kiss", "eyes", "rain", "light", "dark", "free", "fly", "world",
    "amor", "corazón", "nena", "noche", "fuego", "bailar", "sueño", "lágrimas",
    "dolor", "alma", "beso", "ojos", "lluvia", "luz", "oscuro", "libre", "volar",
    "mundo", "vida", "muerte",
}

SENSORY_WORDS = {
    "ver", "see", "mirar", "look", "tocar", "touch", "sentir", "feel", "oír", "hear",
    "escuchar", "listen", "oler", "smell", "sabor", "taste", "frío", "cold", "calor",
    "heat", "cálido", "warm", "suave", "soft", "áspero", "rough", "brillante", "bright",
    "oscuro", "dark", "rojo", "red", "azul", "blue", "verde", "green", "piel", "skin",
    "manos", "hands", "labios", "lips", "ojos", "eyes", "voz", "voice", "susurro",
    "whisper", "olor", "scent", "dulce", "sweet", "amargo", "bitter",
}

CONCRETE_WORDS = {
    "car", "coche", "street", "calle", "phone", "teléfono", "door", "puerta", "window",
    "ventana", "house", "casa", "room", "habitación", "bed", "cama", "table", "mesa",
    "chair", "silla", "train", "tren", "bus", "autobús", "plane", "avión", "road",
    "carretera", "city", "ciudad", "town", "pueblo", "bar", "café", "coffee", "beer",
    "cerveza", "wine", "vino", "cigarette", "cigarro", "jacket", "chaqueta", "shoes",
    "zapatos", "ring", "anillo", "letter", "carta", "photo", "foto", "mirror", "espejo",
    "clock", "reloj", "rain", "lluvia", "snow", "nieve", "sun", "sol", "moon", "luna",
    "star", "estrella", "ocean", "océano", "river", "río", "mountain", "montaña",
}

PLACE_WORDS = {
    "madrid", "barcelona", "mexico", "méxico", "bogota", "bogotá", "buenos aires",
    "lima", "santiago", "caracas", "quito", "havana", "la habana", "paris", "parís",
    "london", "londres", "new york", "nueva york", "tokyo", "tokio", "berlin", "berlín",
    "rome", "roma", "lisbon", "lisboa", "california", "texas", "florida", "miami",
    "brooklyn", "chicago", "seattle", "spain", "españa", "mexico", "colombia",
    "argentina", "chile", "peru", "perú", "venezuela", "cuba", "usa", "europa",
}

TIME_WORDS = {
    "today", "tonight", "yesterday", "tomorrow", "morning", "evening", "night",
    "summer", "winter", "spring", "autumn", "fall", "monday", "friday", "saturday",
    "sunday", "hoy", "anoche", "ayer", "mañana", "tarde", "noche", "madrugada",
    "verano", "invierno", "primavera", "otoño", "lunes", "viernes", "sábado",
    "domingo", "enero", "diciembre", "año", "year", "mes", "month", "semana", "week",
}

FIRST_PERSON = {
    "i", "me", "my", "mine", "we", "us", "our", "ours", "yo", "mi", "mis", "me",
    "nosotros", "nosotras", "nuestro", "nuestra", "nuestros", "nuestras",
}

NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez",
    "cien", "mil", "hundred", "thousand", "million", "millón",
}

SPANISH_HINTS = {
    "que", "de", "la", "el", "los", "las", "y", "en", "un", "una", "por", "para",
    "con", "sin", "mi", "tu", "su", "corazón", "amor", "noche", "vida", "sueño",
    "quiero", "tengo", "eres", "estoy", "nunca", "siempre", "bailar", "lluvia",
}

ENGLISH_HINTS = {
    "the", "and", "you", "me", "my", "love", "night", "heart", "we", "i", "to",
    "of", "in", "on", "with", "without", "never", "always", "dance", "rain",
    "dream", "fire", "baby", "yeah", "oh",
}


@dataclass
class LyricsResult:
    text: Optional[str]
    source: str
    language: str = "unknown"
    analysis: Dict[str, Any] = field(default_factory=dict)


def clean_lrc(text: str) -> str:
    lines: List[str] = []
    for raw_line in str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if LRC_META_RE.match(raw_line):
            continue
        line = LRC_TIMESTAMP_RE.sub("", raw_line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def _read_sidecar(path: Path) -> Optional[str]:
    candidates = [
        path.with_suffix(".lrc"),
        path.with_suffix(".txt"),
        path.with_suffix(".lyrics"),
        path.with_name(path.stem + ".lyrics.txt"),
    ]
    for candidate in candidates:
        if not candidate.exists() or candidate == path:
            continue
        try:
            raw = candidate.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            raw = candidate.read_text(encoding="latin-1", errors="ignore")
        except Exception:
            continue
        cleaned = clean_lrc(raw)
        if cleaned.strip():
            return cleaned
    return None


def _detect_language(tokens: Sequence[str], text: str) -> str:
    token_set = set(tokens)
    spanish = len(token_set & SPANISH_HINTS)
    english = len(token_set & ENGLISH_HINTS)
    if "ñ" in text.lower() or "¿" in text or "¡" in text:
        spanish += 2
    if spanish > english + 1:
        return "es"
    if english > spanish + 1:
        return "en"
    return "unknown"


async def fetch_lrclib_lyrics(
    title: Optional[str],
    artist: Optional[str],
    album: Optional[str] = None,
    duration: Optional[float] = None,
    *,
    timeout: float = 10.0,
) -> Optional[str]:
    """Busca letra en LRCLIB (API pública, sin API key)."""

    if httpx is None or not title or not artist:
        return None

    headers = {
        "User-Agent": "AI-Music-Detector/1.0 (forensic heuristic research; contact: local)",
        "Accept": "application/json",
    }
    params: Dict[str, Any] = {"track_name": title, "artist_name": artist}
    if album:
        params["album_name"] = album
    if duration and duration > 0:
        params["duration"] = int(round(duration))

    base = "https://lrclib.net/api"
    try:
        async with httpx.AsyncClient(timeout=timeout, headers=headers, follow_redirects=True) as client:
            response = await client.get(f"{base}/get", params=params)
            if response.status_code == 200:
                data = response.json()
                text = data.get("plainLyrics") or data.get("syncedLyrics")
                if text:
                    return clean_lrc(text)

            search_params = {"track_name": title, "artist_name": artist}
            response = await client.get(f"{base}/search", params=search_params)
            if response.status_code != 200:
                return None
            results = response.json()
            if not isinstance(results, list) or not results:
                return None

            # Prefiere la coincidencia con duración más cercana.
            if duration and duration > 0:
                results = sorted(
                    results,
                    key=lambda item: abs(float(item.get("duration") or 0) - duration),
                )
            for item in results[:8]:
                text = item.get("plainLyrics") or item.get("syncedLyrics")
                if text:
                    return clean_lrc(text)
    except Exception:
        return None
    return None


async def resolve_lyrics(
    path: str | Path,
    *,
    metadata_fields: Mapping[str, Any],
    shazam: Mapping[str, Any] | None = None,
    provided: Optional[str] = None,
    remote_lookup: bool = True,
    timeout: float = 10.0,
    duration: Optional[float] = None,
) -> LyricsResult:
    """Resuelve la mejor letra disponible y su procedencia."""

    if provided and provided.strip():
        return LyricsResult(clean_lrc(provided), "provided")

    embedded = metadata_fields.get("lyrics")
    if isinstance(embedded, str) and embedded.strip():
        return LyricsResult(clean_lrc(embedded), "embedded_tag")

    sidecar = _read_sidecar(Path(path))
    if sidecar:
        return LyricsResult(sidecar, "sidecar_file")

    if shazam:
        shazam_track = shazam.get("track")
        if isinstance(shazam_track, dict):
            text = shazam_track.get("lyrics")
            if isinstance(text, str) and text.strip():
                return LyricsResult(clean_lrc(text), "shazam")

    if remote_lookup:
        text = await fetch_lrclib_lyrics(
            metadata_fields.get("title"),
            metadata_fields.get("artist"),
            metadata_fields.get("album"),
            duration,
            timeout=timeout,
        )
        if not text and shazam:
            text = await fetch_lrclib_lyrics(
                shazam.get("title") or metadata_fields.get("title"),
                shazam.get("artist") or metadata_fields.get("artist"),
                shazam.get("album") or metadata_fields.get("album"),
                duration,
                timeout=timeout,
            )
        if text:
            return LyricsResult(text, "lrclib")

    return LyricsResult(None, "unavailable")


def _as_lines(text: str) -> Tuple[List[str], List[str]]:
    raw_lines = [line.strip() for line in str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    raw_lines = [line for line in raw_lines if line]
    markers = [line for line in raw_lines if SECTION_RE.match(line)]
    lyrics_lines = [line for line in raw_lines if not SECTION_RE.match(line)]
    return lyrics_lines, markers


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\wáéíóúüñç' ]+", " ", line.lower())).strip()


def _ngrams(tokens: Sequence[str], n: int) -> Iterable[Tuple[str, ...]]:
    if len(tokens) < n:
        return
    for index in range(len(tokens) - n + 1):
        yield tuple(tokens[index : index + n])


def _rhyme_key(word: str) -> str:
    word = re.sub(r"[^a-záéíóúüñ]", "", word.lower())
    return word[-3:] if len(word) >= 3 else word


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def analyze_lyrics(text: Optional[str], source: str = "provided") -> Dict[str, Any]:
    """Analiza una letra y devuelve el bloque ``lyrics_analysis``."""

    base: Dict[str, Any] = {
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
        "source": source,
        "language": "unknown",
        "reasoning": "No hay letra disponible; el análisis lingüístico se omite.",
    }

    if not text or not str(text).strip():
        return sanitize_json(base)

    lines, markers = _as_lines(str(text))
    if not lines:
        base["reasoning"] = "El texto aportado sólo contiene marcadores de sección."
        return sanitize_json(base)

    full_text = "\n".join(lines)
    tokens = TOKEN_RE.findall(full_text.lower())
    tokens = [token for token in tokens if token]
    word_count = len(tokens)
    line_count = len(lines)

    if word_count < 12 or line_count < 2:
        base.update(
            {
                "available": False,
                "word_count": word_count,
                "line_count": line_count,
                "source": source,
                "language": _detect_language(tokens, full_text),
                "reasoning": (
                    "La letra es demasiado corta para un análisis lingüístico fiable "
                    f"({word_count} palabras, {line_count} líneas)."
                ),
            }
        )
        return sanitize_json(base)

    content_words = [token for token in tokens if token not in STOPWORDS and len(token) > 2]
    content_counts = Counter(content_words)
    unique_tokens = len(set(tokens))
    type_token_ratio = _safe_ratio(unique_tokens, word_count)
    unique_content_ratio = _safe_ratio(len(content_counts), max(1, len(content_words)))

    normalized_lines = [_normalize_line(line) for line in lines]
    non_empty_normalized = [line for line in normalized_lines if line]
    unique_lines = len(set(non_empty_normalized))
    unique_line_ratio = _safe_ratio(unique_lines, max(1, len(non_empty_normalized)))
    repeated_line_ratio = 1.0 - unique_line_ratio

    adjacent_duplicates = sum(
        1
        for index in range(1, len(non_empty_normalized))
        if non_empty_normalized[index] == non_empty_normalized[index - 1]
    )
    adjacent_duplicate_ratio = _safe_ratio(adjacent_duplicates, max(1, len(non_empty_normalized) - 1))

    all_bigrams = list(_ngrams(tokens, 2))
    all_trigrams = list(_ngrams(tokens, 3))
    all_fourgrams = list(_ngrams(tokens, 4))
    repeated_bigrams = sum(1 for count in Counter(all_bigrams).values() if count > 1)
    repeated_trigrams = sum(1 for count in Counter(all_trigrams).values() if count > 1)
    repeated_fourgrams = sum(1 for count in Counter(all_fourgrams).values() if count > 1)
    repeated_ngram_ratio = _safe_ratio(
        repeated_bigrams + repeated_trigrams + repeated_fourgrams,
        max(1, len(all_bigrams) + len(all_trigrams) + len(all_fourgrams)),
    )

    line_lengths = [len(TOKEN_RE.findall(line)) for line in lines]
    line_lengths = [length for length in line_lengths if length > 0]
    line_mean = sum(line_lengths) / max(1, len(line_lengths))
    line_std = math.sqrt(
        sum((length - line_mean) ** 2 for length in line_lengths) / max(1, len(line_lengths))
    )
    line_cv = _safe_ratio(line_std, line_mean)

    punctuation_ratio = _safe_ratio(
        sum(1 for line in lines if re.search(r"[.!?…]$", line.strip())),
        line_count,
    )
    capitalized_starts = sum(1 for line in lines if line.strip()[:1].isupper())
    capitalization_ratio = _safe_ratio(capitalized_starts, line_count)

    lower_text = full_text.lower()
    cliche_phrase_hits = [phrase for phrase in CLICHE_PHRASES if phrase in lower_text]
    cliche_word_hits = [word for word in CLICHE_WORDS if word in content_counts]
    cliche_hits = len(cliche_phrase_hits) + sum(content_counts[word] for word in cliche_word_hits)
    cliche_rate = _safe_ratio(cliche_hits, word_count) * 100.0

    ai_word_hits = [word for word in AI_WORDS if word in content_counts]
    ai_word_count = sum(content_counts[word] for word in ai_word_hits)
    ai_word_rate = _safe_ratio(ai_word_count, word_count) * 100.0

    theme_hits = [word for word in THEME_WORDS if word in content_counts]
    theme_count = sum(content_counts[word] for word in theme_hits)
    theme_rate = _safe_ratio(theme_count, max(1, len(content_words))) * 100.0
    top_content = content_counts.most_common(10)
    top_share = _safe_ratio(sum(count for _, count in top_content), max(1, len(content_words)))

    # Sentimiento y coherencia emocional por línea.
    line_valences: List[float] = []
    emotion_word_total = 0
    arousal_values: List[float] = []
    for line in lines:
        line_tokens = TOKEN_RE.findall(line.lower())
        positive = sum(1 for token in line_tokens if token in POSITIVE_WORDS)
        negative = sum(1 for token in line_tokens if token in NEGATIVE_WORDS)
        high = sum(1 for token in line_tokens if token in HIGH_AROUSAL)
        low = sum(1 for token in line_tokens if token in LOW_AROUSAL)
        emotion_word_total += positive + negative
        valence = (positive - negative) / (positive + negative + 1.0)
        line_valences.append(valence)
        arousal_values.append((high - low) / (high + low + 1.0))

    emotional_word_rate = _safe_ratio(emotion_word_total, word_count) * 100.0
    if len(line_valences) >= 2:
        valence_mean = sum(line_valences) / len(line_valences)
        valence_std = math.sqrt(
            sum((value - valence_mean) ** 2 for value in line_valences) / len(line_valences)
        )
    else:
        valence_std = 0.0

    non_zero_valences = [value for value in line_valences if abs(value) > 0.05]
    sign_changes = sum(
        1
        for index in range(1, len(non_zero_valences))
        if (non_zero_valences[index] > 0) != (non_zero_valences[index - 1] > 0)
    )
    sign_change_rate = _safe_ratio(sign_changes, max(1, len(non_zero_valences) - 1))

    if emotional_word_rate < 0.8:
        emotional_score = 50.0  # Sin evidencia suficiente: neutro.
    else:
        flatness = clamp((1.0 - min(1.0, valence_std / 0.55)) * 100.0)
        incoherence = high_value_score(sign_change_rate, ai_value=0.45, human_value=0.10)
        emotional_score = 0.65 * flatness + 0.35 * incoherence

    # Especificidad narrativa.
    number_hits = len(re.findall(r"\b\d+\b", full_text))
    number_word_hits = sum(1 for token in tokens if token in NUMBER_WORDS)
    proper_nouns = re.findall(r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúüñ]{2,}\b", full_text)
    proper_nouns = [word for word in proper_nouns if word.lower() not in STOPWORDS]
    place_hits = sum(1 for token in tokens if token in PLACE_WORDS)
    time_hits = sum(1 for token in tokens if token in TIME_WORDS)
    sensory_hits = sum(1 for token in tokens if token in SENSORY_WORDS)
    concrete_hits = sum(1 for token in tokens if token in CONCRETE_WORDS)
    first_person_hits = sum(1 for token in tokens if token in FIRST_PERSON)

    word_denominator = max(1, word_count)
    specificity_components = {
        "numbers": min(20.0, _safe_ratio(number_hits + number_word_hits, word_denominator) * 100.0 * 5.0),
        "proper_nouns": min(25.0, _safe_ratio(len(proper_nouns), word_denominator) * 100.0 * 3.5),
        "places": min(15.0, _safe_ratio(place_hits, word_denominator) * 100.0 * 8.0),
        "time": min(10.0, _safe_ratio(time_hits, word_denominator) * 100.0 * 5.0),
        "sensory": min(15.0, _safe_ratio(sensory_hits, word_denominator) * 100.0 * 4.0),
        "concrete": min(10.0, _safe_ratio(concrete_hits, word_denominator) * 100.0 * 4.0),
        "first_person": min(5.0, _safe_ratio(first_person_hits, word_denominator) * 100.0 * 1.2),
    }
    specificity_index = clamp(sum(specificity_components.values()))

    # Estructura y rima.
    rhyme_keys = [_rhyme_key(line.split()[-1]) for line in lines if line.split()]
    rhyme_keys = [key for key in rhyme_keys if key]
    rhyme_diversity = _safe_ratio(len(set(rhyme_keys)), max(1, len(rhyme_keys)))
    section_types: List[str] = []
    for marker in markers:
        section_match = SECTION_RE.match(marker)
        if section_match and section_match.lastindex:
            section_types.append(section_match.group(1).lower())
    stanza_breaks = max(0, len(markers) - 1) if markers else max(0, str(text).count("\n\n"))
    bridge_present = any("bridge" in section or "puente" in section for section in section_types)

    line_uniformity = low_variation_score(line_cv, cv_human=0.75, cv_ai=0.22)

    naturalness_score = clamp(
        0.35 * high_value_score(cliche_rate, ai_value=6.0, human_value=1.0)
        + 0.25 * high_value_score(ai_word_rate, ai_value=3.5, human_value=0.2)
        + 0.25 * line_uniformity
        + 0.15 * clamp(100.0 - punctuation_ratio * 100.0 if line_count >= 6 else 50.0)
    )

    low_diversity = clamp(100.0 - (type_token_ratio - 0.25) / 0.35 * 100.0)
    originality_score = clamp(
        0.35 * low_diversity
        + 0.35 * high_value_score(top_share, ai_value=0.45, human_value=0.20)
        + 0.30 * high_value_score(theme_rate, ai_value=9.0, human_value=2.0)
    )

    repetition_score = clamp(
        0.40 * high_value_score(repeated_ngram_ratio, ai_value=0.40, human_value=0.12)
        + 0.30 * high_value_score(adjacent_duplicate_ratio, ai_value=0.20, human_value=0.0)
        + 0.30 * line_uniformity
    )

    specificity_score = clamp(100.0 - specificity_index)

    if section_types:
        section_monotony = clamp(
            100.0
            if len(section_types) >= 4 and len(set(section_types)) <= 2
            else 35.0
        )
        if not bridge_present and len(section_types) >= 5:
            section_monotony = clamp(section_monotony + 10.0)
    else:
        section_monotony = 50.0  # Sin marcadores: no se puede evaluar.

    structural_score = clamp(
        0.45 * line_uniformity
        + 0.35 * clamp((1.0 - min(1.0, rhyme_diversity / 0.75)) * 100.0)
        + 0.20 * section_monotony
    )

    lyrics_likelihood = clamp(
        0.22 * naturalness_score
        + 0.20 * originality_score
        + 0.15 * emotional_score
        + 0.18 * repetition_score
        + 0.15 * specificity_score
        + 0.10 * structural_score
    )

    language = _detect_language(tokens, full_text)

    reasoning_parts = []
    if cliche_rate >= 4:
        reasoning_parts.append(f"densidad alta de clichés ({cliche_rate:.1f}/100 palabras)")
    if ai_word_rate >= 2:
        reasoning_parts.append(f"vocabulario típico de IA ({', '.join(ai_word_hits[:5])})")
    if line_uniformity >= 60:
        reasoning_parts.append("longitud de líneas muy uniforme")
    if repeated_ngram_ratio >= 0.25:
        reasoning_parts.append("repetición mecánica de n-gramas")
    if specificity_index < 25:
        reasoning_parts.append("baja especificidad narrativa (pocos detalles concretos)")
    if emotional_score >= 65:
        reasoning_parts.append("emoción plana o incoherente")
    if not reasoning_parts:
        reasoning_parts.append("sin señales lingüísticas fuertes de IA")

    base.update(
        {
            "available": True,
            "word_count": word_count,
            "line_count": line_count,
            "naturalness_ai_score": round(clamp(naturalness_score), 2),
            "thematic_originality_ai_score": round(clamp(originality_score), 2),
            "emotional_coherence_ai_score": round(clamp(emotional_score), 2),
            "repetition_patterns_ai_score": round(clamp(repetition_score), 2),
            "narrative_specificity_ai_score": round(clamp(specificity_score), 2),
            "structural_variation_ai_score": round(clamp(structural_score), 2),
            "lyrics_ai_likelihood": round(lyrics_likelihood, 2),
            "source": source,
            "language": language,
            "reasoning": "Señales: " + "; ".join(reasoning_parts) + ".",
            "metrics": {
                "type_token_ratio": round(type_token_ratio, 4),
                "unique_content_ratio": round(unique_content_ratio, 4),
                "unique_line_ratio": round(unique_line_ratio, 4),
                "repeated_line_ratio": round(repeated_line_ratio, 4),
                "repeated_ngram_ratio": round(repeated_ngram_ratio, 4),
                "adjacent_duplicate_ratio": round(adjacent_duplicate_ratio, 4),
                "line_length_cv": round(line_cv, 4),
                "punctuation_ratio": round(punctuation_ratio, 4),
                "capitalization_ratio": round(capitalization_ratio, 4),
                "cliche_rate_per_100_words": round(cliche_rate, 3),
                "ai_word_rate_per_100_words": round(ai_word_rate, 3),
                "theme_rate": round(theme_rate, 3),
                "top_content_share": round(top_share, 4),
                "emotional_word_rate": round(emotional_word_rate, 3),
                "valence_std": round(valence_std, 4),
                "sign_change_rate": round(sign_change_rate, 4),
                "specificity_index": round(specificity_index, 3),
                "specificity_components": {key: round(value, 3) for key, value in specificity_components.items()},
                "rhyme_diversity": round(rhyme_diversity, 4),
                "section_markers": len(markers),
                "section_types": sorted(set(section_types)),
                "bridge_present": bridge_present,
                "stanza_breaks": stanza_breaks,
            },
            "detected_cliches": sorted(set(cliche_phrase_hits + cliche_word_hits))[:20],
            "detected_ai_words": sorted(set(ai_word_hits))[:20],
        }
    )
    return sanitize_json(base)
