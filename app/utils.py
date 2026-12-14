"""Utilidades numéricas y de serialización compartidas."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

EPS = 1e-9


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    """Limita un valor a un rango, tolerando NaN/Inf."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return low
    if math.isnan(number) or math.isinf(number):
        return low
    return max(low, min(high, number))


def safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Convierte a float finito o devuelve ``default``."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def round_float(value: Any, digits: int = 4, default: Optional[float] = None) -> Optional[float]:
    number = safe_float(value, default)
    return None if number is None else round(number, digits)


def coefficient_of_variation(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    return float(std / (abs(mean) + EPS))


def stats(values: Sequence[float], units: str = "") -> Dict[str, Any]:
    """Estadísticos descriptivos robustos y libres de NaN."""

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "median": 0.0,
            "p10": 0.0,
            "p90": 0.0,
            "coefficient_of_variation": 0.0,
            "units": units,
            "samples": 0,
        }
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    return {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "p10": round(float(np.percentile(arr, 10)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "coefficient_of_variation": round(float(std / (abs(mean) + EPS)), 6),
        "units": units,
        "samples": int(arr.size),
    }


def low_variation_score(
    cv: float,
    cv_human: float = 0.65,
    cv_ai: float = 0.18,
) -> float:
    """100 = variación artificialmente baja; 0 = variación humana/normal."""

    if cv_human <= cv_ai:
        return 0.0
    return clamp((cv_human - cv) / (cv_human - cv_ai) * 100.0)


def outside_range_score(value: float, low: float, high: float, span: Optional[float] = None) -> float:
    """Penaliza valores medios fuera de un rango típico."""

    if low <= value <= high:
        return 0.0
    span = span if span is not None else max((high - low) * 0.75, EPS)
    distance = (low - value) if value < low else (value - high)
    return clamp(abs(distance) / (span + EPS) * 100.0)


def low_value_score(value: float, ai_value: float, human_value: float) -> float:
    """100 cuando el valor es <= ``ai_value``; 0 cuando >= ``human_value``."""

    if human_value <= ai_value:
        return 0.0
    return clamp((human_value - value) / (human_value - ai_value) * 100.0)


def high_value_score(value: float, ai_value: float, human_value: float) -> float:
    """100 cuando el valor es >= ``ai_value``; 0 cuando <= ``human_value``."""

    if ai_value <= human_value:
        return 0.0
    return clamp((value - human_value) / (ai_value - human_value) * 100.0)


def u_shape_score(value: float, human_low: float, human_high: float, margin: float) -> float:
    """Penaliza valores demasiado bajos o demasiado altos."""

    if human_low <= value <= human_high:
        return 0.0
    if value < human_low:
        return clamp((human_low - value) / (margin + EPS) * 100.0)
    return clamp((value - human_high) / (margin + EPS) * 100.0)


def make_bar(score: float, width: int = 20) -> str:
    """Barra ASCII/Unicode de 0 a 100 para clientes móviles/web."""

    score = clamp(score)
    filled = int(round(score / 100.0 * width))
    filled = max(0, min(width, filled))
    return f"{'█' * filled}{'░' * (width - filled)} {int(round(score))}/100"


def weighted_average(values: Mapping[str, float], weights: Mapping[str, float]) -> float:
    total_weight = 0.0
    total = 0.0
    for key, value in values.items():
        weight = float(weights.get(key, 0.0))
        if weight <= 0 or value is None:
            continue
        number = safe_float(value)
        if number is None:
            continue
        total += number * weight
        total_weight += weight
    if total_weight <= 0:
        return 0.0
    return total / total_weight


def normalize_weights(weights: Mapping[str, float]) -> Dict[str, float]:
    total = sum(max(0.0, float(w)) for w in weights.values())
    if total <= 0:
        return {key: 0.0 for key in weights}
    return {key: max(0.0, float(value)) / total for key, value in weights.items()}


def classify(score: float) -> str:
    """Etiqueta cualitativa en español para el puntaje final."""

    if score < 20:
        return "Humano / probablemente humano"
    if score < 40:
        return "Mayormente humano con señales menores de IA"
    if score < 60:
        return "Ambiguo / señales mixtas"
    if score < 80:
        return "Probablemente generado por IA"
    return "Generado por IA (alta confianza)"


def classification_level(score: float) -> str:
    if score < 20:
        return "human"
    if score < 40:
        return "likely_human"
    if score < 60:
        return "uncertain"
    if score < 80:
        return "likely_ai"
    return "ai"


def sanitize_json(value: Any) -> Any:
    """Convierte recursivamente numpy/NaN/Inf en tipos JSON válidos."""

    if isinstance(value, dict):
        return {str(key): sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return [sanitize_json(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def truncate(text: str, length: int = 500) -> str:
    text = " ".join(str(text).split())
    if len(text) <= length:
        return text
    return text[: max(0, length - 1)].rstrip() + "…"


def unique_preserving_order(items: Iterable[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in items:
        key = item.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(item.strip())
    return result
