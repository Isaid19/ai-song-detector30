"""Lógica difusa (Mamdani) para combinar evidencia acústica, forense y lingüística.

El universo de salida va de 0 (humano) a 100 (IA). Las entradas se modelan con
conjuntos difusos ``low``, ``medium`` y ``high``; las reglas usan AND (mínimo),
agregación por máximo y defuzzificación por centroide. Además se mezcla el
resultado difuso con un promedio ponderado de evidencia para estabilizar la
salida cuando faltan fuentes.

Fuentes de evidencia: ``acoustic``, ``lyrics``, ``forensic`` y ``fakeprint``.
Cada una es opcional: si no está disponible, sus reglas no se activan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..utils import clamp, safe_float, sanitize_json


def trimf(x: float, a: float, b: float, c: float) -> float:
    """Función de pertenencia triangular."""

    if b <= a or c <= b:
        return 0.0
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return clamp((x - a) / (b - a), 0.0, 1.0)
    return clamp((c - x) / (c - b), 0.0, 1.0)


def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Función de pertenencia trapezoidal."""

    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return clamp((x - a) / (b - a), 0.0, 1.0) if b > a else 0.0
    return clamp((d - x) / (d - c), 0.0, 1.0) if d > c else 0.0


def _input_memberships(value: float) -> Dict[str, float]:
    value = clamp(value)
    return {
        "low": trapmf(value, 0.0, 0.0, 25.0, 40.0),
        "medium": trimf(value, 30.0, 50.0, 70.0),
        "high": trapmf(value, 60.0, 75.0, 100.0, 100.0),
    }


OUTPUT_MEMBERSHIPS = {
    "human": lambda x: trapmf(x, 0.0, 0.0, 10.0, 22.0),
    "likely_human": lambda x: trimf(x, 12.0, 28.0, 44.0),
    "uncertain": lambda x: trimf(x, 35.0, 50.0, 65.0),
    "likely_ai": lambda x: trimf(x, 56.0, 72.0, 88.0),
    "ai": lambda x: trapmf(x, 78.0, 90.0, 100.0, 100.0),
}


@dataclass(frozen=True)
class Rule:
    rule_id: str
    antecedents: Tuple[Tuple[str, str], ...]
    consequent: str
    weight: float
    description: str


RULES: Tuple[Rule, ...] = (
    Rule("R1", (("acoustic", "high"), ("lyrics", "high")), "ai", 1.00, "Acústica y letra muy compatibles con IA"),
    Rule("R2", (("acoustic", "high"), ("forensic", "high")), "ai", 0.95, "Acústica y espectrograma con señales fuertes de IA"),
    Rule("R3", (("lyrics", "high"), ("forensic", "high")), "likely_ai", 0.85, "Letra y espectrograma sospechosos"),
    Rule("R4", (("acoustic", "high"),), "likely_ai", 0.70, "Acústica con baja variabilidad/artefactos"),
    Rule("R5", (("forensic", "high"),), "likely_ai", 0.60, "Artefactos espectrales compatibles con IA"),
    Rule("R6", (("lyrics", "high"),), "likely_ai", 0.55, "Letra con señales heurísticas de IA"),
    Rule("R7", (("acoustic", "medium"), ("lyrics", "medium")), "uncertain", 0.65, "Evidencia mixta acústica/lingüística"),
    Rule("R8", (("acoustic", "low"), ("lyrics", "low")), "human", 1.00, "Acústica y letra compatibles con humano"),
    Rule("R9", (("acoustic", "low"), ("forensic", "low")), "human", 0.90, "Audio y espectrograma convencionales"),
    Rule("R10", (("acoustic", "low"),), "likely_human", 0.45, "Acústica con variabilidad humana"),
    Rule("R11", (("lyrics", "low"),), "likely_human", 0.45, "Letra con patrones humanos"),
    Rule("R12", (("forensic", "low"),), "likely_human", 0.35, "Sin artefactos espectrales relevantes"),
    Rule("R13", (("acoustic", "medium"),), "uncertain", 0.45, "Acústica en zona gris"),
    Rule("R14", (("forensic", "medium"),), "uncertain", 0.35, "Espectrograma en zona gris"),
    Rule("R15", (("acoustic", "high"), ("lyrics", "low")), "uncertain", 0.55, "Producción sintética con letra humana"),
    Rule("R16", (("acoustic", "low"), ("lyrics", "high")), "likely_ai", 0.65, "Letra sospechosa sobre audio convencional"),
    Rule("R17", (("acoustic", "high"), ("forensic", "medium")), "likely_ai", 0.50, "Acústica sintética y espectro dudoso"),
    Rule("R18", (("acoustic", "medium"), ("forensic", "high")), "likely_ai", 0.45, "Espectro sospechoso con acústica intermedia"),
    Rule("R19", (("fakeprint", "high"),), "likely_ai", 0.80, "Artefactos de vocoder en el fakeprint"),
    Rule("R20", (("fakeprint", "high"), ("acoustic", "high")), "ai", 0.95, "Fakeprint y acústica compatibles con IA"),
    Rule("R21", (("fakeprint", "high"), ("forensic", "high")), "ai", 0.88, "Fakeprint y espectrograma con artefactos"),
    Rule("R22", (("fakeprint", "low"), ("acoustic", "low")), "human", 0.70, "Sin artefactos de vocoder ni señales acústicas"),
    Rule("R23", (("fakeprint", "medium"),), "uncertain", 0.40, "Fakeprint en zona gris"),
    Rule("R24", (("fakeprint", "high"), ("acoustic", "medium")), "likely_ai", 0.60, "Fakeprint fuerte con acústica en zona gris"),
)


def _weighted_input_score(
    acoustic: Optional[float],
    lyrics: Optional[float],
    forensic: Optional[float],
    fakeprint: Optional[float],
    *,
    lyrics_available: bool,
    acoustic_available: bool,
    forensic_available: bool,
    fakeprint_available: bool,
) -> float:
    parts: List[Tuple[float, float]] = []
    if acoustic_available and acoustic is not None:
        parts.append((acoustic, 0.35))
    if lyrics_available and lyrics is not None:
        parts.append((lyrics, 0.20))
    if forensic_available and forensic is not None:
        parts.append((forensic, 0.15))
    if fakeprint_available and fakeprint is not None:
        parts.append((fakeprint, 0.30))
    if not parts:
        return 50.0
    total_weight = sum(weight for _, weight in parts)
    return sum(value * weight for value, weight in parts) / total_weight


def fuzzy_infer(
    *,
    acoustic_ai_likelihood: Optional[float],
    lyrics_ai_likelihood: Optional[float],
    forensic_ai_likelihood: Optional[float],
    fakeprint_ai_likelihood: Optional[float] = None,
    lyrics_available: bool = True,
    acoustic_available: bool = True,
    forensic_available: bool = True,
    fakeprint_available: bool = False,
) -> Dict[str, Any]:
    """Ejecuta la inferencia difusa y devuelve el bloque JSON."""

    acoustic = clamp(acoustic_ai_likelihood if acoustic_ai_likelihood is not None else 50.0)
    lyrics = clamp(lyrics_ai_likelihood if lyrics_ai_likelihood is not None else 50.0)
    forensic = clamp(forensic_ai_likelihood if forensic_ai_likelihood is not None else 50.0)
    fakeprint = clamp(fakeprint_ai_likelihood if fakeprint_ai_likelihood is not None else 50.0)

    values = {
        "acoustic": acoustic,
        "lyrics": lyrics,
        "forensic": forensic,
        "fakeprint": fakeprint,
    }
    memberships = {key: _input_memberships(value) for key, value in values.items()}
    available = {
        "acoustic": bool(acoustic_available),
        "lyrics": bool(lyrics_available and lyrics_ai_likelihood is not None),
        "forensic": bool(forensic_available and forensic_ai_likelihood is not None),
        "fakeprint": bool(fakeprint_available and fakeprint_ai_likelihood is not None),
    }

    universe = np.arange(0.0, 101.0, 1.0)
    aggregated = np.zeros_like(universe)
    fired: List[Dict[str, Any]] = []

    for rule in RULES:
        if any(not available[var] for var, _ in rule.antecedents):
            continue
        activation = min(memberships[var][term] for var, term in rule.antecedents) * rule.weight
        if activation <= 1e-6:
            continue
        output_mf = np.asarray([OUTPUT_MEMBERSHIPS[rule.consequent](x) for x in universe])
        clipped = np.minimum(activation, output_mf)
        aggregated = np.maximum(aggregated, clipped)
        fired.append(
            {
                "rule": rule.rule_id,
                "description": rule.description,
                "activation": round(float(activation), 4),
                "consequent": rule.consequent,
            }
        )

    area = float(np.sum(aggregated))
    centroid = float(np.sum(universe * aggregated) / area) if area > 0 else None
    weighted_input = _weighted_input_score(
        acoustic,
        lyrics,
        forensic,
        fakeprint,
        lyrics_available=available["lyrics"],
        acoustic_available=available["acoustic"],
        forensic_available=available["forensic"],
        fakeprint_available=available["fakeprint"],
    )

    if centroid is None:
        content_score = weighted_input
    else:
        content_score = 0.70 * centroid + 0.30 * weighted_input
    content_score = clamp(content_score)

    # Confianza: más fuentes disponibles y más acuerdo => mayor confianza.
    used_values = [
        value
        for key, value in values.items()
        if available[key]
    ]
    if len(used_values) >= 2:
        spread = max(used_values) - min(used_values)
        agreement = clamp(100.0 - spread)
        availability = len(used_values) / 4.0 * 100.0
        confidence = round(0.6 * agreement + 0.4 * availability, 2)
    else:
        confidence = 35.0

    return sanitize_json(
        {
            "method": "Mamdani (trimf/trapmf, mínimo-máximo, centroide) + fusión ponderada de evidencia",
            "content_ai_score": round(content_score, 2),
            "defuzzified_score": None if centroid is None else round(centroid, 2),
            "weighted_input_score": round(weighted_input, 2),
            "confidence": confidence,
            "inputs_used": {
                "acoustic_ai_likelihood": round(acoustic, 2) if acoustic_available else None,
                "lyrics_ai_likelihood": round(lyrics, 2) if available["lyrics"] else None,
                "forensic_ai_likelihood": round(forensic, 2) if available["forensic"] else None,
                "fakeprint_ai_likelihood": round(fakeprint, 2) if available["fakeprint"] else None,
                "lyrics_available": available["lyrics"],
                "acoustic_available": available["acoustic"],
                "forensic_available": available["forensic"],
                "fakeprint_available": available["fakeprint"],
            },
            "memberships": {
                key: {term: round(value, 4) for term, value in terms.items()}
                for key, terms in memberships.items()
            },
            "rules_fired": sorted(fired, key=lambda item: item["activation"], reverse=True),
        }
    )
