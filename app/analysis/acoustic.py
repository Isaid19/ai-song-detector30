"""Features acústicas con librosa + pyAudioAnalysis y análisis espectral.

La premisa heurística es que el audio generado por IA suele ser más
"promediado" que una interpretación humana: menor variabilidad de timbre,
energía más constante, menos transiciones y menos irregularidades orgánicas.
No es una regla absoluta (la música electrónica humana también puede ser muy
uniforme), por eso el resultado se combina con metadatos, Shazam y letras.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import librosa
except Exception:  # pragma: no cover
    librosa = None  # type: ignore[assignment]

from ..config import Settings
from ..utils import (
    clamp,
    low_value_score,
    low_variation_score,
    make_bar,
    outside_range_score,
    sanitize_json,
    stats,
)
from .fakeprint import analyze_fakeprint
from .spectral_forensics import analyze_spectrogram_forensics

EPS = 1e-10

FEATURE_WEIGHTS = {
    "zcr": 0.08,
    "spectral_centroid": 0.10,
    "spectral_bandwidth": 0.08,
    "spectral_contrast": 0.11,
    "spectral_rolloff": 0.09,
    "spectral_flux": 0.11,
    "mfcc": 0.20,
    "rmse": 0.09,
    "spectral_flatness": 0.07,
    "pitch": 0.07,
}


def _empty_feature_stats(units: str = "") -> Dict[str, Any]:
    payload = stats([], units=units)
    payload["ai_flatness_score"] = None
    return payload


def _feature_score(
    feature_stats: Dict[str, Any],
    *,
    typical_low: float,
    typical_high: float,
    cv_human: float,
    cv_ai: float,
    cv_weight: float = 0.65,
) -> float:
    mean = float(feature_stats.get("mean") or 0.0)
    cv = float(feature_stats.get("coefficient_of_variation") or 0.0)
    variability = low_variation_score(cv, cv_human=cv_human, cv_ai=cv_ai)
    anomaly = outside_range_score(
        mean,
        typical_low,
        typical_high,
        span=max((typical_high - typical_low) * 0.75, EPS),
    )
    return clamp(cv_weight * variability + (1.0 - cv_weight) * anomaly)


def _with_score(feature_stats: Dict[str, Any], score: float) -> Dict[str, Any]:
    payload = dict(feature_stats)
    payload["ai_flatness_score"] = round(clamp(score), 2)
    return payload


def _summary(mean: Optional[float], score: Optional[float]) -> Dict[str, Any]:
    if mean is None or score is None:
        return {"mean": None, "ai_flatness_score": None, "bar": "N/A"}
    return {
        "mean": round(float(mean), 4),
        "ai_flatness_score": round(clamp(score), 2),
        "bar": make_bar(float(score)),
    }


def _safe_import_pyaudioanalysis():
    try:
        from pyAudioAnalysis import ShortTermFeatures  # type: ignore

        return ShortTermFeatures, None
    except Exception as exc:  # pragma: no cover
        return None, str(exc)


def _pyaudioanalysis_features(
    y: np.ndarray,
    sr: int,
    *,
    enabled: bool,
    max_seconds: float,
) -> Dict[str, Any]:
    if not enabled:
        return {
            "available": False,
            "skipped": True,
            "reason": "pyAudioAnalysis deshabilitado por configuración.",
        }

    short_term, error = _safe_import_pyaudioanalysis()
    if short_term is None:
        return {
            "available": False,
            "skipped": False,
            "reason": f"pyAudioAnalysis no disponible: {error}",
        }

    try:
        limit = min(len(y), int(sr * max_seconds))
        signal = np.asarray(y[:limit], dtype=np.float64) * 32767.0
        window = max(16, int(0.05 * sr))
        step = max(8, int(0.025 * sr))
        features, names = short_term.feature_extraction(signal, sr, window, step, deltas=False)
        features = np.asarray(features, dtype=np.float64)
        name_to_index = {name: index for index, name in enumerate(names)}
        means = {
            name: float(np.mean(features[index]))
            for name, index in name_to_index.items()
            if features[index].size
        }

        spectral_entropy = means.get("spectral_entropy", 0.0)
        energy_entropy = means.get("energy_entropy", 0.0)
        spectral_flux = means.get("spectral_flux", 0.0)
        zcr = means.get("zcr", 0.0)
        centroid = means.get("spectral_centroid", 0.0)
        spread = means.get("spectral_spread", 0.0)
        rolloff = means.get("spectral_rolloff", 0.0)

        entropy_score = low_value_score(spectral_entropy, ai_value=0.25, human_value=0.60)
        energy_entropy_score = low_value_score(energy_entropy, ai_value=1.80, human_value=3.00)
        flux_score = low_value_score(spectral_flux, ai_value=0.004, human_value=0.035)
        pal_score = clamp(0.40 * entropy_score + 0.30 * energy_entropy_score + 0.30 * flux_score)

        try:
            from importlib.metadata import version as package_version

            pal_version = package_version("pyAudioAnalysis")
        except Exception:
            pal_version = getattr(__import__("pyAudioAnalysis"), "__version__", "unknown")

        return {
            "available": True,
            "version": pal_version,
            "frames": int(features.shape[1]),
            "feature_count": int(features.shape[0]),
            "features_used": [
                "zcr",
                "energy",
                "energy_entropy",
                "spectral_centroid",
                "spectral_spread",
                "spectral_entropy",
                "spectral_flux",
                "spectral_rolloff",
                "mfcc_1..13",
            ],
            "means": {key: round(value, 6) for key, value in means.items()},
            "summary_means": {
                "zcr": round(zcr, 6),
                "spectral_centroid_normalized": round(centroid, 6),
                "spectral_spread_normalized": round(spread, 6),
                "spectral_rolloff_normalized": round(rolloff, 6),
                "spectral_entropy": round(spectral_entropy, 6),
                "energy_entropy": round(energy_entropy, 6),
                "spectral_flux": round(spectral_flux, 6),
            },
            "pyAudioAnalysis_ai_likelihood": round(pal_score, 2),
            "components": {
                "spectral_entropy_score": round(entropy_score, 2),
                "energy_entropy_score": round(energy_entropy_score, 2),
                "spectral_flux_score": round(flux_score, 2),
            },
        }
    except Exception as exc:
        return {
            "available": False,
            "skipped": False,
            "reason": f"pyAudioAnalysis falló durante la extracción: {exc}",
        }


def _calculate_librosa_features(
    y: np.ndarray,
    sr: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, float], Dict[str, float]]:
    """Devuelve bloques de features, top-level, scores y pesos."""

    n_fft = 2048
    hop = 512
    y_norm = y / (float(np.max(np.abs(y))) + EPS) if y.size else y

    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop, roll_percent=0.85
    )[0]
    contrast_matrix = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=n_fft, hop_length=hop)
    contrast = np.mean(contrast_matrix, axis=0)
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop)[0]
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    mfcc = librosa.feature.mfcc(y=y_norm, sr=sr, n_mfcc=13, n_fft=n_fft, hop_length=hop)

    # Frecuencia fundamental: complementa al MFCC para timbre/afinación.
    pitch_y = y[: min(len(y), int(sr * 60))]
    try:
        pitch = librosa.yin(
            pitch_y,
            fmin=65.0,
            fmax=min(1000.0, sr / 2.0 - 1.0),
            sr=sr,
            frame_length=n_fft,
            hop_length=hop,
        )
        pitch = np.asarray(pitch, dtype=np.float64)
        pitch = pitch[np.isfinite(pitch)]
        pitch = pitch[(pitch >= 50.0) & (pitch <= 1200.0)]
    except Exception:
        pitch = np.asarray([], dtype=np.float64)

    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    stft_norm = stft / (np.sum(stft, axis=0, keepdims=True) + EPS)
    flux = np.sqrt(np.sum(np.diff(stft_norm, axis=1) ** 2, axis=0))

    zcr_stats = stats(zcr, units="ratio")
    centroid_stats = stats(centroid, units="Hz")
    bandwidth_stats = stats(bandwidth, units="Hz")
    contrast_stats = stats(contrast, units="dB")
    rolloff_stats = stats(rolloff, units="Hz")
    flux_stats = stats(flux, units="normalized")
    flatness_stats = stats(flatness, units="ratio")
    rmse_stats = stats(rms, units="amplitude")
    pitch_stats = stats(pitch, units="Hz")

    mfcc_mean_of_means = float(np.mean(np.mean(mfcc, axis=1))) if mfcc.size else 0.0
    mfcc_mean_of_stds = float(np.mean(np.std(mfcc, axis=1))) if mfcc.size else 0.0
    mfcc_overall_std = float(np.std(mfcc)) if mfcc.size else 0.0

    zcr_score = _feature_score(
        zcr_stats, typical_low=0.02, typical_high=0.18, cv_human=0.80, cv_ai=0.20, cv_weight=0.70
    )
    centroid_score = _feature_score(
        centroid_stats, typical_low=1200.0, typical_high=4500.0, cv_human=0.75, cv_ai=0.18
    )
    bandwidth_score = _feature_score(
        bandwidth_stats, typical_low=1500.0, typical_high=4000.0, cv_human=0.75, cv_ai=0.20
    )
    contrast_score = _feature_score(
        contrast_stats, typical_low=10.0, typical_high=35.0, cv_human=0.70, cv_ai=0.18
    )
    rolloff_score = _feature_score(
        rolloff_stats, typical_low=2500.0, typical_high=9000.0, cv_human=0.75, cv_ai=0.20
    )
    flux_score = clamp(
        0.60 * low_value_score(float(flux_stats["mean"]), ai_value=0.020, human_value=0.100)
        + 0.40 * low_variation_score(float(flux_stats["coefficient_of_variation"]), cv_human=0.90, cv_ai=0.25)
    )
    mfcc_variability = low_value_score(mfcc_mean_of_stds, ai_value=6.0, human_value=18.0)
    mfcc_overall = low_value_score(mfcc_overall_std, ai_value=5.0, human_value=18.0)
    mfcc_score = clamp(0.60 * mfcc_variability + 0.40 * mfcc_overall)
    rmse_score = _feature_score(
        rmse_stats, typical_low=0.020, typical_high=0.250, cv_human=0.80, cv_ai=0.20
    )
    flatness_score = clamp(
        0.60 * outside_range_score(float(flatness_stats["mean"]), 0.015, 0.150, span=0.10)
        + 0.40
        * low_variation_score(
            float(flatness_stats["coefficient_of_variation"]), cv_human=0.90, cv_ai=0.25
        )
    )
    if pitch_stats.get("samples", 0) >= 5:
        pitch_score = low_variation_score(
            float(pitch_stats["coefficient_of_variation"]), cv_human=0.70, cv_ai=0.15
        )
    else:
        pitch_score = 50.0

    scores = {
        "zcr": zcr_score,
        "spectral_centroid": centroid_score,
        "spectral_bandwidth": bandwidth_score,
        "spectral_contrast": contrast_score,
        "spectral_rolloff": rolloff_score,
        "spectral_flux": flux_score,
        "mfcc": mfcc_score,
        "rmse": rmse_score,
        "spectral_flatness": flatness_score,
        "pitch": pitch_score,
    }

    payload: Dict[str, Any] = {
        "zcr": _with_score(zcr_stats, zcr_score),
        "spectral_centroid": _with_score(centroid_stats, centroid_score),
        "spectral_bandwidth": _with_score(bandwidth_stats, bandwidth_score),
        "spectral_contrast": {
            **_with_score(contrast_stats, contrast_score),
            "band_means_db": [
                round(float(value), 3) for value in np.mean(contrast_matrix, axis=1)
            ],
        },
        "spectral_rolloff": _with_score(rolloff_stats, rolloff_score),
        "spectral_flux": _with_score(flux_stats, flux_score),
        "mfcc": {
            "mean_of_means": round(mfcc_mean_of_means, 6),
            "mean_of_stds": round(mfcc_mean_of_stds, 6),
            "overall_std": round(mfcc_overall_std, 6),
            "ai_variability_score": round(clamp(mfcc_score), 2),
            "ai_flatness_score": round(clamp(mfcc_score), 2),
            "per_coefficient_means": [
                round(float(value), 5) for value in np.mean(mfcc, axis=1)
            ],
            "per_coefficient_stds": [
                round(float(value), 5) for value in np.std(mfcc, axis=1)
            ],
        },
        "rmse": _with_score(rmse_stats, rmse_score),
        "spectral_flatness": _with_score(flatness_stats, flatness_score),
        "pitch": _with_score(pitch_stats, pitch_score),
    }

    top_level = {
        "Zero Crossing Rate": _summary(zcr_stats["mean"], zcr_score),
        "Spectral Centroid": _summary(centroid_stats["mean"], centroid_score),
        "Spectral Bandwidth": _summary(bandwidth_stats["mean"], bandwidth_score),
        "Spectral Contrast": _summary(contrast_stats["mean"], contrast_score),
        "Spectral Rolloff": _summary(rolloff_stats["mean"], rolloff_score),
        "Spectral Flux": _summary(flux_stats["mean"], flux_score),
        "MFCCs": _summary(mfcc_mean_of_means, mfcc_score),
        "RMSE": _summary(rmse_stats["mean"], rmse_score),
        "Spectral Flatness": _summary(flatness_stats["mean"], flatness_score),
        "Fundamental Frequency": _summary(pitch_stats["mean"], pitch_score),
    }

    return payload, top_level, scores, FEATURE_WEIGHTS


@dataclass
class AcousticResult:
    acoustic_features: Dict[str, Any]
    top_level: Dict[str, Any]
    forensic: Dict[str, Any]
    acoustic_ai_likelihood: float
    duration_analyzed_seconds: float
    sample_rate: int
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    fakeprint: Dict[str, Any] = field(default_factory=dict)


def _error_result(message: str) -> AcousticResult:
    empty_acoustic: Dict[str, Any] = {
        "available": False,
        "duration_analyzed_seconds": 0.0,
        "sample_rate": None,
        "zcr": _empty_feature_stats("ratio"),
        "spectral_centroid": _empty_feature_stats("Hz"),
        "spectral_bandwidth": _empty_feature_stats("Hz"),
        "spectral_contrast": _empty_feature_stats("dB"),
        "spectral_rolloff": _empty_feature_stats("Hz"),
        "spectral_flux": _empty_feature_stats("normalized"),
        "mfcc": {
            "mean_of_means": None,
            "mean_of_stds": None,
            "overall_std": None,
            "ai_variability_score": None,
            "ai_flatness_score": None,
        },
        "rmse": _empty_feature_stats("amplitude"),
        "spectral_flatness": _empty_feature_stats("ratio"),
        "pitch": _empty_feature_stats("Hz"),
        "acoustic_ai_likelihood": 50.0,
        "error": message,
    }
    empty_top = {
        label: _summary(None, None)
        for label in (
            "Zero Crossing Rate",
            "Spectral Centroid",
            "Spectral Bandwidth",
            "Spectral Contrast",
            "Spectral Rolloff",
            "Spectral Flux",
            "MFCCs",
            "RMSE",
            "Spectral Flatness",
            "Fundamental Frequency",
        )
    }
    return AcousticResult(
        acoustic_features=empty_acoustic,
        top_level=empty_top,
        forensic={
            "available": False,
            "score": 50.0,
            "findings": [],
            "summary": message,
        },
        acoustic_ai_likelihood=50.0,
        duration_analyzed_seconds=0.0,
        sample_rate=0,
        error=message,
        fakeprint={
            "available": False,
            "skipped": False,
            "score": None,
            "score_bar": "N/A",
            "mode": "unavailable",
            "model": {"name": "lofcz/ai-music-detector", "loaded": False},
            "diagnostics": None,
            "summary": message,
            "warnings": [message],
            "error": message,
        },
    )


def analyze_acoustic(path: str | Path, settings: Settings | None = None) -> AcousticResult:
    """Extrae features acústicas y ejecuta el análisis forense espectral."""

    settings = settings or Settings.from_env()
    warnings_list: List[str] = []

    if librosa is None:
        return _error_result("librosa no está instalado; no se puede analizar el audio.")

    try:
        y, sr = librosa.load(
            str(path),
            sr=settings.analysis_sample_rate,
            mono=True,
            duration=settings.max_analysis_seconds,
        )
    except Exception as exc:
        return _error_result(f"No se pudo cargar el audio con librosa: {exc}")

    if y is None or y.size < max(1024, int(sr * 0.25)):
        return _error_result("El audio es demasiado corto para un análisis fiable.")

    y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    duration = float(y.size) / sr
    original_sr: Optional[int] = None
    try:
        original_sr = int(librosa.get_samplerate(str(path)))
    except Exception:
        warnings_list.append("No se pudo determinar el sample rate original.")

    if float(np.mean(np.abs(y))) < 1e-6:
        return _error_result("El audio parece silencio o tiene un nivel extremadamente bajo.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            features, top_level, scores, weights = _calculate_librosa_features(y, sr)
        except Exception as exc:
            return _error_result(f"Falló la extracción de features de librosa: {exc}")

    pal = _pyaudioanalysis_features(
        y,
        sr,
        enabled=settings.pyaudioanalysis_enabled,
        max_seconds=settings.pyaudioanalysis_max_seconds,
    )

    librosa_likelihood = float(
        sum(scores[key] * weights[key] for key in weights) / (sum(weights.values()) + EPS)
    )
    if pal.get("available"):
        acoustic_likelihood = clamp(
            0.90 * librosa_likelihood + 0.10 * float(pal.get("pyAudioAnalysis_ai_likelihood", 50.0))
        )
        # Cross-check descriptivo entre ambas librerías.
        pal_means = pal.get("summary_means", {})
        cross_check = {
            "zcr_librosa": round(float(features["zcr"]["mean"]), 6),
            "zcr_pyaudioanalysis": round(float(pal_means.get("zcr", 0.0)), 6),
            "zcr_abs_delta": round(
                abs(float(features["zcr"]["mean"]) - float(pal_means.get("zcr", 0.0))), 6
            ),
            "centroid_librosa_hz": round(float(features["spectral_centroid"]["mean"]), 3),
            "centroid_pyaudioanalysis_normalized": round(
                float(pal_means.get("spectral_centroid_normalized", 0.0)), 6
            ),
            "centroid_librosa_normalized": round(
                float(features["spectral_centroid"]["mean"]) / max(1.0, sr / 2.0), 6
            ),
            "spectral_flux_librosa": round(float(features["spectral_flux"]["mean"]), 6),
            "spectral_flux_pyaudioanalysis": round(
                float(pal_means.get("spectral_flux", 0.0)), 6
            ),
        }
        pal["cross_check"] = cross_check
    else:
        acoustic_likelihood = librosa_likelihood

    features["available"] = True
    features["duration_analyzed_seconds"] = round(duration, 3)
    features["sample_rate"] = int(sr)
    features["original_sample_rate"] = original_sr
    features["feature_scores"] = {key: round(clamp(value), 2) for key, value in scores.items()}
    features["feature_weights"] = weights
    features["librosa_ai_likelihood"] = round(librosa_likelihood, 2)
    features["acoustic_ai_likelihood"] = round(acoustic_likelihood, 2)
    features["pyAudioAnalysis"] = pal
    features["warnings"] = warnings_list

    forensic = analyze_spectrogram_forensics(
        path,
        sample_rate=settings.forensic_sample_rate,
        max_seconds=settings.max_forensic_seconds,
    )
    fakeprint = analyze_fakeprint(path, settings)

    return AcousticResult(
        acoustic_features=sanitize_json(features),
        top_level=sanitize_json(top_level),
        forensic=forensic,
        acoustic_ai_likelihood=acoustic_likelihood,
        duration_analyzed_seconds=duration,
        sample_rate=int(sr),
        warnings=warnings_list,
        fakeprint=fakeprint,
    )
