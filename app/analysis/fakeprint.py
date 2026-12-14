"""Detección de "fakeprint": artefactos espectrales de vocoders neuronales.

Fundamento
----------
Las capas de deconvolución (*transposed convolution*) de los decodificadores
neuronales periodizan el espectro y dejan **picos regularmente espaciados**.
El fenómeno es arquitectónico: no depende de los datos ni de los pesos, por lo
que funciona como firma de una familia de vocoders.

Diseño (importante)
-------------------
Este módulo **no** intenta ser un detector universal. Se comprobó
empíricamente que ninguna métrica sin pesos (prominencia, densidad,
periodicidad del residuo) separa de forma fiable un artefacto de vocoder de la
estructura armónica de música tonal real; usarla como evidencia produciría
falsos positivos. Por tanto:

1. **Evidencia**: sólo el modelo ``lofcz/ai-music-detector`` (MIT), una
   regresión logística sobre el fakeprint de 3585 dimensiones. Se usa como
   **test de una cola**: ``p`` alto ⇒ artefactos de vocoder; ``p`` bajo ⇒ *no
   hay evidencia*, que no es lo mismo que "humano".
2. **Diagnóstico**: estadísticos del residuo espectral (contenido de banda,
   picos, autocorrelación) que sirven para decidir si el modelo es fiable y
   para explicar el resultado. No puntúan IA.

Referencias
-----------
Afchar et al., "A Fourier Explanation of AI-music Artifacts", ISMIR 2025,
`arxiv.org/abs/2506.19108`. El **método** está publicado bajo CC BY-NC 4.0 y
tiene patentes solicitadas; los pesos de ``lofcz`` declaran MIT, pero la
técnica subyacente no es libre para uso comercial.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:  # pragma: no cover - dependencia opcional
    import librosa
except Exception:
    librosa = None  # type: ignore[assignment]

try:  # pragma: no cover - dependencia opcional
    from scipy.ndimage import minimum_filter1d
    from scipy.signal import find_peaks
except Exception:  # pragma: no cover
    minimum_filter1d = None  # type: ignore[assignment]
    find_peaks = None  # type: ignore[assignment]

try:  # pragma: no cover - dependencia opcional
    import onnxruntime as _ort
except Exception:  # pragma: no cover
    _ort = None  # type: ignore[assignment]

try:  # pragma: no cover - dependencia opcional
    from safetensors.numpy import load_file as _load_safetensors
except Exception:  # pragma: no cover
    _load_safetensors = None  # type: ignore[assignment]

from ..config import Settings
from ..utils import clamp, make_bar, sanitize_json, truncate

# ---------------------------------------------------------------------------
# Parámetros del fakeprint (idénticos al modelo publicado)
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
N_FFT = 8192
HOP = N_FFT // 2
FREQ_MIN = 1000.0
FREQ_MAX = 8000.0
HULL_AREA = 10
MAX_DB = 5.0
MIN_DB = -45.0
N_FEATURES = 3585
BAND_CONTENT_DB = 0.5

MODEL_REPO = "lofcz/ai-music-detector"
MODEL_DOMAIN = ("suno<=5", "udio<=1.5")
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "fakeprint"

EPS = 1e-9

_MODEL_CACHE: Dict[str, Optional["FakeprintModel"]] = {}


@dataclass(frozen=True)
class FakeprintModel:
    """Contenedor inmutable del modelo cargado."""

    backend: str
    n_features: int
    session: Any = None
    input_name: str = ""
    weights: Optional[np.ndarray] = None
    bias: float = 0.0


# ---------------------------------------------------------------------------
# Extracción de la firma espectral
# ---------------------------------------------------------------------------
def compute_residue(y: np.ndarray, sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, np.ndarray]:
    """Devuelve (residuo top-hat en dB, espectro medio de banda).

    Reproduce el pipeline del modelo: STFT con ventana Hann periódica, potencia
    en dB, promedio temporal, banda 1-8 kHz y sustracción del mínimo local.
    """

    if minimum_filter1d is None:  # pragma: no cover
        raise RuntimeError("scipy es necesario para calcular el fakeprint.")
    if sr != SAMPLE_RATE:
        raise ValueError(f"El fakeprint exige {SAMPLE_RATE} Hz, recibido {sr} Hz.")

    signal = np.asarray(y, dtype=np.float32).reshape(-1)
    if signal.size < N_FFT:
        raise ValueError("Audio demasiado corto para el STFT del fakeprint.")

    # Hann periódica (0.5 - 0.5cos(2*pi*n/N)), igual que torchaudio.
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)

    if librosa is not None:
        stft = librosa.stft(
            signal,
            n_fft=N_FFT,
            hop_length=HOP,
            window=window,
            center=True,
            pad_mode="reflect",
        )
    else:  # pragma: no cover - respaldo manual
        padded = np.pad(signal, (N_FFT // 2, N_FFT // 2), mode="reflect")
        n_frames = 1 + (padded.size - N_FFT) // HOP
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(n_frames, N_FFT),
            strides=(padded.strides[0] * HOP, padded.strides[0]),
        )
        stft = np.fft.rfft(frames * window, axis=1).T

    power = np.abs(stft) ** 2
    spec_db = 10.0 * np.log10(np.clip(power, 1e-10, 1e6))
    mean_spectrum = spec_db.mean(axis=1)

    bins = np.linspace(0.0, SAMPLE_RATE / 2.0, N_FFT // 2 + 1)
    mask = (bins >= FREQ_MIN) & (bins <= FREQ_MAX)
    band = mean_spectrum[mask]

    hull = np.clip(minimum_filter1d(band, size=HULL_AREA, mode="nearest"), MIN_DB, None)
    residue = np.clip(np.clip(band - hull, 0.0, None), 0.0, MAX_DB)
    return residue.astype(np.float64), band.astype(np.float64)


def compute_fakeprint(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Calcula el vector normalizado de 3585 dimensiones que consume el modelo."""

    residue, _ = compute_residue(y, sr)
    normalised = residue / (float(residue.max()) + 1e-6)

    if normalised.size != N_FEATURES:
        # Salvaguarda ante cambios de n_fft/sr: reescalar a la dimensión del modelo.
        normalised = np.interp(
            np.linspace(0.0, 1.0, N_FEATURES),
            np.linspace(0.0, 1.0, normalised.size),
            normalised,
        )
    return normalised.astype(np.float32)


def fakeprint_diagnostics(residue: np.ndarray) -> Dict[str, Any]:
    """Estadísticos descriptivos del residuo. **No** puntúan IA.

    Se usan para (a) comprobar que la banda 1-8 kHz tiene contenido y (b)
    explicar el resultado. La periodicidad se expone porque es el fenómeno
    documentado en el paper, pero se comprobó que no separa de forma fiable
    música tonal real de un artefacto, así que no alimenta el puntaje.
    """

    arr = np.asarray(residue, dtype=np.float64).reshape(-1)
    payload: Dict[str, Any] = {
        "max_residue_db": 0.0,
        "mean_residue_db": 0.0,
        "peak_count": 0,
        "autocorrelation_peak": 0.0,
        "band_has_content": False,
    }
    if arr.size == 0:
        return payload

    max_residue = float(arr.max())
    payload["max_residue_db"] = round(max_residue, 4)
    payload["mean_residue_db"] = round(float(arr.mean()), 4)
    payload["band_has_content"] = bool(max_residue >= BAND_CONTENT_DB)

    if find_peaks is not None and max_residue >= BAND_CONTENT_DB:
        scaled = arr / max_residue
        peaks, _ = find_peaks(scaled, height=0.3, prominence=0.3, distance=3)
        payload["peak_count"] = int(peaks.size)

        centred = scaled - scaled.mean()
        if float(centred.std()) > EPS:
            spectrum = np.fft.rfft(centred, n=2 * centred.size)
            autocorr = np.fft.irfft(spectrum * np.conj(spectrum))[: centred.size]
            autocorr = autocorr / (autocorr[0] + EPS)
            if autocorr.size > 200:
                payload["autocorrelation_peak"] = round(float(np.max(autocorr[3:200])), 5)
    return payload


# ---------------------------------------------------------------------------
# Carga del modelo específico
# ---------------------------------------------------------------------------
def _resolve_model_dir(settings: Settings) -> Path:
    raw = (getattr(settings, "fakeprint_model_dir", "") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_MODEL_DIR


def _load_model(model_dir: Path) -> Optional[FakeprintModel]:
    key = str(model_dir)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    model: Optional[FakeprintModel] = None
    onnx_path = model_dir / "ai_music_detector.onnx"
    weights_path = model_dir / "model.safetensors"

    if _ort is not None and onnx_path.exists():
        try:  # pragma: no cover - depende del runtime
            session = _ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            spec = session.get_inputs()[0]
            model = FakeprintModel(
                backend="onnx",
                n_features=int(spec.shape[1]) if len(spec.shape) > 1 else N_FEATURES,
                session=session,
                input_name=spec.name,
            )
        except Exception:
            model = None

    if model is None and _load_safetensors is not None and weights_path.exists():
        try:
            payload = _load_safetensors(str(weights_path))
            weights = np.asarray(payload["weights"], dtype=np.float32).reshape(-1)
            bias = float(np.asarray(payload["bias"], dtype=np.float32).reshape(-1)[0])
            model = FakeprintModel(
                backend="safetensors",
                n_features=int(weights.size),
                weights=weights,
                bias=bias,
            )
        except Exception:
            model = None

    _MODEL_CACHE[key] = model
    return model


def _predict(model: FakeprintModel, fakeprint: np.ndarray, temperature: float) -> float:
    """Probabilidad de IA (0-1) con escalado de temperatura opcional."""

    vector = np.asarray(fakeprint, dtype=np.float32).reshape(1, -1)
    if model.backend == "onnx":
        output = model.session.run(None, {model.input_name: vector})[0]
        probability = float(np.asarray(output).reshape(-1)[0])
    else:
        logit = float(vector.reshape(-1) @ model.weights + model.bias)  # type: ignore[union-attr]
        probability = 1.0 / (1.0 + math.exp(-logit))

    temperature = max(0.05, float(temperature or 1.0))
    if abs(temperature - 1.0) > 1e-6:
        probability = clamp(probability, 1e-6, 1.0 - 1e-6)
        logit = math.log(probability / (1.0 - probability))
        probability = 1.0 / (1.0 + math.exp(-logit / temperature))
    return clamp(probability, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Resultados auxiliares
# ---------------------------------------------------------------------------
def _base_payload() -> Dict[str, Any]:
    return {
        "available": False,
        "skipped": False,
        "score": None,
        "score_bar": "N/A",
        "mode": "unavailable",
        "model": {
            "name": MODEL_REPO,
            "loaded": False,
            "backend": None,
            "domain": list(MODEL_DOMAIN),
            "ai_probability": None,
            "in_domain": None,
            "confidence": None,
            "threshold": None,
            "features": N_FEATURES,
        },
        "diagnostics": None,
        "duration_analyzed_seconds": 0.0,
        "sample_rate": None,
        "summary": "",
        "limitations": [],
        "warnings": [],
        "error": None,
    }


def _unavailable(reason: str, *, skipped: bool = False) -> Dict[str, Any]:
    payload = _base_payload()
    payload.update(
        {
            "skipped": skipped,
            "summary": reason,
            "warnings": [reason],
            "error": None if skipped else reason,
        }
    )
    return sanitize_json(payload)


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------
def analyze_fakeprint(
    path: str | Path,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Analiza un archivo y devuelve la evidencia de fakeprint."""

    settings = settings or Settings.from_env()

    if not bool(getattr(settings, "fakeprint_enabled", True)):
        return _unavailable("Fakeprint deshabilitado por configuración.", skipped=True)
    if librosa is None:
        return _unavailable("librosa no está instalado; no se puede calcular el fakeprint.")

    min_seconds = float(getattr(settings, "fakeprint_min_seconds", 10.0) or 10.0)
    max_seconds = float(getattr(settings, "fakeprint_max_seconds", 300.0) or 300.0)
    temperature = float(getattr(settings, "fakeprint_temperature", 1.0) or 1.0)
    threshold = float(getattr(settings, "fakeprint_threshold", 0.5) or 0.5)

    try:
        y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True, duration=max_seconds)
    except Exception as exc:  # pragma: no cover - depende del archivo
        return _unavailable(f"No se pudo cargar el audio para el fakeprint: {exc}")

    if y is None or y.size < int(SAMPLE_RATE * min_seconds):
        duration = 0.0 if y is None else float(y.size) / SAMPLE_RATE
        return _unavailable(
            f"Audio demasiado corto para el fakeprint ({duration:.1f}s; "
            f"mínimo {min_seconds:.0f}s).",
            skipped=True,
        )

    signal = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    duration = float(signal.size) / SAMPLE_RATE
    if float(np.mean(np.abs(signal))) < 1e-6:
        return _unavailable("El audio es silencio o tiene un nivel extremadamente bajo.")

    try:
        residue, _ = compute_residue(signal, SAMPLE_RATE)
    except Exception as exc:  # pragma: no cover - salvaguarda
        return _unavailable(f"Falló el cálculo del fakeprint: {exc}")

    diagnostics = fakeprint_diagnostics(residue)
    if not diagnostics["band_has_content"]:
        return _unavailable(
            "La banda 1-8 kHz no tiene contenido suficiente (posible corte por "
            "códec o filtrado); el fakeprint no es fiable."
        )

    model_dir = _resolve_model_dir(settings)
    model = _load_model(model_dir)
    if model is None:
        payload = _base_payload()
        payload.update(
            {
                "mode": "no_model",
                "diagnostics": diagnostics,
                "duration_analyzed_seconds": round(duration, 3),
                "sample_rate": SAMPLE_RATE,
                "summary": (
                    "Modelo fakeprint no disponible; sólo se calculó el diagnóstico "
                    "espectral (sin evidencia de IA)."
                ),
                "warnings": [
                    f"Modelo fakeprint no encontrado en '{model_dir}'. "
                    "Consulte models/fakeprint/README.md."
                ],
            }
        )
        return sanitize_json(payload)

    fakeprint = residue / (float(residue.max()) + 1e-6)
    if fakeprint.size != model.n_features:
        fakeprint = np.interp(
            np.linspace(0.0, 1.0, model.n_features),
            np.linspace(0.0, 1.0, fakeprint.size),
            fakeprint,
        ).astype(np.float32)

    try:
        probability = _predict(model, fakeprint, temperature)
    except Exception as exc:  # pragma: no cover - salvaguarda
        return _unavailable(f"Falló la inferencia del fakeprint: {exc}")

    score = 100.0 * probability
    in_domain = bool(probability >= threshold)
    confidence = abs(probability - 0.5) * 2.0

    if in_domain:
        mode = "artifact_detected"
        summary = (
            f"Fakeprint compatible con vocoder generativo: probabilidad "
            f"{probability:.1%} (dominio Suno<=5 / Udio<=1.5)."
        )
    elif probability >= 0.15:
        mode = "weak_evidence"
        summary = (
            f"Indicios débiles de artefactos de vocoder (probabilidad "
            f"{probability:.1%}); no concluyente."
        )
    else:
        mode = "no_evidence"
        summary = (
            "El modelo no detecta artefactos de vocoder compatibles con su "
            "dominio. Esto no demuestra que el audio sea humano."
        )

    warnings = []
    if duration < 30.0:
        warnings.append(
            "Menos de 30 s de audio: el espectro promedio es menos estable y la "
            "estimación es menos fiable."
        )

    return sanitize_json(
        {
            "available": True,
            "skipped": False,
            "score": round(clamp(score), 2),
            "score_bar": make_bar(score),
            "mode": mode,
            "model": {
                "name": MODEL_REPO,
                "loaded": True,
                "backend": model.backend,
                "domain": list(MODEL_DOMAIN),
                "ai_probability": round(probability, 6),
                "in_domain": in_domain,
                "confidence": round(confidence, 4),
                "threshold": round(threshold, 4),
                "features": model.n_features,
            },
            "diagnostics": diagnostics,
            "duration_analyzed_seconds": round(duration, 3),
            "sample_rate": SAMPLE_RATE,
            "summary": truncate(summary, 300),
            "limitations": [
                "Los pesos sólo están entrenados para Suno <= 5 y Udio <= 1.5.",
                "Un valor bajo no prueba que el audio sea humano: puede ser un "
                "generador fuera del dominio del modelo.",
                "MP3/AAC, remaster o separación de stems pueden alterar los picos.",
                "El método está patentado y es CC BY-NC 4.0: no apto para uso comercial.",
            ],
            "warnings": warnings,
            "error": None,
        }
    )
