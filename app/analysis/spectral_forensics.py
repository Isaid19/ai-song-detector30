"""Análisis forense del espectrograma.

Se buscan artefactos típicos de audio sintético, vocoders y post-procesado
agresivo:

* corte de altas frecuencias inusual,
* falta de transiciones,
* picos anómalos,
* cortes abruptos en bandas o ruido,
* armónicos excesivamente uniformes,
* formantes poco naturales,
* bandas repetidas,
* desfase o "smearing",
* colas demasiado limpias.

Cada comprobación devuelve un puntaje 0-100 (100 = muy compatible con IA o
manipulación). El resultado es heurístico y debe interpretarse junto con los
metadatos, Shazam y las features acústicas. Un MP3 de baja tasa también puede
cortar altas frecuencias, por eso esa señal tiene peso moderado.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import librosa
except Exception:  # pragma: no cover
    librosa = None  # type: ignore[assignment]

try:
    from scipy.fftpack import dct, idct
    from scipy.signal import butter, find_peaks, sosfiltfilt
except Exception:  # pragma: no cover
    dct = idct = None  # type: ignore[assignment]
    butter = find_peaks = sosfiltfilt = None  # type: ignore[assignment]

from ..utils import (
    clamp,
    high_value_score,
    low_value_score,
    low_variation_score,
    sanitize_json,
    u_shape_score,
)

EPS = 1e-10


def _severity(score: float) -> str:
    if score >= 65:
        return "high"
    if score >= 40:
        return "medium"
    return "low"


def _finding(
    check: str,
    label: str,
    score: float,
    details: Dict[str, Any],
    note: str = "",
) -> Dict[str, Any]:
    score = round(clamp(score), 2)
    return {
        "check": check,
        "label": label,
        "score": score,
        "detected": score >= 55.0,
        "severity": _severity(score),
        "details": sanitize_json(details),
        "note": note,
    }


def _band_indices(freqs: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.where((freqs >= low) & (freqs <= high))[0]


def _mean_power_db(power: np.ndarray) -> np.ndarray:
    mean_power = np.mean(power, axis=1)
    return 10.0 * np.log10(mean_power + EPS)


def _phase_coherence(D: np.ndarray, freqs: np.ndarray, sr: int, hop: int) -> Tuple[float, float]:
    """Coherencia de fase media y error circular medio por bin."""

    n_frames = D.shape[1]
    step = max(1, n_frames // 2500)
    phase = np.angle(D[:, ::step])
    if phase.shape[1] < 3:
        return 0.5, 0.5

    expected = (2.0 * np.pi * freqs[:, None] * hop / sr)
    phase_diff = np.diff(phase, axis=1)
    error = np.angle(np.exp(1j * (phase_diff - expected)))
    coherence_per_bin = np.abs(np.mean(np.exp(1j * error), axis=1))
    weights = np.mean(np.abs(D[:, ::step]), axis=1) + EPS
    coherence = float(np.average(coherence_per_bin, weights=weights))
    circular_error = float(np.mean(np.abs(error)))
    return clamp(coherence, 0.0, 1.0), clamp(circular_error, 0.0, np.pi) / np.pi


def _formant_analysis(
    mag: np.ndarray,
    freqs: np.ndarray,
    sr: int,
    n_frames_limit: int = 500,
) -> Dict[str, Any]:
    """Envolvente cepstral + seguimiento aproximado de formantes."""

    if dct is None or idct is None or find_peaks is None:
        return {
            "available": False,
            "reason": "scipy.fftpack/scipy.signal no disponibles.",
            "mean_formant_cv": None,
            "formant_spacing_cv": None,
            "score": 50.0,
        }

    n_frames = mag.shape[1]
    step = max(1, n_frames // n_frames_limit)
    subset = mag[:, ::step]
    log_mag = np.log(subset + 1e-8)
    try:
        cepstrum = dct(log_mag, type=2, axis=0, norm="ortho")
        cepstrum[30:, :] = 0.0
        envelope = idct(cepstrum, type=2, axis=0, norm="ortho")
    except Exception as exc:
        return {
            "available": False,
            "reason": f"No se pudo calcular la envolvente cepstral: {exc}",
            "mean_formant_cv": None,
            "formant_spacing_cv": None,
            "score": 50.0,
        }

    formants: List[List[float]] = []
    spacing_values: List[float] = []
    min_distance = max(1, int(150.0 / max(1.0, (freqs[1] - freqs[0]))))
    for frame_index in range(envelope.shape[1]):
        frame = envelope[:, frame_index]
        peaks, _ = find_peaks(frame, prominence=0.15, distance=min_distance)
        if peaks.size < 2:
            continue
        peak_freqs = freqs[peaks]
        peak_freqs = peak_freqs[(peak_freqs >= 200.0) & (peak_freqs <= min(6000.0, sr / 2.0))]
        if peak_freqs.size < 2:
            continue
        peak_freqs = np.sort(peak_freqs)[:4]
        formants.append([float(value) for value in peak_freqs])
        if peak_freqs.size >= 3:
            spacings = np.diff(peak_freqs)
            if np.mean(spacings) > 0:
                spacing_values.append(float(np.std(spacings) / (np.mean(spacings) + EPS)))

    cvs: List[float] = []
    for index in range(3):
        values = [frame[index] for frame in formants if len(frame) > index]
        if len(values) >= 5:
            arr = np.asarray(values, dtype=np.float64)
            mean = float(np.mean(arr))
            if mean > 0:
                cvs.append(float(np.std(arr) / (mean + EPS)))

    mean_formant_cv = float(np.mean(cvs)) if cvs else None
    spacing_cv = float(np.mean(spacing_values)) if spacing_values else None

    if mean_formant_cv is None or spacing_cv is None:
        score = 50.0
    else:
        # Demasiado estático (<0.08) o demasiado errático (>0.35) es sospechoso.
        trajectory_score = u_shape_score(mean_formant_cv, 0.08, 0.35, margin=0.15)
        spacing_score = low_variation_score(spacing_cv, cv_human=0.55, cv_ai=0.12)
        score = 0.60 * trajectory_score + 0.40 * spacing_score

    return {
        "available": True,
        "formant_frames": len(formants),
        "mean_formant_cv": None if mean_formant_cv is None else round(mean_formant_cv, 5),
        "formant_spacing_cv": None if spacing_cv is None else round(spacing_cv, 5),
        "score": round(clamp(score), 2),
    }


def analyze_spectrogram_forensics(
    path: str | Path,
    *,
    sample_rate: int = 44100,
    max_seconds: float = 120.0,
) -> Dict[str, Any]:
    """Calcula el bloque ``spectrogram_forensics``."""

    if librosa is None or find_peaks is None:
        return sanitize_json(
            {
                "available": False,
                "score": 50.0,
                "error": "librosa/scipy no están instalados.",
                "findings": [],
                "summary": "No se pudo ejecutar el análisis forense espectral.",
            }
        )

    try:
        y, sr = librosa.load(str(path), sr=sample_rate, mono=True, duration=max_seconds)
    except Exception as exc:
        return sanitize_json(
            {
                "available": False,
                "score": 50.0,
                "error": str(exc),
                "findings": [],
                "summary": "No se pudo cargar el audio para el análisis espectral.",
            }
        )

    if y.size < max(2048, int(sr * 0.5)):
        return sanitize_json(
            {
                "available": False,
                "score": 50.0,
                "error": "Audio demasiado corto para el análisis espectral.",
                "findings": [],
                "summary": "Audio insuficiente.",
            }
        )

    y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    duration = float(y.size) / sr

    n_fft = 2048
    hop = 512
    try:
        D = librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann", center=True)
    except Exception as exc:
        return sanitize_json(
            {
                "available": False,
                "score": 50.0,
                "error": f"STFT falló: {exc}",
                "findings": [],
                "summary": "No se pudo calcular el espectrograma.",
            }
        )

    mag = np.abs(D).astype(np.float32)
    # Limita la resolución temporal para mantener el uso de memoria acotado.
    if mag.shape[1] > 7000:
        step = int(math.ceil(mag.shape[1] / 7000))
        mag = mag[:, ::step]
        D = D[:, ::step]
    power = mag ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    nyquist = sr / 2.0
    freq_res = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0

    mean_power = np.mean(power, axis=1)
    mean_db = _mean_power_db(power)
    max_db = float(np.max(mean_db)) if mean_db.size else 0.0
    noise_floor_db = float(np.percentile(mean_db, 10)) if mean_db.size else -100.0

    findings: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Corte de altas frecuencias inusual
    # ------------------------------------------------------------------
    smooth_window = max(1, int(300.0 / freq_res))
    smooth = np.convolve(mean_db, np.ones(smooth_window) / smooth_window, mode="same")
    threshold = max(noise_floor_db + 20.0, max_db - 50.0)
    meaningful = freqs[smooth > threshold]
    highest_meaningful = float(meaningful.max()) if meaningful.size else 0.0
    cutoff_ratio = clamp(highest_meaningful / nyquist, 0.0, 1.0)

    drop_window = max(1, int(500.0 / freq_res))
    max_drop = 0.0
    drop_freq = 0.0
    if smooth.size > drop_window + 2:
        drops = smooth[:-drop_window] - smooth[drop_window:]
        # Sólo interesan caídas por encima de ~6 kHz.
        valid = np.where(freqs[:-drop_window] >= 6000.0)[0]
        if valid.size:
            idx = int(valid[np.argmax(drops[valid])])
            max_drop = float(drops[idx])
            drop_freq = float(freqs[idx])

    hf_low = min(14000.0, nyquist * 0.65)
    hf_high = nyquist * 0.95
    ref_low = nyquist * 0.35
    ref_high = nyquist * 0.55
    hf_idx = _band_indices(freqs, hf_low, hf_high)
    ref_idx = _band_indices(freqs, ref_low, ref_high)
    hf_power = float(np.mean(mean_power[hf_idx])) if hf_idx.size else 0.0
    ref_power = float(np.mean(mean_power[ref_idx])) if ref_idx.size else 0.0
    if ref_power <= 1e-12 and hf_power <= 1e-12:
        hf_ratio_db = 0.0
    elif hf_power <= 1e-12:
        hf_ratio_db = -60.0
    elif ref_power <= 1e-12:
        hf_ratio_db = 0.0
    else:
        hf_ratio_db = 10.0 * math.log10((hf_power + EPS) / (ref_power + EPS))

    cutoff_score = (
        0.45 * high_value_score(1.0 - cutoff_ratio, ai_value=0.45, human_value=0.15)
        + 0.30 * high_value_score(max_drop, ai_value=25.0, human_value=8.0)
        + 0.25 * high_value_score(-hf_ratio_db, ai_value=25.0, human_value=8.0)
    )
    findings.append(
        _finding(
            "high_frequency_cutoff",
            "Corte de altas frecuencias inusual",
            cutoff_score,
            {
                "nyquist_hz": round(nyquist, 1),
                "highest_meaningful_hz": round(highest_meaningful, 1),
                "cutoff_ratio": round(cutoff_ratio, 4),
                "max_drop_db": round(max_drop, 2),
                "drop_frequency_hz": round(drop_freq, 1),
                "hf_vs_reference_db": round(hf_ratio_db, 2),
                "hf_band_hz": [round(hf_low, 1), round(hf_high, 1)],
            },
            "Un códec con pérdida también puede producir este patrón; no es prueba aislada.",
        )
    )

    # ------------------------------------------------------------------
    # 2. Falta de transiciones
    # ------------------------------------------------------------------
    frame_energy = np.sum(mag, axis=0) + EPS
    normalized = mag / frame_energy[None, :]
    flux = np.sqrt(np.sum(np.diff(normalized, axis=1) ** 2, axis=0))
    flux_mean = float(np.mean(flux)) if flux.size else 0.0
    flux_std = float(np.std(flux)) if flux.size else 0.0
    flux_cv = flux_std / (abs(flux_mean) + EPS)
    flux_threshold = flux_mean + 0.5 * flux_std
    transition_ratio = float(np.mean(flux > flux_threshold)) if flux.size else 0.0

    try:
        onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop)
        onset_count = int(len(onset_frames))
    except Exception:
        onset_count = 0
    onset_rate_per_min = onset_count / (duration / 60.0) if duration > 0 else 0.0

    transitions_score = (
        0.50 * low_value_score(transition_ratio, ai_value=0.10, human_value=0.24)
        + 0.30 * low_value_score(onset_rate_per_min, ai_value=12.0, human_value=50.0)
        + 0.20 * low_variation_score(flux_cv, cv_human=1.0, cv_ai=0.30)
    )
    findings.append(
        _finding(
            "lack_of_transitions",
            "Falta de transiciones",
            transitions_score,
            {
                "spectral_flux_mean": round(flux_mean, 5),
                "spectral_flux_std": round(flux_std, 5),
                "spectral_flux_cv": round(flux_cv, 5),
                "transition_ratio": round(transition_ratio, 5),
                "onsets": onset_count,
                "onset_rate_per_min": round(onset_rate_per_min, 2),
            },
            "La música ambiental o drones también pueden tener pocas transiciones.",
        )
    )

    # ------------------------------------------------------------------
    # 3. Picos anómalos / resonancias persistentes
    # ------------------------------------------------------------------
    frame_db = 10.0 * np.log10(power + EPS)
    frame_max = np.max(frame_db, axis=0, keepdims=True) if frame_db.size else np.zeros((1, 1))
    relative_db = frame_db - frame_max
    persistent_bins = np.mean(relative_db > -20.0, axis=1)
    persistent_ratio = float(np.mean(persistent_bins > 0.90))
    narrow_peaks, peak_props = find_peaks(
        mean_db,
        prominence=6.0,
        distance=max(1, int(60.0 / freq_res)),
    )
    prominence_values = peak_props.get("prominences", np.asarray([]))
    mean_prominence = float(np.mean(prominence_values)) if prominence_values.size else 0.0

    try:
        flatness = float(np.mean(librosa.feature.spectral_flatness(S=mag)))
    except Exception:
        flatness = 0.0

    peaks_score = (
        0.45 * high_value_score(persistent_ratio, ai_value=0.18, human_value=0.04)
        + 0.30 * low_value_score(flatness, ai_value=0.01, human_value=0.08)
        + 0.25 * high_value_score(mean_prominence, ai_value=22.0, human_value=8.0)
    )
    findings.append(
        _finding(
            "anomalous_peaks",
            "Picos anómalos / resonancias persistentes",
            peaks_score,
            {
                "persistent_bin_ratio": round(persistent_ratio, 5),
                "peak_count": int(len(narrow_peaks)),
                "mean_peak_prominence_db": round(mean_prominence, 3),
                "spectral_flatness_mean": round(flatness, 6),
            },
            "Instrumentos sostenidos y tonos puros también generan picos persistentes.",
        )
    )

    # ------------------------------------------------------------------
    # 4. Cortes abruptos en bandas o ruido
    # ------------------------------------------------------------------
    band_edges = np.geomspace(50.0, max(100.0, nyquist * 0.95), 11)
    band_energies: List[np.ndarray] = []
    band_means: List[float] = []
    for low, high in zip(band_edges[:-1], band_edges[1:]):
        idx = _band_indices(freqs, float(low), float(high))
        if idx.size == 0:
            continue
        band = np.sum(power[idx, :], axis=0)
        band_energies.append(10.0 * np.log10(band + EPS))
        band_means.append(float(np.mean(10.0 * np.log10(band + EPS))))
    if band_energies:
        band_matrix = np.vstack(band_energies)
        band_diffs = np.diff(band_matrix, axis=1)
        jump_rate = float(np.mean(np.abs(band_diffs) > 15.0))
        abrupt_cut_rate = float(np.mean(band_diffs < -18.0))
        bands_at_floor = float(
            np.mean([np.percentile(band, 5) < noise_floor_db + 5.0 for band in band_energies])
        )
    else:
        jump_rate = abrupt_cut_rate = bands_at_floor = 0.0
        band_matrix = np.zeros((1, 1))

    band_score = (
        0.45 * high_value_score(jump_rate, ai_value=0.12, human_value=0.03)
        + 0.35 * high_value_score(abrupt_cut_rate, ai_value=0.06, human_value=0.01)
        + 0.20 * high_value_score(bands_at_floor, ai_value=0.50, human_value=0.10)
    )
    findings.append(
        _finding(
            "abrupt_band_cuts",
            "Cortes abruptos en bandas o ruido",
            band_score,
            {
                "band_count": int(band_matrix.shape[0]),
                "band_jump_rate": round(jump_rate, 5),
                "abrupt_cut_rate": round(abrupt_cut_rate, 5),
                "bands_at_noise_floor": round(bands_at_floor, 4),
                "band_mean_db": [round(value, 2) for value in band_means],
            },
            "Los transientes de percusión y los cortes de edición también elevan este indicador.",
        )
    )

    # ------------------------------------------------------------------
    # 5. Armónicos excesivamente uniformes
    # ------------------------------------------------------------------
    try:
        harmonic, percussive = librosa.decompose.hpss(mag, margin=2.0)
        harmonic_ratio = float(np.sum(harmonic) / (np.sum(mag) + EPS))
        harmonic_env = np.sum(harmonic, axis=0)
        harmonic_cv = float(np.std(harmonic_env) / (np.mean(harmonic_env) + EPS))
        mean_harmonic = np.mean(harmonic, axis=1)
        h_peaks, _ = find_peaks(
            mean_harmonic,
            prominence=max(EPS, float(np.max(mean_harmonic)) * 0.01) if mean_harmonic.size else EPS,
            distance=max(1, int(40.0 / freq_res)),
        )
        if h_peaks.size >= 3:
            heights = mean_harmonic[h_peaks]
            amplitude_cv = float(np.std(heights) / (np.mean(heights) + EPS))
            spacings = np.diff(freqs[h_peaks])
            spacing_cv = float(np.std(spacings) / (np.mean(spacings) + EPS)) if spacings.size else 0.0
        else:
            amplitude_cv = 0.0
            spacing_cv = 0.0
    except Exception:
        harmonic_ratio = 0.0
        harmonic_cv = 0.0
        amplitude_cv = 0.0
        spacing_cv = 0.0

    harmonic_score = (
        0.35 * high_value_score(harmonic_ratio, ai_value=0.93, human_value=0.72)
        + 0.35 * low_variation_score(harmonic_cv, cv_human=0.85, cv_ai=0.25)
        + 0.30 * low_variation_score(amplitude_cv, cv_human=0.70, cv_ai=0.20)
    )
    findings.append(
        _finding(
            "uniform_harmonics",
            "Armónicos excesivamente uniformes",
            harmonic_score,
            {
                "harmonic_ratio": round(harmonic_ratio, 5),
                "harmonic_envelope_cv": round(harmonic_cv, 5),
                "peak_amplitude_cv": round(amplitude_cv, 5),
                "harmonic_spacing_cv": round(spacing_cv, 5),
            },
            "Los sintetizadores y los instrumentos con vibrato mínimo pueden parecer uniformes.",
        )
    )

    # ------------------------------------------------------------------
    # 6. Formantes poco naturales
    # ------------------------------------------------------------------
    formant_data = _formant_analysis(mag, freqs, sr)
    findings.append(
        _finding(
            "unnatural_formants",
            "Formantes poco naturales",
            float(formant_data.get("score", 50.0)),
            formant_data,
            "La estimación de formantes es aproximada; afecta más a voces que a instrumentales.",
        )
    )

    # ------------------------------------------------------------------
    # 7. Bandas repetidas / bucles exactos
    # ------------------------------------------------------------------
    bands = min(32, mag.shape[0])
    band_edges = np.linspace(0, mag.shape[0], bands + 1).astype(int)
    band_vectors: List[np.ndarray] = []
    for index in range(bands):
        start, end = band_edges[index], band_edges[index + 1]
        if end <= start:
            continue
        band_vectors.append(np.mean(power[start:end, :], axis=0))
    if band_vectors:
        band_matrix = np.vstack(band_vectors)
        band_db = 10.0 * np.log10(band_matrix + EPS)
        coarse = np.round(band_db / 2.0).astype(np.int16)
        frame_hashes = [coarse[:, index].tobytes() for index in range(coarse.shape[1])]
        counts = Counter(frame_hashes)
        repeated_frames = sum(count - 1 for count in counts.values() if count > 1)
        repeated_frame_ratio = repeated_frames / max(1, len(frame_hashes))

        # Bloques de ~1 segundo (43 frames a 44.1 kHz/hop 512).
        block_size = max(1, int(round(sr / hop)))
        block_hashes: List[bytes] = []
        for start in range(0, coarse.shape[1], block_size):
            block = coarse[:, start : start + block_size]
            if block.shape[1] >= max(3, block_size // 3):
                block_hashes.append(np.round(np.mean(block, axis=1)).astype(np.int16).tobytes())
        block_counts = Counter(block_hashes)
        duplicate_blocks = sum(count - 1 for count in block_counts.values() if count > 1)
        duplicate_block_ratio = duplicate_blocks / max(1, len(block_hashes))
    else:
        repeated_frame_ratio = duplicate_block_ratio = 0.0

    repetition_score = (
        0.55 * high_value_score(duplicate_block_ratio, ai_value=0.35, human_value=0.05)
        + 0.45 * high_value_score(repeated_frame_ratio, ai_value=0.20, human_value=0.02)
    )
    findings.append(
        _finding(
            "repeated_bands",
            "Bandas repetidas / bucles exactos",
            repetition_score,
            {
                "repeated_frame_ratio": round(repeated_frame_ratio, 5),
                "duplicate_block_ratio": round(duplicate_block_ratio, 5),
                "block_size_frames": int(max(1, int(round(sr / hop)))),
            },
            "La música electrónica humana también usa bucles exactos.",
        )
    )

    # ------------------------------------------------------------------
    # 8. Desfase / smearing de fase
    # ------------------------------------------------------------------
    coherence, circular_error = _phase_coherence(D, freqs, sr, hop)
    phase_score = high_value_score(1.0 - coherence, ai_value=0.55, human_value=0.25)

    pre_echo_ratio = 0.0
    pre_echo_score = 50.0
    try:
        if butter is not None and sosfiltfilt is not None and y.size > max(200, int(sr * 0.2)):
            sos = butter(6, min(0.95, 6000.0 / (sr / 2.0)), btype="highpass", output="sos")
            hf = sosfiltfilt(sos, y)
            envelope = np.abs(hf)
            onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop)
            pre_values: List[float] = []
            window = max(1, int(0.03 * sr))
            for frame in onset_frames[:200]:
                center = int(frame * hop)
                pre = envelope[max(0, center - window) : center]
                post = envelope[center : center + window]
                if pre.size and post.size and float(np.mean(post)) > EPS:
                    pre_values.append(float(np.mean(pre)) / (float(np.mean(post)) + EPS))
            if pre_values:
                pre_echo_ratio = float(np.mean(pre_values))
                pre_echo_score = high_value_score(pre_echo_ratio, ai_value=0.85, human_value=0.20)
    except Exception:
        pre_echo_ratio = 0.0
        pre_echo_score = 50.0

    smearing_score = 0.60 * phase_score + 0.40 * pre_echo_score
    findings.append(
        _finding(
            "phase_smearing",
            "Desfase o “smearing”",
            smearing_score,
            {
                "phase_coherence": round(coherence, 5),
                "circular_error_normalized": round(circular_error, 5),
                "pre_echo_ratio": round(pre_echo_ratio, 5),
                "phase_score": round(phase_score, 2),
                "pre_echo_score": round(pre_echo_score, 2),
            },
            "La reverberación y algunos códecs también reducen la coherencia de fase.",
        )
    )

    # ------------------------------------------------------------------
    # 9. Colas demasiado limpias
    # ------------------------------------------------------------------
    try:
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
        quiet_threshold = max(1e-4, float(np.percentile(rms, 10)))
        quiet = rms[rms <= quiet_threshold]
        digital_silence_ratio = float(np.mean(rms < 1e-4))
        noise_floor_cv = float(np.std(quiet) / (np.mean(quiet) + EPS)) if quiet.size else 0.0

        # Proporción de tramos con decaimiento monotónico suave.
        smooth_decay = 0
        total_decay = 0
        for index in range(5, len(rms) - 5):
            window_values = rms[index - 5 : index + 6]
            if np.all(np.diff(window_values) <= 0) and rms[index] > 1e-4:
                smooth_decay += 1
            if rms[index] > 1e-3:
                total_decay += 1
        decay_smoothness = smooth_decay / max(1, total_decay)
    except Exception:
        digital_silence_ratio = 0.0
        noise_floor_cv = 0.0
        decay_smoothness = 0.0

    tails_score = (
        0.40 * high_value_score(digital_silence_ratio, ai_value=0.10, human_value=0.01)
        + 0.30 * low_variation_score(noise_floor_cv, cv_human=0.90, cv_ai=0.20)
        + 0.30 * high_value_score(decay_smoothness, ai_value=0.85, human_value=0.50)
    )
    findings.append(
        _finding(
            "clean_tails",
            "Colas demasiado limpias",
            tails_score,
            {
                "digital_silence_ratio": round(digital_silence_ratio, 5),
                "quiet_noise_floor_cv": round(noise_floor_cv, 5),
                "decay_smoothness": round(decay_smoothness, 5),
            },
            "La música producida en estudio también puede tener colas muy limpias.",
        )
    )

    weights = {
        "high_frequency_cutoff": 0.10,
        "lack_of_transitions": 0.12,
        "anomalous_peaks": 0.10,
        "abrupt_band_cuts": 0.10,
        "uniform_harmonics": 0.12,
        "unnatural_formants": 0.10,
        "repeated_bands": 0.10,
        "phase_smearing": 0.12,
        "clean_tails": 0.08,
    }
    weighted = sum(
        float(finding["score"]) * weights.get(str(finding["check"]), 0.0)
        for finding in findings
    )
    detected = [finding for finding in findings if finding["detected"]]
    score = clamp(weighted + min(6.0, len(detected) * 1.5))
    detected_labels = [str(finding["label"]) for finding in detected]
    summary = (
        "Señales forenses detectadas: " + "; ".join(detected_labels) + "."
        if detected_labels
        else "No se detectaron artefactos espectrales concluyentes; el espectrograma es compatible con audio convencional."
    )

    return sanitize_json(
        {
            "available": True,
            "score": round(score, 2),
            "score_bar": f"{'█' * int(round(score / 5))}{'░' * (20 - int(round(score / 5)))} {int(round(score))}/100",
            "duration_analyzed_seconds": round(duration, 3),
            "sample_rate": sr,
            "stft": {
                "n_fft": n_fft,
                "hop_length": hop,
                "frames_analyzed": int(mag.shape[1]),
                "frequency_resolution_hz": round(freq_res, 2),
            },
            "findings": findings,
            "detected_count": len(detected),
            "weights": weights,
            "summary": summary,
            "limitations": [
                "Los códecs con pérdida pueden cortar altas frecuencias.",
                "Los bucles y la música electrónica humana elevan la repetición espectral.",
                "La coherencia de fase se reduce con reverberación y efectos.",
                "El resultado es heurístico; no sustituye una pericia forense formal.",
            ],
        }
    )
