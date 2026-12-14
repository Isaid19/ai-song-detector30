import numpy as np
import pytest
import soundfile as sf

from app.analysis.fakeprint import (
    DEFAULT_MODEL_DIR,
    N_FEATURES,
    SAMPLE_RATE,
    _load_model,
    _predict,
    analyze_fakeprint,
    compute_fakeprint,
    fakeprint_diagnostics,
)
from app.analysis.fuzzy import fuzzy_infer
from app.config import Settings

MODEL_AVAILABLE = (DEFAULT_MODEL_DIR / "ai_music_detector.onnx").exists()
requires_model = pytest.mark.skipif(
    not MODEL_AVAILABLE, reason="modelo fakeprint no descargado"
)


def _signal(seconds=15.0, sr=SAMPLE_RATE, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    y = 0.15 * np.sin(2 * np.pi * 220 * t)
    y += 0.05 * np.sin(2 * np.pi * (440 + 40 * np.sin(2 * np.pi * 0.3 * t)) * t)
    y += 0.03 * rng.normal(size=t.size)
    return y.astype(np.float32)


def _write(path, seconds=15.0):
    y = _signal(seconds)
    sf.write(str(path), y, SAMPLE_RATE)
    return path


def _settings(**overrides):
    base = dict(
        fakeprint_enabled=True,
        fakeprint_min_seconds=10.0,
        fakeprint_max_seconds=60.0,
    )
    base.update(overrides)
    return Settings(**base)


def test_fakeprint_shape_and_normalisation():
    fp = compute_fakeprint(_signal(), SAMPLE_RATE)
    assert fp.shape == (N_FEATURES,)
    assert fp.dtype == np.float32
    assert float(fp.min()) >= 0.0
    assert float(fp.max()) <= 1.0 + 1e-6
    assert float(fp.max()) == pytest.approx(1.0, abs=1e-3)


def test_fakeprint_is_deterministic():
    y = _signal()
    assert np.array_equal(compute_fakeprint(y), compute_fakeprint(y))


def test_fakeprint_rejects_wrong_sample_rate():
    with pytest.raises(ValueError):
        compute_fakeprint(_signal(sr=22050), 22050)


def test_diagnostics_flag_empty_band():
    residue = np.zeros(N_FEATURES, dtype=np.float64)
    diagnostics = fakeprint_diagnostics(residue)
    assert diagnostics["band_has_content"] is False
    assert diagnostics["max_residue_db"] == 0.0


def test_diagnostics_detect_band_content():
    residue = np.zeros(N_FEATURES, dtype=np.float64)
    residue[100:120] = 2.5
    diagnostics = fakeprint_diagnostics(residue)
    assert diagnostics["band_has_content"] is True
    assert diagnostics["max_residue_db"] == pytest.approx(2.5)


def test_short_audio_abstains(tmp_path):
    audio = _write(tmp_path / "short.wav", seconds=4.0)
    result = analyze_fakeprint(audio, _settings())
    assert result["available"] is False
    assert result["skipped"] is True
    assert result["score"] is None


def test_disabled_by_settings(tmp_path):
    audio = _write(tmp_path / "song.wav")
    result = analyze_fakeprint(audio, _settings(fakeprint_enabled=False))
    assert result["available"] is False
    assert result["skipped"] is True


def test_missing_model_returns_diagnostics_only(tmp_path):
    audio = _write(tmp_path / "song.wav")
    result = analyze_fakeprint(audio, _settings(fakeprint_model_dir=str(tmp_path / "nope")))
    assert result["available"] is False
    assert result["mode"] == "no_model"
    assert result["diagnostics"]["band_has_content"] is True
    assert result["score"] is None


@requires_model
def test_model_produces_probability(tmp_path):
    audio = _write(tmp_path / "song.wav")
    result = analyze_fakeprint(audio, _settings())
    assert result["available"] is True
    assert result["model"]["loaded"] is True
    assert result["model"]["backend"] in {"onnx", "safetensors"}
    assert 0.0 <= result["score"] <= 100.0
    assert 0.0 <= result["model"]["ai_probability"] <= 1.0
    assert result["mode"] in {"artifact_detected", "weak_evidence", "no_evidence"}
    assert result["duration_analyzed_seconds"] > 0


@requires_model
def test_onnx_and_numpy_backends_agree():
    from safetensors.numpy import load_file

    from app.analysis.fakeprint import FakeprintModel

    onnx_model = _load_model(DEFAULT_MODEL_DIR)
    payload = load_file(str(DEFAULT_MODEL_DIR / "model.safetensors"))
    numpy_model = FakeprintModel(
        backend="safetensors",
        n_features=int(payload["weights"].size),
        weights=np.asarray(payload["weights"], dtype=np.float32).reshape(-1),
        bias=float(np.asarray(payload["bias"]).reshape(-1)[0]),
    )

    fp = compute_fakeprint(_signal(), SAMPLE_RATE)
    assert _predict(onnx_model, fp, 1.0) == pytest.approx(
        _predict(numpy_model, fp, 1.0), abs=1e-4
    )


def test_fuzzy_uses_fakeprint_when_available():
    without = fuzzy_infer(
        acoustic_ai_likelihood=40,
        lyrics_ai_likelihood=40,
        forensic_ai_likelihood=40,
    )
    with_evidence = fuzzy_infer(
        acoustic_ai_likelihood=40,
        lyrics_ai_likelihood=40,
        forensic_ai_likelihood=40,
        fakeprint_ai_likelihood=95,
        fakeprint_available=True,
    )
    assert with_evidence["content_ai_score"] > without["content_ai_score"]
    assert with_evidence["inputs_used"]["fakeprint_available"] is True


def test_fuzzy_is_backward_compatible():
    result = fuzzy_infer(
        acoustic_ai_likelihood=50,
        lyrics_ai_likelihood=50,
        forensic_ai_likelihood=50,
    )
    assert result["inputs_used"]["fakeprint_available"] is False
    assert result["inputs_used"]["fakeprint_ai_likelihood"] is None
    assert 35 <= result["content_ai_score"] <= 65
