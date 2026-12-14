import asyncio

import numpy as np
import soundfile as sf

from app.analysis.pipeline import AnalysisOptions, analyze_file
from app.config import Settings


def _make_audio(path):
    sr = 22050
    duration = 6.0
    t = np.arange(int(sr * duration)) / sr
    rng = np.random.default_rng(7)
    y = 0.12 * np.sin(2 * np.pi * 220 * t)
    y += 0.06 * np.sin(2 * np.pi * (440 + 30 * np.sin(2 * np.pi * 0.3 * t)) * t)
    y += 0.02 * rng.normal(size=t.size)
    y *= 0.5 + 0.5 * np.sin(2 * np.pi * 0.4 * t) ** 2
    sf.write(str(path), y.astype(np.float32), sr)


def _settings():
    return Settings(
        analysis_sample_rate=22050,
        forensic_sample_rate=22050,
        max_analysis_seconds=6.0,
        max_forensic_seconds=6.0,
        pyaudioanalysis_enabled=False,
        shazam_enabled=False,
        lyrics_remote_lookup=False,
        exiftool_enabled=False,
    )


def test_pipeline_returns_full_schema(tmp_path):
    audio = tmp_path / "test_song.wav"
    _make_audio(audio)
    result = asyncio.run(
        analyze_file(
            audio,
            lyrics="I left my keys on the kitchen table\nA blue light blinked on the old radio",
            options=AnalysisOptions(skip_shazam=True, use_exiftool=False, remote_lyrics=False),
            settings=_settings(),
        )
    )

    assert result["audio_file"] == "test_song.wav"
    assert result["scale"] == {"0": "Humano", "100": "Generado por IA"}
    assert isinstance(result["ai_score"], int)
    assert 0 <= result["ai_score"] <= 100
    assert result["ai_score_bar"].endswith("/100")
    assert result["decision_layer"] in {
        "metadata_signature",
        "hybrid_metadata_shazam",
        "shazam_recognition",
        "metadata_hint",
        "content_fuzzy_inference",
        "insufficient_evidence",
    }

    assert "shazam_analysis" in result
    assert "metadata_analysis" in result
    assert result["metadata_analysis"]["title"] == "test_song"

    content = result["acoustic_and_lyrics_analysis"]
    assert content["acoustic_features"]["available"] is True
    assert content["acoustic_features"]["duration_analyzed_seconds"] > 0
    assert content["spectrogram_forensics"]["available"] is True
    assert content["lyrics_analysis"]["available"] is True
    assert 0 <= content["fuzzy_inference"]["content_ai_score"] <= 100

    for key in (
        "Zero Crossing Rate",
        "Spectral Centroid",
        "Spectral Bandwidth",
        "Spectral Contrast",
        "Spectral Rolloff",
        "Spectral Flux",
        "MFCCs",
        "RMSE",
    ):
        assert key in result
        assert "mean" in result[key]
        assert "ai_flatness_score" in result[key]
        assert "bar" in result[key]


def test_pipeline_survives_lyrics_with_section_markers(tmp_path):
    audio = tmp_path / "song_with_sections.wav"
    _make_audio(audio)
    lyrics = "\n".join(
        [
            "[Verse 1]",
            "I walked through the empty station",
            "The clock was wrong and the doors were closed",
            "[Chorus]",
            "Hold on to the light",
            "Hold on through the night",
        ]
    )
    result = asyncio.run(
        analyze_file(
            audio,
            lyrics=lyrics,
            options=AnalysisOptions(skip_shazam=True, use_exiftool=False, remote_lyrics=False),
            settings=_settings(),
        )
    )
    lyrics_result = result["acoustic_and_lyrics_analysis"]["lyrics_analysis"]
    assert lyrics_result["available"] is True
    assert lyrics_result["metrics"]["section_markers"] == 2
    assert 0 <= result["ai_score"] <= 100
