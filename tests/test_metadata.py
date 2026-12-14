import numpy as np
import soundfile as sf

from app.analysis.metadata import extract_metadata, metadata_to_dict


def _write_flac(path, comment):
    sr = 22050
    t = np.arange(sr) / sr
    y = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(str(path), y, sr, format="FLAC")
    from mutagen.flac import FLAC

    audio = FLAC(str(path))
    audio["title"] = "Tagged Song"
    audio["artist"] = "Test Artist"
    audio["album"] = "Test Album"
    audio["date"] = "2024"
    audio["genre"] = "Pop"
    audio["comment"] = comment
    audio["encoder"] = "Lavf58.76.100"
    audio.save()


def test_metadata_reads_common_tags(tmp_path):
    path = tmp_path / "tagged.flac"
    _write_flac(path, "Generated with SUNO AI")
    result = extract_metadata(path, use_exiftool=False)
    assert result.fields["title"] == "Tagged Song"
    assert result.fields["artist"] == "Test Artist"
    assert result.fields["album"] == "Test Album"
    assert result.fields["year"] == "2024"
    assert result.scan.tool == "Suno"
    assert result.scan.is_conclusive is True
    payload = metadata_to_dict(result, path.name)
    assert payload["ai_tool_detected"] == "Suno"
    assert payload["metadata_ai_score"] >= 90
    assert payload["is_conclusive"] is True
