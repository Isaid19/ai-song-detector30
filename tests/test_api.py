import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_root_and_health():
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["health"] == "/health"

    health = client.get("/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] in {"ok", "degraded"}
    assert "dependencies" in payload


def test_upload_endpoint(tmp_path):
    audio = tmp_path / "api_song.wav"
    sr = 22050
    t = np.arange(sr * 5) / sr
    y = (0.1 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    sf.write(str(audio), y, sr)

    with audio.open("rb") as handle:
        response = client.post(
            "/analyze",
            files={"file": ("api_song.wav", handle, "audio/wav")},
            data={
                "skip_shazam": "true",
                "use_exiftool": "false",
                "remote_lyrics": "false",
                "lyrics": "A simple test line\nAnother simple test line",
            },
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["audio_file"] == "api_song.wav"
    assert 0 <= payload["ai_score"] <= 100
    assert "metadata_analysis" in payload
    assert "acoustic_and_lyrics_analysis" in payload
