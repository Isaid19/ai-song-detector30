from app.ai_signatures import detect_ai_signatures, known_tools


def test_detects_suno_in_comment():
    scan = detect_ai_signatures(
        {"title": "Neon Dreams", "artist": "Someone", "comment": "Generated with SUNO AI"}
    )
    assert scan.tool == "Suno"
    assert scan.is_conclusive is True
    assert scan.field == "comment"
    assert scan.score >= 90


def test_detects_udio_and_elevenlabs_music():
    scan = detect_ai_signatures(
        {"encoder": "Udio", "comment": "ElevenLabs Music export"}
    )
    assert scan.tool in {"Udio", "ElevenLabs Music"}
    assert scan.is_conclusive is True
    assert len(scan.matches) >= 1


def test_adobe_audition_is_not_ai_generation():
    scan = detect_ai_signatures({"encoder": "Adobe Audition 2024"})
    assert scan.tool is None
    assert scan.is_conclusive is False


def test_generic_ai_hint():
    scan = detect_ai_signatures({"comment": "This track is AI generated music"})
    assert scan.tool is None
    assert scan.generic_hint is True
    assert scan.is_conclusive is False


def test_filename_and_sondo():
    scan = detect_ai_signatures({"filename": "track_sondo_final.wav", "raw_tags": {}})
    assert scan.tool == "Sondo"
    assert scan.is_conclusive is True


def test_known_tools_contains_required_names():
    tools = set(known_tools())
    for name in ("Suno", "Udio", "Mureka", "Riffusion", "AIVA", "Mubert", "Lyria", "Treblo"):
        assert name in tools
