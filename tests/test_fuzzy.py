from app.analysis.fuzzy import fuzzy_infer


def test_low_inputs_produce_low_score():
    result = fuzzy_infer(
        acoustic_ai_likelihood=8,
        lyrics_ai_likelihood=12,
        forensic_ai_likelihood=9,
    )
    assert 0 <= result["content_ai_score"] < 30
    assert result["inputs_used"]["lyrics_available"] is True


def test_high_inputs_produce_high_score():
    result = fuzzy_infer(
        acoustic_ai_likelihood=92,
        lyrics_ai_likelihood=90,
        forensic_ai_likelihood=91,
    )
    assert result["content_ai_score"] > 75


def test_medium_inputs_produce_mid_score():
    result = fuzzy_infer(
        acoustic_ai_likelihood=50,
        lyrics_ai_likelihood=50,
        forensic_ai_likelihood=50,
    )
    assert 35 <= result["content_ai_score"] <= 65


def test_missing_lyrics_still_works():
    result = fuzzy_infer(
        acoustic_ai_likelihood=85,
        lyrics_ai_likelihood=None,
        forensic_ai_likelihood=85,
        lyrics_available=False,
    )
    assert result["content_ai_score"] > 60
    assert result["inputs_used"]["lyrics_ai_likelihood"] is None
    assert result["inputs_used"]["lyrics_available"] is False
