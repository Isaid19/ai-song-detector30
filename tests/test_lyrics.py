from app.analysis.lyrics import analyze_lyrics, clean_lrc


def test_clean_lrc_removes_timestamps_and_metadata():
    text = "[ar:Artist]\n[00:01.00]First line\n[00:02.50]Second line"
    assert clean_lrc(text) == "First line\nSecond line"


def test_unavailable_when_too_short():
    result = analyze_lyrics("short text", "provided")
    assert result["available"] is False
    assert result["lyrics_ai_likelihood"] == 50.0


def test_repetitive_cliche_scores_higher_than_specific_narrative():
    repetitive = "\n".join(
        [
            "Baby I love you in the neon lights",
            "I love you baby under the neon lights",
            "Forever and ever in the neon lights",
            "I love you baby in the neon lights",
            "Forever and ever in the neon lights",
            "I love you baby in the neon lights",
        ]
    )
    specific = "\n".join(
        [
            "At 7:15 on a Tuesday in Madrid",
            "I spilled coffee on the train ticket",
            "Your blue jacket smelled like rain and gasoline",
            "We argued about the broken clock on Calle Luna",
            "The landlord painted over the number 14",
            "I kept the key inside a paperback novel",
        ]
    )
    repetitive_result = analyze_lyrics(repetitive, "provided")
    specific_result = analyze_lyrics(specific, "provided")
    assert repetitive_result["available"] is True
    assert specific_result["available"] is True
    assert repetitive_result["lyrics_ai_likelihood"] > specific_result["lyrics_ai_likelihood"]


def test_section_markers_are_parsed_without_error():
    text = "\n".join(
        [
            "[Verse 1]",
            "I walked through the empty station",
            "The clock was wrong and the doors were closed",
            "[Chorus]",
            "Hold on to the light",
            "Hold on through the night",
            "[Bridge]",
            "A stranger hummed a song from 1998",
            "I counted the tiles until the morning came",
        ]
    )
    result = analyze_lyrics(text, "provided")
    assert result["available"] is True
    assert set(result["metrics"]["section_types"]) == {"verse", "chorus", "bridge"}
    assert result["metrics"]["section_markers"] == 3


def test_all_scores_are_in_range():
    text = "\n".join(
        [
            "I walked through the empty station",
            "The clock was wrong and the doors were closed",
            "A stranger hummed a song from 1998",
            "I counted the tiles until the morning came",
        ]
    )
    result = analyze_lyrics(text, "provided")
    for key in (
        "naturalness_ai_score",
        "thematic_originality_ai_score",
        "emotional_coherence_ai_score",
        "repetition_patterns_ai_score",
        "narrative_specificity_ai_score",
        "structural_variation_ai_score",
        "lyrics_ai_likelihood",
    ):
        assert 0 <= result[key] <= 100
