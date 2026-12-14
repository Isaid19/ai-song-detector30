from app.analysis.pipeline import _build_final_score


def test_metadata_signature_forces_high_score():
    final = _build_final_score(
        content_score=45.0,
        metadata={
            "is_conclusive": True,
            "generic_ai_hint": False,
            "metadata_ai_score": 95.0,
            "ai_tool_detected": "Suno",
        },
        shazam={"recognized": False, "skipped": False, "score_discount": 0.0},
    )
    assert final["score"] >= 90
    assert final["decision_layer"] == "metadata_signature"


def test_shazam_discount_reduces_score_without_metadata_signature():
    final = _build_final_score(
        content_score=80.0,
        metadata={
            "is_conclusive": False,
            "generic_ai_hint": False,
            "metadata_ai_score": 0.0,
            "ai_tool_detected": None,
        },
        shazam={"recognized": True, "skipped": False, "score_discount": 48.0},
    )
    assert final["score"] <= 58
    assert final["decision_layer"] == "shazam_recognition"


def test_generic_hint_boosts_but_does_not_force_conclusive():
    final = _build_final_score(
        content_score=30.0,
        metadata={
            "is_conclusive": False,
            "generic_ai_hint": True,
            "metadata_ai_score": 45.0,
            "ai_tool_detected": None,
        },
        shazam={"recognized": False, "skipped": False, "score_discount": 0.0},
    )
    assert final["score"] > 30
    assert final["score"] < 60
    assert final["decision_layer"] == "metadata_hint"


def test_metadata_signature_survives_shazam_discount():
    final = _build_final_score(
        content_score=50.0,
        metadata={
            "is_conclusive": True,
            "generic_ai_hint": False,
            "metadata_ai_score": 95.0,
            "ai_tool_detected": "Udio",
        },
        shazam={"recognized": True, "skipped": False, "score_discount": 48.0},
    )
    assert final["score"] >= 90
    assert final["decision_layer"] == "metadata_signature"
