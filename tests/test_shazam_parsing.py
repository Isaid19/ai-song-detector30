from app.analysis.shazam_analysis import _discount_for_track, _extract_track


def test_parses_track_metadata():
    response = {
        "matches": [{"id": "1"}],
        "track": {
            "title": "Blinding Lights",
            "subtitle": "The Weeknd",
            "genres": {"primary": "Pop", "secondary": ["R&B"]},
            "url": "https://www.shazam.com/track/1",
            "sections": [
                {
                    "type": "SONG",
                    "metadata": [
                        {"title": "Album", "text": "After Hours"},
                        {"title": "Released", "text": "2019"},
                        {"title": "Label", "text": "Republic"},
                    ],
                }
            ],
        },
    }
    track = _extract_track(response)
    assert track["title"] == "Blinding Lights"
    assert track["artist"] == "The Weeknd"
    assert track["album"] == "After Hours"
    assert track["year"] == "2019"
    assert track["genre"] == "Pop, R&B"
    assert _discount_for_track(track, True) >= 34
