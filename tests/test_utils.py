import math

import numpy as np

from app.utils import make_bar, sanitize_json, stats


def test_stats_handles_empty_and_nan():
    empty = stats([])
    assert empty["mean"] == 0.0
    values = stats([1.0, 2.0, np.nan, 3.0])
    assert values["samples"] == 3
    assert math.isclose(values["mean"], 2.0)


def test_make_bar_bounds():
    assert make_bar(0).startswith("░")
    assert make_bar(100).startswith("█")
    assert "50/100" in make_bar(50)


def test_sanitize_json_removes_non_finite():
    payload = {"a": float("nan"), "b": np.float64("inf"), "c": np.int64(3), "d": [np.float32(1.5)]}
    clean = sanitize_json(payload)
    assert clean["a"] is None
    assert clean["b"] is None
    assert clean["c"] == 3
    assert clean["d"] == [1.5]
