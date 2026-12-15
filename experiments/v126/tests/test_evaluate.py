import numpy as np
import polars as pl
import pytest

from experiments.v126.evaluate import (
    compare,
    expected_reciprocal,
    main_score,
    score_questions,
    summarize,
)


def test_expected_reciprocal_averages_over_ties_and_stops_at_25() -> None:
    above = np.array([0, 0, 1, 25, 24])
    tied = np.array([0, 1, 0, 0, 1])
    assert expected_reciprocal(above, tied) == pytest.approx(
        [1.0, 0.75, 0.5, 0.0, 0.02]
    )


def table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "question": [0, 1, 2],
            "key": ["A", "B", "C"],
            "box": ["np", "np", "one"],
            "mode": ["class1", "class1", "class2"],
            "family": ["tof"] * 3,
        }
    )


def test_score_questions_counts_candidates_above_and_gives_zero_when_the_answer_is_absent() -> (
    None
):
    rows = pl.DataFrame(
        {
            "question": [0, 0, 1, 1, 2],
            "label": [True, False, False, True, False],
            "score": [1.0, 0.5, float("nan"), 0.5, 1.0],
        }
    )
    scored = score_questions(rows, "score", table())
    assert scored.sort("question")["rr"].to_list() == [1.0, 1.0, 0.0]
    assert scored.sort("question")["reached"].to_list() == [True, True, False]
    report = summarize(scored)
    assert report.filter(pl.col("box") == "np")["mrr"].item() == 1.0


def test_main_score_averages_the_boxes_of_each_class() -> None:
    report = pl.DataFrame(
        {
            "box": ["np", "lib", "np", "one"],
            "mode": ["class1", "class1", "class2", "class2"],
            "mrr": [1.0, 0.5, 0.5, 0.1],
        }
    )
    assert main_score(report, 0.2, 0.4) == pytest.approx(0.2 * 0.75 + 0.4 * 0.3)


def test_compare_reports_the_paired_difference() -> None:
    a = table().with_columns(rr=pl.Series([1.0, 0.5, 0.0]))
    b = table().with_columns(rr=pl.Series([1.0, 1.0, 0.0]))
    out = compare(a, b)
    assert out.filter(pl.col("box") == "np")["diff"].item() == 0.25
    assert out.filter(pl.col("box") == "np")["moved"].item() == 0.5
    assert out.filter(pl.col("box") == "one")["diff"].item() == 0.0
