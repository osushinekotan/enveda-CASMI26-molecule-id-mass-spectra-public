from functools import partial

import numpy as np
import polars as pl
import pytest

from experiments.v126.compare import (
    TOKENS,
    compare_questions,
    peak_matches,
    question_tokens,
    work_with_grid,
)
from experiments.v126.contrast import (
    contrast_scores,
    contrast_table,
    joined_grids,
    row_grids,
)
from experiments.v126.spectra import Peaks


def test_contrast_is_zero_when_the_group_agrees_or_has_one_member() -> None:
    grid = np.array([[0.3, 0.1], [0.3, 0.1], [0.9, 0.0]])
    weight = np.ones((3, 2))
    score = contrast_scores(grid, weight, np.array([0, 0, 1]))
    assert score.tolist() == [0.0, 0.0, 0.0]


def test_contrast_rewards_the_member_that_hits_the_split_peak() -> None:
    # ピーク 0 は全員が同じで、ピーク 1 だけで割れる
    grid = np.array([[0.5, 0.4], [0.5, 0.0], [0.5, 0.2]])
    score = contrast_scores(grid, np.ones((3, 2)), np.zeros(3, dtype=np.int64))
    assert score[0] == pytest.approx(0.2)
    assert score[1] == pytest.approx(-0.2)
    assert score[2] == pytest.approx(0.0)


def test_contrast_does_not_depend_on_row_order() -> None:
    rng = np.random.default_rng(0)
    grid = rng.random((7, 4))
    weight = rng.random((7, 4))
    group = np.array([2, 0, 2, 1, 0, 2, 0])
    order = rng.permutation(7)
    np.testing.assert_allclose(
        contrast_scores(grid[order], weight[order], group[order]),
        contrast_scores(grid, weight, group)[order],
    )


def test_question_tokens_take_the_strongest_peaks_across_spectra_in_a_fixed_order() -> (
    None
):
    target = Peaks(
        np.array([0, 3, 5]),
        np.array([10.0, 20.0, 30.0, 15.0, 25.0], dtype=np.float32),
        np.array([0.5, 0.25, 0.25, 0.5, 0.5], dtype=np.float32),
    )
    spectrum, peak, weight = question_tokens(target, np.array([0, 1]))
    # 重みは割合 ÷ 2。0.25 の 3 本は rows とピークの順
    assert spectrum.tolist() == [0, 1, 1, 0, 0]
    assert peak.tolist() == [0, 0, 1, 1, 2]
    assert weight.tolist() == pytest.approx([0.25, 0.25, 0.25, 0.125, 0.125])
    big = Peaks(np.array([0, 100]), np.arange(100.0), np.full(100, 0.01))
    assert len(question_tokens(big, np.array([0]))[0]) == TOKENS


def test_peak_matches_add_the_predictions_within_the_tolerance_of_each_peak() -> None:
    on_peak, matched = peak_matches(
        np.array([100.0, 200.0]),
        np.array([100.005, 99.995, 150.0, 200.0]),
        np.array([0.25, 0.25, 0.5, 1.0]),
        np.array([0, 0, 0, 1]),
        2,
        0.01,
    )
    assert on_peak.tolist() == [[0.5, 0.0], [0.0, 1.0]]
    assert matched.tolist() == [True, True, False, True]


def test_contrast_table_groups_rows_from_every_source_by_question_and_formula() -> None:
    target = Peaks(
        np.array([0, 2, 2]),
        np.array([10.0, 20.0], dtype=np.float32),
        np.array([0.5, 0.5], dtype=np.float32),
    )
    table = pl.DataFrame(
        {"question": [0, 5, 9], "source": [None, 0, None]},
        schema_overrides={"source": pl.Int64},
    )
    items = pl.DataFrame(
        {
            "question": [0, 5, 9],
            "candidates": [[1, 2, 10, 20], [2, 10], [3]],
            "rows": [[0], [0], [1]],
        }
    )

    def grid(values: list[list[float]]) -> dict[str, list[float]]:
        return {
            f"ct_{k}": [row[k] if k < 2 else 0.0 for row in values]
            for k in range(TOKENS)
        }

    pool_grid = pl.DataFrame(
        {
            "question": [0, 0, 9],
            "pool_index": [1, 2, 3],
            **grid([[0.4, 0.0], [0.0, 0.0], [0.1, 0.1]]),
        }
    )
    made_grid = pl.DataFrame({"pool_index": [10], **grid([[0.2, 0.0]])})
    ext_grid = pl.DataFrame({"question": [0], "pool_index": [20], **grid([[0.0, 0.3]])})
    # 分子式: 1、2、10、20 は同じ、3 は別
    formula = np.zeros(21, dtype=np.int64)
    formula[3] = 1
    out = contrast_table(
        items,
        target,
        formula,
        partial(
            row_grids,
            table=table,
            pool_grid=pool_grid,
            made_grid=made_grid,
            pool_height=4,
            ext_grid=ext_grid,
            ext_base=20,
        ),
    )
    assert out.select("question", "pool_index").rows() == [
        (0, 1),
        (0, 2),
        (0, 10),
        (0, 20),
        (5, 2),
        (5, 10),
        (9, 3),
    ]
    whole = contrast_scores(
        np.array([[0.4, 0.0], [0.0, 0.0], [0.2, 0.0], [0.0, 0.3]]),
        np.full((4, 2), 0.5),
        np.zeros(4, dtype=np.int64),
    )
    copied = contrast_scores(
        np.array([[0.0, 0.0], [0.2, 0.0]]),
        np.full((2, 2), 0.5),
        np.zeros(2, dtype=np.int64),
    )
    values = out["ff_contrast"].to_list()
    assert values[:4] == pytest.approx(whole.tolist())
    # class3 の写しは写す元の当たりを使い、落とした行は群に入らない
    assert values[4:6] == pytest.approx(copied.tolist())
    # ピークのない問いは欠損
    assert np.isnan(values[6])


def test_grid_from_compare_questions_holds_the_hits_on_the_chosen_peaks() -> None:
    target = Peaks(
        np.array([0, 2, 3]),
        np.array([100.0, 200.0, 150.0], dtype=np.float32),
        np.array([0.75, 0.25, 1.0], dtype=np.float32),
    )
    # 問い 7 はスペクトル 0、1 と候補 2 つ。予測の枠はスペクトルごとに候補の順
    offsets = np.array([0, 2, 3, 4, 5])
    mz = np.array([100.0, 200.0, 200.0, 150.0, 999.0], dtype=np.float32)
    probability = np.array([0.6, 0.4, 1.0, 0.7, 1.0], dtype=np.float32)
    questions = pl.DataFrame({"question": [7], "rows": [[0, 1]], "lo": [3], "hi": [5]})
    out = compare_questions(
        target, offsets, mz, probability, questions, 0.01, n_jobs=1, work=work_with_grid
    )
    assert out["pool_index"].to_list() == [3, 4]
    # 強い順は（スペクトル 1、ピーク 0）0.5、（0、0）0.375、（0、1）0.125
    np.testing.assert_allclose(
        out.select("ct_0", "ct_1", "ct_2").to_numpy(),
        [[0.7, 0.6, 0.4], [0.0, 0.0, 1.0]],
        rtol=1e-6,
    )
    assert (out.select(f"ct_{k}" for k in range(3, TOKENS)).to_numpy() == 0).all()


def test_joined_grids_give_the_same_contrast_as_the_cv_lookup() -> None:
    target = Peaks(
        np.array([0, 2]),
        np.array([10.0, 20.0], dtype=np.float32),
        np.array([0.5, 0.5], dtype=np.float32),
    )
    items = pl.DataFrame({"question": [0], "candidates": [[1, 2, 10]], "rows": [[0]]})
    names = [f"ct_{k}" for k in range(TOKENS)]
    values = np.zeros((3, TOKENS), dtype=np.float32)
    values[:, :2] = [[0.4, 0.0], [0.0, 0.1], [0.2, 0.3]]
    grid = pl.DataFrame({"question": [0, 0, 0], "pool_index": [1, 2, 10]}).with_columns(
        pl.Series(name, values[:, k]) for k, name in enumerate(names)
    )
    cv = contrast_table(
        items,
        target,
        np.zeros(11, dtype=np.int64),
        partial(
            row_grids,
            table=pl.DataFrame({"question": [0]}),
            pool_grid=grid.filter(pl.col("pool_index") < 4),
            made_grid=grid.filter(pl.col("pool_index") >= 4).drop("question"),
            pool_height=4,
        ),
    )
    test = contrast_table(
        items, target, np.zeros(11, dtype=np.int64), partial(joined_grids, grid=grid)
    )
    assert test.equals(cv)
    with pytest.raises(ValueError):
        contrast_table(
            items,
            target,
            np.zeros(11, dtype=np.int64),
            partial(joined_grids, grid=grid.head(2)),
        )
