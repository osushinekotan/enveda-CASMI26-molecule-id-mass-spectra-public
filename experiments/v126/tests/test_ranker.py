import numpy as np
import polars as pl
import pytest
import torch

from experiments.v126.config import Config
from experiments.v126.listwise import (
    Listwise,
    batches,
    collate,
    make_lists,
    validation_mrr,
)
from experiments.v126.ranker import (
    add_context,
    answers_in_group,
    blend,
    frame_rows,
    question_weights,
    scaled_inputs,
)


def test_question_weights_give_class1_and_np_the_requested_share() -> None:
    table = pl.DataFrame(
        {
            "question": [0, 1, 2, 3],
            "mode": ["class1", "class2", "class2", "class2"],
            "box": ["lib", "lib", "lib", "lib"],
        }
    )
    shares = {"class1": 0.17, "class2": 0.51}
    weights = question_weights(table, shares, 0.05)
    assert weights[0] / sum(weights.values()) == pytest.approx(0.25)
    assert sum(weights.values()) == pytest.approx(4.0)
    table = table.with_columns(box=pl.Series(["lib", "lib", "lib", "np"]))
    weights = question_weights(table, shares, 0.1)
    assert weights[3] / sum(weights.values()) == pytest.approx(0.1)


def test_question_weights_split_three_modes_by_their_shares() -> None:
    table = pl.DataFrame(
        {
            "question": [0, 1, 2, 3, 4, 5],
            "mode": ["class1", "class2", "class3", "class3", "class3", "class3"],
            "box": ["lib"] * 6,
        }
    )
    weights = question_weights(table, {"class1": 0.2, "class2": 0.3, "class3": 0.5}, 0)
    total = sum(weights.values())
    assert weights[0] / total == pytest.approx(0.2)
    assert weights[1] / total == pytest.approx(0.3)
    assert sum(weights[i] for i in (2, 3, 4, 5)) / total == pytest.approx(0.5)


def test_question_weights_move_weight_inside_a_mode_with_a_boost() -> None:
    table = pl.DataFrame(
        {
            "question": [0, 1, 2],
            "mode": ["class1", "class2", "class2"],
            "box": ["lib"] * 3,
        }
    )
    weights = question_weights(table, {"class1": 0.5, "class2": 0.5}, 0, {1: 3.0})
    assert weights[1] == pytest.approx(3 * weights[2])
    assert weights[1] + weights[2] == pytest.approx(weights[0])


def test_add_context_compares_within_the_question_and_the_formula() -> None:
    rows = pl.DataFrame(
        {
            "question": [0, 0, 0, 1],
            "formula": ["A", "A", "B", "A"],
            "x": [1.0, 3.0, float("nan"), 5.0],
        }
    )
    framed, columns = add_context(rows, ["x"])
    assert columns == ["x", "x_z", "x_rank", "x_gap", "x_f_z", "x_f_rank", "x_f_gap"]
    assert framed["x_rank"].to_list() == [2.0, 1.0, None, 1.0]
    assert framed["x_gap"].to_list() == [2.0, 0.0, None, 0.0]
    assert framed["x_z"].to_list()[0] == pytest.approx(-0.7071, abs=1e-3)
    assert framed["x_z"].to_list()[2] is None
    assert framed["x_z"].to_list()[3] == 0.0
    assert framed["x_f_rank"].to_list() == [2.0, 1.0, None, 1.0]
    assert framed["x_f_z"].to_list()[2] is None


def test_add_context_skips_formula_for_window_only_and_query_columns() -> None:
    rows = pl.DataFrame(
        {
            "question": [0, 0],
            "formula": ["A", "A"],
            "mass_error_ppm": [1.0, 2.0],
            "q_mass": [100.0, 100.0],
        }
    )
    _, columns = add_context(rows, ["mass_error_ppm", "q_mass"])
    assert columns == [
        "mass_error_ppm",
        "q_mass",
        "mass_error_ppm_z",
        "mass_error_ppm_rank",
        "mass_error_ppm_gap",
    ]


def test_add_context_gives_group_counts_only_the_formula_context_and_losses_none() -> (
    None
):
    rows = pl.DataFrame(
        {
            "question": [0, 0],
            "formula": ["A", "A"],
            "grp_cooh": [1.0, 0.0],
            "q_loss_co2": [0.5, 0.5],
        }
    )
    _, columns = add_context(rows, ["grp_cooh", "q_loss_co2"])
    assert columns == [
        "grp_cooh",
        "q_loss_co2",
        "grp_cooh_f_z",
        "grp_cooh_f_rank",
        "grp_cooh_f_gap",
    ]


def test_add_context_keeps_the_generated_flags_as_they_are() -> None:
    flags = ["generated", "generated_pubchem", "generated_window"]
    rows = pl.DataFrame(
        {
            "question": [0, 0],
            "formula": ["A", "B"],
            "x": [1.0, 2.0],
            "generated": [0.0, 1.0],
            "generated_pubchem": [0.0, 1.0],
            "generated_window": [0.0, 1.0],
        }
    )
    framed, columns = add_context(rows, ["x", *flags])
    assert [name for name in columns if name.startswith("generated")] == flags
    assert framed["generated"].to_list() == [0.0, 1.0]
    assert framed["generated_pubchem"].to_list() == [0.0, 1.0]
    assert framed["generated_window"].to_list() == [0.0, 1.0]
    assert framed.select(columns).to_numpy().dtype == np.float32


def test_add_context_measures_skipped_rows_against_the_other_rows() -> None:
    rows = pl.DataFrame(
        {
            "question": [0] * 6 + [1],
            "formula": ["A"] * 7,
            "x": [5.0, 3.0, 1.0, 6.0, 4.0, 0.0, 2.0],
            "generated_two": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    framed, columns = add_context(rows, ["x"], "generated_two")
    assert "generated_two" not in columns
    assert framed["x_rank"].to_list() == [1.0, 2.0, 3.0, 1.0, 2.0, 4.0, 1.0]
    assert framed["x_gap"].to_list() == [0.0, 2.0, 4.0, -1.0, 1.0, 5.0, None]
    assert framed["x_z"].to_list()[:6] == pytest.approx(
        [1.0, 0.0, -1.0, 1.5, 0.5, -1.5]
    )
    # 基準の行がない問いは、広がりがないときと同じ 0
    assert framed["x_z"].to_list()[6] == 0.0
    plain, _ = add_context(rows, ["x"])
    assert plain["x_rank"].to_list() == [2.0, 4.0, 5.0, 1.0, 3.0, 6.0, 1.0]


def test_frame_rows_hands_the_two_rewrite_marker_to_the_ranker_only_when_asked() -> (
    None
):
    rows = pl.DataFrame(
        {
            "question": [0, 0],
            "formula": ["A", "A"],
            "x": [1.0, 2.0],
            "generated_two": [0.0, 1.0],
        }
    )
    names = ["x", "generated_two"]
    framed, columns = frame_rows(Config(context_skip_two=True), rows, names)
    assert "generated_two" not in columns
    assert framed["x_rank"].to_list() == [1.0, 1.0]
    framed, columns = frame_rows(Config(two_marker=True), rows, names)
    assert columns[:2] == names and "generated_two_z" not in columns
    assert framed["x_rank"].to_list() == [2.0, 1.0]


def test_blend_averages_z_scores_within_each_question() -> None:
    rows = pl.DataFrame(
        {"question": [0, 0], "xgboost": [1.0, 2.0], "listwise": [20.0, 10.0]}
    )
    assert blend(rows)["blend"].to_list() == pytest.approx([0.0, 0.0])


def test_make_lists_locates_answers_and_marks_questions_without_one() -> None:
    lists = make_lists(
        np.zeros((5, 1), dtype=np.float32),
        np.array([3, 3, 7, 7, 7]),
        np.array([False, True, False, False, False]),
        {3: 2.0, 7: 1.0},
    )
    assert lists.offsets.tolist() == [0, 2, 5]
    assert lists.answer.tolist() == [1, -1]
    assert lists.weight.tolist() == [2.0, 1.0]


def test_batches_cover_every_question_once_within_the_cost_limit() -> None:
    lengths = np.array([3000, 10, 10, 2000, 5])
    seen = [
        index
        for batch in batches(lengths, np.argsort(lengths))
        for index in batch.tolist()
    ]
    assert sorted(seen) == [0, 1, 2, 3, 4]


def test_listwise_scores_do_not_change_with_padding() -> None:
    cfg = Config(listwise_dim=16, listwise_dropout=0.0)
    model = Listwise(3, cfg).eval()
    lists = make_lists(
        np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32),
        np.array([0, 0, 1, 1, 1]),
        np.array([True, False, True, False, False]),
        {0: 1.0, 1: 1.0},
    )
    with torch.no_grad():
        alone_x, alone_padding = collate(lists, np.array([0]), "cpu")
        alone = model(alone_x, alone_padding)[0, :2]
        both_x, both_padding = collate(lists, np.array([0, 1]), "cpu")
        both = model(both_x, both_padding)[0, :2]
    assert both.numpy() == pytest.approx(alone.numpy(), abs=1e-5)


def test_validation_mrr_weights_questions() -> None:
    lists = make_lists(
        np.zeros((4, 1), dtype=np.float32),
        np.array([0, 0, 1, 1]),
        np.array([True, False, False, True]),
        {0: 3.0, 1: 1.0},
    )
    assert validation_mrr(np.array([1.0, 0.0, 1.0, 0.0]), lists) == pytest.approx(
        (3.0 * 1.0 + 1.0 * 0.5) / 4.0
    )


def test_scaled_inputs_use_the_saved_scaling_and_mark_missing_values() -> None:
    features = np.array([[1.0, np.nan], [3.0, 2.0]])
    scaling = {
        "mean": np.array([2.0, 2.0]),
        "std": np.array([1.0, 2.0]),
        "has_missing": np.array([False, True]),
    }
    out = scaled_inputs(features, scaling)
    assert out.tolist() == [[-1.0, 0.0, 1.0], [1.0, 0.0, 0.0]]


def test_scaled_inputs_for_chosen_rows_in_small_chunks_equal_the_same_rows_of_all_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(11, 4)).astype(np.float32)
    features[rng.random(features.shape) < 0.3] = np.nan
    scaling = {
        "mean": rng.normal(size=4).astype(np.float32),
        "std": rng.uniform(0.5, 2.0, size=4).astype(np.float32),
        "has_missing": np.array([True, False, True, True]),
    }
    whole = scaled_inputs(features, scaling)
    monkeypatch.setattr("experiments.v126.ranker.INPUT_CHUNK", 3)
    rows = np.array([0, 2, 3, 7, 8, 10])
    np.testing.assert_array_equal(scaled_inputs(features, scaling, rows), whole[rows])


def test_answers_in_group_finds_questions_whose_answer_row_is_in_that_group() -> None:
    rows = pl.DataFrame(
        {
            "question": [0, 0, 1, 1, 2],
            "pool_index": [100, 5, 101, 102, 6],
            "label": [True, False, False, True, True],
        }
    )
    candidates = pl.DataFrame(
        {"pool_index": [100, 101, 102], "group": ["window", "window", "core"]}
    )
    # 問い 1 は窓の行が外れで正解は書き換えの候補、問い 2 の正解は候補の表の行
    assert answers_in_group(rows, candidates, "window").to_list() == [0]
