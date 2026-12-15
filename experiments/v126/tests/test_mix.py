import polars as pl
import pytest

from experiments.v126.mix import mixed_table


def test_mixed_table_averages_each_column_and_keeps_nulls() -> None:
    first = pl.DataFrame(
        {
            "question": [1, 1, 2],
            "pool_index": [5, 6, 5],
            "a": [1.0, 2.0, None],
            "b": [0.0, 4.0, 2.0],
        },
        schema_overrides={"b": pl.Float32},
    )
    second = first.with_columns(
        pl.Series("a", [3.0, None, 1.0]),
        pl.Series("b", [2.0, 0.0, 2.0], dtype=pl.Float32),
    )
    mixed = mixed_table([first, second])
    assert mixed.columns == ["question", "pool_index", "a", "b"]
    assert mixed["a"].to_list() == [2.0, None, None]
    assert mixed["b"].to_list() == [1.0, 2.0, 2.0]
    assert mixed.schema["b"] == pl.Float32


def test_mixed_table_refuses_tables_whose_rows_differ() -> None:
    first = pl.DataFrame({"question": [1, 1], "pool_index": [5, 6], "a": [1.0, 2.0]})
    second = pl.DataFrame({"question": [1, 1], "pool_index": [6, 5], "a": [1.0, 2.0]})
    with pytest.raises(ValueError):
        mixed_table([first, second])


def test_mixed_table_takes_tables_without_a_question_column() -> None:
    first = pl.DataFrame({"pool_index": [5, 6], "a": [1.0, 2.0]})
    second = pl.DataFrame({"pool_index": [5, 6], "a": [3.0, 2.0]})
    assert mixed_table([first, second])["a"].to_list() == [2.0, 2.0]


def test_a_single_table_comes_back_unchanged() -> None:
    table = pl.DataFrame({"question": [1], "pool_index": [5], "a": [1.0]})
    assert mixed_table([table]) is table
