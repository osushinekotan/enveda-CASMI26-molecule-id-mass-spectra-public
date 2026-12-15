import polars as pl

from experiments.v126.features import base_questions


def test_base_questions_drop_only_the_added_class3_rows() -> None:
    table = pl.DataFrame(
        {
            "question": [0, 1, 2, 3],
            "mode": ["class1", "class2", "class3", "class3_easy"],
            "source": [None, None, 1, 1],
        }
    )
    assert base_questions(table)["question"].to_list() == [0, 1]
    assert base_questions(table.drop("source")).height == 4
