import numpy as np
import polars as pl

from experiments.v126.extras import formula_codes, question_items, words_as_bytes


def test_items_hide_relatives_only_for_the_hard_class3_questions() -> None:
    table = pl.DataFrame(
        {
            "question": [0, 1, 2],
            "rows": [[5], [5], [5]],
            "hide_rows": [[9], [9], [9]],
            "mode": ["class2", "class3", "class3_easy"],
            "window_answer": [None, 40, 40],
        }
    )
    pairs = pl.DataFrame({"question": [0, 0, 1, 2], "pool_index": [40, 41, 41, 41]})
    items = question_items(pairs, table)
    assert items["candidates"].to_list() == [[40, 41], [41], [41]]
    assert items["answer"].to_list() == [-1, 40, -1]


def test_items_of_the_test_have_no_answer() -> None:
    table = pl.DataFrame(
        {"question": [0], "rows": [[5]], "hide_rows": [[]]},
        schema_overrides={"hide_rows": pl.List(pl.Int64)},
    )
    items = question_items(pl.DataFrame({"question": [0], "pool_index": [7]}), table)
    assert items["answer"].to_list() == [-1]


def test_words_as_bytes_keeps_the_low_bits_first() -> None:
    packed = words_as_bytes(np.array([[0b101]], dtype=np.uint64))
    assert packed.shape == (1, 8)
    assert np.unpackbits(packed, axis=1, bitorder="little")[0, :3].tolist() == [1, 0, 1]


def test_formula_codes_are_the_same_for_the_same_formula() -> None:
    codes = formula_codes(pl.Series(["C2", "C1", "C2"]))
    assert codes[0] == codes[2] != codes[1]
