import numpy as np
import polars as pl

from experiments.v126.config import Config
from experiments.v126.extlib_rows import extlib_rows, extlib_windows


def test_extlib_windows_keeps_questions_with_structures_in_the_mass_window():
    table = pl.DataFrame({"question": [0, 1, 2], "mass": [100.0, 200.0, None]})
    mass = np.array([99.9995, 100.0005, 150.0, 300.0])

    windows = extlib_windows(table, mass, Config())

    assert windows["question"].to_list() == [0]
    assert windows.select("lo", "hi").row(0) == (0, 2)


def test_extlib_rows_shift_index_and_mark_as_table_rows():
    forward = pl.DataFrame(
        {"question": [0, 0], "pool_index": [3, 4], "ff_cos": [0.1, 0.2]}
    )

    rows = extlib_rows(
        forward,
        1000,
        [
            "question",
            "pool_index",
            "generated",
            "generated_pubchem",
            "generated_window",
        ],
    )

    assert rows["pool_index"].to_list() == [1003, 1004]
    assert rows["generated"].to_list() == [0.0, 0.0]
    assert rows["generated_pubchem"].to_list() == [0.0, 0.0]
    assert rows["generated_window"].to_list() == [0.0, 0.0]
    assert rows["lib_n"].to_list() == [0.0, 0.0]


def test_drop_duplicate_keys_removes_library_rows_already_in_the_question():
    from experiments.v126.extlib_rows import drop_duplicate_keys

    rows = pl.DataFrame({"question": [0, 0, 1], "pool_index": [0, 2, 1]})
    keys = np.array(["AAA", "BBB", "CCC"])
    added = pl.DataFrame({"question": [0, 0, 1], "pool_index": [3, 4, 3]})
    ext_keys = np.array(["CCC", "DDD"])

    kept = drop_duplicate_keys(rows, added, keys, ext_keys, 3)

    assert kept.sort("question", "pool_index").rows() == [(0, 4), (1, 3)]
