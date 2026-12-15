import math

import numpy as np
import polars as pl
import pytest

from experiments.v126.config import Config
from experiments.v126.prior import (
    CATALOGUE_BONUS,
    Records,
    look_up,
    plain_keys,
    popularity,
    reorder_by_records,
)


def order(rows: pl.DataFrame, question: int) -> list[int]:
    return (
        rows.filter(pl.col("question") == question)
        .sort("blend", descending=True)["pool_index"]
        .to_list()
    )


def scored_rows(blend: list[float], question: int = 1) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "question": [question] * len(blend),
            "pool_index": list(range(len(blend))),
            "blend": blend,
        }
    )


def test_plain_keys_ignore_stereo_and_mark_unreadable_structures() -> None:
    keys = plain_keys(["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "not a molecule"])
    assert keys[0] == keys[1] == "QNAYBMKLOCPYGJ"
    assert keys[2] == ""


def test_look_up_gives_zero_to_keys_outside_the_table() -> None:
    records = Records(
        key14=np.array([b"AAAAAAAAAAAAAA", b"CCCCCCCCCCCCCC"]),
        sid=np.array([5, 2], dtype=np.uint16),
        pmid=np.array([0, 9], dtype=np.uint16),
        catalogue=np.array([b"BBBBBBBBBBBBBB", b"CCCCCCCCCCCCCC"]),
    )
    out = look_up(
        records,
        ["CCCCCCCCCCCCCC", "BBBBBBBBBBBBBB", "", "ZZZZZZZZZZZZZZ", "AAAAAAAAAAAAAA"],
    )
    assert out["sid"].to_list() == [2, 0, 0, 0, 5]
    assert out["pmid"].to_list() == [9, 0, 0, 0, 0]
    assert out["listed"].to_list() == [True, True, False, False, False]


def test_popularity_adds_the_catalogue_only_when_asked() -> None:
    table = pl.DataFrame({"sid": [3, 0], "pmid": [1, 0], "listed": [False, True]})
    plain = table.select(popularity(Config()))["pop"].to_list()
    assert plain == [pytest.approx(math.log(4) + math.log(2)), 0.0]
    listed = table.select(popularity(Config(prior_catalogue=True)))["pop"].to_list()
    assert listed == [pytest.approx(math.log(4) + math.log(2)), CATALOGUE_BONUS]


def test_rows_with_records_trade_seats_and_the_others_stay() -> None:
    # 1 番は記録がなく、3 番は動かせる行に入っていない（作った候補）。0、2、4 番だけが 1、3、5 位の席を取り合う
    scored = scored_rows([5.0, 4.0, 3.0, 2.0, 1.0])
    movable = pl.DataFrame({"pool_index": [0, 1, 2, 4], "pop": [0.1, 0.0, 0.2, 30.0]})
    out = reorder_by_records(scored, movable, weight=1.0)
    assert order(out, 1) == [4, 1, 0, 3, 2]


def test_weight_zero_keeps_the_ranker_order() -> None:
    scored = scored_rows([0.3, 0.9, 0.1, 0.5])
    movable = pl.DataFrame({"pool_index": [0, 1, 2, 3], "pop": [9.0, 1.0, 5.0, 0.0]})
    out = reorder_by_records(scored, movable, weight=0.0)
    assert order(out, 1) == [1, 3, 0, 2]


def test_rows_below_the_top_are_left_alone_and_do_not_enter_the_z() -> None:
    # 上位 3 行の z は、ずっと低い 4 行目を入れると詰まる。入れなければ 0 番と 1 番の差は 1.22 で、pop の差 1.0 では入れ替わらない
    scored = scored_rows([3.0, 2.0, 1.0, -100.0])
    movable = pl.DataFrame({"pool_index": [0, 1, 2, 3], "pop": [1.0, 2.0, 1.0, 50.0]})
    out = reorder_by_records(scored, movable, weight=1.0, top=3)
    assert order(out, 1) == [0, 1, 2, 3]


def test_questions_are_reordered_separately() -> None:
    scored = pl.concat([scored_rows([2.0, 1.0], 1), scored_rows([2.0, 1.0], 2)])
    movable = pl.DataFrame({"pool_index": [0, 1], "pop": [1.0, 9.0]})
    out = reorder_by_records(scored, movable, weight=1.0)
    assert order(out, 1) == [1, 0]
    assert order(out, 2) == [1, 0]
    assert out.height == 4
