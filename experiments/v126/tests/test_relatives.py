import numpy as np
import polars as pl
import pytest

from experiments.v126.relatives import nearest_relatives, relative_boost


def test_nearest_relatives_skip_the_structure_itself_and_far_masses() -> None:
    bits = np.array([[0b1111], [0b1111], [0b1110], [0b0001]], dtype=np.uint64)
    mass = np.array([300.0, 900.0, 310.0, 305.0])
    # 行 1 は同じ指紋だが質量の幅の外。行 2 の Tanimoto は 0.75、行 3 は 0.25
    found = nearest_relatives(
        np.array([0]), np.array([0, 1, 2, 3]), bits, mass, n_jobs=1
    )
    assert found.tolist() == [pytest.approx(0.75)]


def test_nearest_relatives_give_zero_without_a_partner() -> None:
    bits = np.array([[0b1111], [0b1111]], dtype=np.uint64)
    mass = np.array([300.0, 900.0])
    found = nearest_relatives(np.array([0]), np.array([0, 1]), bits, mass, n_jobs=1)
    assert found.tolist() == [0.0]


def test_relative_boost_brings_the_bins_to_the_requested_shares() -> None:
    table = pl.DataFrame(
        {
            "question": [0, 1, 2, 3, 4],
            "mode": ["class2", "class2", "class2", "class2", "class1"],
        }
    )
    # 0.5 ちょうどは 0.3〜0.5 の区間に入る
    relatives = pl.DataFrame(
        {"question": [0, 1, 2, 3, 4], "relative": [0.5, 0.95, 0.95, 0.95, 0.1]}
    )
    boost = relative_boost(table, relatives, (0.0, 0.5, 0.0, 0.0, 0.5))
    assert set(boost) == {0, 1, 2, 3}
    assert sum(boost.values()) == pytest.approx(4.0)
    assert boost[0] == pytest.approx(boost[1] + boost[2] + boost[3])
