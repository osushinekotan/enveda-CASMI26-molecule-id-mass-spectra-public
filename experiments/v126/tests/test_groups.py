import numpy as np
import polars as pl
import pytest

from experiments.v126.groups import (
    GROUPS,
    LOSSES,
    count_chunk,
    group_table,
    loss_shares,
)
from experiments.v126.spectra import Peaks


def counts_of(smiles: str) -> dict[str, float]:
    return dict(zip(GROUPS, count_chunk([smiles])[0].tolist(), strict=True))


def test_a_glucuronide_has_one_uronic_ring_one_acid_and_no_hexose() -> None:
    counts = counts_of("O=C(O)[C@H]1O[C@@H](Oc2ccccc2)[C@H](O)[C@@H](O)[C@@H]1O")
    assert counts["uronic"] == 1
    assert counts["hexose"] == 0
    assert counts["cooh"] == 1
    assert counts["acidic"] == 1
    assert counts["hydroxyl"] == 4


def test_acetyl_counts_acetyl_esters_and_amides_but_not_acetic_acid() -> None:
    assert counts_of("CC(=O)O")["acetyl"] == 0
    assert counts_of("CC(=O)Nc1ccccc1")["acetyl"] == 1
    assert counts_of("CC(=O)OC1CCCCC1")["acetyl"] == 1


def test_an_unreadable_smiles_has_missing_counts() -> None:
    assert np.isnan(count_chunk(["not a smiles"])).all()


def test_loss_share_is_the_share_of_square_root_intensity_at_the_precursor_minus_the_loss() -> (
    None
):
    water = LOSSES["water"][0]
    peaks = Peaks(
        np.array([0, 3]),
        np.array([300.0 - water, 150.0, 300.0]),
        np.array([4.0, 1.0, 4.0]),
    )
    shares = loss_shares(peaks, np.array([300.0]), np.array([0]), 0.01)
    assert shares[0, list(LOSSES).index("water")] == pytest.approx(2.0 / 5.0)
    assert shares[0, list(LOSSES).index("co2")] == 0.0


def test_match_columns_need_both_the_loss_in_the_spectrum_and_the_group_in_the_candidate() -> (
    None
):
    co2 = LOSSES["co2"][0]
    peaks = Peaks(
        np.array([0, 2]), np.array([200.0 - co2, 120.0]), np.array([1.0, 1.0])
    )
    meta = pl.DataFrame({"precursor_mz": [200.0], "mode": ["negative"]})
    items = pl.DataFrame({"question": [7], "rows": [[0]], "candidates": [[0, 1]]})
    out = group_table(items, np.array(["CC(=O)O", "CCO"]), meta, peaks, 0.01, n_jobs=1)
    assert out["q_loss_co2"].to_list() == pytest.approx([0.5, 0.5])
    assert out["match_co2"].to_list() == pytest.approx([0.5, 0.0])
    assert out["match_acid_negative"].to_list() == pytest.approx([1.0, 0.0])
