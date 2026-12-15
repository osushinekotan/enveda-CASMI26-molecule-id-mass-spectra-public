import numpy as np
import polars as pl
import pytest

from experiments.v126.glacier import (
    COLUMNS,
    cosine_similarity,
    entropy_similarity,
    glacier_table,
    mask_columns,
)
from experiments.v126.spectra import Peaks


def test_similarities_are_one_for_the_same_spectrum_and_zero_without_shared_bins() -> (
    None
):
    bins = np.array([100, 250, 400])
    values = np.array([1.0, 0.5, 0.25])
    assert entropy_similarity(bins, values, bins, values) == pytest.approx(1.0)
    assert cosine_similarity(bins, values, bins, values) == pytest.approx(1.0)
    other = np.array([101, 251])
    assert entropy_similarity(bins, values, other, values[:2]) == pytest.approx(0.0)
    assert cosine_similarity(bins, values, other, values[:2]) == pytest.approx(0.0)


def test_table_scores_the_matching_candidate_higher_and_skips_unusable_spectra() -> (
    None
):
    # 問いのスペクトルは 2 本。1 本目は [M+H]+ の timsTOF で使い、2 本目は [M-H]- なので使わない
    peaks = Peaks(
        np.array([0, 3, 5]),
        np.array([100.0, 150.0, 200.0, 120.0, 130.0], dtype=np.float32),
        np.array([1.0, 0.5, 0.2, 1.0, 1.0], dtype=np.float32),
    )
    meta = pl.DataFrame(
        {
            "row": [0, 1],
            "adduct": ["[M+H]+", "[M-H]-"],
            "family": ["timsTOF", "timsTOF"],
            "ce": [40.0, 40.0],
            "precursor_mz": [250.0, 250.0],
        }
    )
    items = pl.DataFrame({"question": [7], "candidates": [[0, 1]], "rows": [[0, 1]]})
    # GLACIER は平方根の強度を学んでいるので、合う候補の予測は本物の強度の平方根
    smiles = np.array(["CCO", "CCN"])
    predictions = pl.DataFrame(
        {
            "smiles": ["CCO", "CCN"],
            "adduct": ["[M+H]+", "[M+H]+"],
            "instrument": ["QTOF", "QTOF"],
            "ce": [40.0, 40.0],
            "mz": [[100.0, 150.0, 200.0], [300.0]],
            "intensity": [[1.0, 0.5**0.5, 0.2**0.5], [1.0]],
        },
        schema_overrides={"mz": pl.List(pl.Float32), "intensity": pl.List(pl.Float32)},
    )
    out = glacier_table(items, smiles, meta, peaks, predictions, n_jobs=1).sort(
        "pool_index"
    )
    assert out["pool_index"].to_list() == [0, 1]
    assert out["gl_entropy_mean"].to_list() == pytest.approx([1.0, 0.0], abs=1e-6)
    assert out["gl_cos_max"][0] > 0.9
    assert out["gl_cos_max"][1] == pytest.approx(0.0)


def test_mask_nulls_only_the_listed_questions() -> None:
    rows = pl.DataFrame({"question": [1, 2], **{c: [0.5, 0.5] for c in COLUMNS}})
    out = mask_columns(rows, pl.Series("question", [2]))
    assert out.filter(pl.col("question") == 1)[list(COLUMNS)].row(0) == (0.5,) * 4
    assert out.filter(pl.col("question") == 2)[list(COLUMNS)].row(0) == (None,) * 4
