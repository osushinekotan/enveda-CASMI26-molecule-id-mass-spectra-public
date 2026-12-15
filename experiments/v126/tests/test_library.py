import numpy as np
import polars as pl
import pytest

from experiments.v126.config import Config
from experiments.v126.library import entropy_similarity, make_library, question_features
from experiments.v126.spectra import Peaks


def peaks_of(*spectra: list[tuple[float, float]]) -> Peaks:
    offsets = np.r_[0, np.cumsum([len(item) for item in spectra])]
    flat = [peak for item in spectra for peak in item]
    return Peaks(
        offsets,
        np.array([p[0] for p in flat], dtype=np.float32),
        np.array([p[1] for p in flat], dtype=np.float32),
    )


def test_entropy_similarity_is_one_for_the_same_spectrum_and_zero_when_nothing_matches() -> (
    None
):
    library = peaks_of(
        [(100.0, 0.5), (200.0, 0.5)],
        [(300.0, 0.5), (400.0, 0.5)],
        [(100.0, 0.5), (400.0, 0.5)],
    )
    query_mz = np.array([100.0, 200.0], dtype=np.float32)
    query_intensity = np.array([0.5, 0.5], dtype=np.float32)
    similarity = entropy_similarity(
        query_mz, query_intensity, library, np.array([0, 1, 2]), 0.01
    )
    assert similarity[0] == pytest.approx(1.0)
    assert similarity[1] == 0.0
    assert 0.0 < similarity[2] < 1.0


def make_toy_library() -> Peaks:
    # 行 0、1 は候補 1 の図鑑、行 2 は候補 2 の図鑑（負イオン）、行 3 は問い
    return peaks_of(
        [(100.0, 0.5), (200.0, 0.5)],
        [(100.0, 0.6), (300.0, 0.4)],
        [(100.0, 0.5), (200.0, 0.5)],
        [(100.0, 0.5), (200.0, 0.5)],
    )


def test_question_features_compares_only_the_same_ion_mode_and_respects_hidden_rows() -> (
    None
):
    meta = pl.DataFrame(
        {
            "precursor_mz": [500.0, 500.0, 500.0, 500.0],
            "mode": ["positive", "positive", "negative", "positive"],
            "adduct": ["[M+H]+", "[M+Na]+", "[M-H]-", "[M+H]+"],
            "ce": [20.0, 60.0, 20.0, 25.0],
        }
    )
    pool_index = np.array([1, 1, 2, -1])
    library = make_library(make_toy_library(), meta, pool_index, 4, Config())
    rows = np.array([3])

    features = question_features(
        library,
        library.peaks,
        rows,
        library.negative,
        library.adduct,
        library.energy,
        0,
        4,
        np.zeros(0, dtype=np.int64),
        0.01,
    )
    assert features["lib_n"].tolist() == [0.0, 2.0, 1.0, 0.0]
    assert np.isnan(features["lib_max"][0])
    assert features["lib_max"][1] == pytest.approx(1.0)
    assert np.isnan(features["lib_max"][2])
    assert features["lib_adduct_max"][1] == pytest.approx(1.0)
    # 行 0 は差 5 eV で類似度 1、行 1 は差 35 eV
    assert features["lib_ce_near_max"][1] == pytest.approx(1.0)
    assert features["lib_ce_nearest_mean"][1] == pytest.approx(1.0)
    assert features["lib_best_gap"][1] == pytest.approx(5.0)

    hidden = question_features(
        library,
        library.peaks,
        rows,
        library.negative,
        library.adduct,
        library.energy,
        0,
        4,
        np.array([0]),
        0.01,
    )
    assert hidden["lib_n"][1] == 1.0
    assert hidden["lib_max"][1] < 1.0
    assert np.isnan(hidden["lib_adduct_max"][1])
    assert np.isnan(hidden["lib_ce_near_max"][1])
    assert hidden["lib_best_gap"][1] == pytest.approx(35.0)
