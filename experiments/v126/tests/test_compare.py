import numpy as np
import pytest

from experiments.v126.compare import compare_spectrum, spectrum_ranks


def test_spectrum_ranks_average_ties_and_skip_spectra_without_values() -> None:
    stacked = np.array(
        [
            [0.9, 0.1, 0.1, 0.5],
            [np.nan, np.nan, np.nan, np.nan],
            [0.2, 0.8, 0.1, 0.5],
        ]
    )
    rank, reciprocal = spectrum_ranks(stacked)
    # 1 本目の順位は 1、3.5、3.5、2 で、3 本目は 3、1、4、2
    assert rank == pytest.approx(np.array([2.0, 2.25, 3.75, 2.0]) / 4)
    assert reciprocal[0] == pytest.approx((1 + 1 / 3) / 2)
    assert reciprocal[1] == pytest.approx((1 / 3.5 + 1) / 2)


def test_spectrum_ranks_are_missing_without_any_values() -> None:
    rank, reciprocal = spectrum_ranks(np.full((2, 3), np.nan))
    assert np.isnan(rank).all() and np.isnan(reciprocal).all()


def test_compare_gives_full_marks_to_the_matching_candidate_and_zero_to_the_other() -> (
    None
):
    target_mz = np.array([100.0, 200.0, 300.0], dtype=np.float32)
    share = np.array([0.2, 0.3, 0.5], dtype=np.float32)
    predicted_mz = np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float32)
    predicted = np.array([0.2, 0.3, 0.5, 1.0], dtype=np.float32)
    owner = np.array([0, 0, 0, 1])
    out = compare_spectrum(target_mz, share, predicted_mz, predicted, owner, 2, 0.01)
    assert out["cos"][0] == pytest.approx(1.0, abs=1e-5)
    assert out["entropy"][0] == pytest.approx(1.0, abs=1e-5)
    assert out["explained"][0] == pytest.approx(1.0)
    assert out["precision"][0] == pytest.approx(1.0, abs=1e-5)
    assert out["spearman"][0] == pytest.approx(1.0)
    assert out["cos"][1] == 0.0
    assert out["explained"][1] == 0.0
    assert out["precision"][1] == 0.0
    assert out["spearman"][1] == 0.0
    assert out["root4"][0] == pytest.approx(1.0, abs=1e-5)
    assert out["root4"][1] == 0.0
    assert out["loglik"][0] > out["loglik"][1]
    assert out["loglik"][1] == pytest.approx(np.log(1e-4))


def test_root4_is_lower_when_part_of_the_prediction_misses_the_peaks() -> None:
    target_mz = np.array([100.0, 200.0], dtype=np.float32)
    share = np.array([0.5, 0.5], dtype=np.float32)
    predicted_mz = np.array([100.0, 200.0, 100.0, 200.0, 350.0], dtype=np.float32)
    predicted = np.array([0.5, 0.5, 0.25, 0.25, 0.5], dtype=np.float32)
    owner = np.array([0, 0, 1, 1, 1])
    out = compare_spectrum(target_mz, share, predicted_mz, predicted, owner, 2, 0.01)
    assert out["root4"][0] == pytest.approx(1.0, abs=1e-5)
    assert 0 < out["root4"][1] < out["root4"][0]


def test_compare_with_an_empty_spectrum_is_missing() -> None:
    out = compare_spectrum(
        np.zeros(0, dtype=np.float32),
        np.zeros(0, dtype=np.float32),
        np.array([1.0]),
        np.array([1.0]),
        np.array([0]),
        1,
        0.01,
    )
    assert np.isnan(out["cos"][0])
