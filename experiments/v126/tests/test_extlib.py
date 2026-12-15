import numpy as np

from experiments.v126.extlib import linear_peaks, split_of
from experiments.v126.fpnet import concat_peaks
from experiments.v126.spectra import Peaks


def test_linear_peaks_squares_sorts_and_drops_padding():
    mz = np.array([[150.0, 0.0, 100.0], [80.0, 90.0, 0.0]], dtype=np.float32)
    intensity = np.array([[0.6, 0.0, 0.8], [0.5, 0.5, 0.0]], dtype=np.float32)

    peaks = linear_peaks(mz, intensity)

    assert peaks.offsets.tolist() == [0, 2, 4]
    assert peaks.mz.tolist() == [100.0, 150.0, 80.0, 90.0]
    np.testing.assert_allclose(peaks.intensity, [1.0, 0.36 / 0.64, 1.0, 1.0], rtol=1e-6)


def test_split_of_is_stable_and_roughly_one_in_ten_measure():
    formulas = [f"C{i}H{2 * i}O" for i in range(1, 2001)]

    splits = [split_of(formula) for formula in formulas]

    assert splits == [split_of(formula) for formula in formulas]
    assert 0.07 < splits.count("measure") / len(splits) < 0.13


def test_concat_peaks_shifts_offsets():
    first = Peaks(
        np.array([0, 2]),
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([0.5, 0.5], dtype=np.float32),
    )
    second = Peaks(
        np.array([0, 1, 3]),
        np.array([3.0, 4.0, 5.0], dtype=np.float32),
        np.ones(3, dtype=np.float32),
    )

    joined = concat_peaks(first, second)

    assert joined.offsets.tolist() == [0, 2, 3, 5]
    assert joined.mz.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
