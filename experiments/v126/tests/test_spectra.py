import numpy as np
import polars as pl
import pytest

from experiments.v126.spectra import (
    Peaks,
    clean,
    concat_peaks,
    family_expr,
    flatten,
    for_similarity,
    take_peaks,
)


def peaks_of(*spectra: list[tuple[float, float]]) -> Peaks:
    offsets = np.r_[0, np.cumsum([len(item) for item in spectra])]
    flat = [peak for item in spectra for peak in item]
    return Peaks(
        offsets,
        np.array([p[0] for p in flat], dtype=np.float32),
        np.array([p[1] for p in flat], dtype=np.float32),
    )


def test_clean_drops_heavy_and_weak_peaks_and_keeps_the_strongest_in_mz_order() -> None:
    peaks = peaks_of(
        [
            (300.0, 1.0),
            (100.0, 0.5),
            (200.0, 0.2),
            (50.0, 0.001),
            (150.0, 0.1),
            (103.0, 0.9),
        ]
    )
    cleaned = clean(peaks, np.array([100.0]), top_k=2, min_intensity=0.01)
    assert cleaned.mz.tolist() == [100.0]
    cleaned = clean(peaks, np.array([500.0]), top_k=2, min_intensity=0.01)
    assert cleaned.mz.tolist() == pytest.approx([103.0, 300.0])


def test_clean_keeps_empty_spectra_in_place() -> None:
    peaks = peaks_of([(100.0, 0.001)], [(100.0, 1.0)])
    cleaned = clean(peaks, np.array([500.0, 500.0]), top_k=8, min_intensity=0.01)
    assert cleaned.offsets.tolist() == [0, 0, 1]


def test_for_similarity_removes_the_precursor_and_sums_to_one() -> None:
    peaks = peaks_of([(100.0, 1.0), (200.0, 0.5), (300.0, 1.0)], [(50.0, 1.0)])
    prepared = for_similarity(peaks, np.array([300.5, 50.5]), margin=1.6)
    assert prepared.offsets.tolist() == [0, 2, 2]
    assert prepared.intensity.sum() == pytest.approx(1.0)
    assert prepared.mz.tolist() == [100.0, 200.0]


def test_flatten_keeps_rows_with_no_peaks() -> None:
    frame = pl.DataFrame(
        {
            "ms2_mzs": [[100.0, 200.0], [], [50.0]],
            "ms2_normalized_intensities": [[1.0, 0.5], [], [1.0]],
        }
    )
    peaks = flatten(frame)
    assert peaks.offsets.tolist() == [0, 2, 2, 3]
    assert peaks.mz.tolist() == [100.0, 200.0, 50.0]


def test_instrument_families() -> None:
    names = [
        "timsTOF",
        "Maxis II HD Q-TOF Bruker",
        "LC-ESI-QTOF",
        "ESI-QFT",
        "Orbitrap",
        "Linear Ion Trap",
        "QqQ",
        None,
        "nan",
    ]
    families = (
        pl.DataFrame({"instrument_type": names})
        .select(family_expr("instrument_type").alias("family"))["family"]
        .to_list()
    )
    assert families == [
        "timsTOF",
        "bruker_tof",
        "tof",
        "orbitrap",
        "orbitrap",
        "low_res",
        "low_res",
        "unknown",
        "unknown",
    ]


def test_take_peaks_keeps_the_chosen_spectra_in_the_given_order() -> None:
    peaks = peaks_of([(10.0, 1.0)], [(20.0, 1.0), (21.0, 0.5)], [(30.0, 1.0)])
    taken = take_peaks(peaks, np.array([2, 1]))
    assert taken.offsets.tolist() == [0, 1, 3]
    assert taken.mz.tolist() == [30.0, 20.0, 21.0]


def test_concat_peaks_puts_the_second_spectra_after_the_first() -> None:
    joined = concat_peaks(peaks_of([(10.0, 1.0)]), peaks_of([(20.0, 1.0), (21.0, 0.5)]))
    assert joined.offsets.tolist() == [0, 1, 3]
    assert joined.spectrum(1)[0].tolist() == [20.0, 21.0]
