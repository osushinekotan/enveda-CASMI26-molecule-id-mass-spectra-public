import numpy as np
import polars as pl
import pytest

from experiments.v126 import questions
from experiments.v126.config import Config
from experiments.v126.questions import (
    build_questions,
    find_copies,
    fold_of,
    stable_hash,
    with_windows,
)
from experiments.v126.spectra import Peaks


def peaks_of(*spectra: list[tuple[float, float]]) -> Peaks:
    offsets = np.r_[0, np.cumsum([len(item) for item in spectra])]
    flat = [peak for item in spectra for peak in item]
    return Peaks(
        offsets,
        np.array([p[0] for p in flat], dtype=np.float32),
        np.array([p[1] for p in flat], dtype=np.float32),
    )


MAIN = [(100.0, 1.0), (150.0, 0.5), (200.0, 0.3), (250.0, 0.2)]


def test_find_copies_marks_only_nearly_identical_measurements() -> None:
    copy = [(m + 0.0002, i) for m, i in MAIN]
    other = [(m + 0.002, i) for m, i in MAIN]
    peaks = peaks_of(MAIN, copy, other)
    assert find_copies(peaks, np.array([0]), np.array([1, 2])).tolist() == [True, False]


def test_np_examples_all_fall_in_fold_zero_and_hash_is_stable() -> None:
    assert fold_of("ANYKEYABCDEFGH", "np", 5) == 0
    assert stable_hash("abc") == stable_hash("abc")


def toy_meta() -> pl.DataFrame:
    # A: np-examples と gnps にある。B: 図鑑 1 つで DB にある。C: 2 つの図鑑にあるが DB にない
    rows = [
        ("A", "enveda-np-examples", "timsTOF"),
        ("A", "gnps", "tof"),
        ("B", "gnps", "tof"),
        ("C", "riken", "tof"),
        ("C", "mona", "orbitrap"),
    ]
    return pl.DataFrame(
        {
            "row": list(range(len(rows))),
            "key": [item[0] for item in rows],
            "lib": [item[1] for item in rows],
            "family": [item[2] for item in rows],
            "smiles": ["CCO" if item[0] == "A" else "CCN" for item in rows],
            "adduct": ["[M+H]+"] * len(rows),
            "error_ppm": [1.0] * len(rows),
            "n_peaks": [10] * len(rows),
            "precursor_mz": [101.0, 101.0, 201.0, 301.0, 301.0],
        }
    )


def test_each_mode_hides_the_right_spectra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        questions,
        "near_coconut_table",
        lambda pool, only: pl.DataFrame(
            {"key": [], "nn_coconut": []},
            schema={"key": pl.String, "nn_coconut": pl.Float64},
        ),
    )
    pool = pl.DataFrame(
        {
            "key": ["A", "B", "C"],
            "in_coconut": [True, True, False],
            "in_lite": [False, False, False],
            "smiles": ["CCO", "CCN", "CCC"],
        }
    )
    peaks = peaks_of(
        MAIN,
        [(120.0, 1.0)] * 1 + [(130.0, 0.5), (140.0, 0.3), (160.0, 0.2)],
        MAIN,
        MAIN,
        [(120.0, 1.0), (130.0, 0.5), (140.0, 0.3), (160.0, 0.2)],
    )
    table = build_questions(Config(), toy_meta(), peaks, pool, np.array([1]), n_jobs=1)
    found = {
        (key, mode): (box, hide)
        for key, mode, box, hide in table.select(
            "key", "mode", "box", "hide_rows"
        ).iter_rows()
    }
    assert found[("A", "class1")] == ("np", [0])
    assert found[("A", "class2")] == ("np", [0, 1])
    assert found[("B", "class2")] == ("one", [2])
    assert ("B", "class1") not in found
    # C は DB にないので class2 にはならず、TOF の図鑑を問いにして、もう一方の図鑑を残す
    assert found[("C", "class1")] == ("lib", [3])
    assert ("C", "class2") not in found
    assert table.filter(pl.col("key") == "A")["fold"].to_list() == [0, 0]


def test_with_windows_finds_the_answer_in_mass_order() -> None:
    pool = pl.DataFrame({"key": ["A", "B", "C"], "mass": [100.0, 100.0005, 200.0]})
    table = pl.DataFrame({"key": ["B", "D"], "mass": [100.0004, 300.0]})
    out = with_windows(table, pool, Config())
    assert out["lo"].to_list() == [0, 3]
    assert out["hi"].to_list() == [2, 3]
    assert out["pool_index"].to_list() == [1, None]
