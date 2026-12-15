import numpy as np
import polars as pl
import pytest
import torch

from experiments.v126.config import Config
from experiments.v126.forward import Targets, make_conditions
from experiments.v126.fznet import (
    Source,
    SpectrumTransformer,
    contrast,
    fz_columns,
    jitter,
    make_negatives,
    make_peers,
    merge_partners,
)


def small_source(peaks: int) -> Source:
    frame = pl.DataFrame(
        {
            "adduct": ["[M+H]+", "[M-H]-"],
            "mode": ["positive", "negative"],
            "family": ["timsTOF", "orbitrap"],
            "precursor_mz": [300.0, 200.0],
            "ce": [20.0, None],
        }
    )
    return Source(
        Targets(
            torch.tensor([0, 3, 4]),
            torch.tensor([100.0, 150.0, 200.0, 60.0], dtype=torch.float64),
            torch.tensor([0.2, 0.5, 0.3, 1.0]),
        ),
        make_conditions(frame, "cpu"),
        torch.tensor([300.0, 200.0], dtype=torch.float64),
        peaks,
    )


def test_take_keeps_the_strongest_peaks_of_each_spectrum() -> None:
    batch = small_source(2).take(torch.tensor([0, 1]))
    assert batch.mz.tolist() == [[150.0, 200.0], [60.0, 0.0]]
    assert batch.share.flatten().tolist() == pytest.approx([0.5, 0.3, 1.0, 0.0])


def test_jitter_keeps_the_strongest_peak_and_the_empty_slots() -> None:
    cfg = Config(fz_peak_dropout=1.0)
    batch = small_source(3).take(torch.tensor([0, 1] * 50))
    shaken = jitter(cfg, batch)
    assert (shaken.share[:, 0] > 0).all()
    assert (shaken.share[1::2, 1:] == 0).all()


def test_negatives_are_drawn_near_the_mass_from_the_training_structures_only() -> None:
    negatives = make_negatives(np.array([5, 3, 3, 9]), np.arange(10.0), "cpu")
    drawn = negatives.draw(torch.tensor([5.0]), 200, 1)
    assert set(drawn.flatten().tolist()) == {3, 5}


def test_contrast_ignores_negatives_with_the_same_bits_as_the_answer() -> None:
    packed = torch.tensor([[0b01], [0b01], [0b10]], dtype=torch.uint8)
    logits = torch.zeros(1, 8)
    rank, _, hit = contrast(logits, packed, torch.tensor([0]), torch.tensor([[1]]))
    assert rank.item() == pytest.approx(0.0)
    assert hit.tolist() == [True]
    # 違うビットの偽候補と同じ点なら、2 つに 1 つの確率になる
    rank, _, _ = contrast(logits, packed, torch.tensor([0]), torch.tensor([[1, 2]]))
    assert rank.item() == pytest.approx(np.log(2))


def test_merge_partners_add_only_other_spectra_of_the_same_structure() -> None:
    peers = make_peers(np.array([10, 11, 12, 13]), np.array([7, 7, 8, 9]), "cpu")
    extra, owner, count = merge_partners(peers, torch.tensor([0, 1, 2, 3]), 1.0, 4)
    assert count.tolist() == [2, 2, 1, 1]
    assert owner.tolist() == [0, 1]
    assert extra.tolist() == [11, 10]


def test_the_model_learns_to_put_the_answer_first() -> None:
    cfg = Config(
        fz_dim=16, fz_layers=1, fz_heads=2, fz_blocks=1, fz_dropout=0.0, fz_peaks=4
    )
    source = small_source(cfg.fz_peaks)
    packed = torch.tensor([[0b0011], [0b1100]], dtype=torch.uint8)
    torch.manual_seed(0)
    model = SpectrumTransformer(cfg, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    rows = torch.tensor([0, 1])
    positive, negative = torch.tensor([0, 1]), torch.tensor([[1], [0]])
    for _ in range(100):
        rank, _, _ = contrast(
            model.decode(model.embed(source.take(rows))), packed, positive, negative
        )
        optimizer.zero_grad()
        rank.backward()
        optimizer.step()
    _, _, hit = contrast(
        model.decode(model.embed(source.take(rows))), packed, positive, negative
    )
    assert hit.tolist() == [True, True]


def test_fz_columns_compare_the_merged_and_each_spectrum() -> None:
    columns = fz_columns(
        np.array([2.0, -1.0]),
        np.array([[1.0, 0.0], [0.0, 3.0]]),
        np.array([[1.0, 0.0], [1.0, 1.0]]),
    )
    assert columns["fz_score"].tolist() == [2.0, 1.0]
    assert columns["fz_score_mean"].tolist() == [2.0, 0.5]
    assert columns["fz_spec_max"].tolist() == [1.0, 3.0]
    assert columns["fz_spec_min"].tolist() == [0.0, 1.0]
