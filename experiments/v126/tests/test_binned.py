import math

import pytest
import torch

from experiments.v126.binned import BIN, N_BINS, bin_masks, binned_peaks, side_values


def test_masks_keep_the_bins_below_the_precursor_margin_and_the_losses_above_it() -> (
    None
):
    mz, loss = bin_masks(torch.tensor([100.0], dtype=torch.float64), 1.6)
    assert mz[0].sum() == math.floor((100.0 - 1.6) / BIN)
    assert not loss[0, : math.ceil(1.6 / BIN)].any()
    assert loss[0].sum() == math.floor(100.0 / BIN) - math.ceil(1.6 / BIN)


def test_peaks_in_the_same_bin_are_added_and_peaks_out_of_range_are_dropped() -> None:
    owner = torch.tensor([0, 0, 0, 1])
    mz = torch.tensor([50.01, 50.05, 99.0, 20.0], dtype=torch.float64)
    share = torch.tensor([0.25, 0.25, 0.5, 1.0])
    precursor = torch.tensor([100.0, 10.0], dtype=torch.float64)
    (pair, index, total), (loss_pair, _, _) = binned_peaks(owner, mz, share, precursor)
    assert pair.tolist() == [0, 0, 1]
    assert index.tolist() == [500, 990, 200]
    assert total.tolist() == pytest.approx([0.5, 0.5, 1.0])
    # 2 本目の抜けは負なので並びの外
    assert loss_pair.tolist() == [0, 0]


def test_a_prediction_proportional_to_the_square_root_of_the_peaks_scores_one() -> None:
    share = torch.tensor([0.2, 0.3, 0.5])
    index = torch.tensor([10, 20, 30])
    logits = torch.full((1, N_BINS), -50.0)
    logits[0, index] = share.sqrt().log()
    mask = torch.zeros(1, N_BINS, dtype=torch.bool)
    mask[0, :100] = True
    dot, predicted, observed, entropy = side_values(
        logits, mask, (torch.zeros(3, dtype=torch.long), index, share)
    )
    assert (dot / (predicted * observed).sqrt()).item() == pytest.approx(1.0, abs=1e-4)
    assert entropy.item() == pytest.approx(1.0, abs=1e-4)


def test_a_prediction_away_from_the_peaks_scores_zero() -> None:
    share = torch.tensor([1.0])
    logits = torch.full((1, N_BINS), -50.0)
    logits[0, 40] = 0.0
    mask = torch.zeros(1, N_BINS, dtype=torch.bool)
    mask[0, :100] = True
    dot, _, _, entropy = side_values(
        logits, mask, (torch.zeros(1, dtype=torch.long), torch.tensor([10]), share)
    )
    assert dot.item() == pytest.approx(0.0, abs=1e-6)
    assert entropy.item() == pytest.approx(0.0, abs=1e-4)
