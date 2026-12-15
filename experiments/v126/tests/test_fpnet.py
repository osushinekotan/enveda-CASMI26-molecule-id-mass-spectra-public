import numpy as np
import polars as pl
import pytest
import torch

from experiments.v126.config import Config
from experiments.v126.forward import Targets, make_conditions
from experiments.v126.fpnet import (
    FingerprintModel,
    bit_loss,
    bit_prior,
    kind_slices,
    lift_columns,
    lift_table,
    soft_tanimoto,
    unpack_bits,
)


def small_inputs() -> tuple[Targets, object]:
    frame = pl.DataFrame(
        {
            "adduct": ["[M+H]+", "[M-H]-"],
            "mode": ["positive", "negative"],
            "family": ["timsTOF", "orbitrap"],
            "precursor_mz": [300.0, 200.0],
            "ce": [20.0, None],
        }
    )
    targets = Targets(
        torch.tensor([0, 2, 3]),
        torch.tensor([100.0, 150.0, 60.0]),
        torch.tensor([0.5, 0.5, 1.0]),
    )
    return targets, make_conditions(frame, "cpu")


def test_kind_slices_follow_the_order_of_the_kinds() -> None:
    slices = kind_slices(("maccs", "morgan"))
    assert slices == {"maccs": slice(0, 168), "morgan": slice(168, 2216)}


def test_unpack_bits_reads_the_low_bit_first() -> None:
    assert unpack_bits(torch.tensor([[0b00000101]], dtype=torch.uint8)).tolist() == [
        [1, 0, 1, 0, 0, 0, 0, 0]
    ]


def test_bit_loss_counts_each_kind_equally() -> None:
    slices = {"a": slice(0, 1), "b": slice(1, 4)}
    logits = torch.tensor([[0.0, 100.0, 100.0, 100.0]])
    bits = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    # b は当たっているので損失 0。a の 1 ビットが全部のビットの平均より重く数えられる
    assert bit_loss(logits, bits, slices).item() == pytest.approx(np.log(2) / 2)


def test_the_model_can_learn_the_bits_of_a_spectrum() -> None:
    cfg = Config(fp_dim=32, fp_blocks=1, fp_dropout=0.0)
    targets, conditions = small_inputs()
    model = FingerprintModel(cfg, 8)
    bits = torch.tensor([[1.0, 0, 0, 1, 0, 0, 0, 0], [0, 1.0, 0, 0, 0, 1, 0, 0]])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    rows = torch.tensor([0, 1])
    for _ in range(50):
        loss = bit_loss(model(targets, conditions, rows), bits, {"x": slice(0, 8)})
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    logits = model(targets, conditions, rows)
    assert soft_tanimoto(logits.sigmoid(), bits).min().item() > 0.9


def test_bit_prior_is_the_log_odds_of_the_training_spectra() -> None:
    packed = np.array([[0b01], [0b11]], dtype=np.uint8)
    prior = bit_prior(packed, np.array([0, 0, 0, 1]))
    assert prior[0] == pytest.approx(np.log(1e-6 / (1 - 1e-6)) * 0 + 13.8155, abs=1e-3)
    assert prior[1] == pytest.approx(np.log(0.25 / 0.75))


def test_lift_removes_what_the_prior_already_explains() -> None:
    # 2 番のビットは予測の logit が prior と同じで、スペクトルの証拠がない
    per_spectrum = np.array([[2.0, -1.0, 1.0], [4.0, -3.0, 1.0]])
    prior = np.array([0.0, 0.0, 1.0])
    bits = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]])
    out = lift_columns(per_spectrum, prior, bits, np.array([0, 0, 1]))
    assert out["lift"].tolist() == [3.0, -2.0, 0.0]
    assert out["lift_pos"].tolist() == [3.0, 0.0, 0.0]
    assert out["lift_neg"].tolist() == [0.0, -2.0, 0.0]
    assert out["lift_spec_max"].tolist() == [4.0, -1.0, 0.0]
    assert out["lift_spec_min"].tolist() == [2.0, -3.0, 0.0]
    assert out["q_recall"][2] == pytest.approx(0.5)
    assert out["q_entropy"][0] == out["q_entropy"][2]


def test_lift_table_gives_one_row_per_candidate_of_each_question() -> None:
    items = pl.DataFrame(
        {"question": [3, 5], "rows": [[10, 11], [11]], "candidates": [[0, 2], [1]]}
    )
    logits = np.array([[1.0] * 8, [3.0] * 8], dtype=np.float32)
    packed = np.array([[0b1], [0b11], [0b111]], dtype=np.uint8)
    out = lift_table(
        items,
        logits,
        np.array([10, 11]),
        np.zeros(8, dtype=np.float32),
        packed,
        np.array([0, 0, 0]),
        {"morgan": slice(0, 8)},
        n_jobs=1,
    )
    assert out["question"].to_list() == [3, 3, 5]
    assert out["pool_index"].to_list() == [0, 2, 1]
    # 問い 3 はスペクトルの logit を平均して 2、問い 5 は 3
    assert out["fp_morgan_lift"].to_list() == [2.0, 6.0, 6.0]
