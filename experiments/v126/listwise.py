"""問いの中の候補どうしを注意で見比べて点を付ける NN。損失は候補の softmax の交差エントロピー。"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config

MAX_BATCH = 64
# 1 バッチの注意の計算量の上限（問いの数 × 一番大きい問いの候補の数の 2 乗）
MAX_COST = 12_000_000


class Listwise(nn.Module):
    def __init__(self, n_features: int, cfg: Config) -> None:
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(n_features, cfg.listwise_dim),
            nn.GELU(),
            nn.Linear(cfg.listwise_dim, cfg.listwise_dim),
        )
        layer = nn.TransformerEncoderLayer(
            cfg.listwise_dim,
            cfg.listwise_heads,
            cfg.listwise_dim * 2,
            cfg.listwise_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, cfg.listwise_layers, enable_nested_tensor=False
        )
        self.score = nn.Linear(cfg.listwise_dim, 1)

    def forward(self, x: Tensor, padding: Tensor) -> Tensor:
        return self.score(
            self.encoder(self.embed(x), src_key_padding_mask=padding)
        ).squeeze(-1)


@dataclass(frozen=True)
class Lists:
    """問いごとに行を区切った入力。offsets は行の区切り、answer は問いの中の正解の位置（なければ -1）。"""

    features: np.ndarray
    offsets: np.ndarray
    answer: np.ndarray
    weight: np.ndarray


def make_lists(
    features: np.ndarray,
    question: np.ndarray,
    label: np.ndarray,
    weights: dict[int, float],
) -> Lists:
    """question の順に並んだ行から Lists を作る。"""
    starts = np.flatnonzero(np.r_[True, question[1:] != question[:-1]])
    offsets = np.r_[starts, len(question)]
    answer = np.full(len(starts), -1, dtype=np.int64)
    positions = np.flatnonzero(label)
    group = np.searchsorted(starts, positions, side="right") - 1
    answer[group] = positions - starts[group]
    return Lists(
        features,
        offsets,
        answer,
        np.array([weights[int(item)] for item in question[starts]], dtype=np.float32),
    )


def batches(lengths: np.ndarray, order: np.ndarray) -> Iterator[np.ndarray]:
    """order の順に、計算量の上限を超えないように問いを束ねる。"""
    current: list[int] = []
    largest = 0
    for index in order:
        size = int(lengths[index])
        if current and (
            len(current) >= MAX_BATCH
            or (len(current) + 1) * max(largest, size) ** 2 > MAX_COST
        ):
            yield np.array(current)
            current, largest = [], 0
        current.append(int(index))
        largest = max(largest, size)
    if current:
        yield np.array(current)


def collate(lists: Lists, chosen: np.ndarray, device: str) -> tuple[Tensor, Tensor]:
    lengths = lists.offsets[chosen + 1] - lists.offsets[chosen]
    x = torch.zeros(
        (len(chosen), int(lengths.max()), lists.features.shape[1]), dtype=torch.float32
    )
    padding = torch.ones((len(chosen), int(lengths.max())), dtype=torch.bool)
    for i, (index, size) in enumerate(zip(chosen, lengths, strict=True)):
        x[i, :size] = torch.from_numpy(
            lists.features[lists.offsets[index] : lists.offsets[index] + size]
        )
        padding[i, :size] = False
    return x.to(device), padding.to(device)


def shuffled_by_size(lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """無作為に塊に分け、塊の中を大きさの順に並べる。似た大きさの問いを束ねて、詰め物の無駄を減らす。"""
    order = rng.permutation(len(lengths))
    chunks = [
        chunk[np.argsort(lengths[chunk])]
        for chunk in np.array_split(order, max(1, len(order) // (MAX_BATCH * 8)))
    ]
    return np.concatenate(chunks)


@torch.no_grad()
def predict(model: Listwise, lists: Lists, device: str) -> np.ndarray:
    model.eval()
    lengths = np.diff(lists.offsets)
    out = np.zeros(len(lists.features), dtype=np.float32)
    for chosen in batches(lengths, np.argsort(lengths)):
        x, padding = collate(lists, chosen, device)
        scores = model(x, padding).cpu().numpy()
        for i, index in enumerate(chosen):
            out[lists.offsets[index] : lists.offsets[index + 1]] = scores[
                i, : lengths[index]
            ]
    return out


def validation_mrr(scores: np.ndarray, lists: Lists) -> float:
    total = 0.0
    for index in np.flatnonzero(lists.answer >= 0):
        part = scores[lists.offsets[index] : lists.offsets[index + 1]]
        rank = int((part > part[lists.answer[index]]).sum()) + 1
        total += (1.0 / rank if rank <= 25 else 0.0) * float(lists.weight[index])
    return total / float(lists.weight[lists.answer >= 0].sum())


def fit_listwise(
    train: Lists, valid: Lists, cfg: Config, seed: int, device: str = "cuda"
) -> Listwise:
    """検証の問いの MRR で早く止める。一番よかったときの重みを返す。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Listwise(train.features.shape[1], cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.listwise_learning_rate)
    usable = np.flatnonzero(train.answer >= 0)
    lengths = np.diff(train.offsets)[usable]
    best_score, best_state, waited = -1.0, None, 0
    for epoch in range(cfg.listwise_epochs):
        model.train()
        for positions in batches(lengths, shuffled_by_size(lengths, rng)):
            chosen = usable[positions]
            x, padding = collate(train, chosen, device)
            scores = model(x, padding).masked_fill(padding, float("-inf"))
            target = torch.from_numpy(train.answer[chosen]).to(device)
            weight = torch.from_numpy(train.weight[chosen]).to(device)
            loss = (
                F.cross_entropy(scores, target, reduction="none") * weight
            ).sum() / weight.sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = validation_mrr(predict(model, valid, device), valid)
        print(f"  epoch {epoch} valid mrr {score:.4f}", flush=True)
        if score > best_score:
            best_score, best_state, waited = (
                score,
                {name: value.clone() for name, value in model.state_dict().items()},
                0,
            )
        else:
            waited += 1
            if waited >= cfg.listwise_patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model
