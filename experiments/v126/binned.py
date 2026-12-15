"""0.1 Da 刻みの順方向モデル。候補の Morgan 指紋と測定条件から、m/z の並びと precursor からの抜けの並びの強度を出し、問いのスペクトルと比べる。

断片ごとの順方向モデル（forward.py）とは別の作りで、構造を断片に切らずに分子全体の指紋から予測する。旧版の v009（0.1 Da の順方向モデル）と v045（その予測の比べ方の列）の考え方を、作り直しのコードで書いた。
NOTE: 偽候補と比べる学習ではないので「train の構造らしさ」で点を上げる道はないが、学習で見た構造のスペクトルを覚える丸暗記は起きうる（v058）。学習から外した分子の当たりを、測定条件ごとの平均のスペクトルと並べて見る
"""

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn

from .config import Config
from .fingerprints import read_fingerprints
from .forward import (
    Conditions,
    Targets,
    feed_forward,
    learning_rate_factor,
    make_conditions,
    mixed_precision,
    target_peaks,
)
from .fpnet import CONDITION_COLUMNS, training_split, unpack_bits
from .library import ADDUCT_CODE
from .spectra import read_meta, read_peaks

BIN = 0.1
# 1,500 Da まで。train の precursor の 99.9% はこの内側
N_BINS = 15_000
PREDICT_BATCH = 4096
# 学習の途中で当たりを測る、学習から外したスペクトルの数
CHECK_SAMPLE = 4096
COLUMNS = ("fb_cos_mean", "fb_cos_max", "fb_mz_mean", "fb_loss_mean", "fb_entropy_mean")


class BinnedModel(nn.Module):
    """指紋を線形で埋め込み、測定条件の埋め込みを足して、残差の全結合の塊を通し、m/z と抜けの 2 つの頭で bin の logit を出す。"""

    def __init__(self, cfg: Config, n_bits: int) -> None:
        super().__init__()
        dim = cfg.fb_dim
        self.structure = nn.Linear(n_bits, dim)
        self.adduct = nn.Embedding(len(ADDUCT_CODE) + 1, dim)
        self.negative = nn.Embedding(2, dim)
        self.instrument = nn.Embedding(2, dim)
        self.numeric = nn.Linear(3, dim)
        self.blocks = nn.ModuleList(
            feed_forward(dim, cfg.fb_dropout) for _ in range(cfg.fb_blocks)
        )
        self.norm = nn.LayerNorm(dim)
        self.mz_head = nn.Linear(dim, N_BINS)
        self.loss_head = nn.Linear(dim, N_BINS)

    def forward(self, bits: Tensor, condition: Conditions) -> tuple[Tensor, Tensor]:
        """組ごとの、m/z の並びと抜けの並びの logit（float32）。

        NOTE: bin が 1.5 万あるので、softmax と cosine を bfloat16 で取ると小さい確率が潰れる。autocast は塊の中だけにする
        """
        h = (
            self.structure(bits)
            + self.adduct(condition.adduct)
            + self.negative(condition.negative)
            + self.instrument(condition.instrument)
            + self.numeric(condition.numeric)
        )
        with mixed_precision():
            for block in self.blocks:
                h = h + block(h)
        h = self.norm(h.float())
        return self.mz_head(h), self.loss_head(h)


def bin_masks(precursor: Tensor, margin: float) -> tuple[Tensor, Tensor]:
    """組ごとの、予測に使える bin。m/z は precursor − margin より下、抜けは margin より上で precursor より下（target_peaks と同じ範囲）。"""
    index = torch.arange(N_BINS, device=precursor.device)
    mz = index[None, :] < torch.floor((precursor[:, None] - margin) / BIN)
    loss = (index[None, :] >= math.ceil(margin / BIN)) & (
        index[None, :] < torch.floor(precursor[:, None] / BIN)
    )
    return mz, loss


def binned_peaks(
    owner: Tensor, mz: Tensor, share: Tensor, precursor: Tensor
) -> tuple[tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]:
    """問いのピークを、組ごとの bin にまとめる。m/z の並びと抜けの並びの（組、bin、強度の割合）。

    同じ bin に入るピークの割合は足す。並びの外に出るピークは捨てる。
    """
    out = []
    for value in (mz, precursor[owner] - mz):
        index = torch.floor(value / BIN).long()
        keep = (index >= 0) & (index < N_BINS)
        key = owner[keep] * N_BINS + index[keep]
        unique, inverse = torch.unique(key, return_inverse=True)
        total = torch.zeros(len(unique), device=share.device).index_add_(
            0, inverse, share[keep].float()
        )
        out.append((unique // N_BINS, unique % N_BINS, total))
    return out[0], out[1]


def side_values(
    logits: Tensor, mask: Tensor, peaks: tuple[Tensor, Tensor, Tensor]
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """1 つの並びの、組ごとの（予測と問いの内積、予測の長さの 2 乗、問いの長さの 2 乗、エントロピーの似かた）。

    予測は使える bin の softmax で、問いは強度の割合の平方根。エントロピーの似かたは強度の空間（予測の確率の 2 乗を足して 1 にしたもの）で取る。
    """
    pair, index, share = peaks
    # NOTE: 使える bin の外のピーク（precursor の上に残った雑音など）は予測できないので数えない
    usable = mask[pair, index]
    pair, index, share = pair[usable], index[usable], share[usable]
    # NOTE: −inf で埋めると、使える bin のない組で softmax が NaN になり、逆伝播で重みに NaN が入る。有限の値で埋めて、外の bin は 0 にする
    probability = torch.softmax(logits.masked_fill(~mask, -1e9), dim=1) * mask
    n = len(logits)
    target = share.sqrt()
    dot = torch.zeros(n, device=logits.device).index_add_(
        0, pair, target * probability[pair, index]
    )
    predicted = (probability**2).sum(1)
    observed = torch.zeros(n, device=logits.device).index_add_(0, pair, share)
    # 強度の空間の予測 q と、問いの割合を足して 1 にした s の Jensen-Shannon の似かた（1 − JS / ln 2）
    q = probability**2 / predicted.clamp(min=1e-30)[:, None]
    s = share / observed.clamp(min=1e-30)[pair]
    half = q / 2
    entropy_q = -torch.special.xlogy(q, q).sum(1)
    mixed = -torch.special.xlogy(half, half).sum(1)
    at = q[pair, index]
    middle = (at + s) / 2
    correction = torch.special.xlogy(at / 2, at / 2) - torch.special.xlogy(
        middle, middle
    )
    mixed = mixed.index_add(0, pair, correction)
    entropy_s = torch.zeros(n, device=logits.device).index_add_(
        0, pair, -torch.special.xlogy(s, s)
    )
    divergence = mixed - (entropy_q + entropy_s) / 2
    similarity = 1 - divergence / math.log(2)
    return dot, predicted, observed, similarity


def compare_pairs(
    model: BinnedModel,
    bits: Tensor,
    condition: Conditions,
    owner: Tensor,
    mz: Tensor,
    share: Tensor,
    margin: float,
) -> dict[str, Tensor]:
    """組ごとの cosine（m/z、抜け、2 つをつないだ並び）とエントロピーの似かた（m/z）。問いのピークのない並びの値は nan。"""
    precursor = condition.numeric[:, 0].double() * 1000
    mz_logits, loss_logits = model(bits, condition)
    mz_mask, loss_mask = bin_masks(precursor, margin)
    mz_peaks, loss_peaks = binned_peaks(owner, mz, share, precursor)
    mz_dot, mz_pred, mz_obs, entropy = side_values(mz_logits, mz_mask, mz_peaks)
    loss_dot, loss_pred, loss_obs, _ = side_values(loss_logits, loss_mask, loss_peaks)

    def cosine(dot: Tensor, predicted: Tensor, observed: Tensor) -> Tensor:
        # NOTE: 平方根の前で下限を切る。後で切ると、問いのピークがない組で sqrt(0) の勾配が無限になり、where で外しても NaN が残る
        value = dot / (predicted * observed).clamp(min=1e-30).sqrt()
        return torch.where(observed > 0, value, torch.nan)

    return {
        "mz": cosine(mz_dot, mz_pred, mz_obs),
        "loss": cosine(loss_dot, loss_pred, loss_obs),
        "cos": cosine(mz_dot + loss_dot, mz_pred + loss_pred, mz_obs + loss_obs),
        "entropy": torch.where(mz_obs > 0, entropy, torch.nan),
    }


def training_loss(values: dict[str, Tensor]) -> Tensor:
    """m/z の側と抜けの側の (1 − cosine) の和。片側にピークがないスペクトルは、その側の平均から外す。"""
    mz, loss = values["mz"], values["loss"]
    return (1 - mz[~torch.isnan(mz)]).mean() + (1 - loss[~torch.isnan(loss)]).mean()


def molecule_rows(meta: pl.DataFrame, pool: pl.DataFrame) -> np.ndarray:
    """スペクトルごとの、候補の表の構造の行。表にない構造は −1。"""
    index = (
        pool.select("key")
        .with_row_index("pool_index")
        .with_columns(pl.col("pool_index").cast(pl.Int64))
    )
    return (
        meta.select("key")
        .join(index, on="key", how="left", maintain_order="left")["pool_index"]
        .fill_null(-1)
        .to_numpy()
    )


@torch.no_grad()
def mean_cosines(
    model: BinnedModel,
    targets: Targets,
    conditions: Conditions,
    packed: Tensor,
    structure: Tensor,
    rows: Tensor,
    margin: float,
) -> dict[str, float]:
    """スペクトル rows を、その分子の構造から予測したときの cosine（つないだ並び）と m/z の側の cosine の平均。"""
    model.eval()
    values: dict[str, list[Tensor]] = {"cos": [], "mz": []}
    for start in range(0, len(rows), PREDICT_BATCH):
        part = rows[start : start + PREDICT_BATCH]
        owner, mz, share = targets.take(part)
        out = compare_pairs(
            model,
            unpack_bits(packed[structure[part]]),
            conditions.take(part),
            owner,
            mz,
            share,
            margin,
        )
        for name, parts in values.items():
            parts.append(out[name])
    model.train()
    return {
        name: float(torch.nanmean(torch.cat(v)).item()) for name, v in values.items()
    }


def train_binned(
    cfg: Config,
    table: pl.DataFrame,
    pool: pl.DataFrame,
    folder: Path,
    fold: int,
    device: str = "cuda",
) -> None:
    """fold の問いの分子のスペクトルを全部外して学ぶ。最後の重みを残す。

    NOTE: 学習から外した分子の当たりで重みを選ぶと、その分だけ CV が甘くなるので、当たりは見るだけにする
    """
    meta = read_meta()
    structure_of = molecule_rows(meta, pool)
    target = target_peaks(
        read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
    )
    questions = table.filter(pl.col("fold") == fold)
    train_rows, valid_rows = training_split(cfg, meta, questions, target)
    train_rows = train_rows[structure_of[train_rows] >= 0]
    valid_rows = valid_rows[structure_of[valid_rows] >= 0]
    hidden = questions.filter(pl.col("mode") == "class2")
    hidden_rows = np.array(hidden["rows"].explode().to_list())
    rng = np.random.default_rng(cfg.seed)
    checks = {
        "train": rng.permutation(train_rows)[:CHECK_SAMPLE],
        "valid": rng.permutation(valid_rows)[:CHECK_SAMPLE],
        "hidden": rng.permutation(hidden_rows[structure_of[hidden_rows] >= 0])[
            :CHECK_SAMPLE
        ],
    }
    print(
        f"fold {fold}: training spectra {len(train_rows)}, valid {len(valid_rows)}, hidden molecules {questions['key'].n_unique()}",
        flush=True,
    )
    targets = Targets(
        torch.from_numpy(target.offsets).to(device),
        torch.from_numpy(target.mz).to(device),
        torch.from_numpy(target.intensity).to(device),
    )
    conditions = make_conditions(meta.select(CONDITION_COLUMNS), device)
    packed = torch.from_numpy(read_fingerprints(("morgan",))).to(device)
    structure = torch.from_numpy(structure_of).long().to(device)
    torch.manual_seed(cfg.seed)
    model = BinnedModel(cfg, packed.shape[1] * 8).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.fb_learning_rate, weight_decay=cfg.fb_weight_decay
    )
    pick = torch.from_numpy(train_rows).long().to(device)
    check_rows = {
        name: torch.from_numpy(rows).long().to(device) for name, rows in checks.items()
    }
    history, window = [], []
    out = folder / "fb" / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    for step in range(cfg.fb_steps):
        for group in optimizer.param_groups:
            group["lr"] = cfg.fb_learning_rate * learning_rate_factor(
                step, cfg.fb_warmup, cfg.fb_steps
            )
        rows = pick[torch.randint(len(pick), (cfg.fb_batch_size,), device=device)]
        owner, mz, share = targets.take(rows)
        values = compare_pairs(
            model,
            unpack_bits(packed[structure[rows]]),
            conditions.take(rows),
            owner,
            mz,
            share,
            cfg.precursor_margin,
        )
        loss = training_loss(values)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        window.append(loss.item())
        if (step + 1) % cfg.fb_eval_every == 0 or step + 1 == cfg.fb_steps:
            record: dict[str, float | int] = {
                "step": step + 1,
                "loss": float(np.mean(window)),
            }
            for name, rows_of in check_rows.items():
                for key, value in mean_cosines(
                    model,
                    targets,
                    conditions,
                    packed,
                    structure,
                    rows_of,
                    cfg.precursor_margin,
                ).items():
                    record[f"{name}_{key}"] = value
            record["gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
            history.append(record)
            window = []
            print(
                json.dumps(
                    {
                        k: round(v, 4) if isinstance(v, float) else v
                        for k, v in record.items()
                    }
                ),
                flush=True,
            )
    torch.save(model.state_dict(), out / "model.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1))


def load_binned(cfg: Config, path: Path, n_bits: int, device: str) -> BinnedModel:
    model = BinnedModel(cfg, n_bits).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


@torch.no_grad()
def binned_table(
    model: BinnedModel,
    targets: Targets,
    conditions: Conditions,
    items: pl.DataFrame,
    packed: np.ndarray,
    margin: float,
    device: str,
) -> pl.DataFrame:
    """問いごと、候補ごとの列の表。items は question、rows（スペクトルの行）、candidates（packed の行）を持つ。

    組（スペクトル、候補）ごとに予測して比べ、問いのスペクトルの間で平均と最大にまとめる。
    """
    model.eval()
    jobs = items.select("question", "rows", "candidates")
    questions = jobs["question"].to_numpy()
    # NOTE: list.len() は uint32 で、累積和を 0 とつなぐと float64 に上がり、索引に使えなくなる
    sizes = jobs["candidates"].list.len().to_numpy().astype(np.int64)
    spectra = jobs["rows"].list.len().to_numpy().astype(np.int64)
    candidates = np.concatenate(jobs["candidates"].to_list()).astype(np.int64)
    item_start = np.r_[0, np.cumsum(sizes)]
    # 組は問いごとに、スペクトル × 候補の順に並べる
    pair_item = np.concatenate(
        [
            np.tile(np.arange(item_start[i], item_start[i + 1]), spectra[i])
            for i in range(len(sizes))
        ]
    )
    pair_row = np.concatenate(
        [
            np.repeat(np.array(rows), size)
            for rows, size in zip(jobs["rows"].to_list(), sizes, strict=True)
        ]
    ).astype(np.int64)
    n_items = len(candidates)
    sums = {
        name: torch.zeros(n_items, device=device)
        for name in ("cos", "mz", "loss", "entropy")
    }
    counts = {name: torch.zeros(n_items, device=device) for name in sums}
    best = torch.full((n_items,), -torch.inf, device=device)
    packed_device = torch.from_numpy(packed).to(device)
    candidate_device = torch.from_numpy(candidates).to(device)
    for start in range(0, len(pair_row), PREDICT_BATCH):
        rows = torch.from_numpy(pair_row[start : start + PREDICT_BATCH]).to(device)
        item = torch.from_numpy(pair_item[start : start + PREDICT_BATCH]).to(device)
        owner, mz, share = targets.take(rows)
        values = compare_pairs(
            model,
            unpack_bits(packed_device[candidate_device[item]]),
            conditions.take(rows),
            owner,
            mz,
            share,
            margin,
        )
        for name, total in sums.items():
            known = ~torch.isnan(values[name])
            total.index_add_(0, item[known], values[name][known])
            counts[name].index_add_(0, item[known], known[known].float())
        cos = values["cos"]
        known = ~torch.isnan(cos)
        best.scatter_reduce_(0, item[known], cos[known], "amax")
    mean = {name: (sums[name] / counts[name]).cpu().numpy() for name in sums}
    return pl.DataFrame(
        {
            "question": np.repeat(questions, sizes),
            "pool_index": candidates,
            "fb_cos_mean": mean["cos"],
            "fb_cos_max": torch.where(torch.isinf(best), torch.nan, best).cpu().numpy(),
            "fb_mz_mean": mean["mz"],
            "fb_loss_mean": mean["loss"],
            "fb_entropy_mean": mean["entropy"],
        }
    ).sort("question", "pool_index")
