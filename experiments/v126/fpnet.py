"""指紋予測。スペクトルから、構造の分子指紋の各ビットの確率を予測し、候補の本物の指紋と比べる列を作る。

問い側は予測した確率、候補側は構造から計算した指紋を使う。分子側は学ばない。
"""

import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config
from .extlib import read_extlib
from .features import window_items
from .fingerprints import SIZES, read_fingerprints
from .forward import (
    PAIR_SPAN,
    Conditions,
    Targets,
    feed_forward,
    learning_rate_factor,
    make_conditions,
    target_peaks,
    training_rows,
)
from .library import ADDUCT_CODE
from .questions import stable_hash
from .spectra import Peaks, read_meta, read_peaks

# ピークを置く刻み（Da）
BIN = 0.1
N_BINS = int(PAIR_SPAN / BIN)
# 中性損失として数える下限（Da）
MIN_LOSS = 1.0
# 学習から外す分子の割合（1 / この数）。学習の途中の確かめに使う
VALID_SHARE = 20
PREDICT_BATCH = 4096
# 測定条件を作るのに使う列（forward.make_conditions）
CONDITION_COLUMNS = ("adduct", "mode", "family", "precursor_mz", "ce")


class FingerprintModel(nn.Module):
    """ピークの埋め込みを強度で重み付けして足し、MLP で指紋の各ビットの logit を出す。"""

    def __init__(self, cfg: Config, n_bits: int) -> None:
        super().__init__()
        dim = cfg.fp_dim
        self.peak = nn.Embedding(N_BINS, dim)
        self.loss = nn.Embedding(N_BINS, dim)
        self.adduct = nn.Embedding(len(ADDUCT_CODE) + 1, dim)
        self.negative = nn.Embedding(2, dim)
        self.instrument = nn.Embedding(2, dim)
        self.numeric = nn.Linear(3, dim)
        self.blocks = nn.ModuleList(
            feed_forward(dim, cfg.fp_dropout) for _ in range(cfg.fp_blocks)
        )
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_bits))

    def forward(self, targets: Targets, conditions: Conditions, rows: Tensor) -> Tensor:
        """スペクトル rows の各ビットの logit。"""
        owner, mz, share = targets.take(rows)
        condition = conditions.take(rows)
        weight = share.sqrt()[:, None]
        h = (
            self.adduct(condition.adduct)
            + self.negative(condition.negative)
            + self.instrument(condition.instrument)
            + self.numeric(condition.numeric)
        )
        h = h.index_add(0, owner, self.peak((mz / BIN).long()) * weight)
        lost = condition.numeric[:, 0].double()[owner] * 1000 - mz
        keep = lost >= MIN_LOSS
        h = h.index_add(
            0, owner[keep], self.loss((lost[keep] / BIN).long()) * weight[keep]
        )
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


def kind_slices(kinds: tuple[str, ...]) -> dict[str, slice]:
    """種類ごとの、横につないだビットの中の範囲。"""
    out, start = {}, 0
    for name in kinds:
        out[name] = slice(start, start + SIZES[name])
        start += SIZES[name]
    return out


def unpack_bits(packed: Tensor) -> Tensor:
    """詰めたビットを 0 と 1 の列に戻す。"""
    shifts = torch.arange(8, device=packed.device)
    return ((packed.long()[:, :, None] >> shifts) & 1).flatten(1).float()


def bit_loss(logits: Tensor, bits: Tensor, slices: dict[str, slice]) -> Tensor:
    """種類ごとのビットの BCE の平均。

    NOTE: ビットの数も ON の割合も種類で違うので、全部のビットをまとめて平均すると、ビットの多い種類に引かれる
    """
    return torch.stack(
        [
            F.binary_cross_entropy_with_logits(logits[:, part], bits[:, part])
            for part in slices.values()
        ]
    ).mean()


def soft_tanimoto(probability: Tensor, bits: Tensor) -> Tensor:
    both = (probability * bits).sum(1)
    return both / (probability.sum(1) + bits.sum(1) - both).clamp(min=1e-9)


@torch.no_grad()
def predict_logits(
    model: FingerprintModel,
    targets: Targets,
    conditions: Conditions,
    rows: np.ndarray,
    device: str,
) -> np.ndarray:
    """スペクトル rows の各ビットの logit。"""
    model.eval()
    parts = []
    for start in range(0, len(rows), PREDICT_BATCH):
        batch = torch.from_numpy(rows[start : start + PREDICT_BATCH]).long().to(device)
        parts.append(model(targets, conditions, batch).cpu().numpy())
    model.train()
    return np.concatenate(parts)


def training_split(
    cfg: Config, meta: pl.DataFrame, questions: pl.DataFrame, target: Peaks
) -> tuple[np.ndarray, np.ndarray]:
    """学習のスペクトルと、学習から外したスペクトル。"""
    rows = training_rows(
        cfg, meta, questions["key"].unique().to_list(), np.diff(target.offsets)
    )
    keys = meta["key"].to_numpy()
    held = np.array(
        [stable_hash(f"{keys[row]}/valid") % VALID_SHARE == 0 for row in rows]
    )
    return rows[~held], rows[held]


def bit_rate(packed: np.ndarray, structures: np.ndarray) -> np.ndarray:
    """ビットの出やすさ。structures は学習のスペクトルごとの構造の行。"""
    total = np.zeros(packed.shape[1] * 8)
    for start in range(0, len(structures), PREDICT_BATCH * 16):
        part = packed[structures[start : start + PREDICT_BATCH * 16]]
        total += np.unpackbits(part, axis=1, bitorder="little").sum(0)
    return total / len(structures)


def rate_logit(rate: np.ndarray) -> np.ndarray:
    rate = np.clip(rate, 1e-6, 1 - 1e-6)
    return np.log(rate / (1 - rate)).astype(np.float32)


def bit_prior(packed: np.ndarray, structures: np.ndarray) -> np.ndarray:
    """ビットの出やすさの logit。structures は学習のスペクトルごとの構造の行。"""
    return rate_logit(bit_rate(packed, structures))


def concat_peaks(first: Peaks, second: Peaks) -> Peaks:
    return Peaks(
        np.r_[first.offsets, first.offsets[-1] + second.offsets[1:]],
        np.concatenate([first.mz, second.mz]),
        np.concatenate([first.intensity, second.intensity]),
    )


def read_training_prior(
    cfg: Config, table: pl.DataFrame, pool: pl.DataFrame, fold: int
) -> np.ndarray:
    """学習のスペクトルでのビットの出やすさの logit。モデルは使わない。"""
    meta = read_meta()
    index = (
        pool.select("key")
        .with_row_index("pool_index")
        .with_columns(pl.col("pool_index").cast(pl.Int64))
    )
    pool_index = (
        meta.select("key")
        .join(index, on="key", how="left", maintain_order="left")["pool_index"]
        .fill_null(-1)
        .to_numpy()
    )
    target = target_peaks(
        read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
    )
    train_rows, _ = training_split(
        cfg, meta, table.filter(pl.col("fold") == fold), target
    )
    return bit_prior(read_fingerprints(cfg.fp_kinds), pool_index[train_rows])


def train_fingerprint(
    cfg: Config,
    table: pl.DataFrame,
    pool: pl.DataFrame,
    folder: Path,
    fold: int,
    device: str = "cuda",
) -> None:
    """fold の問いの分子のスペクトルを全部外して学ぶ。問いのスペクトルの logit と、ビットの出やすさの prior も書く。"""
    meta = read_meta()
    index = (
        pool.select("key")
        .with_row_index("pool_index")
        .with_columns(pl.col("pool_index").cast(pl.Int64))
    )
    pool_index = (
        meta.select("key")
        .join(index, on="key", how="left", maintain_order="left")["pool_index"]
        .fill_null(-1)
        .to_numpy()
    )
    target = target_peaks(
        read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
    )
    questions = table.filter(pl.col("fold") == fold)
    train_rows, valid_rows = training_split(cfg, meta, questions, target)
    packed = read_fingerprints(cfg.fp_kinds)
    condition_frame = meta.select(CONDITION_COLUMNS)
    extra_rows = np.zeros(0, dtype=np.int64)
    if cfg.fp_extra:
        # NOTE: 外部図鑑の構造の指紋は Morgan しか作っていないので、ほかの種類と一緒には学べない
        assert cfg.fp_extra == "extlib" and cfg.fp_kinds == ("morgan",)
        extra, extra_peaks, extra_bits = read_extlib()
        extra = extra.with_columns(
            (pl.int_range(pl.len(), dtype=pl.Int64) + meta.height).alias("row")
        )
        extra_target = target_peaks(
            extra_peaks, extra["precursor_mz"].to_numpy(), cfg.precursor_margin
        )
        extra_rows = training_rows(cfg, extra, [], np.diff(extra_target.offsets))
        target = concat_peaks(target, extra_target)
        condition_frame = pl.concat([condition_frame, extra.select(CONDITION_COLUMNS)])
        pool_index = np.r_[pool_index, len(packed) + extra["structure"].to_numpy()]
        packed = np.concatenate([packed, extra_bits])
    targets = Targets(
        torch.from_numpy(target.offsets).to(device),
        torch.from_numpy(target.mz).to(device),
        torch.from_numpy(target.intensity).to(device),
    )
    conditions = make_conditions(condition_frame, device)
    print(
        f"fold {fold}: training spectra {len(train_rows)} + extra {len(extra_rows)}, valid {len(valid_rows)}, hidden molecules {questions['key'].n_unique()}",
        flush=True,
    )
    slices = kind_slices(cfg.fp_kinds)
    n_bits = packed.shape[1] * 8
    bits = torch.from_numpy(packed).to(device)
    structure = torch.from_numpy(pool_index).long().to(device)
    check = questions.filter(pl.col("mode") == "class2")
    check_rows = np.array(check["rows"].explode().to_list())
    check_boxes = (
        check.select("box", pl.col("rows").list.len().alias("n"))
        .with_columns(pl.col("box").repeat_by("n"))
        .explode("box")["box"]
        .to_numpy()
    )
    rng = np.random.default_rng(cfg.seed)
    sample = rng.permutation(len(check_rows))[:3000]
    torch.manual_seed(cfg.seed)
    model = FingerprintModel(cfg, n_bits).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.fp_learning_rate, weight_decay=cfg.fp_weight_decay
    )
    # NOTE: 割合を決めないときは、train と外部図鑑の行を区別せず一様に引く（自然な割合）
    n_extra = round(cfg.fp_extra_share * cfg.fp_batch_size) if len(extra_rows) else 0
    pick = (
        torch.from_numpy(train_rows if n_extra else np.r_[train_rows, extra_rows])
        .long()
        .to(device)
    )
    extra_pick = torch.from_numpy(extra_rows).long().to(device)
    history = []
    window: list[float] = []
    out = folder / "fp" / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    for step in range(cfg.fp_steps):
        for group in optimizer.param_groups:
            group["lr"] = cfg.fp_learning_rate * learning_rate_factor(
                step, cfg.fp_warmup, cfg.fp_steps
            )
        batch = pick[
            torch.randint(len(pick), (cfg.fp_batch_size - n_extra,), device=device)
        ]
        if n_extra:
            batch = torch.cat(
                [
                    batch,
                    extra_pick[
                        torch.randint(len(extra_pick), (n_extra,), device=device)
                    ],
                ]
            )
        loss = bit_loss(
            model(targets, conditions, batch),
            unpack_bits(bits[structure[batch]]),
            slices,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        window.append(loss.item())
        if (step + 1) % 1000 == 0 or step + 1 == cfg.fp_steps:
            chosen = check_rows[sample]
            logits = torch.from_numpy(
                predict_logits(model, targets, conditions, chosen, device)
            ).to(device)
            truth = unpack_bits(bits[structure[torch.from_numpy(chosen).to(device)]])
            first = next(iter(slices.values()))
            value = soft_tanimoto(logits[:, first].sigmoid(), truth[:, first]).cpu()
            record = {
                "step": step + 1,
                "train_loss": float(np.mean(window)),
                "hidden_loss": bit_loss(logits, truth, slices).item(),
                "gpu_gb": torch.cuda.max_memory_allocated() / 2**30,
                "hidden_tanimoto": value.mean().item(),
                **{
                    f"hidden_{box}": value[torch.from_numpy(check_boxes[sample] == box)]
                    .mean()
                    .item()
                    for box in np.unique(check_boxes[sample])
                },
                **{
                    f"tanimoto_{name}": soft_tanimoto(
                        logits[:, part].sigmoid(), truth[:, part]
                    )
                    .mean()
                    .item()
                    for name, part in slices.items()
                },
            }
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
    asked = np.unique(np.array(questions["rows"].explode().to_list()))
    np.save(out / "rows.npy", asked)
    rate = bit_rate(packed, pool_index[train_rows])
    if len(extra_rows):
        # 学習で引いた割合で、train と外部図鑑のビットの出やすさを混ぜる
        share = cfg.fp_extra_share or len(extra_rows) / (
            len(train_rows) + len(extra_rows)
        )
        rate = (1 - share) * rate + share * bit_rate(packed, pool_index[extra_rows])
    np.save(out / "prior.npy", rate_logit(rate))
    np.save(
        out / "logits.npy",
        predict_logits(model, targets, conditions, asked, device).astype(np.float32),
    )


def load_fingerprint_model(cfg: Config, path: Path, device: str) -> FingerprintModel:
    model = FingerprintModel(cfg, sum(SIZES[name] for name in cfg.fp_kinds)).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def lift_columns(
    per_spectrum: np.ndarray, prior: np.ndarray, bits: np.ndarray, groups: np.ndarray
) -> dict[str, np.ndarray]:
    """1 問、1 種類の、ビットの出やすさの prior を引いた列。per_spectrum は（スペクトル、ビット）の logit。

    d = logit − prior は、そのビットについてスペクトルが足した証拠で、b @ d は候補の指紋の対数尤度比と定数しか違わない。q は d を確率にした値。
    NOTE: 予測の logit は train の出やすさを含むので、そのまま足すと、train によく出る部分構造を持つ候補がスペクトルによらず点を得る。train の 48% は合成分子で、天然物の正解に不利に働く
    """
    deltas = per_spectrum - prior
    delta = deltas.mean(0)
    q = 1 / (1 + np.exp(-delta))
    on = np.maximum(bits.sum(1), 1.0)
    lift = bits @ delta
    overlap = bits @ q
    total = q.sum()
    rare = np.zeros(len(bits))
    for group in np.unique(groups):
        members = groups == group
        rarity = -np.log(np.clip(bits[members].mean(0), 1e-6, 1.0))
        rare[members] = bits[members] @ (delta * rarity)
    by_spectrum = bits @ deltas.T
    clipped = np.clip(q, 1e-9, 1 - 1e-9)
    entropy = -(clipped * np.log(clipped) + (1 - clipped) * np.log(1 - clipped)).mean()
    return {
        "lift": lift,
        "lift_mean": lift / on,
        "lift_pos": bits @ np.maximum(delta, 0.0),
        "lift_neg": bits @ np.minimum(delta, 0.0),
        "q_tanimoto": overlap / np.maximum(on + total - overlap, 1e-9),
        "q_cos": overlap / np.maximum(np.sqrt(on) * np.linalg.norm(q), 1e-9),
        "q_recall": overlap / on,
        "q_precision": overlap / max(total, 1e-9),
        "lift_rare": rare,
        "lift_spec_max": by_spectrum.max(1),
        "lift_spec_min": by_spectrum.min(1),
        "q_entropy": np.full(len(bits), entropy),
    }


_logits: np.ndarray
_rows: np.ndarray
_prior: np.ndarray
_packed: np.ndarray
_formula: np.ndarray
_slices: dict[str, slice]


def _lift_work(chunk: list[tuple[int, list[int], list[int]]]) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    questions, candidates = [], []
    for question, rows, chosen in chunk:
        index = np.array(chosen)
        per_spectrum = np.asarray(_logits[np.searchsorted(_rows, rows)]).astype(
            np.float64
        )
        bits = np.unpackbits(_packed[index], axis=1, bitorder="little").astype(
            np.float64
        )
        for name, part in _slices.items():
            columns = lift_columns(
                per_spectrum[:, part],
                _prior[part].astype(np.float64),
                bits[:, part],
                _formula[index],
            )
            for column, values in columns.items():
                parts.setdefault(f"fp_{name}_{column}", []).append(values)
        questions.append(np.full(len(index), question))
        candidates.append(index)
    return {
        "question": np.concatenate(questions),
        "pool_index": np.concatenate(candidates),
        **{
            name: np.concatenate(values).astype(np.float32)
            for name, values in parts.items()
        },
    }


def lift_table(
    items: pl.DataFrame,
    logits: np.ndarray,
    rows: np.ndarray,
    prior: np.ndarray,
    packed: np.ndarray,
    formula: np.ndarray,
    slices: dict[str, slice],
    n_jobs: int = 30,
) -> pl.DataFrame:
    """問いごと、候補ごとの prior を引いた列の表。items の rows は logits の行の番号 rows の値で、candidates は packed と formula の行。"""
    global _logits, _rows, _prior, _packed, _formula, _slices
    _logits, _rows, _prior, _packed, _formula, _slices = (
        logits,
        rows,
        prior,
        packed,
        formula,
        slices,
    )
    jobs = list(items.select("question", "rows", "candidates").iter_rows())
    chunks = [jobs[i : i + 50] for i in range(0, len(jobs), 50)]
    if n_jobs == 1:
        parts = [_lift_work(chunk) for chunk in chunks]
    else:
        # NOTE: numpy の配列を書き写さずに渡すため fork にする。子は numpy しか使わない
        with mp.get_context("fork").Pool(n_jobs) as workers:
            parts = workers.map(_lift_work, chunks)
    return pl.concat(pl.DataFrame(part) for part in parts).sort(
        "question", "pool_index"
    )


def build_lift_features(
    cfg: Config, table: pl.DataFrame, pool: pl.DataFrame, folder: Path
) -> None:
    """fold の問いの、prior を引いた列の表を書く。prior がなければ学習のスペクトルから作る。"""
    parts = []
    for fold in cfg.folds:
        out = folder / "fp" / f"fold{fold}"
        path = out / "prior.npy"
        if not path.exists():
            np.save(path, read_training_prior(cfg, table, pool, fold))
        parts.append(
            lift_table(
                window_items(table.filter(pl.col("fold") == fold)),
                np.load(out / "logits.npy", mmap_mode="r"),
                np.load(out / "rows.npy"),
                np.load(path),
                read_fingerprints(cfg.fp_kinds),
                np.unique(pool["formula"].to_numpy(), return_inverse=True)[1],
                kind_slices(cfg.fp_kinds),
            )
        )
    rows = pl.concat(parts).sort("question", "pool_index")
    (folder / "features").mkdir(parents=True, exist_ok=True)
    rows.write_parquet(folder / "features" / "fl.parquet")
    print(f"rows {rows.height} columns {len(rows.columns) - 2}", flush=True)
