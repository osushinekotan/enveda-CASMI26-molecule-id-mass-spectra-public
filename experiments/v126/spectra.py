"""スペクトルの読み込みと掃除。ピークは 1 本の配列に並べ、offsets でスペクトルごとに区切る。"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from .config import SPECTRA, Config, train_path
from .pool import read_train_keys

META = SPECTRA / "spectra.parquet"
BATCH = 100_000


@dataclass(frozen=True)
class Peaks:
    offsets: np.ndarray
    mz: np.ndarray
    intensity: np.ndarray

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def spectrum(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        start, end = self.offsets[i], self.offsets[i + 1]
        return self.mz[start:end], self.intensity[start:end]


def rows_of(offsets: np.ndarray) -> np.ndarray:
    """ピークごとのスペクトルの番号。"""
    return np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))


def from_rows(sid: np.ndarray, mz: np.ndarray, intensity: np.ndarray, n: int) -> Peaks:
    """スペクトルの番号の順に並んだピークから Peaks を作る。"""
    return Peaks(np.r_[0, np.cumsum(np.bincount(sid, minlength=n))], mz, intensity)


def take_peaks(peaks: Peaks, rows: np.ndarray) -> Peaks:
    """rows のスペクトルだけを、その順に並べた Peaks。"""
    lengths = peaks.offsets[rows + 1] - peaks.offsets[rows]
    index = (
        np.arange(lengths.sum())
        - np.repeat(np.cumsum(lengths) - lengths, lengths)
        + np.repeat(peaks.offsets[rows], lengths)
    )
    return Peaks(np.r_[0, np.cumsum(lengths)], peaks.mz[index], peaks.intensity[index])


def concat_peaks(first: Peaks, second: Peaks) -> Peaks:
    return Peaks(
        np.r_[first.offsets, second.offsets[1:] + first.offsets[-1]],
        np.concatenate([first.mz, second.mz]),
        np.concatenate([first.intensity, second.intensity]),
    )


def clean(
    peaks: Peaks, precursor: np.ndarray, top_k: int, min_intensity: float
) -> Peaks:
    """precursor + 2 Da より重いピークと弱いピークを落とし、強い順に top_k 本を m/z の順に残す。"""
    sid = rows_of(peaks.offsets)
    keep = (peaks.mz <= precursor[sid] + 2.0) & (peaks.intensity >= min_intensity)
    sid, mz, intensity = sid[keep], peaks.mz[keep], peaks.intensity[keep]
    order = np.lexsort((-intensity, sid))
    sorted_sid = sid[order]
    index = np.arange(len(order))
    first = np.r_[True, sorted_sid[1:] != sorted_sid[:-1]]
    rank = index - np.maximum.accumulate(np.where(first, index, 0))
    kept = order[rank < top_k]
    final = kept[np.lexsort((mz[kept], sid[kept]))]
    return from_rows(sid[final], mz[final], intensity[final], len(peaks))


def for_similarity(peaks: Peaks, precursor: np.ndarray, margin: float) -> Peaks:
    """図鑑との照合に使う形にする。precursor の周りのピークを落とし、エントロピーで重みを付けて合計を 1 にする。

    NOTE: 同じ質量の候補どうしでは precursor のピークはどれにも一致して見分けに役立たず、ほかのピークの重みを薄めるだけなので落とす
    """
    n = len(peaks)
    sid = rows_of(peaks.offsets)
    keep = np.abs(peaks.mz - precursor[sid]) > margin
    sid, mz, intensity = sid[keep], peaks.mz[keep], peaks.intensity[keep]
    share = intensity / np.bincount(sid, weights=intensity, minlength=n)[sid]
    entropy = np.bincount(sid, weights=-share * np.log(share), minlength=n)
    power = np.where(entropy < 3, 0.25 + 0.25 * entropy, 1.0)
    weighted = share ** power[sid]
    weighted = weighted / np.bincount(sid, weights=weighted, minlength=n)[sid]
    return from_rows(sid, mz, weighted.astype(np.float32), n)


def flatten(frame: pl.DataFrame) -> Peaks:
    """ms2_mzs と ms2_normalized_intensities の列を Peaks にする（空のスペクトルも行として残す）。"""
    lengths = frame["ms2_mzs"].list.len().fill_null(0).to_numpy().astype(np.int64)
    filled = frame.select("ms2_mzs", "ms2_normalized_intensities").filter(
        pl.Series(lengths > 0)
    )
    mz = filled["ms2_mzs"].explode().to_numpy().astype(np.float32)
    intensity = (
        filled["ms2_normalized_intensities"].explode().to_numpy().astype(np.float32)
    )
    return Peaks(np.r_[0, np.cumsum(lengths)], mz, intensity)


def family_expr(column: str) -> pl.Expr:
    """装置の自由記述を系統にまとめる。"""
    text = pl.col(column).fill_null("").str.to_lowercase().str.strip_chars()
    return (
        pl.when(text.str.contains("timstof"))
        .then(pl.lit("timsTOF"))
        .when(text.str.contains("maxis|impact|bruker"))
        .then(pl.lit("bruker_tof"))
        .when(text.str.contains("tof"))
        .then(pl.lit("tof"))
        .when(text.str.contains("orbitrap|exactive|qehf|ft"))
        .then(pl.lit("orbitrap"))
        .when(text.is_in(["", "nan", "n/a", "unknown"]))
        .then(pl.lit("unknown"))
        .otherwise(pl.lit("low_res"))
    )


def build_spectra(cfg: Config) -> None:
    """train の全部のスペクトルを掃除して、ピークの配列と行ごとの情報を書く。"""
    keys = read_train_keys().select("smiles", "key")
    total = pl.scan_parquet(train_path()).select(pl.len()).collect().item()
    metas, parts = [], []
    for start in range(0, total, BATCH):
        frame = (
            pl.scan_parquet(train_path())
            .slice(start, BATCH)
            .select(
                pl.col("ingest_lib").alias("lib"),
                pl.col("normalized_smiles").alias("smiles"),
                "adduct",
                pl.col("ionization_mode").alias("mode"),
                "precursor_mz",
                pl.col("precursor_error_ppm").alias("error_ppm"),
                pl.col("collision_energy_ev").list.mean().alias("ce"),
                family_expr("instrument_type").alias("family"),
                "ms2_mzs",
                "ms2_normalized_intensities",
            )
            .collect()
        )
        cleaned = clean(
            flatten(frame),
            frame["precursor_mz"].to_numpy(),
            cfg.top_k,
            cfg.min_intensity,
        )
        parts.append(cleaned)
        metas.append(
            frame.drop("ms2_mzs", "ms2_normalized_intensities").with_columns(
                n_peaks=pl.Series(np.diff(cleaned.offsets))
            )
        )
        print(f"{start + len(frame)}/{total}", flush=True)
    meta = (
        pl.concat(metas)
        .with_row_index("row")
        .with_columns(pl.col("row").cast(pl.Int64))
        .join(keys, on="smiles", how="left", maintain_order="left")
    )
    meta.write_parquet(META)
    lengths = np.concatenate([np.diff(part.offsets) for part in parts])
    np.save(SPECTRA / "offsets.npy", np.r_[0, np.cumsum(lengths)])
    np.save(SPECTRA / "mz.npy", np.concatenate([part.mz for part in parts]))
    np.save(
        SPECTRA / "intensity.npy", np.concatenate([part.intensity for part in parts])
    )


def read_meta() -> pl.DataFrame:
    return pl.read_parquet(META)


def read_peaks() -> Peaks:
    return Peaks(
        np.load(SPECTRA / "offsets.npy"),
        np.load(SPECTRA / "mz.npy"),
        np.load(SPECTRA / "intensity.npy"),
    )
