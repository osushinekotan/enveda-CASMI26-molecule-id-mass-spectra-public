"""run（実験の中の設定の変種）の置き場所。

run は artifacts の下のフォルダで、子の run は親のフォルダの下に入れ子にする（例: main/fz）。
子の設定は親の設定に上書きを重ねたもので、作ったあとは変えられない。入力は自分のフォルダから親の方へ順に探す。
"""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

from .config import ARTIFACTS, Config


def lineage(run: str) -> list[str]:
    """run から根の run までの名前（自分が先頭）。"""
    parts = run.split("/")
    return ["/".join(parts[:depth]) for depth in range(len(parts), 0, -1)]


def find(run: str, name: str) -> Path:
    for ancestor in lineage(run):
        path = ARTIFACTS / ancestor / name
        if path.exists():
            return path
    raise FileNotFoundError(f"{name} が run {run} とその親にない")


def parse_overrides(args: list[str]) -> dict[str, Any]:
    """key=value の並びを、Config の型に合わせて読む。列の並びは , で区切る。

    NOTE: 既定値が空の列は要素の型が値から分からないので、宣言された型で読む
    """
    kinds = get_type_hints(Config)
    out: dict[str, Any] = {}
    for arg in args:
        name, value = arg.split("=", 1)
        kind = kinds[name]
        if get_origin(kind) is tuple:
            element = get_args(kind)[0]
            out[name] = tuple(element(item) for item in value.split(",") if item)
        elif kind is bool:
            out[name] = value == "true"
        else:
            out[name] = kind(value)
    return out


def read_config(path: Path) -> Config:
    saved: dict[str, Any] = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in json.loads(path.read_text()).items()
    }
    return Config(**saved)


def open_run(run: str, overrides: dict[str, Any]) -> tuple[Config, Path]:
    """run のフォルダを開いて設定を返す。親の run の設定を受け継ぎ、すでにある run の設定は変えられない。"""
    folder = ARTIFACTS / run
    path = folder / "config.json"
    if path.exists():
        cfg = read_config(path)
        if overrides and replace(cfg, **overrides) != cfg:
            raise ValueError(
                f"run {run} の設定は作ったときに決まっている。新しい run を作る: {overrides}"
            )
        return cfg, folder
    parents = [ARTIFACTS / name / "config.json" for name in lineage(run)[1:]]
    parent = next((read_config(item) for item in parents if item.exists()), Config())
    cfg = replace(parent, **overrides)
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2))
    return cfg, folder
