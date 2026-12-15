from pathlib import Path

import pytest

from experiments.v126 import runs
from experiments.v126.runs import find, lineage, open_run, parse_overrides


def test_lineage_goes_from_the_run_to_its_root() -> None:
    assert lineage("a/b/c") == ["a/b/c", "a/b", "a"]


def test_parse_overrides_follows_the_config_types() -> None:
    parsed = parse_overrides(
        [
            "folds=0,1,2",
            "features=library,other",
            "share_class1=0.3",
            "rank_folds=3",
            "probe=train",
            "generated_marker=false",
        ]
    )
    assert parsed == {
        "folds": (0, 1, 2),
        "features": ("library", "other"),
        "share_class1": 0.3,
        "rank_folds": 3,
        "probe": "train",
        "generated_marker": False,
    }


def test_parse_overrides_reads_an_empty_default_tuple_by_its_declared_type() -> None:
    assert parse_overrides(["forward_group_shares=0.5,0.25,0.25"]) == {
        "forward_group_shares": (0.5, 0.25, 0.25)
    }


def test_child_run_inherits_and_finds_inputs_in_its_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runs, "ARTIFACTS", tmp_path)
    parent, folder = open_run("main", {"share_class1": 0.3})
    (folder / "questions.parquet").touch()
    child, _ = open_run("main/x", {"rank_folds": 3})
    assert parent.share_class1 == child.share_class1 == 0.3
    assert child.rank_folds == 3
    assert find("main/x", "questions.parquet") == folder / "questions.parquet"
    with pytest.raises(FileNotFoundError):
        find("main/x", "absent.parquet")


def test_an_existing_run_cannot_change_its_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runs, "ARTIFACTS", tmp_path)
    open_run("main", {"share_class1": 0.3})
    with pytest.raises(ValueError, match="作ったとき"):
        open_run("main", {"share_class1": 0.4})
    open_run("main", {"share_class1": 0.3})
