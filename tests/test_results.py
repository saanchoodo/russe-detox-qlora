"""Recompute the published statistics without private data or a GPU."""

import shutil

import pytest

from results import ARTIFACT, check


def test_published_results():
    check(ARTIFACT)


def test_swapped_id_is_rejected(tmp_path):
    shutil.copytree(ARTIFACT, tmp_path, dirs_exist_ok=True)
    scores = tmp_path / "scores.csv"
    scores.write_text(
        scores.read_text(encoding="utf-8").replace("test:0,", "test:1,", 1), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="привязка оценок"):
        check(tmp_path)
