import numpy as np
import pytest

from common import SIZES, write_jsonl
from compare_dev import joint_scores, paired_interval


def test_paired_bootstrap_resamples_the_same_ids():
    scores = np.array([0.0, 0.25, 0.5, 0.75])
    assert paired_interval(scores + 0.25, scores, repeats=251) == {
        "delta_J": 0.25,
        "ci95": [0.25, 0.25],
    }
    assert paired_interval(scores, scores[::-1]) == paired_interval(scores, scores[::-1])


def test_joint_scores_check_alignment_and_means(tmp_path, monkeypatch):
    monkeypatch.setitem(SIZES, "dev", 2)
    path = tmp_path / "scores.jsonl"
    metrics = dict(STA=1.0, SIM=0.5, FL=1.0, J=0.5)
    rows = [{"id": f"dev:{i}", **metrics} for i in range(2)]
    write_jsonl(path, rows)
    np.testing.assert_equal(joint_scores(path, metrics), [0.5, 0.5])
    with pytest.raises(ValueError, match="сводкой"):
        joint_scores(path, {**metrics, "J": 0.0})
    write_jsonl(path, reversed(rows))
    with pytest.raises(ValueError, match="порядок"):
        joint_scores(path, metrics)
