import numpy as np
import pytest

from common import write_jsonl
from evaluate import read_answers, summarize


@pytest.mark.parametrize("ids", [[1, 0], [0, 0], [0], [0, 1, 2]])
def test_reject_wrong_order_and_count(tmp_path, ids):
    path = tmp_path / "predictions.jsonl"
    rows = [{"id": "dev:0"}, {"id": "dev:1"}]
    write_jsonl(path, [{"id": f"dev:{i}", "prediction": ""} for i in ids])
    with pytest.raises(ValueError):
        read_answers(path, rows, "dev")


def test_predictions_without_references(tmp_path):
    path = tmp_path / "predictions.jsonl"
    rows = [{"id": "test:0"}]
    write_jsonl(path, [{"id": "test:0", "prediction": "  "}])
    assert read_answers(path, rows, "test") == [""]
    write_jsonl(path, [{"id": "test:0", "prediction": "one\ntwo"}])
    with pytest.raises(ValueError):
        read_answers(path, rows, "test")


def test_joint_is_mean_of_products():
    rows = [{"id": "test:0"}, {"id": "test:1"}]
    scores = {
        "accuracy": [1.0, 0.0],
        "similarity": [0.0, 1.0],
        "fluency": [1.0, 1.0],
        "joint": [0.0, 0.0],
    }
    means, details = summarize(rows, scores)
    assert means == {"STA": 0.5, "SIM": 0.5, "FL": 1.0, "J": 0.0}
    assert details[1] == {"id": "test:1", "STA": 0.0, "SIM": 1.0, "FL": 1.0, "J": 0.0}
    for invalid in ([0.25, 0.25], [0.0], [np.nan, 0.0]):
        with pytest.raises(ValueError):
            summarize(rows, {**scores, "joint": invalid})
