"""Integration checks using only resources already cached by the user."""

import json

import numpy as np
import pytest

from common import CACHE, RAW, SIZES, manifest
from evaluate import load_metric, load_models, resources, summarize
from prepare_data import prepare


@pytest.mark.skipif(not (RAW / "input/train.tsv").exists(), reason="run prepare_data.py first")
def test_offline_preparation_is_reproducible(tmp_path):
    for run in ("first", "second"):
        prepare(RAW, tmp_path / run, offline=True)
    first, second = tmp_path / "first", tmp_path / "second"
    assert (first / "stats.json").read_bytes() == (second / "stats.json").read_bytes()
    for split, expected in SIZES.items():
        rows = (first / f"{split}.jsonl").read_text(encoding="utf-8").split("\n")[:-1]
        assert [json.loads(row)["id"] for row in rows] == [f"{split}:{i}" for i in range(expected)]


@pytest.mark.skipif(
    not all((CACHE / file).is_file() for file in manifest("evaluation.sha256")),
    reason="requires cached official code and weights",
)
def test_official_metric_keeps_empty_response_without_references():
    import torch

    torch.set_num_threads(2)
    models = load_models(resources(offline=True))
    scores = load_metric()(
        original_texts=["Где мой файл?", "Зачем ты его удалил?"],
        rewritten_texts=["", "Зачем ты его удалил?"],
        style_target_label=0,
        batch_size=2,
        aggregate=False,
        verbose=False,
        **models,
    )
    means, details = summarize([{"id": "sample:0"}, {"id": "sample:1"}], scores)
    assert len(details) == 2
    assert np.isfinite(means["J"])
