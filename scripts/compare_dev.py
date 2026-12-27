"""Reproduce the dev comparison from aligned official per-example scores."""

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np

from common import (
    BASELINES,
    PROCESSED,
    REVISION,
    ROOT,
    SIZES,
    setup_logging,
    verify,
    write_json,
)
from evaluate import FIELDS, summarize
from experiment import select
from qwen import read_json

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
BOOTSTRAP = {"seed": 42, "repeats": 10_000}


def joint_scores(path, summary):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if [r["id"] for r in rows] != [f"dev:{i}" for i in range(SIZES["dev"])]:
        raise ValueError(f"{path} — нарушен порядок или состав dev")
    vectors = {field: [r[key] for r in rows] for key, field in FIELDS.items()}
    means, _ = summarize(rows, vectors)
    if any(abs(means[k] - summary[k]) > 1e-6 for k in FIELDS):
        raise ValueError(f"{path} — оценки расходятся со сводкой")
    return np.array(vectors["joint"])


def paired_interval(left, right, seed=BOOTSTRAP["seed"], repeats=BOOTSTRAP["repeats"]):
    # Resample source IDs, preserving the pairing. Bound peak RAM by batching.
    diff = left - right
    rng = np.random.default_rng(seed)
    means = np.empty(repeats)
    for start in range(0, repeats, 250):
        batch = means[start : start + 250]
        ids = rng.integers(len(diff), size=(len(batch), len(diff)))
        batch[:] = diff[ids].mean(axis=1)
    return {
        "delta_J": float(diff.mean()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def compare(folder):
    decision = read_json(folder / "selection.json")
    epochs = read_json(folder / "config.json")["config"]["training"]["epochs"]
    if decision != select(decision["metrics"], epochs):
        raise ValueError("Выбор эпохи не соответствует результатам dev")
    scores, systems = {}, {}
    models = None
    for name in [*BASELINES, *decision["metrics"]]:
        if name in BASELINES:
            base = ROOT / "runs/dev" / name
            predictions = PROCESSED / f"{name}_dev.jsonl"
        else:
            base = folder / "scores" / name
            predictions = folder / "generation" / name / f"{name}.jsonl"
        summary = read_json(base / "summary.json")
        models = models or summary["models"]
        if (
            summary["models"] != models
            or summary["revision"] != REVISION
            or summary["system"] != name
            or summary["split"] != "dev"
            or summary["rows"] != SIZES["dev"]
            or (name not in BASELINES and summary["metrics"] != decision["metrics"][name])
        ):
            raise ValueError(f"{name} — несовместимая оценка")
        verify(predictions, summary["predictions_sha256"])
        scores[name] = joint_scores(base / "scores.jsonl", summary["metrics"])
        with predictions.open(encoding="utf-8") as stream:
            han = sum(bool(HAN.search(json.loads(line)["prediction"])) for line in stream)
        systems[name] = {**summary["metrics"], "rows_with_han": han}
        logging.info("dev %s %s", name, systems[name])
    selected = f"S1-epoch-{decision['selected_epoch']}"
    return {
        "split": "dev",
        "rows": SIZES["dev"],
        "systems": systems,
        "selected": selected,
        "bootstrap": BOOTSTRAP,
        "contrasts": {
            f"{selected} - {other}": paired_interval(scores[selected], scores[other])
            for other in ("Q0", "Q3", "B1")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/qwen42")
    args = parser.parse_args()
    setup_logging(False)
    try:
        result = compare(args.run_dir)
        write_json(args.run_dir / "comparison.json", result)
        logging.info("Сравнение на dev %s", result["contrasts"])
    except (OSError, KeyError, ValueError) as error:
        logging.error("%s", error)
        raise SystemExit(1)
