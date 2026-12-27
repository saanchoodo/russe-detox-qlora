"""Audit unchanged final predictions using the organizers' unmodified CLI."""

import argparse
import logging
from pathlib import Path

from common import ROOT, SIZES, REVISION, setup_logging, verify
from evaluate import FIELDS, load_inputs, resources, run_cli
from qwen import atomic_json, read_json


def audit(folder, name, offline):
    """Use neither test references nor candidate pools during verification."""
    inputs = folder / "generation" / name
    predictions = inputs / f"{name}.jsonl"
    summary = read_json(folder / name / "summary.json")
    meta = read_json(inputs / "generation.json")
    if (
        summary["revision"] != REVISION
        or summary["split"] != "test"
        or summary["rows"] != SIZES["test"]
    ):
        raise ValueError(f"{name} — неверный запуск")
    verify(predictions, meta["predictions_sha256"])
    verify(predictions, summary["predictions_sha256"])
    rows, answers, sha = load_inputs("test", predictions=predictions)
    expected = {key: f"{summary['metrics'][key]:.4f}" for key in FIELDS}
    logging.info("Сверка CLI %s, %d строк", name, len(rows))
    actual = run_cli(resources(offline), [row["source"] for row in rows], answers, 8, 6)
    if actual != expected:
        raise ValueError(f"{name} — CLI {actual}, обёртка {expected}")
    result = {
        "system": name,
        "split": "test",
        "rows": len(rows),
        "revision": REVISION,
        "predictions_sha256": sha,
        "batch_size": 8,
        "device": "cpu",
        "cli": actual,
        "wrapper": expected,
    }
    atomic_json(folder / name / "cli.json", result)
    logging.info("Совпадение %s %s", name, actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/test")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "names", nargs="+", choices=("R01", "R02", "S1", "S2", "Q16", "T32", "S3", "S4")
    )
    args = parser.parse_args()
    setup_logging(False)
    for system in args.names:
        audit(args.run_dir, system, args.offline)
