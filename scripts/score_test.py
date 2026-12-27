"""Score frozen test systems once with the official wrapper, after transfer."""

import argparse
import logging
from pathlib import Path

from common import ROOT, BASELINES, SIZES, REVISION, verify, setup_logging
from evaluate import load_inputs
from experiment import launch
from import_competitors import SYSTEMS
from qwen import read_json


def score(name, folder, offline=False):
    base = name in BASELINES
    source = folder / "generation" / name
    pred = source / f"{name}.jsonl"
    if not base:
        report = read_json(source / "generation.json")
        if report["rows"] != SIZES["test"] or report["system"] != name:
            raise ValueError(f"{name} — не готова полная генерация")
        verify(pred, report["predictions_sha256"])
    _, _, digest = load_inputs("test", baseline=name if base else None, predictions=pred)
    target = folder / name
    summary = target / "summary.json"
    if summary.exists():
        saved = read_json(summary)
        if (
            saved["predictions_sha256"] != digest
            or saved["revision"] != REVISION
            or saved["split"] != "test"
            or saved["system"] != name
            or not (target / "scores.jsonl").exists()
        ):
            raise ValueError(f"{target} — сводка расходится с входом")
        logging.info("Сводка %s уже готова", name)
        return
    args = ["--baseline", name] if base else ["--predictions", pred]
    launch(
        "evaluate.py",
        "--split",
        "test",
        "--output",
        target,
        *args,
        *(["--offline"] if offline else []),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/test")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "names",
        nargs="+",
        choices=("B0", "B1", "Q0", "Q3", "S1", "S2", "S3", "S4", "T32", "Q16", *SYSTEMS),
    )
    args = parser.parse_args()
    setup_logging(False)
    for system in args.names:
        score(system, args.run_dir, args.offline)
