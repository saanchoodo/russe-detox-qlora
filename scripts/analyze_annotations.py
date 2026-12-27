"""Evaluate the additional single-reference annotation without publishing texts."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from nltk.translate.chrf_score import sentence_chrf

from common import ROOT, SIZES, setup_logging, sha256
from compare_dev import paired_interval
from compare_test import SAMPLE_SIZE, SEED, compare
from qwen import atomic_json


def sample_indices():
    return np.random.default_rng(SEED).choice(SIZES["test"], SAMPLE_SIZE, replace=False)


def read_references(path, indices):
    with path.open(encoding="utf-8") as stream:
        refs = [json.loads(line) for line in stream]
    if [r["id"] for r in refs] != [f"test:{i}" for i in indices]:
        raise ValueError("Разметка не совпадает с фиксированной выборкой")
    if any(not r[k].strip() for r in refs for k in ("reference", "type", "intent")):
        raise ValueError("Пропуск в дополнительной разметке")
    return refs


def analyze(folder, path, extra):
    comparison, _, answers = compare(folder, extra)
    indices = sample_indices()
    refs = read_references(path, indices)
    groups = sorted({r["type"] for r in refs})
    systems, chrf, joint = {}, {}, {}
    for name in comparison["systems"]:
        with (folder / name / "scores.jsonl").open(encoding="utf-8") as stream:
            joint[name] = np.array([json.loads(line)["J"] for line in stream])[indices]
        chrf[name] = np.array(
            [
                sentence_chrf(
                    r["reference"],
                    answers[name][i],
                    min_len=1,
                    max_len=6,
                    beta=2,
                    ignore_whitespace=True,
                )
                for r, i in zip(refs, indices, strict=True)
            ]
        )
        systems[name] = {"J": float(joint[name].mean()), "chrF2": float(chrf[name].mean())}
        logging.info("100 ID %s %s", name, systems[name])
    by_type = {}
    for group in groups:
        mask = np.array([r["type"] == group for r in refs])
        by_type[group] = {
            "n": int(mask.sum()),
            "J": {name: float(values[mask].mean()) for name, values in joint.items()},
        }
    contrasts = {
        f"{name} - {other}": {
            metric: paired_interval(values[name], values[other])
            for metric, values in (("chrF2", chrf), ("J", joint))
        }
        for name in ("S1", "S2", "S3", "S4")
        if name in systems
        for other in systems
        if other != name
    }
    return {
        "annotation_sha256": sha256(path),
        "seed": SEED,
        "rows": SAMPLE_SIZE,
        "systems": systems,
        "by_type": by_type,
        "contrasts": contrasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/test")
    parser.add_argument(
        "--references", type=Path, default=ROOT / "runs/annotations/references.jsonl"
    )
    parser.add_argument("--extra", action="append", default=[])
    args = parser.parse_args()
    setup_logging(False)
    atomic_json(args.run_dir / "annotated.json", analyze(args.run_dir, args.references, args.extra))
