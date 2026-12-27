"""Export only the blinded votes and calculate inter-run agreement, without texts."""

import argparse
import logging
from pathlib import Path

import numpy as np

from common import ROOT, setup_logging, sha256
from compare_test import CRITERIA, read_ballot, SAMPLE_SIZE
from qwen import atomic_json, read_json


def agreement(a, b):
    if len(a) != len(b) or not len(a):
        raise ValueError("Разная длина или нет оценок")
    a, b = np.asarray(a), np.asarray(b)
    if not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise ValueError("Нужны бинарные оценки")
    observed = float(np.mean(a == b))
    expected = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return {
        "agreement": observed,
        "kappa": (observed - expected) / (1 - expected) if expected != 1 else None,
    }


def run(folder, paths):
    import csv

    key = read_json(folder / "key.json")
    with (folder / "ballot.csv").open(encoding="utf-8-sig", newline="") as stream:
        ballot = {
            r["item"]: {k: r[k] for k in ("item", "source", "answer")}
            for r in csv.DictReader(stream)
        }
    if key.keys() != ballot.keys():
        raise ValueError("Разметка и ключ не соответствуют друг другу")
    report = read_json(folder / "ratings_model.json")
    if report["ratings_sha256"] != [sha256(path) for path in paths]:
        raise ValueError("Пересчитайте сводку для этих двух запусков")
    votes = [read_ballot(path, ballot, True) for path in paths]
    output = {
        "kind": "model",
        "criteria": list(CRITERIA),
        "sources": SAMPLE_SIZE,
        "judges": len(votes),
        "agreement": {},
        "items": [],
    }
    for i, criterion in enumerate((*CRITERIA, "all_pass")):
        values = [[int(all(v[k])) if i == len(CRITERIA) else v[k][i] for k in key] for v in votes]
        output["agreement"][criterion] = agreement(*values)
    for k, item in key.items():
        output["items"].append(
            {"item": k, "id": item["id"], "system": item["system"], "votes": [v[k] for v in votes]}
        )
    atomic_json(folder / "votes.json", output)
    logging.info("Согласие на %d ответах %s", len(key), output["agreement"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "runs/test/blind")
    parser.add_argument("paths", type=Path, nargs=2)
    args = parser.parse_args()
    setup_logging(False)
    run(args.folder, args.paths)
