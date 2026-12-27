"""One-pass S2 ablation: select training references, never inference candidates."""

import argparse
import json
import logging
import os
from pathlib import Path

import generate
from common import ROOT, setup_logging, verify
from experiment import launch
from label_train import unique_pairs
from qwen import load_split, read_json, verified_rows, atomic_json

CONFIG = ROOT / "configs/quality.json"
LABELS = ROOT / "runs/train-labels"


def filter_rows(rows, scores, thresholds):
    chosen = {}
    for pair, score in zip(unique_pairs(rows), scores, strict=True):
        if pair["id"] != score["id"]:
            raise ValueError("Нарушен порядок пар train")
        answer = pair["target"].strip()
        if not answer or answer == pair["source"].strip():
            continue
        if not (
            thresholds["min_J"] <= score["J"] <= 1 and thresholds["min_STA"] <= score["STA"] <= 1
        ):
            continue
        source_id = pair["id"].rsplit(":", 1)[0]
        if source_id not in chosen or score["J"] > chosen[source_id][0]:
            chosen[source_id] = (score["J"], answer)
    if not chosen:
        raise ValueError("После отбора не осталось пар train")
    return [dict(row, references=[chosen[row["id"]][1]]) for row in rows if row["id"] in chosen]


def selected(rows, train_hash, thresholds, folder=LABELS):
    manifest = read_json(folder / "manifest.json")
    path = folder / "quality.jsonl"
    verify(path, manifest["sha256"])
    if manifest["train"] != train_hash:
        raise ValueError("Оценки эталонов получены для другого train")
    with path.open(encoding="utf-8") as f:
        scores = [json.loads(line) for line in f]
    if manifest["rows"] != len(scores):
        raise ValueError("Неполный файл оценок train")
    result = filter_rows(rows, scores, thresholds)
    logging.info("После отбора %d из %d исходников train", len(result), len(rows))
    return result, manifest["sha256"]


def run(args):
    cfg = read_json(CONFIG)
    folder = args.run_dir
    if args.stage in ("check", "train"):
        rows, digest = load_split("train")
        subset, label_hash = selected(rows, digest, cfg["filter"])
        atomic_json(
            folder / "filter.json",
            {
                "train": digest,
                "labels": label_hash,
                "selected": len(subset),
                "thresholds": cfg["filter"],
            },
        )
        params = ["--config", CONFIG, "--run-dir", folder]
        if args.offline:
            params.append("--offline")
        if args.stage == "check":
            params.append("--check-data")
        launch("train.py", *params)
        return
    training = read_json(folder / "training/training.json")
    (epoch,) = training["epochs"]
    adapter = folder / "training" / epoch["folder"]
    verify(adapter / "adapter_model.safetensors", epoch["weights_sha256"])
    if read_json(folder / "training/config.json")["config"] != cfg:
        raise ValueError("Параметры S2 изменились после обучения")
    evaluation = None
    if args.stage == "test":
        evaluation = verified_rows("test")
        if evaluation[1] != read_json(ROOT / "configs/final.json")["test"]:
            raise ValueError("Изменился test")
        args.run_dir = args.test_dir
    args.config, args.system, args.adapter = CONFIG, "S1", adapter
    args.preview, args.verify_reload = False, False
    generate.run(args, evaluation=evaluation, name_override="S2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("check", "train", "dev", "test"), required=True)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/quality")
    parser.add_argument("--test-dir", type=Path, default=ROOT / "runs/test")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    setup_logging(False)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        run(args)
    except (OSError, RuntimeError, ValueError) as error:
        logging.error("%s", error)
        raise SystemExit(1)
