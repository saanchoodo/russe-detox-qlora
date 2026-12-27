"""Score unique train references offline for the quality-controlled SFT ablation."""

import argparse
import logging
import time
from pathlib import Path

import torch

from common import ROOT, setup_logging, write_jsonl, sha256
from evaluate import load_metric, load_models, resources, summarize
from qwen import load_split, atomic_json


def unique_pairs(train):
    for row in train:
        for i, answer in enumerate(dict.fromkeys(row["references"])):
            yield {"id": f"{row['id']}:{i}", "source": row["source"], "target": answer}


def run(out, offline):
    start = time.monotonic()
    rows, digest = load_split("train")
    pairs = list(unique_pairs(rows))
    models = load_models(resources(offline))
    metric = load_metric()
    results = []
    for i in range(0, len(pairs), 256):
        chunk = pairs[i : i + 256]
        scores = metric(
            original_texts=[r["source"] for r in chunk],
            rewritten_texts=[r["target"] for r in chunk],
            style_target_label=0,
            batch_size=16,
            aggregate=False,
            verbose=False,
            **models,
        )
        results.extend(summarize(chunk, scores)[1])
        logging.info("Оценено %d/%d пар train", len(results), len(pairs))
    path = out / "quality.jsonl"
    write_jsonl(path, results)
    atomic_json(
        out / "manifest.json",
        {
            "train": digest,
            "rows": len(results),
            "sha256": sha256(path),
            "seconds": time.monotonic() - start,
        },
    )
    logging.info("Готово за %.1f с", time.monotonic() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/train-labels")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    setup_logging(False)
    torch.set_num_threads(6)
    run(args.output, args.offline)
