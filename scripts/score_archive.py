"""Rescore aligned historical submissions on a single GPU with official float32 models."""

import argparse
import logging
import platform
import time

import torch
import transformers

from common import CACHE, ROOT, REVISION, setup_logging, verify, write_jsonl
from evaluate import load_inputs, load_metric, load_models, resources, summarize
from import_competitors import SYSTEMS
from qwen import atomic_json, read_json


def run(offline):
    paths = resources(offline)
    models = load_models(paths)
    for k, model in models.items():
        if k.endswith("_model"):
            model.to("cuda")
    metric = load_metric()
    torch.backends.cuda.matmul.allow_tf32 = False
    for name in SYSTEMS:
        started = time.monotonic()
        base = ROOT / "runs/test"
        folder = base / "generation" / name
        output = base / name
        pred = folder / f"{name}.jsonl"
        report = read_json(folder / "generation.json")
        verify(pred, report["predictions_sha256"])
        rows, answers, digest = load_inputs("test", predictions=pred)
        summary = output / "summary.json"
        if summary.exists():
            if (
                read_json(summary)["predictions_sha256"] != digest
                or not (output / "scores.jsonl").exists()
            ):
                raise ValueError(f"{name} — проверьте сводку")
            continue
        scores = metric(
            original_texts=[r["source"] for r in rows],
            rewritten_texts=answers,
            style_target_label=0,
            batch_size=64,
            aggregate=False,
            verbose=False,
            **models,
        )
        means, details = summarize(rows, scores)
        write_jsonl(output / "scores.jsonl", details)
        atomic_json(
            summary,
            {
                "system": name,
                "split": "test",
                "rows": len(rows),
                "empty_predictions": answers.count(""),
                "metrics": means,
                "predictions_sha256": digest,
                "revision": REVISION,
                "models": {k: str(v.relative_to(CACHE / "models")) for k, v in paths.items()},
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "transformers": transformers.__version__,
                "device": torch.cuda.get_device_name(),
                "batch_size": 64,
                "elapsed_seconds": round(time.monotonic() - started, 2),
            },
        )
        logging.info("Пересчитан архив %s, строк %d", name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    setup_logging(False)
    run(args.offline)
