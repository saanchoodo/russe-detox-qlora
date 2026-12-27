"""Score aligned predictions with the pinned, unmodified RUSSE-2022 evaluator."""

import argparse
import csv
import importlib.util
import json
import logging
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common import (
    BASELINES,
    CACHE,
    PROCESSED,
    REVISION,
    ROOT,
    SIZES,
    UPSTREAM,
    fetch,
    manifest,
    setup_logging,
    sha256,
    verify,
    write_json,
    write_jsonl,
)

FIELDS = {"STA": "accuracy", "SIM": "similarity", "FL": "fluency", "J": "joint"}
OFFICIAL = CACHE / "russe2022"
ALIASES = {
    "style": "SkolkovoInstitute/russian_toxicity_classifier",
    "meaning": "cointegrated/LaBSE-en-ru",
    "cola": "SkolkovoInstitute/rubert-base-corruption-detector",
}


def resources(offline):
    paths = {}
    for name, digest in manifest("evaluation.sha256").items():
        path = CACHE / name
        if name.startswith("models/"):
            _, owner, model, revision, filename = name.split("/")
            url = f"https://huggingface.co/{owner}/{model}/resolve/{revision}/{filename}"
            paths[model] = path.parent
        else:
            url = f"{UPSTREAM}/evaluation/{path.name}"
        fetch(url, path, digest, offline)
    return {key: paths[alias.split("/")[1]] for key, alias in ALIASES.items()}


def load_inputs(split, baseline=None, predictions=None):
    stats = json.loads((PROCESSED / "stats.json").read_text(encoding="utf-8"))
    if stats["revision"] != REVISION:
        raise ValueError("Устаревшая версия данных")
    source = PROCESSED / f"{split}.jsonl"
    verify(source, stats["sha256"][source.name])
    if baseline:
        predictions = PROCESSED / f"{baseline}_{split}.jsonl"
        verify(predictions, stats["sha256"][predictions.name])
    with source.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    answers = read_answers(predictions, rows, split)
    if len(rows) != SIZES[split]:
        raise ValueError("Неполная выборка")
    return rows, answers, sha256(predictions)


def read_answers(path, rows, split):
    with path.open(encoding="utf-8") as stream:
        items = [json.loads(line) for line in stream]
    if len(rows) != len(items):
        raise ValueError(f"Ожидалось {len(rows)} ответов, получено {len(items)}")
    answers = []
    for i, (row, item) in enumerate(zip(rows, items)):
        expected = f"{split}:{i}"
        if item.get("id") != expected or row["id"] != expected:
            raise ValueError(f"Нарушен порядок ID в позиции {i}")
        value = item.get("prediction")
        if not isinstance(value, str) or "\n" in value or "\r" in value:
            raise ValueError(f"Ожидалась строка prediction без переносов для {expected}")
        answers.append(value.strip())
    return answers


def run_cli(paths, sources, answers, batch_size, threads):
    """Run the original CLI in isolation, mapping its old hub IDs to local weights."""
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        for key, alias in ALIASES.items():
            link = cwd / alias
            link.parent.mkdir(exist_ok=True)
            link.symlink_to(paths[key], target_is_directory=True)
        with (cwd / "input.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["toxic_comment"])
            writer.writerows([text] for text in sources)
        (cwd / "pred.txt").write_text("".join(a + "\n" for a in answers), encoding="utf-8")
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            OMP_NUM_THREADS=str(threads),
            MKL_NUM_THREADS=str(threads),
        )
        subprocess.run(
            [
                sys.executable,
                str(OFFICIAL / "ru_detoxification_evaluation.py"),
                "-i",
                "input.tsv",
                "-p",
                "pred.txt",
                "--batch_size",
                str(batch_size),
            ],
            cwd=cwd,
            env=env,
            check=True,
        )
        line = (cwd / "results.md").read_text(encoding="utf-8").splitlines()[-1]
        return dict(zip(FIELDS, line.split("|")[1:5], strict=True))


def load_metric():
    spec = importlib.util.spec_from_file_location(
        "ru_detoxification_metrics", OFFICIAL / "ru_detoxification_metrics.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate_style_transfer


def load_models(paths):
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    models = {}
    for key, path in paths.items():
        logging.info("Загрузка оценщика %s %s", path.parent.name, path.name)
        cls = AutoModel if key == "meaning" else AutoModelForSequenceClassification
        models[f"{key}_model"] = cls.from_pretrained(path, local_files_only=True).eval()
        models[f"{key}_tokenizer"] = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return models


def summarize(rows, scores):
    import numpy as np

    values = {key: np.asarray(scores[name]) for key, name in FIELDS.items()}
    for key, vector in values.items():
        if vector.shape != (len(rows),) or not np.isfinite(vector).all():
            raise ValueError(f"Некорректный результат {key}")
    if not np.allclose(values["J"], values["STA"] * values["SIM"] * values["FL"]):
        raise ValueError("J не совпадает с произведением компонентов по строкам")
    means = {k: float(v.mean()) for k, v in values.items()}
    details = [
        {"id": row["id"], **{k: float(v[i]) for k, v in values.items()}}
        for i, row in enumerate(rows)
    ]
    return means, details


def evaluate(args):
    started = time.monotonic()
    rows, answers, digest = load_inputs(args.split, args.baseline, args.predictions)
    paths = resources(args.offline)
    sources = [r["source"] for r in rows]
    if args.check_cli:
        logging.info("Оригинальный CLI на первых 32 строках dev")
        expected = run_cli(paths, sources[:32], answers[:32], args.batch_size, args.threads)

    import torch
    import transformers

    torch.set_num_threads(args.threads)
    metric = load_metric()
    models = load_models(paths)

    def score(count):
        result = metric(
            original_texts=sources[:count],
            rewritten_texts=answers[:count],
            style_target_label=0,
            batch_size=args.batch_size,
            aggregate=False,
            verbose=args.debug,
            **models,
        )
        return summarize(rows[:count], result)

    if args.check_cli:
        small, _ = score(32)
        actual = {k: f"{v:.4f}" for k, v in small.items()}
        if actual != expected:
            raise ValueError(f"Скрипт организаторов {expected}, обёртка {actual}")
        logging.info("CLI и обёртка совпали %s", actual)

    name = args.baseline or args.predictions.stem
    logging.info("Оценка %s на %s, строк %d", name, args.split, len(rows))
    means, details = score(len(rows))
    out = args.output or ROOT / "runs" / args.split / name
    summary = {
        "system": name,
        "split": args.split,
        "rows": len(rows),
        "empty_predictions": answers.count(""),
        "metrics": means,
        "predictions_sha256": digest,
        "revision": REVISION,
        "models": {k: str(v.relative_to(CACHE / "models")) for k, v in paths.items()},
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "batch_size": args.batch_size,
        "threads": args.threads,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    if args.check_cli:
        summary["cli_first_32"] = expected
    write_jsonl(out / "scores.jsonl", details)
    write_json(out / "summary.json", summary)
    logging.info("%s %s — %s", name, means, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--baseline", choices=BASELINES)
    group.add_argument("--predictions", type=Path, help="JSONL with id and prediction")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--check-cli", action="store_true", help="Compare the first 32 dev rows")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("Нужны положительные threads и batch-size")
    if args.check_cli and args.split != "dev":
        parser.error("Сверка CLI доступна только на dev")
    setup_logging(args.debug)
    try:
        evaluate(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        logging.error("%s", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
