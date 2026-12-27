"""Audit saved RUSSE-2022 test scores and prepare a blinded, paired review."""

import argparse
import csv
import json
import logging
import re
import time
from pathlib import Path

import numpy as np

from common import (
    BASELINES,
    PROCESSED,
    REVISION,
    ROOT,
    SIZES,
    manifest,
    setup_logging,
    sha256,
    verify,
)
from compare_dev import BOOTSTRAP, paired_interval
from evaluate import ALIASES, FIELDS, load_inputs, summarize
from qwen import CONFIG, atomic_json, read_json

FINAL = ROOT / "configs/final.json"
REQUIRED = (*BASELINES, "Q0", "Q3", "S1")
BLIND = ("B1", "Q0", "S1")
SAMPLE_SIZE = 100
SEED = 42
CRITERIA = ("neutral", "meaning", "language")
COLUMNS = ("item", "source", "answer", *CRITERIA, "note")


def pinned_models():
    folders = {}
    for entry in manifest("evaluation.sha256"):
        path = Path(entry)
        if path.parts[0] == "models":
            folders[path.parts[2]] = str(path.parent.relative_to("models"))
    return {key: folders[alias.split("/")[1]] for key, alias in ALIASES.items()}


def load_scores(path, metrics):
    with path.open(encoding="utf-8") as stream:
        scores = [json.loads(line) for line in stream]
    if [r["id"] for r in scores] != [f"test:{i}" for i in range(SIZES["test"])]:
        raise ValueError(f"{path} — нарушен порядок или состав test")
    values = {field: [row[k] for row in scores] for k, field in FIELDS.items()}
    means, _ = summarize(scores, values)
    if any(not np.isclose(metrics[k], means[k], rtol=0, atol=1e-6) for k in FIELDS):
        raise ValueError(f"{path} — средние расходятся со сводкой")
    return np.array(values["joint"])


def check_protocol(folder):
    plan = read_json(FINAL)
    verify(PROCESSED / "test.jsonl", plan["test"])
    verify(CONFIG, plan["config"])
    if (
        not set(REQUIRED).issubset(plan["systems"])
        or plan["primary"] != ["S1", "Q0"]
        or plan["bootstrap_samples"] != BOOTSTRAP["repeats"]
        or plan["seed"] != BOOTSTRAP["seed"]
        or plan["seed"] != SEED
    ):
        raise ValueError("Настройки сравнения расходятся с протоколом")
    saved = folder / "config.json"
    if saved.exists():
        spec = read_json(saved)
        if spec["plan"] != plan:
            raise ValueError("Генерация выполнена по другому протоколу")
        return plan, spec["dtype"]
    return plan, None


def check_generation(name, pred, plan, dtype):
    spec = pred.parent / "config.json"
    if dtype is None and not spec.exists():
        return
    run = read_json(spec)
    if (
        run["test"] != plan["test"]
        or run["train"] != plan["train"]
        or run["config"] != read_json(CONFIG)
        or run.get("adapter") != (plan["adapter_files"] if name == "S1" else None)
        or (dtype is not None and run["dtype"] != dtype)
    ):
        raise ValueError(f"{name} — конфигурация генерации не соответствует протоколу")


def compare(folder, extra=(), overrides=None):
    """Read, but never regenerate, predictions and official scores."""
    names = (*REQUIRED, *extra)
    if len(set(names)) != len(names) or any(
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) for name in extra
    ):
        raise ValueError("Нужны уникальные имена систем")
    overrides = overrides or {}
    if set(overrides) - (set(names) - set(BASELINES)):
        raise ValueError("Переопределять пути можно только для указанных генераторов")
    plan, dtype = check_protocol(folder)
    models = pinned_models()
    systems, answers, scores, files, costs = {}, {}, {}, {}, {}
    for name in names:
        base = folder / name
        pred = overrides.get(name, folder / "generation" / name / f"{name}.jsonl")
        baseline = name if name in BASELINES else None
        if not baseline and name in REQUIRED:
            check_generation(name, pred, plan, dtype)
        rows, answers[name], digest = load_inputs("test", baseline=baseline, predictions=pred)
        summary = read_json(base / "summary.json")
        if (
            summary["system"] != (baseline or pred.stem)
            or summary["split"] != "test"
            or summary["rows"] != SIZES["test"]
            or summary["revision"] != REVISION
            or summary["models"] != models
            or summary["predictions_sha256"] != digest
            or summary["empty_predictions"] != answers[name].count("")
        ):
            raise ValueError(f"{name} — сводка не соответствует оценщику или ответам test")
        systems[name] = {k: summary["metrics"][k] for k in FIELDS}
        path = base / "scores.jsonl"
        scores[name] = load_scores(path, systems[name])
        files[name] = {"predictions_sha256": digest, "scores_sha256": sha256(path)}
        costs[name] = {"evaluation_seconds": summary["elapsed_seconds"]}
        generation = pred.parent / "generation.json"
        if not baseline and (generation.exists() or (dtype is not None and name in REQUIRED)):
            report = read_json(generation)
            verify(pred, report["predictions_sha256"])
            if report["rows"] != len(rows):
                raise ValueError(f"{name} — неполная генерация")
            for key in (
                "device",
                "generation_seconds",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
            ):
                if key in report:
                    costs[name][key] = report[key]
        logging.info("test %s %s", name, systems[name])

    contrasts = {
        f"{name} - {other}": paired_interval(scores[name], scores[other])
        for name in ("S1", *extra)
        for other in ("Q0", "Q3", "B1", "S1")
        if name != other
    }
    result = {
        "split": "test",
        "rows": len(rows),
        "revision": REVISION,
        "test_sha256": plan["test"],
        "protocol_sha256": sha256(FINAL),
        "models": models,
        "systems": systems,
        "primary": "S1 - Q0",
        "bootstrap": BOOTSTRAP,
        "contrasts": contrasts,
        "files": files,
        "costs": costs,
    }
    return result, rows, answers


def make_ballot(rows, answers, blind_extra=()):
    names = (*BLIND, *blind_extra)
    if len(set(names)) != len(names) or not set(names).issubset(answers):
        raise ValueError("Для слепой проверки нужны разные системы с готовыми ответами")
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(rows), SAMPLE_SIZE, replace=False)
    ballot, key = {}, {}
    for case, idx in enumerate(sample, 1):
        for slot, pos in enumerate(rng.permutation(len(names)), 1):
            name = names[pos]
            item = f"R{case:03d}-{slot}"
            # Guillemets keep arbitrary comments literal when opened in spreadsheets.
            ballot[item] = {
                "item": item,
                "source": f"«{rows[idx]['source']}»",
                "answer": f"«{answers[name][idx]}»",
            }
            key[item] = {"id": rows[idx]["id"], "system": name}
    return ballot, key


def read_ballot(path, ballot, require_ratings):
    ratings = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError(f"{path} — неверные поля CSV")
        for line, row in enumerate(reader, 2):
            item = row["item"]
            if (
                item not in ballot
                or item in ratings
                or None in row
                or any(row[k] != expected for k, expected in ballot[item].items())
            ):
                raise ValueError(f"{path} — изменённая или повторная запись {line}")
            marks = [row[k] for k in CRITERIA]
            if require_ratings and not set(marks).issubset({"0", "1"}):
                raise ValueError(f"{path} — нужны три оценки 0 или 1 в записи {line}")
            ratings[item] = [int(x) for x in marks] if require_ratings else []
    if ratings.keys() != ballot.keys():
        raise ValueError(f"{path} — неполный набор ответов")
    return ratings


def save_ballot(folder, ballot, key):
    """Never overwrite the original template or a partially filled review."""
    folder.mkdir(parents=True, exist_ok=True)
    sheet = folder / "ballot.csv"
    mapping = folder / "key.json"
    if sheet.exists():
        read_ballot(sheet, ballot, require_ratings=False)
    if mapping.exists() and read_json(mapping) != key:
        raise ValueError("Ключ изменился. Укажите новый --blind-dir")
    if not mapping.exists():
        atomic_json(mapping, key)
    if not sheet.exists():
        with sheet.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(ballot.values())
    logging.info("Бланк %s, строк %d. Ключ хранится отдельно", sheet, len(ballot))


def aggregate(paths, ballot, key, kind):
    if not paths or kind not in ("human", "model"):
        raise ValueError("Укажите заполненные CSV и тип оценщика")
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Один файл оценок передан несколько раз")
    ratings = [read_ballot(p, ballot, require_ratings=True) for p in paths]
    systems = {}
    for name in sorted({v["system"] for v in key.values()}):
        items = [item for item, info in key.items() if info["system"] == name]
        arr = np.array([[r[item] for item in items] for r in ratings])
        systems[name] = {
            **dict(zip(CRITERIA, arr.mean(axis=(0, 1)).tolist(), strict=True)),
            "all_pass": float(arr.all(axis=2).mean()),
        }
    return {
        "judge_kind": kind,
        "judges": len(paths),
        "sources": SAMPLE_SIZE,
        "seed": SEED,
        "ratings_sha256": [sha256(p) for p in paths],
        "systems": systems,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/test")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME")
    parser.add_argument("--prediction", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--blind-extra", action="append", default=[], metavar="NAME")
    parser.add_argument("--blind-dir", type=Path)
    parser.add_argument("--ratings", type=Path, nargs="+")
    parser.add_argument("--judge-kind", choices=["human", "model"])
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if bool(args.ratings) != bool(args.judge_kind):
        parser.error("--ratings и --judge-kind используются вместе")
    overrides = {}
    for spec in args.prediction:
        name, _, path = spec.partition("=")
        if not path or name in overrides:
            parser.error("--prediction требует уникальный NAME=PATH")
        overrides[name] = Path(path)
    setup_logging(args.debug)
    started = time.monotonic()
    try:
        logging.info("Сравнение test, ревизия %s, NumPy %s", REVISION, np.__version__)
        result, rows, answers = compare(args.run_dir, args.extra, overrides)
        ballot, key = make_ballot(rows, answers, args.blind_extra)
        folder = args.blind_dir or args.run_dir / "blind"
        save_ballot(folder, ballot, key)
        atomic_json(args.run_dir / "comparison.json", result)
        logging.info("Разницы J %s", result["contrasts"])
        if args.ratings:
            review = aggregate(args.ratings, ballot, key, args.judge_kind)
            atomic_json(folder / f"ratings_{args.judge_kind}.json", review)
            logging.info("Слепая оценка %s", review["systems"])
        logging.info("Готово за %.2f с", time.monotonic() - started)
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as error:
        logging.error("%s", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
