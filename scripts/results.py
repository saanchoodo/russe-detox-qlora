"""Publish text-free measurements and audit scores from a clean clone (NumPy only)."""

import argparse
import csv
import json
import logging
import shutil
from pathlib import Path

import numpy as np

from common import ROOT, SIZES, setup_logging, verify, write_json

RUN = ROOT / "runs/test"
ARTIFACT = ROOT / "results"
FIELDS = ["STA", "SIM", "FL", "J"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export():
    ARTIFACT.mkdir(exist_ok=True)
    for name in (
        "comparison.json",
        "leaderboard.svg",
        "leaderboard.json",
        "annotated.json",
        "blind/votes.json",
        "blind/ratings_model.json",
    ):
        shutil.copyfile(RUN / name, ARTIFACT / Path(name).name)
    comparison = read(RUN / "comparison.json")
    with (ARTIFACT / "scores.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["system", "id", *FIELDS])
        for name, hashes in comparison["files"].items():
            path = RUN / name / "scores.jsonl"
            verify(path, hashes["scores_sha256"])
            with path.open(encoding="utf-8") as scores:
                for line in scores:
                    row = json.loads(line)
                    writer.writerow([name, row["id"], *[float(row[k]) for k in FIELDS]])
    with (ARTIFACT / "origins.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "S3", "S4"])
        selections = []
        for name in ("S3", "S4"):
            path = RUN / "generation" / name / f"{name}.jsonl"
            verify(path, comparison["files"][name]["predictions_sha256"])
            with path.open(encoding="utf-8") as f:
                selections.append([(row["id"], row["origin"]) for row in map(json.loads, f)])
        for (i, first), (j, second) in zip(*selections, strict=True):
            if i != j:
                raise ValueError("Разные ID для S3 и S4")
            writer.writerow([i, first, second])
    write_json(
        ARTIFACT / "cli.json",
        {n: read(RUN / n / "cli.json") for n in ("R02", "S3", "S4")},
    )
    write_json(
        ARTIFACT / "generation.json",
        {
            n: read(RUN / "generation" / n / "generation.json")
            for n in ("Q0", "Q3", "S1", "S2", "Q16", "T32", "S3", "S4")
        },
    )
    write_json(
        ARTIFACT / "sampling.json",
        {name: read(ROOT / "runs/candidates/test" / f"{name}.json") for name in ("Qwen", "T5")},
    )
    dev = read(ROOT / "runs/qwen42/comparison.json")
    dev["systems"]["S2"] = read(ROOT / "runs/quality/scores/S2/summary.json")["metrics"]
    write_json(ARTIFACT / "dev.json", dev)
    with (ROOT / "runs/annotations/references.jsonl").open(encoding="utf-8") as stream:
        write_json(
            ARTIFACT / "categories.json",
            {r["id"]: r["type"] for r in map(json.loads, stream)},
        )


def check(folder):
    comparison = read(folder / "comparison.json")
    board = read(folder / "leaderboard.json")
    verify(folder / "comparison.json", board["comparison_sha256"])
    verify(ROOT / "configs/final.json", comparison["protocol_sha256"])
    n = SIZES["test"]
    scores = {name: [] for name in comparison["systems"]}
    with (folder / "scores.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows = scores[row["system"]]
            if row["id"] != f"test:{len(rows)}":
                raise ValueError("Нарушена привязка оценок к ID")
            rows.append([float(row[k]) for k in FIELDS])
    joint = {}
    for name, rows in scores.items():
        array = np.array(rows)
        if array.shape != (n, 4) or not np.allclose(array[:, :3].prod(axis=1), array[:, 3]):
            raise ValueError(f"{name} — неверные значения J")
        expected = [comparison["systems"][name][k] for k in FIELDS]
        if not np.allclose(array.mean(axis=0), expected, rtol=0, atol=1e-6):
            raise ValueError(f"{name} — расходятся средние")
        joint[name] = array[:, 3]
    for name, entry in board["systems"].items():
        if entry["automatic"] != comparison["systems"][name]:
            raise ValueError(f"{name} — показатели в таблице не совпадают")
    cli_scores = read(folder / "cli.json")
    if set(cli_scores) != {"S3", "S4", "R02"}:
        raise ValueError("Неполная сверка CLI")
    for name, cli in cli_scores.items():
        expected = {k: f"{v:.4f}" for k, v in comparison["systems"][name].items()}
        if (
            cli["cli"] != expected
            or cli["wrapper"] != expected
            or cli["rows"] != n
            or cli["predictions_sha256"] != comparison["files"][name]["predictions_sha256"]
        ):
            raise ValueError(f"{name} — расходится CLI")
    config = comparison["bootstrap"]
    # Draw once per source, using the same sample for all systems and contrasts.
    rng = np.random.default_rng(config["seed"])
    samples = {name: np.empty(config["repeats"]) for name in joint}
    for start in range(0, config["repeats"], 250):
        indices = rng.integers(n, size=(min(250, config["repeats"] - start), n))
        for name, values in joint.items():
            samples[name][start : start + 250] = values[indices].mean(axis=1)
    for table in (comparison, board):
        for contrast, values in table["contrasts"].items():
            a, b = contrast.split(" - ")
            bounds = np.quantile(samples[a] - samples[b], [0.025, 0.975])
            if not np.allclose(bounds, values["ci95"]) or not np.isclose(
                (joint[a] - joint[b]).mean(), values["delta_J"]
            ):
                raise ValueError(f"{contrast} — расходятся интервалы")
    with (folder / "origins.csv").open(encoding="utf-8") as stream:
        origins = list(csv.DictReader(stream))
    if [r["id"] for r in origins] != [f"test:{i}" for i in range(n)]:
        raise ValueError("Нарушена привязка источников к ID")
    generation = read(folder / "generation.json")
    draws = read(folder / "sampling.json")
    base_time = sum(generation[name]["generation_seconds"] for name in ("S1", "S2"))
    base_time += sum(draws[name]["generation_seconds"] for name in ("Qwen", "T5"))
    base_time += generation["S3"]["shared_selection_seconds"]
    extra_time = generation["S4"]["generation_seconds"] + generation["S4"]["selection_seconds"]
    logging.info(
        "Время операций S3 %.1f с, S4 %.1f с, добавка %.2f с",
        base_time,
        base_time + extra_time,
        extra_time,
    )
    for system in ("S3", "S4"):
        counts = generation[system]["origins"]
        if sum(counts.values()) != n or any(
            sum(r[system].partition(":")[0] == origin for r in origins) != count
            for origin, count in counts.items()
        ):
            raise ValueError(f"{system} — неверное распределение источников")
    for origin in generation["S4"]["origins"]:
        mask = [r["S4"] == origin for r in origins]
        gain = (joint["S4"] - joint["S3"])[mask].sum() / n
        logging.info("S4 − S3, вклад группы %s, n=%d, ΔJ=%+.7f", origin, sum(mask), gain)
    votes = read(folder / "votes.json")
    ratings = read(folder / "ratings_model.json")
    if len(votes["items"]) != 100 * len(ratings["systems"]):
        raise ValueError("Неожиданное число ответов в бланке")
    categories = read(folder / "categories.json")
    sample = np.random.default_rng(ratings["seed"]).choice(n, ratings["sources"], replace=False)
    if set(categories) != {f"test:{i}" for i in sample}:
        raise ValueError("ID разметки расходятся с протоколом")
    for system, expected in ratings["systems"].items():
        subset = [r for r in votes["items"] if r["system"] == system]
        if {r["id"] for r in subset} != set(categories):
            raise ValueError(f"{system} — нарушен состав бланка")
        marks = np.asarray([r["votes"] for r in subset])
        if marks.shape != (100, 2, 3) or not np.isin(marks, [0, 1]).all():
            raise ValueError("Неверное число или формат голосов")
        actual = dict(zip(votes["criteria"], marks.mean(axis=(0, 1)), strict=True))
        actual["all_pass"] = marks.all(axis=2).mean()
        if actual != expected:
            raise ValueError(f"{system} — расходятся доли голосов")
    all_votes = np.asarray([row["votes"] for row in votes["items"]])
    for i, key in enumerate([*votes["criteria"], "all_pass"]):
        pair = all_votes.all(axis=2) if key == "all_pass" else all_votes[:, :, i]
        agreement = np.mean(pair[:, 0] == pair[:, 1])
        a, b = pair.mean(axis=0)
        chance = a * b + (1 - a) * (1 - b)
        kappa = (agreement - chance) / (1 - chance) if chance != 1 else None
        if votes["agreement"][key] != {"agreement": agreement, "kappa": kappa}:
            raise ValueError(f"{key} — расходится согласие оценщиков")
    logging.info("Сходятся средние для %d комплектов, интервалы и голоса", len(scores))
    for name in ("S1", "S2", "S3", "S4", "R02"):
        print(f"{name:4} J = {joint[name].mean():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Rebuild from the complete local run")
    args = parser.parse_args()
    setup_logging(False)
    if args.export:
        export()
    check(ARTIFACT)
