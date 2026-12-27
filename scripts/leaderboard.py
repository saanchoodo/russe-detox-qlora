"""Audit comparison.json and render automatic and archived human J on the same test."""

import argparse
import json
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from common import REVISION, ROOT, SIZES, setup_logging, sha256, verify
from compare_dev import BOOTSTRAP, paired_interval
from compare_test import FINAL, load_scores, pinned_models
from import_competitors import CONTROL, HUMAN, NAMED_SHA, NAMED_URL, PARTICIPANTS, SYSTEMS
from qwen import atomic_json, read_json

PARTICIPANT = dict(zip(SYSTEMS, PARTICIPANTS, strict=True))
ALIASES = {s: CONTROL[p] for s, p in PARTICIPANT.items() if p in CONTROL}
METHODS = {
    "B0": "Delete",
    "B1": "ruT5-base",
    "Q0": "Qwen без примеров",
    "Q3": "Qwen с 3 примерами",
    "S1": "QLoRA",
    "S2": "QLoRA с отбором пар",
    "S3": "QLoRA + ruT5",
    "S4": "Расширенный поиск",
    "Q16": "16 вариантов QLoRA",
    "T32": "32 варианта ruT5",
}
CONTRASTS = ("R01", "R02", "T32", "Q16", "S2")
SEARCH = {"Q16", "T32", "S3", "S4"}


def human_scores(folder, archive, test_hash, predictions_hash):
    root = folder / "generation" / archive
    meta = read_json(root / "generation.json")
    if (
        meta["system"] != archive
        or meta["participant"] != PARTICIPANT[archive]
        or meta["split"] != "test"
        or meta["rows"] != SIZES["test"]
        or meta["test_sha256"] != test_hash
        or meta["predictions_sha256"] != predictions_hash
        or meta["source_sha256"] != NAMED_SHA
    ):
        raise ValueError(f"{archive} — архив не соответствует предсказаниям")
    path = root / "human.jsonl"
    verify(path, meta["human_sha256"])
    with path.open(encoding="utf-8") as stream:
        values = [json.loads(line) for line in stream]
    if [v["id"] for v in values] != [f"test:{i}" for i in range(SIZES["test"])]:
        raise ValueError(f"{archive} — неверные ID в ручной разметке")
    for row in values:
        if not {row[k] for k in HUMAN} <= {0, 1} or row["J"] != row["STA"] * row["SIM"] * row["FL"]:
            raise ValueError(f"{archive} — неверные ручные метки")
    return {k: sum(row[k] for row in values) / len(values) for k in HUMAN}


def leaderboard(folder):
    path = folder / "comparison.json"
    data = read_json(path)
    if (
        data["split"] != "test"
        or data["rows"] != SIZES["test"]
        or data["revision"] != REVISION
        or data["test_sha256"] != read_json(FINAL)["test"]
        or data["protocol_sha256"] != sha256(FINAL)
        or data["models"] != pinned_models()
        or data["bootstrap"] != BOOTSTRAP
    ):
        raise ValueError("Сравнение расходится с протоколом test")
    missing = (METHODS.keys() | PARTICIPANT.keys()) - ALIASES.keys() - data["systems"].keys()
    if missing:
        raise ValueError(f"В comparison.json отсутствуют системы {sorted(missing)}")
    scores, entries = {}, {}
    archive_ids = {ALIASES.get(name, name): name for name in PARTICIPANT}
    for name, metrics in data["systems"].items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
            raise ValueError("Недопустимый ID системы")
        files = data["files"][name]
        digest = files["predictions_sha256"]
        score_file = folder / name / "scores.jsonl"
        verify(score_file, files["scores_sha256"])
        scores[name] = load_scores(score_file, metrics)
        if name in ALIASES:
            continue
        archive = archive_ids.get(name)
        entries[name] = {
            "participant": PARTICIPANT.get(archive),
            "archive_id": archive,
            "automatic": metrics,
            "human": human_scores(folder, archive, data["test_sha256"], digest)
            if archive
            else None,
            "predictions_sha256": digest,
        }
    checks = {}
    for archive, base in ALIASES.items():
        # human_scores already checked the archived prediction hash against the
        # baseline. A second evaluation of that archive can reveal numerical drift.
        if archive not in scores:
            continue
        if data["files"][archive]["predictions_sha256"] != entries[base]["predictions_sha256"]:
            raise ValueError(f"{archive} и {base} нельзя объединить")
        diff = scores[archive] - scores[base]
        checks[f"{archive} - {base}"] = {
            "delta_J": float(diff.mean()),
            "max_abs_row_difference": float(np.abs(diff).max()),
        }
        logging.info(
            "Сверка %s и %s, максимальная разница J по строкам %.2g",
            archive,
            base,
            np.abs(diff).max(),
        )
    order = sorted(entries, key=lambda n: (-entries[n]["automatic"]["J"], n))
    return {
        "split": "test",
        "rows": data["rows"],
        "test_sha256": data["test_sha256"],
        "comparison_sha256": sha256(path),
        "human_source": NAMED_URL,
        "human_source_sha256": NAMED_SHA,
        "aliases": ALIASES,
        "baseline_checks": checks,
        "systems": {name: entries[name] for name in order},
        "bootstrap": BOOTSTRAP,
        "contrasts": {
            f"{base} - {name}": paired_interval(scores[base], scores[name])
            for base in ("S3", "S4")
            for name in (*CONTRASTS, "S3")
            if name != base
        },
    }


INK, MUTED, SEA, RUST, LINE = "#182D40", "#465F73", "#006964", "#A04426", "#CAD8E0"


def fmt(num, signed=False):
    return format(num, "+.4f" if signed else ".4f").replace(".", ",").replace("-", "−")


def render(result):
    systems, contrasts = result["systems"], result["contrasts"]
    step, first = 39, 177
    end = first + step * len(systems)
    height = end + 378 + 35 * (len(contrasts) - 5)
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1120",
        height=str(height),
        viewBox=f"0 0 1120 {height}",
        role="img",
    )
    ET.SubElement(svg, "title").text = "RUSSE-2022. Автоматический и ручной J"
    ET.SubElement(svg, "desc").text = (
        "Сортировка по пересчитанному автоматическому J. Оценки людей доступны "
        "только для архивных ответов. Внизу показаны интервалы разницы автоматического J."
    )

    def add(tag, **attrs):
        return ET.SubElement(svg, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(x, y, label, size=17, fill=INK, bold=False, anchor="start"):
        add(
            "text",
            x=x,
            y=y,
            font_family="DejaVu Sans, Arial, sans-serif",
            font_size=size,
            fill=fill,
            font_weight="bold" if bold else "normal",
            text_anchor=anchor,
        ).text = label

    def line(x1, y1, x2, y2, stroke=LINE, width=1):
        add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke, stroke_width=width)

    def marker(x, y):
        add(
            "path",
            d=f"M{x:.2f} {y - 9} l9 9 -9 9 -9 -9 Z",
            fill=RUST,
            stroke="white",
            stroke_width=1.6,
        )

    add("rect", width=1120, height=height, fill="white")
    text(32, 35, "RUSSE-2022   /   ДЕТОКСИКАЦИЯ", 16, SEA, True)
    text(
        1086,
        35,
        f"test   ·   {result['rows']} комментариев   ·   Системы · {len(systems)}",
        16,
        MUTED,
        anchor="end",
    )
    text(32, 79, "Как различаются оценки детоксикации", 31, INK, True)
    line(32, 111, 63, 111, SEA, 9)
    text(76, 117, "Автоматический J по скрипту RUSSE", 17)
    marker(481, 111)
    text(499, 117, "Ручной J из архива", 17)
    text(746, 117, "—  нет архивной оценки людей", 17, MUTED)
    text(32, 156, "ID", 16, MUTED, True)
    text(139, 156, "Система", 16, MUTED, True)
    text(950, 156, "Авто", 16, SEA, True, "end")
    text(1086, 156, "Люди", 16, RUST, True, "end")
    for i, name in enumerate(systems):
        fill = "#E8F4F2" if name in ("S3", "S4") else ("#F3F7F9" if i % 2 == 0 else "white")
        add("rect", x=20, y=first + i * step - 10, width=1080, height=step, fill=fill)
    x0, width = 383, 450
    for i in range(6):
        x = x0 + i * width / 5
        text(x, 156, f"{i / 5:.1f}".replace(".", ","), 15, MUTED, anchor="middle")
        line(x, first - 10, x, end - 10)
    for i, (name, entry) in enumerate(systems.items()):
        y = first + i * step + 10
        label = f"{name} / {entry['archive_id']}" if name in ALIASES.values() else name
        method = METHODS.get(name, entry["participant"] or name) + (" *" if name in SEARCH else "")
        text(32, y + 6, label, 16, SEA if name in ("S3", "S4") else INK, True)
        text(139, y + 6, method, 17, INK, name in ("S3", "S4"))
        auto = entry["automatic"]["J"]
        line(x0, y, x0 + width * auto, y, SEA, 10)
        text(950, y + 6, fmt(auto), 17, SEA, True, "end")
        if entry["human"] is not None:
            human = entry["human"]["J"]
            marker(x0 + width * human, y)
            text(1086, y + 6, fmt(human), 17, RUST, True, "end")
        else:
            text(1086, y + 6, "—", 17, MUTED, anchor="end")

    text(
        32,
        end + 20,
        "* В Q16, T32, S3 и S4 один и тот же J служит для отбора кандидатов и для итоговой оценки.",
        16,
        MUTED,
    )
    line(32, end + 43, 1086, end + 43)
    text(32, end + 82, "Разница автоматического J", 24, INK, True)
    text(1086, end + 81, "Сопоставление S3 и S4", 17, MUTED, anchor="end")
    limit = max(abs(n) for v in contrasts.values() for n in [v["delta_J"], *v["ci95"]])
    limit = max(0.1, math.ceil(limit * 10) / 10)
    scale = 258 / limit
    for n in (-limit, 0, limit):
        x = 450 + n * scale
        tick = f"{n:+.1f}".replace(".", ",").replace("-", "−") if n else "0"
        text(x, end + 118, tick, 15, MUTED, anchor="middle")
        line(x, end + 128, x, height - 79, MUTED if n == 0 else LINE)
    text(821, end + 118, "ΔJ", 16, MUTED, True, "end")
    text(1086, end + 118, "95%-й интервал", 16, MUTED, True, "end")
    for i, (key, c) in enumerate(contrasts.items()):
        y = end + 144 + i * 35
        lo, hi = c["ci95"]
        delta = c["delta_J"]
        text(32, y + 6, key.replace(" - ", " − "), 17, INK, True)
        line(450 + scale * lo, y, 450 + scale * hi, y, SEA, 4)
        add("circle", cx=450 + scale * delta, cy=y, r=6, fill=INK)
        text(821, y + 6, fmt(delta, True), 17, INK, True, "end")
        text(1086, y + 6, f"[{fmt(lo, True)} … {fmt(hi, True)}]", 17, INK, anchor="end")
    text(
        32,
        height - 45,
        "Парный bootstrap по комментариям, 10 000 перевыборок, seed 42. Правее нуля — в пользу первой системы.",
        16,
        MUTED,
    )
    text(
        32,
        height - 20,
        "Ручные оценки взяты из корпуса Protasov и соавт. (2026) и могут отличаться от таблицы конкурса.",
        16,
        MUTED,
    )
    return ET.tostring(svg, encoding="unicode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/test")
    args = parser.parse_args()
    setup_logging(False)
    start = time.monotonic()
    logging.info("Сравнение систем на test, NumPy %s", np.__version__)
    result = leaderboard(args.run_dir)
    svg = render(result)
    atomic_json(args.run_dir / "leaderboard.json", result)
    (args.run_dir / "leaderboard.svg").write_text(svg, encoding="utf-8")
    logging.info("%d систем, %.2f с", len(result["systems"]), time.monotonic() - start)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        logging.error("%s", error)
        raise SystemExit(1)
