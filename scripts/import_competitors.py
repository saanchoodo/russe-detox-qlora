"""Align published RUSSE test outputs by source text. Never used for training."""

import argparse
import csv
import json
import logging
import tempfile
import time
from pathlib import Path

from common import (
    CACHE,
    PROCESSED,
    ROOT,
    SIZES,
    fetch,
    setup_logging,
    sha256,
    verify,
    write_json,
    write_jsonl,
)

NAMED_REV = "7660222fd6e168fb129faa1c6b08d1b624fa307a"
NAMED_URL = (
    "https://raw.githubusercontent.com/textdetox/eval-of-detox-eval/"
    f"{NAMED_REV}/dataset/dataset_russe2022.csv"
)
NAMED_SHA = "b1c08f2d22233dd573a718cef827c1397c38b193877c1341211418b80ff8a837"
ANON_REV = "ad1d4ff7276210adb38e1237b80f2c6ad0307bfd"
ANON_URL = (
    f"https://huggingface.co/datasets/textdetox/humaneval_textdetox_ru/resolve/{ANON_REV}/train.tsv"
)
ANON_SHA = "965dc1781ac099d42b9bfa8c215e6713ee4a86dc9489d2a4db6078c84a31d045"
# The identifiers correspond to consecutive anonymous blocks. The actual
# predictions and human labels always come from the named release.
PARTICIPANTS = (
    "orzhan",
    "gleb_shnshn",
    "ruprompts",
    "ruprompts_nikita",
    "daniil_larionov",
    "ekaterina_totmina",
    "t5",
    "alex_rey",
    "ilya_gusev",
    "delete",
    "barracudas",
    "anton_alexandrovich",
    "roman_kazakov",
)
SYSTEMS = tuple(f"R{i:02}" for i in range(1, len(PARTICIPANTS) + 1))
EXPECTED_MATCHES = {"R06": 839, "R07": 874}
HUMAN = {"STA": "non-toxicity", "SIM": "content", "FL": "fluency", "J": "J"}
CONTROL = {"t5": "B1", "delete": "B0"}


def index_sources(rows, column, expected):
    by_text = {r[column]: r for r in rows}
    if len(by_text) != len(rows) or by_text.keys() != expected:
        raise ValueError(f"{column} — повторы или несовпадение исходных текстов")
    return by_text


def align(test, named, anonymous):
    size = len(test)
    texts = [row["source"].strip() for row in test]
    expected = set(texts)
    if len(expected) != size or any(r["id"] != f"test:{i}" for i, r in enumerate(test)):
        raise ValueError("Повторы или неверный порядок ID test")
    if len(anonymous) != len(PARTICIPANTS) * size:
        raise ValueError("Неполный анонимный архив")
    groups = {name: [] for name in (*PARTICIPANTS, "human_references")}
    for row in named:
        if row["participant_name"] not in groups:
            raise ValueError("Неизвестная система в архиве")
        groups[row["participant_name"]].append(row)
    for i, (system, participant) in enumerate(zip(SYSTEMS, PARTICIPANTS, strict=True)):
        source = index_sources(groups[participant], "toxic_sentence", expected)
        block = anonymous[i * size : (i + 1) * size]
        other = index_sources(block, "original", expected)
        answers, labels = [], []
        matches = 0
        for row, text in zip(test, texts, strict=True):
            record = source[text]
            answer = record["neutral_sentence"]
            if answer != answer.strip() or "\n" in answer or "\r" in answer:
                raise ValueError(f"{system} — некорректный формат ответа")
            matches += answer == other[text]["method_output"]
            scores = {key: float(record[field]) for key, field in HUMAN.items()}
            if not set(scores.values()) <= {0, 1} or (
                scores["J"] != scores["STA"] * scores["SIM"] * scores["FL"]
            ):
                raise ValueError(f"{system} — некорректная ручная разметка")
            answers.append({"id": row["id"], "prediction": answer})
            labels.append({"id": row["id"], **scores})
        if matches != EXPECTED_MATCHES.get(system, size):
            raise ValueError(f"{system} — иное число совпадений между архивами")
        yield system, participant, matches, answers, labels


def store_results(folder, system, answers, labels, report):
    folder.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        temp = Path(tmp)
        predictions = temp / f"{system}.jsonl"
        write_jsonl(predictions, answers)
        if report["participant"] in CONTROL:
            baseline = CONTROL[report["participant"]]
            verify(PROCESSED / f"{baseline}_test.jsonl", sha256(predictions))
        write_jsonl(temp / "human.jsonl", labels)
        write_json(
            temp / "generation.json",
            {
                **report,
                "predictions_sha256": sha256(predictions),
                "human_sha256": sha256(temp / "human.jsonl"),
            },
        )
        if folder.exists():
            for path in temp.iterdir():
                verify(folder / path.name, sha256(path))
        else:
            temp.rename(folder)


def run(folder, offline):
    start = time.monotonic()
    test_file = PROCESSED / "test.jsonl"
    plan = json.loads((ROOT / "configs/final.json").read_text(encoding="utf-8"))
    verify(test_file, plan["test"])
    with test_file.open(encoding="utf-8") as stream:
        test = [json.loads(line) for line in stream]
    if len(test) != SIZES["test"]:
        raise ValueError("Неполный test")
    named_path = CACHE / "competitors" / NAMED_REV / "dataset_russe2022.csv"
    anonymous_path = CACHE / "competitors" / ANON_REV / "train.tsv"
    logging.info("Сверка архивов %s и %s", NAMED_REV, ANON_REV)
    fetch(NAMED_URL, named_path, NAMED_SHA, offline)
    fetch(ANON_URL, anonymous_path, ANON_SHA, offline)
    with named_path.open(encoding="utf-8", newline="") as stream:
        named = list(csv.DictReader(stream))
    with anonymous_path.open(encoding="utf-8", newline="") as stream:
        anonymous = list(csv.DictReader(stream, delimiter="\t"))
    results = list(align(test, named, anonymous))
    for system, participant, matches, answers, labels in results:
        report = {
            "system": system,
            "participant": participant,
            "rows": len(answers),
            "split": "test",
            "test_sha256": plan["test"],
            "source": NAMED_URL,
            "source_sha256": NAMED_SHA,
            "crosscheck_source": ANON_URL,
            "crosscheck_sha256": ANON_SHA,
            "matching_answers": matches,
        }
        store_results(folder / "generation" / system, system, answers, labels, report)
        logging.info("%s %s — совпали %d из %d ответов", system, participant, matches, len(test))
    logging.info("Импортировано %d систем за %.2f с", len(results), time.monotonic() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/test")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    setup_logging(False)
    try:
        run(args.run_dir, args.offline)
    except (OSError, KeyError, ValueError, csv.Error) as error:
        logging.error("%s", error)
        raise SystemExit(1)
