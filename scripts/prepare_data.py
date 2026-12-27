"""Prepare the official data with stable row IDs using only Python 3.11."""

import argparse
import csv
import logging
import statistics
from collections import Counter
from itertools import combinations

from common import (
    BASELINES,
    PROCESSED,
    RAW,
    REVISION,
    SIZES,
    UPSTREAM,
    fetch,
    manifest,
    setup_logging,
    sha256,
    write_json,
    write_jsonl,
)


def parse_tsv(path, split):
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        for i, record in enumerate(reader):
            if None in record or None in record.values():
                raise ValueError(f"{split}:{i} — неверное число полей")
            source = record["toxic_comment"]
            refs = (
                []
                if split == "test"
                else [record[f"neutral_comment{n}"].strip() for n in range(1, 4)]
            )
            if not source.strip() or (refs and not refs[0]):
                raise ValueError(f"{split}:{i} — пустой вход или первый эталон")
            rows.append(
                {"id": f"{split}:{i}", "source": source, "references": [ref for ref in refs if ref]}
            )
    return rows


def align_baseline(path, rows):
    with path.open(encoding="utf-8") as stream:
        answers = [line.strip() for line in stream]
    if len(answers) != len(rows):
        raise ValueError(f"{path.name} — ожидалось {len(rows)} строк, получено {len(answers)}")
    return [{"id": row["id"], "prediction": text} for row, text in zip(rows, answers)]


def describe(rows):
    sources = [r["source"] for r in rows]
    lengths = [len(s.strip()) for s in sources]
    counts = Counter(len(r["references"]) for r in rows)
    return {
        "rows": len(rows),
        "unique_sources": len({s.strip().casefold() for s in sources}),
        "missing_source": sum(not s.strip() for s in sources),
        "rows_by_reference_count": dict(sorted(counts.items())),
        "references": sum(k * v for k, v in counts.items()),
        "repeated_references_within_row": sum(
            len(r["references"]) - len(set(r["references"])) for r in rows
        ),
        "source_characters": {
            "min": min(lengths),
            "median": statistics.median(lengths),
            "mean": round(statistics.mean(lengths), 2),
            "max": max(lengths),
        },
    }


def check_sources(splits):
    seen = {}
    for split, rows in splits.items():
        seen[split] = {r["source"].strip().casefold() for r in rows}
        if len(seen[split]) != len(rows):
            raise ValueError(f"Повтор исходника в {split}")
    for a, b in combinations(seen, 2):
        if seen[a] & seen[b]:
            raise ValueError(f"Пересечение исходников {a} и {b}")


def prepare(raw=RAW, processed=PROCESSED, offline=False):
    for name, digest in manifest("russe2022.sha256").items():
        fetch(f"{UPSTREAM}/data/{name}", raw / name, digest, offline)

    splits = {}
    outputs = {}
    stats = {"revision": REVISION, "splits": {}, "sha256": {}}
    for split, size in SIZES.items():
        rows = parse_tsv(raw / "input" / f"{split}.tsv", split)
        if len(rows) != size:
            raise ValueError(f"{split} — ожидалось {size} строк, получено {len(rows)}")
        splits[split] = rows
        outputs[f"{split}.jsonl"] = rows
        stats["splits"][split] = describe(rows)
        logging.info("%s %s", split, stats["splits"][split])
        if split != "train":
            for key, prefix in BASELINES.items():
                path = raw / "output" / f"{prefix}_{split}.txt"
                outputs[f"{key}_{split}.jsonl"] = align_baseline(path, rows)

    check_sources(splits)
    for name, rows in outputs.items():
        write_jsonl(processed / name, rows)
        stats["sha256"][name] = sha256(processed / name)
    write_json(processed / "stats.json", stats)
    logging.info("Нет повторов и пересечений исходников. Данные в %s", processed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    setup_logging(args.debug)
    try:
        prepare(offline=args.offline)
    except (OSError, ValueError, csv.Error, KeyError) as error:
        logging.error("%s", error)
        raise SystemExit(1)
