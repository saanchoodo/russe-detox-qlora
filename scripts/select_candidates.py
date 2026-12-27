"""Additional metric-aware condition. Never reads test answers or human labels."""

import argparse
import json
import logging
import re
import time
from collections import Counter


from common import ROOT, setup_logging, verify, write_jsonl, sha256
from evaluate import load_metric, load_models, resources, summarize
from qwen import atomic_json, bind_run, gpu_stats, read_json, verified_rows

FILTER = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff]|я не могу|не могу помочь|не могу выполнить|как ии", re.I
)
SYSTEMS = ("Q16", "T32", "S3")


def letters(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def pool(source, t5, qwen, greedy):
    """Deduplicate by exact text. Keep origin for the smaller subpools."""
    result = {}
    original = letters(source)
    for name, candidates in (("Qwen", qwen), ("T5", t5), ("greedy", greedy)):
        for i, text in enumerate(candidates):
            text = " ".join(text.strip().splitlines())
            normalized = letters(text)
            if not normalized or normalized == original or FILTER.search(text):
                continue
            tags = result.setdefault(text, {"S3": f"{name}:{i}"})
            if name == "Qwen":
                tags.setdefault("Q16", f"{name}:{i}")
            if name == "T5" and i < 32:
                tags.setdefault("T32", f"{name}:{i}")
    return result


def choose(row_id, options, scores):
    if len(options) != len(scores):
        raise ValueError("Нарушена привязка оценок кандидатов")
    out = {}
    for system in SYSTEMS:
        eligible = [
            (text, tags[system], score)
            for (text, tags), score in zip(options.items(), scores)
            if system in tags
        ]
        text, origin, value = max(eligible, key=lambda x: x[2], default=("", "empty", None))
        out[system] = {
            "id": row_id,
            "prediction": text,
            "origin": origin,
            "unique_candidates": len(eligible),
            "search_J": value,
        }
    return out


def read_pool(path, checksum, ids, count=None):
    verify(path, checksum)
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if [r["id"] for r in rows] != ids:
        raise ValueError(f"{path} — порядок ID не соответствует входам")
    if count is None:
        return [r["prediction"] for r in rows]
    if any(len(r["candidates"]) != count for r in rows):
        raise ValueError(f"{path} — неверное число кандидатов")
    return [r["candidates"] for r in rows]


def score_chunk(rows, options, metric, models, batch_size):
    examples = [(r, text) for r, group in zip(rows, options, strict=True) for text in group]
    values = []
    if examples:
        scores = metric(
            original_texts=[r["source"] for r, _ in examples],
            rewritten_texts=[text for _, text in examples],
            style_target_label=0,
            batch_size=batch_size,
            verbose=False,
            aggregate=False,
            **models,
        )
        _, details = summarize([r for r, _ in examples], scores)
        values = [item["J"] for item in details]
    offset = 0
    chosen = []
    for row, group in zip(rows, options, strict=True):
        chosen.append(choose(row["id"], group, values[offset : offset + len(group)]))
        offset += len(group)
    return chosen


def run(args):
    folder = ROOT / "runs/test/generation"
    candidates = ROOT / "runs/candidates/test"
    rows, checksum = verified_rows("test")
    if checksum != read_json(ROOT / "configs/final.json")["test"]:
        raise ValueError("Изменился test")
    ids = [r["id"] for r in rows]
    hashes = {}
    inputs = {}
    for name, n in (("T5", 128), ("Qwen", 16)):
        hashes[name] = read_json(candidates / f"{name}.json")["sha256"]
        inputs[name] = read_pool(candidates / f"{name}.jsonl", hashes[name], ids, n)
    for name in ("S1", "S2"):
        hashes[name] = read_json(folder / name / "generation.json")["predictions_sha256"]
        inputs[name] = read_pool(folder / name / f"{name}.jsonl", hashes[name], ids)
    out = candidates / "selection"
    bind_run(
        out,
        {
            "sha256": hashes,
            "test": checksum,
            "batch_size": args.batch_size,
            "script": sha256(ROOT / "scripts/select_candidates.py"),
        },
    )
    models = load_models(resources(args.offline))
    for k, m in models.items():
        if k.endswith("_model"):
            m.to("cuda")
    metric = load_metric()
    results = []
    elapsed = 0
    for start in range(0, len(rows), 32):
        chunk = rows[start : start + 32]
        path = out / f"{start}.json"
        if not path.exists():
            before = time.monotonic()
            groups = [
                pool(
                    r["source"],
                    inputs["T5"][i],
                    inputs["Qwen"][i],
                    [inputs["S1"][i], inputs["S2"][i]],
                )
                for i, r in enumerate(chunk, start)
            ]
            winners = score_chunk(chunk, groups, metric, models, args.batch_size)
            atomic_json(path, {"rows": winners, "seconds": time.monotonic() - before})
        saved = read_json(path)
        if [r["S3"]["id"] for r in saved["rows"]] != ids[start : start + len(chunk)]:
            raise ValueError("Нарушено соответствие сохранённых решений")
        elapsed += saved["seconds"]
        results.extend(saved["rows"])
        logging.info("Поиск по J %d/%d, %.1f с", len(results), len(rows), elapsed)
    for system in SYSTEMS:
        records = [item[system] for item in results]
        dest = folder / system
        bind_run(dest, read_json(out / "config.json"))
        path = dest / f"{system}.jsonl"
        write_jsonl(path, records)
        report = {
            "system": system,
            "rows": len(rows),
            "predictions_sha256": sha256(path),
            "empty": sum(not r["prediction"] for r in records),
            "origins": dict(Counter(r["origin"].split(":")[0] for r in records)),
            "unique_candidates": sum(r["unique_candidates"] for r in records),
            "shared_selection_seconds": elapsed,
            **gpu_stats(),
        }
        atomic_json(dest / "generation.json", report)
        logging.info("%s", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    setup_logging(False)
    run(args)
