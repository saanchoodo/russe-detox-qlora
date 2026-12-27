"""S4: spend extra sampling budget on low-scoring inputs only, before final evaluation."""

import argparse
import json
import logging
import re
import time
from collections import Counter
from pathlib import Path

import torch

from common import ROOT, setup_logging, verify, write_jsonl, sha256
from evaluate import load_metric, load_models, resources
from qwen import atomic_json, bind_run, gpu_stats, read_json, verified_rows
from select_candidates import pool, read_pool, score_chunk
from t5_candidates import HASHES, draw, T5ForConditionalGeneration, T5Tokenizer

CANDIDATES = ROOT / "runs/candidates/test"
OUTPUT = ROOT / "runs/test/generation"
LIMIT = 0.90
SAMPLES = 256
SEED = 2026


def proofread(text, source):
    text = re.sub(r"\s+([,.:;?!])", r"\1", text.strip())
    text = re.sub(r"(?<!\d)([,:;.!?])(?=[а-яёА-ЯЁ])", r"\1 ", text)
    text = re.sub(r"\s+", " ", text)
    if not text:
        return text
    # Preserve case inside names, acronyms and quotations.
    if text[0].islower():
        text = text[0].upper() + text[1:]
    if text[-1].isalnum():
        text += "?" if source.rstrip().endswith("?") else "."
    return text


def extend(source, winner, known, additional):
    # Reuse the S3 winner instead of scoring unchanged texts for the second time.
    seen = set(known)
    result = {}
    if winner:
        result[winner] = {"S3": "incumbent"}
    new = pool(source, additional, [], [])
    for text in new:
        if text not in seen:
            result.setdefault(text, {"S3": "additional"})
    for text in [*known, *new]:
        clean = proofread(text, source)
        if clean and clean not in seen:
            result.setdefault(clean, {"S3": "proofread"})
    return result


def generate_more(rows, eligible, out, model_dir):
    for name, digest in HASHES.items():
        verify(model_dir / name, digest)
    tokenizer = T5Tokenizer.from_pretrained(model_dir, local_files_only=True, legacy=True)
    model = (
        T5ForConditionalGeneration.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            use_safetensors=False,
            weights_only=True,
        )
        .cuda()
        .eval()
    )
    results = {}
    seconds = 0
    for start in range(0, len(eligible), 2):
        indices = eligible[start : start + 2]
        path = out / "draws" / f"{start}.json"
        if not path.exists():
            before = time.monotonic()
            answers = draw(
                model,
                tokenizer,
                [rows[i]["source"] for i in indices],
                SAMPLES,
                512,
                SEED + indices[0],
            )
            atomic_json(
                path, {"indices": indices, "answers": answers, "seconds": time.monotonic() - before}
            )
        cached = read_json(path)
        if cached["indices"] != indices or any(len(x) != SAMPLES for x in cached["answers"]):
            raise ValueError("Нарушена привязка дополнительных кандидатов")
        results.update(zip(indices, cached["answers"], strict=True))
        seconds += cached["seconds"]
        if start % 40 == 0:
            logging.info(
                "Дополнительная генерация %d/%d, %.1f с", len(results), len(eligible), seconds
            )
    return results, seconds


def run(args):
    rows, checksum = verified_rows("test")
    ids = [r["id"] for r in rows]
    prev = OUTPUT / "S3"
    spec = read_json(prev / "config.json")
    if checksum != spec["test"]:
        raise ValueError("Разные входы S3 и S4")
    path = prev / "S3.jsonl"
    digest = read_json(prev / "generation.json")["predictions_sha256"]
    verify(path, digest)
    with path.open(encoding="utf-8") as f:
        winners = [json.loads(line) for line in f]
    if [r["id"] for r in winners] != ids:
        raise ValueError("Порядок S3 изменился")
    known = {}
    for name, count in (("T5", 128), ("Qwen", 16)):
        known[name] = read_pool(CANDIDATES / f"{name}.jsonl", spec["sha256"][name], ids, count)
    for name in ("S1", "S2"):
        known[name] = read_pool(OUTPUT / name / f"{name}.jsonl", spec["sha256"][name], ids)
    eligible = [i for i, w in enumerate(winners) if w["search_J"] is None or w["search_J"] < LIMIT]
    out = CANDIDATES / "expansion"
    config = {
        "test": checksum,
        "S3": digest,
        "threshold": LIMIT,
        "seed": SEED,
        "samples": SAMPLES,
        "model": HASHES,
        "code": sha256(ROOT / "scripts/expand.py"),
    }
    bind_run(out, config)
    extra, seconds = generate_more(rows, eligible, out, args.model_dir)
    torch.cuda.empty_cache()
    models = load_models(resources(args.offline))
    for k, m in models.items():
        if k.endswith("_model"):
            m.to("cuda")
    metric = load_metric()
    results = []
    search = 0
    for start in range(0, len(rows), 32):
        chunk = rows[start : start + 32]
        path = out / "winners" / f"{start}.json"
        if not path.exists():
            before = time.monotonic()
            options = []
            for i, r in enumerate(chunk, start):
                pool_s3 = pool(
                    r["source"], known["T5"][i], known["Qwen"][i], [known["S1"][i], known["S2"][i]]
                )
                options.append(
                    extend(r["source"], winners[i]["prediction"], pool_s3, extra.get(i, []))
                )
            selected = score_chunk(chunk, options, metric, models, 128)
            atomic_json(
                path, {"rows": [x["S3"] for x in selected], "seconds": time.monotonic() - before}
            )
        saved = read_json(path)
        results.extend(saved["rows"])
        search += saved["seconds"]
        logging.info("S4 %d/%d, отбор %.1f с", len(results), len(rows), search)
    if [r["id"] for r in results] != ids:
        raise ValueError("Порядок S4 изменился")
    dest = OUTPUT / "S4"
    bind_run(dest, config)
    path = dest / "S4.jsonl"
    write_jsonl(path, results)
    report = {
        "system": "S4",
        "rows": len(rows),
        "predictions_sha256": sha256(path),
        "empty": sum(not r["prediction"] for r in results),
        "expanded_rows": len(eligible),
        "origins": dict(Counter(r["origin"] for r in results)),
        "scored_candidates": sum(r["unique_candidates"] for r in results),
        "generation_seconds": seconds,
        "selection_seconds": search,
        **gpu_stats(),
    }
    atomic_json(dest / "generation.json", report)
    logging.info("%s", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".cache/teacher")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    setup_logging(False)
    run(args)
