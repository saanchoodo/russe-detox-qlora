"""Generate two sets of eight samples from the quality-filtered adapter."""

import argparse
import json
import logging
import time

import torch
from peft import PeftModel
from transformers import set_seed

from common import ROOT, setup_logging, verify, write_jsonl, sha256
from generate import generation_config, unpack
from quality import CONFIG
from qwen import (
    atomic_json,
    bind_run,
    gpu_stats,
    load_base,
    messages,
    prompt_ids,
    read_json,
    tokenizer_for,
    verified_rows,
)

TEMPERATURES = (0.7, 1.0)
REPEATS = 8


@torch.inference_mode()
def batch(model, tokenizer, cfg, rows, seed):
    ids = [prompt_ids(tokenizer, messages(cfg, r["source"])) for r in rows]
    encoding = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(model.device)
    width = encoding.input_ids.shape[1]
    result = [{"id": r["id"], "candidates": []} for r in rows]
    for i, temp in enumerate(TEMPERATURES):
        set_seed(seed + i)
        options = generation_config(model, tokenizer, cfg["generation"]["max_new_tokens"])
        options.update(
            do_sample=True, num_return_sequences=REPEATS, top_k=0, top_p=0.95, temperature=temp
        )
        tokens = model.generate(**encoding, generation_config=options, use_model_defaults=False)
        for n, seq in enumerate(tokens[:, width:].tolist()):
            index = n // REPEATS
            out = unpack(rows[index], seq, tokenizer, options.eos_token_id)
            result[index]["candidates"].append(out["prediction"] if out["eos"] else "")
    return result


def run(args):
    cfg = read_json(CONFIG)
    training = ROOT / "runs/quality/training"
    (epoch,) = read_json(training / "training.json")["epochs"]
    adapter = training / epoch["folder"]
    verify(adapter / "adapter_model.safetensors", epoch["weights_sha256"])
    data, digest = verified_rows(args.split)
    if args.limit:
        data = data[: args.limit]
    folder = ROOT / "runs/candidates" / args.split
    info = {
        "config": cfg,
        "weights": epoch["weights_sha256"],
        "inputs": digest,
        "rows": len(data),
        "batch_size": args.batch_size,
        "temperatures": list(TEMPERATURES),
        "repeats": REPEATS,
        "top_p": 0.95,
    }
    bind_run(folder / "qwen", info)
    path = folder / "Qwen.jsonl"
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if [r["id"] for r in rows] != [r["id"] for r in data[: len(rows)]]:
            raise ValueError("Изменился порядок кандидатов Qwen")
        if (folder / "Qwen.json").exists():
            verify(path, read_json(folder / "Qwen.json")["sha256"])
            return
    tokenizer = tokenizer_for(cfg, args.offline)
    model = PeftModel.from_pretrained(load_base(cfg, args.offline), adapter).eval()
    for start in range(len(rows), len(data), args.batch_size):
        before = time.monotonic()
        chunk = batch(
            model, tokenizer, cfg, data[start : start + args.batch_size], cfg["seed"] + 2 * start
        )
        elapsed = time.monotonic() - before
        for r in chunk:
            r["seconds"] = elapsed / len(chunk)
        rows.extend(chunk)
        tmp = path.with_suffix(".tmp")
        write_jsonl(tmp, rows)
        tmp.replace(path)
        logging.info("Qwen %d/%d, %.1f с на батч", len(rows), len(data), elapsed)
    atomic_json(
        folder / "Qwen.json",
        {
            **info,
            "sha256": sha256(path),
            "generation_seconds": sum(r["seconds"] for r in rows),
            **gpu_stats(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Sources before sampling eight continuations each",
    )
    args = parser.parse_args()
    setup_logging(False)
    run(args)
