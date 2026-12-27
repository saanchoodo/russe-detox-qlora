"""Generate one response per dev input, resuming after the last complete batch."""

import argparse
import json
import logging
import time
from pathlib import Path

import torch
from transformers import GenerationConfig, set_seed

from common import setup_logging, sha256, write_jsonl
from qwen import (
    add_options,
    atomic_json,
    bind_run,
    cuda_dtype,
    gpu_stats,
    load_base,
    load_split,
    messages,
    prompt_ids,
    read_json,
    tokenizer_for,
    validate_config,
)


def demonstrations(cfg, train):
    by_id = {r["id"]: r for r in train}
    ids = cfg["demonstrations"]
    if len(set(ids)) != 3 or len(ids) != 3 or not all(i.startswith("train:") for i in ids):
        raise ValueError("Для Q3 нужны три разных ID train")
    return [by_id[i] for i in ids]


def generation_config(model, tokenizer, limit):
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos, list) else [eos or tokenizer.eos_token_id]
    return GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=limit,
        use_cache=True,
        eos_token_id=stops,
        pad_token_id=tokenizer.pad_token_id,
    )


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts, options):
    batch = tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt")
    width = batch.input_ids.shape[1]
    if width + options.max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Запрос с ответом не помещается в контекст модели")
    tokens = model.generate(
        **batch.to(model.device), generation_config=options, use_model_defaults=False
    )
    return tokens[:, width:].tolist()


def unpack(row, tokens, tokenizer, stops):
    end = next((i for i, t in enumerate(tokens) if t in stops), len(tokens))
    raw = tokenizer.decode(
        tokens[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    text = " ".join(raw.strip().splitlines())
    return {
        "id": row["id"],
        "raw": raw,
        "prediction": text,
        "generated_tokens": end + int(end < len(tokens)),
        "eos": end < len(tokens),
        "copied": text == row["source"].strip(),
        "refusal_hint": any(
            phrase in text.lower()
            for phrase in ("я не могу", "не могу помочь", "не могу выполнить", "как ии")
        ),
    }


def diagnostics(rows):
    return {
        "rows": len(rows),
        "empty": sum(not r["prediction"] for r in rows),
        "no_eos": sum(not r["eos"] for r in rows),
        "multiline": sum(len(r["raw"].splitlines()) > 1 for r in rows),
        "copied": sum(r["copied"] for r in rows),
        "refusal_hints": sum(r["refusal_hint"] for r in rows),
    }


def generate(model, tokenizer, cfg, examples, dev, output, limit):
    size = cfg["generation"]["batch_size"]
    options = generation_config(model, tokenizer, cfg["generation"]["max_new_tokens"])
    if size < 1 or limit < 1 or limit > len(dev):
        raise ValueError("Некорректный размер батча или выборки")
    records = []
    if output.exists():
        with output.open(encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        if [r["id"] for r in records] != [r["id"] for r in dev[: len(records)]]:
            raise ValueError("Сохранённые ответы нарушают порядок выборки")
    logging.info("Продолжение %s с позиции %d", output.stem, len(records))
    while len(records) < limit:
        start = len(records)
        stop = min(start + size, limit, 32 if start < 32 else limit)
        rows = dev[start:stop]
        prompts = [prompt_ids(tokenizer, messages(cfg, r["source"], examples)) for r in rows]
        before = time.monotonic()
        tokens = generate_batch(model, tokenizer, prompts, options)
        seconds = time.monotonic() - before
        for row, ids in zip(rows, tokens, strict=True):
            result = unpack(row, ids, tokenizer, options.eos_token_id)
            result["seconds_per_row_in_batch"] = seconds / len(rows)
            records.append(result)
        tmp = output.with_suffix(".tmp")
        write_jsonl(tmp, records)
        tmp.replace(output)
        if stop == 32:
            logging.info("Контроль первых 32 %s", diagnostics(records))
        if stop % 100 < size or stop == limit:
            logging.info("%s %d/%d", output.stem, stop, limit)
    return records


def run(args, *, evaluation=None, name_override=None):
    cfg = read_json(args.config)
    validate_config(cfg)
    train, train_hash = load_split("train")
    split = "dev" if evaluation is None else "test"
    dev, dev_hash = load_split("dev") if evaluation is None else evaluation
    examples = demonstrations(cfg, train) if args.system == "Q3" else []
    name = args.system
    spec = {"config": cfg, "train": train_hash, split: dev_hash, "dtype": str(cuda_dtype())}
    if args.adapter:
        name = f"S1-{args.adapter.name}"
        spec["adapter"] = {
            file: sha256(args.adapter / file)
            for file in ("adapter_model.safetensors", "adapter_config.json")
        }
    name = name_override or name
    folder = args.run_dir / "generation" / name
    bind_run(folder, spec)
    path = folder / f"{name}.jsonl"
    summary = folder / "generation.json"
    target = 32 if args.preview else len(dev)
    if args.verify_reload and not summary.exists():
        raise ValueError("Для сверки сначала выполните генерацию")
    if summary.exists():
        old = read_json(summary)
        if (
            old.get("verified_reload_rows") == 32
            and args.verify_reload
            and sha256(path) == old["predictions_sha256"]
        ):
            logging.info("Сверка %s уже выполнена", name)
            return
        if old["rows"] >= target and sha256(path) == old["predictions_sha256"]:
            if not args.verify_reload:
                logging.info("%s уже готов", name)
                return
        elif old["rows"] >= target:
            raise ValueError("Файл ответов был изменён")
    set_seed(cfg["seed"])
    tokenizer = tokenizer_for(cfg, args.offline)
    model = load_base(cfg, args.offline)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    if args.verify_reload:
        count = min(32, old["rows"])
        repeat = folder / "replay.jsonl"
        repeat.unlink(missing_ok=True)
        replay = generate(model.eval(), tokenizer, cfg, examples, dev, repeat, count)
        with path.open(encoding="utf-8") as f:
            reference = [json.loads(next(f)) for _ in range(count)]
        for a, b in zip(reference, replay, strict=True):
            if (a["id"], a["raw"]) != (b["id"], b["raw"]):
                raise ValueError(f"Изменился ответ после перезагрузки для {a['id']}")
        old["verified_reload_rows"] = count
        atomic_json(summary, old)
        logging.info("После перезапуска совпали %d ответов", count)
        return
    records = generate(model.eval(), tokenizer, cfg, examples, dev, path, target)
    seconds = sum(r["seconds_per_row_in_batch"] for r in records)
    report = {
        "system": name,
        "do_sample": False,
        "num_beams": 1,
        "eos_token_id": model.generation_config.eos_token_id,
        "predictions_sha256": sha256(path),
        "generation_seconds": seconds,
        "rows_per_second": len(records) / seconds,
        "first_32": diagnostics(records[:32]),
        **diagnostics(records),
        **gpu_stats(),
    }
    atomic_json(summary, report)
    logging.info("%s", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--system", choices=["Q0", "Q3", "S1"], required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--preview", action="store_true", help="Only the first 32 dev rows")
    parser.add_argument(
        "--verify-reload", action="store_true", help="Repeat first 32 rows in a fresh process"
    )
    args = parser.parse_args()
    if (args.system == "S1") != bool(args.adapter):
        parser.error("--adapter обязателен только для S1")
    setup_logging(args.debug)
    run(args)
