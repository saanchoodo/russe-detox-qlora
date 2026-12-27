"""Single-GPU QLoRA with response-only loss and restartable optimizer steps."""

import argparse
import logging
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import get_linear_schedule_with_warmup, set_seed

from common import setup_logging, sha256
from qwen import (
    add_options,
    atomic_json,
    bind_run,
    cuda_dtype,
    encode_pair,
    gpu_stats,
    load_base,
    load_split,
    read_json,
    tokenizer_for,
    validate_config,
)


def encode_train(tokenizer, cfg, rows, epoch):
    strategy = cfg["training"]["references"]
    encoded = []
    for i, row in enumerate(rows):
        refs = list(dict.fromkeys(row["references"]))
        idx = 0 if strategy == "first" else (cfg["seed"] + i + epoch) % len(refs)
        encoded.append(encode_pair(tokenizer, cfg, row, refs[idx]))
    return encoded


def collate(examples, pad, device):
    width = max(len(ids) for ids, _ in examples)
    tokens, masks, labels = [], [], []
    for ids, target in examples:
        extra = width - len(ids)
        tokens.append(ids + [pad] * extra)
        masks.append([1] * len(ids) + [0] * extra)
        labels.append(target + [-100] * extra)
    return {
        key: torch.tensor(values, device=device)
        for key, values in (("input_ids", tokens), ("attention_mask", masks), ("labels", labels))
    }


def adapter_model(base, params):
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", bias="none", **params["lora"]))
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    if not names or any("lora_" not in name for name in names):
        raise ValueError("Только параметры LoRA должны обучаться")
    return model


def train_step(model, examples, pad, params, optimizer, scaler, dtype):
    size = params["microbatch"]
    device = model.device
    targets = sum(sum(t != -100 for t in labels) for _, labels in examples)
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for start in range(0, len(examples), size):
        chunk = examples[start : start + size]
        count = sum(sum(t != -100 for t in labels) for _, labels in chunk)
        batch = collate(chunk, pad, device)
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            loss = model(**batch).loss * (count / targets)
        scaler.scale(loss).backward()
        total += loss.detach()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(
        optimizer.param_groups[0]["params"], params["max_grad_norm"]
    )
    if not scaler.is_enabled() and not torch.isfinite(norm):
        raise FloatingPointError("Неконечный градиент")
    previous = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < previous:
        return None
    return total.item()


def checkpoint(path, state, model, optimizer, scheduler, scaler):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "state": state,
            "params": {
                name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad
            },
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if model.device.type == "cuda" else None,
        },
        tmp,
    )
    tmp.replace(path)


def restore(path, model, optimizer, scheduler, scaler):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != saved["params"].keys():
        raise ValueError("Параметры адаптера не совпали")
    with torch.no_grad():
        for name, p in trainable.items():
            p.copy_(saved["params"][name])
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    scaler.load_state_dict(saved["scaler"])
    torch.set_rng_state(saved["rng"])
    if saved["cuda_rng"] is not None:
        torch.cuda.set_rng_state(saved["cuda_rng"])
    logging.info("Восстановлен шаг %d", saved["state"]["step"])
    return saved["state"]


@torch.inference_mode()
def probe_loss(model, batch, dtype):
    model.eval()
    with torch.autocast(model.device.type, dtype=dtype, enabled=model.device.type == "cuda"):
        value = model(**batch).loss.item()
    model.train()
    return value


def fit(model, tokenizer, cfg, rows, out, dtype, pilot=False):
    params = cfg["training"]
    batch_size = params["microbatch"] * params["accumulation"]
    epochs = 1 if pilot else params["epochs"]
    steps = 32 if pilot else math.ceil(len(rows) / batch_size)
    total = epochs * steps
    trainable, all_params = model.get_nb_trainable_parameters()
    logging.info("Параметры LoRA %d из %d. План %d обновлений", trainable, all_params, total)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=params["learning_rate"],
        weight_decay=0,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, math.ceil(total * params["warmup_ratio"]), total
    )
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    state_path = out / "resume.pt"
    state = {
        "step": 0,
        "epochs": [],
        "history": [],
        "trainable": trainable,
        "parameters": all_params,
        "timed_tokens": 0,
        "timed_seconds": 0.0,
    }
    model.train()
    if state_path.exists():
        state = restore(state_path, model, optimizer, scheduler, scaler)

    for epoch in range(state["step"] // steps, epochs):
        data = encode_train(tokenizer, cfg, rows, epoch)
        longest = max(data, key=lambda x: len(x[0]))
        logging.info("Эпоха %d. Максимум %d токенов", epoch + 1, len(longest[0]))
        order = list(range(len(data)))
        random.Random(cfg["seed"] + epoch).shuffle(order)
        if pilot:
            probe = collate(
                [data[i] for i in order[: params["microbatch"]]],
                tokenizer.pad_token_id,
                model.device,
            )
            if state["step"] == 0:
                state["probe_before"] = probe_loss(model, probe, dtype)
        for step in range(state["step"] % steps, steps):
            start = step * batch_size
            if pilot:
                examples = [data[order[i % len(order)]] for i in range(start, start + batch_size)]
                if step == 0:
                    examples[: params["microbatch"]] = [longest] * params["microbatch"]
            else:
                examples = [data[i] for i in order[start : start + batch_size]]
            before = time.monotonic()
            for _ in range(16):
                loss = train_step(
                    model, examples, tokenizer.pad_token_id, params, optimizer, scaler, dtype
                )
                if loss is not None:
                    break
                logging.warning("Переполнение FP16, повтор батча с меньшим масштабом")
            if loss is None or not math.isfinite(loss):
                raise FloatingPointError("Обучение нестабильно")
            lr = scheduler.get_last_lr()[0]
            scheduler.step()
            seconds = time.monotonic() - before
            state["step"] += 1
            if state["step"] > 2:
                state["timed_tokens"] += sum(len(ids) for ids, _ in examples)
                state["timed_seconds"] += seconds
            state["history"].append({"step": state["step"], "loss": loss, "lr": lr})
            if state["step"] % 10 == 0 or step == 0:
                logging.info("Шаг %d/%d loss=%.4f lr=%.2g", state["step"], total, loss, lr)
            if step + 1 == steps:
                dest = out / f"epoch-{epoch + 1}"
                model.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
                state["epochs"].append(
                    {
                        "epoch": epoch + 1,
                        "folder": dest.name,
                        "weights_sha256": sha256(dest / "adapter_model.safetensors"),
                        "mean_step_loss": sum(x["loss"] for x in state["history"][-steps:]) / steps,
                    }
                )
                if pilot:
                    state["probe_after"] = probe_loss(model, probe, dtype)
                    if state["probe_after"] >= state["probe_before"]:
                        logging.warning("Пилот не показал снижения loss на контрольном батче train")
            if step + 1 == steps or state["step"] % params["save_every"] == 0:
                state.update(gpu_stats())
                checkpoint(state_path, state, model, optimizer, scheduler, scaler)
                atomic_json(out / "progress.json", state)

    if state["timed_seconds"]:
        state["tokens_per_second"] = state["timed_tokens"] / state["timed_seconds"]
    atomic_json(out / "training.json", state)
    return state


def run(args):
    cfg = read_json(args.config)
    validate_config(cfg)
    rows, digest = load_split("train")
    extra = {}
    if "filter" in cfg:
        from quality import selected
        rows, extra["labels"] = selected(rows, digest, cfg["filter"])
    if args.check_data:
        tokenizer = tokenizer_for(cfg, args.offline)
        epochs = 1 if cfg["training"]["references"] == "first" else cfg["training"]["epochs"]
        for epoch in range(epochs):
            data = encode_train(tokenizer, cfg, rows, epoch)
            lengths = [len(ids) for ids, _ in data]
            logging.info(
                "Проверены маски %d примеров. Длины %d–%d, сумма %d",
                len(data),
                min(lengths),
                max(lengths),
                sum(lengths),
            )
        return
    dtype = cuda_dtype()
    out = args.run_dir / ("pilot" if args.pilot else "training")
    bind_run(out, {"config": cfg, "train": digest, "dtype": str(dtype), "pilot": args.pilot, **extra})
    if (out / "training.json").exists():
        logging.info("Обучение завершено ранее в %s", out)
        return
    set_seed(cfg["seed"])
    tokenizer = tokenizer_for(cfg, args.offline)
    model = adapter_model(load_base(cfg, args.offline), cfg["training"])
    state = fit(model, tokenizer, cfg, rows, out, dtype, args.pilot)
    logging.info(
        "Готово %s, шагов %s, токенов/с %s", out, state["step"], state.get("tokens_per_second")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--pilot", action="store_true", help="32 optimizer steps in a separate folder"
    )
    mode.add_argument(
        "--check-data", action="store_true", help="Validate all labels without model weights"
    )
    args = parser.parse_args()
    setup_logging(args.debug)
    run(args)
