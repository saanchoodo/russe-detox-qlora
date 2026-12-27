"""Shared experiment configuration, data, prompt formatting and single-GPU loading."""

import json
import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import PROCESSED, REVISION, ROOT, SIZES, verify, write_json

CONFIG = ROOT / "configs/qwen.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    write_json(tmp, value)
    tmp.replace(path)


def bind_run(folder, spec):
    path = folder / "config.json"
    if path.exists():
        if read_json(path) != spec:
            raise ValueError(f"Изменилась конфигурация {folder}. Укажите новый --run-dir.")
    else:
        atomic_json(path, spec)


def add_options(parser):
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/qwen42")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--debug", action="store_true")


def validate_config(cfg):
    tr, gen = cfg["training"], cfg["generation"]
    for key in ("microbatch", "accumulation", "epochs", "max_length", "save_every"):
        if not isinstance(tr[key], int) or tr[key] < 1:
            raise ValueError(f"Недопустимый параметр training.{key}")
    if tr["references"] not in ("first", "rotate"):
        raise ValueError("references must be first or rotate")
    if not 0 <= tr["warmup_ratio"] < 1 or min(tr["learning_rate"], tr["max_grad_norm"]) <= 0:
        raise ValueError("Недопустимые параметры оптимизатора")
    if min(gen["batch_size"], gen["max_new_tokens"]) < 1:
        raise ValueError("Недопустимый размер батча или длина генерации")
    if not cfg["revision"] or not cfg["instruction"].strip():
        raise ValueError("Требуются ревизия модели и инструкция")


def load_split(name):
    if name not in ("train", "dev"):
        raise ValueError("Этапы 3–4 используют только train и dev")
    return verified_rows(name)


def verified_rows(name):
    if name not in SIZES:
        raise ValueError(f"Неизвестная выборка {name}")
    stats = read_json(PROCESSED / "stats.json")
    path = PROCESSED / f"{name}.jsonl"
    digest = stats["sha256"][path.name]
    verify(path, digest)
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if (
        stats["revision"] != REVISION
        or len(rows) != SIZES[name]
        or any(row["id"] != f"{name}:{i}" for i, row in enumerate(rows))
    ):
        raise ValueError(f"Проверьте подготовку {name}")
    return rows, digest


def messages(cfg, source, examples=()):
    chat = [{"role": "system", "content": cfg["instruction"]}]
    for row in examples:
        chat.append({"role": "user", "content": row["source"].strip()})
        chat.append({"role": "assistant", "content": row["references"][0]})
    chat.append({"role": "user", "content": source.strip()})
    return chat


def prompt_ids(tokenizer, chat):
    return tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)


def encode_pair(tokenizer, cfg, row, answer):
    chat = messages(cfg, row["source"])
    prefix = prompt_ids(tokenizer, chat)
    ids = tokenizer.apply_chat_template(
        chat + [{"role": "assistant", "content": answer}],
        tokenize=True,
        add_generation_prompt=False,
    )
    start = len(prefix)
    if ids[:start] != prefix or ids[start:].count(tokenizer.eos_token_id) != 1:
        raise ValueError(f"Шаблон чата не совпал для {row['id']}")
    end = ids.index(tokenizer.eos_token_id, start) + 1
    if end <= start + 1 or len(ids) > cfg["training"]["max_length"]:
        raise ValueError(f"Недопустимая длина {len(ids)} для {row['id']}, обрезка отключена")
    if tokenizer.decode(ids[start : end - 1], clean_up_tokenization_spaces=False) != answer:
        raise ValueError(f"Токены ответа не совпали с эталоном для {row['id']}")
    labels = [-100] * start + ids[start:end] + [-100] * (len(ids) - end)
    return ids, labels


def tokenizer_for(cfg, offline):
    return AutoTokenizer.from_pretrained(
        cfg["model"], revision=cfg["revision"], local_files_only=offline, padding_side="left"
    )


def cuda_dtype():
    if not torch.cuda.is_available():
        raise RuntimeError("Нужна NVIDIA GPU и сборка PyTorch с CUDA. Проверьте nvidia-smi.")
    return (
        torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    )


def gpu_stats():
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    return {
        "device": torch.cuda.get_device_name(0),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
    }


def load_base(cfg, offline):
    dtype = cuda_dtype()
    logging.info("Загрузка %s %s, NF4, %s", cfg["model"], cfg["revision"], dtype)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"],
        revision=cfg["revision"],
        local_files_only=offline,
        torch_dtype=dtype,
        device_map={"": 0},
        quantization_config=quantization,
        use_safetensors=True,
    )
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Ожидалась 4-битная модель")
    return model
