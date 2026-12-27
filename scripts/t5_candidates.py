"""Generate independent ruT5 candidate pools. No fitting, scoring or ranking."""

import argparse
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import torch
import transformers
from transformers import GenerationConfig, T5ForConditionalGeneration, T5Tokenizer

from common import ROOT, setup_logging, verify
from qwen import atomic_json, read_json, verified_rows

MODEL = "orzhan/rut5-base-detox-v2"
REVISION = "dd6cb8d1ea4d90179053779fe377139f94e23018"
HASHES = {
    "pytorch_model.bin": "ed890ad90ee0bc40ef22a729000031cebefeb42566c8c46e23b69a601bbdb777",
    "spiece.model": "c43d5d89523c7b40603a3164ce65244b8f604adea7c191ab7ce55f3ef3907700",
    "config.json": "751a47deb9a50c3dc8dc0fc66d14653c70aa1343f990e30ece254c973eac6825",
    "tokenizer_config.json": "b0c5dee2f3c26e3af4b6b283b5d185a61ecf5dece96aa826a3343c37dbe98ccd",
    "special_tokens_map.json": "4720c0fddbe4c5991334f85ad7073d9bd0a294a8ba4641a2f8dab614ca825949",
}
TEMPERATURES = (0.85, 1.0, 1.15, 1.35)
MAX_NEW = 64
TOP_K = 50


class CandidateTemperatures:
    """One argmax slot, then interleaved temperatures for each source in one pass."""

    def __init__(self, slots, vocab, device):
        self.vocab = vocab
        self.greedy = slots.start == 0
        self.stride = len(slots)
        self.temp = torch.tensor(
            [TEMPERATURES[(i - 1) % len(TEMPERATURES)] if i else 1.0 for i in slots],
            device=device,
        ).view(1, -1, 1)

    def __call__(self, input_ids, scores):
        # The model's padded LM head has more entries than the SentencePiece vocabulary.
        scores = scores.view(-1, self.stride, scores.size(-1)) / self.temp
        scores[:, :, self.vocab :] = -torch.inf
        if self.greedy:
            greedy = scores[:, 0]
            idx = greedy.argmax(-1, keepdim=True)
            greedy.fill_(-torch.inf).scatter_(1, idx, 0)
        return scores.flatten(0, 1)


@torch.inference_mode()
def draw(model, tokenizer, texts, samples, batch_size, seed):
    torch.manual_seed(seed)
    batch = tokenizer(texts, padding=True, add_special_tokens=True, return_tensors="pt")
    batch = batch.to(model.device)
    if batch.input_ids.shape[1] > model.config.n_positions:
        raise ValueError("Слишком длинный вход для ruT5")
    answers = [[] for _ in texts]
    width = max(1, batch_size // len(texts))
    for start in range(0, samples, width):
        slots = range(start, min(samples, start + width))
        config = GenerationConfig(
            decoder_start_token_id=model.config.decoder_start_token_id,
            eos_token_id=model.config.eos_token_id,
            pad_token_id=model.config.pad_token_id,
            max_new_tokens=MAX_NEW,
            use_cache=True,
            num_beams=1,
            do_sample=True,
            num_return_sequences=len(slots),
            top_k=TOP_K,
        )
        output = model.generate(
            **batch,
            generation_config=config,
            use_model_defaults=False,
            logits_processor=[CandidateTemperatures(slots, len(tokenizer), model.device)],
        )
        decoded = tokenizer.batch_decode(
            output.tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        if len(decoded) != len(texts) * len(slots):
            raise ValueError("Неверное число сгенерированных строк")
        for idx, text in enumerate(decoded):
            answers[idx // len(slots)].append(" ".join(text.strip().splitlines()))
    return answers


def resume(path, report, rows, spec):
    digest = hashlib.sha256()
    if not report.exists():
        if path.exists():
            raise ValueError("Для продолжения необходим T5.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)
        state = dict(spec=spec, rows=0, bytes=0, sha256=digest.hexdigest(), generation_seconds=0.0)
        atomic_json(report, state)
        return state, digest
    state = read_json(report)
    if state["spec"] != spec:
        raise ValueError("Настройки изменились. Укажите другой --run-dir")
    with path.open("rb+") as f:
        for i in range(state["rows"]):
            line = f.readline()
            digest.update(line)
            obj = json.loads(line)
            if obj["id"] != rows[i]["id"] or len(obj["candidates"]) != spec["samples"]:
                raise ValueError("Нарушена структура сохранённых кандидатов")
        if f.tell() != state["bytes"] or digest.hexdigest() != state["sha256"]:
            raise ValueError("Хеш кандидатов не соответствует контрольной точке")
        # A crash can leave an uncommitted batch after the last saved offset.
        if f.read(1):
            logging.warning("Восстановление после прерванной записи")
            f.truncate(state["bytes"])
    return state, digest


def generate(rows, target, folder, spec, load):
    path, report = folder / "T5.jsonl", folder / "T5.json"
    state, digest = resume(path, report, rows, spec)
    if target < state["rows"]:
        raise ValueError("Уже сохранено больше строк, чем задано в --limit")
    if target == state["rows"]:
        logging.info("Уже готовы %d строк", target)
        return
    model, tokenizer = load()
    size = max(1, spec["batch_size"] // spec["samples"])
    logging.info("Продолжение с %d, по %d исходников на шаг", state["rows"], size)
    with path.open("ab") as stream:
        while state["rows"] < target:
            start = state["rows"]
            stop = min(target, start + size)
            before = time.monotonic()
            pools = draw(
                model,
                tokenizer,
                [r["source"] for r in rows[start:stop]],
                spec["samples"],
                spec["batch_size"],
                spec["seed"] + start,
            )
            state["generation_seconds"] += time.monotonic() - before
            for row, pool in zip(rows[start:stop], pools, strict=True):
                item = {"id": row["id"], "candidates": pool}
                line = (json.dumps(item, ensure_ascii=False) + "\n").encode()
                stream.write(line)
                digest.update(line)
            stream.flush()
            os.fsync(stream.fileno())
            state.update(rows=stop, bytes=stream.tell(), sha256=digest.hexdigest())
            if model.device.type == "cuda":
                state["peak_allocated_bytes"] = max(
                    state.get("peak_allocated_bytes", 0), torch.cuda.max_memory_allocated()
                )
            atomic_json(report, state)
            if start == 0 or stop % 20 < size or stop == target:
                logging.info("T5 %d/%d, %.1f с", stop, target, state["generation_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".cache/teacher")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/candidates")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    setup_logging(args.debug)
    rows, checksum = verified_rows(args.split)
    target = len(rows) if args.limit is None else args.limit
    if not 1 <= target <= len(rows) or min(args.samples, args.batch_size) < 1:
        parser.error("Проверьте --limit, --samples и --batch-size")
    spec = dict(
        split=args.split,
        input_sha256=checksum,
        model=MODEL,
        revision=REVISION,
        files=HASHES,
        samples=args.samples,
        batch_size=args.batch_size,
        seed=args.seed,
        seed_rule="seed + first source index in batch",
        prefix="",
        greedy_first=True,
        temperatures=list(TEMPERATURES),
        max_new_tokens=MAX_NEW,
        top_k=TOP_K,
        dtype="bfloat16",
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )

    def load():
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Нужна CUDA с поддержкой BF16")
        logging.info("Проверка ruT5 %s, CUDA %s", REVISION, torch.cuda.get_device_name())
        for name, file_hash in HASHES.items():
            verify(args.model_dir / name, file_hash)
        tokenizer = T5Tokenizer.from_pretrained(args.model_dir, local_files_only=True, legacy=True)
        model = T5ForConditionalGeneration.from_pretrained(
            args.model_dir,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            use_safetensors=False,
            weights_only=True,
        )
        if model.config.eos_token_id != tokenizer.eos_token_id:
            raise ValueError("EOS модели и токенизатора не совпадают")
        return model.cuda().eval(), tokenizer

    logging.info(
        "ruT5 %s, torch %s, transformers %s",
        args.split,
        torch.__version__,
        transformers.__version__,
    )
    generate(rows, target, args.run_dir / args.split, spec, load)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        logging.error("%s", error)
        raise SystemExit(1)
