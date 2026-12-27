import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed

from evaluate import read_answers
from generate import demonstrations, generate, unpack
from qwen import CONFIG, bind_run, encode_pair, messages, prompt_ids, read_json


@pytest.fixture
def cfg():
    cfg = read_json(CONFIG)
    cfg.update(instruction="system")
    cfg["generation"].update(batch_size=2, max_new_tokens=3)
    cfg["training"].update(microbatch=2, accumulation=2, learning_rate=0.005, save_every=1)
    cfg["training"]["lora"].update(r=4, lora_alpha=8)
    return cfg


@pytest.fixture
def tokenizer():
    vocab = "PAD END UNK system user assistant a b c d yes no".split()
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="UNK"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="PAD",
        eos_token="END",
        unk_token="UNK",
        padding_side="left",
        chat_template=(
            "{% for m in messages %}{{ m.role }} {{ m.content }} END {% endfor %}"
            "{% if add_generation_prompt %}assistant {% endif %}"
        ),
    )


@pytest.fixture
def rows():
    return [
        {"id": f"train:{i}", "source": "a b" if i % 2 else "c", "references": ["yes", "no", "yes"]}
        for i in range(9)
    ]


def tiny():
    set_seed(123)
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=12,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=32,
            max_position_embeddings=128,
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=0,
        )
    )


def test_prompts_and_mask(cfg, tokenizer, rows):
    examples = demonstrations(cfg, rows)
    chat = messages(cfg, "d", examples)
    assert [m["role"] for m in chat] == ["system"] + 3 * ["user", "assistant"] + ["user"]
    assert [m["content"] for m in chat if m["role"] == "assistant"] == ["yes"] * 3
    assert len(messages(cfg, "d")) == 2
    ids, labels = encode_pair(tokenizer, cfg, rows[0], "yes")
    prefix = prompt_ids(tokenizer, messages(cfg, "c"))
    assert ids[: len(prefix)] == prefix
    assert labels == [-100] * len(prefix) + [10, 1]
    cfg["training"]["max_length"] = len(ids) - 1
    with pytest.raises(ValueError):
        encode_pair(tokenizer, cfg, rows[0], "yes")
    cfg["demonstrations"][0] = "dev:0"
    with pytest.raises(ValueError):
        demonstrations(cfg, rows)


def test_resume_generation_and_alignment(tmp_path, cfg, tokenizer, rows):
    model = tiny().eval()
    dev = [dict(row, id=f"dev:{i}") for i, row in enumerate(rows[:5])]
    path = tmp_path / "Q3.jsonl"
    demos = demonstrations(cfg, rows)
    first = generate(model, tokenizer, cfg, demos, dev, path, 2)
    result = generate(model, tokenizer, cfg, demos, dev, path, len(dev))
    assert result[:2] == first
    assert len(read_answers(path, dev, "dev")) == 5
    assert all(r["generated_tokens"] <= 3 for r in result)
    assert unpack(dev[0], [1, 0, 0], tokenizer, [1])["prediction"] == ""
    path.write_text(json.dumps(result[2]) + "\n")
    with pytest.raises(ValueError):
        generate(model, tokenizer, cfg, demos, dev, path, len(dev))


def test_config_guard(tmp_path, cfg):
    bind_run(tmp_path, cfg)
    bind_run(tmp_path, cfg)
    cfg["seed"] += 1
    with pytest.raises(ValueError):
        bind_run(tmp_path, cfg)


def test_training_resume_reload_and_rotation(tmp_path, cfg, tokenizer, rows, monkeypatch):
    peft = pytest.importorskip("peft")
    import train

    cfg["training"]["references"] = "rotate"
    data = train.encode_train(tokenizer, cfg, rows, 0)
    assert data[0] != train.encode_train(tokenizer, cfg, rows, 1)[0]
    batch = train.collate(data[:2], 0, "cpu")
    assert batch["labels"][0, -1] == -100 and batch["attention_mask"][0, -1] == 0

    def execute(folder):
        folder.mkdir(exist_ok=True)
        model = train.adapter_model(tiny(), cfg["training"])
        state = train.fit(model, tokenizer, cfg, rows, folder, torch.float32)
        return model, state

    direct, expected = execute(tmp_path / "direct")
    assert expected["step"] == 6 and len(expected["epochs"]) == 2
    assert 0 < expected["trainable"] < expected["parameters"]
    saved = train.checkpoint

    def interrupted(*args):
        saved(*args)
        if args[1]["step"] == 4:
            raise InterruptedError

    out = tmp_path / "resumed"
    monkeypatch.setattr(train, "checkpoint", interrupted)
    with pytest.raises(InterruptedError):
        execute(out)
    monkeypatch.setattr(train, "checkpoint", saved)
    resumed, state = execute(out)
    assert state["history"] == expected["history"]
    fresh = peft.PeftModel.from_pretrained(tiny(), out / "epoch-2")
    with torch.inference_mode():
        logits = direct.eval()(**batch).logits
        torch.testing.assert_close(resumed.eval()(**batch).logits, logits)
        torch.testing.assert_close(fresh.eval()(**batch).logits, logits)
    assert generate(fresh.eval(), tokenizer, cfg, [], rows[:1], out / "out.jsonl", 1)


def test_dev_selection_tie_break():
    from experiment import select

    metrics = {
        k: {"J": j}
        for k, j in zip(["Q0", "Q3", "S1-epoch-1", "S1-epoch-2"], [0.6, 0.7, 0.55, 0.55])
    }
    decision = select(metrics, 2)
    assert decision["selected_epoch"] == 1
    assert decision["best_prompt"] == "Q3"
    assert decision["delta_J_vs_best_prompt"] == pytest.approx(-0.15)


def test_pilot_to_dev_workflow(tmp_path, cfg, tokenizer, rows, monkeypatch):
    pytest.importorskip("peft")
    import argparse
    from pathlib import Path
    import experiment
    import generate as generation
    import train
    from common import sha256, write_json

    dev = [dict(rows[i % len(rows)], id=f"dev:{i}") for i in range(35)]
    data = {"dev": dev, "train": rows}
    monkeypatch.setitem(experiment.SIZES, "dev", len(dev))
    monkeypatch.setattr(experiment, "version", lambda pkg: "fixture")
    for module in (generation, train, experiment):
        monkeypatch.setattr(module, "cuda_dtype", lambda: torch.float32)
        monkeypatch.setattr(module, "load_split", lambda key: (data[key], key))
    for module in (generation, train):
        monkeypatch.setattr(module, "load_base", lambda *args: tiny())
        monkeypatch.setattr(module, "tokenizer_for", lambda *args: tokenizer)

    config_path = tmp_path / "fixture.json"
    write_json(config_path, cfg)
    out = tmp_path / "run"

    def launch(script, *argv):
        def arg(key):
            return argv[argv.index(key) + 1]

        args = argparse.Namespace(config=config_path, offline=True, check_data=False)
        if script == "prepare_data.py":
            return
        if script == "evaluate.py":
            pred = Path(arg("--predictions"))
            dest = Path(arg("--output"))
            assert len(read_answers(pred, dev, "dev")) == len(dev)
            write_json(
                dest / "summary.json",
                {
                    "predictions_sha256": sha256(pred),
                    "rows": len(dev),
                    "split": "dev",
                    "metrics": {"J": 0.1},
                },
            )
            (dest / "scores.jsonl").touch()
            return
        args.run_dir = arg("--run-dir")
        if script == "train.py":
            args.pilot = "--pilot" in argv
            train.run(args)
        elif script == "generate.py":
            args.adapter = arg("--adapter") if "--adapter" in argv else None
            args.system = arg("--system")
            args.preview = "--preview" in argv
            args.verify_reload = "--verify-reload" in argv
            generation.run(args)
        else:
            pytest.fail(script)

    monkeypatch.setattr(experiment, "launch", launch)
    args = argparse.Namespace(
        config=config_path, run_dir=out, offline=False, stage="pilot", debug=False
    )
    experiment.run(args)
    pilot = read_json(out / "pilot/training.json")
    assert pilot["step"] == 32
    assert pilot["probe_after"] < pilot["probe_before"]
    assert read_json(out / "generation/Q3/generation.json")["rows"] == 32
    args.stage = "all"
    experiment.run(args)
    assert read_json(out / "selection.json")["adapter"] == "training/epoch-1"
    assert read_json(out / "generation/S1-epoch-1/generation.json")["verified_reload_rows"] == 32
    assert read_json(out / "generation/Q3/generation.json")["rows"] == len(dev)
    args.stage = "score"
    experiment.run(args)


def test_nf4_checkpointing_on_small_cpu_model(tmp_path, cfg):
    pytest.importorskip("peft")
    pytest.importorskip("bitsandbytes")
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from train import adapter_model, train_step

    set_seed(42)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=128,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=128,
        )
    )
    model.save_pretrained(tmp_path)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32,
    )
    base = AutoModelForCausalLM.from_pretrained(
        tmp_path,
        device_map={"": "cpu"},
        quantization_config=quantization,
        torch_dtype=torch.float32,
    )
    model = adapter_model(base, cfg["training"]).train()
    assert model.is_loaded_in_4bit and model.is_gradient_checkpointing
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.005)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    examples = [([2, 4, 8, 1], [-100, -100, 8, 1])] * 3
    loss = [
        train_step(model, examples, 0, cfg["training"], optimizer, scaler, torch.float32)
        for _ in range(5)
    ]
    assert loss[-1] < loss[0]
