"""Orchestrate the pilot, generation, QLoRA and dev-only model selection."""

import argparse
import logging
import os
import platform
import subprocess
import sys
from importlib.metadata import version

from common import ROOT, SIZES, setup_logging, verify
from qwen import (
    add_options,
    atomic_json,
    bind_run,
    cuda_dtype,
    gpu_stats,
    load_split,
    read_json,
    validate_config,
)


def launch(script, *args):
    logging.info("Запуск %s %s", script, " ".join(map(str, args)))
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], check=True)


def select(metrics, epochs):
    best = max(range(1, epochs + 1), key=lambda i: metrics[f"S1-epoch-{i}"]["J"])
    baseline = max(("Q0", "Q3"), key=lambda name: metrics[name]["J"])
    j = metrics[f"S1-epoch-{best}"]["J"]
    return {
        "selected_epoch": best,
        "adapter": f"training/epoch-{best}",
        "best_prompt": baseline,
        "delta_J_vs_best_prompt": j - metrics[baseline]["J"],
        "delta_J_vs_Q0": j - metrics["Q0"]["J"],
        "metrics": metrics,
    }


def score_dev(folder, epochs, offline):
    metrics = {}
    for name in ["Q0", "Q3"] + [f"S1-epoch-{i}" for i in range(1, epochs + 1)]:
        src = folder / "generation" / name
        pred = src / f"{name}.jsonl"
        report = read_json(src / "generation.json")
        if report["rows"] != SIZES["dev"]:
            raise ValueError(f"{name} — неполная генерация")
        verify(pred, report["predictions_sha256"])
        target = folder / "scores" / name
        summary = target / "summary.json"
        if not summary.exists() or not (target / "scores.jsonl").exists():
            launch("evaluate.py", "--predictions", pred, "--output", target, *offline)
        result = read_json(summary)
        if (
            result["split"] != "dev"
            or result["rows"] != SIZES["dev"]
            or result["predictions_sha256"] != report["predictions_sha256"]
        ):
            raise ValueError(f"{name} — результаты не соответствуют ответам")
        metrics[name] = result["metrics"]
        logging.info("dev %s %s", name, metrics[name])
    decision = select(metrics, epochs)
    atomic_json(folder / "selection.json", decision)
    logging.info(
        "Выбран %s, разница J с %s %+.4f",
        decision["adapter"],
        decision["best_prompt"],
        decision["delta_J_vs_best_prompt"],
    )
    return decision


def run(args):
    cfg = read_json(args.config)
    validate_config(cfg)
    folder = args.run_dir.resolve()
    offline = ["--offline"] if args.offline else []
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if args.stage != "score":
        dtype = cuda_dtype()
        packages = {
            p: version(p)
            for p in ["torch", "transformers", "accelerate", "peft", "bitsandbytes", "tokenizers"]
        }
        logging.info("CUDA %s %s", gpu_stats()["device"], dtype)
    launch("prepare_data.py", *offline)
    spec = {"config": cfg, "data": {key: load_split(key)[1] for key in ("train", "dev")}}
    bind_run(folder, spec)
    options = ["--config", args.config.resolve(), *offline]
    if args.debug:
        options.append("--debug")

    def generate(system, root=folder, adapter=None, preview=False, replay=False):
        extra = ["--adapter", adapter] if adapter else []
        if preview:
            extra.append("--preview")
        if replay:
            extra.append("--verify-reload")
        launch("generate.py", *options, "--run-dir", root, "--system", system, *extra)

    if args.stage != "score":
        atomic_json(
            folder / "environment.json",
            {
                "python": platform.python_version(),
                "packages": packages,
                "dtype": str(dtype),
                "device": gpu_stats()["device"],
            },
        )
        for name in ("Q0", "Q3"):
            generate(name, preview=args.stage == "pilot")
        if args.stage == "pilot":
            launch("train.py", *options, "--run-dir", folder, "--pilot")
            pilot = folder / "pilot"
            generate("S1", pilot, pilot / "epoch-1", preview=True)
            generate("S1", pilot, pilot / "epoch-1", preview=True, replay=True)
            return
        launch("train.py", *options, "--run-dir", folder)
        training = read_json(folder / "training/training.json")
        for epoch in training["epochs"]:
            adapter = folder / "training" / epoch["folder"]
            verify(adapter / "adapter_model.safetensors", epoch["weights_sha256"])
            generate("S1", adapter=adapter)
            if args.stage == "gpu":
                generate("S1", adapter=adapter, replay=True)
    if args.stage in ("score", "all"):
        decision = score_dev(folder, cfg["training"]["epochs"], offline)
        if args.stage == "all":
            generate("S1", adapter=folder / decision["adapter"], replay=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--stage", choices=["pilot", "gpu", "score", "all"], default="all")
    args = parser.parse_args()
    setup_logging(args.debug)
    try:
        run(args)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        logging.error("%s", error)
        raise SystemExit(1)
