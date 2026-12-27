"""Generate frozen RUSSE test predictions. Does not evaluate or tune on test."""

import argparse
import logging
import os
import sys
import subprocess
from pathlib import Path

import generate
from common import ROOT, setup_logging, verify
from qwen import CONFIG, read_json, verified_rows, bind_run, cuda_dtype


def check_inputs(plan, config_path, training):
    verify(config_path, plan["config"])
    for split in ("train", "dev", "test"):
        rows, digest = verified_rows(split)
        if digest != plan[split]:
            raise ValueError(f"Изменилась выборка {split}")
    adapter = training / plan["adapter"]
    for filename, checksum in plan["adapter_files"].items():
        verify(adapter / filename, checksum)
    return (rows, digest), adapter


def run(args):
    plan = read_json(ROOT / "configs/final.json")
    evaluation, adapter = check_inputs(plan, CONFIG, args.training)
    if args.check:
        logging.info("Входы и адаптер соответствуют протоколу")
        return
    if args.system is None:
        for name in plan["systems"]:
            if name in ("B0", "B1"):
                continue
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--system", name], check=True)
        return
    bind_run(args.run_dir, {"plan": plan, "dtype": str(cuda_dtype())})
    args.config = CONFIG
    args.preview = False
    args.verify_reload = False
    args.adapter = adapter if args.system == "S1" else None
    generate.run(args, evaluation=evaluation, name_override=args.system)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("Q0", "Q3", "S1"))
    parser.add_argument("--training", type=Path, default=ROOT / "runs/qwen42")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/test")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    setup_logging(False)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        logging.error("%s", error)
        raise SystemExit(1)
