#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
mkdir -p logs
exec > >(tee -a logs/experiment.log) 2>&1

if ! command -v nvidia-smi >/dev/null || ! nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv; then
    echo "Не обнаружена NVIDIA GPU. Запустите скрипт на машине с CUDA." >&2
    exit 1
fi

if [[ ! -x .venv-gpu/bin/python ]]; then
    if command -v python3.11 >/dev/null; then
        python3.11 -m venv .venv-gpu
    elif command -v uv >/dev/null; then
        uv venv --python 3.11 --seed .venv-gpu
    else
        echo "Нужны python3.11 с venv или uv." >&2
        exit 1
    fi
fi
python=.venv-gpu/bin/python
if [[ " $* " != *" --offline "* ]]; then
    "$python" -m pip install --disable-pip-version-check -r requirements/gpu.txt
fi
"$python" -m pip check
"$python" scripts/experiment.py "$@"
