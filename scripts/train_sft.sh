#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
set -a
source "$ROOT/.env"
set +a
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
"${PYTHON_BIN:-python}" scripts/check_runtime.py --stage train-sft
"${PYTHON_BIN:-python}" sedd_sft/train_sft.py --config configs/sft_dse_8ep.yaml --wandb
