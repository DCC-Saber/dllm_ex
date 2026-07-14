#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
set -a
source "$ROOT/.env"
set +a
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
CHECKPOINT="${SFT_EVAL_CHECKPOINT:-$OUTPUT_DIR/sft/checkpoints/best_step_9000.pt}"
EVAL_DIR="$OUTPUT_DIR/evaluations/sft"
mkdir -p "$EVAL_DIR"
"${PYTHON_BIN:-python}" scripts/check_runtime.py --stage eval-sft
"${PYTHON_BIN:-python}" sedd_sft/eval_chat.py --config configs/sft_dse_8ep.yaml --checkpoint "$CHECKPOINT" --steps 256 --max_new_tokens 256 --num_cases 10 --output "$EVAL_DIR/chat_10q.json"
"${PYTHON_BIN:-python}" sedd_sft/eval_mmlu.py --config configs/sft_dse_8ep.yaml --checkpoint "$CHECKPOINT" --mmlu_file "$MMLU_FILE" --steps 256 --max_new_tokens 256 --output "$EVAL_DIR/mmlu_256.json"
