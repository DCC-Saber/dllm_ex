#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: bash scripts/run_pipeline.sh --stage STAGE

Stages: check, prepare-sft, train-sft, eval-sft, prepare-rl, train-rl, eval-rl, all
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi
if [[ "${1:-}" != "--stage" || -z "${2:-}" || -n "${3:-}" ]]; then
  usage >&2
  exit 2
fi

STAGE="$2"
case "$STAGE" in
  check|prepare-sft|train-sft|eval-sft|prepare-rl|train-rl|eval-rl|all) ;;
  *) usage >&2; exit 2 ;;
esac

if [[ ! -f "$ROOT/.env" ]]; then
  echo "Missing $ROOT/.env. Copy .env.example and set external asset paths." >&2
  exit 2
fi

set -a
source "$ROOT/.env"
set +a
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PYTHON_BIN="${PYTHON_BIN:-python}"

run_stage() {
  case "$1" in
    check) "$PYTHON_BIN" scripts/check_runtime.py --stage check ;;
    prepare-sft)
      "$PYTHON_BIN" scripts/check_runtime.py --stage prepare-sft
      "$PYTHON_BIN" scripts/prepare_sft_data.py --input-json "$SFT_RAW_DATA" --output-dir "$SFT_DATA_DIR" --tokenizer-dir "$GPT2_TOKENIZER_DIR" --max_length 384 --max_prompt_len 128 --template legacy
      ;;
    train-sft) bash scripts/train_sft.sh ;;
    eval-sft) bash scripts/eval_sft.sh ;;
    prepare-rl)
      "$PYTHON_BIN" scripts/check_runtime.py --stage prepare-rl
      "$PYTHON_BIN" scripts/prepare_rl_data.py --raw-dir "$HH_DATA_DIR" --tokenizer-dir "$GPT2_TOKENIZER_DIR" --output-dir "$SEPO_DATA_DIR" --workers "${PREPARE_WORKERS:-12}"
      ;;
    train-rl) bash scripts/train_sepo.sh ;;
    eval-rl) bash scripts/eval_sepo.sh ;;
  esac
}

if [[ "$STAGE" == "all" ]]; then
  for current in check prepare-sft train-sft eval-sft prepare-rl train-rl eval-rl; do
    run_stage "$current"
  done
else
  run_stage "$STAGE"
fi
