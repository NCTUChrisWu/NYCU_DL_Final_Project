#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

DATA_DISK="${DATA_DISK:-/media/zia/88d6caf3-71f2-49cd-b054-48a1711c5def}"
if [[ -d "$DATA_DISK" && -w "$DATA_DISK" ]]; then
  DEFAULT_HF_CACHE_DIR="$DATA_DISK/hf_cache"
  DEFAULT_MODEL_CACHE_DIR="$DATA_DISK/huggingface"
  DEFAULT_TMPDIR="$DATA_DISK/tmp"
  DEFAULT_CHECKPOINT_ROOT="$DATA_DISK/checkpoints/all_strategies_matched"
else
  DEFAULT_HF_CACHE_DIR="$PROJECT_ROOT/data/hf_cache"
  DEFAULT_MODEL_CACHE_DIR="$PROJECT_ROOT/data/model_cache"
  DEFAULT_TMPDIR="${TMPDIR:-/tmp}"
  DEFAULT_CHECKPOINT_ROOT="$PROJECT_ROOT/checkpoints/all_strategies_matched"
fi

export PIPE_HF_CACHE_DIR="${PIPE_HF_CACHE_DIR:-$DEFAULT_HF_CACHE_DIR}"
export HF_HOME="${HF_HOME:-$PIPE_HF_CACHE_DIR/home}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$PIPE_HF_CACHE_DIR}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$PIPE_HF_CACHE_DIR/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$PIPE_HF_CACHE_DIR/xet}"
export PIPE_MODEL_CACHE_DIR="${PIPE_MODEL_CACHE_DIR:-$DEFAULT_MODEL_CACHE_DIR}"
export TMPDIR="${TMPDIR:-$DEFAULT_TMPDIR}"
export PYTHONPATH="${PYTHONPATH:-$PROJECT_ROOT/framework}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$DEFAULT_CHECKPOINT_ROOT}"
OUTPUT_DIR="${OUTPUT_DIR:-results/interactive_demo}"
DEVICE="${DEVICE:-cuda}"
IMAGE_SIZE="${IMAGE_SIZE:-512}"
INFER_STEPS="${INFER_STEPS:-50}"
SEED="${SEED:-1234}"
USE_FP16="${USE_FP16:-0}"

FP32_FLAG=()
if [[ "$USE_FP16" != "1" ]]; then
  FP32_FLAG=(--fp32)
fi

"$PYTHON_BIN" framework/sourcecode/interactive_all_strategies_demo.py \
  --checkpoint-root "$CHECKPOINT_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --device "$DEVICE" \
  --image-size "$IMAGE_SIZE" \
  --steps "$INFER_STEPS" \
  --seed "$SEED" \
  "${FP32_FLAG[@]}" \
  "$@"
