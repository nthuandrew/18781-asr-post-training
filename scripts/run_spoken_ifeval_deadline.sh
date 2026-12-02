#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
EVAL_CONFIG=configs/audio_llm/qwen25_omni_spoken_ifeval_eval_deadline.yaml

run_if_missing() {
  local sentinel="$1"
  shift
  if [[ -e "$sentinel" ]]; then
    echo "[skip] $sentinel already exists"
    return
  fi
  echo "[run] $*"
  "$@"
}

# Produce comparable held-out numbers before spending the remaining time on RL.
run_if_missing outputs/qwen25_omni_spoken_ifeval_base_eval_deadline/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate --config "$EVAL_CONFIG"
run_if_missing outputs/qwen25_omni_spoken_ifeval_sft_eval_deadline/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate --config "$EVAL_CONFIG" \
  --adapter-path outputs/qwen25_omni_spoken_ifeval_sft_full/adapter \
  --output-dir outputs/qwen25_omni_spoken_ifeval_sft_eval_deadline
run_if_missing outputs/qwen25_omni_spoken_ifeval_dpo_eval_deadline/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate --config "$EVAL_CONFIG" \
  --adapter-path outputs/qwen25_omni_spoken_ifeval_dpo_full/adapter \
  --output-dir outputs/qwen25_omni_spoken_ifeval_dpo_eval_deadline

run_if_missing outputs/qwen25_omni_spoken_ifeval_grpo_deadline/adapter/adapter_model.safetensors \
  "$PYTHON_BIN" -m experiments.audio_llm.grpo \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_grpo_deadline.yaml
run_if_missing outputs/qwen25_omni_spoken_ifeval_grpo_eval_deadline/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate --config "$EVAL_CONFIG" \
  --adapter-path outputs/qwen25_omni_spoken_ifeval_grpo_deadline/adapter \
  --output-dir outputs/qwen25_omni_spoken_ifeval_grpo_eval_deadline

echo "Spoken-IFEval deadline cycle completed."
