#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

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

run_if_missing data/spoken_ifeval_full/manifest_train.jsonl \
  "$PYTHON_BIN" scripts/prepare_spoken_ifeval.py \
  --output-dir data/spoken_ifeval_full \
  --train-examples 512 --eval-examples 324 \
  --max-prompt-words 70 --max-response-words 160

# Train all three methods first. Evaluation is independent of later training.
run_if_missing outputs/qwen25_omni_spoken_ifeval_sft_full/adapter/adapter_model.safetensors \
  "$PYTHON_BIN" -m experiments.audio_llm.sft \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_sft_full.yaml

run_if_missing data/spoken_ifeval_full/manifest_preferences.jsonl \
  "$PYTHON_BIN" -m scripts.build_spoken_ifeval_preferences \
  --manifest data/spoken_ifeval_full/manifest_train.jsonl \
  --output data/spoken_ifeval_full/manifest_preferences.jsonl \
  --adapter-path outputs/qwen25_omni_spoken_ifeval_sft_full/adapter \
  --examples 256 --num-generations 8 --generation-batch-size 4 \
  --max-new-tokens 384

run_if_missing outputs/qwen25_omni_spoken_ifeval_dpo_full/adapter/adapter_model.safetensors \
  "$PYTHON_BIN" -m experiments.audio_llm.dpo \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_dpo_full.yaml

run_if_missing outputs/qwen25_omni_spoken_ifeval_grpo_full/adapter/adapter_model.safetensors \
  "$PYTHON_BIN" -m experiments.audio_llm.grpo \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_grpo_full.yaml

# Evaluate every checkpoint on the same held-out VoiceBench examples.
run_if_missing outputs/qwen25_omni_spoken_ifeval_base_eval_full/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_eval_full.yaml

run_if_missing outputs/qwen25_omni_spoken_ifeval_sft_eval_full/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_eval_full.yaml \
  --adapter-path outputs/qwen25_omni_spoken_ifeval_sft_full/adapter \
  --output-dir outputs/qwen25_omni_spoken_ifeval_sft_eval_full

run_if_missing outputs/qwen25_omni_spoken_ifeval_dpo_eval_full/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_eval_full.yaml \
  --adapter-path outputs/qwen25_omni_spoken_ifeval_dpo_full/adapter \
  --output-dir outputs/qwen25_omni_spoken_ifeval_dpo_eval_full

run_if_missing outputs/qwen25_omni_spoken_ifeval_grpo_eval_full/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_eval_full.yaml \
  --adapter-path outputs/qwen25_omni_spoken_ifeval_grpo_full/adapter \
  --output-dir outputs/qwen25_omni_spoken_ifeval_grpo_eval_full

echo "Spoken-IFEval full cycle completed."
