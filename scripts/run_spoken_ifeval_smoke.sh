#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"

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

run_if_missing data/spoken_ifeval/manifest_train.jsonl \
  "$PYTHON_BIN" scripts/prepare_spoken_ifeval.py \
  --train-examples 64 --eval-examples 32

run_if_missing outputs/qwen25_omni_spoken_ifeval_base_eval_smoke/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_eval_smoke.yaml

run_if_missing outputs/qwen25_omni_spoken_ifeval_sft_smoke/adapter/adapter_model.safetensors \
  "$PYTHON_BIN" -m experiments.audio_llm.sft \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_sft_smoke.yaml
run_if_missing outputs/qwen25_omni_spoken_ifeval_sft_eval_smoke/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_eval_smoke.yaml \
  --adapter-path outputs/qwen25_omni_spoken_ifeval_sft_smoke/adapter \
  --output-dir outputs/qwen25_omni_spoken_ifeval_sft_eval_smoke

run_if_missing data/spoken_ifeval/manifest_preferences_smoke.jsonl \
  "$PYTHON_BIN" -m scripts.build_spoken_ifeval_preferences
run_if_missing outputs/qwen25_omni_spoken_ifeval_dpo_smoke/adapter/adapter_model.safetensors \
  "$PYTHON_BIN" -m experiments.audio_llm.dpo \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_dpo_smoke.yaml
run_if_missing outputs/qwen25_omni_spoken_ifeval_dpo_eval_smoke/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_eval_smoke.yaml \
  --adapter-path outputs/qwen25_omni_spoken_ifeval_dpo_smoke/adapter \
  --output-dir outputs/qwen25_omni_spoken_ifeval_dpo_eval_smoke

run_if_missing outputs/qwen25_omni_spoken_ifeval_grpo_smoke/adapter/adapter_model.safetensors \
  "$PYTHON_BIN" -m experiments.audio_llm.grpo \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_grpo_smoke.yaml
run_if_missing outputs/qwen25_omni_spoken_ifeval_grpo_eval_smoke/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_ifeval_eval_smoke.yaml \
  --adapter-path outputs/qwen25_omni_spoken_ifeval_grpo_smoke/adapter \
  --output-dir outputs/qwen25_omni_spoken_ifeval_grpo_eval_smoke

echo "Spoken-IFEval smoke cycle completed."
