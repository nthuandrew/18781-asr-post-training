#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
DATA_DIR="${SPOKEN_QA_DATA_DIR:-data/spoken_squad_full}"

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

run_if_missing "$DATA_DIR/manifest_train.jsonl" \
  "$PYTHON_BIN" scripts/prepare_spoken_squad_subset.py \
  --split train --examples 512 --output-dir "$DATA_DIR"
run_if_missing "$DATA_DIR/manifest_test.jsonl" \
  "$PYTHON_BIN" scripts/prepare_spoken_squad_subset.py \
  --split test --examples 128 --output-dir "$DATA_DIR"

run_if_missing outputs/qwen25_omni_spoken_qa_base_eval_full/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_qa_eval_full.yaml

run_if_missing outputs/qwen25_omni_spoken_qa_sft_full/adapter/adapter_model.safetensors \
  "$PYTHON_BIN" -m experiments.audio_llm.sft \
  --config configs/audio_llm/qwen25_omni_spoken_qa_sft_full.yaml
run_if_missing outputs/qwen25_omni_spoken_qa_sft_eval_full/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_qa_eval_full.yaml \
  --adapter-path outputs/qwen25_omni_spoken_qa_sft_full/adapter \
  --output-dir outputs/qwen25_omni_spoken_qa_sft_eval_full

run_if_missing outputs/qwen25_omni_spoken_qa_dpo_full/adapter/adapter_model.safetensors \
  "$PYTHON_BIN" -m experiments.audio_llm.dpo \
  --config configs/audio_llm/qwen25_omni_spoken_qa_dpo_full.yaml
run_if_missing outputs/qwen25_omni_spoken_qa_dpo_eval_full/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_qa_eval_full.yaml \
  --adapter-path outputs/qwen25_omni_spoken_qa_dpo_full/adapter \
  --output-dir outputs/qwen25_omni_spoken_qa_dpo_eval_full

run_if_missing outputs/qwen25_omni_spoken_qa_grpo_full/adapter/adapter_model.safetensors \
  "$PYTHON_BIN" -m experiments.audio_llm.grpo \
  --config configs/audio_llm/qwen25_omni_spoken_qa_grpo_full.yaml
run_if_missing outputs/qwen25_omni_spoken_qa_grpo_eval_full/metrics_summary.json \
  "$PYTHON_BIN" -m experiments.audio_llm.evaluate \
  --config configs/audio_llm/qwen25_omni_spoken_qa_eval_full.yaml \
  --adapter-path outputs/qwen25_omni_spoken_qa_grpo_full/adapter \
  --output-dir outputs/qwen25_omni_spoken_qa_grpo_eval_full

echo "Full Spoken QA cycle completed."
