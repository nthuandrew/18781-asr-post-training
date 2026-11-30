# Qwen2-Audio pipeline smoke results

## Scope

These results validate the end-to-end Audio LLM pipeline; they are not an
estimate of final model quality. The run used `Qwen/Qwen2-Audio-7B-Instruct`,
4-bit loading, a language-model LoRA adapter, two optimizer steps, and two
FLEURS `en_us` test utterances. Each utterance was evaluated with three held-out
instruction types and four audio conditions, for 24 generations per model.

## Runtime validation

- Real audio-conditioned generation completed on the A10G.
- Assistant-only SFT loss and differentiable response log-probabilities worked.
- The two-step QLoRA run stayed below 10 GB peak allocated GPU memory.
- Mean optimizer-step loss changed from `1.0113` to `0.9612`.
- Evaluation now reports progress, per-condition context, rate, and ETA.

## Base versus two-step SFT adapter

The table reports correct-audio results. Metrics are means over only two
utterances and should therefore be read as pipeline checks.

| Task | Metric | Base | SFT smoke |
|---|---:|---:|---:|
| Display format | target WER | 0.248 | 0.296 |
| Display format | instruction compliance | 0.667 | 0.833 |
| Verbatim | target WER | 0.398 | 0.398 |
| Verbatim | instruction compliance | 0.000 | 0.000 |
| Structured output | target WER | 1.000 | 1.000 |
| Structured output | strict schema validity | 0.000 | 0.000 |

The display-format compliance increase is accompanied by worse WER and is too
small to interpret as a training improvement. The structured outputs use
Python-dict syntax with single quotes rather than strict JSON, so schema
validity correctly remains zero. Two SFT steps are not enough to change that
behavior.

## Acoustic-reliance check

For the base display-format task, correct-audio WER was `0.248`, versus `1.081`
with shuffled audio, `0.950` with muted audio, and `1.728` without audio. The
adapter retained the same qualitative separation (`0.296`, `1.108`, `0.950`,
and `1.929`). This is useful evidence that the pipeline is measuring an
audio-conditioned behavior rather than only a text-format prior.

## Qualitative example

For the target number span `25 to 30`, the base and smoke-SFT models both
generated “twenty five to thirty” and omitted the requested entity list in the
structured task. The smoke adapter did alter surface formatting, but did not
yet learn strict JSON or digit preservation. A longer SFT baseline is needed
before constructing meaningful DPO pairs or comparing RL methods.

## Artifacts and commands

Generated artifacts are intentionally kept under ignored `outputs/` paths:

- `outputs/audio_llm_sft_smoke/adapter`
- `outputs/audio_llm_base_eval_smoke/{predictions.jsonl,metrics_summary.json}`
- `outputs/audio_llm_sft_eval_smoke/{predictions.jsonl,metrics_summary.json}`

The evaluation config can be reused for either model:

```bash
.venv/bin/python scripts/evaluate_audio_llm.py \
  --config configs/audio_llm/qwen2_audio_eval_smoke.yaml \
  --adapter-path outputs/audio_llm_sft_smoke/adapter \
  --output-dir outputs/audio_llm_sft_eval_smoke
```

Omit `--adapter-path` and choose a different output directory for the base
model.
