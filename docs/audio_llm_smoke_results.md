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

## DPO pipeline check

The first Audio LLM DPO smoke run started from the two-step SFT adapter and used
the same frozen Qwen2-Audio base with the adapter disabled as its reference.
One optimizer step accumulated two controlled pairs: one strict-JSON schema
violation and one unsupported wrapper insertion.

| DPO diagnostic | Value |
|---|---:|
| Loss | 0.4000 |
| Mean preference logit | 0.8637 |
| Policy chosen-rejected margin | 10.3971 |
| Reference chosen-rejected margin | 1.7598 |
| Gradient norm before clipping | 1.9090 |
| Peak allocated GPU memory | 10.81 GB |

The initial preference logit need not be zero: the policy already contains the
SFT adapter, whereas the reference calculation disables it. The saved DPO
adapter successfully reloaded into the same 24-case evaluation. Correct-audio
aggregate metrics were unchanged from SFT after this single step. Only one
generation changed (muted structured output), and neither version was valid
JSON. This establishes execution correctness, not DPO effectiveness.

The DPO artifacts are under `outputs/audio_llm_dpo_smoke/`, including the
resolved config, per-step loss/margins, auditable preference pairs, and adapter.

## GRPO pipeline check

The Audio LLM GRPO smoke run also started from the two-step SFT adapter and used
the adapter-disabled base for reference log-probabilities. It sampled four
candidates online for each prompt. Groups with no reward variance were logged
and skipped; `training.steps` counts successful optimizer updates rather than
sampling attempts.

The first four attempted groups had identical rewards even when their surface
forms differed. The fifth prompt produced two unique candidates and two reward
values, allowing one real optimizer update.

| GRPO diagnostic | Value |
|---|---:|
| Total loss | 0.000130 |
| Policy loss | approximately 0 at the pre-update policy |
| KL penalty | 0.006477 |
| Mean reward | 0.0530 |
| Reward standard deviation | 0.2231 |
| Reward range | -0.3333 to 0.1818 |
| Initial probability ratio | 1.0000 |
| Initial clip fraction | 0.0000 |
| Gradient norm before clipping | 1.6337 |
| Peak allocated GPU memory | 11.69 GB |

The zero-valued initial policy loss is expected because normalized group
advantages sum to zero while all pre-update probability ratios equal one; its
gradient is nevertheless non-zero. LoRA dropout is disabled during GRPO ratio
estimation so old and current policy distributions match, while train mode is
retained for gradient checkpointing.

The saved adapter reloaded successfully into the same 24-case anti-shortcut
evaluation. Correct-audio aggregate metrics were unchanged from SFT and DPO
after one update. This is an end-to-end execution check, not evidence that GRPO
does or does not improve the model. Artifacts are under
`outputs/audio_llm_grpo_smoke/`, including component-level rewards, skipped
groups, advantages, policy/reference log-probabilities, training diagnostics,
and the adapter.
