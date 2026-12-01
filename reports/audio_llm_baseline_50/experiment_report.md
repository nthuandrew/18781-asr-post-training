# Qwen2-Audio SFT Baseline Selection

## Experimental setup

This evaluation selects the supervised starting point for subsequent DPO and
GRPO experiments. It uses 50 deterministically shuffled FLEURS `en_us` test
utterances. Every source audio is expanded across three held-out instruction
types and four acoustic conditions:

- tasks: verbatim, display format, and structured JSON output;
- conditions: correct, shuffled, muted, and absent audio;
- 600 generations per model and 2,400 generations total.

The compared models are the unmodified Qwen2-Audio base, SFT checkpoints at
steps 100 and 200, and the final step-750 SFT adapter. All decoding settings,
test examples, instructions, and random seeds are held fixed.

## Correct-audio results

`Target WER` compares against the instruction-conditioned target. Compliance
is macro-averaged across the three tasks. JSON validity is reported only for
the structured-output task. Other values are macro-averaged across tasks.

| Model | Target WER ↓ | Compliance ↑ | JSON validity ↑ | Entity F1 ↑ | Insertion rate ↓ |
|---|---:|---:|---:|---:|---:|
| Base | 0.5406 | 0.2622 | 0.0000 | 0.6533 | 0.1593 |
| SFT step 100 | 0.0681 | 0.6978 | 1.0000 | 0.7436 | 0.0055 |
| **SFT step 200** | **0.0556** | 0.7067 | 1.0000 | 0.8689 | **0.0052** |
| SFT final (step 750) | 0.0596 | **0.7178** | 1.0000 | **0.9027** | 0.0071 |

Per-task target WER further shows that step 200 is consistently accurate:

| Model | Verbatim ↓ | Display format ↓ | Structured output ↓ |
|---|---:|---:|---:|
| Base | 0.3014 | 0.3204 | 1.0000 |
| Step 100 | 0.0645 | 0.0672 | 0.0726 |
| **Step 200** | **0.0553** | **0.0568** | **0.0546** |
| Final | 0.0613 | 0.0621 | 0.0553 |

## Paired uncertainty

Confidence intervals use 10,000 paired bootstrap resamples over the 50 source
audios. Each source is the resampling unit, so its three task variants remain
together. Values are model A minus model B; negative WER and insertion changes
are improvements.

| Comparison | Metric | Mean difference | 95% CI |
|---|---|---:|---:|
| Step 100 − Base | Target WER | -0.4725 | [-0.5090, -0.4389] |
| Step 100 − Base | Compliance | +0.4356 | [+0.3933, +0.4800] |
| Step 100 − Base | Insertion rate | -0.1538 | [-0.1817, -0.1267] |
| Step 200 − Step 100 | Target WER | -0.0125 | [-0.0230, -0.0038] |
| Step 200 − Step 100 | Entity F1 | +0.1253 | [+0.0800, +0.1756] |
| Final − Step 200 | Target WER | +0.0040 | [-0.0044, +0.0149] |
| Final − Step 200 | Compliance | +0.0111 | [-0.0222, +0.0444] |
| Final − Step 200 | Entity F1 | +0.0338 | [+0.0022, +0.0738] |

Step 200 therefore provides a statistically supported improvement over step
100 in target WER and entity preservation. The final model's small compliance
change is not distinguishable from zero; its entity improvement comes with a
small WER and insertion-rate regression.

## Acoustic-reliance evaluation

Macro target WER under acoustic ablation remains much worse than correct-audio
performance for every SFT checkpoint:

| Model | Correct ↓ | Shuffled | Muted | Text only |
|---|---:|---:|---:|---:|
| Base | 0.5406 | 1.1907 | 0.9742 | 1.5531 |
| Step 100 | 0.0681 | 1.1330 | 0.9889 | 1.0651 |
| **Step 200** | **0.0556** | 1.1341 | 0.9901 | 1.1496 |
| Final | 0.0596 | 1.1349 | 0.9924 | 1.2062 |

The large correct-to-shuffled gap at step 200 (`+1.0785` target WER) shows that
the instruction-following improvement still depends on the supplied audio.
The model has not merely learned task-specific output templates.

## Validation trajectory and overfitting

Held-out assistant-only loss reached its lowest recorded value at step 150 and
then increased:

| Step | Validation loss |
|---:|---:|
| 50 | 0.2264 |
| 100 | 0.2433 |
| **150** | **0.1912** |
| 200 | 0.2339 |
| 300 | 0.2426 |
| 500 | 0.2286 |
| 600 | 0.2816 |
| 700 | 0.3054 |
| 750 | 0.3102 |

Training loss was near zero by the end, so the rising validation loss is an
overfitting signal. Step 150 was not saved because validation ran every 50
steps while checkpoints were saved every 100 steps. Future runs should align
both intervals or save the best-validation adapter automatically.

## Baseline decision

The official SFT starting point for matched DPO and GRPO experiments is:

```text
outputs/audio_llm_sft_full/checkpoints/step-000200
```

Step 200 is selected because it has the best correct-audio target WER among the
saved checkpoints evaluated here, significantly improves over step 100,
preserves strict JSON validity, retains strong entity performance, minimizes
insertions, and shows a large degradation when the correct audio is removed.
The final adapter is not selected because its modest entity gain is accompanied
by worse validation loss and slightly worse acoustic fidelity.

Generated predictions and summaries remain under the ignored output paths:

```text
outputs/audio_llm_eval_50_base
outputs/audio_llm_eval_50_step100
outputs/audio_llm_eval_50_step200
outputs/audio_llm_eval_50_final
```
