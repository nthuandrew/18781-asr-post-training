# Reward-tie experiment status — 2026-12-01

All four seed-13 controls completed final evaluation on the configured 32-utterance
FLEURS validation subset. Each processed 64 training examples.

| Method | Updates | Usable reward groups | Fallback samples | Raw WER | Number-normalized WER | Format compliance | Harmful edit rate | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | — | — | — | 16.216% | 15.904% | 67.708% | 14.675% | — |
| Preprocessed SFT | 32 | — | 0 | 16.431% | 15.895% | 66.667% | 14.796% | 49.46 s |
| GRPO | 30 | 50/64 | 0 | 16.381% | 16.069% | 68.750% | 14.670% | 104.18 s |
| Fixed mixed | 32 | 52/64 | 0 | 16.431% | 15.895% | 66.667% | 14.796% | 104.31 s |
| Matched adaptive | 32 | 50/64 | 14 | 16.462% | 15.926% | 67.708% | 14.796% | 93.81 s |

The initial adaptive pilot completed 51 examples and 26 updates under the older
checkpoint and evaluation schedule. Its number-normalized WER moved from
15.904% to 15.926%.

Adaptive routed 14 of 64 samples (21.875%) to SFT and performed 32 updates,
compared with 30 in GRPO. Against GRPO, adaptive improved number-normalized WER
by 0.142 percentage points, while raw WER rose by 0.081 points and format
compliance fell by 1.042 points. Adaptive and the base had identical format
compliance. SFT and fixed mixed had identical aggregate final metrics. The
single seed and small validation subset limit conclusions about quality and
runtime. The format metric is a proxy. Per-example prediction equality and
routing overlap remain unverified.

## Execution evidence

- Fixed mixed run `mixed-13-20261130-182202-dc6385` completed with final evaluation,
  passing GPU W&B login and the previously failing backward path.
  [Modal App](https://modal.com/apps/dlm-lab/main/ap-GfOIeOsa3VpdgxGm2VIWqF)
- Matched adaptive run `fallback-13-20261130-183123-5a7734` completed with final
  evaluation. W&B verified the uploaded summary, with API history readback pending.
  [Modal App](https://modal.com/apps/dlm-lab/main/ap-SLCI5TxmevW85j1WRWCbw4) ·
  [W&B run](https://forge.coreweave.com/wandb/mira_10623-carnegie-mellon-university/asr-reward-ties/runs/vmru35h6)

The mixed and adaptive results come from the completed launcher output supplied
by the experiment operator. Follow-up verification should use `samples.jsonl`,
`updates.jsonl`, and `final_predictions.jsonl` from both runs to match sample IDs,
distinguish reward ties from missing candidates, and compare predictions.

## Routing audit and full English FLEURS validation

The routing audit found 14 tied groups among 64 adaptive training samples. Nine
groups were equivalent under the audit's text normalization, and five retained
different normalized texts. No fallback was attributed to missing candidates.
SFT and fixed mixed produced identical text on all 32 paired pilot predictions.

All five models completed evaluation on 394 validation utterances using the
existing checkpoints. WERs are means over utterances. Number value exact match
uses the 93 references with parsed numeric values, and written form exact match
uses the 46 references with digit spans.

| Model | Raw WER | Number-normalized WER | Format proxy | Number value exact | Written form exact |
|---|---:|---:|---:|---:|---:|
| Base | 13.094% | 12.698% | 69.459% | 73.118% | 41.304% |
| SFT | 13.219% | 12.789% | 69.289% | 73.118% | 43.478% |
| GRPO | 12.963% | 12.687% | 69.966% | 70.968% | 43.478% |
| Fixed mixed | 13.205% | 12.775% | 69.289% | 73.118% | 43.478% |
| Adaptive | 13.168% | 12.738% | 69.543% | 74.194% | 43.478% |

Adaptive minus GRPO had +0.205 percentage points raw WER (paired 95% bootstrap
CI +0.013 to +0.433), +0.051 points number-normalized WER (−0.108 to +0.226),
and +3.226 points number value exact match (0 to +7.527). The four trained
models tied on written form accuracy. The intervals sample validation utterances
and do not measure variation across training seeds.

The Modal dashboard logged the completed result after the Volume commit.
[Modal App](https://modal.com/apps/dlm-lab/main/ap-AmQ8L3ftTKdTQ8dCAQjMby)
Volume path: `/analyses/reward-ties-014ef35102`.

The full-validation table above records the original numeric parser. After
fixing punctuation boundaries and space-grouped thousands, the adaptive and
GRPO checkpoints scored 70/93 and 69/93 in numeric exact match, respectively.
See [the paired audit](ERROR_AND_REWARD_AUDIT.md) for the rescoring details.

The [experiment closeout](EXPERIMENT_CLOSEOUT.md) records the 370M target
comparison, reference-aligned rescoring, and beam-16 MBR diagnostic.
