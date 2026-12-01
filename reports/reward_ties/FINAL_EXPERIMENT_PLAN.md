# ASR post-training closeout for Wednesday, December 2

## What upstream already established

GitHub main at [cdc8efc](https://github.com/nthuandrew/18781-asr-post-training/commit/cdc8efc973f41b4bdf2f881b9eea794f09c1e172)
contains an [experiment report](https://github.com/nthuandrew/18781-asr-post-training/blob/main/reports/fleurs_v3/experiment_report.md)
for 2,602 FLEURS training utterances over five epochs and 647 test utterances.
DPO and GRPO used up to 16 hypotheses. The GRPO usable-group fraction dropped
from 89.5% to 15.8%, with about 16 textual hypotheses still generated. On the
test set, preprocessed SFT scored 11.72% number-normalized WER versus 12.26% for
GRPO. GRPO scored 78.16% on the heuristic format proxy versus 77.13% for SFT.
The proxy can reward incorrect digits. These are upstream results and use a
different split and training budget from the local 64-utterance diagnostic.

## Experiment to run now

Run frozen OWSM v4 Small 370M on the same 394 English FLEURS validation
utterances used for the 102M base. Reuse the saved base predictions, match IDs
and references in sequence, and report paired differences in raw WER,
number-normalized WER, numeric exact match and written-form exact match. The
numeric metrics use the current parsers and still need manual checks for
ambiguous years, ranges and units. This measures an inference baseline across
two pretrained variants. It cannot establish a model-size effect on the
benefit of post-training.

```zsh
MODAL_PROFILE=dlm-lab modal run --env main --detach \
  scripts/modal_reward_ties.py::model_scale
```

The call prints its Volume directory. Use its `summary.json` and inspect
`failure.json` if the invocation fails. If the larger baseline works, inspect
paired changes before committing to more training. A stronger frozen baseline
is already informative even if a matching SFT run does not fit the deadline.

## Literature and interpretation

- [OWSM v4, Interspeech 2025](https://www.isca-archive.org/interspeech_2025/peng25c_interspeech.pdf)
  provides pretrained encoder–decoder variants at 102M, 370M and 1.02B.
  Use 370M as the next scale point with the existing ESPnet inference pipeline.
- [NeMo ITN, Interspeech 2021](https://www.isca-archive.org/interspeech_2021/zhang21ga_interspeech.pdf)
  uses explicit grammars for written-form conversion. Our existing simple
  normalizer improved the format score but corrupted spoken years, motivating
  a stronger ITN baseline and a separate numeric fidelity check.
- [N-best T5, Interspeech 2023](https://www.isca-archive.org/interspeech_2023/ma23e_interspeech.html)
  and [HyPoradise, NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/hash/6492267465a7ac507be1f9fd1174e78d-Abstract-Datasets_and_Benchmarks.html)
  motivate comparing constrained reranking with generative correction.
  Beam 16 recovered two additional reference names in the diagnostic, but
  top-one entity hits fell from seven to six and latency rose 1.74x.
  Use the full-list oracle as an upper bound for selection. Generative
  correction requires explicit monitoring of introduced names and numbers.
- [SLUE, ICASSP 2022](https://ieeexplore.ieee.org/document/9746137/)
  contains annotated entities on spontaneous VoxPopuli speech. It is a
  follow-up for the 22-name purposive diagnostic, with entity-specific
  annotation and a domain shift to account for. Use FLEURS for the immediate
  paired model-scale comparison so model and corpus do not change together.

## Deadline sequence

- Tuesday evening: submit the 370M inference baseline, complete the writeup
  of the upstream full-data evidence and local reward and candidate audits.
- Wednesday morning: verify paired outputs and inspect a few changed digits
  and names. If the GPU job is unavailable, finalize figures from the completed
  evidence and explicitly mark model scaling as pending.
- Wednesday afternoon: freeze the results and prepare the report and poster.
  Prioritize the established SFT, reward-resolution and candidate-coverage
  findings. Keep full retraining and a new speech corpus for follow-up.

## Remote branches and local cross-check

- [cassie-dev](https://github.com/nthuandrew/18781-asr-post-training/tree/cassie-dev)
  implements reference-aware numbers, entities, punctuation, and edit counts.
- [christine-dev](https://github.com/nthuandrew/18781-asr-post-training/tree/christine-dev)
  adds number normalization changes and documents the distinction between
  FLEURS lexical and display references. Its text normalizer was run offline
  on the same 394 saved predictions for each system. Compared with our existing
  rule, written-form scores remained 26/46 for GRPO and 27/46 for adaptive.
  Number-value scores remained 69/93 and 70/93, respectively. The revised
  rule renders “seventeen fifty five” as “17 55”, so spoken years still need
  scrutiny. This check covered the normalizer, not the full spaCy reward.
- [research/audio-llm-rl](https://github.com/nthuandrew/18781-asr-post-training/tree/research/audio-llm-rl)
  has Qwen2-Audio-7B-Instruct smoke and post-training entrypoints. These files
  establish an implementation path. They do not establish a comparable WER result.

The 370M entrypoint passed syntax and diff checks. Automatic launch returned
`Could not connect to the Modal server`, so no GPU run was submitted from this
environment.

## Reward and trajectory matrix

Seven runs share OWSM v4 Base 102M, 256 selected training examples, data seed
13, runtime seed 13, beam 4, and all 394 validation utterances. The four GRPO
variants cross raw versus existing number-normalized WER with digit presence
versus exact reference digit style gated on numeric value match. Only the
digit component changes. The reference-aware reward reads FLEURS
`raw_transcription`. After the GRPO comparisons, compare D GRPO with D adaptive
at order seeds 13 and 29. Only ordering changes across those seeds. These are
matched exposure comparisons. Actual optimizer updates can differ.

The CPU rehearsal rescored 249 saved hypotheses across 64 groups. The trace
only contains the lexical reference, which was substituted for the display
reference for this rehearsal. A reproduced all logged scores. A, B, and C
had 14 ties, and D had 15. None of B, C, or D broke the original 14 ties.
D introduced one tie (the weights with attached kg units, training row 14),
the only change to a top-reward candidate set. This rehearsal does not
validate the display-reference reward on the new 256-example set.

```zsh
MODAL_PROFILE=dlm-lab modal run --env main --detach \
  scripts/modal_reward_ties.py::reward_matrix
```

The coordinator queues A GRPO, D GRPO, and D adaptive first, then B/C GRPO
and the two order-29 D runs. It logs the condition and result of each run
separately, and validates full data exposure and completed evaluation for each.
Source provenance records the checkout commit and a fingerprint of the
uploaded Python sources and base config.

## 370M preprocessed SFT

Use the existing batched SFT trainer for one pass over 1,024 seed-13 FLEURS
training utterances. Use batch size 4 (256 optimizer steps), Adam at 1e-5,
gradient clipping at 1.0, and the existing `format_sft_v1` target transform.
Evaluate the final checkpoint on all 394 validation utterances. Reuse the
saved 370M frozen predictions from `/analyses/model-scale-5e22e8c684` and verify
row-by-row pairing before computing bootstrap intervals.

```zsh
MODAL_PROFILE=dlm-lab modal run --env main --detach \
  scripts/modal_reward_ties.py::sft_scale
```

The printed Volume path contains `training_log.jsonl`, `sft.pt`, paired
metrics in `summary.json`, and `failure.json` if the invocation raises.

### SFT training-target control

The preprocessed run completed 1,024 training examples and 256 updates.
Frozen versus preprocessed validation WER was 8.748% versus 8.751%.
Numeric-value exact match moved from 79/93 to 73/93 and digit written-form
exact match from 28/46 to 26/46. [Modal run](https://modal.com/apps/dlm-lab/main/ap-84bQwkGJwCFiwtjzreiggS)

Run the same launcher with `--target raw` to keep the original lexical
training transcript. The raw arm checks logged training-ID batches against
the preprocessed arm and pairs validation predictions with both reference
arms. Its summary includes raw-minus-preprocessed bootstrap intervals.

The raw-target arm completed 1,024 utterances and 256 updates. Training
batch IDs matched the preprocessed arm and all 394 validation rows paired.

| 370M arm | Raw WER | Number-normalized WER | Format proxy | Numeric-value exact | Digit written-form exact |
|---|---:|---:|---:|---:|---:|
| Frozen | 8.748% | 8.386% | 69.12% | 79/93 | 28/46 |
| Preprocessed SFT | 8.751% | 8.220% | 72.93% | 73/93 | 26/46 |
| Raw-target SFT | 8.393% | 8.238% | 40.36% | 75/93 | 31/46 |

Raw target reduced raw WER by 0.358 percentage points versus preprocessed
SFT (paired 95% CI −0.676 to −0.033). The number-normalized WER difference
was +0.018 points (−0.223 to +0.279). The raw WER difference against frozen
was −0.355 points (−0.813 to +0.089). These intervals reflect evaluation
utterance resampling and do not account for training-seed variability.

[Raw-target Modal run](https://modal.com/apps/dlm-lab/main/ap-klvlvcEXhpVgZv7oexpxZI).
Volume summary: `/analyses/sft-scale-raw-bdb875f50b/summary.json`.
