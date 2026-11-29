# Reward-tie pilot: training pipeline verified

Date: 2026-11-30 (Asia/Shanghai). Source: `551006f`.

The first complete cloud pilot ran successfully after restoring Modal proxy
support and fixing two ESPnet/PyTorch imports. This is a pipeline health check,
not evidence that adaptive routing outperforms SFT or GRPO.

- [W&B training run](https://forge.coreweave.com/wandb/mira_10623-carnegie-mellon-university/asr-reward-ties/runs/av4wtnih)
- [Modal app](https://modal.com/apps/dlm-lab/main/ap-BCLX5P1CKShgsqflzVmYjN)
- Persistent checkpoint: Volume `mira-asr-reward-ties`,
  `/runs/fallback-13-20261129-165722-3f5e5b/checkpoint.pt` (1.22 GB).
- Local raw evidence: `pilot_av4wtnih/` beside this report; includes every candidate,
  reward, routing choice, update, evaluation prediction, config and package version.

## Execution and health

- Model: OWSM v4 Base 102M; A100-40GB; seed 13; 4 beam candidates.
- Selected 64 training utterances; processed **51** distinct utterances
  and completed **26** optimizer updates before the soft time budget.
- **12/51 (23.5%)**
  groups used supervised fallback. All were reward ties; none lacked candidates.
- 5/12 tied groups still contained multiple normalized lexical
  outputs. This does not establish which equal-reward output should be preferred.
- All recorded gradient norms were finite and positive
  (0.959–21.948
  before clipping); sampled parameter changes were positive on every update.
- The final checkpoint was reloaded and evaluated successfully.
- W&B SDK finished online sync. Independent download of its uploaded summary
  verified final update count. Metrics/history API indexing remains unverified;
  the record explicitly retains `history_verified=false`.

## Fixed validation subset

Same 32 validation utterances at every point. The test split was not evaluated.
These means should not be compared directly with the upstream 647-test-utterance
report, and this small subset does not support statistical superiority claims.

| Stage | Updates | WER | Number-normalized WER | Format proxy |
|---|---:|---:|---:|---:|
| base | 0 | 16.22% | 15.90% | 67.71% |
| step_8 | 8 | 16.50% | 16.19% | 67.71% |
| step_16 | 16 | 16.41% | 16.10% | 67.71% |
| step_24 | 24 | 16.46% | 16.15% | 67.71% |
| final | 26 | 16.46% | 15.93% | 67.71% |

Final normalized WER changed by
**+0.022
percentage points**. Fidelity remained approximately stable on this smoke subset;
the format proxy did not improve.

## Efficiency insight

The recorded training phase lasted 323.7 seconds, including
periodic validation and checkpoint work. Candidate generation accounted for
31.5 seconds and forward/backward updates for 14.8 seconds.
The remaining time includes full-checkpoint serialization/commit, validation,
model reloads and other overhead; it cannot all be assigned to checkpointing
without separate instrumentation.

Full model+Adam checkpoints are 1.22 GB. Frequent saves and duplicate saves before
validation were visibly expensive. Subsequent code saves once for overlapping
events, reuses an unchanged final checkpoint, reduces save frequency, and records
checkpoint time explicitly. All comparison methods must use the same revised
cadence; this pilot's timings are not a matched efficiency baseline.

## Main takeaways and next experiment

1. Modal execution, online W&B persistence, data/model loading, actual backprop,
   checkpoint reload and repeated validation now work end to end.
2. With four candidates, roughly one quarter of these early groups had no reward
   contrast, so the fallback path was exercised in practice.
3. No advantage over pure SFT or a fixed auxiliary supervised loss is established.
   The next comparison needs those controls, the same reward and data, and a common
   checkpoint/evaluation schedule. This pilot alone does not justify scaling up.
4. Track actual generation, update, evaluation and persistence costs separately.
   A useful-group ratio by itself is not a compute-efficiency result.

Budget ledger reserves $2 per GPU invocation and does not refund failed runs.
The current reservations are not actual Modal billing; actual charges have not
been independently retrieved. No remote branch was pushed.
