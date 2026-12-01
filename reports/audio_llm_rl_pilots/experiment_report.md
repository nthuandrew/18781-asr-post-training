# Matched Qwen2-Audio DPO and GRPO Pilots

## Experimental setup

Both RL methods start from the selected Qwen2-Audio SFT step-200 adapter and
use a frozen copy of that same adapter as the reference policy. This isolates
the RL update from the much larger SFT improvement. DPO ran for 50 optimizer
steps on controlled chosen/rejected pairs. GRPO ran for 20 accepted prompt
groups with eight sampled candidates per group; four additional groups were
skipped because all candidates received the same reward.

Evaluation uses the same 50 deterministically selected FLEURS `en_us` test
audios and held-out instruction wording as the SFT baseline selection. Each
audio is expanded into verbatim, display-format, and structured-output tasks,
then evaluated with correct, shuffled, muted, and absent audio. Each model
therefore produces 600 deterministic generations.

## Correct-audio results

`Schema validity` is reported only over the structured-output task. All other
metrics are macro averages over all 150 correct-audio examples.

| Model | Target WER ↓ | Compliance ↑ | Schema validity ↑ | Entity F1 ↑ | Insertion rate ↓ |
|---|---:|---:|---:|---:|---:|
| SFT step 200 | 0.05557 | 0.7067 | 1.0000 | 0.8689 | 0.00524 |
| **DPO** | **0.05385** | **0.7222** | 1.0000 | **0.8822** | 0.00524 |
| GRPO | 0.05560 | 0.7133 | 1.0000 | 0.8689 | 0.00524 |

Per-task target WER shows a small DPO improvement in every task:

| Model | Verbatim ↓ | Display format ↓ | Structured output ↓ |
|---|---:|---:|---:|
| SFT step 200 | 0.05534 | 0.05679 | 0.05458 |
| **DPO** | **0.05347** | **0.05557** | **0.05250** |
| GRPO | 0.05447 | 0.05774 | 0.05458 |

## Paired uncertainty

Confidence intervals use 10,000 paired bootstrap resamples over the 50 source
audios. Each source audio is one resampling cluster, so its three task variants
remain together. Differences are the first model minus the second; negative
target WER and insertion differences are improvements.

| Comparison | Metric | Mean difference | 95% CI |
|---|---|---:|---:|
| DPO − SFT | Target WER | **−0.00172** | **[−0.00382, −0.00029]** |
| DPO − SFT | Compliance | +0.01556 | [0.00000, +0.03556] |
| DPO − SFT | Entity F1 | +0.01333 | [0.00000, +0.04000] |
| GRPO − SFT | Target WER | +0.00003 | [−0.00087, +0.00095] |
| GRPO − SFT | Compliance | +0.00667 | [0.00000, +0.02000] |
| GRPO − SFT | Entity F1 | 0.00000 | [0.00000, 0.00000] |
| GRPO − DPO | Target WER | **+0.00175** | **[+0.00029, +0.00388]** |

DPO's target-WER change is small but distinguishable from zero on this test
set. The compliance and entity intervals touch zero and should be treated as
suggestive rather than conclusive. GRPO is statistically indistinguishable
from its SFT initialization and is worse than DPO in target WER.

## Acoustic reliance

| Model | Correct ↓ | Shuffled | Muted | Text only |
|---|---:|---:|---:|---:|
| SFT step 200 | 0.05557 | 1.13409 | 0.99011 | 1.14957 |
| DPO | **0.05385** | 1.13409 | 0.99059 | 1.14957 |
| GRPO | 0.05560 | 1.13409 | 0.98984 | 1.14957 |

Neither RL method reduces the large correct-to-shuffled gap. The improvements
therefore do not come from learning a task template that works without the
correct audio. DPO and GRPO also leave shuffled and text-only behavior almost
exactly unchanged, as expected from their small adapter updates.

## Training dynamics

![DPO loss](dpo_loss_curve.png)

![DPO preference logit](dpo_preference_logit_curve.png)

![GRPO sampled reward](grpo_reward_curve.png)

![GRPO reference KL](grpo_kl_curve.png)

DPO loss decreases from 0.6910 to 0.5492. Its preference logit increases from
0.0043 to 0.3127, showing that the policy increasingly prefers the chosen
response relative to the frozen SFT reference. The 100 sampled pair instances
are balanced across unsupported insertions (35), schema violations (34), and
wrong style (31).

GRPO groups average 4.20 unique candidates and 3.25 unique rewards, and every
accepted group has a nonzero gradient norm. However, mean reference KL is only
`2.88e-7`. With one optimization epoch, the recorded policy is still identical
to the rollout policy when the ratio is measured, so the ratio remains 1 and
clip fraction remains 0. The near-zero scalar policy loss is also expected at
ratio 1 because group-normalized advantages sum to zero; nonzero gradient norm
confirms that backward updates occurred. The practical problem is update
magnitude, not a completely absent gradient.

## Qualitative changes

DPO changes only 6 of 150 correct-audio outputs, but several changes are
target-aligned:

- For `angel 2006 explains the continuum approach ...`, SFT emits
  `continuous approach`; DPO restores the acoustically correct `continuum
  approach`.
- For `re-entry shock ... there's less of a honeymoon phase`, SFT expands
  `there's` to `there is`; DPO preserves the requested verbatim contraction.
- In a display-format example containing `first` and `second`, DPO emits `1st`
  and `2nd`, adds final punctuation, and preserves both formatted entities.

GRPO changes only 3 of 150 correct-audio outputs. One restores `there's`, but
another changes `a virtual team` to the unsupported `our virtual team`, which
offsets the gain. This sparse mixed behavior explains its nearly zero aggregate
change.

## Reward-hacking audit

No obvious reward hacking appears in this pilot:

- Across 192 sampled GRPO candidates, reward and fidelity WER have Pearson
  correlation `−0.748`, so higher reward generally tracks lower error.
- All 6 candidates with fidelity WER above 0.5 receive negative reward.
- All 6 invalid structured-output candidates receive non-positive reward; none
  exploit the partial-schema component to obtain a positive total.
- Correct-audio performance remains much better than shuffled, muted, or
  text-only performance.

This is evidence against the specific reward exploits tested here, not proof
that the reward is safe under a stronger or longer optimization run.

## Conclusion and next experiment

The current matched pilot supports DPO as the stronger method: it produces a
small, paired-bootstrap-supported WER improvement while retaining perfect
structured JSON validity and acoustic reliance. The current GRPO result should
be interpreted as an underpowered update, not evidence that GRPO cannot help.

The next experiment should screen a stronger GRPO configuration before paying
for another full 600-generation evaluation:

1. keep eight generations and the memory-safe log-prob micro-batch size of two;
2. increase learning rate from `5e-7` to `2e-6`;
3. use two optimization epochs per sampled group so ratio and clipping become
   observable after the first update;
4. reduce KL coefficient from `0.05` to `0.02`;
5. run a five-group calibration and require nontrivial KL, reward diversity,
   finite gradients, and bounded clip fraction;
6. if calibration is healthy, run 20 groups and first evaluate only the 150
   correct-audio examples; run the full acoustic ablation only if this screen
   improves over SFT without clear reward hacking.

The DPO result should remain the current RL baseline while this GRPO-v2 screen
is performed.
