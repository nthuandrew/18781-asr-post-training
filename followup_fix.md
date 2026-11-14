# Follow-up fixes

Issues found while reviewing the repository and the `reports/fleurs_v3`
experiment round. **Nothing in this document has been applied.** The current
design is kept as-is for the checkpoint; this is the queue for the next
iteration.

Everything below was verified against commit `cdc8efc` on an A10G dev box with
the FLEURS `en_us` splits loaded. Line numbers refer to that commit.

Priority key: **P0** blocks someone else from running the code · **P1** affects
the scientific conclusions · **P2** affects reproducibility · **P3** quality.

---

## P0 — a fresh clone cannot run

Both of these are currently patched only on one dev box. Anyone who clones the
repository today hits them immediately.

### 1. `espnet2.legacy` import does not exist in any released espnet

`experiments/asr_common.py:20`

```python
from espnet2.legacy.nets.pytorch_backend.nets_utils import pad_list
```

`espnet2.legacy` exists only on espnet's git master. No PyPI release ships it,
including the `espnet>=202402` pinned in `requirements.txt`. The import fails at
module load, so every entry point (`run_sft.py`, `run_dpo.py`, `run_grpo.py`)
dies before doing anything.

Fix:

```python
from espnet.nets.pytorch_backend.nets_utils import pad_list
```

This is now more urgent than it was: `pad_list` moved onto the critical path
when `preprocess_batch` landed in the batching work, so it is no longer only
the DPO/GRPO log-prob path that depends on it.

### 2. `espnet_model_zoo` missing from `requirements.txt`

`Speech2Text.from_pretrained()` imports it at runtime, so model loading fails
on a clean environment even after fix 1. `requirements.txt` lists `espnet` at
line 7 but never `espnet_model_zoo`.

---

## P1 — the format reward does not measure formatting

This is the one that matters for the write-up. The short version: the reward
has almost no resolution, and what resolution it has points the wrong way.

### 3. `format_compliance` collapses to a single binary feature

`evaluation/metrics.py:60`

The score is three binary checks averaged at 1/3 each. Measured over the
`fleurs_v3` systems:

| Component | Score across all systems | Usable signal |
|---|---:|---|
| No disfluency | 99.85% everywhere | none |
| Punctuation present | 98.92% for Base already | ~none |
| Contains a digit | 12.4% → 34.6% | the only one |

So the reward is effectively *"does the output contain any digit character"* —
and the check is `re.search(r"\b\d+(?:[.,]\d+)?\b", ...)`, which verifies
neither that the number is correct nor that a number belongs there.

Two consequences, both visible in the report:

* The cheapest way to raise the score is to emit a digit. The report's own
  example has every display-form system converting the acoustically ambiguous
  `to` into `2` (`one to three` → `1, 2, 3`) and scoring full marks for it.
* The whole format score takes only four distinct values (0, 1/3, 2/3, 1), in
  practice two. GRPO ranks candidates *within a group*; when every candidate
  ties, there is no gradient. This is the most likely reason DPO and GRPO gained
  ~1 point of format over preprocessed SFT while losing WER.

### 4. `raw_transcription` is never used — the format ground truth is already in the dataset

The pipeline uses FLEURS `transcription` as the only reference
(`configs/*.yaml`, `text_column: transcription`). Measured on the `en_us` test
split (n=647):

| Column | Terminal punctuation | Commas | Digits |
|---|---:|---:|---:|
| `transcription` (in use) | — | — | 5.9% have *any* punctuation |
| `raw_transcription` (unused) | 100% | 64.1% | 18.9% |

```
transcription    : however due to the slow communication channels styles in the west could lag behind by 25 to 30 year
raw_transcription: However, due to the slow communication channels, styles in the west could lag behind by 25 to 30 year.
```

This is the root cause of issue 3. The format score *had* to be a content-free
heuristic because there was no punctuation reference to compare against — and
there is one, sitting unused in the dataset.

Proposal: use two references with different jobs.

* `raw_transcription` → the **style** target (punctuation, number display form)
* `transcription` → the **content** target (WER constraint only)

### 5. WER in the reward penalizes correct ITN

`evaluation/metrics.py:87`, `compute_format_reward`

The WER penalty is meant to be the guard against content damage. It uses plain
lexical WER, which counts `thirty` → `30` as a substitution — i.e. it punishes
exactly the conversion the reward is trying to teach, while a hallucinated digit
costs about the same. The guard fires on the right behaviour and barely fires on
the wrong one.

Fix: compute the constraint on number-normalized text (canonicalize both sides
through the existing `inverse_normalize_number_words`). The report already
computes `number_normalized_wer` for analysis; the reward should use it too.

Also make it a **per-utterance** gate rather than a global penalty: the
threshold should be the base model's WER on *that* utterance, so an utterance
the base model already transcribes badly does not register as a regression.

### 6. `reward_hacking_tracker` compares against the wrong thing

`evaluation/metrics.py:111`

```python
return format_score > 0.8 and wer > threshold   # threshold = 0.15
```

Spec §8 defines reward hacking as *"format score improves but WER degrades by
more than 15%"* — relative to the base model, per utterance. The current code
compares against two absolute constants, so it flags hard utterances rather than
regressions, and it never looks at the base model at all.

### 7. `harmful_edit_rate` is not measuring harm

`evaluation/metrics.py:101`

The report already establishes this: 0.915–0.927 correlation with WER, and
because it compares *sets* of normalized words it ignores order, repetition and
inserted hallucinations. Predictions with nonzero WER can score zero harmful
edits.

The report's own recommendation, restated here so it does not get lost:

* rename to `reference_token_miss_rate` or drop it from the headline table;
* report insertion / deletion / substitution rates separately;
* add reference-aware number accuracy and a hallucinated-entity rate.

### 8. The disfluency objective cannot be demonstrated on FLEURS

FLEURS is read speech. Every system scores 99.85% on the no-disfluency
component because there are no disfluencies to remove. Keeping it at 1/3 weight
only dilutes the components that still carry signal.

This is a scope problem, not just a weighting one: *"removing disfluencies"* is
half the stated project goal, and the current dataset cannot show it either way.
Spec §5.1 already lists Switchboard and the disfluency sets. Either bring one in
or state explicitly in the write-up that this half is untested.

### Draft replacement

A working draft of the reward described in 3–6 exists as
`evaluation/format_reward.py` (uncommitted). It splits the score into number
correctness × display form, comma precision/recall by aligned position, and a
per-utterance number-normalized WER gate, and it ships a `__main__` demo that
scores the report's two failure cases under both the old and new definitions.
It is a starting point for discussion, not a decision.

---

## P2 — reproducibility

### 9. The `fleurs_v3` per-utterance outputs are not in the repository

`.gitignore` excludes `outputs/`, so `*_predictions.jsonl`, `training_log.jsonl`
and the checkpoints from the `fleurs_v3` round exist only on whoever ran them.
`reports/fleurs_v3/` has the figures, the markdown, the PDF and
`metrics_summary.json` — the aggregates, not the rows.

This means any new metric has to be validated by **re-running inference**, not
by re-scoring what we already have. For a round this expensive that is a real
cost, and it will be paid again every time the metric definition changes.

Suggestion: commit the per-utterance `*_predictions.jsonl` for each reported
system (they are small — one JSON line per utterance, 647 lines for the FLEURS
test split), or publish them alongside the report. Keep checkpoints out.

---

## P3 — training setup

### 10. `training.steps` counts samples, not optimizer steps

`experiments/asr_common.py:130` (`resolve_training_steps`) and
`experiments/sft.py:54` (`train`). The loop is

```python
for optimizer_step, batch_start in enumerate(range(0, total_steps, batch_size)):
```

so `total_steps` is a *sample* budget that gets divided by the batch size. With
`sft_full.yaml` (`steps: 2602`, `batch_size: 16`) that is 2602 samples — one
epoch — and **163 optimizer updates**. The tqdm bar says `unit="sample"`, so the
code is self-consistent, but the config key reads as optimizer steps and the
effective update count is easy to miss.

Suggestion: rename to `train_samples`, or log the resolved optimizer-step count
at startup. Separately, worth asking whether 163 updates is the intended budget
for the SFT baseline that DPO and GRPO both build on.

### 11. No per-epoch reshuffle

`ASRDataset` shuffles once at construction when `selection: shuffle`, and the
loop indexes `train_set[step % len(train_set)]`. Every epoch therefore sees an
identical order. Only matters once training runs more than one epoch.

### 12. Optimizer and precision

`torch.optim.Adam` with a constant learning rate, no warmup or decay, and no
mixed precision anywhere. Given the memory headroom on a 23 GB A10G this is not
urgent, but a short warmup is cheap and usually helps a fine-tune this small.

---

## Suggested order

1. Fixes 1 and 2 — one commit, unblocks everyone.
2. Fix 9 — commit the existing prediction rows before they are lost, so metric
   work stops requiring GPU time.
3. Fixes 4, 5, 3 in that order — the reference columns first, then the
   constraint, then the format score that depends on both.
4. Fixes 6 and 7 — small, and they clean up the headline table.
5. Decide 8 as a team: add a spontaneous-speech set, or scope the claim down.
