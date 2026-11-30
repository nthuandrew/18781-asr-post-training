# Reference-Aware Reward Redesign

## Overview

This change redesigns the ASR reward so that it is not based only on a single
WER or a coarse formatting score. The reward now compares each hypothesis with
the reference transcript and exposes fine-grained, auditable signals for:

- numbers;
- named entities;
- punctuation;
- disfluency removal;
- insertion, deletion, and substitution errors.

The goal is to reduce reward hacking. For example, a hypothesis should not
receive a high reward merely because its punctuation looks clean while it has
added, deleted, or changed important transcript content.

## What changed

### 1. Canonical reference-aware alignment

`evaluation/metrics.py` now canonicalizes text before content alignment:

- text is normalized case-insensitively;
- spoken and written number forms are aligned, such as `ten` and `10`;
- known disfluencies such as `um` and `uh` are removed before edit alignment;
- punctuation is evaluated separately instead of being treated as ordinary
  lexical content.

This produces a `reference_aware_wer` for reward calculation while retaining
the original raw `wer` for reporting and comparison.

### 2. Number-aware reward

`number_alignment_score` compares canonical number values. Equivalent forms
such as `nine thousand` and `9,000` receive full credit, while wrong or extra
numbers are penalized.

### 3. Entity-aware reward

`extract_entities` uses spaCy's `en_core_web_sm` NER model to extract important
non-numeric entities, including:

- `PERSON`;
- `ORG`;
- `GPE` and `LOC`;
- `PRODUCT`;
- `EVENT`;
- `WORK_OF_ART`;
- `LAW` and `LANGUAGE`.

`entity_preservation_score` compares normalized entity text together with the
entity label and computes entity-level precision/recall/F1. For example:

```text
Reference:  Arthur Guinness visited Dublin.
Prediction: Arthur Guinness visited Dublin.
entity_score: 1.0
```

Changing the person or location lowers the score. Numeric entity types are
excluded because numbers are handled by `number_alignment_score`.

The current implementation uses exact normalized entity matching. Fuzzy
matching, entity linking, and multilingual NER are intentionally out of scope
for this first version.

### 4. Punctuation-aware reward

`punctuation_alignment_score` compares punctuation marks and their positions
relative to preceding words. Missing or misplaced punctuation is penalized,
while malformed punctuation is rejected. If the reference contains no
punctuation, the metric remains neutral about adding punctuation and only
checks basic well-formedness.

### 5. Disfluency-aware reward

`disfluency_removal_score` rewards removing known disfluencies and penalizes
newly inserted disfluencies. Intentional removal is not counted as a normal
content deletion during canonical alignment.

### 6. Fine-grained edit errors

`edit_error_counts` uses token-level dynamic-programming alignment to separate:

- insertions: content added by the hypothesis;
- deletions: reference content omitted by the hypothesis;
- substitutions: reference content changed by the hypothesis.

The reward exposes `edit_error_score` as the combined error score and also
logs `insertion_rate`, `deletion_rate`, and `substitution_rate` for auditing.

## Reward calculation

The auditable components are returned by
`compute_reference_aware_reward_details`:

```text
number_score
entity_score
punctuation_score
disfluency_score
edit_error_score
insertion_rate
deletion_rate
substitution_rate
alignment_score
wer
reference_aware_wer
reward
```

The alignment score is a weighted average of the five component scores. The
reward then applies a penalty based on `reference_aware_wer`, not raw WER. This
prevents equivalent number spellings and intentional disfluency removal from
being penalized twice.

Default reward weights are configured in the YAML files:

```yaml
reward:
  format_weight: 1.0
  wer_weight: 1.5
  wer_tolerance: 0.0
  number_weight: 0.25
  entity_weight: 0.25
  punctuation_weight: 0.25
  disfluency_weight: 0.25
  edit_error_weight: 0.25
```

## Training and evaluation integration

DPO and GRPO now call the same reference-aware reward implementation when
ranking candidate hypotheses. The highest-reward candidate becomes `chosen`
and the lowest-reward candidate becomes `rejected`.

The component breakdown is stored in `training_samples.jsonl` under
`reward_components`. Evaluation outputs and `comparison.json` also include the
new component metrics and `reference_aware_wer`.

## Dependencies

Install the Python package and the English NER model:

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The NER model is a required dependency for entity-aware reward calculation.

## Validation

The test suite covers number equivalence, punctuation alignment, disfluency
handling, edit operation counts, canonical WER behavior, auditable reward
components, and entity preservation.

Run:

```bash
python -m pytest -q
```

Example sanity checks:

```text
10 vs ten                  -> reference_aware_wer = 0, reward = 1
removing "um"             -> reference_aware_wer = 0, reward = 1
missing a comma            -> punctuation score decreases
adding an extra word      -> insertion penalty applies
changing an entity        -> entity score decreases
```


