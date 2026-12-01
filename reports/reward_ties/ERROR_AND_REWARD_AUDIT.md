# Paired error and reward audit

Source: [completed Modal analysis](https://modal.com/apps/dlm-lab/main/ap-AmQ8L3ftTKdTQ8dCAQjMby), Volume directory `/analyses/reward-ties-014ef35102`. This audit reuses the outputs on CPU.

## Adaptive versus GRPO

All 394 rows matched by order, source ID, and reference. There are only 150
distinct source IDs, so the examples below use one-based prediction-file row
numbers to distinguish utterances. The prediction text changed on 55 rows.
Deltas are adaptive minus GRPO, in percentage points of mean utterance WER.

| Validation subset | Rows | Raw WER delta | Number-normalized WER delta | Raw WER worse / better / tied |
|---|---:|---:|---:|---:|
| Reference contains a parsed number | 93 | +0.877 | +0.226 | 10 / 2 / 81 |
| Other references | 301 | −0.003 | −0.003 | 8 / 7 / 286 |
| All | 394 | +0.205 | +0.051 | 18 / 9 / 367 |

The largest raw WER increase was row 222 (+25 points on that utterance).
Adaptive wrote “four thousand eight hundred and ninety two” where GRPO wrote
“4,892” and the reference had “4892”. Both recovered the value. Other
regressions include ordinary word substitutions, such as “lasts it for free”
versus “lasted for free” in row 224, where both systems missed “three”.

The current numeric exact-match metric counted 66 shared successes, 24 shared
failures, three adaptive-only successes, and zero GRPO-only successes. Manual
review of all three discordant rows found:

| Row | Reference excerpt | Adaptive excerpt | GRPO excerpt | Interpretation |
|---|---|---|---|---|
| 158 | 2 sixes | two sixes | 2 6 | Adaptive preserves the count and the cricket term. |
| 232 | 7,000 islands | seven thousand islands | 7 000 islands | Both convey 7,000. The parser splits the space-separated thousands group. The ordinal later in the sentence is outside this metric. |
| 323 | at eight and … 30 | at eight and … thirty | at eight, and … thirty | Both preserve the numbers. The normalizer skips “eight” before a comma in this context. |

The reported +3.23-point numeric gain therefore contains two parser-induced
wins. The reviewed evidence supports one clear adaptive transcription
improvement among the three metric wins. This review does not establish a
corrected accuracy over all 93 utterances.

## Reward-tie audit

Recomputing reward on all 14 fallback groups reproduced every stored reward.
Within each group, both original reward components were individually constant.
The ties were driven by equal WER and equal coarse format scores, with no
cancellation between components.

| Group type | Count | Observed pattern |
|---|---:|---|
| Same normalized candidate text | 9 | Punctuation, capitalization, hyphens, or quotation style. The coarse format proxy gave each candidate the same score. |
| Different normalized candidate text | 5 | Different wrong words or entities at the same WER, such as “globe goes” and “glop coasts” for “Galapagos”, or “Ulman”, “Olman”, and “Alman” for “Ullman”. The group with “25-minute” kept the number across all candidates. |

An offline exact-reference numeric-match bonus, applied only when the reference
contains a parsed number, broke zero of the 14 ties. Every candidate within a
given tie had the same parsed number sequence. Manual review also checked
“1980s”, which appears in all candidates in its group and is outside the parser's
scope. This result covers the observed fallback groups. It does not measure
numeric discrimination across the 50 groups that already had nonconstant reward.

Before another training run, fix or manually validate numeric parsing for the
near-term evaluation, then check whether the candidate pool contains cases
where a number-aware reward could prefer a numerically correct alternative.
For the observed entity errors, first check whether the correct name ever
appears among the candidates. A reward can only rank the options it receives.

## Rescore with corrected number-value parsing

The evaluation now separates punctuation from number words and accepts
space-grouped thousands. Rescoring the same 394 paired predictions retained
the 93-reference numeric subset. Adaptive matched 70/93 (75.27%) and GRPO
matched 69/93 (74.19%). The paired difference was +1.08 percentage points
(95% bootstrap interval 0 to +3.23). There were 69 shared successes, 23 shared
failures, one adaptive-only success, and zero GRPO-only successes. The revised
parser still broke zero of the 14 saved reward ties. The other checkpoints'
numeric scores in the full-validation table use the original parser.

## Coverage across all 64 candidate groups

Read the completed adaptive run's `samples.jsonl` and verified all 64
consecutive records and 249 hypotheses. Recomputed each stored reward from the
reference and hypothesis. This is a reference-informed audit of the saved
training pool, with no new generation.

- Automatic numeric exact match flagged 21 reference groups. All candidates
  matched in 15 groups, some matched in three, and none matched in three.
  In all three mixed groups every top-reward candidate already passed.
- Manual review of all 64 references found 23 groups containing explicit
  numeric values, including `90f-degree` and `1980s` missed by the parser.
  Counting value alone and accepting equivalent written forms, all candidates
  preserved the explicit values in 22 groups. The remaining group, the
  July 21, 356 BCE example, had no candidate with the complete date.
  This review does not score units or entity formatting.
- The apparent mixed groups were `69` versus `sixty-nine`, `6.34` versus
  `six point three four`, and `HJR-3` versus `HJR3`. The two other
  apparent all-wrong groups were attached units (`90kg`, `16kg`) and a
  decimal range with a shared scale (`4.2-3.9 million`).
- For an exploratory entity check, manually selected one reference name in
  each of 22 groups (indices 3, 8, 9, 14, 16, 19, 23, 24, 26, 27, 28,
  32, 37, 44, 45, 51, 54, 55, 56, 61, 63, 64). Used case-insensitive
  literal whole-phrase match. Fifteen had no exact match, five matched in
  every candidate, and two had both matching and nonmatching candidates
  (Bishkek and Sahelanthropus). In both mixed groups all top-reward candidates
  matched. This purposive subset tests exact reference spelling and is not a
  dataset-level estimate of named-entity accuracy.

The saved pool offers no confirmed numeric-value ranking error to correct
with an added bonus. For exact entity spelling, a generation-only comparison
of candidate coverage at different beam sizes or with sampling is a more
direct follow-up. For display formatting, the observed equivalent forms
motivate evaluating a deterministic text normalization baseline.

## Deterministic number formatting baseline

Applied the existing `inverse_normalize_number_words` transform to the saved
outputs on the same 394 validation utterances. No model inference was needed.

| Checkpoint | Written-form exact before | Written-form exact after | Written-form gains / losses | Number-value exact before and after |
|---|---:|---:|---:|---:|
| GRPO | 20/46 | 26/46 | 7 / 1 | 69/93 |
| Adaptive | 20/46 | 27/46 | 8 / 1 | 70/93 |

Unchanged aggregate numeric accuracy does not establish semantic preservation.
The normalizer mapped “seventeen fifty five” to “67 five” in both model outputs
and “seventeen sixty seven” to “77 seven” in a GRPO output. Written-form
exact match also penalized converting additional reference-spelled quantities
to digits in a mixed-style sentence. This baseline should be compared with a
normalizer that preserves ambiguous spoken years and uses an explicit display
policy.

## Fixed-checkpoint candidate verification

The `candidate_coverage` Modal entrypoint replays the 64 matching training
utterances using the final adaptive checkpoint. It compares beam widths 4, 8,
and 16 at a common top-four budget and at their full candidate budgets. It also
records top-one entity accuracy, oracle mean utterance WER, unique candidate
counts, and decode time. The 22-name subset is the same purposive sample as
above. Use the fixed-checkpoint beam-4 output as the baseline, since the saved
training hypotheses were generated as the model was updated.

[ESPnet S2T decoder](https://github.com/espnet/espnet/blob/master/espnet2/bin/s2t_inference.py)
supports beam search and N-best return. Contextual biasing with an independently
available entity list is a follow-up if wider beams fail to recover names.
[Huang et al., Interspeech 2020](https://www.isca-archive.org/interspeech_2020/huang20f_interspeech.html)

All three widths completed on the same 64 training utterances and final
adaptive checkpoint. Entity counts use the 22 selected reference names.

| Beam | Entity top-1 | Entity any of first 4 | Entity any candidate | Top-1 mean WER | Oracle mean WER at 4 | Full oracle mean WER | Mean seconds/utterance |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 7/22 | 8/22 | 8/22 | 8.794% | 7.325% | 7.325% | 0.239 |
| 8 | 6/22 | 8/22 | 8/22 | 8.951% | 7.268% | 6.441% | 0.292 |
| 16 | 6/22 | 7/22 | 10/22 | 9.011% | 7.276% | 5.940% | 0.416 |

At full depth, beam 16 retained the eight beam-4 entity hits and recovered
Tracy Ullman and Lodin. Its average decode time was 1.74 times beam 4.
The stronger full-list oracle is headroom for a reranker. The fixed top-four
budget and top-one metrics showed no entity gain. This is a diagnostic on
training audio with a purposive entity subset. Validate any reranker on held-out
audio with independently supplied context before claiming an accuracy gain.

[Modal run](https://modal.com/apps/dlm-lab/main/ap-EWYWR3ikmQaSNd2WBj1xim).
Volume directory: `/analyses/candidate-coverage-48640a7810`.
