# ASR post-training experiment closeout

## Abstract

We study how supervised fine-tuning (SFT) targets, reward-tie fallback during group relative policy optimization (GRPO), and N-best reranking affect English automatic speech recognition (ASR). On 394 FLEURS validation utterances, swapping lexical targets for native display targets at the same 370M model size, data order, and training budget raised punctuation F1 from 8.30% to 76.30%, with a +0.051 percentage-point difference in lexical word error rate (WER). Under the reference-aware reward, adaptive SFT fallback added 8 and 11 optimizer updates across two training orders on a 102M model, with WER increasing in both runs. In frozen 370M decoding, beam 16 reduced oracle WER from 6.713% to 4.994% relative to beam 4. Uniform minimum Bayes risk (MBR) reranking at beam 16 reduced WER by only 0.064 percentage points relative to beam-4 top-1, with a 95% paired interval spanning zero and 55% higher mean decoding time. The experiments show that explicit display supervision can substantially change punctuation, while reward availability and candidate coverage alone offer limited evidence of better final recognition.

## Reward ties, controls and candidate coverage

| Experiment | Configuration | Result |
|---|---|---|
| Initial adaptive pilot | OWSM v4 Base 102M, seed 13, 51 training examples processed, 26 steps, 32 validation utterances | Number-normalized WER 15.904% → 15.926%. |
| Matched reward-tie controls | 102M, 64 train examples, beam 4, one pass, 32 pilot validation utterances | SFT and fixed mixed produced identical text on all 32 examples. Adaptive routed 14/64 samples to SFT and took 32 steps versus 30 for GRPO. |
| Full validation of those checkpoints | 394 English FLEURS utterances, identical evaluation inputs | Raw WER, frozen / SFT / GRPO / mixed / adaptive = 13.094 / 13.219 / 12.963 / 13.205 / 13.168%. Adaptive minus GRPO was +0.205 pp raw WER and +0.051 pp number-normalized WER. |
| Error and reward audit | 64 saved training groups, 249 hypotheses | Of 14 tied groups, nine were equivalent after text normalization and five had different normalized text. Both reward components were constant within each tie. The numeric bonus broke zero original ties. After correcting parser artifacts, one of the three apparent adaptive-only numeric wins remained. |
| Reward and trajectory matrix | 102M, 256 train examples, beam 4, 394 validation utterances, four GRPO reward conditions and adaptive comparisons at two order seeds | Under the reference-aware reward, adaptive added 8 and 11 optimizer steps versus GRPO at order seeds 13 and 29. Raw WER rose by about 0.33 and 0.25 pp, respectively. Reordering tests sensitivity to the training trajectory at fixed data membership. Two orders give limited evidence about variability. |
| Candidate coverage | 64 training utterances, beam 4 vs 16 | Oracle WER 7.325% → 5.940%, while top-1 WER 8.794% → 9.011%. Exact reference name coverage rose from 8/22 to 10/22 on a purposive subset, while top-1 hits fell from seven to six. |
| Frozen backbone comparison | OWSM v4 Base 102M vs Small 370M, same 394 utterances | WER 13.094% → 8.748%, a 4.346 pp difference between pretrained checkpoints. This comparison measures frozen performance under this evaluation setup. |
| Upstream full-data context | 102M, 2,602 English FLEURS train utterances, five epochs for SFT, 647 test utterances | Preprocessed SFT and GRPO scored 11.72% and 12.26% number-normalized WER. GRPO usable-group fraction fell from 89.5% to 15.8% even as it continued producing about 16 textual hypotheses. The split and training configuration differ from this worktree's controls. |

See [status and run links](CURRENT_STATUS.md), [error and reward audit](ERROR_AND_REWARD_AUDIT.md), [training configurations](FINAL_EXPERIMENT_PLAN.md), [reward matrix on Modal](https://modal.com/apps/dlm-lab/main/ap-di5Xb17OhWuUDge6XxbVh1), and [upstream report](https://github.com/nthuandrew/18781-asr-post-training/blob/main/reports/fleurs_v3/experiment_report.md).

## Re-evaluation against the lexical and display references

The 370M SFT arms used the same ordered 1,024 training utterances and 256 updates, batch size 4, Adam at 1e-5, and one epoch. The raw target was the FLEURS lexical transcription, and the preprocessed target was its rule-transformed version. Both were rescored from saved predictions alongside the frozen checkpoint. The native display arm used the original FLEURS display transcript and passed the saved lexical SFT batch-order check. All 394 utterances matched by row order across prediction files and by source ID plus lexical text against the official [FLEURS English development TSV](https://huggingface.co/datasets/google/fleurs/blob/main/data/en_us/dev.tsv). There were 150 distinct reference keys because multiple recordings share prompts.

| 370M arm | Lexical WER | Number-normalized WER | Old format proxy | Display punctuation F1 | Numeric value exact | Value + digit style exact |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 8.748% | 8.386% | 69.12% | 74.79% | 79/93 | 28/46 |
| Raw lexical SFT | 8.393% | 8.238% | 40.36% | 8.30% | 75/93 | 31/46 |
| Preprocessed SFT | 8.751% | 8.220% | 72.93% | 58.05% | 73/93 | 26/46 |
| Native display SFT | 8.444% | 8.278% | 70.90% | 76.30% | 77/93 | 30/46 |

Raw lexical SFT emitted 48 scored punctuation events against 892 reference events. The frozen and preprocessed systems emitted 881 and 431. The raw arm had lower lexical WER than preprocessed SFT by 0.358 pp (paired 95% bootstrap CI −0.676 to −0.033), and the gap was +0.018 pp after number normalization (−0.223 to +0.279). Its lexical WER difference versus frozen was −0.355 pp (−0.813 to +0.089). These are utterance bootstrap intervals. They omit training variability and do not account for clustering by repeated prompt.

Punctuation F1 matches punctuation type and preceding word as a multiset within each utterance. It covers commas, periods, question and exclamation marks, semicolons and colons, excluding separators within numbers. It can credit punctuation on the wrong occurrence of a repeated word and can miss punctuation attached to a misrecognized word. Numeric metrics use the project parser and score ordered sequences of values or spans. Conditional digit-style accuracy was 28/37, 31/34 and 26/35, respectively, with arm-specific denominators. The joint score above uses the same reference-defined denominator across arms.

## Uniform N-best MBR

Scored the saved 102M adaptive-checkpoint beam-16 diagnostic candidates on 64 English FLEURS training utterances. MBR picks the hypothesis with the lowest average WER to the other possible references in the equally weighted candidate list, including zero loss against itself. The selected text uses no gold reference. The oracle picks using the gold reference.

| Beam-16 selection | Mean utterance WER |
|---|---:|
| Top-1 | 9.011% |
| Uniform MBR | 8.623% |
| Oracle | 5.940% |

MBR changed 13 outputs. Seven improved in WER, two regressed, and four were unchanged in WER. The paired difference was −0.388 pp (95% utterance bootstrap CI −0.898 to +0.082). It recovered about 13% of the same-pool top-1-to-oracle gap by point estimate. A held-out run is needed to estimate generalization. [Candidate generation run](https://modal.com/apps/dlm-lab/main/ap-EWYWR3ikmQaSNd2WBj1xim).


## Completed 370M follow-ups

Native display-target SFT processed 1,024 training utterances in 256 updates and passed the saved raw-SFT batch-order check. On the 394 validation utterances it achieved 8.444% lexical WER, 8.278% number-normalized WER, 76.30% punctuation F1, 77/93 numeric-value exact, and 30/46 joint value and digit-style exact. Punctuation F1 was 8.30% for lexical-target SFT and 74.79% for frozen. Relative to lexical-target SFT, lexical WER changed by +0.051 pp (95% utterance bootstrap CI −0.375 to +0.493). Native display supervision recovered punctuation with a small observed WER difference. Its numeric-value score remained two utterances below frozen. [Display SFT run](https://modal.com/apps/dlm-lab/main/ap-hZmXpEhYNU359hmxrLDufD).

Frozen 370M held-out decoding on 394 validation utterances produced the following results.

| Beam | Top-1 WER | Uniform MBR WER | Oracle WER | Mean decode time |
|---|---:|---:|---:|---:|
| 4 | 8.736% | 8.827% | 6.713% | 539 ms |
| 16 | 8.746% | 8.672% | 4.994% | 837 ms |

Within beam 16, MBR changed WER by −0.074 pp (95% utterance bootstrap CI −0.315 to +0.183). Against beam-4 top-1, beam-16 MBR changed WER by −0.064 pp (−0.307 to +0.218) and numeric-value exact match fell from 77/93 to 76/93. Beam 16 took 1.55× the decode time of beam 4, and its MBR selection added 13 ms per utterance. The wider pool improved the oracle by 1.719 pp, while uniform MBR yielded little observed benefit at this cost. [Held-out MBR run](https://modal.com/apps/dlm-lab/main/ap-e3CnleF610tAT6RtjpCALu).

## Observations and implications

1. **Measure candidate coverage before redesigning the reward.** The lexical alternatives in a tie could all be wrong, while other ties contained only style variants. The numeric reward could not recover missing content, and adaptive routing supplied more gradient steps without improving WER in the two tested orders.
2. **Match training targets to the desired output.** Raw lexical supervision sharply reduced punctuation. Rule-transformed supervision retained more punctuation and improved the old format score, yet scored below frozen on display punctuation and digit formatting. Track lexical WER, numeric value accuracy and display accuracy separately. The native display-target comparison now supports using that target for display-oriented SFT.
3. **Keep beam-4 top-1 as the default for this setup.** Held-out uniform MBR recovered little of the oracle gap at the cost of a wider decode. Retain model scores if evaluating posterior-weighted MBR later. Wider search increased the oracle headroom on the diagnostic, with a cost in latency and no beam-16 top-1 gain.
4. **Scale one intervention at a time.** The frozen 370M checkpoint gave the largest observed lexical WER difference. A future training-budget study can hold that checkpoint and the native display target fixed. Report gains against its own frozen baseline and replicate the chosen configuration across training orders.

## Scope and data files

WER is averaged across utterances. Paired intervals resample utterances and capture neither training-seed variance nor repeated-prompt clustering. Numeric metrics are parser-based and use reference-defined subsets of 93 numeric utterances and 46 utterances with written digits. Oracle WER selects with access to the gold reference and describes the headroom within each candidate pool. These evaluations provide direct evidence about punctuation and numeric rendering on FLEURS English. Disfluency removal and self-correction remain outside the measured outcomes.

- [Aligned baseline and initial diagnostic metrics](aligned_analysis_summary.json)
- [Native display SFT data and paired intervals](display_sft_summary.json)
- [Held-out MBR data, timings and paired intervals](heldout_mbr_summary.json)
