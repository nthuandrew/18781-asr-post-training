# Analysis scripts

These scripts produced the numbers quoted in the final report and slides. They
read stored outputs only; none of them trains or decodes. Run them from the
repository root, for example `python scripts/analysis/digit_for_to.py`.

## Inputs they expect

- `outputs/<run>/` of the training runs (not in git: `outputs/` is ignored).
  Each run directory holds `<method>_predictions.jsonl` and
  `base_predictions.jsonl` for the 647 FLEURS test utterances, `comparison.json`,
  `resolved_config.yaml`, and for DPO and GRPO `training_samples.jsonl` and
  `training_log.jsonl`.
- Held-out predictions written by `scripts/heldout_eval.py`, in the directory
  named by `HELDOUT_RESULTS` (default `~/heldout_results`).
- For the scripts that read TED-LIUM references, the test parquet of
  `sanchit-gandhi/tedlium-data`; set `TEDLIUM_TEST_PARQUET` to its path.

Run directory names are written into the scripts as they were used.

## Scripts

| Script | What it reports |
|---|---|
| `rescore_number_normalized.py` | WER of every system on FLEURS, AMI IHM and TED-LIUM, verbatim and number-normalised (thousands separators removed, number words folded to digits on both sides), with the gap to Base and a paired bootstrap 95% interval. Also a variant with fillers removed from the reference. |
| `grpo_epoch_report.py` | For a GRPO run trained with `checkpoint_every_epoch`: WER per epoch on the three test sets, gaps of the last epoch to Base and to epoch 1 with intervals, output checks (quote marks, commas, capitals, fillers, over-long outputs) and the per-epoch training series. |
| `fix_compare.py` | The four one-epoch arms of the GRPO fix test against the first epoch of the unfixed run: share of beam candidates that start with a quote mark, groups used, distinct candidates. |
| `number_style_bins.py` | How each system writes each number of the FLEURS test references (digits, words, or lost), by kind of number. |
| `digit_for_to.py` | Outputs that write the word "to" as the digit "2". |
| `ami_targets_check.py` | Text-only rebuild of the AMI half of the FLEURS + AMI training set, with counts of what the target formatting does (digits, capitals, punctuation, fillers). |

## Definitions used throughout

- WER: jiwer WER per utterance on text reduced to `[a-z0-9]`, averaged over
  utterances. Letter case and punctuation do not affect it.
- Number-normalised WER: the same after removing thousands separators and
  applying `inverse_normalize_number_words` to reference and output.
- Intervals: paired bootstrap over utterances, 2,000 resamples. They do not
  include run-to-run variation of training.
