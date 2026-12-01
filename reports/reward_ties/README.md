# ASR reward ties and follow-up experiments

Start with the [experiment report](EXPERIMENT_CLOSEOUT.md) for the abstract, results tables, interpretation, and evaluation limits.

- [Aligned baseline and diagnostic data](aligned_analysis_summary.json)
- [Native display SFT data](display_sft_summary.json)
- [Held-out MBR data](heldout_mbr_summary.json)
- [Reward and error audit](ERROR_AND_REWARD_AUDIT.md)
- [Run status and artifact locations](CURRENT_STATUS.md)

## Pilot reproduction

From the repository root:

```sh
# One pilot only; the wrapper refuses dirty source and preserves a run budget ledger.
modal run scripts/modal_reward_ties.py --mode fallback
# Other matched controls, after reviewing the pilot and actual cloud costs:
modal run scripts/modal_reward_ties.py --mode grpo
modal run scripts/modal_reward_ties.py --mode mixed
modal run scripts/modal_reward_ties.py --mode sft

# Download artifacts (replace destination with an empty directory).
modal volume get mira-asr-reward-ties runs ./outputs/reward-ties
python3 scripts/summarize_reward_ties.py ./outputs/reward-ties
```

Artifacts per run: `resolved_config.yaml`, `environment.json`, `packages.txt`,
`samples.jsonl`, `updates.jsonl`, `checkpoint.pt`, `summary.json`, and local W&B
files (online runs). Preserve the JSONL and checkpoints even if W&B upload is unavailable.
The pilot evaluates 32 fixed validation examples before training, every 16 updates,
and after training. Predictions and raw/number-normalized WER are retained.
The test split stays untouched. Nonfinite loss/gradients, zero active-batch gradients,
empty validation outputs, or >20-point absolute normalized-WER regression stop
the pilot for inspection; this coarse guard is not a quality guarantee.
The Modal image is an unvalidated initial environment until its first successful
build; `packages.txt` captures resolved versions for pinning after the smoke run.

For a local CUDA environment with dependencies installed:

```sh
python3 -m experiments.reward_ties --config configs/reward_ties_pilot.json
```

Every output directory must be new; reruns do not overwrite evidence. The launcher reads an existing W&B key from the environment or local netrc and
passes it through a Modal Secret. A CPU-only probe must write and read back both
history and summary before a GPU call. Training requires online W&B and verifies
its final history after finishing. No credentials are committed or printed.

See `NOTES.md` for assumptions, fairness limitations, budget, insights, and takeaways.
