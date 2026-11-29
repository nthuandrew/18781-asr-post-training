# Reward ties: minimal experiment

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
`samples.jsonl`, `updates.jsonl`, `checkpoint.pt`, `summary.json`, and offline W&B
files. Preserve the JSONL and checkpoints even if W&B upload is unavailable.
The pilot intentionally disables evaluation; enable it after checking throughput,
using the validation split. Final evaluation uses the untouched test split.
The Modal image is an unvalidated initial environment until its first successful
build; `packages.txt` captures resolved versions for pinning after the smoke run.

For a local CUDA environment with dependencies installed:

```sh
python3 -m experiments.reward_ties --config configs/reward_ties_pilot.json
```

Every output directory must be new; reruns do not overwrite evidence. To upload
W&B later, authenticate in your own shell and run `wandb sync` on the downloaded
offline run. No credentials are committed or printed.

See `NOTES.md` for assumptions, fairness limitations, budget, insights, and takeaways.
