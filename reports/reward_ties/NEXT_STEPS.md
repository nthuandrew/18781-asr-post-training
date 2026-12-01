# Next experiments — 2026-12-01

- [x] End-to-end pilot: online W&B, real gradients, checkpoint reload and validation.
- [x] Reduce checkpoint overhead; use the same revised schedule for subsequent controls.
- [x] Run preprocessed SFT control on 64 training / 32 fixed validation examples, seed 13.
- [x] Run matched GRPO, fixed mixed loss, and adaptive fallback with the same configuration.
- [x] Compare aggregate fidelity, format proxy, usable groups, fallback counts and recorded training time.
- [ ] Audit tied groups: distinguish equivalent formatting from lexically different equal-WER outputs.
- [ ] Expand only promising methods to 512 training examples and a larger fixed validation subset.
- [ ] Check SFT-weight sensitivity and repeat the strongest control and candidate with more seeds.
- [ ] Evaluate selected checkpoints once on the held-out test set; paired confidence intervals.
- [ ] Write final findings, limitations, cost accounting and representative transcription examples.

## Controls and interpretation

All initial runs use the current pilot configuration, including revised checkpoint
and validation cadence. The first successful pilot used the old cadence and a
51-example time-limited prefix, so its results are health evidence rather than a
matched control. Rerun fallback before comparing methods. Verify each new run's
actual processed sample IDs, update count and stop reason before calling it matched.

The coarse format reward remains unchanged across methods. Use the teammate's
reference-aware metrics when available; never equate a higher format proxy with
correct number/entity formatting. First compare one epoch/data exposure, and report
wall time separately; this is not yet a fixed-dollar superiority experiment.

## Execution order and budget

The four controls are complete. Audit the sample and prediction traces, then
evaluate the existing checkpoints on a larger fixed validation subset before
starting an SFT-weight sweep or expanding training. The existing $100 overall authorization remains in effect.
The current ledger reserves $6 for earlier GPU invocations; reservations are not
actual charges. Inspect actual usage before substantial expansion.
