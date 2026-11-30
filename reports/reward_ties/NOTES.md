# Reward-tie experiment log

## Question

When candidate rewards tie, does using the audio for supervised learning improve
accuracy per compute budget compared with skipping it? Does adaptive routing beat
both pure preprocessed SFT and an unconditional supervised auxiliary loss?

## 2026-11-29 — implementation and evidence audit

**Observed upstream:** usable groups fall from 89.5% to 15.8%, while roughly 16
textual candidates remain. Preprocessed SFT is the strongest accuracy/style
baseline. The reward already includes WER, and the trainer already accumulates
accepted groups. Merely adding continuous rewards or filtering ties is not a new
intervention.

**Implementation:** four modes share one runner: `sft`, `grpo`, `mixed`, `fallback`.
Reward references stay raw. Only supervised targets use `format_sft_v1`.
Fallback uses supervision on ties or missing candidates. Logs distinguish those
cases. Threshold and SFT scale are explicit parameters.

**Main takeaway so far:** this is a hypothesis, not an improvement claim. Reward
variance can disappear because candidates differ only in punctuation/case, because
the metric misses a meaningful difference, or because candidates have converged.
Track normalized textual diversity alongside reward diversity before choosing a fix.

**Fairness:** this runner uses one optimizer pass, fixed batches of *attempted*
audio examples, and the same LR across modes. Upstream v3 uses four passes and
batches of *accepted* groups. Therefore its published GRPO numbers are context,
not a directly reproduced control. Our `grpo` mode is the matched control for this
experiment. Fixed mixed loss applies SFT to every example; fallback applies it only
to uninformative groups. Both use the same SFT coefficient (initially 0.1).
Pure SFT uses coefficient 1. Include coefficient sensitivity before conclusions.

**Scope:** retained upstream beam hypotheses and length-averaged sequence scores.
This is GRPO-style optimization, not standard sampled token-level GRPO. Logged KL
is a sequence-score proxy, not an exact token-distribution KL. At one optimization
pass the clipping constraint is inactive, so no clipping benefit is claimed.

**Planned stages:** 64-example / 300-second pilot; then 512–1,024 examples for
screening only if throughput permits; use validation for selection; reserve the
647-example test set for the final comparison. Compare wall time including model
setup and candidate generation, not only optimizer steps. Repeat the best method
and the strongest control with additional seeds if budget permits.

**Tracking:** flushed JSONL is authoritative; W&B must connect online, with server-side history and summary readback. Save
resolved config, package versions, source revision, sample IDs, candidate text,
reward components, routing, losses, timing, optimizer state and checkpoints.
Checkpoint state supports inspection; automatic resume is deliberately not added.
No entropy metric is claimed because token distributions are not retained.

**Budget:** total authorization $100. Modal wrapper reserves $2 per invocation,
never refunds a reservation, caps reservations at $85, and leaves $15 for image
build/startup/storage and price-estimation error. A100-40GB, 2 CPU cores, 32 GiB
host RAM, max one container, no retries, hard 1,200-second invocation timeout.
Reservations are estimates, not actual Modal billing or an account-level cap.
Launch one pilot at a time and inspect actual usage before expanding. Failed
admitted runs retain their reservation. Training has a soft 300-second limit;
model setup, a slow iteration, checkpointing and optional evaluation can extend it.

**Execution blockers:** original checkout Git metadata is read-only; terminal
network cannot resolve GitHub. Created an isolated local clone on
`mira/reward-tie-fallback`, synchronized 50 upstream text files through the GitHub
connector, and retained local history. This is not a normal remote fetch: upstream
binary report figures and PDF were not downloaded. GitHub connector denied remote
branch creation (403 Resource not accessible by integration). No remote push yet.
Modal profile listing reports unknown/misconfigured workspaces; a bounded launch
attempt will determine whether cloud execution is possible here.

## Update after every training run

- Run ID / source revision / seed / config:
- Actual cost and cumulative spend (from Modal):
- Candidate generation vs update time:
- Tie rate and normalized-text diversity:
- Validation fidelity/style results:
- Insight supported by this run:
- Main takeaway and next decision:

## 2026-11-29 (Asia/Shanghai) — online tracking and validation gate

User confirmed local commits are sufficient; no remote branch/push is required.
Found existing W&B credentials in local netrc (only presence checked; no key logged).
Configured an ephemeral Modal Secret, CPU-only online W&B write/read probe, and
online-only training. The final run checks server-side history and summary before
writing `wandb_verified.json`. JSONL and checkpoints remain separately preserved.

Added fixed 32-example validation at baseline, every 8 updates, and final state.
Track raw and number-normalized WER, format proxy, predictions, finite gradients,
and sampled parameter changes. These are smoke/health checks, not evidence of a
statistically significant improvement. NaN/Inf, zero active gradients, all-empty
outputs, or >0.20 absolute normalized-WER regression stop the run for inspection.

**Current blocker:** terminal DNS cannot resolve `api.modal.com`, `api.wandb.ai`,
or `github.com`. Local credential presence and successful app import do not prove
an online connection. Do not claim a run or W&B URL until remote evidence exists.

**Main takeaway:** validation and real parameter/gradient checks matter more than
policy-loss magnitude here: with one pass, centered advantages give a near-zero
scalar policy loss even when its gradient is nonzero.

Execution check outcome: both `modal app list --json` and the bounded pilot launcher
failed to complete a connection within 20 seconds and the local clients were
terminated. Neither produced an application ID, W&B URL, or training metrics.
Actual cloud status/spend remains unverified, so inspect it before retrying after
network restoration. Raw client logs are in `outputs/launch_checks/` (git-ignored).
Seven routing tests, source compilation, Modal definition import, and a synthetic
artifact-summary check pass locally. No GPU forward/backward or real validation
run has been verified; these local checks are not a substitute for the pilot.

## 2026-11-29 — first cloud W&B probe and readback fix

User-provided Modal logs establish that CPU execution works, WANDB_API_KEY is
accepted for mira_10623, and W&B 0.31.2 uploaded probe history and summary to the
Forge-hosted project. Probe run: jsg4hvqr. The immediate API readback predicate
failed before the GPU call. The old error did not distinguish summary visibility
from history visibility, so indexing delay/backend history behavior remains a
hypothesis rather than a confirmed diagnosis.

Replaced immediate one-shot checks with five bounded attempts and fresh API
objects, explicitly using the run's actual base URL. If scan_history is empty,
try sampled history as well. Diagnostics now identify observed summary values,
history verification and exception type without printing credential/response
contents. Applied the same fix to final training-history verification. Four
mocked regression tests pass (delayed summary, alternate history endpoint,
missing-history failure, and safe API-error reporting). Cloud retry is pending.

Main takeaway: the cloud credentials and upload path already work. The failed
readback gate does not show that W&B upload failed, and the GPU trainer has not
yet been exercised by this invocation.

Second cloud probe (23u3fyqx) authenticated and synced successfully, but all five
public API queries returned no `connection_verified` summary field without an
API exception. This rules out a transient one-query-only failure; it does not
identify the backend cause. SDK source review confirms Summary.get is valid.
Added independent download/readback of the uploaded `wandb-summary.json`, requiring
both the explicit summary value and the auto-summary value of the logged history
probe. This permits progress when persisted metrics are readable as files but
not through the metrics API. The verification record explicitly reports
`verification_source=uploaded_summary` and `history_verified=false`; no claim is
made that the time-series API was verified. Local JSONL remains authoritative.
Six tracking regression tests pass. Cloud execution of this fix is still pending.

## 2026-11-30 — dependency import compatibility

Uploaded-summary verification succeeded in the user's cloud run. The GPU pilot
then failed during module import on `espnet2.legacy`, before model setup or any
training updates. This was the first observed GPU-container invocation; its
reservation remains charged in the conservative ledger (not actual billing).
Flash Attention's missing-module notice explicitly selects ESPnet's default path
and was not the fatal exception.

Replaced all four uses of the legacy `pad_list` import with native PyTorch
`pad_sequence(batch_first=True, padding_value=...)`. This removes the dependency
on ESPnet's internal legacy module layout. Added a CPU-only check using the same
training image before W&B probe and GPU launch. It imports the real runner,
checks integer target padding, and checks float-feature padding and backward
gradients, then reports resolved package versions. Compilation and local Modal
app import pass; actual torch/ESPnet execution awaits the cloud CPU check.

Main takeaway: image package installation alone does not establish runtime
compatibility. Execute runner imports and a small tensor forward/backward on CPU
before allocating a GPU. Dataset/model initialization and full GPU training
remain unverified by these import checks.

## 2026-11-30 — local Modal connection restored

Mac execution resumed with the original repository and credentials. Direct DNS
still fails, but HTTPS requests through the configured proxy succeed (Modal API
responds HTTP 415 to a plain GET, and PyPI responds HTTP 200). The original
Modal 1.6.1 SDK contains proxy support, but python-socks/aiohttp-socks were absent.
Created an isolated client environment under `outputs/modal-client`, reused the
existing Modal runtime through a local .pth, and installed those two missing
proxy dependencies. No global installation or credentials were changed.

`outputs/modal-client/bin/python -m modal app list --json` now succeeds against
dlm-lab. Previous ASR apps were stopped with zero tasks. Launched app
ap-kohnjhq8patwktbQqC6lkT directly from this agent; source revision 6d7b1fc.
CPU imports, integer padding, float-feature padding and backward checks pass.
Resolved cloud versions: torch 2.6.0, ESPnet 202511, datasets 3.6.0, W&B 0.31.2.
Live launcher output is saved at `outputs/modal-pilot-live.log`.
The prior failed GPU-import run reserved $2 in the ledger; this is a conservative
reservation, not a measured cloud charge.

Main takeaway: direct socket DNS failure alone was an inadequate networking
check in a proxy-only environment. Check an actual HTTPS request and install the
SDK's proxy extras before classifying the service as unreachable.

First agent-controlled GPU run 4rqhq1sh passed data/model loading and W&B uploaded-summary verification. Baseline forward then exposed ESPnet accessing torch.utils.checkpoint without importing the submodule. Added its explicit import before constructing the model; no optimizer updates occurred in that failed run. Cached FLEURS and OWSM assets remain on the Volume for reuse.

Pilot av4wtnih has produced finite nonzero gradients and nonzero sampled parameter
changes on both informative-group and supervised-fallback updates. Its first
checkpoint was confirmed on the persistent Volume (1,223,686,952 bytes), alongside
sample/update JSONL and baseline predictions. No method-improvement conclusion is
supported by this health check alone.

A practical bottleneck appeared: full model+Adam checkpoints are ~1.22 GB, and
saving/committing them every eight attempted samples pauses the loop for tens of
seconds. The original scheduling also saved twice when periodic validation and
checkpoint cadence coincided. For subsequent runs, save once for either event,
use 32-sample checkpoint cadence and 16-update validation cadence, and explicitly
log checkpoint bytes/time. The in-flight pilot keeps its original configuration;
all later matched controls must use the same revised schedule for fair timing.

SFT control 643j8pmw completed: 64 examples, 32 updates, normalized validation WER 15.904% -> 15.895%, raw WER 16.216% -> 16.431%. Format proxy 67.708% -> 66.667%. Training phase 49.46s; recorded elapsed before final evaluation 86.77s. Tiny validation differences do not establish improvement. Next run is the matched GRPO control.

GRPO control sx4ir7ci completed: 64 examples, 30 updates, usable groups 78.125%. Normalized WER 15.904% -> 16.069%, format proxy 67.708% -> 68.750%, training phase 104.18s. SFT control normalized WER 15.895% at 49.46s. No demonstrated GRPO fidelity or efficiency advantage on this small validation subset. Proceed to mixed and matched adaptive controls; avoid superiority claims from 32 examples.

2026-11-30 15:00 status audit: the local mixed/fallback shell queue did not
progress beyond mixed app initialization. Modal reports ap-6ORVsbPHP5UtUqKnDlZL1g
stopped at 14:41:06 with zero tasks. No mixed/fallback training result is claimed.
Added a CPU cloud coordinator that sequentially calls the two GPU experiments,
with failure propagation and unchanged per-run budget limits. Submit with Modal
--detach and spawn so continuation no longer depends on the chat/local client.

Detached coordinator reached the mixed GPU backward pass and failed with a torch checkpoint recomputation metadata mismatch. Mixed mode built its preference graph in eval mode, switched to train for SFT, then backpropagated their sum; checkpoint recomputation therefore saw a different mode. Fix: backpropagate the preference term before switching modes, then accumulate the weighted SFT gradient before the same optimizer step. Adaptive mode does not combine both terms for the same example. The queue stopped before adaptive. Relaunch the two controls after this fix.
