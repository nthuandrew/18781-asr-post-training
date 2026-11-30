# Actual execution status — 2026-11-30

| Run | Status | Examples / updates | Normalized validation WER |
|---|---|---|---|
| Initial adaptive pilot | Complete | 51 / 26 | 15.904% -> 15.926% |
| Preprocessed SFT control | Complete | 64 / 32 | 15.904% -> 15.895% |
| Matched GRPO control | Stopped before confirmed training | Not verified | No result |
| Fixed mixed control | Not started | — | — |
| Matched adaptive rerun | Not started | — | — |

These two completed runs do not establish a method ranking: exposure and
checkpoint/evaluation cadence differ, validation has only 32 utterances, and
format compliance has not improved. Positive evidence is limited to a functioning
training/persistence/evaluation pipeline and approximately stable normalized WER.

## Blocking evidence

Modal app ap-Q4cTnAORqPi2Fj54R37ihj is stopped with zero tasks according to the
live app-list query. Reading its execution channel failed because access to
https://input-plane.us-east.modal.com:443 was blocked by policy. A supported
require_escalated launch was attempted and explicitly rejected because this
session's granular approval configuration disables sandbox escalation. This is
an infrastructure permission block, not a training failure or an active run.

Required recovery: permit input-plane.us-east.modal.com in the execution
environment's network policy. The existing proxy-enabled Modal client and local
credentials are already configured. After recovery, resume GRPO, inspect results,
then run mixed and matched fallback sequentially with the current common config.
Do not claim background progress or start duplicate runs while access is blocked.
