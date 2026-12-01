# Spoken QA with Qwen2.5-Omni

## Research correction

The completed FLEURS experiment is a transcription-control pilot. Its tasks
are verbatim transcription, display formatting, and structured transcript
output, so WER remains an appropriate acoustic-fidelity metric there. It does
not by itself test general audio question answering.

This track instead studies whether SFT, DPO, and GRPO improve answers grounded
in a spoken passage. The model receives passage audio plus a text question and
must return a short textual answer. The transcript is retained only as dataset
metadata and is never included in the model prompt.

## Model decision

The trainable model is `Qwen/Qwen2.5-Omni-3B`. It is newer and more general
than Qwen2-Audio while remaining practical for QLoRA on a 24 GB GPU. Only its
Thinker is retained because this project needs audio input and text output, not
speech synthesis. Qwen3-Omni-30B-A3B is the newer open-weight family, but its
full expert weights make local SFT/DPO/GRPO impractical on this machine.

## Dataset and metrics

Spoken-SQuAD provides spoken SQuAD documents, text questions, and extractive
answers. The official archive is about 46 GB and contains nested train/dev ZIP
files. The preparation script uses HTTP byte ranges to extract only selected
contexts of at most 30 seconds, avoiding a full archive download.

Primary metrics are normalized exact match and token F1. Unsupported-answer
rate is `1 - answer F1`; excess answer length diagnoses verbose hallucination.
Correct, shuffled, muted, and text-only conditions measure acoustic reliance.
WER is not a primary Spoken QA metric.

## Ordered implementation

1. Preserve the completed FLEURS SFT/DPO/GRPO pilot as an independent commit.
2. Add a Qwen2.5-Omni wrapper that disables speech generation and supports
   text generation, assistant-only SFT loss, and response log probabilities.
3. Add a deterministic, range-downloaded Spoken-SQuAD manifest loader.
4. Run a 20–50-example zero-shot baseline with acoustic ablations.
5. Run a small QLoRA SFT pilot and compare it with the zero-shot baseline.
6. Build QA-specific DPO pairs and a GRPO reward based on answer EM/F1,
   unsupported content, and concise output; then run smoke training for both.

The initial experiments are deliberately small. Their purpose is to validate
audio grounding, memory use, reward variation, and end-to-end reproducibility
before scaling the number and duration of contexts.

## Smoke results

The 24-example zero-shot baseline achieved 0.708 exact match and 0.850 token
F1 with correct audio. F1 fell to 0.158 with shuffled audio, 0.195 with muted
audio, and 0.107 without audio, establishing strong acoustic dependence.

After the ten-step SFT smoke run, correct-audio exact match/F1 improved to
0.875/0.931. Shuffled-audio F1 remained much lower at 0.284, although the
muted and text-only scores increased, indicating stronger answer priors while
retaining a large correct-versus-shuffled grounding gap. DPO completed two
optimizer steps and GRPO completed one group update; both produced loadable
adapters and detailed training logs.

## Full-cycle profile

The full-cycle configs use 512 training questions, 128 held-out questions,
three SFT epochs, three DPO epochs, and one GRPO epoch with eight generations
and two optimization epochs per prompt. `scripts/run_spoken_qa_full.sh` is
restart-safe at stage boundaries: it skips a stage only when that stage's
final sentinel artifact already exists. It evaluates base, SFT, DPO, and GRPO
under correct, shuffled, muted, and text-only conditions.

This first scaled run intentionally retains Qwen2.5-Omni-3B so its result is
comparable with the smoke study. A Qwen3-Omni run should be treated as a
separate model-scale experiment rather than silently changing two variables.
