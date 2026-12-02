# Spoken-IFEval RLVR plan

## Hypothesis

Spoken instruction following is a better test of RL than short extractive QA.
Each prompt permits many valid responses, while the desired constraints are
sequence-level and programmatically verifiable. SFT observes one arbitrary
valid response; DPO and GRPO can instead optimize whether the generated
response actually satisfies every constraint.

## Leakage-safe data design

- Training prompts and verified responses come from the `filtered` split of
  `argilla/ifeval-like-data`. Only the 24 constraint types present in
  VoiceBench are retained. Prompts are converted to 16 kHz speech with
  deterministic `espeak-ng` voices and rates.
- Evaluation uses `hlt-lab/voicebench`, config `ifeval`, which contains 345
  spoken IFEval prompts. VoiceBench prompts are never used for SFT, DPO, or
  GRPO training.
- The model receives prompt audio plus a generic textual instruction. The
  prompt transcript is metadata for verification only and is never placed in
  the model's textual input.

## Metrics and reward

The evaluator reuses `lm-eval==0.4.13` rather than maintaining a local fork of
the official constraint implementations. Report:

- prompt-level strict and loose accuracy;
- instruction-level strict and loose accuracy;
- correct, shuffled, muted, and text-only acoustic conditions.

GRPO uses the strict instruction pass fraction as a dense reward and adds a
bonus only when every constraint passes:

```text
reward = instruction_strict_accuracy + prompt_strict_accuracy
```

Before scaling, a smoke run must demonstrate nonzero within-prompt reward
variance and a substantially lower skipped-group rate than Spoken-SQuAD.

## Ordered experiment

1. Prepare 64 synthetic-training and 32 VoiceBench-evaluation examples.
2. Unit-test the manifest contract and standard verifier integration.
3. Evaluate the base model on 16 prompts under four acoustic conditions.
4. Run a four-step SFT plumbing check and evaluate its adapter.
5. Generate on-policy candidates from SFT, retain only preference pairs with
   a strict constraint-score margin, and run DPO smoke training.
6. Run two accepted GRPO updates with eight candidates per prompt; inspect
   reward variance, skip rate, KL, and qualitative failures before scaling.

## Full experiment after smoke validation

The full runner uses 512 disjoint synthetic training prompts bounded to 70
spoken prompt words and 160 target words so one sequence fits a 24 GB GPU. It
evaluates all 324 VoiceBench prompts that fit the same feasibility budget. SFT
trains for three epochs; DPO builds on-policy pairs from 256 prompts with eight
generations and trains for three epochs over every accepted pair; GRPO performs
256 accepted updates with eight candidates and two optimization epochs.
Candidate sampling uses batches of four, and groups without reward variance are
rejected before policy/reference log-prob scoring.
All four checkpoints are then evaluated on the same held-out prompts under the
four acoustic conditions. Outputs use `_full` paths and never overwrite smoke
artifacts.

```bash
./scripts/run_spoken_ifeval_full.sh
```
