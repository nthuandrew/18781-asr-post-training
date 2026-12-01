# RL for Instruction-Conditioned Audio LLMs

## Research objective

Determine whether DPO or GRPO can improve instruction-conditioned speech
transcription without weakening acoustic grounding. The central question is not
only whether aggregate scores improve, but whether the improvement comes from
listening to the audio rather than learning output templates or text-only
shortcuts.

The initial model is `Qwen/Qwen2-Audio-7B-Instruct`. The implementation remains
model-agnostic so a later experiment can substitute Qwen2.5-Omni or another
audio-conditioned causal LM.

## Research questions

1. Does RL improve compliance with per-example transcription instructions over
   the base and SFT models at matched WER?
2. Does RL improve preservation of names and numbers while reducing unsupported
   insertions?
3. Are improvements causally dependent on the supplied audio?
4. How do DPO and GRPO differ in stability, reward diversity, and generalization
   to unseen instructions?

## Experimental conditions

All methods use the same audio, instruction templates, train/evaluation split,
LoRA capacity, and evaluation pipeline:

| Condition | Purpose |
|---|---|
| Base | Zero-shot instruction-following baseline |
| SFT | Supervised adaptation baseline |
| DPO | Offline preference optimization |
| GRPO | Online reward optimization |

Each audio example should appear under multiple instructions, including
verbatim transcription, filler removal, display-form numbers, entity
preservation, readable punctuation, and structured output. This prevents task
identity from being inferred only from the dataset.

## Data contract

The canonical record is implemented by
`data_prep.instruction_dataset.AudioInstructionExample`:

```text
id, audio, instruction, response, reference, task_type, entities, metadata
```

- `reference` is the acoustically faithful lexical transcript.
- `response` is the instruction-conditioned target.
- `task_type` selects the instruction-specific evaluator.
- `entities` contains names/numbers that must be preserved when applicable.

For DPO, chosen and rejected responses must share the same audio and
instruction. Pair construction should isolate controlled errors: wrong style,
entity substitution, unsupported insertion, or failure to follow the requested
schema. Pairs should not reduce to lower-WER versus higher-WER examples only.

## Reward design

The reward is instruction-dependent:

```text
reward = acoustic_fidelity
       + instruction_weight * instruction_compliance
       + entity_weight * entity_f1
       - hallucination_weight * unsupported_content
```

Acoustic fidelity is a gate: candidates above a configured WER/CER threshold
receive a large negative reward regardless of style compliance. Continuous
component scores are preferred over binary checks so GRPO groups retain reward
variance late in training.

The hallucination component must include WER insertions, unsupported entity
rate, and false transcription on silence. Reference-token miss alone only
measures missing unique tokens and cannot detect added content.

## Anti-shortcut evaluation

Every trained model is evaluated under:

- correct audio and instruction;
- shuffled audio with the original instruction;
- muted audio;
- text-only input where supported;
- unchanged audio with a conflicting instruction;
- entity/number counterfactual audio pairs.

A model that retains task accuracy after audio removal is following language or
format priors rather than demonstrating stronger acoustic grounding.

Primary metrics are WER/CER, instruction compliance, entity precision/recall/F1,
WER insertion rate, unsupported entity rate, silence false-positive rate,
schema validity, and performance drop under audio ablation.

## Implementation phases

1. **Interface and smoke test:** Qwen2-Audio generation, assistant-only SFT loss,
   and response-only sequence log-probabilities.
2. **Data and evaluation:** multi-instruction records, controlled DPO pairs,
   instruction metrics, and audio-ablation evaluation.
3. **QLoRA SFT:** freeze the audio tower and train language-model adapters;
   optionally unfreeze the multimodal projector in a separate ablation.
4. **DPO:** use adapter-off frozen base behavior as the reference and audit each
   preference-pair category separately.
5. **GRPO:** begin with 4--8 generations per prompt, log reward components and
   unique reward counts, and scale only if reward variance remains useful.
6. **Final comparison:** Base/SFT/DPO/GRPO with paired confidence intervals and
   the complete anti-shortcut matrix.

## First milestone acceptance criteria

- No Qwen checkpoint is downloaded during unit tests.
- Prompt/audio tokens are excluded from SFT and preference log-probabilities.
- Candidate scores remain differentiable for DPO/GRPO.
- The smoke command reports generation, target loss, and two candidate scores.
- Existing OWSM tests continue to pass unchanged.

Smoke command after installing the optional environment:

```bash
.venv/bin/python -m pip install -r requirements-audio-llm.txt
.venv/bin/python scripts/qwen2_audio_smoke.py \
  --config configs/audio_llm/qwen2_audio_smoke.yaml
```

## Implemented commands

QLoRA SFT smoke training:

```bash
.venv/bin/python scripts/run_audio_llm_sft.py \
  --config configs/audio_llm/qwen2_audio_sft_smoke.yaml
```

Full SFT uses 1,000 source utterances expanded across three tasks, two epochs,
held-out validation instructions, and periodic adapter checkpoints:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
HF_HOME=/opt/dlami/nvme/hf-cache \
TOKENIZERS_PARALLELISM=false \
.venv/bin/python scripts/run_audio_llm_sft.py \
  --config configs/audio_llm/qwen2_audio_sft_full.yaml
```

Base or adapter evaluation across correct, shuffled, muted, and absent audio:

```bash
.venv/bin/python scripts/evaluate_audio_llm.py \
  --config configs/audio_llm/qwen2_audio_eval_smoke.yaml
```

Set `model.adapter_path` in the evaluation config to the SFT adapter directory
to evaluate the trained model. Evaluation prompts come from a held-out wording
bank (`instruction_split: eval`) rather than the training templates.

The same config can be reused without editing YAML:

```bash
.venv/bin/python scripts/evaluate_audio_llm.py \
  --config configs/audio_llm/qwen2_audio_eval_smoke.yaml \
  --adapter-path outputs/audio_llm_sft_smoke/adapter \
  --output-dir outputs/audio_llm_sft_eval_smoke
```

The measured pipeline checks and qualitative examples are summarized in
[`audio_llm_smoke_results.md`](audio_llm_smoke_results.md).

QLoRA DPO starts from the SFT adapter and uses the same frozen base model with
the adapter disabled for reference log-probabilities:

```bash
.venv/bin/python scripts/run_audio_llm_dpo.py \
  --config configs/audio_llm/qwen2_audio_dpo_smoke.yaml
```

The smoke pairs are deterministic controlled errors (schema violation, wrong
style, entity substitution, or unsupported insertion), and every chosen and
rejected response shares exactly the same audio and instruction.

QLoRA GRPO starts from the same SFT adapter, samples candidates online, and
logs each reward component, group advantage, policy/reference log-probability,
KL term, probability ratio, clipping fraction, and reward diversity:

```bash
.venv/bin/python scripts/run_audio_llm_grpo.py \
  --config configs/audio_llm/qwen2_audio_grpo_smoke.yaml
```

## Selected SFT baseline

The 50-audio held-out comparison selects the step-200 adapter as the common
starting point for matched DPO and GRPO experiments:

```text
outputs/audio_llm_sft_full/checkpoints/step-000200
```

The full selection analysis, acoustic-ablation matrix, and source-clustered
bootstrap intervals are documented in
[`reports/audio_llm_baseline_50/experiment_report.md`](../reports/audio_llm_baseline_50/experiment_report.md).
