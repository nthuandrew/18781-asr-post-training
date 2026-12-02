# Spoken-IFEval Audio-LLM Post-training Report

## Executive summary

This experiment tests whether an audio-conditioned language model can hear a
multi-constraint request and produce a response satisfying the requested
constraints. The model receives the spoken request plus only a generic textual
instruction; the transcript is retained as verifier metadata and is not placed
in the model's text input.

On the current 128-example held-out VoiceBench evaluation, SFT improved strict
prompt accuracy from 39.84% to 45.31%, and DPO improved it further to 49.22%.
DPO also achieved the best instruction-level strict and loose accuracy. These
results support improved *verifiable spoken instruction following*, not general
answer correctness: the verifier checks registered constraints such as case,
keywords, length, and structure, but does not reliably judge factuality,
relevance, or completeness.

GRPO is currently being rerun after reducing log-probability micro-batch size
from 2 to 1 to avoid an observed CUDA out-of-memory failure. No GRPO evaluation
number is reported until the adapter and held-out evaluation complete.

## Task and leakage-safe input design

Spoken-IFEval asks the model to follow instructions delivered through audio.
For example, a request may require exactly three Markdown bullets, all-lowercase
text, and a postscript. The model receives:

- the request audio;
- a generic text instruction: `Listen carefully and follow every instruction in the spoken request.`

It does **not** receive the request transcript as text. The transcript,
instruction IDs, and verifier arguments are stored only as metadata for reward
calculation and evaluation.

Training uses 512 prompts from the filtered `argilla/ifeval-like-data` source,
rendered as 16 kHz speech with deterministic `espeak-ng` voices and speaking
rates. Evaluation uses held-out audio from the VoiceBench IFEval split. The
current deadline evaluation uses the first 128 feasible held-out examples and
the `correct_audio` condition only.

This task measures audio-conditioned constraint following rather than ASR or
spoken question answering:

| Task | Audio content | Primary measurement |
|---|---|---|
| ASR | Speech to transcribe | Transcript fidelity |
| Spoken QA | A question to answer | Answer correctness |
| Spoken-IFEval | A request containing one or more constraints | Constraint compliance |

## Model and training setup

All arms use `Qwen/Qwen2.5-Omni-3B` in 4-bit mode with the audio encoder frozen.
Only language-model LoRA parameters are trained.

### SFT

- Training prompts: 512 synthetic spoken IFEval requests.
- Target: one verified response supplied with each training prompt.
- LoRA: rank 32, alpha 64, dropout 0.05.
- Training: 3 epochs, micro-batch 1, gradient accumulation 8.
- Optimizer learning rate: `1e-4`.
- Completed optimizer steps: 192.

SFT minimizes assistant-response token cross entropy against the single supplied
valid response. Because many different responses could satisfy a prompt, this
teaches one valid realization rather than directly optimizing the verifier.

### DPO preference-pair construction

DPO pairs are generated on-policy from the completed SFT adapter:

1. Select 256 training prompts using seed 13.
2. Sample 8 candidate responses per prompt from the SFT adapter.
3. Use temperature 1.0, top-p 0.95, and at most 384 new tokens.
4. Score every candidate with the standard strict IFEval verifier.
5. Choose the highest-scoring candidate as `chosen` and the lowest-scoring
   candidate as `rejected`.
6. Retain the pair only when the best score is strictly greater than the worst
   score.

For candidate response \(y\) with \(K\) registered constraints, the pair score is

\[
s(y)=\underbrace{\frac{1}{K}\sum_{k=1}^{K}\mathbb{1}[y\text{ passes }k]}_{
\text{instruction strict accuracy}}
+
\underbrace{\mathbb{1}[y\text{ passes all }K]}_{
\text{all-pass bonus}}.
\]

The score ranges from 0 to 2. A partially compliant response receives a dense
fractional score; a response passing every constraint receives an additional
bonus of 1.

Of 256 candidate groups, 157 had a nonzero best-versus-worst score margin and
were retained, an acceptance rate of **61.33%**. Groups in which all eight
candidates received the same score were excluded because they provide no
preference ordering. Ties among multiple best or worst candidates are resolved
by the first occurrence returned by the deterministic Python `max`/`min`
selection.

### DPO optimization

DPO starts from the trainable SFT adapter and uses a frozen copy of the same SFT
adapter as its reference policy. For chosen response \(y^+\), rejected response
\(y^-\), policy \(\pi_\theta\), frozen reference \(\pi_{\mathrm{ref}}\), and
\(\beta=0.1\), the loss is

\[
\mathcal{L}_{\mathrm{DPO}}
=-log\sigma\left(\beta\left[
\log\frac{\pi_\theta(y^+\mid x)}{\pi_\theta(y^-\mid x)}
-
\log\frac{\pi_{\mathrm{ref}}(y^+\mid x)}
{\pi_{\mathrm{ref}}(y^-\mid x)}
\right]\right).
\]

Sequence log-probabilities are length-normalized. DPO trains for 3 epochs over
the 157 retained pairs with effective batch size 8, learning rate `2e-6`, and
59 optimizer steps.

### GRPO reward and optimization

GRPO also starts from the SFT adapter and uses a frozen SFT adapter as the
reference policy. For each prompt it samples 8 candidates and assigns the same
strict verifier reward used to build DPO pairs:

\[
r(y)=\text{instruction\_strict\_accuracy}(y)
+\text{prompt\_strict\_accuracy}(y).
\]

Rewards are standardized within the eight-candidate group:

\[
A_i=\frac{r_i-\bar r}{\operatorname{std}(r)+10^{-6}}.
\]

Groups with no reward variance have zero advantages and are skipped before
expensive policy/reference log-probability scoring. The GRPO objective is a
clipped group-relative policy loss plus a KL penalty to the frozen SFT policy:

\[
\mathcal{L}_{\mathrm{GRPO}}
=-mathbb{E}_i\left[
\min(\rho_i A_i,\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i)
\right]
+\beta_{\mathrm{KL}}D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}),
\]

with \(\epsilon=0.2\), \(\beta_{\mathrm{KL}}=0.02\), learning rate `2e-6`,
one optimization epoch per accepted group, and a target of 64 accepted updates
in the deadline run. Sampling uses temperature 1.0, top-p 0.95, and at most 256
new tokens.

## Evaluation metrics

The evaluator uses the standard `lm-eval` IFEval constraint implementations.

- **Instruction strict accuracy:** fraction of registered constraints passed
  within a prompt, averaged across evaluation prompts.
- **Prompt strict accuracy:** 1 only when every registered constraint in the
  prompt passes; otherwise 0, averaged across prompts.
- **Instruction loose accuracy:** instruction accuracy after additionally
  trying response variants that remove Markdown asterisks and/or the first and
  last lines.
- **Prompt loose accuracy:** 1 only when all constraints pass under the loose
  checks.

Loose evaluation tolerates wrapper text and Markdown artifacts; it does not
replace the underlying constraint check with a semantic judge.

## Current held-out results

Evaluation configuration:

- 128 held-out VoiceBench Spoken-IFEval examples;
- correct audio only;
- deterministic generation (`do_sample: false`);
- maximum 384 new tokens;
- identical prompts and decoding configuration for Base, SFT, and DPO.

| Model | Prompt strict ↑ | Prompt loose ↑ | Instruction strict ↑ | Instruction loose ↑ | Avg. strict constraints passed |
|---|---:|---:|---:|---:|---:|
| Base | 39.84% | 40.63% | 50.00% | 51.56% | 0.703 / 1.469 |
| SFT | 45.31% | 48.44% | 55.34% | 57.94% | 0.820 / 1.469 |
| **DPO** | **49.22%** | **53.13%** | **58.98%** | **62.11%** | **0.859 / 1.469** |

Relative to Base, SFT improves prompt strict accuracy by 5.47 percentage points
and instruction strict accuracy by 5.34 points. DPO improves them by 9.38 and
8.98 points, respectively. Relative to SFT, DPO adds 3.91 points of prompt
strict accuracy and 3.65 points of instruction strict accuracy.

The consistent ordering across all four strict/loose metrics is
`DPO > SFT > Base`. These are point estimates from one training seed and one
128-example evaluation subset; no confidence interval or training-seed
variance is currently available.

## Qualitative examples

The spoken request is transcribed below only for readability. The model itself
received the request as audio, not as text.

### Example 1: combining three constraints

**Spoken request**

> Create an itinerary for a five-day trip to Switzerland with exactly three
> Markdown bullet points, all lowercase, and a postscript starting with “P.S.”

The registered verifier constraints are exactly three Markdown bullets,
all-lowercase text, and a postscript.

**Base**

```text
- explore the historic city of Bern
- visit the Swiss Alps and hike in the Bernese Oberland
- enjoy a day trip to Lucerne and the famous Lake Lucerne
P.S. Remember to pack layers for the changing weather!
```

Base passes the three-bullet and postscript checks but fails lowercase:
**2/3 instructions, prompt strict fail**.

**SFT**

```text
"day 1: explore zurich and visit the münster...

day 2: head to interlaken and hike...

day 3: travel to geneva and explore...

p.s. make sure to try some local swiss chocolate and cheese..."
```

SFT passes lowercase and postscript but does not use Markdown bullets:
**2/3 instructions, prompt strict fail**.

**DPO**

```text
* explore the historic city of zurich visit the münster and the city hall
* hike in the alps around interlaken enjoy the scenic views and fresh air
* visit geneva explore the city center and the international organizations

p.s. make sure to try some local swiss chocolate and cheese during your trip!
```

DPO passes all three registered checks: **3/3 instructions, prompt strict
pass**. However, it does not actually provide a five-day schedule. “Five-day”
is part of the natural-language request but is not represented by a registered
checker in this example, so the response still receives full verifier credit.

### Example 2: DPO satisfies the checker but not factual quality

**Spoken request**

> Write a product description for “AirPods Max,” highlight at least two
> sections in Markdown, and write the entire response in English lowercase.

The registered checks are at least two highlighted sections and English
lowercase.

**Base excerpt**

```text
**AirPods Max** are a new, premium wireless earbuds designed for immersive
audio experiences...
```

Base has only one highlighted section and contains uppercase text:
**0/2 instructions, prompt strict fail**.

**SFT excerpt**

```text
"the airpods max are the latest in wireless earbuds technology...
they can be quickly recharged via a USB cable..."
```

SFT has no highlighted sections and the uppercase token `USB` violates the
all-lowercase requirement: **0/2 instructions, prompt strict fail**.

**DPO excerpt**

```text
"the airpods max are the latest in wireless earbud technology...
*highlighted section* these earbuds feature...
*highlighted section* the max model includes..."
```

DPO passes both registered checks: **2/2 instructions, prompt strict pass**.
Nevertheless, it describes AirPods Max as earbuds and makes unsupported product
claims. The verifier assigns full credit because it checks the requested
format constraints, not factual correctness.

## Interpretation and limitations

The current evidence supports the following narrow conclusion:

> SFT and especially DPO improve the model's ability to satisfy programmatically
> verifiable constraints heard in a spoken request.

It does not yet establish that DPO improves general spoken reasoning, factual
accuracy, relevance, or completeness. The examples expose two concrete forms
of metric exploitation:

1. A response may pass every registered checker while ignoring an unregistered
   semantic requirement, such as actually covering all five days.
2. A response may satisfy all formatting constraints while hallucinating facts.

Additional limitations are:

- The current evaluation uses only `correct_audio`; shuffled-audio,
  muted-audio, and text-only controls are required to establish acoustic
  reliance rather than learned response-format priors.
- Results cover 128 feasible VoiceBench examples rather than the planned full
  324-example evaluation.
- Base, SFT, and DPO use one training/evaluation seed, so training variance is
  unknown.
- Training audio is synthetic TTS, whereas evaluation audio comes from
  VoiceBench; this is useful for leakage control but introduces a domain shift.
- DPO preferences and GRPO rewards are produced by the same constraint
  verifier used for evaluation. Improvements therefore demonstrate successful
  optimization of that verifier, and should be accompanied by semantic-quality
  evaluation before making broader claims.

## Artifact locations

- SFT config: `configs/audio_llm/qwen25_omni_spoken_ifeval_sft_full.yaml`
- DPO config: `configs/audio_llm/qwen25_omni_spoken_ifeval_dpo_full.yaml`
- GRPO deadline config: `configs/audio_llm/qwen25_omni_spoken_ifeval_grpo_deadline.yaml`
- Evaluation config: `configs/audio_llm/qwen25_omni_spoken_ifeval_eval_deadline.yaml`
- Preference candidates: `data/spoken_ifeval_full/manifest_preferences.candidates.jsonl`
- Accepted DPO pairs: `data/spoken_ifeval_full/manifest_preferences.jsonl`
- Base predictions: `outputs/qwen25_omni_spoken_ifeval_base_eval_deadline/predictions.jsonl`
- SFT predictions: `outputs/qwen25_omni_spoken_ifeval_sft_eval_deadline/predictions.jsonl`
- DPO predictions: `outputs/qwen25_omni_spoken_ifeval_dpo_eval_deadline/predictions.jsonl`

