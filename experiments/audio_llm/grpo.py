"""QLoRA GRPO for instruction-conditioned Qwen2-Audio."""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import torch
from tqdm.auto import tqdm
import yaml

from data_prep.instruction_dataset import HFAudioInstructionDataset, InstructionDatasetConfig
from evaluation.instruction_metrics import (
    entity_set_metrics,
    instruction_metrics,
    parse_structured_response,
    word_error_components,
)
from evaluation.ifeval_metrics import ifeval_metrics
from evaluation.metrics import wer_score
from evaluation.spoken_qa_metrics import spoken_qa_metrics
from experiments.audio_llm.sft import AudioLLMModelConfig
from models.audio_llm import AudioLLMInterface, build_audio_llm_wrapper


@dataclass
class GRPOTrainingConfig:
    sft_adapter_path: str = "outputs/audio_llm_sft_smoke/adapter"
    reference_model: str = "base"
    steps: int | None = 1
    epochs: int | None = None
    learning_rate: float = 1.0e-6
    num_generations: int = 4
    generation_batch_size: int = 1
    logprob_micro_batch_size: int = 2
    max_sampling_attempts_per_step: int = 8
    optimization_epochs: int = 1
    clip_epsilon: float = 0.2
    kl_beta: float = 0.02
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    length_normalize: bool = True


@dataclass
class GenerationConfig:
    max_new_tokens: int = 96
    temperature: float = 0.9
    top_p: float = 0.95


@dataclass
class RewardConfig:
    acoustic_wer_weight: float = 1.5
    instruction_weight: float = 1.0
    entity_weight: float = 0.5
    insertion_weight: float = 0.5
    unsupported_entity_weight: float = 0.5
    max_wer: float = 1.0
    acoustic_gate_penalty: float = 2.0
    partial_schema_weight: float = 0.25
    qa_f1_weight: float = 1.5
    qa_exact_match_weight: float = 0.5
    qa_excess_length_weight: float = 0.1
    ifeval_instruction_weight: float = 1.0
    ifeval_all_pass_bonus: float = 1.0


@dataclass
class GRPORuntimeConfig:
    seed: int = 13
    device: str = "cuda"
    output_dir: str = "outputs/audio_llm_grpo_smoke"


@dataclass
class AudioLLMGRPOConfig:
    model: AudioLLMModelConfig
    dataset: InstructionDatasetConfig
    training: GRPOTrainingConfig
    generation: GenerationConfig
    reward: RewardConfig
    runtime: GRPORuntimeConfig

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": asdict(self.model),
            "dataset": asdict(self.dataset),
            "training": asdict(self.training),
            "generation": asdict(self.generation),
            "reward": asdict(self.reward),
            "runtime": asdict(self.runtime),
        }


def load_config(path: str | Path) -> AudioLLMGRPOConfig:
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    dataset_values = dict(values.get("dataset", {}))
    if "task_types" in dataset_values:
        dataset_values["task_types"] = tuple(dataset_values["task_types"])
    return AudioLLMGRPOConfig(
        model=AudioLLMModelConfig(**values.get("model", {})),
        dataset=InstructionDatasetConfig(**dataset_values),
        training=GRPOTrainingConfig(**values.get("training", {})),
        generation=GenerationConfig(**values.get("generation", {})),
        reward=RewardConfig(**values.get("reward", {})),
        runtime=GRPORuntimeConfig(**values.get("runtime", {})),
    )


def group_advantages(rewards: Sequence[float], eps: float = 1.0e-6) -> torch.Tensor:
    """Normalize rewards within one prompt group."""
    values = torch.as_tensor(rewards, dtype=torch.float32)
    if values.numel() < 2 or float(values.std(unbiased=False)) < eps:
        return torch.zeros_like(values)
    return (values - values.mean()) / (values.std(unbiased=False) + eps)


def reward_candidate(
    *,
    task_type: str,
    reference: str,
    target: str,
    prediction: str,
    entities: Sequence[str],
    answer_aliases: Sequence[str] = (),
    config: RewardConfig,
    metadata: dict[str, Any] | None = None,
) -> tuple[float, dict[str, float]]:
    """Score fidelity first, then instruction, entities, and unsupported content."""
    if task_type == "spoken_qa":
        qa_metrics = spoken_qa_metrics(prediction, answer_aliases or (target,))
        components = {
            "answer_f1_reward": config.qa_f1_weight * qa_metrics["answer_f1"],
            "exact_match_reward": (
                config.qa_exact_match_weight * qa_metrics["answer_exact_match"]
            ),
            "excess_length_penalty": (
                -config.qa_excess_length_weight
                * min(qa_metrics["excess_answer_length"], 5.0)
            ),
        }
        return float(sum(components.values())), {**components, **qa_metrics}
    if task_type == "spoken_ifeval":
        metadata = metadata or {}
        metrics = ifeval_metrics(
            prediction,
            prompt=str(metadata.get("prompt", reference)),
            instruction_id_list=metadata.get("instruction_id_list", ()),
            kwargs=metadata.get("kwargs", ()),
        )
        components = {
            "instruction_reward": (
                config.ifeval_instruction_weight
                * metrics["instruction_strict_accuracy"]
            ),
            "all_pass_bonus": (
                config.ifeval_all_pass_bonus * metrics["prompt_strict_accuracy"]
            ),
        }
        return float(sum(components.values())), {**components, **metrics}
    metrics = instruction_metrics(
        task_type=task_type,
        reference=reference,
        target=target,
        prediction=prediction,
        entities=entities,
    )
    fidelity_wer = float(metrics["target_wer"])
    partial_schema = 0.0
    if task_type == "structured_output":
        strict_valid, _, _ = parse_structured_response(prediction)
        lenient_value: Any | None = None
        if strict_valid:
            partial_schema = 1.0
        else:
            try:
                lenient_value = ast.literal_eval(prediction)
            except (ValueError, SyntaxError):
                lenient_value = None
            if (
                isinstance(lenient_value, dict)
                and set(lenient_value) == {"transcript", "entities"}
                and isinstance(lenient_value["transcript"], str)
                and isinstance(lenient_value["entities"], list)
            ):
                partial_schema = 1.0
                target_valid, target_transcript, _ = parse_structured_response(target)
                if target_valid:
                    fidelity_wer = float(
                        wer_score(target_transcript, lenient_value["transcript"])
                    )
                    metrics.update(
                        {
                            "wer": float(
                                wer_score(reference, lenient_value["transcript"])
                            ),
                            "target_wer": fidelity_wer,
                            **word_error_components(
                                reference, lenient_value["transcript"]
                            ),
                            **entity_set_metrics(
                                entities,
                                tuple(
                                    str(value)
                                    for value in lenient_value["entities"]
                                ),
                            ),
                        }
                    )
    components = {
        # The target is a deterministic transformation of the acoustic reference.
        # This avoids penalizing requested changes such as "twenty one" -> "21".
        "acoustic_fidelity": -config.acoustic_wer_weight * fidelity_wer,
        "instruction": config.instruction_weight * float(metrics["instruction_compliance"]),
        "entity": config.entity_weight * float(metrics["entity_f1"]),
        "insertion_penalty": -config.insertion_weight * float(metrics["insertion_rate"]),
        "unsupported_entity_penalty": (
            -config.unsupported_entity_weight * float(metrics["unsupported_entity_rate"])
        ),
        "acoustic_gate_penalty": (
            -config.acoustic_gate_penalty if fidelity_wer > config.max_wer else 0.0
        ),
        "partial_schema": config.partial_schema_weight * partial_schema,
        "fidelity_wer": fidelity_wer,
    }
    reward = sum(value for key, value in components.items() if key != "fidelity_wer")
    return float(reward), {**components, **metrics}


def grpo_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    reference_logps: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_epsilon: float,
    kl_beta: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute clipped group-relative policy loss plus reference KL penalty."""
    if not (policy_logps.shape == old_logps.shape == reference_logps.shape == advantages.shape):
        raise ValueError("GRPO tensors must have identical candidate shapes")
    ratio = torch.exp(policy_logps - old_logps)
    clipped_ratio = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    policy_loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages).mean()
    log_ratio = reference_logps - policy_logps
    kl = (torch.exp(log_ratio) - log_ratio - 1.0).mean().clamp_min(0.0)
    return policy_loss + kl_beta * kl, {
        "policy_loss": policy_loss,
        "kl": kl,
        "ratio": ratio,
    }


def _load_trainable_adapter(wrapper: AudioLLMInterface, config: AudioLLMGRPOConfig) -> None:
    try:
        from peft import PeftModel, prepare_model_for_kbit_training
    except ImportError as error:  # pragma: no cover
        raise ImportError("Install requirements-audio-llm.txt before GRPO") from error
    adapter_path = Path(config.training.sft_adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing SFT adapter: {adapter_path}")
    model = wrapper.model
    if config.model.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.training.gradient_checkpointing,
        )
    wrapper.model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    if config.training.reference_model == "sft_adapter":
        wrapper.model.load_adapter(
            adapter_path,
            adapter_name="reference",
            is_trainable=False,
        )
        wrapper.model.set_adapter("default", inference_mode=False)
    elif config.training.reference_model != "base":
        raise ValueError("reference_model must be 'base' or 'sft_adapter'")
    if not hasattr(wrapper.model, "disable_adapter"):
        raise RuntimeError("PEFT model cannot disable its adapter for reference scoring")
    # PPO ratios compare current and recorded log-probabilities. Disable only
    # adapter dropout so those distributions match, while retaining train mode
    # and gradient checkpointing for the memory-intensive policy backward.
    for name, module in wrapper.model.named_modules():
        if "lora_dropout" in name and isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def _reference_logps(
    wrapper: AudioLLMInterface,
    audio: Any,
    instruction: str,
    candidates: Sequence[str],
    *,
    length_normalize: bool,
    reference_model: str,
    micro_batch_size: int,
) -> torch.Tensor:
    was_training = wrapper.model.training
    wrapper.model.eval()
    if reference_model == "sft_adapter":
        wrapper.model.set_adapter("reference", inference_mode=True)
        with torch.no_grad():
            scores = _sequence_logps_in_micro_batches(
                wrapper,
                audio,
                instruction,
                candidates,
                length_normalize=length_normalize,
                micro_batch_size=micro_batch_size,
            )
        wrapper.model.set_adapter("default", inference_mode=False)
    else:
        with wrapper.model.disable_adapter(), torch.no_grad():
            scores = _sequence_logps_in_micro_batches(
                wrapper,
                audio,
                instruction,
                candidates,
                length_normalize=length_normalize,
                micro_batch_size=micro_batch_size,
            )
    wrapper.model.train(was_training)
    return scores


def _candidate_slices(candidate_count: int, micro_batch_size: int) -> list[slice]:
    if micro_batch_size <= 0:
        raise ValueError("logprob_micro_batch_size must be positive")
    return [
        slice(start, min(start + micro_batch_size, candidate_count))
        for start in range(0, candidate_count, micro_batch_size)
    ]


def _sequence_logps_in_micro_batches(
    wrapper: AudioLLMInterface,
    audio: Any,
    instruction: str,
    candidates: Sequence[str],
    *,
    length_normalize: bool,
    micro_batch_size: int,
) -> torch.Tensor:
    """Score candidates in bounded batches; intended for no-gradient passes."""
    scores = [
        wrapper.sequence_log_probs(
            audio,
            instruction,
            candidates[candidate_slice],
            length_normalize=length_normalize,
        )
        for candidate_slice in _candidate_slices(len(candidates), micro_batch_size)
    ]
    return torch.cat(scores)


def _total_steps(config: GRPOTrainingConfig, dataset_size: int) -> int:
    if config.steps is not None and config.epochs is not None:
        raise ValueError("Set only training.steps or training.epochs")
    if config.steps is not None:
        if config.steps <= 0:
            raise ValueError("training.steps must be positive")
        return config.steps
    if config.epochs is None or config.epochs <= 0:
        raise ValueError("Set a positive training.steps or training.epochs")
    return math.ceil(dataset_size * config.epochs)


def train(config: AudioLLMGRPOConfig) -> Path:
    if config.training.num_generations < 2:
        raise ValueError("num_generations must be at least two")
    if config.training.generation_batch_size <= 0:
        raise ValueError("generation_batch_size must be positive")
    if config.training.logprob_micro_batch_size <= 0:
        raise ValueError("logprob_micro_batch_size must be positive")
    if config.training.optimization_epochs <= 0:
        raise ValueError("optimization_epochs must be positive")
    if config.training.max_sampling_attempts_per_step <= 0:
        raise ValueError("max_sampling_attempts_per_step must be positive")
    random.seed(config.runtime.seed)
    np.random.seed(config.runtime.seed)
    torch.manual_seed(config.runtime.seed)
    dataset = HFAudioInstructionDataset(config.dataset, seed=config.runtime.seed)
    wrapper = build_audio_llm_wrapper(
        config.model.family,
        config.model.name,
        device=config.runtime.device,
        dtype=config.model.dtype,
        load_in_4bit=config.model.load_in_4bit,
        freeze_audio_encoder=config.model.freeze_audio_encoder,
    )
    _load_trainable_adapter(wrapper, config)
    trainable = [parameter for parameter in wrapper.model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.training.learning_rate)
    output_dir = Path(config.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config.as_dict(), sort_keys=False), encoding="utf-8"
    )
    total_steps = _total_steps(config.training, len(dataset))
    order = list(range(len(dataset)))
    random.Random(config.runtime.seed).shuffle(order)
    log_path = output_dir / "training_log.jsonl"
    sample_path = output_dir / "generation_groups.jsonl"
    progress = tqdm(total=total_steps, desc="Audio LLM QLoRA GRPO", unit="step")
    with log_path.open("w", encoding="utf-8") as log_file, sample_path.open(
        "w", encoding="utf-8"
    ) as sample_file:
        optimizer_step = 0
        sample_attempt = 0
        max_attempts = total_steps * config.training.max_sampling_attempts_per_step
        while optimizer_step < total_steps and sample_attempt < max_attempts:
            example = dataset[order[sample_attempt % len(order)]]
            wrapper.model.eval()
            torch.manual_seed(config.runtime.seed + sample_attempt)
            candidates: list[str] = []
            while len(candidates) < config.training.num_generations:
                batch_size = min(
                    config.training.generation_batch_size,
                    config.training.num_generations - len(candidates),
                )
                candidates.extend(
                    wrapper.generate_candidates(
                        example.audio,
                        example.instruction,
                        batch_size,
                        max_new_tokens=config.generation.max_new_tokens,
                        do_sample=True,
                        temperature=config.generation.temperature,
                        top_p=config.generation.top_p,
                    )
                )
            scored = [
                reward_candidate(
                    task_type=example.task_type,
                    reference=example.reference,
                    target=example.response,
                    prediction=candidate,
                    entities=example.entities,
                    answer_aliases=tuple(example.metadata.get("answers", ())),
                    config=config.reward,
                    metadata=example.metadata,
                )
                for candidate in candidates
            ]
            rewards = [value[0] for value in scored]
            advantages = group_advantages(rewards).to(wrapper.device)
            sample_record = {
                "sample_attempt": sample_attempt,
                "sample_id": example.sample_id,
                "task_type": example.task_type,
                "instruction": example.instruction,
                "reference": example.reference,
                "target": example.response,
                "candidates": candidates,
                "rewards": rewards,
                "reward_components": [value[1] for value in scored],
                "advantages": [float(value) for value in advantages.cpu()],
                "old_policy_logps": [],
                "reference_logps": [],
                "unique_candidates": len(set(candidates)),
                "unique_rewards": len({round(value, 8) for value in rewards}),
                "accepted": bool(torch.count_nonzero(advantages).item()),
            }
            if not sample_record["accepted"]:
                sample_file.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
                sample_file.flush()
                progress.set_postfix(status="skipped: no reward variance")
                sample_attempt += 1
                continue

            # The verifier is cheap, while policy/reference scoring is not.
            # Score log-probabilities only for groups that can update policy.
            wrapper.model.eval()
            with torch.no_grad():
                old_logps = _sequence_logps_in_micro_batches(
                    wrapper,
                    example.audio,
                    example.instruction,
                    candidates,
                    length_normalize=config.training.length_normalize,
                    micro_batch_size=config.training.logprob_micro_batch_size,
                )
            reference_logps = _reference_logps(
                wrapper,
                example.audio,
                example.instruction,
                candidates,
                length_normalize=config.training.length_normalize,
                reference_model=config.training.reference_model,
                micro_batch_size=config.training.logprob_micro_batch_size,
            )
            sample_record["old_policy_logps"] = [
                float(value) for value in old_logps.cpu()
            ]
            sample_record["reference_logps"] = [
                float(value) for value in reference_logps.cpu()
            ]
            sample_file.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
            sample_file.flush()

            for optimization_epoch in range(config.training.optimization_epochs):
                wrapper.model.train()
                optimizer.zero_grad(set_to_none=True)
                loss_value = 0.0
                policy_loss_value = 0.0
                kl_value = 0.0
                ratios: list[torch.Tensor] = []
                for candidate_slice in _candidate_slices(
                    len(candidates), config.training.logprob_micro_batch_size
                ):
                    policy_logps = wrapper.sequence_log_probs(
                        example.audio,
                        example.instruction,
                        candidates[candidate_slice],
                        length_normalize=config.training.length_normalize,
                    )
                    chunk_loss, chunk_details = grpo_loss(
                        policy_logps,
                        old_logps[candidate_slice],
                        reference_logps[candidate_slice],
                        advantages[candidate_slice],
                        clip_epsilon=config.training.clip_epsilon,
                        kl_beta=config.training.kl_beta,
                    )
                    chunk_weight = policy_logps.numel() / len(candidates)
                    (chunk_weight * chunk_loss).backward()
                    loss_value += chunk_weight * float(chunk_loss.detach().cpu())
                    policy_loss_value += chunk_weight * float(
                        chunk_details["policy_loss"].detach().cpu()
                    )
                    kl_value += chunk_weight * float(chunk_details["kl"].detach().cpu())
                    ratios.append(chunk_details["ratio"].detach())
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable, config.training.max_grad_norm
                )
                optimizer.step()
                ratio = torch.cat(ratios)
                record: dict[str, Any] = {
                    "optimizer_step": optimizer_step,
                    "optimization_epoch": optimization_epoch,
                    "sample_id": example.sample_id,
                    "loss": loss_value,
                    "policy_loss": policy_loss_value,
                    "kl": kl_value,
                    "mean_reward": float(np.mean(rewards)),
                    "reward_std": float(np.std(rewards)),
                    "reward_min": float(np.min(rewards)),
                    "reward_max": float(np.max(rewards)),
                    "unique_candidates": sample_record["unique_candidates"],
                    "unique_rewards": sample_record["unique_rewards"],
                    "mean_ratio": float(ratio.mean().cpu()),
                    "ratio_min": float(ratio.min().cpu()),
                    "ratio_max": float(ratio.max().cpu()),
                    "clip_fraction": float(
                        ((ratio < 1.0 - config.training.clip_epsilon) | (ratio > 1.0 + config.training.clip_epsilon))
                        .float()
                        .mean()
                        .cpu()
                    ),
                    "grad_norm": float(grad_norm.detach().cpu()),
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                }
                if torch.cuda.is_available():
                    record["gpu_peak_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / 1024**3
                log_file.write(json.dumps(record) + "\n")
                log_file.flush()
            progress.update()
            progress.set_postfix(
                loss=f"{record['loss']:.4f}",
                reward=f"{record['mean_reward']:.3f}",
                kl=f"{record['kl']:.4f}",
            )
            optimizer_step += 1
            sample_attempt += 1
        if optimizer_step < total_steps:
            raise RuntimeError(
                "GRPO exhausted max_sampling_attempts_per_step before finding enough "
                "groups with reward variance"
            )
    progress.close()
    adapter_dir = output_dir / "adapter"
    wrapper.model.save_pretrained(adapter_dir, selected_adapters=["default"])
    wrapper.processor.save_pretrained(adapter_dir)
    return adapter_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/audio_llm/qwen2_audio_grpo_smoke.yaml")
    args = parser.parse_args(argv)
    adapter_dir = train(load_config(args.config))
    print(f"Saved GRPO adapter to {adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
