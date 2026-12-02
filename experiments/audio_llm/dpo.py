"""QLoRA DPO for instruction-conditioned Qwen2-Audio."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import yaml

from data_prep.audio_preference_data import build_controlled_preference
from data_prep.instruction_dataset import HFAudioInstructionDataset, InstructionDatasetConfig
from experiments.audio_llm.sft import AudioLLMModelConfig
from models.audio_llm import AudioLLMInterface, build_audio_llm_wrapper


@dataclass
class DPOTrainingConfig:
    sft_adapter_path: str = "outputs/audio_llm_sft_smoke/adapter"
    reference_model: str = "base"
    steps: int | None = 1
    epochs: int | None = None
    gradient_accumulation_steps: int = 2
    learning_rate: float = 5.0e-6
    beta: float = 0.1
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    length_normalize: bool = False


@dataclass
class DPORuntimeConfig:
    seed: int = 13
    device: str = "cuda"
    output_dir: str = "outputs/audio_llm_dpo_smoke"


@dataclass
class AudioLLMDPOConfig:
    model: AudioLLMModelConfig
    dataset: InstructionDatasetConfig
    training: DPOTrainingConfig
    runtime: DPORuntimeConfig

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": asdict(self.model),
            "dataset": asdict(self.dataset),
            "training": asdict(self.training),
            "runtime": asdict(self.runtime),
        }


def load_config(path: str | Path) -> AudioLLMDPOConfig:
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    dataset_values = dict(values.get("dataset", {}))
    if "task_types" in dataset_values:
        dataset_values["task_types"] = tuple(dataset_values["task_types"])
    return AudioLLMDPOConfig(
        model=AudioLLMModelConfig(**values.get("model", {})),
        dataset=InstructionDatasetConfig(**dataset_values),
        training=DPOTrainingConfig(**values.get("training", {})),
        runtime=DPORuntimeConfig(**values.get("runtime", {})),
    )


def dpo_loss(
    policy_logps: torch.Tensor,
    reference_logps: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return standard DPO loss and the scaled preference logit."""
    if policy_logps.shape != (2,) or reference_logps.shape != (2,):
        raise ValueError("DPO expects [chosen, rejected] log-probabilities")
    policy_margin = policy_logps[0] - policy_logps[1]
    reference_margin = reference_logps[0] - reference_logps[1]
    preference_logit = float(beta) * (policy_margin - reference_margin)
    return -F.logsigmoid(preference_logit), preference_logit


def dpo_logp_gradients(preference_logit: torch.Tensor, beta: float) -> torch.Tensor:
    """Return d(loss)/d([chosen_logp, rejected_logp]) for one DPO pair."""
    if preference_logit.numel() != 1:
        raise ValueError("preference_logit must contain exactly one value")
    chosen_gradient = float(beta) * (torch.sigmoid(preference_logit) - 1.0)
    return torch.stack((chosen_gradient, -chosen_gradient)).reshape(2)


def _total_steps(config: DPOTrainingConfig, dataset_size: int) -> int:
    if config.steps is not None and config.epochs is not None:
        raise ValueError("Set only training.steps or training.epochs")
    if config.steps is not None:
        if config.steps <= 0:
            raise ValueError("training.steps must be positive")
        return config.steps
    if config.epochs is None or config.epochs <= 0:
        raise ValueError("Set a positive training.steps or training.epochs")
    return math.ceil(dataset_size * config.epochs / config.gradient_accumulation_steps)


def _load_trainable_adapter(
    wrapper: AudioLLMInterface, config: AudioLLMDPOConfig
) -> None:
    try:
        from peft import PeftModel, prepare_model_for_kbit_training
    except ImportError as error:  # pragma: no cover - optional GPU dependency
        raise ImportError("Install requirements-audio-llm.txt before DPO") from error
    adapter_path = Path(config.training.sft_adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing SFT adapter: {adapter_path}")
    model = wrapper.model
    if config.model.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.training.gradient_checkpointing,
        )
    wrapper.model = PeftModel.from_pretrained(
        model,
        adapter_path,
        is_trainable=True,
    )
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
    # Candidate log-probabilities are first measured without gradients, then
    # recomputed one at a time for backward. Disable LoRA dropout so both passes
    # represent the same policy and the streamed gradient is exact.
    for module in wrapper.model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def _reference_logps(
    wrapper: AudioLLMInterface,
    audio: Any,
    instruction: str,
    candidates: Sequence[str],
    *,
    length_normalize: bool,
    reference_model: str,
) -> torch.Tensor:
    """Score with a frozen base or frozen copy of the initial SFT adapter."""
    was_training = wrapper.model.training
    wrapper.model.eval()
    if reference_model == "sft_adapter":
        wrapper.model.set_adapter("reference", inference_mode=True)
        with torch.no_grad():
            scores = torch.cat(
                [
                    wrapper.sequence_log_probs(
                        audio,
                        instruction,
                        [candidate],
                        length_normalize=length_normalize,
                    )
                    for candidate in candidates
                ]
            )
        wrapper.model.set_adapter("default", inference_mode=False)
    else:
        with wrapper.model.disable_adapter(), torch.no_grad():
            scores = torch.cat(
                [
                    wrapper.sequence_log_probs(
                        audio,
                        instruction,
                        [candidate],
                        length_normalize=length_normalize,
                    )
                    for candidate in candidates
                ]
            )
    wrapper.model.train(was_training)
    return scores


def _policy_logps_no_grad(
    wrapper: AudioLLMInterface,
    audio: Any,
    instruction: str,
    candidates: Sequence[str],
    *,
    length_normalize: bool,
) -> torch.Tensor:
    """Measure candidates independently without retaining either compute graph."""
    was_training = wrapper.model.training
    wrapper.model.eval()
    with torch.no_grad():
        scores = torch.cat(
            [
                wrapper.sequence_log_probs(
                    audio,
                    instruction,
                    [candidate],
                    length_normalize=length_normalize,
                )
                for candidate in candidates
            ]
        )
    wrapper.model.train(was_training)
    return scores


def train(config: AudioLLMDPOConfig) -> Path:
    if config.training.gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    random.seed(config.runtime.seed)
    np.random.seed(config.runtime.seed)
    torch.manual_seed(config.runtime.seed)
    dataset = HFAudioInstructionDataset(config.dataset, seed=config.runtime.seed)
    if len(dataset) == 0:
        raise ValueError("Instruction dataset is empty")
    wrapper = build_audio_llm_wrapper(
        config.model.family,
        config.model.name,
        device=config.runtime.device,
        dtype=config.model.dtype,
        load_in_4bit=config.model.load_in_4bit,
        freeze_audio_encoder=config.model.freeze_audio_encoder,
    )
    _load_trainable_adapter(wrapper, config)
    wrapper.model.train()
    trainable = [parameter for parameter in wrapper.model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable adapter parameters were loaded")
    optimizer = torch.optim.AdamW(trainable, lr=config.training.learning_rate)

    output_dir = Path(config.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config.as_dict(), sort_keys=False), encoding="utf-8"
    )
    total_steps = _total_steps(config.training, len(dataset))
    order = list(range(len(dataset)))
    rng = random.Random(config.runtime.seed)
    rng.shuffle(order)
    cursor = 0
    log_path = output_dir / "training_log.jsonl"
    pair_log_path = output_dir / "preference_pairs.jsonl"
    progress = tqdm(total=total_steps, desc="Audio LLM QLoRA DPO", unit="step")
    with (
        log_path.open("w", encoding="utf-8") as log_file,
        pair_log_path.open("w", encoding="utf-8") as pair_file,
    ):
        for optimizer_step in range(total_steps):
            optimizer.zero_grad(set_to_none=True)
            sample_losses: list[float] = []
            logits: list[float] = []
            policy_margins: list[float] = []
            reference_margins: list[float] = []
            pair_types: list[str] = []
            sample_ids: list[str] = []
            for _ in range(config.training.gradient_accumulation_steps):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                pair = build_controlled_preference(dataset[order[cursor]])
                cursor += 1
                candidates = [pair.chosen, pair.rejected]
                reference_logps = _reference_logps(
                    wrapper,
                    pair.example.audio,
                    pair.example.instruction,
                    candidates,
                    length_normalize=config.training.length_normalize,
                    reference_model=config.training.reference_model,
                )
                policy_logps = _policy_logps_no_grad(
                    wrapper,
                    pair.example.audio,
                    pair.example.instruction,
                    candidates,
                    length_normalize=config.training.length_normalize,
                )
                loss, preference_logit = dpo_loss(
                    policy_logps, reference_logps, config.training.beta
                )
                logp_gradients = dpo_logp_gradients(
                    preference_logit, config.training.beta
                ) / config.training.gradient_accumulation_steps
                # Recompute and backpropagate one candidate at a time. This is
                # algebraically the same DPO gradient, but bounds activation
                # memory to one long response instead of a chosen/rejected batch.
                for candidate, logp_gradient in zip(candidates, logp_gradients):
                    candidate_logp = wrapper.sequence_log_probs(
                        pair.example.audio,
                        pair.example.instruction,
                        [candidate],
                        length_normalize=config.training.length_normalize,
                    )[0]
                    (logp_gradient * candidate_logp).backward()
                sample_losses.append(float(loss.detach().cpu()))
                logits.append(float(preference_logit.detach().cpu()))
                policy_margins.append(float((policy_logps[0] - policy_logps[1]).detach().cpu()))
                reference_margins.append(float((reference_logps[0] - reference_logps[1]).cpu()))
                pair_types.append(pair.error_type)
                sample_ids.append(pair.example.sample_id)
                pair_file.write(
                    json.dumps(
                        {
                            "optimizer_step": optimizer_step,
                            "sample_id": pair.example.sample_id,
                            "task_type": pair.example.task_type,
                            "error_type": pair.error_type,
                            "instruction": pair.example.instruction,
                            "chosen": pair.chosen,
                            "rejected": pair.rejected,
                            "policy_logps": [float(value) for value in policy_logps.detach().cpu()],
                            "reference_logps": [float(value) for value in reference_logps.cpu()],
                        }
                    )
                    + "\n"
                )
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, config.training.max_grad_norm)
            optimizer.step()
            record: dict[str, Any] = {
                "optimizer_step": optimizer_step,
                "loss": float(np.mean(sample_losses)),
                "sample_losses": sample_losses,
                "preference_logit": float(np.mean(logits)),
                "preference_logits": logits,
                "policy_margin": float(np.mean(policy_margins)),
                "reference_margin": float(np.mean(reference_margins)),
                "grad_norm": float(grad_norm.detach().cpu()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "effective_batch_size": config.training.gradient_accumulation_steps,
                "sample_ids": sample_ids,
                "pair_types": pair_types,
            }
            if torch.cuda.is_available():
                record["gpu_peak_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / 1024**3
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            pair_file.flush()
            progress.update()
            progress.set_postfix(loss=f"{record['loss']:.4f}", logit=f"{record['preference_logit']:.4f}")
    progress.close()
    adapter_dir = output_dir / "adapter"
    wrapper.model.save_pretrained(adapter_dir, selected_adapters=["default"])
    wrapper.processor.save_pretrained(adapter_dir)
    return adapter_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/audio_llm/qwen2_audio_dpo_smoke.yaml")
    args = parser.parse_args(argv)
    adapter_dir = train(load_config(args.config))
    print(f"Saved DPO adapter to {adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
