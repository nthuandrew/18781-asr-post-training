"""QLoRA supervised fine-tuning for instruction-conditioned audio LLMs."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
from tqdm.auto import tqdm
import yaml

from data_prep.instruction_dataset import (
    HFAudioInstructionDataset,
    InstructionDatasetConfig,
)
from models.audio_llm import AudioLLMInterface, build_audio_llm_wrapper


@dataclass
class AudioLLMModelConfig:
    family: str = "qwen2_audio"
    name: str = "Qwen/Qwen2-Audio-7B-Instruct"
    dtype: str = "bfloat16"
    load_in_4bit: bool = True
    freeze_audio_encoder: bool = True


@dataclass
class LoRAConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target: str = "language_model"


@dataclass
class TrainingConfig:
    steps: int | None = 2
    epochs: int | None = None
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2.0e-4
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    validation_interval: int | None = None
    validation_batches: int = 8
    checkpoint_interval: int | None = None


@dataclass
class RuntimeConfig:
    seed: int = 13
    device: str = "cuda"
    output_dir: str = "outputs/audio_llm_sft_smoke"


@dataclass
class AudioLLMSFTConfig:
    model: AudioLLMModelConfig
    dataset: InstructionDatasetConfig
    validation_dataset: InstructionDatasetConfig | None
    lora: LoRAConfig
    training: TrainingConfig
    runtime: RuntimeConfig

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": asdict(self.model),
            "dataset": asdict(self.dataset),
            "validation_dataset": (
                asdict(self.validation_dataset) if self.validation_dataset else None
            ),
            "lora": asdict(self.lora),
            "training": asdict(self.training),
            "runtime": asdict(self.runtime),
        }


def load_config(path: str | Path) -> AudioLLMSFTConfig:
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    dataset_values = dict(values.get("dataset", {}))
    if "task_types" in dataset_values:
        dataset_values["task_types"] = tuple(dataset_values["task_types"])
    validation_values = values.get("validation_dataset")
    if validation_values is not None:
        validation_values = dict(validation_values)
        if "task_types" in validation_values:
            validation_values["task_types"] = tuple(validation_values["task_types"])
    return AudioLLMSFTConfig(
        model=AudioLLMModelConfig(**values.get("model", {})),
        dataset=InstructionDatasetConfig(**dataset_values),
        validation_dataset=(
            InstructionDatasetConfig(**validation_values)
            if validation_values is not None
            else None
        ),
        lora=LoRAConfig(**values.get("lora", {})),
        training=TrainingConfig(**values.get("training", {})),
        runtime=RuntimeConfig(**values.get("runtime", {})),
    )


def _total_optimizer_steps(config: TrainingConfig, dataset_size: int) -> int:
    if config.steps is not None and config.epochs is not None:
        raise ValueError("Set only training.steps or training.epochs")
    if config.steps is not None:
        if config.steps <= 0:
            raise ValueError("training.steps must be positive")
        return config.steps
    if config.epochs is None or config.epochs <= 0:
        raise ValueError("Set a positive training.steps or training.epochs")
    effective_batch = config.micro_batch_size * config.gradient_accumulation_steps
    return math.ceil(dataset_size * config.epochs / effective_batch)


def _attach_lora(wrapper: AudioLLMInterface, config: AudioLLMSFTConfig) -> None:
    try:
        from peft import (
            LoraConfig as PeftLoraConfig,
            get_peft_model,
            prepare_model_for_kbit_training,
        )
    except ImportError as error:  # pragma: no cover - optional GPU dependency
        raise ImportError(
            "Install requirements-audio-llm.txt before running QLoRA SFT"
        ) from error

    model = wrapper.model
    if config.model.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.training.gradient_checkpointing,
        )
    elif config.training.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if config.lora.target != "language_model":
        raise ValueError("Only lora.target=language_model is supported in the pilot")
    target_modules = (
        r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    )
    wrapper.model = get_peft_model(
        model,
        PeftLoraConfig(
            r=config.lora.rank,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        ),
    )
    # Defense in depth: no adapter or base audio-tower parameter should train.
    for name, parameter in wrapper.model.named_parameters():
        if "audio_tower" in name:
            parameter.requires_grad_(False)


def _next_batch(
    dataset: HFAudioInstructionDataset,
    order: list[int],
    cursor: int,
    batch_size: int,
    rng: random.Random,
) -> tuple[list[Any], int, int]:
    rows: list[Any] = []
    completed_epochs = 0
    while len(rows) < batch_size:
        if cursor >= len(order):
            rng.shuffle(order)
            cursor = 0
            completed_epochs += 1
        rows.append(dataset[order[cursor]])
        cursor += 1
    return rows, cursor, completed_epochs


def _validation_loss(
    wrapper: Qwen2AudioWrapper,
    dataset: HFAudioInstructionDataset,
    *,
    batch_size: int,
    max_batches: int,
) -> tuple[float, list[float]]:
    """Compute deterministic held-out assistant-only loss."""
    was_training = wrapper.model.training
    wrapper.model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            if len(losses) >= max_batches:
                break
            rows = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
            loss = wrapper.sft_batch_loss(
                [row.audio for row in rows],
                [row.instruction for row in rows],
                [row.response for row in rows],
            )
            losses.append(float(loss.detach().cpu()))
    wrapper.model.train(was_training)
    return float(np.mean(losses)), losses


def train(config: AudioLLMSFTConfig) -> Path:
    random.seed(config.runtime.seed)
    np.random.seed(config.runtime.seed)
    torch.manual_seed(config.runtime.seed)
    dataset = HFAudioInstructionDataset(config.dataset, seed=config.runtime.seed)
    if len(dataset) == 0:
        raise ValueError("Instruction dataset is empty")
    validation_dataset = (
        HFAudioInstructionDataset(
            config.validation_dataset, seed=config.runtime.seed + 1
        )
        if config.validation_dataset is not None
        else None
    )
    if config.training.validation_interval is not None:
        if config.training.validation_interval <= 0:
            raise ValueError("validation_interval must be positive")
        if validation_dataset is None:
            raise ValueError("validation_interval requires validation_dataset")
    if (
        config.training.checkpoint_interval is not None
        and config.training.checkpoint_interval <= 0
    ):
        raise ValueError("checkpoint_interval must be positive")

    wrapper = build_audio_llm_wrapper(
        config.model.family,
        config.model.name,
        device=config.runtime.device,
        dtype=config.model.dtype,
        load_in_4bit=config.model.load_in_4bit,
        freeze_audio_encoder=config.model.freeze_audio_encoder,
    )
    _attach_lora(wrapper, config)
    wrapper.model.train()
    trainable = [parameter for parameter in wrapper.model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters were created")
    optimizer = torch.optim.AdamW(trainable, lr=config.training.learning_rate)

    total_steps = _total_optimizer_steps(config.training, len(dataset))
    output_dir = Path(config.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config.as_dict(), sort_keys=False), encoding="utf-8"
    )

    rng = random.Random(config.runtime.seed)
    order = list(range(len(dataset)))
    rng.shuffle(order)
    cursor = 0
    epoch = 1
    log_path = output_dir / "training_log.jsonl"
    validation_log_path = output_dir / "validation_log.jsonl"
    started_at = time.monotonic()
    examples_seen = 0
    progress = tqdm(total=total_steps, desc="Audio LLM QLoRA SFT", unit="step")
    with (
        log_path.open("w", encoding="utf-8") as log_file,
        validation_log_path.open("w", encoding="utf-8") as validation_log,
    ):
        for optimizer_step in range(total_steps):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            optimizer.zero_grad(set_to_none=True)
            micro_losses: list[float] = []
            sample_ids: list[str] = []
            task_types: list[str] = []
            for _ in range(config.training.gradient_accumulation_steps):
                rows, cursor, completed_epochs = _next_batch(
                    dataset,
                    order,
                    cursor,
                    config.training.micro_batch_size,
                    rng,
                )
                epoch += completed_epochs
                loss = wrapper.sft_batch_loss(
                    [row.audio for row in rows],
                    [row.instruction for row in rows],
                    [row.response for row in rows],
                )
                (loss / config.training.gradient_accumulation_steps).backward()
                micro_losses.append(float(loss.detach().cpu()))
                sample_ids.extend(row.sample_id for row in rows)
                task_types.extend(row.task_type for row in rows)
                examples_seen += len(rows)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, config.training.max_grad_norm
            )
            optimizer.step()
            record: dict[str, Any] = {
                "optimizer_step": optimizer_step,
                "epoch": epoch,
                "loss": float(np.mean(micro_losses)),
                "micro_losses": micro_losses,
                "effective_batch_size": (
                    config.training.micro_batch_size
                    * config.training.gradient_accumulation_steps
                ),
                "grad_norm": float(grad_norm.detach().cpu()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "sample_ids": sample_ids,
                "task_types": task_types,
                "examples_seen": examples_seen,
                "elapsed_seconds": time.monotonic() - started_at,
            }
            if torch.cuda.is_available():
                record["gpu_peak_memory_allocated_gb"] = (
                    torch.cuda.max_memory_allocated() / 1024**3
                )
            completed_step = optimizer_step + 1
            if (
                validation_dataset is not None
                and config.training.validation_interval is not None
                and completed_step % config.training.validation_interval == 0
            ):
                validation_loss, validation_losses = _validation_loss(
                    wrapper,
                    validation_dataset,
                    batch_size=config.training.micro_batch_size,
                    max_batches=config.training.validation_batches,
                )
                validation_record = {
                    "optimizer_step": optimizer_step,
                    "validation_loss": validation_loss,
                    "batch_losses": validation_losses,
                    "evaluated_examples": sum(
                        min(
                            config.training.micro_batch_size,
                            max(
                                len(validation_dataset)
                                - batch * config.training.micro_batch_size,
                                0,
                            ),
                        )
                        for batch in range(len(validation_losses))
                    ),
                    "elapsed_seconds": time.monotonic() - started_at,
                }
                validation_log.write(json.dumps(validation_record) + "\n")
                validation_log.flush()
                record["validation_loss"] = validation_loss
            if (
                config.training.checkpoint_interval is not None
                and completed_step % config.training.checkpoint_interval == 0
                and completed_step < total_steps
            ):
                checkpoint_dir = output_dir / "checkpoints" / f"step-{completed_step:06d}"
                wrapper.model.save_pretrained(checkpoint_dir)
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            progress.update(1)
            postfix = {"loss": f"{record['loss']:.4f}"}
            if "validation_loss" in record:
                postfix["val"] = f"{record['validation_loss']:.4f}"
            progress.set_postfix(**postfix)
    progress.close()

    adapter_dir = output_dir / "adapter"
    wrapper.model.save_pretrained(adapter_dir)
    wrapper.processor.save_pretrained(adapter_dir)
    return adapter_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/audio_llm/qwen2_audio_sft_smoke.yaml"
    )
    args = parser.parse_args(argv)
    adapter_dir = train(load_config(args.config))
    print(f"Saved adapter to {adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
