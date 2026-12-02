"""Evaluate Audio LLM fidelity, instruction following, and acoustic reliance."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from data_prep.instruction_dataset import (
    HFAudioInstructionDataset,
    InstructionDatasetConfig,
)
from evaluation.instruction_metrics import instruction_metrics
from evaluation.ifeval_metrics import ifeval_metrics
from evaluation.spoken_qa_metrics import spoken_qa_metrics
from models.audio_llm import AudioLLMInterface, build_audio_llm_wrapper


def _mean_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    numeric_keys = sorted(
        {
            key
            for row in rows
            for key, value in row["metrics"].items()
            if isinstance(value, (int, float))
        }
    )
    return {
        key: float(np.mean([float(row["metrics"][key]) for row in rows]))
        for key in numeric_keys
    }


def _load_adapter(wrapper: AudioLLMInterface, adapter_path: str | None) -> None:
    if not adapter_path:
        return
    try:
        from peft import PeftModel
    except ImportError as error:  # pragma: no cover - optional GPU dependency
        raise ImportError("Install requirements-audio-llm.txt to load an adapter") from error
    wrapper.model = PeftModel.from_pretrained(wrapper.model, adapter_path)


def evaluate(config: dict[str, Any]) -> dict[str, dict[str, float]]:
    dataset_values = dict(config["dataset"])
    dataset_values["task_types"] = tuple(dataset_values["task_types"])
    dataset = HFAudioInstructionDataset(
        InstructionDatasetConfig(**dataset_values),
        seed=int(config["runtime"].get("seed", 13)),
    )
    model_config = config["model"]
    wrapper = build_audio_llm_wrapper(
        model_config.get("family", "qwen2_audio"),
        model_config["name"],
        device=config["runtime"].get("device", "cuda"),
        dtype=model_config.get("dtype", "bfloat16"),
        load_in_4bit=bool(model_config.get("load_in_4bit", True)),
        freeze_audio_encoder=True,
    )
    _load_adapter(wrapper, model_config.get("adapter_path"))
    wrapper.model.eval()

    conditions = tuple(config["evaluation"].get("conditions", ["correct_audio"]))
    allowed = {"correct_audio", "shuffled_audio", "muted_audio", "text_only"}
    unknown = set(conditions) - allowed
    if unknown:
        raise ValueError(f"Unknown evaluation conditions: {sorted(unknown)}")

    output_dir = Path(config["runtime"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    generation = config.get("generation", {})
    rows: list[dict[str, Any]] = []
    task_count = len(dataset.config.task_types)
    progress = tqdm(
        total=len(dataset) * len(conditions),
        desc="Audio LLM eval",
        unit="generation",
        dynamic_ncols=True,
    )
    for index in range(len(dataset)):
        example = dataset[index]
        for condition in conditions:
            progress.set_postfix(
                task=example.task_type,
                condition=condition,
                refresh=False,
            )
            if condition == "text_only":
                prediction = wrapper.generate_text_only(
                    example.instruction, **generation
                )
            else:
                audio = example.audio
                if condition == "muted_audio":
                    audio = np.zeros_like(audio)
                elif condition == "shuffled_audio":
                    other_index = (index + task_count) % len(dataset)
                    while (
                        dataset[other_index].metadata.get("source_id")
                        == example.metadata.get("source_id")
                    ):
                        other_index = (other_index + task_count) % len(dataset)
                        if other_index == index:
                            raise ValueError(
                                "Shuffled-audio evaluation requires multiple source audios"
                            )
                    audio = dataset[other_index].audio
                prediction = wrapper.generate(audio, example.instruction, **generation)
            if example.task_type == "spoken_qa":
                metrics = spoken_qa_metrics(
                    prediction, tuple(example.metadata.get("answers", (example.response,)))
                )
            elif example.task_type == "spoken_ifeval":
                metrics = ifeval_metrics(
                    prediction,
                    prompt=example.metadata["prompt"],
                    instruction_id_list=example.metadata["instruction_id_list"],
                    kwargs=example.metadata["kwargs"],
                )
            else:
                metrics = instruction_metrics(
                    task_type=example.task_type,
                    reference=example.reference,
                    target=example.response,
                    prediction=prediction,
                    entities=example.entities,
                )
            rows.append(
                {
                    "sample_id": example.sample_id,
                    "task_type": example.task_type,
                    "condition": condition,
                    "instruction": example.instruction,
                    "reference": example.reference,
                    "target": example.response,
                    "prediction": prediction,
                    "entities": list(example.entities),
                    "metrics": metrics,
                }
            )
            progress.update()
    progress.close()

    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["condition"], row["task_type"])].append(row)
    summary = {
        f"{condition}/{task_type}": _mean_metrics(group_rows)
        for (condition, task_type), group_rows in sorted(grouped.items())
    }
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/audio_llm/qwen2_audio_eval_smoke.yaml"
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Optional PEFT adapter override; omit to evaluate the base model.",
    )
    parser.add_argument(
        "--output-dir", default=None, help="Optional runtime.output_dir override."
    )
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.adapter_path:
        config["model"]["adapter_path"] = args.adapter_path
    if args.output_dir:
        config["runtime"]["output_dir"] = args.output_dir
    print(json.dumps(evaluate(config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
