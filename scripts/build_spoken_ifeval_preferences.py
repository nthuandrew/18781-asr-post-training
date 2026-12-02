#!/usr/bin/env python3
"""Build on-policy Spoken-IFEval DPO pairs from an SFT adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Sequence

import torch
from tqdm.auto import tqdm

from data_prep.instruction_dataset import (
    HFAudioInstructionDataset,
    InstructionDatasetConfig,
)
from evaluation.ifeval_metrics import ifeval_metrics
from models.audio_llm import build_audio_llm_wrapper


def _load_adapter(wrapper: Any, adapter_path: Path) -> None:
    try:
        from peft import PeftModel
    except ImportError as error:  # pragma: no cover
        raise ImportError("Install requirements-audio-llm.txt") from error
    wrapper.model = PeftModel.from_pretrained(wrapper.model, adapter_path)
    wrapper.model.eval()


def _score(example: Any, candidate: str) -> tuple[float, dict[str, float]]:
    metrics = ifeval_metrics(
        candidate,
        prompt=example.metadata["prompt"],
        instruction_id_list=example.metadata["instruction_id_list"],
        kwargs=example.metadata["kwargs"],
    )
    score = (
        metrics["instruction_strict_accuracy"]
        + metrics["prompt_strict_accuracy"]
    )
    return float(score), metrics


def build_preferences(
    *,
    manifest_path: Path,
    output_path: Path,
    adapter_path: Path,
    examples: int,
    num_generations: int,
    generation_batch_size: int,
    seed: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: str,
) -> Path:
    if num_generations < 2:
        raise ValueError("num_generations must be at least two")
    if generation_batch_size <= 0:
        raise ValueError("generation_batch_size must be positive")
    dataset = HFAudioInstructionDataset(
        InstructionDatasetConfig(
            format="spoken_ifeval_manifest",
            path=str(manifest_path),
            subset=None,
            split="train",
            sampling_rate=16_000,
            examples=examples,
            selection="shuffle",
            task_types=("spoken_ifeval",),
            instruction_split="train",
        ),
        seed=seed,
    )
    wrapper = build_audio_llm_wrapper(
        "qwen2_5_omni",
        "Qwen/Qwen2.5-Omni-3B",
        device=device,
        dtype="bfloat16",
        load_in_4bit=True,
        freeze_audio_encoder=True,
    )
    _load_adapter(wrapper, adapter_path)
    torch.manual_seed(seed)
    random.seed(seed)

    source_rows = {
        str(row["id"]): row
        for row in (
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    audit_path = output_path.with_suffix(".candidates.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prior_records: dict[str, dict[str, Any]] = {}
    if audit_path.exists():
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            prior_records[str(record["sample_id"])] = record

    def preference_row(record: dict[str, Any]) -> dict[str, Any] | None:
        if not record["accepted"]:
            return None
        best_index = max(
            range(len(record["candidates"])), key=lambda i: record["scores"][i]
        )
        worst_index = min(
            range(len(record["candidates"])), key=lambda i: record["scores"][i]
        )
        row = dict(source_rows[str(record["sample_id"])])
        row["response"] = record["candidates"][best_index]
        row["rejected"] = record["candidates"][worst_index]
        row["preference_source"] = "sft_on_policy"
        row["chosen_score"] = record["scores"][best_index]
        row["rejected_score"] = record["scores"][worst_index]
        return row

    accepted = [
        row
        for record in prior_records.values()
        if (row := preference_row(record)) is not None
    ]
    completed = set(prior_records)
    with audit_path.open("a", encoding="utf-8") as audit:
        progress = tqdm(
            total=len(dataset),
            initial=len(completed),
            desc="Spoken-IFEval preference generation",
            unit="prompt",
        )
        for index in range(len(dataset)):
            example = dataset[index]
            if example.sample_id in completed:
                continue
            torch.manual_seed(seed + index)
            candidates: list[str] = []
            while len(candidates) < num_generations:
                batch_size = min(
                    generation_batch_size,
                    num_generations - len(candidates),
                )
                candidates.extend(
                    wrapper.generate_candidates(
                    example.audio,
                    example.instruction,
                    batch_size,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    )
                )
            scored = [_score(example, candidate) for candidate in candidates]
            best_index = max(range(len(candidates)), key=lambda i: scored[i][0])
            worst_index = min(range(len(candidates)), key=lambda i: scored[i][0])
            record = {
                "sample_id": example.sample_id,
                "candidates": candidates,
                "scores": [score for score, _ in scored],
                "metrics": [metrics for _, metrics in scored],
                "accepted": scored[best_index][0] > scored[worst_index][0],
            }
            audit.write(json.dumps(record, ensure_ascii=False) + "\n")
            audit.flush()
            row = preference_row(record)
            if row is not None:
                accepted.append(row)
            completed.add(example.sample_id)
            progress.update()
            progress.set_postfix(
                accepted=len(accepted),
                rate=f"{len(accepted) / len(completed):.3f}",
            )
        progress.close()
    if not accepted:
        raise RuntimeError("No on-policy candidates had an IFEval score margin")
    with output_path.open("w", encoding="utf-8") as handle:
        for row in accepted:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"accepted={len(accepted)}/{len(dataset)} "
        f"rate={len(accepted) / len(dataset):.3f}"
    )
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/spoken_ifeval/manifest_train.jsonl")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/spoken_ifeval/manifest_preferences_smoke.jsonl"),
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=Path("outputs/qwen25_omni_spoken_ifeval_sft_smoke/adapter"),
    )
    parser.add_argument("--examples", type=int, default=16)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--generation-batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    path = build_preferences(
        manifest_path=args.manifest,
        output_path=args.output,
        adapter_path=args.adapter_path,
        examples=args.examples,
        num_generations=args.num_generations,
        generation_batch_size=args.generation_batch_size,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        device=args.device,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
