#!/usr/bin/env python3
"""Summarize matched Audio LLM SFT/DPO/GRPO evaluations and training logs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np


METRICS = (
    "target_wer",
    "instruction_compliance",
    "schema_valid",
    "entity_f1",
    "insertion_rate",
    "unsupported_entity_rate",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def source_id(sample_id: str) -> str:
    """Remove the task suffix while preserving source IDs that contain colons."""
    return sample_id.rsplit(":", 1)[0]


def mean_metric(rows: Sequence[dict[str, Any]], metric: str) -> float:
    return float(np.mean([float(row["metrics"][metric]) for row in rows]))


def summarize_predictions(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    correct = [row for row in rows if row["condition"] == "correct_audio"]
    tasks = sorted({row["task_type"] for row in rows})
    conditions = sorted({row["condition"] for row in rows})
    macro = {metric: mean_metric(correct, metric) for metric in METRICS}
    structured = [row for row in correct if row["task_type"] == "structured_output"]
    macro["structured_schema_valid"] = mean_metric(structured, "schema_valid")
    return {
        "correct_audio_macro": macro,
        "target_wer_by_task": {
            task: mean_metric(
                [row for row in correct if row["task_type"] == task], "target_wer"
            )
            for task in tasks
        },
        "target_wer_by_condition": {
            condition: mean_metric(
                [row for row in rows if row["condition"] == condition], "target_wer"
            )
            for condition in conditions
        },
        "row_count": len(rows),
        "source_count": len({source_id(row["sample_id"]) for row in rows}),
    }


def source_metric(rows: Sequence[dict[str, Any]], metric: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["condition"] == "correct_audio":
            grouped[source_id(row["sample_id"])].append(float(row["metrics"][metric]))
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def paired_bootstrap(
    first: Sequence[dict[str, Any]],
    second: Sequence[dict[str, Any]],
    metric: str,
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    first_values = source_metric(first, metric)
    second_values = source_metric(second, metric)
    keys = sorted(set(first_values) & set(second_values))
    if not keys or len(keys) != len(first_values) or len(keys) != len(second_values):
        raise ValueError(f"Models do not share identical source IDs for {metric}")
    differences = np.asarray(
        [first_values[key] - second_values[key] for key in keys], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(keys), size=(samples, len(keys)))
    bootstrap_means = differences[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        "mean_difference": float(differences.mean()),
        "ci_95": [float(low), float(high)],
        "source_count": len(keys),
        "bootstrap_samples": samples,
    }


def plot_training_curves(
    dpo_rows: Sequence[dict[str, Any]],
    grpo_rows: Sequence[dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plots = (
        (
            "dpo_loss_curve.png",
            [row["optimizer_step"] + 1 for row in dpo_rows],
            [row["loss"] for row in dpo_rows],
            "DPO loss",
            "Optimizer step",
            "Loss",
        ),
        (
            "dpo_preference_logit_curve.png",
            [row["optimizer_step"] + 1 for row in dpo_rows],
            [row["preference_logit"] for row in dpo_rows],
            "DPO preference logit",
            "Optimizer step",
            "β · [(policy margin) − (reference margin)]",
        ),
        (
            "grpo_reward_curve.png",
            [row["optimizer_step"] + 1 for row in grpo_rows],
            [row["mean_reward"] for row in grpo_rows],
            "GRPO sampled-group mean reward",
            "Optimizer step",
            "Mean reward",
        ),
        (
            "grpo_kl_curve.png",
            [row["optimizer_step"] + 1 for row in grpo_rows],
            [row["kl"] for row in grpo_rows],
            "GRPO reference KL estimate",
            "Optimizer step",
            "KL",
        ),
    )
    for filename, x, y, title, xlabel, ylabel in plots:
        fig, axis = plt.subplots(figsize=(7.2, 4.2))
        axis.plot(x, y, marker="o", markersize=3, linewidth=1.5)
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)


def parse_model(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=OUTPUT_DIR")
    name, directory = value.split("=", 1)
    return name, Path(directory)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", type=parse_model, required=True)
    parser.add_argument("--dpo-log", type=Path, required=True)
    parser.add_argument("--grpo-log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)

    predictions = {
        name: load_jsonl(directory / "predictions.jsonl")
        for name, directory in args.model
    }
    model_names = list(predictions)
    comparisons: dict[str, Any] = {}
    for first_index in range(len(model_names)):
        for second_index in range(first_index):
            first = model_names[first_index]
            second = model_names[second_index]
            comparisons[f"{first}_minus_{second}"] = {
                metric: paired_bootstrap(
                    predictions[first],
                    predictions[second],
                    metric,
                    samples=args.bootstrap_samples,
                    seed=args.seed,
                )
                for metric in (
                    "target_wer",
                    "instruction_compliance",
                    "entity_f1",
                    "insertion_rate",
                )
            }

    dpo_rows = load_jsonl(args.dpo_log)
    grpo_rows = load_jsonl(args.grpo_log)
    result = {
        "models": {
            name: summarize_predictions(rows) for name, rows in predictions.items()
        },
        "paired_bootstrap": comparisons,
        "training": {
            "dpo_steps": len(dpo_rows),
            "grpo_steps": len(grpo_rows),
            "dpo_final_loss": float(dpo_rows[-1]["loss"]),
            "dpo_final_preference_logit": float(dpo_rows[-1]["preference_logit"]),
            "grpo_mean_kl": float(np.mean([row["kl"] for row in grpo_rows])),
            "grpo_mean_unique_candidates": float(
                np.mean([row["unique_candidates"] for row in grpo_rows])
            ),
            "grpo_mean_unique_rewards": float(
                np.mean([row["unique_rewards"] for row in grpo_rows])
            ),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    plot_training_curves(dpo_rows, grpo_rows, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
