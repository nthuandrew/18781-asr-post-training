"""Standard IFEval constraint metrics for spoken instruction following."""

from __future__ import annotations

from typing import Any, Sequence


def ifeval_metrics(
    prediction: str,
    *,
    prompt: str,
    instruction_id_list: Sequence[str],
    kwargs: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """Score one response with lm-eval's standard IFEval implementation."""
    if not instruction_id_list or len(instruction_id_list) != len(kwargs):
        raise ValueError("IFEval requires aligned, non-empty instructions and kwargs")
    try:
        from lm_eval.tasks.ifeval.utils import process_results
    except ImportError as error:  # pragma: no cover - dependency guard
        raise ImportError(
            "Install requirements-audio-llm.txt for IFEval scoring"
        ) from error
    result = process_results(
        {
            "key": "spoken-ifeval",
            "prompt": str(prompt),
            "instruction_id_list": list(instruction_id_list),
            "kwargs": list(kwargs),
        },
        [str(prediction)],
    )
    strict = [float(value) for value in result["inst_level_strict_acc"]]
    loose = [float(value) for value in result["inst_level_loose_acc"]]
    return {
        "prompt_strict_accuracy": float(result["prompt_level_strict_acc"]),
        "instruction_strict_accuracy": sum(strict) / len(strict),
        "prompt_loose_accuracy": float(result["prompt_level_loose_acc"]),
        "instruction_loose_accuracy": sum(loose) / len(loose),
        "constraints_passed_strict": float(sum(strict)),
        "constraints_total": float(len(strict)),
    }
