"""Auditable fidelity, instruction, entity, and hallucination metrics."""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from data_prep.instruction_dataset import numeric_entities, target_for_task
from evaluation.metrics import format_compliance, wer_score


def _tokens(text: str) -> list[str]:
    normalized = re.sub(r"[^a-z0-9]+", " ", (text or "").lower())
    return normalized.split()


def word_error_components(reference: str, prediction: str) -> dict[str, float]:
    """Return Levenshtein substitutions/deletions/insertions and rates."""
    ref = _tokens(reference)
    hyp = _tokens(prediction)
    rows, columns = len(ref) + 1, len(hyp) + 1
    costs = [[0] * columns for _ in range(rows)]
    operations = [[""] * columns for _ in range(rows)]
    for row in range(1, rows):
        costs[row][0] = row
        operations[row][0] = "deletion"
    for column in range(1, columns):
        costs[0][column] = column
        operations[0][column] = "insertion"
    for row in range(1, rows):
        for column in range(1, columns):
            if ref[row - 1] == hyp[column - 1]:
                costs[row][column] = costs[row - 1][column - 1]
                operations[row][column] = "match"
                continue
            choices = (
                (costs[row - 1][column - 1] + 1, "substitution"),
                (costs[row - 1][column] + 1, "deletion"),
                (costs[row][column - 1] + 1, "insertion"),
            )
            costs[row][column], operations[row][column] = min(
                choices, key=lambda item: item[0]
            )

    counts = {"substitutions": 0, "deletions": 0, "insertions": 0}
    row, column = len(ref), len(hyp)
    while row or column:
        operation = operations[row][column]
        if operation == "match":
            row -= 1
            column -= 1
        elif operation == "substitution":
            counts["substitutions"] += 1
            row -= 1
            column -= 1
        elif operation == "deletion":
            counts["deletions"] += 1
            row -= 1
        elif operation == "insertion":
            counts["insertions"] += 1
            column -= 1
        else:
            break
    denominator = max(len(ref), 1)
    return {
        **{key: float(value) for key, value in counts.items()},
        "substitution_rate": counts["substitutions"] / denominator,
        "deletion_rate": counts["deletions"] / denominator,
        "insertion_rate": counts["insertions"] / denominator,
        "wer_from_components": sum(counts.values()) / denominator,
    }


def entity_set_metrics(
    expected: Sequence[str], predicted: Sequence[str]
) -> dict[str, float]:
    normalize = lambda value: " ".join(_tokens(value))
    expected_set = {normalize(value) for value in expected if normalize(value)}
    predicted_set = {normalize(value) for value in predicted if normalize(value)}
    overlap = expected_set & predicted_set
    precision = len(overlap) / len(predicted_set) if predicted_set else float(not expected_set)
    recall = len(overlap) / len(expected_set) if expected_set else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": f1,
        "unsupported_entity_rate": 1.0 - precision,
    }


def parse_structured_response(text: str) -> tuple[bool, str, tuple[str, ...]]:
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return False, "", ()
    if not isinstance(value, dict) or set(value) != {"transcript", "entities"}:
        return False, "", ()
    if not isinstance(value["transcript"], str) or not isinstance(value["entities"], list):
        return False, "", ()
    if not all(isinstance(entity, str) for entity in value["entities"]):
        return False, "", ()
    return True, value["transcript"], tuple(value["entities"])


def instruction_metrics(
    *,
    task_type: str,
    reference: str,
    prediction: str,
    target: str | None = None,
    entities: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute task-aware metrics without hiding acoustic error components."""
    schema_valid = False
    transcript = prediction
    predicted_entities: Sequence[str] = numeric_entities(prediction)
    if task_type == "structured_output":
        schema_valid, transcript, predicted_entities = parse_structured_response(prediction)
    elif entities:
        normalized_prediction = f" {' '.join(_tokens(prediction))} "
        predicted_entities = tuple(
            entity
            for entity in entities
            if f" {' '.join(_tokens(entity))} " in normalized_prediction
        ) + numeric_entities(prediction)

    if target is None:
        target = target_for_task(reference, task_type, tuple(entities))
    target_transcript = target
    if task_type == "structured_output":
        target_valid, parsed_target, _ = parse_structured_response(target)
        if target_valid:
            target_transcript = parsed_target

    metrics: dict[str, Any] = {
        "wer": wer_score(reference, transcript),
        "target_wer": wer_score(target_transcript, transcript),
        **word_error_components(reference, transcript),
        **entity_set_metrics(entities, predicted_entities),
        "format_compliance": format_compliance(transcript),
        "schema_valid": float(schema_valid),
        "silence_false_positive": float(
            not bool(_tokens(reference)) and bool(_tokens(prediction))
        ),
    }
    if task_type == "clean_transcript":
        metrics["instruction_compliance"] = float(
            not bool(re.search(r"\b(?:um|uh|erm|mm|you\s+know)\b", transcript.lower()))
        )
    elif task_type == "display_format":
        metrics["instruction_compliance"] = metrics["format_compliance"]
    elif task_type == "entity_preservation":
        metrics["instruction_compliance"] = metrics["entity_recall"]
    elif task_type == "structured_output":
        metrics["instruction_compliance"] = metrics["schema_valid"]
    else:
        metrics["instruction_compliance"] = float(metrics["wer"] == 0.0)
    return metrics
