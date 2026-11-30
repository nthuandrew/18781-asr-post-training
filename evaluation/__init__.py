"""Evaluation metrics and scripts."""

from .eval_pipeline import run_evaluation
from .metrics import (
    compute_metrics,
    entity_preservation_score,
    extract_entities,
    format_compliance,
    harmful_edit_rate,
    reward_hacking_tracker,
    wer_score,
)

__all__ = [
    "run_evaluation",
    "compute_metrics",
    "extract_entities",
    "entity_preservation_score",
    "format_compliance",
    "harmful_edit_rate",
    "reward_hacking_tracker",
    "wer_score",
]
