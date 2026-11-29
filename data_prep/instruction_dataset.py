"""Canonical schema for instruction-conditioned speech post-training data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


SUPPORTED_TASKS = {
    "verbatim",
    "clean_transcript",
    "display_format",
    "entity_preservation",
    "structured_output",
}


@dataclass(frozen=True)
class AudioInstructionExample:
    """One audio/instruction/response example shared by SFT, DPO, and GRPO."""

    sample_id: str
    audio: Any
    instruction: str
    response: str
    reference: str
    task_type: str
    entities: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("sample_id", "instruction", "response", "reference"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be non-empty")
        if self.task_type not in SUPPORTED_TASKS:
            choices = ", ".join(sorted(SUPPORTED_TASKS))
            raise ValueError(f"Unsupported task_type={self.task_type!r}; choose {choices}")

    def as_record(self) -> dict[str, Any]:
        return {
            "id": self.sample_id,
            "audio": self.audio,
            "instruction": self.instruction,
            "response": self.response,
            "reference": self.reference,
            "task_type": self.task_type,
            "entities": list(self.entities),
            "metadata": self.metadata,
        }
