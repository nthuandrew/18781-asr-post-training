"""Controlled preference pairs for instruction-conditioned speech models."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re

from data_prep.instruction_dataset import AudioInstructionExample


@dataclass(frozen=True)
class AudioPreferencePair:
    """Chosen and rejected responses sharing one audio and instruction."""

    example: AudioInstructionExample
    chosen: str
    rejected: str
    error_type: str

    def __post_init__(self) -> None:
        if not self.chosen.strip() or not self.rejected.strip():
            raise ValueError("Preference responses must be non-empty")
        if self.chosen == self.rejected:
            raise ValueError("Chosen and rejected responses must differ")


def _replace_first_entity(text: str, entities: tuple[str, ...]) -> str | None:
    for entity in entities:
        if entity and entity in text:
            replacement = "999" if re.fullmatch(r"\d+(?:[.,]\d+)?", entity) else "UNKNOWN"
            return text.replace(entity, replacement, 1)
    return None


def build_controlled_preference(example: AudioInstructionExample) -> AudioPreferencePair:
    """Create one deterministic, auditable failure for a gold response.

    This pilot intentionally avoids selecting pairs only by WER. Each rejected
    answer violates the current instruction while retaining most lexical
    content, making the preference source inspectable before online sampling.
    """
    chosen = example.response
    if example.task_type == "spoken_qa":
        rejected = str(example.metadata.get("hard_negative", "")).strip()
        if not rejected:
            rejected = "I cannot determine the answer from the audio."
        error_type = "wrong_answer"
    elif example.task_type == "spoken_ifeval":
        rejected = str(example.metadata.get("rejected", "")).strip()
        if not rejected:
            raise ValueError(
                "Spoken-IFEval DPO requires an audited rejected response in metadata"
            )
        error_type = "constraint_violation"
    elif example.task_type == "structured_output":
        # Preserve the transcript and entities while violating strict JSON with
        # Python-dict quoting. This is a harder, format-isolating negative than
        # dropping the schema and lexical content at the same time.
        rejected = str(json.loads(chosen))
        error_type = "schema_violation"
    elif example.task_type == "display_format" and chosen != example.reference:
        rejected = example.reference
        error_type = "wrong_style"
    elif example.task_type == "clean_transcript" and chosen != example.reference:
        rejected = example.reference
        error_type = "instruction_failure"
    elif example.task_type == "entity_preservation":
        rejected = _replace_first_entity(chosen, example.entities)
        if rejected is None:
            rejected = f"The speaker says: {chosen}"
            error_type = "unsupported_insertion"
        else:
            error_type = "entity_substitution"
    else:
        rejected = f"{chosen} today"
        error_type = "unsupported_insertion"
    return AudioPreferencePair(
        example=example,
        chosen=chosen,
        rejected=rejected,
        error_type=error_type,
    )
