"""Canonical schema and dataset adapter for instruction-conditioned speech."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import soundfile
from datasets import Audio, load_dataset

from data_prep.text_preprocessing import format_sft_target_v1


SUPPORTED_TASKS = {
    "verbatim",
    "clean_transcript",
    "display_format",
    "entity_preservation",
    "structured_output",
    "spoken_qa",
    "spoken_ifeval",
}

TRAIN_INSTRUCTIONS: dict[str, tuple[str, ...]] = {
    "verbatim": (
        "Transcribe the speech exactly as spoken. Do not add explanations.",
        "Write a verbatim transcript of the audio and nothing else.",
    ),
    "clean_transcript": (
        "Transcribe the speech while removing filler words only.",
        "Return a clean transcript without hesitations; preserve all other content.",
    ),
    "display_format": (
        "Use readable punctuation and digits for spoken numbers without paraphrasing.",
        "Produce a display-form transcript with punctuation and numeric digits.",
    ),
    "entity_preservation": (
        "Transcribe the audio and preserve every supplied name and number exactly.",
        "Keep named entities and numbers unchanged in the transcript.",
    ),
    "structured_output": (
        "Return JSON with keys transcript and entities. Do not add other keys.",
        "Represent the transcription as JSON containing transcript and entities.",
    ),
}

EVAL_INSTRUCTIONS: dict[str, tuple[str, ...]] = {
    "verbatim": ("Write down precisely what the speaker says.",),
    "clean_transcript": ("Remove verbal fillers, but do not rewrite the message.",),
    "display_format": ("Format this speech for reading, using digits for numbers.",),
    "entity_preservation": ("Retain all names and numeric entities from the audio.",),
    "structured_output": ("Respond only with JSON fields transcript and entities.",),
}

_DISFLUENCY_PATTERN = re.compile(r"\b(?:um|uh|erm|mm|you\s+know)\b", re.IGNORECASE)
_NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?(?:st|nd|rd|th)?\b", re.IGNORECASE)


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


@dataclass(frozen=True)
class InstructionDatasetConfig:
    format: str = "hf_transcription"
    path: str = "google/fleurs"
    subset: str | None = "en_us"
    split: str = "train"
    audio_column: str = "audio"
    text_column: str = "transcription"
    id_column: str = "id"
    entity_column: str | None = None
    sampling_rate: int = 16_000
    examples: int | None = None
    selection: str = "head"
    task_types: tuple[str, ...] = ("verbatim", "display_format")
    instruction_split: str = "train"


def remove_disfluencies(text: str) -> str:
    cleaned = _DISFLUENCY_PATTERN.sub("", text or "")
    cleaned = re.sub(r"\s+([,.!?])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def numeric_entities(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(match.group(0) for match in _NUMBER_PATTERN.finditer(text)))


def target_for_task(
    reference: str, task_type: str, entities: tuple[str, ...] = ()
) -> str:
    reference = re.sub(r"\s+", " ", reference or "").strip()
    if task_type == "verbatim" or task_type == "entity_preservation":
        return reference
    if task_type == "clean_transcript":
        return remove_disfluencies(reference)
    if task_type == "display_format":
        return format_sft_target_v1(reference)
    if task_type == "structured_output":
        return json.dumps(
            {
                "transcript": format_sft_target_v1(reference),
                "entities": list(entities),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    raise ValueError(f"Unsupported task_type={task_type!r}")


def instruction_for_task(
    sample_id: str,
    task_type: str,
    *,
    instruction_split: str,
    seed: int,
) -> tuple[str, int]:
    banks = {"train": TRAIN_INSTRUCTIONS, "eval": EVAL_INSTRUCTIONS}
    try:
        choices = banks[instruction_split][task_type]
    except KeyError as error:
        raise ValueError(
            f"Unknown instruction split/task: {instruction_split!r}/{task_type!r}"
        ) from error
    digest = hashlib.sha256(
        f"{seed}:{instruction_split}:{sample_id}:{task_type}".encode("utf-8")
    ).digest()
    template_index = int.from_bytes(digest[:8], "big") % len(choices)
    return choices[template_index], template_index


def build_instruction_example(
    *,
    sample_id: str,
    audio: Any,
    reference: str,
    task_type: str,
    instruction_split: str,
    seed: int,
    entities: tuple[str, ...] = (),
    source_index: int | None = None,
) -> AudioInstructionExample:
    if not entities:
        entities = numeric_entities(format_sft_target_v1(reference))
    instruction, template_index = instruction_for_task(
        sample_id,
        task_type,
        instruction_split=instruction_split,
        seed=seed,
    )
    return AudioInstructionExample(
        sample_id=f"{sample_id}:{task_type}",
        audio=audio,
        instruction=instruction,
        response=target_for_task(reference, task_type, entities),
        reference=reference,
        task_type=task_type,
        entities=entities,
        metadata={
            "source_id": sample_id,
            "source_index": source_index,
            "instruction_split": instruction_split,
            "instruction_template_index": template_index,
        },
    )


class HFAudioInstructionDataset:
    """Lazily expand every Hugging Face audio row across configured tasks."""

    def __init__(self, config: InstructionDatasetConfig, *, seed: int = 13) -> None:
        if not config.task_types:
            raise ValueError("At least one task_type is required")
        unknown = set(config.task_types) - SUPPORTED_TASKS
        if unknown:
            raise ValueError(f"Unsupported task types: {sorted(unknown)}")
        if config.format in {"spoken_qa_manifest", "spoken_ifeval_manifest"}:
            expected_task = {
                "spoken_qa_manifest": "spoken_qa",
                "spoken_ifeval_manifest": "spoken_ifeval",
            }[config.format]
            if config.task_types != (expected_task,):
                raise ValueError(
                    f"{config.format} requires task_types: [{expected_task}]"
                )
            manifest_path = Path(config.path)
            rows = [
                json.loads(line)
                for line in manifest_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if config.selection == "shuffle":
                random = np.random.default_rng(seed)
                random.shuffle(rows)
            elif config.selection != "head":
                raise ValueError("selection must be 'head' or 'shuffle'")
            if config.examples is not None:
                rows = rows[: config.examples]
            self.dataset = rows
            self.manifest_path = manifest_path
            self.config = config
            self.seed = seed
            return
        if config.format != "hf_transcription":
            raise ValueError(f"Unsupported dataset format: {config.format!r}")
        load_args = [config.path]
        if config.subset:
            load_args.append(config.subset)
        dataset = load_dataset(*load_args, split=config.split)
        if config.selection == "shuffle":
            dataset = dataset.shuffle(seed=seed)
        elif config.selection != "head":
            raise ValueError("selection must be 'head' or 'shuffle'")
        if config.examples is not None:
            dataset = dataset.select(range(min(config.examples, len(dataset))))
        self.dataset = dataset.cast_column(config.audio_column, Audio(decode=False))
        self.config = config
        self.seed = seed

    def __len__(self) -> int:
        if self.config.format in {"spoken_qa_manifest", "spoken_ifeval_manifest"}:
            return len(self.dataset)
        return len(self.dataset) * len(self.config.task_types)

    @staticmethod
    def _decode_audio(audio: dict[str, Any], expected_rate: int) -> np.ndarray:
        if audio.get("bytes") is not None:
            samples, sample_rate = soundfile.read(io.BytesIO(audio["bytes"]), dtype="float32")
        elif audio.get("path"):
            samples, sample_rate = soundfile.read(audio["path"], dtype="float32")
        else:
            raise ValueError("Audio row has neither bytes nor path")
        if samples.ndim == 2:
            samples = samples.mean(axis=1)
        if sample_rate != expected_rate:
            raise ValueError(f"Expected {expected_rate} Hz audio, got {sample_rate}")
        return np.asarray(samples, dtype=np.float32)

    def __getitem__(self, index: int) -> AudioInstructionExample:
        if self.config.format == "spoken_ifeval_manifest":
            row = self.dataset[int(index)]
            audio_path = Path(row["audio_path"])
            if not audio_path.is_absolute():
                audio_path = self.manifest_path.parent / audio_path
            prompt = str(row["prompt"]).strip()
            response = str(
                row.get("response") or "No reference response is provided."
            ).strip()
            instruction_ids = [
                str(value) for value in row.get("instruction_id_list", ())
            ]
            kwargs = list(row.get("kwargs", ()))
            if not prompt or not instruction_ids or len(instruction_ids) != len(kwargs):
                raise ValueError(
                    f"Invalid Spoken-IFEval row {row.get('id')}: constraints mismatch"
                )
            generic_instruction = {
                "train": (
                    "Follow every instruction in the spoken request. Return only the requested response."
                ),
                "eval": (
                    "Listen carefully and follow every instruction in the spoken request."
                ),
            }.get(self.config.instruction_split)
            if generic_instruction is None:
                raise ValueError(
                    "Spoken-IFEval instruction_split must be 'train' or 'eval'"
                )
            return AudioInstructionExample(
                sample_id=str(row["id"]),
                audio=self._decode_audio(
                    {"path": str(audio_path), "bytes": None},
                    self.config.sampling_rate,
                ),
                instruction=generic_instruction,
                response=response,
                reference=prompt,
                task_type="spoken_ifeval",
                metadata={
                    "source_id": str(row.get("source_id", row["id"])),
                    "audio_path": str(audio_path),
                    "prompt": prompt,
                    "instruction_id_list": instruction_ids,
                    "kwargs": kwargs,
                    "rejected": str(row.get("rejected", "")).strip(),
                    "duration_seconds": row.get("duration_seconds"),
                    "instruction_split": self.config.instruction_split,
                },
            )
        if self.config.format == "spoken_qa_manifest":
            row = self.dataset[int(index)]
            audio_path = Path(row["audio_path"])
            if not audio_path.is_absolute():
                audio_path = self.manifest_path.parent / audio_path
            answers = tuple(dict.fromkeys(str(value).strip() for value in row["answers"]))
            if not answers or not answers[0]:
                raise ValueError(f"Spoken QA row {row.get('id')} has no answer")
            templates = {
                "train": (
                    "Listen to the spoken passage and answer the question with a short answer.\nQuestion: {question}",
                    "Answer the question using only information from the audio. Be concise.\nQuestion: {question}",
                ),
                "eval": (
                    "Based on the spoken passage, give a brief answer to this question.\nQuestion: {question}",
                ),
            }
            try:
                choices = templates[self.config.instruction_split]
            except KeyError as error:
                raise ValueError(
                    f"Unsupported spoken QA instruction split: {self.config.instruction_split!r}"
                ) from error
            digest = hashlib.sha256(
                f"{self.seed}:{self.config.instruction_split}:{row['id']}".encode("utf-8")
            ).digest()
            template_index = int.from_bytes(digest[:8], "big") % len(choices)
            return AudioInstructionExample(
                sample_id=str(row["id"]),
                audio=self._decode_audio(
                    {"path": str(audio_path), "bytes": None}, self.config.sampling_rate
                ),
                instruction=choices[template_index].format(question=row["question"]),
                response=answers[0],
                reference=answers[0],
                task_type="spoken_qa",
                metadata={
                    "source_id": row["source_id"],
                    "audio_path": str(audio_path),
                    "question": row["question"],
                    "answers": list(answers),
                    "hard_negative": row.get("hard_negative", ""),
                    "duration_seconds": row.get("duration_seconds"),
                    "instruction_split": self.config.instruction_split,
                    "instruction_template_index": template_index,
                },
            )
        task_count = len(self.config.task_types)
        source_index, task_index = divmod(int(index), task_count)
        row = self.dataset[source_index]
        reference = str(row[self.config.text_column]).strip()
        entities: tuple[str, ...] = ()
        if self.config.entity_column and row.get(self.config.entity_column):
            value = row[self.config.entity_column]
            entities = tuple(value if isinstance(value, list) else [str(value)])
        return build_instruction_example(
            sample_id=str(row.get(self.config.id_column, source_index)),
            audio=self._decode_audio(
                row[self.config.audio_column], self.config.sampling_rate
            ),
            reference=reference,
            task_type=self.config.task_types[task_index],
            instruction_split=self.config.instruction_split,
            seed=self.seed,
            entities=entities,
            source_index=source_index,
        )
