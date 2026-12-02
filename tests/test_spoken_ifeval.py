from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile

from data_prep.instruction_dataset import (
    HFAudioInstructionDataset,
    InstructionDatasetConfig,
)
from evaluation.ifeval_metrics import ifeval_metrics
from experiments.audio_llm.grpo import RewardConfig, reward_candidate
from scripts.prepare_spoken_ifeval import _fits_generation_budget


def _no_comma_metadata() -> dict[str, object]:
    return {
        "prompt": "Explain rain without using commas.",
        "instruction_id_list": ["punctuation:no_comma"],
        "kwargs": [{}],
    }


def test_ifeval_metrics_distinguish_constraint_compliance() -> None:
    metadata = _no_comma_metadata()
    passed = ifeval_metrics("Rain falls from clouds.", **metadata)
    failed = ifeval_metrics("Rain falls, from clouds.", **metadata)
    assert passed["prompt_strict_accuracy"] == 1.0
    assert passed["instruction_strict_accuracy"] == 1.0
    assert failed["prompt_strict_accuracy"] == 0.0
    assert failed["instruction_strict_accuracy"] == 0.0


def test_spoken_ifeval_reward_has_dense_and_all_pass_components() -> None:
    metadata = _no_comma_metadata()
    config = RewardConfig(
        ifeval_instruction_weight=1.0,
        ifeval_all_pass_bonus=1.0,
    )
    passed, details = reward_candidate(
        task_type="spoken_ifeval",
        reference=str(metadata["prompt"]),
        target="A verified response.",
        prediction="Rain falls from clouds.",
        entities=(),
        config=config,
        metadata=metadata,
    )
    failed, _ = reward_candidate(
        task_type="spoken_ifeval",
        reference=str(metadata["prompt"]),
        target="A verified response.",
        prediction="Rain falls, from clouds.",
        entities=(),
        config=config,
        metadata=metadata,
    )
    assert passed == 2.0
    assert failed == 0.0
    assert details["instruction_reward"] == 1.0
    assert details["all_pass_bonus"] == 1.0


def test_spoken_ifeval_manifest_never_puts_transcript_in_text_prompt(
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "request.wav"
    soundfile.write(audio_path, np.zeros(1600, dtype=np.float32), 16_000)
    row = {
        "id": "example-1",
        "source_id": "source-1",
        "audio_path": audio_path.name,
        "prompt": "Write exactly two bullet points.",
        "response": "* First\n* Second",
        "instruction_id_list": ["detectable_format:number_bullet_lists"],
        "kwargs": [{"num_bullets": 2}],
        "rejected": "First and second",
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = HFAudioInstructionDataset(
        InstructionDatasetConfig(
            format="spoken_ifeval_manifest",
            path=str(manifest),
            subset=None,
            split="train",
            examples=1,
            task_types=("spoken_ifeval",),
            instruction_split="train",
        )
    )
    example = dataset[0]
    assert example.task_type == "spoken_ifeval"
    assert row["prompt"] not in example.instruction
    assert example.metadata["prompt"] == row["prompt"]
    assert example.metadata["rejected"] == row["rejected"]
    assert example.response == row["response"]


def test_smoke_filter_removes_only_unreachable_minimum_word_counts() -> None:
    assert not _fits_generation_budget(
        ["length_constraints:number_words"],
        [{"relation": "at least", "num_words": 900}],
        max_response_words=160,
    )
    assert _fits_generation_budget(
        ["length_constraints:number_words"],
        [{"relation": "less than", "num_words": 900}],
        max_response_words=160,
    )
